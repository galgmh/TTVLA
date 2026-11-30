"""场景构建与单集复位：桌面 + 支撑平台 + Panda + 目标物体 + 传感器。

当前场景约定为一个 target object、一个 support object 和一个 table：

* 每个物体的 ``placement.xy`` 均相对于 ``placement.reference`` 的顶面中心；
* 默认红色平台相对于桌面、目标物体相对于红色平台，且两级均可独立抖动；
* 目标物体底面通过参考物体顶面高度放置，并按 AABB 实测原点补偿；
* 两路 RGB 与 20 Hz 控制帧同步：固定 base 相机和跟随 hand link 的腕部相机。

构建顺序里有两条硬约束：

1. 所有传感器必须在 ``scene.build()`` **之前**注册；
2. 温度播种必须在 ``scene.reset()`` **之后**、下一帧 ``step()`` 之前。

实体构建位姿与复位位姿是分开的：目标物体按槽位位姿构建（传感器在构建时冻结
link 的 AABB，热网格也依赖它），之后每集只按抖动重新摆放。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sim.config import SceneTemplate
from sim.regions import ThermalRegionRuntime, resolve_thermal_regions
from sim.rotations import quat_conj, quat_mul, quat_rotate, yaw_to_quat
from sim.episode import EpisodeSpec
from sim.sensors.finger_layout import FingerLayout, derive_finger_layout
from sim.sensors.tactile import (
    CONTACT_LINKS,
    ELASTOMER_PARAMS,
    PAD_TOL_M,
    PROBE_OFFSET_M,
    PROXIMITY_SAMPLE_POINTS,
    TactileHandle,
    build_finger_sensors,
    build_link_contact_sensors,
    grid_for,
)
from sim.sensors.temperature import (
    TemperatureHandle,
    build_finger_temperature_sensors,
)
from sim.thermal.link_temperature import (
    apply_sensor_variation,
    seed_fingertip_temperatures,
    seed_region_temperatures,
)
from sim.thermal.thermal_materials import build_properties_dict

@dataclass(frozen=True)
class ObjectSpec:
    """Target object geometry in its manifest base orientation."""

    aabb_min: np.ndarray  # (3,) 基础朝向下的 AABB 下界
    aabb_max: np.ndarray  # (3,) 基础朝向下的 AABB 上界
    base_quat: np.ndarray  # (4,) wxyz，资产作者朝向 -> 世界朝向

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.aabb_min + self.aabb_max)


def table_surface_pose(template: SceneTemplate) -> tuple[np.ndarray, np.ndarray]:
    """Return the table top-center pose in the world frame."""
    table = template.table
    return (
        np.array(
            [float(table["pos"][0]), float(table["pos"][1]), float(table["height_m"])],
            dtype=np.float64,
        ),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )


def support_center_pose(
    template: SceneTemplate,
    *,
    xy_jitter: Sequence[float] = (0.0, 0.0),
    yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed support box center pose in the world frame."""
    table = template.table
    support = template.support.config
    support_placement = support["placement"]
    support_size = support["geometry"]["size"]
    support_xy = np.asarray(support_placement["xy"], dtype=np.float64) + np.asarray(xy_jitter, dtype=np.float64)
    pos = np.array(
        [
            float(table["pos"][0]) + support_xy[0],
            float(table["pos"][1]) + support_xy[1],
            float(table["height_m"])
            + float(support_placement.get("z_above_table_m", 0.0))
            + 0.5 * float(support_size[2]),
        ],
        dtype=np.float64,
    )
    return pos, yaw_to_quat(float(yaw))


def target_reference_surface_pose(
    template: SceneTemplate,
    *,
    support_xy_jitter: Sequence[float] = (0.0, 0.0),
    support_yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the top-surface center pose referenced by target placement."""
    reference = str(template.target.config["placement_reference"])
    if reference == "table":
        return table_surface_pose(template)
    if reference != str(template.support.config["object_id"]):
        raise ValueError(
            f"target reference {reference!r} does not match support "
            f"{template.support.config['object_id']!r}"
        )
    support_pos, support_quat = support_center_pose(
        template,
        xy_jitter=support_xy_jitter,
        yaw=support_yaw,
    )
    support_pos = support_pos.copy()
    support_pos[2] += 0.5 * float(template.support.config["geometry"]["size"][2])
    return support_pos, support_quat


def euler_deg_to_quat_wxyz(euler_deg: Sequence[float]) -> tuple[float, float, float, float]:
    """外旋 x-y-z 角度 -> wxyz 四元数（scipy 约定）。

    已用 Genesis 1.4.1 核对：把 z=0..0.30 的瓶子用 ``quat=Rx(+90)`` 构建，
    瓶颈落在世界 -y——与 scipy ``Rotation.from_euler('xyz', (90,0,0))`` 的
    预测完全一致，且 Genesis 的 ``euler`` 参数给出同一位姿到数字位。因此
    全项目只用一种四元数约定。
    """
    from scipy.spatial.transform import Rotation

    q = Rotation.from_euler("xyz", np.asarray(euler_deg, dtype=np.float64), degrees=True).as_quat()
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def _rotate_aabb(lo: np.ndarray, hi: np.ndarray, quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把 AABB 的 8 个角点按四元数旋转后再取 AABB。"""
    from scipy.spatial.transform import Rotation

    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    xyzw = [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    rotated = Rotation.from_quat(xyzw).apply(corners)
    return rotated.min(axis=0), rotated.max(axis=0)


def make_object_spec(object_cfg: dict[str, Any]) -> ObjectSpec:
    """Build target object geometry from its manifest AABB and base rotation."""
    lo = np.asarray(object_cfg["aabb_min_m"], dtype=np.float64)
    hi = np.asarray(object_cfg["aabb_max_m"], dtype=np.float64)
    base_quat = np.asarray(euler_deg_to_quat_wxyz(object_cfg["base_euler_deg"]), dtype=np.float64)
    # 清单里的 AABB 是作者坐标系下的原始网格；基础朝向旋转后再取 AABB，
    # 才是引擎里“基础朝向物体”的包围盒。
    lo_r, hi_r = _rotate_aabb(lo, hi, base_quat)
    return ObjectSpec(aabb_min=lo_r, aabb_max=hi_r, base_quat=base_quat)


def place_target(
    template: SceneTemplate,
    spec: ObjectSpec,
    *,
    xy_offset: Sequence[float] = (0.0, 0.0),
    yaw: float = 0.0,
    support_xy_jitter: Sequence[float] = (0.0, 0.0),
    support_yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Place the target on its reference top surface and return its world pose.

    ``xy_offset`` and ``yaw`` are expressed on the reference surface. The
    support box may itself be offset/rotated relative to the table.
    """
    surface_pos, surface_quat = target_reference_surface_pose(
        template,
        support_xy_jitter=support_xy_jitter,
        support_yaw=support_yaw,
    )
    target_cfg = template.target.config
    surface_xy = np.asarray(target_cfg["place_xy"], dtype=np.float64) + np.asarray(
        xy_offset, dtype=np.float64
    )
    slot_offset = quat_rotate(
        surface_quat,
        np.array([surface_xy[0], surface_xy[1], 0.0], dtype=np.float64),
    )
    yaw_quat = yaw_to_quat(float(yaw))
    quat = quat_mul(surface_quat, quat_mul(yaw_quat, spec.base_quat))
    anchor_xy = target_cfg.get("place_anchor_xy")
    if anchor_xy is None:
        anchor_xy = [spec.center[0], spec.center[1]]
    offset = quat_rotate(
        quat,
        np.array(
            [float(anchor_xy[0]), float(anchor_xy[1]), 0.0],
            dtype=np.float64,
        ),
    )
    pos = np.array(
        [
            surface_pos[0] + slot_offset[0] - offset[0],
            surface_pos[1] + slot_offset[1] - offset[1],
            surface_pos[2]
            + float(target_cfg["rest_height_m"])
            - spec.aabb_min[2],
        ],
        dtype=np.float64,
    )
    return pos, quat


@dataclass
class SceneBundle:
    """构建好的场景与所有句柄。"""

    template: SceneTemplate
    scene: Any
    robot: Any
    target: Any
    target_spec: ObjectSpec
    support: Any
    regions: ThermalRegionRuntime
    layouts: list[FingerLayout]
    tactile_layouts: dict[str, list[FingerLayout]]
    tactile: list[TactileHandle]
    link_contacts: list[TactileHandle]
    temperatures: list[TemperatureHandle]
    base_camera: Any
    wrist_camera: Any
    arm_dofs: np.ndarray
    finger_dofs: np.ndarray
    hand_link_name: str
    finger_link_names: tuple[str, ...]
    joint_names: list[str] = field(default_factory=list)
    link_names: list[str] = field(default_factory=list)
    n_envs: int = 1

    def apply_lighting(self, spec) -> None:
        """Apply one episode's sampled directional, point, ambient and background light."""
        context = self.scene.visualizer._context
        render_scene = context._scene
        directional_nodes = list(render_scene.directional_light_nodes)
        point_nodes = list(render_scene.point_light_nodes)
        if len(directional_nodes) != 1 or len(point_nodes) != 1:
            raise RuntimeError(
                "scene must contain exactly one directional light and one point light"
            )

        directional = directional_nodes[0]
        directional.light.color = spec.light_color
        directional.light.intensity = float(spec.light_intensity)
        pose = np.eye(4, dtype=np.float32)
        gs.utils.geom.z_up_to_R(
            -np.asarray(spec.light_direction, dtype=np.float32),
            out=pose[:3, :3],
        )
        render_scene.set_pose(directional, pose)

        point = point_nodes[0]
        point.light.color = spec.point_light_color
        point.light.intensity = float(spec.point_light_intensity)
        point_pose = np.eye(4, dtype=np.float32)
        point_pose[:3, 3] = np.asarray(spec.point_light_position, dtype=np.float32)
        render_scene.set_pose(point, point_pose)

        context.ambient_light = tuple(float(v) for v in spec.ambient_light)
        context.background_color = tuple(float(v) for v in spec.background_color)
        render_scene.ambient_light = context.ambient_light
        render_scene.bg_color = context.background_color
        render_scene.bump_revision()

    def _to_numpy(self, value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        return np.asarray(value)

    def _pose_in_base(self, pos_world: np.ndarray, quat_world: np.ndarray) -> np.ndarray:
        base_pos = np.asarray(self.template.robot["base_pos"], dtype=np.float64)
        base_inv = quat_conj(np.asarray(self.template.robot["base_quat"], dtype=np.float64))
        pos_base = quat_rotate(base_inv, np.asarray(pos_world, dtype=np.float64) - base_pos)
        quat_base = quat_mul(base_inv, np.asarray(quat_world, dtype=np.float64))
        return np.concatenate([pos_base, quat_base])

    def update_wrist_camera(self) -> None:
        """按 hand link 当前位姿更新腕部相机。"""
        hand_pos, hand_quat = self.hand_pose()
        cfg = self.template.camera["wrist_0"]
        pos = hand_pos + quat_rotate(hand_quat, np.asarray(cfg["pos"], dtype=np.float64))
        lookat = hand_pos + quat_rotate(hand_quat, np.asarray(cfg["lookat"], dtype=np.float64))
        up = quat_rotate(hand_quat, np.asarray(cfg["up"], dtype=np.float64))
        self.wrist_camera.set_pose(pos=pos, lookat=lookat, up=up)

    def camera_observation(self) -> dict[str, np.ndarray]:
        """渲染两路 RGB，并返回腕部相机在 base 系的位姿。"""
        self.update_wrist_camera()
        base_rgb = self.base_camera.render(rgb=True, depth=False, segmentation=False)[0]
        wrist_rgb = self.wrist_camera.render(rgb=True, depth=False, segmentation=False)[0]

        def _rgb(value: Any) -> np.ndarray:
            arr = self._to_numpy(value)
            if np.issubdtype(arr.dtype, np.floating):
                if arr.size and float(np.nanmax(arr)) <= 1.0:
                    arr = arr * 255.0
                arr = np.clip(arr, 0.0, 255.0)
            return np.asarray(arr, dtype=np.uint8)

        wrist_pos = self._to_numpy(self.wrist_camera.get_pos()).reshape(-1)[:3]
        wrist_quat = self._to_numpy(self.wrist_camera.get_quat()).reshape(-1)[:4]
        return {
            "base_0_rgb": _rgb(base_rgb),
            "wrist_0_rgb": _rgb(wrist_rgb),
            "wrist_0_pose": self._pose_in_base(wrist_pos, wrist_quat),
        }

    def camera_calibration(self) -> dict[str, np.ndarray]:
        """返回当前 HDF5 契约保存的相机静态内参与 base 相机位姿。"""
        self.update_wrist_camera()
        base_pos = self._to_numpy(self.base_camera.get_pos()).reshape(-1)[:3]
        base_quat = self._to_numpy(self.base_camera.get_quat()).reshape(-1)[:4]
        return {
            "base_0_intrinsics": np.asarray(self.base_camera.intrinsics, dtype=np.float32),
            "wrist_0_intrinsics": np.asarray(self.wrist_camera.intrinsics, dtype=np.float32),
            "base_0_pose": self._pose_in_base(base_pos, base_quat).astype(np.float32),
        }

    # --------------------------------------------------------------- 状态读取
    def hand_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """手 link 的世界位姿 (pos, wxyz quat)。"""
        link = self.robot.get_link(self.hand_link_name)
        pos = np.asarray(link.get_pos().detach().cpu()).reshape(-1)[:3]
        quat = np.asarray(link.get_quat().detach().cpu()).reshape(-1)[:4]
        return pos.astype(np.float64), quat.astype(np.float64)

    def target_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Target object world pose."""
        pos = np.asarray(self.target.get_pos().detach().cpu()).reshape(-1)[:3]
        quat = np.asarray(self.target.get_quat().detach().cpu()).reshape(-1)[:4]
        return pos.astype(np.float64), quat.astype(np.float64)

    def joint_state(self) -> np.ndarray:
        """7 个臂关节 + 2 个指关节的位置。"""
        dofs = np.concatenate([self.arm_dofs, self.finger_dofs])
        q = np.asarray(self.robot.get_dofs_position(dofs_idx_local=dofs).detach().cpu())
        return q.reshape(-1).astype(np.float64)

    def finger_positions(self) -> np.ndarray:
        """两个指关节的位置 (2,)，单位米。"""
        q = np.asarray(self.robot.get_dofs_position(dofs_idx_local=self.finger_dofs).detach().cpu())
        return q.reshape(-1).astype(np.float64)

    def gripper_width(self) -> float:
        """夹爪开口 = 两个指关节位置之和（各 0..0.04 m）。"""
        return float(np.sum(self.finger_positions()))

    # ------------------------------------------------------------------ 控制
    def step(self) -> None:
        self.scene.step()

    def set_robot_init_qpos(self) -> None:
        q = np.asarray(self.template.robot["init_qpos"], dtype=np.float64)
        self.robot.set_dofs_position(q, zero_velocity=True)
        self.robot.control_dofs_position(q)

    def set_temperature(
        self,
        temperatures_c: Sequence[float] | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, ...]:
        """Assign target object link temperatures for the current episode."""
        if temperatures_c is None:
            target_cfg = self.template.target.config
            ranges = target_cfg["thermal"][
                "initial_region_temperature_ranges_c"
            ]
            if set(ranges) != set(target_cfg["region_order"]):
                raise ValueError(
                    "initial_region_temperature_ranges_c must match region_order"
                )
            generator = np.random.default_rng() if rng is None else rng
            temperatures_c = tuple(
                float(generator.uniform(*ranges[name]))
                for name in target_cfg["region_order"]
            )

        values = tuple(float(v) for v in temperatures_c)
        if len(values) != len(self.regions):
            raise ValueError(
                f"expected {len(self.regions)} region temperatures, got {len(values)}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("region temperatures must be finite")
        seed_region_temperatures(self.temperatures[0], self.regions, values)
        return values

    # ---------------------------------------------------------------- 单集复位
    def reset_episode(self, spec: EpisodeSpec) -> None:
        """reset -> 机器人 -> 平台位姿 -> 目标位姿 -> 传感器参数 -> 温度。

        ``spec`` 是采样器给出的不可变 ``EpisodeSpec``。播种顺序是硬约束：
        ``scene.reset()`` 会把每个 link 的温度写回基准温度，因此所有播种都
        必须落在 reset 之后、下一次 ``step()`` 之前。
        """
        self.scene.reset()
        self.apply_lighting(spec)
        self.set_robot_init_qpos()

        support_pos, support_quat = support_center_pose(
            self.template,
            xy_jitter=spec.support_xy_jitter_m,
            yaw=spec.support_yaw_jitter_rad,
        )
        self.support.set_pos(support_pos)
        self.support.set_quat(support_quat)

        pos, quat = place_target(
            self.template,
            self.target_spec,
            xy_offset=spec.target_xy_jitter_m,
            yaw=spec.target_yaw_jitter_rad,
            support_xy_jitter=spec.support_xy_jitter_m,
            support_yaw=spec.support_yaw_jitter_rad,
        )
        self.target.set_pos(pos)
        self.target.set_quat(quat)

        # 传感器非理想性：每集按 spec 重设（公共 setter + RC 的元数据直写）。
        apply_sensor_variation(
            self.temperatures,
            rc_s=spec.sensor_rc_s,
            noise_c=spec.sensor_noise_c,
            bias_c=spec.sensor_bias_c,
            quantization_c=spec.sensor_quantization_c,
        )
        # 指尖初始温度：左右各一个值（70% 常温、30% 上一段接触的余温）；
        # 真值与测量通道一起初始化，读数从第一帧起就是该值。
        seed_fingertip_temperatures(self.temperatures, list(spec.fingertip_temps_c))
        self.set_temperature(spec.link_temps_c)


def _resolve_robot_dofs(
    robot,
    template: SceneTemplate,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """把关节名解析成 dof 下标（机器人实体内的局部下标）。"""

    def _one(name: str) -> int:
        joint = robot.get_joint(name=name)
        idx = list(joint.dofs_idx_local)
        if len(idx) != 1:
            raise ValueError(f"关节 {name!r} 应只有一个自由度，实为 {idx}")
        return int(idx[0])

    robot_cfg = template.robot
    arm = [_one(n) for n in robot_cfg["arm_joint_names"]]
    fingers = [_one(n) for n in robot_cfg["finger_joint_names"]]
    names = list(robot_cfg["arm_joint_names"]) + list(robot_cfg["finger_joint_names"])
    return np.asarray(arm, dtype=np.int64), np.asarray(fingers, dtype=np.int64), names


def _resolve_links(
    robot,
    hand_name: str,
    finger_names: Sequence[str],
) -> tuple[str, tuple[str, ...], list[str]]:
    """确认手 link 与两个指 link 存在，返回 (手名, 指名元组, 全部 link 名)。"""
    have = [str(link.name) for link in robot.links]
    for name in (hand_name, *finger_names):
        if name not in have:
            raise ValueError(f"机器人缺少 link {name!r}；可用：{have}")
    return str(hand_name), tuple(str(name) for name in finger_names), have


import genesis as gs
from sim.compat.sensor_compat import install_contact_area_policy, install_sensor_reset_fix
from sim.compat.mesh_load_compat import install_texture_resolver_policy

def build_scene(
    template: SceneTemplate,
    seed: int = 0,
    n_envs: int = 1,
    show_viewer: bool = False,
    logging_level: str = "warning",
) -> SceneBundle:
    """Build one physical scene from a concrete SceneTemplate."""

    if not gs._initialized:
        gs.init(backend=gs.gpu, precision="32", seed=seed, logging_level=logging_level)

    # 传感器 reset 补丁 + 纹理解析补丁（幂等）。
    install_sensor_reset_fix()
    install_texture_resolver_policy()

    target_cfg = template.target.config
    sensor_cfg = template.sensor
    robot_cfg = template.robot
    table_cfg = template.table
    camera_cfg = template.camera

    rigid_options = gs.options.RigidOptions(
        box_box_detection=True,
        enable_self_collision=False,
        enable_joint_limit=True,
        friction_cone=gs.friction_cone.elliptic,
        contact_resolution=gs.contact_resolution.signorini,
        constraint_timeconst=0.01,
        iterations=50,
        ls_iterations=50,
        use_gjk_collision=True,
        enable_multi_contact=True,
        max_collision_pairs=64,
        multiplier_collision_broad_phase=16,
        batch_links_info=True,
    )
    vis_options = gs.options.VisOptions(
        shadow=True,
        ambient_light=(0.08, 0.08, 0.08),
        background_color=(0.03, 0.06, 0.10),
        lights=[
            gs.options.vis.DirectionalLight(
                dir=(-1.0, -1.0, -1.0),
                color=(1.0, 1.0, 1.0),
                intensity=5.0,
            ),
            gs.options.vis.PointLight(
                pos=(0.5, 0.0, 1.2),
                color=(1.0, 1.0, 1.0),
                intensity=1.0,
            ),
        ],
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=float(template.controller["sim_dt"]),
            substeps=1,
        ),
        rigid_options=rigid_options,
        vis_options=vis_options,
        show_viewer=show_viewer,
    )

    # ------------------------------------------------------------------ 桌面
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(
        gs.morphs.Box(
            size=tuple(table_cfg["size"]),
            pos=(
                float(table_cfg["pos"][0]),
                float(table_cfg["pos"][1]),
                float(table_cfg["height_m"]) - 0.5 * float(table_cfg["size"][2]),
            ),
            fixed=True,
        ),
        surface=gs.surfaces.Default(color=tuple(table_cfg["color"])),
    )

    # ------------------------------------------------------------------ 机器人
    robot_urdf = Path(robot_cfg["urdf"])
    if not robot_urdf.is_absolute():
        from sim.config import REPO_ROOT

        robot_urdf = REPO_ROOT / robot_urdf
    if not robot_urdf.is_file():
        raise FileNotFoundError(f"机器人 URDF 不存在：{robot_urdf}")
    robot = scene.add_entity(
        gs.morphs.URDF(
            file=str(robot_urdf.resolve()),
            pos=tuple(robot_cfg["base_pos"]),
            quat=tuple(robot_cfg["base_quat"]),
            fixed=True,
            merge_fixed_links=bool(robot_cfg["merge_fixed_links"]),
        )
    )

    # -------------------------------------------------------------------- 杯子
    target_spec = make_object_spec(target_cfg)
    nominal_pos, nominal_quat = place_target(template, target_spec)
    cup_urdf = Path(target_cfg["urdf_path"])
    if not cup_urdf.is_file():
        raise FileNotFoundError(f"杯子 URDF 不存在：{cup_urdf}")
    target = scene.add_entity(
        gs.morphs.URDF(
            file=str(cup_urdf.resolve()),
            pos=tuple(float(v) for v in nominal_pos),
            quat=tuple(float(v) for v in nominal_quat),
            fixed=False,
            merge_fixed_links=False,
            # align=False 是关键：默认值会把根 link 重定位到质心，之后所有
            # 基于作者坐标系的摆放与热区映射都会偏。
            align=False,
            convexify=True,
        ),
        material=gs.materials.Rigid(friction=1.0),
        surface=gs.surfaces.Default(color=tuple(target_cfg["color"])),
    )
    regions = resolve_thermal_regions(target, target_cfg)

    # ------------------------------------------------------------------ 平台
    # 垫高砖块拥有独立对象配置；其位置不再由杯子 AABB 隐式推导。
    support_pos, support_quat = support_center_pose(template)
    support_size = template.support.config["geometry"]["size"]
    support = scene.add_entity(
        gs.morphs.Box(
            size=(
                float(support_size[0]),
                float(support_size[1]),
                float(support_size[2]),
            ),
            pos=tuple(support_pos),
            quat=tuple(support_quat),
            fixed=True,
        ),
        surface=gs.surfaces.Default(
            color=tuple(template.support.config["appearance"]["color"])
        ),
    )

    # ------------------------------------------------------------------ RGB 相机
    camera_common = dict(
        res=tuple(int(v) for v in camera_cfg["resolution"]),
        near=float(camera_cfg["near_m"]),
        far=float(camera_cfg["far_m"]),
        GUI=False,
    )
    base_cfg = camera_cfg["base_0"]
    base_camera = scene.add_camera(
        pos=tuple(base_cfg["pos"]), lookat=tuple(base_cfg["lookat"]), up=tuple(base_cfg["up"]),
        fov=float(base_cfg["fov_deg"]),
        **camera_common,
    )
    # 构建时先给一个有效位姿；scene.build 后按 hand 局部配置每帧更新。
    wrist_camera = scene.add_camera(
        pos=tuple(base_cfg["pos"]), lookat=tuple(base_cfg["lookat"]), up=tuple(base_cfg["up"]),
        fov=float(camera_cfg["wrist_0"]["fov_deg"]),
        **camera_common,
    )

    # ------------------------------------------------------------------ 触觉
    hand_link_name, finger_link_names, link_names = _resolve_links(
        robot, str(robot_cfg["hand_link_name"]), list(robot_cfg["finger_link_names"])
    )
    modalities = tuple(str(value) for value in sensor_cfg["tactile_modalities"])
    if not modalities:
        raise ValueError("sensor.tactile_modalities must not be empty")
    grids = list(dict.fromkeys(grid_for(m) for m in modalities))
    layouts_by_grid = {
        g: derive_finger_layout(
            robot_urdf,
            tuple(finger_link_names),
            probe_grid=tuple(g),
            probe_offset_m=PROBE_OFFSET_M,
            pad_tol_m=PAD_TOL_M,
        )
        for g in grids
    }
    layouts_by_modality = {m: layouts_by_grid[grid_for(m)] for m in modalities}
    # The first configured modality is the primary contact-geometry layout.
    layouts = layouts_by_modality[modalities[0]]

    target_link_indices = tuple(int(i) for i in regions.global_link_indices)
    per_link_points = [int(PROXIMITY_SAMPLE_POINTS)] * len(target_link_indices)
    extra_params = {}
    if "elastomer" in modalities:
        elastomer_params = {"n_sample_points": list(per_link_points)}
        elastomer_params.update(ELASTOMER_PARAMS)
        extra_params["elastomer"] = elastomer_params
    tactile = build_finger_sensors(
        scene,
        entity=robot,
        layouts_by_modality=layouts_by_modality,
        modalities=modalities,
        track_link_idx=target_link_indices,
        decimation=int(template.controller["decimation"]),
        extra_params=extra_params,
    )
    link_contacts = (
        build_link_contact_sensors(scene, entity=robot, link_names=list(finger_link_names))
        if CONTACT_LINKS
        else []
    )

    # ------------------------------------------------------------------ 温度
    finger_links = [robot.get_link(n) for n in finger_link_names]
    ambient = float(sensor_cfg["ambient_temp_c"])
    properties_dict = build_properties_dict(
        object_cfg=target_cfg,
        sensor_cfg=sensor_cfg,
        finger_links=finger_links,
        target_link_indices=target_link_indices,
    )
    temperatures = build_finger_temperature_sensors(
        scene,
        entity=robot,
        finger_link_names=list(finger_link_names),
        grid_size=tuple(int(v) for v in sensor_cfg["finger_grid"]),
        ambient_temp_c=ambient,
        nominal=dict(sensor_cfg["nominal"]),
        properties_dict=properties_dict,
    )

    if "elastomer" in layouts_by_modality:
        elastomer_layouts = layouts_by_modality["elastomer"]
        finger_faces = {
            int(link.idx): layout.pad_face_area_m2
            for link, layout in zip(finger_links, elastomer_layouts)
        }
        install_contact_area_policy(finger_faces)
        faces = " ".join(
            f"{name} {area * 1e6:.3f}"
            for name, area in zip(finger_link_names, finger_faces.values())
        )
        print(f"  contact area pad_face: {faces} mm^2 -> A_i = A/sqrt(n_i)")

    # ------------------------------------------------------------------ 构建
    scene.build(n_envs=n_envs)

    arm_dofs, finger_dofs, joint_names = _resolve_robot_dofs(robot, template)
    robot.set_dofs_kp(np.asarray(robot_cfg["arm_kp"], dtype=np.float32), arm_dofs)
    robot.set_dofs_kv(np.asarray(robot_cfg["arm_kv"], dtype=np.float32), arm_dofs)
    robot.set_dofs_kp(np.asarray(robot_cfg["finger_kp"], dtype=np.float32), finger_dofs)
    robot.set_dofs_kv(np.asarray(robot_cfg["finger_kv"], dtype=np.float32), finger_dofs)
    robot.set_dofs_force_range(
        np.asarray(robot_cfg["arm_force_min"], dtype=np.float32),
        np.asarray(robot_cfg["arm_force_max"], dtype=np.float32),
        arm_dofs,
    )
    robot.set_dofs_force_range(
        np.asarray(robot_cfg["finger_force_min"], dtype=np.float32),
        np.asarray(robot_cfg["finger_force_max"], dtype=np.float32),
        finger_dofs,
    )

    bundle = SceneBundle(
        template=template,
        scene=scene,
        robot=robot,
        target=target,
        target_spec=target_spec,
        support=support,
        regions=regions,
        layouts=layouts,
        tactile_layouts=layouts_by_modality,
        tactile=tactile,
        link_contacts=link_contacts,
        temperatures=temperatures,
        base_camera=base_camera,
        wrist_camera=wrist_camera,
        arm_dofs=arm_dofs,
        finger_dofs=finger_dofs,
        hand_link_name=hand_link_name,
        finger_link_names=finger_link_names,
        joint_names=joint_names,
        link_names=link_names,
        n_envs=n_envs,
    )
    bundle.set_robot_init_qpos()
    bundle.update_wrist_camera()
    return bundle


__all__ = [
    "ObjectSpec",
    "SceneBundle",
    "build_scene",
    "euler_deg_to_quat_wxyz",
    "make_object_spec",
    "place_target",
]
