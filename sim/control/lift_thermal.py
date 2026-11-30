"""Thermal-aware lift expert used by task_id=lift_thermal.

The approach, closure, lift and hold phases reuse the geometry and low-level
controller behavior of :class:`sim.control.lift_expert.LiftExpert`.  This
expert adds a measured-temperature hold test and sequential fallback across
configured grasp regions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim.control.controller import (
    JointTrajectory,
    ProbePose,
    interpolate_waypoints,
    point_world,
    tcp_pose,
)
from sim.control.lift_expert import (
    APPROACH_TIMEOUT_S,
    GRASP_CONTACT_STEPS,
    GRASP_TIMEOUT_S,
    LiftExpert,
    LiftOutcome,
)
from sim.obs import get_policy_observation
from sim.rotations import (
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    quat_rotate,
    yaw_to_quat,
)

WALL_RADIAL_JITTER_RAD = 0.2


def _line_angle_error(finger_angle: float, handle_angle: float) -> float:
    return (finger_angle - handle_angle + np.pi / 2) % np.pi - np.pi / 2


def first_temperature_action(
    temperature_c: float,
    *,
    first_safe_temperature_c: float,
    first_release_temperature_c: float,
) -> str:
    """Classify the first temperature reading after the 0.5 s contact hold."""
    if temperature_c < first_safe_temperature_c:
        return "lift"
    if temperature_c > first_release_temperature_c:
        return "next_region"
    return "retry"


def retry_temperature_action(
    temperature_c: float,
    *,
    retry_release_temperature_c: float,
) -> str:
    """Classify the second reading after the additional 0.2 s hold."""
    return (
        "next_region"
        if temperature_c > retry_release_temperature_c
        else "lift"
    )


@dataclass(frozen=True)
class ThermalGraspCandidate:
    region: str
    local_pos: tuple[float, float, float]
    tool_dir: tuple[float, float, float]
    finger_dir: tuple[float, float, float]
    insert_dir: tuple[float, float, float]
    pre_dist_m: float
    closed_width_m: float


@dataclass(frozen=True)
class ThermalAttempt:
    region: str
    first_temperature_c: float
    retry_temperature_c: float | None
    action: str


@dataclass(frozen=True)
class ThermalLiftOutcome(LiftOutcome):
    safe_region: str | None
    attempts: tuple[ThermalAttempt, ...]


class LiftThermalExpert(LiftExpert):
    """Try thermally safe grasp regions, then lift from the accepted region."""

    def __init__(
        self,
        bundle,
        spec,
        *,
        required_lift_height_m: float,
        grasp_width_m: float,
        approach_speed_m_per_s: float,
        handle_clearance_rad: float,
        thermal_cfg: dict[str, Any],
    ):
        super().__init__(
            bundle,
            spec,
            required_lift_height_m=required_lift_height_m,
            grasp_width_m=grasp_width_m,
            approach_speed_m_per_s=approach_speed_m_per_s,
            handle_clearance_rad=handle_clearance_rad,
        )
        self.body_grasp_width_m = float(grasp_width_m)
        self.thermal_cfg = dict(thermal_cfg)
        self.first_safe_temperature_c = float(
            thermal_cfg["first_safe_temperature_c"]
        )
        self.first_release_temperature_c = float(
            thermal_cfg["first_release_temperature_c"]
        )
        self.retry_release_temperature_c = float(
            thermal_cfg["retry_release_temperature_c"]
        )
        self.contact_hold_s = float(thermal_cfg["contact_hold_s"])
        self.retry_hold_s = float(thermal_cfg["retry_hold_s"])
        self.release_settle_s = float(thermal_cfg["release_settle_s"])
        self.release_lift_m = float(thermal_cfg["release_lift_m"])
        self.travel_clearance_m = float(thermal_cfg["travel_clearance_m"])
        self.handle_grasp_width_m = float(thermal_cfg["handle_grasp_width_m"])
        self.handle_pre_dist_m = float(thermal_cfg["handle_pre_dist_m"])
        self.handle_tool_dir = tuple(
            float(value) for value in thermal_cfg["handle_tool_dir"]
        )
        self.handle_finger_dir = tuple(
            float(value) for value in thermal_cfg["handle_finger_dir"]
        )
        self.handle_alignment_tolerance_rad = float(
            thermal_cfg["handle_alignment_tolerance_rad"]
        )
        self.handle_alignment_timeout_s = float(
            thermal_cfg["handle_alignment_timeout_s"]
        )
        self.middle_grasp_z_m = float(thermal_cfg["middle_grasp_z_m"])
        self.middle_pre_dist_m = float(thermal_cfg["middle_pre_dist_m"])
        self.lower_grasp_z_m = float(thermal_cfg["lower_grasp_z_m"])
        if not (
            0.0
            <= self.first_safe_temperature_c
            < self.retry_release_temperature_c
            < self.first_release_temperature_c
        ):
            raise ValueError(
                "thermal expert requires 0 <= first_safe < retry_release "
                "< first_release"
            )
        if min(
            self.contact_hold_s,
            self.retry_hold_s,
            self.release_settle_s,
            self.release_lift_m,
            self.travel_clearance_m,
            self.handle_grasp_width_m,
            self.handle_pre_dist_m,
            self.handle_alignment_tolerance_rad,
            self.handle_alignment_timeout_s,
            self.middle_pre_dist_m,
            self.middle_grasp_z_m,
            self.lower_grasp_z_m,
        ) <= 0.0:
            raise ValueError("thermal expert timing and handle values must be positive")
        if any(
            len(direction) != 3
            for direction in (
                self.handle_tool_dir,
                self.handle_finger_dir,
            )
        ):
            raise ValueError("grasp approach directions must be 3D vectors")

        self.candidate_names = self._candidate_names()
        self.handle_center_local: np.ndarray | None = None
        self.candidate_index = 0
        self.current_candidate: ThermalGraspCandidate | None = None
        self.contact_pos: np.ndarray | None = None
        self.contact_quat: np.ndarray | None = None
        self.release_pos: np.ndarray | None = None
        self.release_quat: np.ndarray | None = None
        self.retreat_trajectory = None
        self.return_insert_trajectory = None
        self.return_high_trajectory = None
        self.release_lift_trajectory = None
        self.lower_down_trajectory = None
        self.continuous_transition_trajectory = None
        self.reorient_trajectory = None
        self.stage_pre_trajectory = None
        self.transfer_trajectory = None
        self.align_pos: np.ndarray | None = None
        self.rotation_target_quat: np.ndarray | None = None
        self.transition_from = ""
        self.transition_to = ""
        self.first_temperature_c: float | None = None
        self.retry_temperature_c: float | None = None
        self.safe_region: str | None = None
        self.attempts: list[ThermalAttempt] = []
        self._configure_candidate(0)

    def _candidate_names(self) -> tuple[str, ...]:
        initial = str(self.thermal_cfg["rim_region"])
        fallback = [str(value) for value in self.thermal_cfg["fallback_regions"]]
        names: list[str] = []
        for name in (initial, *fallback):
            if name in names:
                continue
            if name not in self.spec.region_order:
                if name == "handle":
                    continue
                raise ValueError(
                    f"thermal fallback region {name!r} is not in object regions "
                    f"{list(self.spec.region_order)}"
                )
            if name not in {"lower", "middle", "upper", "handle"}:
                raise ValueError(
                    f"unsupported thermal grasp region {name!r}; expected a cup wall or handle"
                )
            names.append(name)
        if not names:
            raise ValueError("thermal expert has no grasp candidates")
        return tuple(names)

    def _handle_center(self) -> np.ndarray:
        if self.handle_center_local is not None:
            return self.handle_center_local
        target_cfg = self.bundle.template.target.config
        urdf_path = Path(target_cfg["urdf_path"])
        root = ET.parse(urdf_path).getroot()
        link = root.find("./link[@name='handle']")
        if link is None:
            raise ValueError("handle link is not present in target URDF")
        mesh_element = link.find("./visual/geometry/mesh")
        if mesh_element is None:
            raise ValueError("handle link has no visual mesh")
        mesh_path = urdf_path.parent / str(mesh_element.get("filename"))
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)

        import trimesh
        from scipy.spatial.transform import Rotation

        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        origin = link.find("./visual/origin")
        if origin is not None:
            xyz = np.fromstring(
                origin.get("xyz", "0 0 0"),
                sep=" ",
                dtype=np.float64,
            )
            rpy = np.fromstring(
                origin.get("rpy", "0 0 0"),
                sep=" ",
                dtype=np.float64,
            )
            vertices = Rotation.from_euler("xyz", rpy).apply(vertices) + xyz
        self.handle_center_local = 0.5 * (
            vertices.min(axis=0) + vertices.max(axis=0)
        )
        return self.handle_center_local

    def _candidate(self, region: str) -> ThermalGraspCandidate:
        target_cfg = self.bundle.template.target.config
        if region == "handle":
            local_pos = tuple(float(v) for v in self._handle_center())
            radial = np.array(
                [float(local_pos[0]), float(local_pos[1]), 0.0],
                dtype=np.float64,
            )
            if np.linalg.norm(radial) < 1e-6:
                raise ValueError("handle center is too close to the cup axis")
            insert_dir = tuple(float(v) for v in -radial / np.linalg.norm(radial))
            return ThermalGraspCandidate(
                region=region,
                local_pos=local_pos,
                tool_dir=self.handle_tool_dir,
                finger_dir=self.handle_finger_dir,
                insert_dir=insert_dir,
                pre_dist_m=self.handle_pre_dist_m,
                closed_width_m=self.handle_grasp_width_m,
            )

        if region == str(self.thermal_cfg["rim_region"]):
            local_pos = tuple(float(v) for v in self.spec.probe_pos)
        else:
            lo, hi = target_cfg["region_z_spans"][region]
            z = (
                float(self.thermal_cfg["middle_grasp_z_m"])
                if region == "middle"
                else (
                    float(self.thermal_cfg["lower_grasp_z_m"])
                    if region == "lower"
                    else 0.5 * (float(lo) + float(hi))
                )
            )
            local_pos = (
                0.0,
                float(self.thermal_cfg["rim_offset_m"]),
                float(np.clip(z, float(lo) + 1e-4, float(hi) - 1e-4)),
            )
        if region == "middle":
            tool_dir, finger_dir = self._wall_grasp_directions("middle")
            pre_dist = self.middle_pre_dist_m
            insert_dir = tool_dir
        elif region == "lower":
            tool_dir, finger_dir = self._wall_grasp_directions("lower")
            pre_dist = float(self.thermal_cfg["lower_pre_dist_m"])
            insert_dir = tool_dir
        else:
            tool_dir = (0.0, 0.0, -1.0)
            finger_dir = (0.0, -1.0, 0.0)
            pre_dist = float(self.thermal_cfg["pre_dist_m"])
            insert_dir = (0.0, 0.0, -1.0)
        return ThermalGraspCandidate(
            region=region,
            local_pos=local_pos,
            tool_dir=tool_dir,
            finger_dir=finger_dir,
            insert_dir=insert_dir,
            pre_dist_m=pre_dist,
            closed_width_m=self.body_grasp_width_m,
        )

    def _wall_grasp_directions(
        self,
        region: str,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        center = self._handle_center()
        handle_angle = float(np.arctan2(center[1], center[0]))
        sequence = np.random.SeedSequence(
            [
                int(self.spec.random_seed),
                0 if region == "middle" else 1,
            ]
        )
        jitter = float(
            np.random.default_rng(sequence).uniform(
                -WALL_RADIAL_JITTER_RAD,
                WALL_RADIAL_JITTER_RAD,
            )
        )
        angle = handle_angle + np.pi + jitter
        outward = np.array(
            [np.cos(angle), np.sin(angle), 0.0],
            dtype=np.float64,
        )
        inward = -outward
        tangent = np.array(
            [-np.sin(angle), np.cos(angle), 0.0],
            dtype=np.float64,
        )
        return (
            tuple(float(v) for v in inward),
            tuple(float(v) for v in tangent),
        )

    def _pose_for_candidate(self, candidate: ThermalGraspCandidate) -> ProbePose:
        target_pos, target_quat = self.bundle.target_pose()
        if candidate.region == "handle":
            reference_quat = target_quat
            grasp_pos = target_pos + quat_rotate(
                reference_quat,
                np.asarray(candidate.local_pos, dtype=np.float64),
            )
            base_pose = point_world(
                grasp_pos,
                reference_quat,
                pos_local=(0.0, 0.0, 0.0),
                tool_dir=candidate.tool_dir,
                finger_dir=candidate.finger_dir,
                pre_dist=0.0,
            )
            insert_dir = quat_rotate(
                target_quat,
                np.asarray(candidate.insert_dir, dtype=np.float64),
            )
            insert_dir /= np.linalg.norm(insert_dir)
            self.grasp_yaw_adjustment_rad = 0.0
            return ProbePose(
                pos=base_pose.pos,
                quat=base_pose.quat,
                pre_pos=base_pose.pos - candidate.pre_dist_m * insert_dir,
                approach_dir=insert_dir,
            )

        if candidate.region in {"middle", "lower"}:
            grasp_pos = target_pos + quat_rotate(
                target_quat,
                np.asarray(candidate.local_pos, dtype=np.float64),
            )
            base_pose = point_world(
                grasp_pos,
                target_quat,
                pos_local=(0.0, 0.0, 0.0),
                tool_dir=candidate.tool_dir,
                finger_dir=candidate.finger_dir,
                pre_dist=0.0,
            )
            insert_dir = quat_rotate(
                target_quat,
                np.asarray(candidate.insert_dir, dtype=np.float64),
            )
            insert_dir /= np.linalg.norm(insert_dir)
            self.grasp_yaw_adjustment_rad = 0.0
            return ProbePose(
                pos=base_pose.pos,
                quat=base_pose.quat,
                pre_pos=base_pose.pos - candidate.pre_dist_m * insert_dir,
                approach_dir=insert_dir,
            )

        grasp_pos = target_pos + quat_rotate(
            target_quat,
            np.asarray(candidate.local_pos, dtype=np.float64),
        )
        base_pose = point_world(
            grasp_pos,
            (1.0, 0.0, 0.0, 0.0),
            pos_local=(0.0, 0.0, 0.0),
            tool_dir=candidate.tool_dir,
            finger_dir=candidate.finger_dir,
            pre_dist=0.0,
        )
        handle_direction = quat_rotate(
            target_quat, np.array([-1.0, 0.0, 0.0])
        )
        handle_angle = float(
            np.arctan2(handle_direction[1], handle_direction[0])
        )
        finger_angle = -np.pi / 2
        angle_error = _line_angle_error(finger_angle, handle_angle)
        if abs(angle_error) < self.handle_clearance_rad:
            direction = 1.0 if angle_error >= 0.0 else -1.0
            self.grasp_yaw_adjustment_rad = direction * (
                self.handle_clearance_rad - abs(angle_error)
            )
        else:
            self.grasp_yaw_adjustment_rad = 0.0
        quat = quat_normalize(
            quat_mul(
                yaw_to_quat(self.grasp_yaw_adjustment_rad),
                base_pose.quat,
            )
        )
        insert_dir = quat_rotate(
            target_quat,
            np.asarray(candidate.insert_dir, dtype=np.float64),
        )
        insert_dir /= np.linalg.norm(insert_dir)
        return ProbePose(
            pos=base_pose.pos,
            quat=quat,
            pre_pos=base_pose.pos - candidate.pre_dist_m * insert_dir,
            approach_dir=insert_dir,
        )

    def _configure_candidate(self, index: int) -> None:
        self.candidate_index = int(index)
        region = self.candidate_names[self.candidate_index]
        self.current_candidate = self._candidate(region)
        self.pose = self._pose_for_candidate(self.current_candidate)
        self.width_closed = self.current_candidate.closed_width_m

    def _begin(self) -> None:
        super()._begin()
        self.candidate_index = 0
        self._configure_candidate(0)
        self.first_temperature_c = None
        self.retry_temperature_c = None
        self.safe_region = None
        self.attempts = []

    def _measured_temperature(self) -> float:
        observation = get_policy_observation(self.bundle)
        temperatures = np.asarray(
            observation["fingertip_temp"], dtype=np.float64
        ).reshape(2)
        contact_mask = np.asarray(
            observation["contact_mask"], dtype=bool
        ).reshape(2)
        if not np.any(contact_mask) or not np.all(
            np.isfinite(temperatures[contact_mask])
        ):
            self._fail("temperature_unavailable")
            return float("nan")
        return float(np.max(temperatures[contact_mask]))

    def _handle_alignment_error(self) -> float:
        _, target_quat = self.bundle.target_pose()
        reference_quat = target_quat
        _, hand_quat = tcp_pose(self.bundle)
        hand_axis = quat_rotate(hand_quat, np.array([0.0, 0.0, 1.0]))
        handle_axis = quat_rotate(
            reference_quat,
            np.asarray(self.handle_tool_dir, dtype=np.float64),
        )
        axis_error = float(
            np.arccos(np.clip(abs(hand_axis @ handle_axis), -1.0, 1.0))
        )
        hand_finger = quat_rotate(hand_quat, np.array([0.0, 1.0, 0.0]))
        handle_finger = quat_rotate(
            reference_quat,
            np.asarray(self.handle_finger_dir, dtype=np.float64),
        )
        finger_error = float(
            np.arccos(np.clip(abs(hand_finger @ handle_finger), -1.0, 1.0))
        )
        return max(axis_error, finger_error)

    @staticmethod
    def _handle_reference_quat(target_quat: np.ndarray) -> np.ndarray:
        forward = quat_rotate(
            target_quat,
            np.array([1.0, 0.0, 0.0]),
        )
        return yaw_to_quat(float(np.arctan2(forward[1], forward[0])))

    @staticmethod
    def _vertical_tool_quat(pos: np.ndarray) -> np.ndarray:
        return point_world(
            pos,
            (1.0, 0.0, 0.0, 0.0),
            pos_local=(0.0, 0.0, 0.0),
            tool_dir=(0.0, 0.0, -1.0),
            finger_dir=(0.0, -1.0, 0.0),
            pre_dist=0.0,
        ).quat

    def _record_attempt(self, action: str) -> None:
        candidate = self.current_candidate
        if candidate is None or self.first_temperature_c is None:
            raise RuntimeError("thermal attempt has no candidate or first reading")
        self.attempts.append(
            ThermalAttempt(
                region=candidate.region,
                first_temperature_c=float(self.first_temperature_c),
                retry_temperature_c=(
                    None
                    if self.retry_temperature_c is None
                    else float(self.retry_temperature_c)
                ),
                action=action,
            )
        )

    def _start_lift(self, action: str) -> None:
        self._record_attempt(action)
        if self.current_candidate is None:
            raise RuntimeError("thermal lift has no current candidate")
        self.safe_region = self.current_candidate.region
        self._plan_lift()
        self._set_phase("LIFT")

    def _next_region(self, action: str) -> None:
        self._record_attempt(action)
        if self.candidate_index + 1 >= len(self.candidate_names):
            self._fail("unsafe_regions_exhausted")
            return
        if self.current_candidate is None:
            self._fail("transition_source_missing")
            return
        self.transition_from = self.current_candidate.region
        self.transition_to = self.candidate_names[self.candidate_index + 1]
        self.release_pos, self.release_quat = tcp_pose(self.bundle)
        self._set_phase("RELEASE")

    def _plan_retreat(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target = np.asarray(start_pos, dtype=np.float64).copy()
        target[2] += self.travel_clearance_m
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.retreat_trajectory = self.controller.plan_joint_trajectory(
            (
                (start_pos, start_quat),
                (target, start_quat),
            ),
            initial_arm_q=arm_q,
        )

    def _plan_return_insert(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        if self.current_candidate is None:
            raise RuntimeError("return-to-insert has no current candidate")
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.return_insert_trajectory = self.controller.plan_joint_trajectory(
            ((start_pos, start_quat), (self.pose.pre_pos, start_quat)),
            initial_arm_q=arm_q,
        )

    def _plan_release_lift(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target = np.asarray(start_pos, dtype=np.float64).copy()
        target[2] += self.release_lift_m
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.release_lift_trajectory = self.controller.plan_joint_trajectory(
            ((start_pos, start_quat), (target, start_quat)),
            initial_arm_q=arm_q,
        )

    def _plan_return_high(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target_pos, _ = self.bundle.target_pose()
        target_cfg = self.bundle.template.target.config
        safe_z = (
            float(target_pos[2])
            + float(target_cfg["aabb_max_m"][2])
            + self.travel_clearance_m
        )
        target = np.array(
            [float(start_pos[0]), float(start_pos[1]), safe_z],
            dtype=np.float64,
        )
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.return_high_trajectory = self.controller.plan_joint_trajectory(
            ((start_pos, start_quat), (target, start_quat)),
            initial_arm_q=arm_q,
        )

    def _plan_lower_down(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target = np.asarray(start_pos, dtype=np.float64).copy()
        target[2] = float(self.pose.pos[2])
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.lower_down_trajectory = self.controller.plan_joint_trajectory(
            ((start_pos, start_quat), (target, start_quat)),
            initial_arm_q=arm_q,
        )

    def _plan_transfer(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.transfer_trajectory = self.controller.plan_joint_trajectory(
            (
                (start_pos, start_quat),
                (self.pose.pre_pos, self.pose.quat),
            ),
            initial_arm_q=arm_q,
        )

    def _plan_stage_pre(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target_pos, _ = self.bundle.target_pose()
        target_cfg = self.bundle.template.target.config
        safe_z = max(
            float(self.pose.pre_pos[2]),
            float(target_pos[2])
            + float(target_cfg["aabb_max_m"][2])
            + self.travel_clearance_m,
        )
        stage_pos = np.array(
            [
                float(self.pose.pre_pos[0]),
                float(self.pose.pre_pos[1]),
                safe_z,
            ],
            dtype=np.float64,
        )
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.stage_pre_trajectory = self.controller.plan_joint_trajectory(
            (
                (start_pos, start_quat),
                (stage_pos, self.pose.quat),
            ),
            initial_arm_q=arm_q,
        )

    def _plan_reorient(self, target_quat: np.ndarray | None = None) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        target_quat = (
            np.asarray(self.pose.quat, dtype=np.float64)
            if target_quat is None
            else np.asarray(target_quat, dtype=np.float64)
        )
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        positions, quaternions = interpolate_waypoints(
            (
                (start_pos, start_quat),
                (start_pos, target_quat),
            ),
            max_pos_step=self.controller.max_pos_step,
            max_rot_step=self.controller.max_rot_step,
        )
        robot = self.bundle.robot
        q_all, error = robot.inverse_kinematics(
            link=robot.get_link(self.bundle.hand_link_name),
            pos=start_pos,
            quat=target_quat,
            local_point=self.controller.tcp_offset,
            init_qpos=self.bundle.joint_state(),
            respect_joint_limit=True,
            max_samples=self.controller.max_samples,
            max_solver_iters=self.controller.max_iters,
            damping=self.controller.damping,
            max_step_size=self.controller.ik_step,
            seed=0,
            dofs_idx_local=self.controller.arm_dofs,
            return_error=True,
        )
        q_goal = np.asarray(q_all.detach().cpu(), dtype=np.float64).reshape(-1)
        q_goal = q_goal[self.controller.arm_dofs]
        if not np.all(np.isfinite(q_goal)) or not np.all(
            np.isfinite(np.asarray(error.detach().cpu()))
        ):
            raise RuntimeError("thermal reorient target IK produced non-finite values")
        q_start = np.asarray(arm_q, dtype=np.float64).copy()
        joint_path = []
        for index in range(len(positions)):
            t = 1.0 if len(positions) == 1 else index / (len(positions) - 1)
            blend = t * t * (3.0 - 2.0 * t)
            joint_path.append(q_start + blend * (q_goal - q_start))
        hold_steps = 20
        positions = np.vstack(
            [positions, np.repeat(positions[-1:], hold_steps, axis=0)]
        )
        quaternions = np.vstack(
            [quaternions, np.repeat(quaternions[-1:], hold_steps, axis=0)]
        )
        joint_path.extend([q_goal.copy() for _ in range(hold_steps)])
        self.reorient_trajectory = JointTrajectory(
            positions=positions,
            quaternions=quaternions,
            arm_q=np.asarray(joint_path, dtype=np.float64),
        )

    def _plan_upper_handle_transition(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        release_pre = np.asarray(self.pose.pre_pos, dtype=np.float64).copy()
        self._configure_candidate(self.candidate_index + 1)
        target_pos, _ = self.bundle.target_pose()
        target_cfg = self.bundle.template.target.config
        safe_z = (
            float(target_pos[2])
            + float(target_cfg["aabb_max_m"][2])
            + self.travel_clearance_m
        )
        lifted_pos = start_pos.copy()
        lifted_pos[2] += self.release_lift_m
        upper_high = release_pre.copy()
        upper_high[2] = max(float(upper_high[2]), safe_z)
        vertical_quat = self._vertical_tool_quat(upper_high)
        handle_high = np.array(
            [
                float(self.pose.pre_pos[0]),
                float(self.pose.pre_pos[1]),
                safe_z,
            ],
            dtype=np.float64,
        )
        waypoints = [
            (start_pos, start_quat),
            (lifted_pos, start_quat),
            (release_pre, start_quat),
            (upper_high, start_quat),
            (upper_high, vertical_quat),
            (upper_high, self.pose.quat),
            (handle_high, self.pose.quat),
            (self.pose.pre_pos, self.pose.quat),
            (self.pose.pos, self.pose.quat),
        ]
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.continuous_transition_trajectory = (
            self.controller.plan_joint_trajectory(
                waypoints,
                initial_arm_q=arm_q,
            )
        )

    def _plan_handle_middle_transition(self) -> None:
        start_pos, start_quat = tcp_pose(self.bundle)
        if self.current_candidate is None:
            raise RuntimeError("handle-to-middle transition has no source candidate")
        handle_pre = np.asarray(self.pose.pre_pos, dtype=np.float64).copy()
        lifted_pos = start_pos.copy()
        lifted_pos[2] += self.release_lift_m

        self._configure_candidate(self.candidate_index + 1)
        target_pos, _ = self.bundle.target_pose()
        target_cfg = self.bundle.template.target.config
        safe_z = (
            float(target_pos[2])
            + float(target_cfg["aabb_max_m"][2])
            + self.travel_clearance_m
        )
        handle_high = np.array(
            [float(handle_pre[0]), float(handle_pre[1]), safe_z],
            dtype=np.float64,
        )
        middle_high = np.array(
            [
                float(self.pose.pre_pos[0]),
                float(self.pose.pre_pos[1]),
                safe_z,
            ],
            dtype=np.float64,
        )
        vertical_quat = self._vertical_tool_quat(handle_high)
        waypoints = [
            (start_pos, start_quat),
            (lifted_pos, start_quat),
            (handle_pre, start_quat),
            (handle_high, start_quat),
            (handle_high, vertical_quat),
            (handle_high, self.pose.quat),
            (middle_high, self.pose.quat),
            (self.pose.pre_pos, self.pose.quat),
            (self.pose.pos, self.pose.quat),
        ]
        arm_q = self.bundle.joint_state()[self.bundle.arm_dofs]
        self.continuous_transition_trajectory = (
            self.controller.plan_joint_trajectory(
                waypoints,
                initial_arm_q=arm_q,
            )
        )

    def _command(self) -> None:
        if self.phase in {"APPROACH", "DESCEND", "CLOSE", "LIFT", "LIFT_HOLD"}:
            super()._command()
            return
        if self.phase == "TARGET_ALIGN":
            if self.align_pos is None:
                raise RuntimeError("target alignment started without a safe pose")
            self.last_command = self.controller.hold(
                self.align_pos,
                self.pose.quat,
                closed_width=self.width_open,
            )
            return
        if self.phase in {"CONTACT_SETTLE", "THERMAL_RETRY"}:
            if self.contact_pos is None or self.contact_quat is None:
                raise RuntimeError("thermal hold started without a contact pose")
            self.last_command = self.controller.hold(
                self.contact_pos,
                self.contact_quat,
                closed_width=self.width_closed,
            )
            return
        if self.phase == "RELEASE":
            if self.release_pos is None or self.release_quat is None:
                raise RuntimeError("thermal release started without a pose")
            self.last_command = self.controller.hold(
                self.release_pos,
                self.release_quat,
                closed_width=self.width_open,
            )
            return
        if self.phase == "CONTINUOUS_TRANSITION":
            if self.continuous_transition_trajectory is None:
                raise RuntimeError(
                    "upper-to-handle trajectory was not planned"
                )
            self.last_command = self.controller.lift_trajectory(
                self.continuous_transition_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "RETREAT":
            if self.retreat_trajectory is None:
                raise RuntimeError("thermal retreat trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.retreat_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "RETURN_INSERT":
            if self.return_insert_trajectory is None:
                raise RuntimeError("return-to-insert trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.return_insert_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "RETURN_HIGH":
            if self.return_high_trajectory is None:
                raise RuntimeError("return-high trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.return_high_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase in {"ROTATE_VERTICAL", "ROTATE_TARGET"}:
            if (
                self.align_pos is None
                or self.rotation_target_quat is None
            ):
                raise RuntimeError("target rotation started without a safe pose")
            self.last_command = self.controller.hold(
                self.align_pos,
                self.rotation_target_quat,
                closed_width=self.width_open,
            )
            return
        if self.phase == "RELEASE_UP":
            if self.release_lift_trajectory is None:
                raise RuntimeError("release-lift trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.release_lift_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "LOWER_DOWN":
            if self.lower_down_trajectory is None:
                raise RuntimeError("lower-down trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.lower_down_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "REORIENT":
            if self.reorient_trajectory is None:
                raise RuntimeError("thermal reorient trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.reorient_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "STAGE_PRE":
            if self.stage_pre_trajectory is None:
                raise RuntimeError("thermal stage-pre trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.stage_pre_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )
            return
        if self.phase == "TRANSFER":
            if self.transfer_trajectory is None:
                raise RuntimeError("thermal transfer trajectory was not planned")
            self.last_command = self.controller.lift_trajectory(
                self.transfer_trajectory,
                self.trajectory_cursor,
                closed_width=self.width_open,
            )

    def _update(self, normal: np.ndarray, touching: np.ndarray) -> None:
        self.peak_force = max(self.peak_force, float(normal.max(initial=0.0)))

        if self.phase == "APPROACH" and self.current_candidate is not None:
            if self.current_candidate.region in {"handle", "middle", "lower"}:
                if self.controller.at_pose(
                    self.pose.pre_pos,
                    self.pose.quat,
                    pos_tol=0.01,
                    rot_tol=0.0872665,
                ):
                    self._plan_descend()
                    self._set_phase("DESCEND")
                elif self.phase_steps * self.dt >= APPROACH_TIMEOUT_S:
                    self._fail("approach_tracking_error")
                return
            super()._update(normal, touching)
            return

        if self.phase == "DESCEND":
            super()._update(normal, touching)
            return

        if self.phase == "TARGET_ALIGN":
            _, hand_quat = tcp_pose(self.bundle)
            orientation_error = float(
                np.linalg.norm(
                    quat_error_rotvec(self.pose.quat, hand_quat)
                )
            )
            if orientation_error <= self.handle_alignment_tolerance_rad:
                self._plan_stage_pre()
                self._set_phase("STAGE_PRE")
            elif (
                self.phase_steps * self.dt
                >= self.handle_alignment_timeout_s
            ):
                self._fail("target_alignment_timeout")
            return

        if self.phase == "CLOSE":
            self.contact_count = (
                self.contact_count + 1 if bool(np.all(touching)) else 0
            )
            if self.contact_count >= GRASP_CONTACT_STEPS:
                self.contact_pos, self.contact_quat = tcp_pose(self.bundle)
                self.first_temperature_c = None
                self.retry_temperature_c = None
                self._set_phase("CONTACT_SETTLE")
                return
            if self.phase_steps * self.dt >= GRASP_TIMEOUT_S:
                self._fail(
                    f"{self.current_candidate.region}_grasp_timeout"
                    if self.current_candidate is not None
                    else "grasp_timeout"
                )
            return

        if self.phase == "CONTACT_SETTLE":
            if self.phase_steps * self.dt < self.contact_hold_s:
                return
            temperature = self._measured_temperature()
            if not np.isfinite(temperature):
                return
            self.first_temperature_c = temperature
            action = first_temperature_action(
                temperature,
                first_safe_temperature_c=self.first_safe_temperature_c,
                first_release_temperature_c=(
                    self.first_release_temperature_c
                ),
            )
            if action == "lift":
                self._start_lift("lift_after_first_check")
            elif action == "next_region":
                self._next_region("next_region_after_first_check")
            else:
                self._set_phase("THERMAL_RETRY")
            return

        if self.phase == "THERMAL_RETRY":
            if self.phase_steps * self.dt < self.retry_hold_s:
                return
            temperature = self._measured_temperature()
            if not np.isfinite(temperature):
                return
            self.retry_temperature_c = temperature
            action = retry_temperature_action(
                temperature,
                retry_release_temperature_c=(
                    self.retry_release_temperature_c
                ),
            )
            if action == "lift":
                self._start_lift("lift_after_retry")
            else:
                self._next_region("next_region_after_retry")
            return

        if self.phase == "LIFT":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.lift_trajectory):
                self._set_phase("LIFT_HOLD")
            return

        if self.phase == "LIFT_HOLD":
            lifted = (
                float(self.bundle.target_pose()[0][2]) - self.initial_target_z
            )
            if lifted >= self.required_lift_height_m:
                self.lift_hold_steps += 1
                if self.lift_hold_steps * self.dt >= 0.3:
                    self._set_phase("DONE")
                return
            if self.phase_steps * self.dt >= 3.0:
                self._fail("target_not_lifted")
            return

        if self.phase == "RELEASE":
            if self.phase_steps * self.dt >= self.release_settle_s:
                if (
                    self.transition_from == "upper"
                    and self.transition_to == "handle"
                ):
                    try:
                        self._plan_upper_handle_transition()
                    except RuntimeError as exc:
                        self._fail(
                            f"upper_handle_planning_error:{exc}"
                        )
                        return
                    self._set_phase("CONTINUOUS_TRANSITION")
                elif (
                    self.transition_from == "handle"
                    and self.transition_to == "middle"
                ):
                    try:
                        self._plan_handle_middle_transition()
                    except RuntimeError as exc:
                        self._fail(
                            f"handle_middle_planning_error:{exc}"
                        )
                        return
                    self._set_phase("CONTINUOUS_TRANSITION")
                elif (
                    self.transition_from == "middle"
                    and self.transition_to == "lower"
                ):
                    self._configure_candidate(self.candidate_index + 1)
                    self._plan_lower_down()
                    self._set_phase("LOWER_DOWN")
                else:
                    self._plan_release_lift()
                    self._set_phase("RELEASE_UP")
            return

        if self.phase == "RELEASE_UP":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.release_lift_trajectory):
                self._plan_return_insert()
                self._set_phase("RETURN_INSERT")
            return

        if self.phase == "CONTINUOUS_TRANSITION":
            self.trajectory_cursor += 1
            if (
                self.trajectory_cursor
                >= len(self.continuous_transition_trajectory)
            ):
                self.contact_count = 0
                self._set_phase("CLOSE")
            return

        if self.phase == "RETURN_INSERT":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.return_insert_trajectory):
                self._plan_return_high()
                self._set_phase("RETURN_HIGH")
            return

        if self.phase == "RETURN_HIGH":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.return_high_trajectory):
                self._configure_candidate(self.candidate_index + 1)
                self.align_pos, _ = tcp_pose(self.bundle)
                self.rotation_target_quat = self._vertical_tool_quat(
                    self.align_pos
                )
                self._set_phase("ROTATE_VERTICAL")
            return

        if self.phase == "ROTATE_VERTICAL":
            _, hand_quat = tcp_pose(self.bundle)
            error = float(
                np.linalg.norm(
                    quat_error_rotvec(
                        self.rotation_target_quat,
                        hand_quat,
                    )
                )
            )
            if error <= self.handle_alignment_tolerance_rad:
                self.rotation_target_quat = np.asarray(
                    self.pose.quat,
                    dtype=np.float64,
                )
                self._set_phase("ROTATE_TARGET")
            elif (
                self.phase_steps * self.dt
                >= self.handle_alignment_timeout_s
            ):
                self._fail("vertical_alignment_timeout")
            return

        if self.phase == "ROTATE_TARGET":
            _, hand_quat = tcp_pose(self.bundle)
            error = float(
                np.linalg.norm(
                    quat_error_rotvec(
                        self.rotation_target_quat,
                        hand_quat,
                    )
                )
            )
            if error <= self.handle_alignment_tolerance_rad:
                self._plan_stage_pre()
                self._set_phase("STAGE_PRE")
            elif (
                self.phase_steps * self.dt
                >= self.handle_alignment_timeout_s
            ):
                self._fail("target_alignment_timeout")
            return

        if self.phase == "STAGE_PRE":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.stage_pre_trajectory):
                self._plan_transfer()
                self._set_phase("TRANSFER")
            return

        if self.phase == "TRANSFER":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.transfer_trajectory):
                self._set_phase("APPROACH")
            return

        if self.phase == "LOWER_DOWN":
            self.trajectory_cursor += 1
            if self.trajectory_cursor >= len(self.lower_down_trajectory):
                self.contact_count = 0
                self._set_phase("CLOSE")

    def run(self, on_sample=None, on_control=None) -> ThermalLiftOutcome:
        base = super().run(on_sample=on_sample, on_control=on_control)
        return ThermalLiftOutcome(
            **asdict(base),
            safe_region=self.safe_region,
            attempts=tuple(self.attempts),
        )


__all__ = [
    "LiftThermalExpert",
    "ThermalAttempt",
    "ThermalGraspCandidate",
    "ThermalLiftOutcome",
    "first_temperature_action",
    "retry_temperature_action",
]
