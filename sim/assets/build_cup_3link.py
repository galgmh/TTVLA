#!/usr/bin/env python3
"""生成无柄三段式杯子资产（``sim/assets/cup_3link``）。

杯子沿高度三等分，link 顺序与热区顺序均为 ``lower``、``middle``、
``upper``。所有 link 共用作者坐标系：原点位于杯底中心，+z 沿杯轴。
三个 link 通过两个固定关节连接：

    lower --> middle --> upper

默认尺寸为半径 0.025 m、高度 0.060 m。壁厚、杯底厚度和总质量沿用
``cup_4link`` 资产，分别由 ``--wall``、``--bottom`` 和 ``--mass`` 控制。

    python -m sim.assets.build_cup_3link
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ASSET_VERSION = "cup3link-v1"
REGION_ORDER = ["lower", "middle", "upper"]


def _ring(radius: float, z: float, n: int) -> np.ndarray:
    """返回 z 平面上的等分圆环顶点。"""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack(
        [
            radius * np.cos(angles),
            radius * np.sin(angles),
            np.full(n, z, dtype=np.float64),
        ]
    )


def _bridge(off_a: int, off_b: int, n: int) -> list[list[int]]:
    """连接两个等分圆环，并给每个四边形生成两个三角形。"""
    faces: list[list[int]] = []
    for k in range(n):
        k2 = (k + 1) % n
        a0, a1 = off_a + k, off_a + k2
        b0, b1 = off_b + k, off_b + k2
        faces.append([a0, a1, b1])
        faces.append([a0, b1, b0])
    return faces


def _fan(apex: int, off: int, n: int, *, reverse: bool) -> list[list[int]]:
    """以轴心点为顶点的三角扇。"""
    faces: list[list[int]] = []
    for k in range(n):
        k2 = (k + 1) % n
        faces.append([apex, off + k2, off + k] if reverse else [apex, off + k, off + k2])
    return faces


def body_mesh(radius: float, height: float, wall: float, bottom: float, n: int):
    """生成开口朝上、封闭的中空杯体。"""
    verts = [
        np.array([0.0, 0.0, 0.0]),
        _ring(radius, 0.0, n),
        _ring(radius, height, n),
        _ring(radius - wall, height, n),
        _ring(radius - wall, bottom, n),
        np.array([0.0, 0.0, bottom]),
    ]
    vertices = np.vstack(verts)
    outer_bottom = 1
    outer_top = 1 + n
    inner_top = 1 + 2 * n
    inner_bottom = 1 + 3 * n
    inner_bottom_center = 1 + 4 * n

    faces: list[list[int]] = []
    faces += _fan(0, outer_bottom, n, reverse=True)
    faces += _bridge(outer_bottom, outer_top, n)
    faces += _bridge(outer_top, inner_top, n)
    faces += _bridge(inner_top, inner_bottom, n)
    faces += _fan(inner_bottom_center, inner_bottom, n, reverse=False)
    return vertices, np.asarray(faces, dtype=np.int64)


def tube_mesh(radius: float, wall: float, z0: float, z1: float, n: int):
    """生成两个 z 平面之间、两端封盖的杯壁环形管。"""
    inner_radius = radius - wall
    vertices = np.vstack(
        [
            _ring(radius, z0, n),
            _ring(radius, z1, n),
            _ring(inner_radius, z1, n),
            _ring(inner_radius, z0, n),
        ]
    )
    faces: list[list[int]] = []
    faces += _bridge(0, n, n)
    faces += _bridge(n, 2 * n, n)
    faces += _bridge(2 * n, 3 * n, n)
    faces += _bridge(3 * n, 0, n)
    return vertices, np.asarray(faces, dtype=np.int64)


def _repair(vertices: np.ndarray, faces: np.ndarray):
    """构建 trimesh、焊接重复顶点并修正法线。"""
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _check(name: str, mesh) -> None:
    if not mesh.is_watertight:
        raise SystemExit(f"{name}：网格不封闭，引擎需要闭合实体")
    if mesh.volume <= 0.0:
        raise SystemExit(f"{name}：体积非正（{mesh.volume:.3e} m^3）")


def _print_part(name: str, mesh) -> None:
    lo, hi = mesh.bounds
    print(
        f"  {name:<8} 面 {len(mesh.faces):<5} 封闭 {str(mesh.is_watertight):<5} "
        f"体积 {mesh.volume * 1e6:9.3f} cm^3  z [{lo[2]:.4f}, {hi[2]:.4f}]"
    )


def _inertial_xml(mesh, mass: float) -> str:
    """根据网格的自身质心质量属性生成 URDF ``<inertial>``。"""
    mesh.density = float(mass) / float(mesh.volume)
    props = mesh.mass_properties
    if not np.isclose(float(props.mass), float(mass), rtol=1e-9, atol=0.0):
        raise SystemExit(
            f"mass_properties 返回 {float(props.mass):.9e} kg，"
            f"期望 {float(mass):.9e} kg"
        )

    center_of_mass = np.asarray(props.center_mass, dtype=np.float64).reshape(3)
    inertia = np.asarray(props.inertia, dtype=np.float64).reshape(3, 3)
    eigenvalues = np.linalg.eigvalsh(inertia)
    if eigenvalues.min() <= 0.0:
        raise SystemExit(
            f"绕质心的惯量不正定（最小特征值 {eigenvalues.min():.3e}）"
        )

    def fmt(value: float) -> str:
        return f"{float(value):.9g}"

    return (
        "    <inertial>\n"
        f'      <origin xyz="{fmt(center_of_mass[0])} {fmt(center_of_mass[1])} '
        f'{fmt(center_of_mass[2])}" rpy="0 0 0"/>\n'
        f'      <mass value="{fmt(mass)}"/>\n'
        f'      <inertia ixx="{fmt(inertia[0, 0])}" ixy="{fmt(inertia[0, 1])}" '
        f'ixz="{fmt(inertia[0, 2])}" iyy="{fmt(inertia[1, 1])}" '
        f'iyz="{fmt(inertia[1, 2])}" izz="{fmt(inertia[2, 2])}"/>\n'
        "    </inertial>\n"
    )


def _link_xml(name: str, mesh_file: str, inertial: str) -> str:
    return (
        f'  <link name="{name}">\n'
        f"{inertial}"
        "    <visual>\n"
        '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        f'      <geometry><mesh filename="{mesh_file}"/></geometry>\n'
        "    </visual>\n"
        "    <collision>\n"
        '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        f'      <geometry><mesh filename="{mesh_file}"/></geometry>\n'
        "    </collision>\n"
        "  </link>\n"
    )


def _joint_xml(name: str, parent: str, child: str) -> str:
    return (
        f'  <joint name="{name}" type="fixed">\n'
        f'    <parent link="{parent}"/>\n'
        f'    <child link="{child}"/>\n'
        '    <origin xyz="0 0 0" rpy="0 0 0"/>\n'
        "  </joint>\n"
    )


def _write_urdf(
    path: Path,
    parts: list[tuple[str, str, str, object, float]],
) -> None:
    xml = '<?xml version="1.0"?>\n<robot name="cup_3link">\n'
    for name, visual, collision, mesh, mass in parts:
        xml += _link_xml(name, visual, _inertial_xml(mesh, mass))
        if visual != collision:
            raise ValueError("三 link 杯子不使用独立碰撞代理")
    xml += _joint_xml("lower_middle", "lower", "middle")
    xml += _joint_xml("middle_upper", "middle", "upper")
    xml += "</robot>\n"
    path.write_text(xml, encoding="utf-8")

    root = ET.fromstring(path.read_text(encoding="utf-8"))
    links = [element.get("name") for element in root.findall("link")]
    if links != REGION_ORDER:
        raise SystemExit(f"{path}：link 顺序应为 {REGION_ORDER}，实为 {links}")
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            geometry = link.find(f"{tag}/geometry/mesh")
            if geometry is None or not (path.parent / geometry.get("filename")).is_file():
                raise SystemExit(f"{path}：{link.get('name')} 的 {tag} 网格不存在")
    print(f"写出 {path}")


def _write_manifest(
    path: Path,
    *,
    asset_version: str,
    urdf_name: str,
    z_spans: dict[str, list[float]],
    mass_kg: float,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
) -> None:
    document = {
        "asset_version": asset_version,
        "urdf_file": urdf_name,
        "region_order": list(REGION_ORDER),
        "regions": {
            name: {
                "link": name,
                "z_span_m": [
                    round(float(z_spans[name][0]), 12),
                    round(float(z_spans[name][1]), 12),
                ],
            }
            for name in REGION_ORDER
        },
        "link_names": list(REGION_ORDER),
        # 杯子轴对称；保留与 cup_4link 相同的作者到世界旋转约定。
        "base_euler_deg": [0.0, 0.0, 90.0],
        "mass_kg": float(mass_kg),
        "aabb_min_m": [float(value) for value in aabb_min],
        "aabb_max_m": [float(value) for value in aabb_max],
    }
    path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    print(f"写出 {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="sim/assets/cup_3link", help="资产目录")
    parser.add_argument("--radius", type=float, default=0.025, help="杯体外半径 (m)")
    parser.add_argument("--height", type=float, default=0.060, help="杯体高度 (m)")
    parser.add_argument("--wall", type=float, default=0.005, help="壁厚 (m)")
    parser.add_argument("--bottom", type=float, default=0.007, help="杯底厚度 (m)")
    parser.add_argument("--body-segments", type=int, default=96, help="圆周分段数")
    parser.add_argument("--mass", type=float, default=0.22, help="URDF 总质量 (kg)")
    parser.add_argument("--asset-version", default=ASSET_VERSION)
    args = parser.parse_args()

    if args.radius <= args.wall:
        parser.error("--radius 必须大于 --wall")
    if args.height <= args.bottom:
        parser.error("--height 必须大于 --bottom")
    if args.body_segments < 8:
        parser.error("--body-segments 至少为 8")
    if args.mass <= 0.0:
        parser.error("--mass 必须为正数")

    out_dir = Path(args.out).expanduser().resolve()
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    cup = _repair(
        *body_mesh(
            args.radius,
            args.height,
            args.wall,
            args.bottom,
            args.body_segments,
        )
    )

    h1 = args.height / 3.0
    h2 = 2.0 * args.height / 3.0
    lower = _repair(
        *body_mesh(args.radius, h1, args.wall, args.bottom, args.body_segments)
    )
    middle = _repair(
        *tube_mesh(args.radius, args.wall, h1, h2, args.body_segments)
    )
    upper = _repair(
        *tube_mesh(args.radius, args.wall, h2, args.height, args.body_segments)
    )
    parts = {"lower": lower, "middle": middle, "upper": upper}
    for name, mesh in [("cup", cup), *parts.items()]:
        _check(name, mesh)
        _print_part(name, mesh)

    split_volume = sum(float(mesh.volume) for mesh in parts.values())
    if not np.isclose(split_volume, float(cup.volume), rtol=1e-6, atol=1e-12):
        raise SystemExit(
            f"分段体积 {split_volume:.9e} != 合并体 {float(cup.volume):.9e} m^3"
        )
    part_lo = np.min([mesh.bounds[0] for mesh in parts.values()], axis=0)
    part_hi = np.max([mesh.bounds[1] for mesh in parts.values()], axis=0)
    if not (
        np.allclose(part_lo, cup.bounds[0])
        and np.allclose(part_hi, cup.bounds[1])
    ):
        raise SystemExit(
            f"分段 AABB {part_lo}/{part_hi} != 合并体 {cup.bounds[0]}/{cup.bounds[1]}"
        )

    files = {
        "lower": "meshes/lower.obj",
        "middle": "meshes/middle.obj",
        "upper": "meshes/upper.obj",
    }
    cup.export(mesh_dir / "cup.obj")
    for name, relative_path in files.items():
        parts[name].export(out_dir / relative_path)

    masses = [
        args.mass * float(parts[name].volume) / split_volume
        for name in REGION_ORDER
    ]
    _write_urdf(
        out_dir / "cup_3link.urdf",
        [
            (name, files[name], files[name], parts[name], mass)
            for name, mass in zip(REGION_ORDER, masses)
        ],
    )
    _write_manifest(
        out_dir / "manifest.yaml",
        asset_version=args.asset_version,
        urdf_name="cup_3link.urdf",
        z_spans={
            "lower": [0.0, h1],
            "middle": [h1, h2],
            "upper": [h2, args.height],
        },
        mass_kg=sum(masses),
        aabb_min=cup.bounds[0],
        aabb_max=cup.bounds[1],
    )

    print(f"  分界       ：z = {h1:.6f} / {h2:.6f} m")
    print(
        "  质量       ："
        + "  ".join(f"{name} {mass * 1e3:.3f} g" for name, mass in zip(REGION_ORDER, masses))
        + f"  （合计 {sum(masses) * 1e3:.3f} g）"
    )
    print(f"  AABB       ：{np.round(cup.bounds[0], 6)} .. {np.round(cup.bounds[1], 6)} m")


if __name__ == "__main__":
    main()
