#!/usr/bin/env python3
"""校验无柄三段式杯子资产（``sim/assets/cup_3link``）。"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

REGION_ORDER = ["lower", "middle", "upper"]
MANIFEST_KEYS = {
    "asset_version",
    "urdf_file",
    "region_order",
    "regions",
    "link_names",
    "base_euler_deg",
    "mass_kg",
    "aabb_min_m",
    "aabb_max_m",
}


def _load_mesh(path: Path):
    import trimesh

    return trimesh.load(path, force="mesh", process=False)


def validate(asset_dir: Path) -> list[str]:
    issues: list[str] = []
    manifest_path = asset_dir / "manifest.yaml"
    if not manifest_path.is_file():
        return [f"缺少清单：{manifest_path}"]

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return [f"清单不是字典：{manifest_path}"]
    if set(manifest) != MANIFEST_KEYS:
        issues.append(
            f"清单键不匹配：缺少 {sorted(MANIFEST_KEYS - set(manifest))}，"
            f"多出 {sorted(set(manifest) - MANIFEST_KEYS)}"
        )
    if manifest.get("region_order") != REGION_ORDER:
        issues.append(f"region_order 必须是 {REGION_ORDER}")
    if manifest.get("link_names") != REGION_ORDER:
        issues.append(f"link_names 必须是 {REGION_ORDER}")
    if manifest.get("base_euler_deg") != [0.0, 0.0, 90.0]:
        issues.append("base_euler_deg 必须是 [0, 0, 90]")

    regions = manifest.get("regions", {})
    if set(regions) != set(REGION_ORDER):
        issues.append(f"regions 键必须是 {REGION_ORDER}")
    else:
        for name in REGION_ORDER:
            entry = regions[name]
            if set(entry) != {"link", "z_span_m"}:
                issues.append(f"regions.{name} 字段不匹配")
            elif entry["link"] != name:
                issues.append(f"regions.{name}.link 必须是 {name}")
            span = entry["z_span_m"]
            if len(span) != 2 or float(span[0]) >= float(span[1]):
                issues.append(f"regions.{name}.z_span_m 必须是递增区间")

    urdf_path = asset_dir / str(manifest.get("urdf_file", ""))
    if not urdf_path.is_file():
        issues.append(f"缺少 URDF：{urdf_path}")
        return issues

    root = ET.parse(urdf_path).getroot()
    links = [element.get("name") for element in root.findall("link")]
    if links != REGION_ORDER:
        issues.append(f"URDF link 顺序必须是 {REGION_ORDER}，实为 {links}")
    joints = [
        (
            element.get("name"),
            element.get("type"),
            element.find("parent").get("link"),
            element.find("child").get("link"),
        )
        for element in root.findall("joint")
    ]
    expected_joints = [
        ("lower_middle", "fixed", "lower", "middle"),
        ("middle_upper", "fixed", "middle", "upper"),
    ]
    if joints != expected_joints:
        issues.append(f"URDF 关节应为 {expected_joints}，实为 {joints}")

    meshes: dict[str, tuple[Path, object]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        for tag in ("visual", "collision"):
            geometry = link.find(f"{tag}/geometry/mesh")
            if geometry is None:
                issues.append(f"{name} 缺少 {tag} 网格")
                continue
            path = urdf_path.parent / geometry.get("filename")
            if not path.is_file():
                issues.append(f"{name} 的 {tag} 网格不存在：{path}")
                continue
            meshes[f"{name}:{tag}"] = (path, _load_mesh(path))

    for key, (path, mesh) in meshes.items():
        if not mesh.is_watertight:
            issues.append(f"{key} ({path.name}) 不封闭")
        if float(mesh.volume) <= 0.0:
            issues.append(f"{key} ({path.name}) 体积非正")

    union_path = asset_dir / "meshes" / "cup.obj"
    if not union_path.is_file():
        issues.append(f"缺少合并体参考网格：{union_path}")
        return issues
    union = _load_mesh(union_path)
    if not union.is_watertight:
        issues.append("cup.obj 不封闭")

    visual_meshes = {
        name: meshes[f"{name}:visual"][1]
        for name in REGION_ORDER
        if f"{name}:visual" in meshes
    }
    if set(visual_meshes) == set(REGION_ORDER):
        split_volume = sum(float(mesh.volume) for mesh in visual_meshes.values())
        if not np.isclose(split_volume, float(union.volume), rtol=1e-6, atol=1e-12):
            issues.append(
                f"分段体积 {split_volume:.9e} != 合并体 {float(union.volume):.9e} m^3"
            )
        part_lo = np.min([mesh.bounds[0] for mesh in visual_meshes.values()], axis=0)
        part_hi = np.max([mesh.bounds[1] for mesh in visual_meshes.values()], axis=0)
        if not np.allclose(part_lo, union.bounds[0]) or not np.allclose(
            part_hi, union.bounds[1]
        ):
            issues.append("分段 AABB 与合并体 AABB 不一致")

        if set(regions) == set(REGION_ORDER):
            spans = [regions[name]["z_span_m"] for name in REGION_ORDER]
            if not np.isclose(spans[0][0], union.bounds[0][2], atol=1e-9):
                issues.append("lower 应从杯底 z=0 开始")
            if not np.isclose(spans[0][1], spans[1][0], atol=1e-9):
                issues.append("lower/middle z 分界不连续")
            if not np.isclose(spans[1][1], spans[2][0], atol=1e-9):
                issues.append("middle/upper z 分界不连续")
            if not np.isclose(spans[2][1], union.bounds[1][2], atol=1e-9):
                issues.append("upper 上界与杯口高度不一致")
            for name, span in zip(REGION_ORDER, spans):
                lo, hi = visual_meshes[name].bounds[:, 2]
                if not (
                    np.isclose(span[0], lo, atol=1e-6)
                    and np.isclose(span[1], hi, atol=1e-6)
                ):
                    issues.append(f"{name} z_span_m 与网格实测范围不一致")

    manifest_lo = np.asarray(manifest.get("aabb_min_m"), dtype=np.float64)
    manifest_hi = np.asarray(manifest.get("aabb_max_m"), dtype=np.float64)
    if manifest_lo.shape != (3,) or not np.allclose(
        manifest_lo, union.bounds[0], atol=1e-6
    ):
        issues.append("清单 aabb_min_m 与 cup.obj 不一致")
    if manifest_hi.shape != (3,) or not np.allclose(
        manifest_hi, union.bounds[1], atol=1e-6
    ):
        issues.append("清单 aabb_max_m 与 cup.obj 不一致")
    if float(manifest.get("mass_kg", 0.0)) <= 0.0:
        issues.append("mass_kg 必须为正数")

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", default="sim/assets/cup_3link")
    args = parser.parse_args()
    asset_dir = Path(args.asset_dir).expanduser().resolve()
    issues = validate(asset_dir)
    if issues:
        for issue in issues:
            print(f"[问题] {issue}")
        raise SystemExit(f"{len(issues)} 个问题")
    print(f"OK：{asset_dir} 通过全部检查")


if __name__ == "__main__":
    main()
