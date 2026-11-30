"""Load the scene/object/sensor/task configuration hierarchy."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SceneConfig = dict[str, Any]
TaskConfig = dict[str, Any]


@dataclass(frozen=True)
class ObjectInstance:
    role: str
    source_path: Path
    config: dict[str, Any]


@dataclass(frozen=True)
class SceneTemplate:
    source_path: Path
    variant_id: str
    scene_id: str
    robot: dict[str, Any]
    camera: dict[str, Any]
    lighting: dict[str, Any]
    table: dict[str, Any]
    controller: dict[str, Any]
    sensor: dict[str, Any]
    target: ObjectInstance
    support: ObjectInstance
    config_paths: dict[str, str]

    @property
    def object_paths(self) -> tuple[tuple[str, Path], ...]:
        return (
            (self.target.role, self.target.source_path),
            (self.support.role, self.support.source_path),
        )


@dataclass(frozen=True)
class TaskVariant:
    scene_template: SceneTemplate
    task_config: TaskConfig
    scene_count: int
    count: int
    variant_id: str


def project_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = project_path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return raw


def load_object_config(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    manifest_path = project_path(cfg["manifest"])
    manifest = load_yaml(manifest_path)

    cfg = dict(cfg)
    cfg["manifest_path"] = str(manifest_path)
    cfg["urdf_path"] = str(manifest_path.parent / manifest["urdf_file"])
    cfg["asset_version"] = manifest["asset_version"]
    cfg["region_order"] = list(manifest["region_order"])
    cfg["region_links"] = {
        name: manifest["regions"][name]["link"] for name in cfg["region_order"]
    }
    cfg["region_z_spans"] = {
        name: list(manifest["regions"][name]["z_span_m"]) for name in cfg["region_order"]
    }
    cfg["link_names"] = list(manifest["link_names"])
    cfg["base_euler_deg"] = list(manifest["base_euler_deg"])
    cfg["mass_kg"] = float(manifest["mass_kg"])
    cfg["aabb_min_m"] = list(manifest["aabb_min_m"])
    cfg["aabb_max_m"] = list(manifest["aabb_max_m"])
    return cfg


def load_sensor_config(path: str | Path) -> dict[str, Any]:
    return load_yaml(path)


def _target_runtime_view(
    target: dict[str, Any],
    support: dict[str, Any],
) -> dict[str, Any]:
    """Flatten object fields consumed by the simulator runtime."""
    placement = dict(target["placement"])
    reference = str(placement["reference"])
    x_jitter = float(placement["x_jitter_m"])
    y_jitter = float(placement["y_jitter_m"])
    thermal = dict(target["thermal"])
    support_thermal = dict(support["thermal"])
    materials = dict(thermal["materials"])
    materials.update(dict(support_thermal.get("materials", {})))
    anchor_xy = placement.get("anchor_xy_m")
    if anchor_xy is None and str(target.get("object_type")) == "articulated_cup":
        # Cup roots are at the bottom-center of the cup body. Placement is
        # anchored there so the handle never shifts the body off the slot.
        anchor_xy = [0.0, 0.0]
    return {
        **target,
        "placement_reference": reference,
        "place_xy": list(placement["xy"]),
        "place_anchor_xy": (
            None if anchor_xy is None else [float(v) for v in anchor_xy]
        ),
        # Placement xy is measured on the reference object's top surface.
        "rest_height_m": float(placement.get("rest_height_m", 0.0)),
        "x_jitter_m": x_jitter,
        "y_jitter_m": y_jitter,
        "yaw_jitter_rad": float(placement.get("yaw_jitter_rad", 0.0)),
        "color": list(target.get("appearance", {}).get("color", [0.85, 0.84, 0.80])),
        "material": str(thermal["default_material"]),
        "link_materials": dict(thermal["link_materials"]),
        "material_properties": materials,
    }


def _selection_entries(
    selection: Any,
    *,
    label: str,
) -> list[tuple[Path, int]]:
    """Normalize ``{path: [...], num: [...]}`` into path/count pairs."""
    if isinstance(selection, str | Path):
        return [(project_path(selection), 1)]
    if not isinstance(selection, dict):
        raise ValueError(f"{label} must be a path or a mapping with path/num")
    if "path" not in selection:
        raise ValueError(f"{label} must define 'path'")

    raw_paths = selection["path"]
    raw_counts = selection.get("num", 1)
    paths = list(raw_paths) if isinstance(raw_paths, list) else [raw_paths]
    counts = list(raw_counts) if isinstance(raw_counts, list) else [raw_counts]
    if len(counts) == 1 and len(paths) > 1:
        counts *= len(paths)
    if len(paths) != len(counts):
        raise ValueError(
            f"{label}.path and {label}.num must have equal lengths, "
            f"got {len(paths)} and {len(counts)}"
        )
    entries: list[tuple[Path, int]] = []
    for index, (path, count) in enumerate(zip(paths, counts)):
        if not isinstance(path, str | Path) or not str(path).strip():
            raise ValueError(f"{label}.path[{index}] must be a non-empty path")
        if not isinstance(count, int) or count < 1:
            raise ValueError(f"{label}.num[{index}] must be a positive integer")
        entries.append((project_path(path), count))
    return entries


def _materialize_scene_variant(
    base_scene: SceneConfig,
    *,
    scene_path: Path,
    sensor_path: Path,
    selected: dict[str, tuple[Path, int, dict[str, Any]]],
) -> tuple[SceneTemplate, int]:
    if "target" not in selected or "support" not in selected:
        raise ValueError("scene must define both 'target' and 'support' objects")

    target_path, target_count, target = selected["target"]
    support_path, support_count, support = selected["support"]
    target_runtime = _target_runtime_view(target, support)
    support_size = list(support["geometry"]["size"])
    support_placement = dict(support["placement"])
    support_reference = str(support_placement["reference"])
    if support_reference != "table":
        raise ValueError(
            f"support {support.get('object_id')!r} must be placed relative to "
            f"'table', got {support_reference!r}"
        )
    if target_runtime["placement_reference"] not in {"table", support["object_id"]}:
        raise ValueError(
            f"target placement reference must be 'table' or {support['object_id']!r}, "
            f"got {target_runtime['placement_reference']!r}"
        )

    variant_id = scene_path.stem + "__" + "__".join(
        f"{role}-{values[0].stem}" for role, values in selected.items()
    )
    template = SceneTemplate(
        source_path=scene_path,
        variant_id=variant_id,
        scene_id=str(base_scene["scene_id"]),
        robot=dict(base_scene["robot"]),
        camera=dict(base_scene["camera"]),
        lighting=dict(base_scene["lighting"]),
        table=dict(base_scene["table"]),
        controller=dict(base_scene["controller"]),
        sensor=load_sensor_config(sensor_path),
        target=ObjectInstance(
            role="target",
            source_path=target_path,
            config=target_runtime,
        ),
        support=ObjectInstance(
            role="support",
            source_path=support_path,
            config=support,
        ),
        config_paths={
            "scene": str(scene_path),
            "target": str(target_path),
            "support": str(support_path),
            "sensor": str(sensor_path),
        },
    )
    return (
        template,
        int(target_count * support_count),
    )


def load_scene_variants(
    path: str | Path,
) -> list[tuple[SceneTemplate, int]]:
    """Expand every scene object selection into concrete scene variants."""
    scene_path = project_path(path)
    raw_scene = dict(load_yaml(scene_path))
    object_refs = dict(raw_scene.pop("objects"))
    sensor_path = project_path(raw_scene.pop("sensor"))
    base_scene = raw_scene

    roles = list(object_refs)
    choices = {
        role: _selection_entries(selector, label=f"{scene_path.name}.objects.{role}")
        for role, selector in object_refs.items()
    }
    loaded: dict[str, list[tuple[Path, int, dict[str, Any]]]] = {}
    for role, entries in choices.items():
        loaded[role] = []
        for object_path, count in entries:
            obj = (
                load_object_config(object_path)
                if role == "target"
                else load_yaml(object_path)
            )
            loaded[role].append((object_path, count, obj))

    variants: list[tuple[SceneTemplate, int]] = []
    for combination in product(*(loaded[role] for role in roles)):
        selected = dict(zip(roles, combination))
        variants.append(
            _materialize_scene_variant(
                base_scene,
                scene_path=scene_path,
                sensor_path=sensor_path,
                selected=selected,
            )
        )
    return variants


def load_scene_template(path: str | Path, *, variant_index: int = 0) -> SceneTemplate:
    """Load one concrete scene/object template."""
    variants = load_scene_variants(path)
    if not 0 <= int(variant_index) < len(variants):
        raise IndexError(
            f"scene variant_index={variant_index} outside 0..{len(variants) - 1}"
        )
    return variants[int(variant_index)][0]


def _normalize_success(task_id: str, value: Any) -> dict[str, Any]:
    supported = {"lift", "lift_thermal"}
    if task_id not in supported:
        raise ValueError(
            f"unsupported task_id {task_id!r}; available: {sorted(supported)}"
        )
    if not isinstance(value, dict):
        raise ValueError(f"{task_id}.success must be a mapping")
    expected = (
        {"min_lift_height_m"}
        if task_id == "lift"
        else {"min_lift_height_m", "temperature"}
    )
    if set(value) != expected:
        raise ValueError(
            f"{task_id}.success must contain exactly {sorted(expected)}"
        )
    height = float(value["min_lift_height_m"])
    if height <= 0.0:
        raise ValueError(f"{task_id}.success.min_lift_height_m must be positive")
    result = {"min_lift_height_m": height}
    if task_id == "lift_thermal":
        temperature = float(value["temperature"])
        if temperature <= 0.0:
            raise ValueError(f"{task_id}.success.temperature must be positive")
        result["temperature"] = temperature
    return result









def load_task_variants(path: str | Path) -> list[TaskVariant]:
    """Expand task scene selections and scene object selections."""
    task_path = project_path(path)
    task = load_yaml(task_path)
    required = {"task_id", "seed", "scene_config", "instructions", "success", "expert"}
    missing = required - set(task)
    if missing:
        raise ValueError(
            f"{task_path} is missing required keys: {sorted(missing)}"
        )
    task_id = str(task["task_id"])
    instructions = task["instructions"]
    if not isinstance(instructions, list) or not instructions:
        raise ValueError(f"{task_path} instructions 必须是非空列表")
    normalized_instructions = [str(value).strip() for value in instructions]
    if any(not value for value in normalized_instructions):
        raise ValueError(f"{task_path} instructions 中每一项都必须是非空字符串")
    if len(set(normalized_instructions)) != len(normalized_instructions):
        raise ValueError(f"{task_path} instructions 不能包含重复项")
    success = _normalize_success(task_id, task["success"])

    scene_entries = _selection_entries(
        task["scene_config"], label=f"{task_path.name}.scene_config"
    )
    variants: list[TaskVariant] = []
    for scene_path, scene_count in scene_entries:
        for scene_template, object_count in load_scene_variants(scene_path):
            task_config: TaskConfig = {
                key: value
                for key, value in task.items()
                if key != "scene_config"
            }
            task_config.update(
                {
                    "instructions": list(normalized_instructions),
                    "success": dict(success),
                    "scene_config": str(scene_path),
                    "variant_id": scene_template.variant_id,
                    "config_paths": {"task": str(task_path)},
                }
            )
            count = int(scene_count * object_count)
            variant_id = scene_template.variant_id
            task_config["generation_count"] = count
            variants.append(
                TaskVariant(
                    scene_template=scene_template,
                    task_config=task_config,
                    scene_count=scene_count,
                    count=count,
                    variant_id=variant_id,
                )
            )
    return variants


def load_task_variant(path: str | Path, *, variant_index: int = 0) -> TaskVariant:
    """Load one concrete task/scene/object variant."""
    variants = load_task_variants(path)
    if not 0 <= int(variant_index) < len(variants):
        raise IndexError(
            f"task variant_index={variant_index} outside 0..{len(variants) - 1}"
        )
    return variants[int(variant_index)]


__all__ = [
    "REPO_ROOT",
    "SceneConfig",
    "SceneTemplate",
    "TaskConfig",
    "TaskVariant",
    "load_object_config",
    "load_sensor_config",
    "load_scene_template",
    "load_scene_variants",
    "load_task_variant",
    "load_task_variants",
    "load_yaml",
    "project_path",
]
