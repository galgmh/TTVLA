"""Deterministic parameter sampling for the rim-grasp lift expert."""

from __future__ import annotations

import zlib
from typing import Any, Sequence

import numpy as np

from sim.config import SceneTemplate
from sim.episode import EpisodeSpec

SPLITS = ("train", "validation", "test")
LIFT_EXPERT_KEYS = frozenset(
    {
        "rim_region",
        "rim_offset_m",
        "rim_depth_below_top_m",
        "rim_xy_jitter_m",
        "pre_dist_m",
        "grasp_width_m",
        "approach_speed_m_per_s",
        "handle_clearance_rad",
    }
)
THERMAL_LIFT_EXPERT_KEYS = frozenset(
    {
        "fallback_regions",
        "handle_grasp_width_m",
        "handle_pre_dist_m",
        "handle_tool_dir",
        "handle_finger_dir",
        "handle_alignment_tolerance_rad",
        "handle_alignment_timeout_s",
        "middle_grasp_z_m",
        "middle_pre_dist_m",
        "lower_grasp_z_m",
        "lower_pre_dist_m",
        "contact_hold_s",
        "retry_hold_s",
        "first_safe_temperature_c",
        "first_release_temperature_c",
        "retry_release_temperature_c",
        "release_settle_s",
        "release_lift_m",
        "travel_clearance_m",
    }
)


def _split_code(split: str) -> int:
    return int(zlib.crc32(split.encode("utf-8")))


def _range(rng: np.random.Generator, value: Sequence[float], name: str) -> float:
    if len(value) != 2:
        raise ValueError(f"{name} must contain [low, high]")
    low, high = (float(v) for v in value)
    if low > high:
        raise ValueError(f"{name} low must not exceed high")
    return float(rng.uniform(low, high))


def _color(
    rng: np.random.Generator,
    ranges: Sequence[Sequence[float]],
    name: str,
) -> tuple[float, float, float]:
    if len(ranges) != 3:
        raise ValueError(f"{name} must contain three [low, high] ranges")
    return tuple(_range(rng, channel, f"{name}[{i}]") for i, channel in enumerate(ranges))


def sample_initial_link_temperatures(
    target_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, ...]:
    order = tuple(str(v) for v in target_cfg["region_order"])
    ranges = target_cfg["thermal"]["initial_region_temperature_ranges_c"]
    if set(ranges) != set(order):
        raise ValueError(
            "initial_region_temperature_ranges_c must match target region_order"
        )
    return tuple(_range(rng, ranges[name], f"initial temperature {name}") for name in order)


class LiftSampler:
    """Sample one reproducible rim-grasp episode from a concrete scene template."""

    def __init__(
        self,
        scene_template: SceneTemplate,
        task_cfg: dict[str, Any],
        split: str,
        *,
        seed: int | None = None,
        count: int = 1,
    ):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; available: {SPLITS}")
        self.template = scene_template
        self.task = task_cfg
        self.split = split
        self.seed = int(task_cfg["seed"] if seed is None else seed)
        self.count = int(count)
        self.target = scene_template.target.config
        self.support = scene_template.support.config
        self.sensor = scene_template.sensor
        self.lighting = scene_template.lighting
        self.region_order = tuple(str(v) for v in self.target["region_order"])
        expert = dict(task_cfg["expert"])
        task_id = str(task_cfg["task_id"])
        if task_id == "lift":
            required = set(LIFT_EXPERT_KEYS)
        elif task_id == "lift_thermal":
            required = set(LIFT_EXPERT_KEYS | THERMAL_LIFT_EXPERT_KEYS)
        else:
            raise ValueError(f"unsupported lift sampler task_id {task_id!r}")
        if set(expert) != required:
            raise ValueError(
                f"{task_id}.expert must contain exactly {sorted(required)}"
            )
        overrides = dict(self.target.get("expert", {}))
        unknown_overrides = set(overrides) - LIFT_EXPERT_KEYS
        if unknown_overrides:
            raise ValueError(
                "target.expert has unknown lift expert keys: "
                f"{sorted(unknown_overrides)}"
            )
        # Object-specific geometry takes precedence over the task default.
        # This lets differently sized cups share one lift task without using
        # a grasp width or rim depth that only fits the nominal cup.
        expert.update(
            {key: float(value) for key, value in overrides.items()}
        )
        self.rim_region = str(expert["rim_region"])
        if self.rim_region not in self.region_order:
            raise ValueError(f"unknown rim region {self.rim_region!r}")
        self.rim_depth = float(expert["rim_depth_below_top_m"])
        self.rim_offset = float(expert["rim_offset_m"])
        self.rim_xy_jitter = float(expert["rim_xy_jitter_m"])
        self.pre_dist = float(expert["pre_dist_m"])
        self.grasp_width = float(expert["grasp_width_m"])
        self.approach_speed = float(expert["approach_speed_m_per_s"])
        self.handle_clearance = float(expert["handle_clearance_rad"])
        if (
            self.rim_depth < 0.0
            or self.rim_offset < 0.0
            or self.rim_xy_jitter < 0.0
            or self.pre_dist <= 0.0
            or self.grasp_width <= 0.0
            or self.approach_speed <= 0.0
            or not 0.0 < self.handle_clearance < np.pi / 2
        ):
            raise ValueError("lift expert geometry values are outside valid ranges")

    def sample(self, index: int) -> EpisodeSpec:
        if not 0 <= index < self.count:
            raise IndexError(f"index {index} outside sampled range {self.count}")
        sequence = np.random.SeedSequence([self.seed, _split_code(self.split), int(index)])
        rng = np.random.default_rng(sequence)

        region = self.region_order.index(self.rim_region)
        temperatures = sample_initial_link_temperatures(self.target, rng)
        rim_xy = rng.uniform(
            -self.rim_xy_jitter, self.rim_xy_jitter, size=2
        )
        rim_z = float(self.target["aabb_max_m"][2]) - self.rim_depth

        target_placement = self.target["placement"]
        target_xy = (
            _range(rng, [-float(target_placement["x_jitter_m"]), float(target_placement["x_jitter_m"])], "target x jitter"),
            _range(rng, [-float(target_placement["y_jitter_m"]), float(target_placement["y_jitter_m"])], "target y jitter"),
        )
        target_yaw = _range(
            rng,
            [
                -float(target_placement["yaw_jitter_rad"]),
                float(target_placement["yaw_jitter_rad"]),
            ],
            "target yaw jitter",
        )
        support_placement = self.support["placement"]
        support_xy = (
            _range(rng, [-float(support_placement["x_jitter_m"]), float(support_placement["x_jitter_m"])], "support x jitter"),
            _range(rng, [-float(support_placement["y_jitter_m"]), float(support_placement["y_jitter_m"])], "support y jitter"),
        )
        support_yaw = _range(
            rng,
            [
                -float(support_placement.get("yaw_jitter_rad", 0.0)),
                float(support_placement.get("yaw_jitter_rad", 0.0)),
            ],
            "support yaw jitter",
        )

        azimuth = _range(
            rng, self.lighting["azimuth_range_rad"], "lighting azimuth"
        )
        elevation = _range(
            rng, self.lighting["elevation_range_rad"], "lighting elevation"
        )
        direction = np.asarray(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                -np.sin(elevation),
            ],
            dtype=np.float64,
        )
        direction /= np.linalg.norm(direction)
        point_position = tuple(
            _range(rng, channel, f"point light position[{i}]")
            for i, channel in enumerate(self.lighting["point_position_ranges"])
        )

        sensor_randomization = self.sensor["sensor_randomization"]
        nominal = self.sensor["nominal"]
        ambient = float(self.sensor["ambient_temp_c"])
        material_name = str(self.target["material"])
        material = self.target["material_properties"][material_name]

        return EpisodeSpec(
            episode_id=f"{self.task['task_id']}_{index:06d}",
            split=self.split,
            random_seed=int(sequence.generate_state(1)[0]),
            region_order=self.region_order,
            target_region=region,
            link_temps_c=temperatures,
            fingertip_temps_c=(ambient, ambient),
            sensor_rc_s=float(nominal["rc_s"])
            * _range(rng, sensor_randomization["rc_multiplier_range"], "sensor RC multiplier"),
            sensor_noise_c=float(nominal["noise_c"])
            * _range(rng, sensor_randomization["noise_multiplier_range"], "sensor noise multiplier"),
            sensor_bias_c=_range(rng, sensor_randomization["bias_absolute_range"], "sensor bias"),
            sensor_quantization_c=float(nominal["quantization_c"])
            * _range(
                rng,
                sensor_randomization["quantization_multiplier_range"],
                "sensor quantization multiplier",
            ),
            probe_pos=(
                float(rim_xy[0]),
                self.rim_offset + float(rim_xy[1]),
                rim_z,
            ),
            probe_tool_dir=(0.0, 0.0, -1.0),
            probe_finger_dir=(0.0, -1.0, 0.0),
            probe_pre_dist=self.pre_dist,
            target_xy_jitter_m=target_xy,
            target_yaw_jitter_rad=target_yaw,
            support_xy_jitter_m=support_xy,
            support_yaw_jitter_rad=support_yaw,
            light_direction=tuple(float(v) for v in direction),
            light_color=_color(
                rng,
                self.lighting["directional_color_ranges"],
                "directional light color",
            ),
            light_intensity=_range(
                rng,
                self.lighting["directional_intensity_range"],
                "directional light intensity",
            ),
            point_light_position=point_position,
            point_light_color=_color(
                rng,
                self.lighting["point_color_ranges"],
                "point light color",
            ),
            point_light_intensity=_range(
                rng,
                self.lighting["point_intensity_range"],
                "point light intensity",
            ),
            ambient_light=_color(
                rng, self.lighting["ambient_ranges"], "ambient light"
            ),
            background_color=_color(
                rng, self.lighting["background_ranges"], "background color"
            ),
            material_parameters=tuple(
                sorted((str(k), float(v)) for k, v in material.items())
            ),
            instruction=str(self.task["instruction"]),
        )

    def __iter__(self):
        for index in range(self.count):
            yield self.sample(index)


__all__ = [
    "LIFT_EXPERT_KEYS",
    "LiftSampler",
    "SPLITS",
    "THERMAL_LIFT_EXPERT_KEYS",
    "sample_initial_link_temperatures",
]
