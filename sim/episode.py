"""Immutable parameters for one generated lift episode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeSpec:
    """All randomized inputs for one lift expert episode."""

    episode_id: str
    split: str
    random_seed: int
    region_order: tuple[str, ...]
    target_region: int

    link_temps_c: tuple[float, ...]
    fingertip_temps_c: tuple[float, float]

    sensor_rc_s: float
    sensor_noise_c: float
    sensor_bias_c: float
    sensor_quantization_c: float

    probe_pos: tuple[float, float, float]
    probe_tool_dir: tuple[float, float, float]
    probe_finger_dir: tuple[float, float, float]
    probe_pre_dist: float

    target_xy_jitter_m: tuple[float, float]
    target_yaw_jitter_rad: float
    support_xy_jitter_m: tuple[float, float]
    support_yaw_jitter_rad: float

    light_direction: tuple[float, float, float]
    light_color: tuple[float, float, float]
    light_intensity: float
    point_light_position: tuple[float, float, float]
    point_light_color: tuple[float, float, float]
    point_light_intensity: float
    ambient_light: tuple[float, float, float]
    background_color: tuple[float, float, float]

    material_parameters: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    instruction: str = ""

    def __post_init__(self) -> None:
        if not self.region_order:
            raise ValueError("region_order must contain at least one region")
        if len(self.link_temps_c) != len(self.region_order):
            raise ValueError(
                f"link_temps_c has {len(self.link_temps_c)} values but "
                f"region_order has {len(self.region_order)} regions"
            )
        if not 0 <= int(self.target_region) < len(self.region_order):
            raise ValueError("target_region must index a configured region")
        if not np.isfinite(self.target_xy_jitter_m).all():
            raise ValueError("target_xy_jitter_m must be finite")
        if not np.isfinite(self.support_xy_jitter_m).all():
            raise ValueError("support_xy_jitter_m must be finite")
        if not 0.0 <= self.sensor_rc_s < 5.0:
            raise ValueError(f"sensor_rc_s outside a plausible range: {self.sensor_rc_s}")
        if self.sensor_quantization_c < 0.0 or self.sensor_noise_c < 0.0:
            raise ValueError("sensor noise and quantization must be non-negative")
        if self.light_intensity < 0.0 or self.point_light_intensity < 0.0:
            raise ValueError("light intensity must be non-negative")
        direction = np.asarray(self.light_direction, dtype=np.float64)
        if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-6):
            raise ValueError("light_direction must be a unit vector")

    @property
    def target_region_name(self) -> str:
        return self.region_order[int(self.target_region)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "random_seed": int(self.random_seed),
            "region_order": list(self.region_order),
            "target_region": int(self.target_region),
            "link_temps_c": [float(v) for v in self.link_temps_c],
            "fingertip_temps_c": [float(v) for v in self.fingertip_temps_c],
            "sensor_rc_s": float(self.sensor_rc_s),
            "sensor_noise_c": float(self.sensor_noise_c),
            "sensor_bias_c": float(self.sensor_bias_c),
            "sensor_quantization_c": float(self.sensor_quantization_c),
            "probe_pos": [float(v) for v in self.probe_pos],
            "probe_tool_dir": [float(v) for v in self.probe_tool_dir],
            "probe_finger_dir": [float(v) for v in self.probe_finger_dir],
            "probe_pre_dist": float(self.probe_pre_dist),
            "target_xy_jitter_m": [float(v) for v in self.target_xy_jitter_m],
            "target_yaw_jitter_rad": float(self.target_yaw_jitter_rad),
            "support_xy_jitter_m": [float(v) for v in self.support_xy_jitter_m],
            "support_yaw_jitter_rad": float(self.support_yaw_jitter_rad),
            "light_direction": [float(v) for v in self.light_direction],
            "light_color": [float(v) for v in self.light_color],
            "light_intensity": float(self.light_intensity),
            "point_light_position": [float(v) for v in self.point_light_position],
            "point_light_color": [float(v) for v in self.point_light_color],
            "point_light_intensity": float(self.point_light_intensity),
            "ambient_light": [float(v) for v in self.ambient_light],
            "background_color": [float(v) for v in self.background_color],
            "material_parameters": {k: float(v) for k, v in self.material_parameters},
            "instruction": self.instruction,
        }


__all__ = ["EpisodeSpec"]
