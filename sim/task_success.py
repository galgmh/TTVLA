"""Success criterion for the rim-grasp lift task."""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np


def evaluate_lift_success(
    task_cfg: Mapping[str, Any],
    *,
    initial_target_z: float,
    final_target_z: float,
    final_fingertip_temperatures_c: np.ndarray | None = None,
) -> dict[str, Any]:
    required = float(task_cfg["success"]["min_lift_height_m"])
    lifted = float(final_target_z) - float(initial_target_z)
    height_success = bool(lifted + 1e-9 >= required)
    result = {
        "success": height_success,
        "height_success": height_success,
        "lift_height_m": lifted,
        "required_lift_height_m": required,
    }
    if str(task_cfg["task_id"]) == "lift_thermal":
        if final_fingertip_temperatures_c is None:
            raise ValueError(
                "lift_thermal success evaluation requires final fingertip temperatures"
            )
        temperatures = np.asarray(
            final_fingertip_temperatures_c,
            dtype=np.float64,
        ).reshape(-1)
        if temperatures.size == 0 or not np.all(np.isfinite(temperatures)):
            raise ValueError(
                "final fingertip temperatures must be non-empty and finite"
            )
        required_temperature = float(task_cfg["success"]["temperature"])
        maximum_temperature = float(np.max(temperatures))
        temperature_success = bool(maximum_temperature <= required_temperature)
        result.update(
            {
                "success": bool(height_success and temperature_success),
                "temperature_success": temperature_success,
                "max_fingertip_temperature_c": maximum_temperature,
                "required_max_temperature_c": required_temperature,
            }
        )
    return result


__all__ = ["evaluate_lift_success"]
