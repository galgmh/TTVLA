"""ThermalContact episode 的 HDF5 数据契约。

触觉/热觉以 100 Hz 采样，控制、机器人状态与 RGB 以 20 Hz 采样。
热区顺序和数量由 :class:`sim.regions.ThermalRegionRuntime` 提供，本模块
不再保存另一份热区名称常量。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    """HDF5 字段的尾形状、dtype 和含义；``None`` 表示配置尺寸。"""

    shape: tuple[int | None, ...]
    dtype: str
    description: str


SENSOR_FIELDS: dict[str, FieldSpec] = {
    "sensor/time": FieldSpec((), "f8", "100 Hz 传感器时间 (s)"),
    "tactile/fingertip_temp": FieldSpec(
        (2,), "f4", "当前时刻左/右指尖传感器温度 (°C)"
    ),
    "tactile/contact_force_link": FieldSpec((2, 3), "f4", "指尖 link 系三轴力 (N)"),
    "tactile/contact_normal_force": FieldSpec((2,), "f4", "左/右法向力 (N)"),
    "tactile/contact_mask": FieldSpec((2,), "?", "左/右物理接触标志"),
    "privileged/link_temp": FieldSpec((None,), "f4", "按运行时热区顺序排列的真实温度 (°C)"),
    "privileged/contact_link_mask": FieldSpec((2, None), "?", "左/右指接触热区归属"),
    "privileged/contact_valid": FieldSpec((2,), "?", "左/右指与目标杯子的有效接触"),
}

CONTROL_FIELDS: dict[str, FieldSpec] = {
    "control/time": FieldSpec((), "f8", "20 Hz 控制时间 (s)"),
    "control/sensor_index": FieldSpec((), "i8", "不晚于控制时刻的最新 sensor 索引"),
    "control/eef_target": FieldSpec((7,), "f4", "限速后实际送入 IK 的 TCP 绝对位姿"),
    "control/gripper_target": FieldSpec((), "f4", "夹爪宽度指令 (m)"),
    "robot/eef_pose": FieldSpec((7,), "f4", "实测 TCP 位姿"),
    "robot/joint_position": FieldSpec((9,), "f4", "7 臂关节 (rad) + 2 指关节 (m)"),
    "robot/joint_velocity": FieldSpec((9,), "f4", "7 臂关节 (rad/s) + 2 指关节 (m/s)"),
    "robot/gripper_width": FieldSpec((), "f4", "夹爪宽度 (m)"),
    "camera/base_0_rgb": FieldSpec((None, None, 3), "u1", "固定相机 RGB"),
    "camera/wrist_0_rgb": FieldSpec((None, None, 3), "u1", "腕部相机 RGB"),
    "camera/wrist_0_pose": FieldSpec((7,), "f4", "腕部相机在 base 系的位姿"),
}

STATIC_FIELDS: dict[str, FieldSpec] = {
    "camera/base_0_intrinsics": FieldSpec((3, 3), "f4", "固定相机内参"),
    "camera/wrist_0_intrinsics": FieldSpec((3, 3), "f4", "腕部相机内参"),
    "camera/base_0_pose": FieldSpec((7,), "f4", "固定相机在 base 系的位姿"),
}

EVENT_FIELDS: dict[str, FieldSpec] = {
    "contact_events/start_sensor_index": FieldSpec((), "i8", "事件起始 sensor 索引"),
    "contact_events/end_sensor_index_exclusive": FieldSpec((), "i8", "事件右开结束 sensor 索引"),
}

FRAME_FIELDS = {**SENSOR_FIELDS, **CONTROL_FIELDS, **EVENT_FIELDS}
SCALAR_FIELDS = STATIC_FIELDS
EPISODE_ATTR_KEYS = (
    "episode_id",
    "random_seed",
    "split",
    "instruction",
    "genesis_version",
)


def empty_episode() -> dict[str, list]:
    return {name: [] for name in FRAME_FIELDS}


def _shape_matches(actual: tuple[int, ...], expected: tuple[int | None, ...]) -> bool:
    return len(actual) == len(expected) and all(e is None or a == e for a, e in zip(actual, expected))


def stack_episode(buffers: Mapping[str, list]) -> dict[str, np.ndarray]:
    """把多时间轴缓冲转为数组；事件列表允许为空。"""
    arrays: dict[str, np.ndarray] = {}
    for name, spec in FRAME_FIELDS.items():
        if name not in buffers:
            raise KeyError(f"缺少字段 {name}")
        values = buffers[name]
        if not values and name not in EVENT_FIELDS:
            raise ValueError(f"字段 {name} 没有任何样本")
        if values:
            arr = np.asarray(values, dtype=spec.dtype)
        else:
            arr = np.empty((0, *[int(v) for v in spec.shape]), dtype=spec.dtype)
        if not _shape_matches(arr.shape[1:], spec.shape):
            raise ValueError(f"字段 {name} 形状 {arr.shape}，尾形状应为 {spec.shape}")
        arrays[name] = arr
    return arrays


def _check_group_lengths(arrays: Mapping[str, np.ndarray], fields: Mapping[str, FieldSpec], label: str) -> list[str]:
    lengths = {name: int(np.asarray(arrays[name]).shape[0]) for name in fields if name in arrays}
    if not lengths:
        return []
    expected = next(iter(lengths.values()))
    return [f"{name} 长度 {n} 与 {label} 长度 {expected} 不一致" for name, n in lengths.items() if n != expected]


def validate_arrays(arrays: Mapping[str, np.ndarray], **_: Any) -> list[str]:
    """校验当前字段、形状、多时间轴和接触事件。"""
    issues: list[str] = []
    for name, spec in {**FRAME_FIELDS, **STATIC_FIELDS}.items():
        if name not in arrays:
            issues.append(f"缺少数据集 {name}")
            continue
        arr = np.asarray(arrays[name])
        tail = arr.shape if name in STATIC_FIELDS else arr.shape[1:]
        if not _shape_matches(tail, spec.shape):
            issues.append(f"{name} 形状 {arr.shape}与契约 {spec.shape} 不符")
    if issues:
        return issues

    issues += _check_group_lengths(arrays, SENSOR_FIELDS, "sensor")
    issues += _check_group_lengths(arrays, CONTROL_FIELDS, "control")
    issues += _check_group_lengths(arrays, EVENT_FIELDS, "contact_events")

    sensor_time = np.asarray(arrays["sensor/time"], dtype=np.float64)
    control_time = np.asarray(arrays["control/time"], dtype=np.float64)
    if sensor_time.size == 0 or control_time.size == 0:
        issues.append("sensor/control 时间轴不能为空")
        return issues
    if np.any(np.diff(sensor_time) <= 0.0):
        issues.append("sensor/time 不是严格递增")
    if np.any(np.diff(control_time) <= 0.0):
        issues.append("control/time 不是严格递增")

    sensor_index = np.asarray(arrays["control/sensor_index"], dtype=np.int64)
    if np.any(sensor_index < 0) or np.any(sensor_index >= sensor_time.size):
        issues.append("control/sensor_index 超出 sensor/time 范围")
    elif np.any(sensor_time[sensor_index] > control_time + 1e-9):
        issues.append("control/sensor_index 指向晚于当前控制时刻的传感器帧")

    normal = np.asarray(arrays["tactile/contact_normal_force"], dtype=np.float64)
    if not np.all(np.isfinite(normal)) or np.any(normal < -1e-6):
        issues.append("tactile/contact_normal_force 含非有限值或负值")
    temperature = np.asarray(arrays["tactile/fingertip_temp"], dtype=np.float64)
    if not np.all(np.isfinite(temperature)):
        issues.append("tactile/fingertip_temp 含非有限值")
    link_temp = np.asarray(arrays["privileged/link_temp"], dtype=np.float64)
    link_mask = np.asarray(arrays["privileged/contact_link_mask"], dtype=bool)
    if link_temp.shape[1] != link_mask.shape[2]:
        issues.append("privileged/link_temp 与 contact_link_mask 的热区数量不一致")
    contact_valid = np.asarray(arrays["privileged/contact_valid"], dtype=bool)
    if not np.array_equal(contact_valid, link_mask.any(axis=2)):
        issues.append("privileged/contact_valid 必须等于 contact_link_mask.any(region)")

    starts = np.asarray(arrays["contact_events/start_sensor_index"], dtype=np.int64)
    ends = np.asarray(arrays["contact_events/end_sensor_index_exclusive"], dtype=np.int64)
    if np.any(starts < 0) or np.any(ends > sensor_time.size) or np.any(starts >= ends):
        issues.append("contact_events 存在越界或非正长度区间")
    if starts.size > 1 and np.any(starts[1:] < ends[:-1]):
        issues.append("contact_events 区间重叠或未排序")
    return issues


__all__ = [
    "CONTROL_FIELDS", "EPISODE_ATTR_KEYS", "EVENT_FIELDS", "FRAME_FIELDS",
    "FieldSpec", "SCALAR_FIELDS", "SENSOR_FIELDS", "STATIC_FIELDS",
    "empty_episode", "stack_episode", "validate_arrays",
]
