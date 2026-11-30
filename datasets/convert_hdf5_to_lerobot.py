"""Convert HDF5 episodes from one or more directories into a LeRobot v3 dataset.

This script is intentionally independent of the simulator package. It reads
the persisted HDF5 contract directly and writes the LeRobot layout consumed by
``models/data/data_loader.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_VERSION = "0.4.4"
THERMAL_WINDOW_SIZE = 25
THERMAL_SENSOR_HZ = 100.0
THERMAL_CHANNEL_NAMES = (
    "temp_left",
    "temp_right",
    "dtemp_left",
    "dtemp_right",
    "temp_rate_left",
    "temp_rate_right",
    "force_left_x",
    "force_left_y",
    "force_left_z",
    "force_right_x",
    "force_right_y",
    "force_right_z",
)

STATE_NAMES = [
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper",
]
ACTION_NAMES = ["dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"]

HDF5_FIELDS = (
    "control/eef_target",
    "control/gripper_target",
    "robot/eef_pose",
    "robot/joint_position",
    "robot/gripper_width",
    "camera/base_0_rgb",
    "camera/wrist_0_rgb",
)
THERMAL_HDF5_FIELDS = (
    "control/sensor_index",
    "sensor/time",
    "tactile/fingertip_temp",
    "tactile/contact_force_link",
)


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _read_metadata(handle: h5py.File) -> dict[str, Any]:
    if "episode_metadata" in handle.attrs:
        raise ValueError("旧格式 attr episode_metadata 不允许存在")
    metadata: dict[str, Any] = {}
    for key, value in handle.attrs.items():
        metadata[key] = (
            value.decode("utf-8")
            if isinstance(value, bytes)
            else value.item()
            if isinstance(value, np.generic)
            else value
        )
    return metadata


def read_hdf5_episode(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as handle:
        missing = [name for name in HDF5_FIELDS if name not in handle]
        if missing:
            raise ValueError(f"{path} 缺少 HDF5 字段: {missing}")
        for name in HDF5_FIELDS:
            arrays[name] = np.asarray(handle[name][...])
        present_thermal = [name for name in THERMAL_HDF5_FIELDS if name in handle]
        if present_thermal and len(present_thermal) != len(THERMAL_HDF5_FIELDS):
            missing_thermal = sorted(
                set(THERMAL_HDF5_FIELDS) - set(present_thermal)
            )
            raise ValueError(f"{path} 热觉字段不完整，缺少: {missing_thermal}")
        for name in present_thermal:
            arrays[name] = np.asarray(handle[name][...])
        metadata = _read_metadata(handle)
    return arrays, metadata


def _smoothed_rate(values: np.ndarray, dt: float) -> np.ndarray:
    alpha = min(1.0, dt / max(0.1, dt))
    smooth = np.empty_like(values)
    smooth[0] = values[0]
    for index in range(1, len(values)):
        smooth[index] = smooth[index - 1] + alpha * (
            values[index] - smooth[index - 1]
        )
    rate = np.zeros_like(values)
    if len(values) > 2:
        rate[1:-1] = (smooth[2:] - smooth[:-2]) / (2.0 * dt)
        rate[0] = (smooth[1] - smooth[0]) / dt
        rate[-1] = (smooth[-1] - smooth[-2]) / dt
    return rate


def _thermal_windows(
    arrays: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    sensor_time = np.asarray(arrays["sensor/time"], dtype=np.float64).reshape(-1)
    if sensor_time.size < 2:
        raise ValueError("sensor/time needs at least two samples")
    dt = float(np.median(np.diff(sensor_time)))
    frequency = 1.0 / dt
    if not np.isfinite(frequency) or abs(frequency - THERMAL_SENSOR_HZ) > 0.5:
        raise ValueError(
            f"thermal sensor must be {THERMAL_SENSOR_HZ:g} Hz, got {frequency:.3f} Hz"
        )

    temperature = np.asarray(
        arrays["tactile/fingertip_temp"],
        dtype=np.float64,
    )
    force = np.asarray(
        arrays["tactile/contact_force_link"],
        dtype=np.float64,
    )
    if temperature.ndim != 2 or temperature.shape[1] != 2:
        raise ValueError(
            f"tactile/fingertip_temp must be [T,2], got {temperature.shape}"
        )
    if force.ndim != 3 or force.shape[1:] != (2, 3):
        raise ValueError(
            f"tactile/contact_force_link must be [T,2,3], got {force.shape}"
        )
    if len(temperature) != len(force) or len(temperature) != len(sensor_time):
        raise ValueError(
            "sensor/time, fingertip_temp and contact_force_link lengths differ"
        )

    delta_temperature = temperature - temperature[:1]
    rate = np.stack(
        [
            _smoothed_rate(temperature[:, 0], dt),
            _smoothed_rate(temperature[:, 1], dt),
        ],
        axis=1,
    )
    features = np.concatenate(
        [temperature, delta_temperature, rate, force.reshape(len(force), 6)],
        axis=1,
    ).astype(np.float32)

    endpoints = np.asarray(arrays["control/sensor_index"], dtype=np.int64).reshape(-1)
    windows = np.zeros(
        (len(endpoints), THERMAL_WINDOW_SIZE, len(THERMAL_CHANNEL_NAMES)),
        dtype=np.float32,
    )
    masks = np.zeros((len(endpoints), THERMAL_WINDOW_SIZE), dtype=bool)
    for frame_index, raw_endpoint in enumerate(endpoints):
        endpoint = int(np.clip(raw_endpoint, 0, len(features) - 1))
        count = min(THERMAL_WINDOW_SIZE, endpoint + 1)
        if count:
            windows[frame_index, -count:] = features[endpoint - count + 1 : endpoint + 1]
            masks[frame_index, -count:] = True
    return windows, masks


def _quat_normalize(quat: np.ndarray) -> np.ndarray:
    value = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    return value / norm


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.asarray(left, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(right, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _quat_error_rotvec(target_wxyz: np.ndarray, current_wxyz: np.ndarray) -> np.ndarray:
    target = _quat_normalize(target_wxyz)
    current = _quat_normalize(current_wxyz)
    delta = _quat_mul(target, np.array([current[0], -current[1], -current[2], -current[3]]))
    if delta[0] < 0.0:
        delta = -delta
    vec = delta[1:]
    sin_half = float(np.linalg.norm(vec))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * float(np.arctan2(sin_half, float(delta[0])))
    return vec / sin_half * angle


def _episode_action(
    measured_pose: np.ndarray,
    target_pose: np.ndarray,
    gripper_target: float,
) -> np.ndarray:
    delta_xyz = target_pose[:3] - measured_pose[:3]
    delta_rot = _quat_error_rotvec(target_pose[3:], measured_pose[3:])
    return np.concatenate([delta_xyz, delta_rot, [gripper_target]]).astype(np.float32)


def _lerobot_class():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            f'LeRobot is required; this project targets {LEROBOT_VERSION}. Install it with: '
            f'python -m pip install "lerobot=={LEROBOT_VERSION}"'
        ) from exc
    return LeRobotDataset


def _features(height: int, width: int, *, has_thermal: bool) -> dict:
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": {"axes": STATE_NAMES},
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"axes": ACTION_NAMES},
        },
        "observation.images.up": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.side": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
    }
    if has_thermal:
        features["observation.thermal_window"] = {
            "dtype": "float32",
            "shape": (THERMAL_WINDOW_SIZE, len(THERMAL_CHANNEL_NAMES)),
            "names": {"axes": list(THERMAL_CHANNEL_NAMES)},
        }
        features["observation.thermal_window_time_mask"] = {
            "dtype": "bool",
            "shape": (THERMAL_WINDOW_SIZE,),
            "names": {"axes": ["time"]},
        }
    return features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert thermal HDF5 episodes into LeRobot v3 format"
    )
    parser.add_argument(
        "--source",
        nargs="+",
        required=True,
        help="one or more directories containing raw HDF5 episodes",
    )
    parser.add_argument(
        "--root",
        required=True,
        help="LeRobot output directory",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
    )
    parser.add_argument("--robot-type", default="panda")
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="integer video frame rate",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(args: argparse.Namespace | None = None) -> int:
    if args is None:
        args = build_parser().parse_args()
    if args.fps < 1:
        raise SystemExit("--fps must be a positive integer")

    sources = [_project_path(value) for value in args.source]
    missing = [str(path) for path in sources if not path.is_dir()]
    if missing:
        raise SystemExit(f"source directory does not exist: {missing}")

    root = _project_path(args.root)
    files = sorted(
        {
            path.resolve()
            for source in sources
            for path in source.rglob("*.hdf5")
        }
    )
    if not files:
        raise SystemExit(
            "no HDF5 files under: " + ", ".join(str(path) for path in sources)
        )
    print(f"source directories: {len(sources)}")
    print(f"HDF5 episodes: {len(files)}")
    if args.overwrite and root.exists():
        shutil.rmtree(root)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"output exists: {root}; use --overwrite")

    LeRobotDataset = _lerobot_class()
    dataset = None
    dataset_has_thermal: bool | None = None
    selected = 0

    for path in files:
        if args.limit is not None and selected >= args.limit:
            break
        arrays, metadata = read_hdf5_episode(path)

        target_pose = np.asarray(arrays["control/eef_target"], dtype=np.float64)
        measured_pose = np.asarray(arrays["robot/eef_pose"], dtype=np.float64)
        gripper_target = np.asarray(arrays["control/gripper_target"], dtype=np.float64)
        joint_position = np.asarray(arrays["robot/joint_position"], dtype=np.float32)
        gripper_width = np.asarray(arrays["robot/gripper_width"], dtype=np.float32)
        base_images = np.asarray(arrays["camera/base_0_rgb"], dtype=np.uint8)
        wrist_images = np.asarray(arrays["camera/wrist_0_rgb"], dtype=np.uint8)
        has_thermal = all(name in arrays for name in THERMAL_HDF5_FIELDS)
        if has_thermal:
            thermal_windows, thermal_masks = _thermal_windows(arrays)
        else:
            thermal_windows = thermal_masks = None
        if dataset_has_thermal is None:
            dataset_has_thermal = has_thermal
        elif dataset_has_thermal != has_thermal:
            raise ValueError(
                f"{path} thermal sensor presence {has_thermal} does not match "
                f"first episode ({dataset_has_thermal})"
            )
        frames = min(
            len(target_pose),
            len(measured_pose),
            len(gripper_target),
            len(joint_position),
            len(gripper_width),
            len(base_images),
            len(wrist_images),
            len(thermal_windows) if thermal_windows is not None else len(base_images),
        )
        if frames < 2:
            raise ValueError(f"{path} has fewer than two aligned frames")

        if dataset is None:
            height, width = base_images.shape[1:3]
            dataset = LeRobotDataset.create(
                repo_id=str(args.repo_id),
                root=root,
                fps=int(args.fps),
                robot_type=str(args.robot_type),
                features=_features(
                    height,
                    width,
                    has_thermal=bool(dataset_has_thermal),
                ),
            )

        if "instruction" not in metadata:
            raise ValueError(f"{path} 缺少顶层 instruction attrs")
        prompt = str(metadata["instruction"])
        for frame_index in range(frames):
            state = np.concatenate(
                [joint_position[frame_index, :7], [gripper_width[frame_index]]]
            ).astype(np.float32)
            action = _episode_action(
                measured_pose[frame_index],
                target_pose[frame_index],
                float(gripper_target[frame_index]),
            )
            frame = {
                "observation.state": state,
                "action": action,
                "observation.images.up": np.ascontiguousarray(base_images[frame_index]),
                "observation.images.side": np.ascontiguousarray(wrist_images[frame_index]),
                "task": prompt,
            }
            if thermal_windows is not None and thermal_masks is not None:
                frame["observation.thermal_window"] = thermal_windows[frame_index]
                frame["observation.thermal_window_time_mask"] = thermal_masks[frame_index]
            dataset.add_frame(frame)
        dataset.save_episode()
        selected += 1
        print(f"[{selected}] {path.name} frames={frames}")

    if dataset is None:
        raise SystemExit(
            "no episodes selected under: "
            + ", ".join(str(path) for path in sources)
        )
    dataset.finalize()
    print(f"完成：写入 {selected} 集 -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
