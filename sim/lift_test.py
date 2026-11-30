"""Closed-loop lift-task evaluation for a models inference server.

The model server is expected to return already denormalized physical actions::

    [dx, dy, dz, drot_x, drot_y, drot_z, gripper_width]

Genesis execution is handled by :class:`sim.model_env.GenesisModelEnv`.
"""

from __future__ import annotations

import argparse
from collections import deque
import functools
import inspect
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client

from sim.model_env import GenesisModelEnv
from sim.obs import get_policy_observation


# ---------------------------------------------------------------------------
# Minimal websocket policy client (wire-compatible with models/server_policy.py).
# Kept local so this evaluator does not need the `openpi_client` package; the
# numpy codec mirrors server_policy._pack_array/_unpack_array.
# ---------------------------------------------------------------------------
def _encode_numpy(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _decode_numpy(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_pack = functools.partial(msgpack.packb, default=_encode_numpy)
_unpack = functools.partial(msgpack.unpackb, object_hook=_decode_numpy)


class _WebsocketClientPolicy:
    """Sync client for models/server_policy.py (no openpi_client dependency)."""

    def __init__(self, host: str, port: int, *, retry_s: float = 5.0) -> None:
        uri = host if host.startswith("ws") else f"ws://{host}:{port}"
        connect_kwargs: dict[str, Any] = {"compression": None, "max_size": None}
        params = inspect.signature(websockets.sync.client.connect).parameters
        # Newer websockets warn unless the connection is kept open via a context
        # manager; this client holds it for many infer() calls.
        if "legacy" in params:
            connect_kwargs["legacy"] = True
        # websockets >= 15 picks HTTP(S)_PROXY from the environment and urllib's
        # no_proxy matcher doesn't understand patterns like "127.*", so loopback
        # connections would otherwise be routed through a local proxy.
        if "proxy" in params:
            if host in ("localhost", "::1") or host.startswith("127."):
                connect_kwargs["proxy"] = None
        while True:
            try:
                self._ws = websockets.sync.client.connect(uri, **connect_kwargs)
                break
            except ConnectionRefusedError:
                logging.info(f"Waiting for policy server at {uri} ...")
                time.sleep(retry_s)
        self.server_metadata = _unpack(self._ws.recv())

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(_pack(obs))
        reply = self._ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"Error in inference server:\n{reply}")
        return _unpack(reply)

    def close(self) -> None:
        self._ws.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run lift-task closed-loop evaluation in Genesis")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task-config", default="sim/configs/tasks/lift.yaml")
    parser.add_argument(
        "--variant-index",
        type=int,
        default=0,
        help="Concrete scene/object variant selected from the task YAML",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--num-sample-steps", type=int, default=10)
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for scene construction and initial-state sampling",
    )
    parser.add_argument(
        "--success-kind",
        choices=("none", "contact", "cup-move", "cup-lift"),
        default="cup-lift",
        help="Success criterion; 'none' always reports zero and is only for debugging",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=None,
        help=(
            "Optional override for cup-move distance or cup-lift height; "
            "defaults to the task success.min_lift_height_m"
        ),
    )
    parser.add_argument("--show-viewer", action="store_true")
    parser.add_argument("--output", default=None, help="Optional result JSON path")
    parser.add_argument(
        "--video-dir",
        default=None,
        help="If set, write one MP4 per episode (base | wrist cameras side by side)",
    )
    return parser


def _to_model_observation(obs: dict[str, Any], *, task_index: int) -> dict[str, Any]:
    """Convert GenesisModelEnv output to models's raw repack keys."""
    base = np.asarray(obs["image"]["base_0_rgb"], dtype=np.uint8)
    wrist = np.asarray(obs["image"]["left_wrist_0_rgb"], dtype=np.uint8)
    return {
        "observation.images.up": np.ascontiguousarray(base.transpose(2, 0, 1)),
        "observation.images.side": np.ascontiguousarray(wrist.transpose(2, 0, 1)),
        "observation.state": np.asarray(obs["state"], dtype=np.float32),
        # The server's RepackTransform maps "actions" <- "action" and requires
        # the key even at inference. The model never reads it (no ground-truth
        # action exists at inference time), so a zero placeholder is enough.
        "action": np.zeros(7, dtype=np.float32),
        "task_index": np.int64(task_index),
        "prompt": str(obs["prompt"]),
    }


def _action_chunk(result: dict[str, Any], *, action_dim: int) -> np.ndarray:
    """Extract a [H,A] physical action chunk from a policy-server response."""
    if "actions" not in result:
        raise KeyError(f"policy response has no 'actions'; got {sorted(result)}")
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.ndim != 2:
        raise ValueError(f"policy actions must be [H,{action_dim}], got {actions.shape}")
    if actions.shape[-1] != action_dim:
        raise ValueError(
            f"policy action_dim={actions.shape[-1]} does not match env action_dim={action_dim}"
        )
    if actions.shape[0] < 1 or not np.all(np.isfinite(actions)):
        raise ValueError("policy returned an empty or non-finite action chunk")
    return actions


def _cup_position(env: GenesisModelEnv) -> np.ndarray:
    return np.asarray(env.bundle.target_pose()[0], dtype=np.float64).reshape(3)


def _wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return a two-sided 95% Wilson score interval for a success rate."""
    if total < 1:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _is_success(
    kind: str,
    env: GenesisModelEnv,
    *,
    initial_cup_position: np.ndarray,
    threshold: float,
) -> bool:
    if kind == "none":
        return False
    if kind == "contact":
        return bool(get_policy_observation(env.bundle)["contact_mask"].any())

    displacement = _cup_position(env) - initial_cup_position
    if kind == "cup-move":
        return bool(np.linalg.norm(displacement) >= threshold)
    if kind == "cup-lift":
        if displacement[2] + 1e-9 < threshold:
            return False
        if str(env.task_cfg["task_id"]) == "lift_thermal":
            temperatures = np.asarray(
                get_policy_observation(env.bundle)["fingertip_temp"],
                dtype=np.float64,
            ).reshape(-1)
            temperature_limit = float(
                env.task_cfg["success"]["temperature"]
            )
            return bool(
                temperatures.size > 0
                and np.all(np.isfinite(temperatures))
                and float(np.max(temperatures)) <= temperature_limit
            )
        return True
    raise ValueError(f"unknown success kind: {kind}")


def _video_frame(obs: dict[str, Any]) -> np.ndarray:
    """Base camera and wrist camera side by side (RGB uint8)."""
    images = obs["image"]
    base = np.asarray(images["base_0_rgb"], dtype=np.uint8)
    wrist = np.asarray(images["left_wrist_0_rgb"], dtype=np.uint8)
    height = min(base.shape[0], wrist.shape[0])
    return np.concatenate([base[:height], wrist[:height]], axis=1)


class _EpisodeVideoWriter:
    """Write policy-step frames to an MP4 (opencv `mp4v` codec)."""

    def __init__(self, path: Path, fps: int) -> None:
        import cv2

        self._cv2 = cv2
        self._path = path
        self._fps = max(1, int(fps))
        self._writer = None

    def add(self, frame: np.ndarray) -> None:
        if self._writer is None:
            height, width = frame.shape[:2]
            self._writer = self._cv2.VideoWriter(
                str(self._path),
                self._cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                (width, height),
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"failed to open video writer for {self._path}")
        self._writer.write(self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if args.replan_steps < 1:
        raise ValueError("--replan-steps must be positive")

    client = _WebsocketClientPolicy(args.host, args.port)
    env = GenesisModelEnv(
        args.task_config,
        split=args.split,
        seed=args.seed,
        variant_index=args.variant_index,
        sampler_count=args.start + args.episodes,
        max_steps=args.max_steps,
        show_viewer=args.show_viewer,
    )
    success_threshold = (
        float(env.task_cfg["success"]["min_lift_height_m"])
        if args.success_threshold is None
        else float(args.success_threshold)
    )

    video_dir = Path(args.video_dir) if args.video_dir else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
    video_fps = max(1, round(1.0 / float(env.control_dt)))

    episodes: list[dict[str, Any]] = []
    for episode_offset in range(args.episodes):
        index = args.start + episode_offset
        video_path = video_dir / f"episode_{index:04d}.mp4" if video_dir is not None else None
        video = _EpisodeVideoWriter(video_path, video_fps) if video_path is not None else None
        obs = env.reset(index=index)
        if video is not None:
            video.add(_video_frame(obs))
        initial_cup_position = _cup_position(env)
        action_plan: deque[np.ndarray] = deque()
        inferred_chunks = 0
        success = False
        first_success_policy_step: int | None = None
        max_cup_lift = 0.0
        contact_steps = 0
        action_norm_sum = 0.0

        while not env.done:
            if not action_plan:
                model_obs = _to_model_observation(obs, task_index=args.task_index)
                result = client.infer(model_obs)
                chunk = _action_chunk(result, action_dim=args.action_dim)
                if chunk.shape[0] < args.replan_steps:
                    raise ValueError(
                        f"policy horizon {chunk.shape[0]} < --replan-steps {args.replan_steps}"
                    )
                action_plan.extend(chunk[: args.replan_steps])
                inferred_chunks += 1

            action = action_plan.popleft()
            action_norm_sum += float(np.linalg.norm(action))
            obs, done, info = env.step(action)
            if video is not None:
                video.add(_video_frame(obs))
            cup_lift = float(_cup_position(env)[2] - initial_cup_position[2])
            max_cup_lift = max(max_cup_lift, cup_lift)
            if bool(get_policy_observation(env.bundle)["contact_mask"].any()):
                contact_steps += 1
            success = _is_success(
                args.success_kind,
                env,
                initial_cup_position=initial_cup_position,
                threshold=success_threshold,
            )
            if success and first_success_policy_step is None:
                first_success_policy_step = int(env.policy_step)
            if success or done:
                break

        if video is not None:
            video.close()

        row = {
            "index": index,
            "success": bool(success),
            "policy_steps": int(env.policy_step),
            "sim_time_s": float(env.sim_time),
            "inferred_chunks": inferred_chunks,
            "first_success_policy_step": first_success_policy_step,
            "max_cup_lift_m": max_cup_lift,
            "contact_steps": contact_steps,
            "mean_action_norm": (
                action_norm_sum / env.policy_step if env.policy_step else 0.0
            ),
            "initial_cup_position": initial_cup_position.tolist(),
            "final_cup_position": _cup_position(env).tolist(),
            "final_fingertip_temperature_c": np.asarray(
                get_policy_observation(env.bundle)["fingertip_temp"],
                dtype=np.float64,
            ).tolist(),
        }
        if video_path is not None:
            row["video"] = str(video_path)
        episodes.append(row)
        print(json.dumps(row, ensure_ascii=False))

    client.close()

    successes = sum(int(episode["success"]) for episode in episodes)
    success_rate = successes / len(episodes)
    success_rate_ci95 = _wilson_confidence_interval(successes, len(episodes))
    summary = {
        "host": args.host,
        "port": args.port,
        "server_metadata": client.server_metadata,
        "task_config": str(args.task_config),
        "split": args.split,
        "start": args.start,
        "episodes_requested": args.episodes,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "replan_steps": args.replan_steps,
        "num_sample_steps": args.num_sample_steps,
        "episodes": episodes,
        "total_episodes": len(episodes),
        "successes": successes,
        "success_rate": success_rate,
        "success_rate_ci95": list(success_rate_ci95),
        "success_kind": args.success_kind,
        "success_threshold": success_threshold,
    }
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate(args)
    print(
        f"success {summary['successes']}/{summary['total_episodes']} "
        f"({summary['success_rate']:.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
