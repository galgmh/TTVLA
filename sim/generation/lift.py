"""Data generation for the single rim-grasp lift expert."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from sim.control.lift_expert import LiftExpert
from sim.generation.episode_runner import run_episode
from sim.recording import write_episode
from sim.sampler import LiftSampler
from sim.scene import build_scene
from sim.task_success import evaluate_lift_success


def generate_lift(
    *,
    task: dict,
    scene_template,
    split: str,
    start: int,
    count: int,
    sample_start: int | None = None,
    out_dir: Path,
    skip_existing: bool,
) -> dict[str, int]:
    if str(task["task_id"]) != "lift":
        raise ValueError("generate_lift only accepts task_id='lift'")
    if start < 0:
        raise ValueError("start must be non-negative")
    if count < 0:
        raise ValueError("count must be non-negative")
    resolved_sample_start = start if sample_start is None else int(sample_start)
    if resolved_sample_start < 0:
        raise ValueError("sample_start must be non-negative")

    instruction = str(task["instruction"])
    sampler = LiftSampler(
        scene_template,
        task,
        split,
        count=resolved_sample_start + count,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_scene(scene_template, seed=int(task["seed"]))
    written = skipped = discarded = 0

    for offset, sample_index in enumerate(
        range(resolved_sample_start, resolved_sample_start + count),
        start=1,
    ):
        episode_index = start + offset - 1
        base = sampler.sample(sample_index)
        spec = replace(
            base,
            episode_id=f"{task['task_id']}_{episode_index:06d}",
            instruction=instruction,
        )
        success_path = out_dir / f"{spec.episode_id}.hdf5"
        failed_episode_id = f"{spec.episode_id}_false"
        failed_path = out_dir / f"{failed_episode_id}.hdf5"
        if skip_existing and (success_path.exists() or failed_path.exists()):
            skipped += 1
            continue

        bundle.reset_episode(spec)
        expert = LiftExpert(
            bundle,
            spec,
            required_lift_height_m=float(
                task["success"]["min_lift_height_m"]
            ),
            grasp_width_m=sampler.grasp_width,
            approach_speed_m_per_s=sampler.approach_speed,
            handle_clearance_rad=sampler.handle_clearance,
        )
        buffers, attrs, static, outcome = run_episode(
            bundle,
            spec,
            expert,
        )
        task_result = evaluate_lift_success(
            task,
            initial_target_z=outcome.initial_target_z,
            final_target_z=outcome.final_target_z,
        )
        if outcome.success and task_result["success"]:
            write_episode(success_path, buffers, attrs, static)
            written += 1
            print(
                f"[{offset}/{count}] {spec.episode_id} "
                f"lift={task_result['lift_height_m']:.3f}m "
                f"steps={outcome.policy_steps}"
            )
        else:
            failed_attrs = dict(attrs)
            failed_attrs["episode_id"] = failed_episode_id
            write_episode(failed_path, buffers, failed_attrs, static)
            discarded += 1
            print(
                f"[{offset}/{count}] failed {failed_episode_id}: "
                f"{outcome.termination_reason}, "
                f"lift={task_result['lift_height_m']:.3f}m "
                f"saved={failed_path.name}"
            )

    return {"written": written, "skipped": skipped, "discarded": discarded}


__all__ = ["generate_lift"]
