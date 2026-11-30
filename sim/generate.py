"""Unified command-line entry point for all simulator data generation.

Example:

    python -m sim.generate \
      --task sim/configs/tasks/lift.yaml \
      --split train --out datasets/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from sim.config import REPO_ROOT, load_task_variants
from sim.generation.lift import generate_lift
from sim.generation.lift_thermal import generate_lift_thermal


GENERATORS = {
    "lift": generate_lift,
    "lift_thermal": generate_lift_thermal,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="统一生成 Genesis 专家示范 HDF5")
    parser.add_argument("--task", required=True, help="任务 YAML")
    parser.add_argument("--split", required=True, help="train/validation/test")
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="整个 task 的第一个 episode 编号",
    )
    parser.add_argument("--out", required=True, help="输出根目录")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def _output_directory(root: str | Path, task_id: str, split: str) -> Path:
    root = Path(root).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root / task_id / split


def main() -> int:
    args = build_parser().parse_args()
    if args.start < 0:
        raise SystemExit("--start 必须 >= 0")
    if not args.split.strip():
        raise SystemExit("--split 不能为空")

    variants = load_task_variants(args.task)
    if not variants:
        raise SystemExit("task contains no scene/object variants")
    task_id = str(variants[0].task_config["task_id"])
    try:
        generator = GENERATORS[task_id]
    except KeyError as exc:
        raise SystemExit(
            f"unsupported task_id {task_id!r}; available: {sorted(GENERATORS)}"
        ) from exc
    out_dir = _output_directory(args.out, task_id, args.split)
    total_episodes = sum(variant.count for variant in variants)
    print(f"任务：{task_id}，{len(variants)} 个 scene/object 组合")
    print(f"需要构造：{total_episodes} 个 episode")
    print(f"输出：{out_dir}")
    started_at = time.time()

    summary = {"written": 0, "skipped": 0, "discarded": 0}
    task_episode_index = args.start
    for variant in variants:
        task = variant.task_config
        instructions = list(task["instructions"])
        base_count, remainder = divmod(variant.count, len(instructions))
        variant_sample_index = args.start
        print(
            f"\nvariant={variant.variant_id} "
            f"scene={variant.scene_template.source_path} "
            f"objects={[(role, path.name) for role, path in variant.scene_template.object_paths]} "
            f"episodes={variant.count}"
        )
        for instruction_index, instruction in enumerate(instructions):
            count = base_count + int(instruction_index < remainder)
            if count == 0:
                continue
            episode_task = {
                **task,
                "instruction": str(instruction),
                "instruction_index": int(instruction_index),
            }
            common = dict(
                task=episode_task,
                scene_template=variant.scene_template,
                split=args.split,
                start=task_episode_index,
                sample_start=variant_sample_index,
                count=count,
                out_dir=out_dir,
                skip_existing=args.skip_existing,
            )
            result = generator(**common)
            for key in summary:
                summary[key] += result[key]
            task_episode_index += count
            variant_sample_index += count

    print(
        f"完成：写出 {summary['written']}，跳过 {summary['skipped']}，"
        f"失败已保存(_false) {summary['discarded']}，"
        f"用时 {time.time() - started_at:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
