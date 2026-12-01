"""Fine-tuning configurations for the current lift dataset."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np

from data.data_loader import DataConfig, OptionalKey, RepackTransform
from finetune_new import TrainConfig
from pi05_model.config import Pi0Config
from pi05_model.lora import LoRATrainingConfig
from thermal_model.config import ThermalPi0Config

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class ZeroRightWrist:
    """Single-arm robot: pad the unused right wrist view and mask it out."""

    def __call__(self, data: dict) -> dict:
        base = data["images"]["base_0_rgb"]
        return {
            **data,
            "images": {
                **data["images"],
                "right_wrist_0_rgb": np.zeros_like(base),
            },
            "image_masks": {
                "base_0_rgb": np.array(True),
                "left_wrist_0_rgb": np.array(True),
                "right_wrist_0_rgb": np.array(False),
            },
        }


DATA_CONFIG = DataConfig(
    repo_id="thermtacvla/lift",
    local_root=str("/root/autodl-fs/datasets/lerobot/lift"),
    asset_id="lift_norm_stats",
    norm_stats_dir=str(REPO_ROOT / "assets/lift_norm_stats"),
    use_quantile_norm=True,
    video_backend="pyav",
    repack_transforms=(
        RepackTransform(
            {
                "images": {
                    "base_0_rgb": "observation.images.up",
                    "left_wrist_0_rgb": "observation.images.side",
                },
                "state": "observation.state",
                "actions": "action",
                "task_index": "task_index",
                "thermal_window": OptionalKey("observation.thermal_window"),
                "thermal_window_time_mask": OptionalKey(
                    "observation.thermal_window_time_mask"
                ),
            }
        ),
    ),
    data_transforms=(ZeroRightWrist(),),
    action_sequence_keys=("action",),
    prompt_from_task=True,
    default_prompt=None,
    tokenizer_path=str(
        "/root/autodl-tmp/openpi-cache/big_vision/paligemma_tokenizer.model"
    ),
    thermal_window_size=25,
    thermal_signal_dim=12,
)

LIFT_MIX_DATA_CONFIG = dataclasses.replace(
    DATA_CONFIG,
    repo_id="local/lift_mix",
    local_root="/home/ca/TTVLA/datasets/lerobot/lift_mix",
    asset_id="lift_mix_norm_stats",
    norm_stats_dir="/home/ca/TTVLA/assets/lift_mix_norm_stats",
    repack_transforms=(
        RepackTransform(
            {
                "images": {
                    "base_0_rgb": "observation.images.up",
                    "left_wrist_0_rgb": "observation.images.side",
                },
                "state": "observation.state",
                "actions": "action",
                "task_index": "task_index",
            }
        ),
    ),
    tokenizer_path="/home/ca/.cache/openpi/big_vision/paligemma_tokenizer.model",
    thermal_window_size=None,
)

MODEL_CONFIG = Pi0Config(pi05=True)

FULL_FINETUNE = TrainConfig(
    project_name="pi",
    exp_name="lift_ft",
    run_dir=str("/root/autodl-fs/runs"),
    log_interval=10,
    save_interval=2_000,
    resume=False,
    load_checkpoint_dir=None,
    wandb_enabled=True,
    model_config=None,
    pytorch_weight_path=str(
        "/root/autodl-fs/openpi/openpi-assets/checkpoints/pi05_base_pytorch"
    ),
    freeze_stage="vlm",
    pytorch_training_precision="bfloat16",
    warmup_steps=500,
    peak_lr=2.5e-5,
    decay_steps=10_000,
    end_lr=2.5e-6,
    optimizer_b1=0.9,
    optimizer_b2=0.95,
    optimizer_eps=1e-8,
    optimizer_weight_decay=1e-10,
    optimizer_clip_gradient_norm=1.0,
    num_train_steps=10_000,
    seed=42,
    batch_size=32,
    num_workers=4,
    zero_grad_double_check=True,
    data_config=None,
)

LORA_FINETUNE = dataclasses.replace(
    FULL_FINETUNE,
    exp_name="lift_lora",
    freeze_stage=None,
    peak_lr=1.4e-4,
    end_lr=1.4e-5,
    batch_size=8,
    num_train_steps=10_000,
    lora=LoRATrainingConfig(
        enabled=True,
        paligemma_attn_rank=16,
        paligemma_ffn_rank=16,
        paligemma_attn_alpha=16.0,
        paligemma_ffn_alpha=16.0,
        expert_attn_rank=32,
        expert_ffn_rank=32,
        expert_attn_alpha=32.0,
        expert_ffn_alpha=32.0,
        dropout=0.0,
        apply_to="all",
        train_vision_encoder=False,
        train_non_lora_layers=True,
    ),
)

LIFT_MIX_LORA_TRAIN = dataclasses.replace(
    LORA_FINETUNE,
    exp_name="lift_mix_lora",
    run_dir="/root/autodl-fs/runs",
    pytorch_weight_path="/root/autodl-fs/openpi/openpi-assets/checkpoints/pi05_base_pytorch",
    wandb_enabled=False,
)

THERMAL_LIFT_MIX_DATA_CONFIG = dataclasses.replace(
    DATA_CONFIG,
    repo_id="local/lift_mix",
    local_root=str(REPO_ROOT / "datasets/lerobot/lift_mix"),
    asset_id="lift_mix_norm_stats",
    norm_stats_dir=str(REPO_ROOT / "assets/lift_mix_norm_stats"),
    tokenizer_path="/root/autodl-tmp/openpi-cache/big_vision/paligemma_tokenizer.model",
    thermal_window_size=25,
    thermal_signal_dim=12,
)

THERMAL_PI05_CONFIG = ThermalPi0Config(
    enabled=True,
    window_size=25,
    signal_dim=12,
)

THERMAL_LIFT_MIX_LORA_TRAIN = dataclasses.replace(
    LORA_FINETUNE,
    exp_name="thermal_lift_mix_lora",
    run_dir="/root/autodl-fs/runs",
    pytorch_weight_path=(
        "/root/autodl-fs/openpi/openpi-assets/checkpoints/pi05_base_pytorch"
    ),
    batch_size=16,
    num_train_steps=10_000,
    save_interval=1000,
    warmup_steps=100,
    decay_steps=10_000,
    wandb_enabled=True,
)






LIBERO_OBJECT_DATA_CONFIG = DataConfig(
    repo_id="local/libero_object",
    local_root="/root/autodl-fs/datasets/lerobot/libero_object",
    asset_id="libero_object",
    norm_stats_dir="/root/autodl-fs/assets/libero_object",
    use_quantile_norm=True,
    video_backend="pyav",
    repack_transforms=(
        RepackTransform(
            {
                "images": {
                    "base_0_rgb": "image",
                    "left_wrist_0_rgb": "wrist_image",
                },
                "state": "state",
                "actions": "actions",
                "task_index": "task_index",
            }
        ),
    ),
    data_transforms=(ZeroRightWrist(),),
    action_sequence_keys=("actions",),
    prompt_from_task=True,
    default_prompt=None,
    tokenizer_path=str(
        "/root/autodl-tmp/openpi-cache/big_vision/paligemma_tokenizer.model"
    ),
)

LIBERO_OBJECT_MODEL_CONFIG = Pi0Config(
    pi05=True,
    action_horizon=10,
    action_dim=32,
)


LIBERO_OBJECT_LORA_TRAIN = dataclasses.replace(
    LORA_FINETUNE,
    exp_name="libero_object_lora",
    run_dir="/root/autodl-fs/runs_libero",
    pytorch_weight_path=(
        "/root/autodl-fs/openpi/openpi-assets/checkpoints/pi05_base_pytorch"
    ),
    batch_size=8,
    num_train_steps=5_000,
    save_interval=1_000,
    wandb_enabled=True,
)












ALLCONFIGS = {
    "lift_ft": {
        "data_config": DATA_CONFIG,
        "model_config": MODEL_CONFIG,
        "train_config": FULL_FINETUNE,
    },
    "lift_lora": {
        "data_config": DATA_CONFIG,
        "model_config": MODEL_CONFIG,
        "train_config": LORA_FINETUNE,
    },
    "lift_mix_lora": {
        "data_config": LIFT_MIX_DATA_CONFIG,
        "model_config": MODEL_CONFIG,
        "train_config": LIFT_MIX_LORA_TRAIN,
    },
    "thermal_lift_mix_lora": {
        "data_config": THERMAL_LIFT_MIX_DATA_CONFIG,
        "model_config": MODEL_CONFIG,
        "train_config": THERMAL_LIFT_MIX_LORA_TRAIN,
        "thermal_config": THERMAL_PI05_CONFIG,
        "thermal_stage": None,
        "thermal_num_heads": 8,
        "thermal_dropout": 0.0,
        "thermal_encoder_weight_path": None,
    },
    "libero_object_lora": {
        "data_config": LIBERO_OBJECT_DATA_CONFIG,
        "model_config": LIBERO_OBJECT_MODEL_CONFIG,
        "train_config": LIBERO_OBJECT_LORA_TRAIN,
    },
}

__all__ = ["ALLCONFIGS"]
