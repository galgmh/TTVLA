"""Thermal-tactile Pi0.5 fine-tuning entry point.

The training contract is intentionally limited to the Pi0.5 observation plus
the 25-frame thermal window:

* ``observation.state[:7]`` provides the arm joints.
* ``observation.state[7]`` provides the total gripper opening.
* ``observation.thermal_window`` and its time mask provide touch history.

The thermal encoder consumes the eight state values directly to learn contact
tokens. It does not use robot kinematics, fingertip positions, or normals.

Usage:
  python finetune_thermal.py --config_name lift_mix_lora
  torchrun --standalone --nnodes=1 --nproc_per_node=N \
    finetune_thermal.py --config_name lift_mix_lora
"""

# Transformers patches must be installed before any model import.
from pi05_model._patches import install as install_transformers_patches

install_transformers_patches()

from collections.abc import Mapping
import copy
import dataclasses
import json
import logging
import os
import pathlib
import time

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb
import tyro

from data.data_loader import DataConfig, OptionalKey, RepackTransform
from finetune_new import (
    TrainConfig,
    build_datasets,
    cleanup_ddp,
    freeze_model,
    init_logging,
    init_wandb,
    load_checkpoint,
    log_memory_usage,
    save_checkpoint,
    set_seed,
    setup_ddp,
)
from pi05_model.lora import (
    configure_lora_training,
    inject_lora,
)
from pi05_model.observation import Observation
from thermal_model.config import ThermalPi0Config
from thermal_model.model import ThermalPI0Pytorch
from thermal_model.pi05_training.finetune import configure_stage


@dataclasses.dataclass(frozen=False)
class ThermalTrainConfig(TrainConfig):
    """Existing Pi0.5 training settings plus the thermal model branch."""

    thermal_config: ThermalPi0Config = dataclasses.field(
        default_factory=lambda: ThermalPi0Config(enabled=True)
    )
    thermal_stage: int | None = None
    thermal_num_heads: int = 8
    thermal_dropout: float = 0.0
    thermal_loss_weights: dict[str, float] = dataclasses.field(
        default_factory=dict
    )
    thermal_encoder_weight_path: str | None = None


def _thermal_train_config(
    source: TrainConfig,
    *,
    thermal_config: ThermalPi0Config,
    thermal_stage: int | None,
    thermal_num_heads: int,
    thermal_dropout: float,
    thermal_loss_weights: Mapping[str, float],
    thermal_encoder_weight_path: str | None,
) -> ThermalTrainConfig:
    values = {
        field.name: getattr(source, field.name)
        for field in dataclasses.fields(TrainConfig)
    }
    return ThermalTrainConfig(
        **values,
        thermal_config=thermal_config,
        thermal_stage=thermal_stage,
        thermal_num_heads=thermal_num_heads,
        thermal_dropout=thermal_dropout,
        thermal_loss_weights=dict(thermal_loss_weights),
        thermal_encoder_weight_path=thermal_encoder_weight_path,
    )


def _add_thermal_repack(data_config: DataConfig) -> DataConfig:
    """Expose thermal source columns without changing datasets that already do."""
    transforms = list(data_config.repack_transforms)
    repack_index = next(
        (index for index, transform in enumerate(transforms) if isinstance(transform, RepackTransform)),
        None,
    )
    if repack_index is None:
        raise ValueError(
            "thermal training requires a RepackTransform so thermal_window can be "
            "mapped explicitly"
        )

    structure = copy.deepcopy(dict(transforms[repack_index].structure))
    structure.setdefault("thermal_window", OptionalKey("observation.thermal_window"))
    structure.setdefault(
        "thermal_window_time_mask",
        OptionalKey("observation.thermal_window_time_mask"),
    )
    transforms[repack_index] = RepackTransform(structure)
    return dataclasses.replace(data_config, repack_transforms=tuple(transforms))


def prepare_thermal_data_config(
    data_config: DataConfig,
    thermal_config: ThermalPi0Config,
) -> DataConfig:
    """Enable and validate the thermal observation contract."""
    if data_config.thermal_window_size is None:
        data_config = dataclasses.replace(
            data_config,
            thermal_window_size=thermal_config.window_size,
            thermal_signal_dim=thermal_config.signal_dim,
        )
    if data_config.thermal_window_size != thermal_config.window_size:
        raise ValueError(
            "DataConfig.thermal_window_size "
            f"({data_config.thermal_window_size}) != thermal_config.window_size "
            f"({thermal_config.window_size})"
        )
    if data_config.thermal_signal_dim != thermal_config.signal_dim:
        raise ValueError(
            "DataConfig.thermal_signal_dim "
            f"({data_config.thermal_signal_dim}) != thermal_config.signal_dim "
            f"({thermal_config.signal_dim})"
        )

    data_config = _add_thermal_repack(data_config)
    if data_config.local_root is not None:
        info_path = pathlib.Path(data_config.local_root) / "meta" / "info.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            features = info.get("features", {})
            missing = [
                key
                for key in (
                    "observation.thermal_window",
                    "observation.thermal_window_time_mask",
                )
                if key not in features
            ]
            if missing:
                raise ValueError(
                    f"{info_path} does not contain thermal fields: {missing}. "
                    "Re-convert the thermal HDF5 dataset before fine-tuning."
                )
            window_shape = tuple(
                int(value)
                for value in features["observation.thermal_window"]["shape"]
            )
            expected_shape = (
                thermal_config.window_size,
                thermal_config.signal_dim,
            )
            if window_shape != expected_shape:
                raise ValueError(
                    f"dataset thermal_window shape={window_shape} does not match "
                    f"configured shape={expected_shape}"
                )
    return data_config


def _load_dense_weights(model: ThermalPI0Pytorch, weight_dir: str, device: torch.device) -> None:
    """Load a dense Pi0.5 base into the thermal subclass with new thermal keys."""
    path = pathlib.Path(weight_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"PyTorch base checkpoint not found: {path}")
    state = safetensors.torch.load_file(str(path), device=str(device))
    load_result = model.load_state_dict(state, strict=False)
    thermal_missing = [
        name for name in load_result.missing_keys if name.startswith("thermal_encoder.")
    ]
    other_missing = [
        name for name in load_result.missing_keys if not name.startswith("thermal_encoder.")
    ]
    if load_result.unexpected_keys or other_missing:
        raise RuntimeError(
            "Base checkpoint does not match Pi0.5: "
            f"unexpected={load_result.unexpected_keys}, "
            f"missing_non_thermal={other_missing}"
        )
    logging.info(
        "Loaded %d dense Pi0.5 tensors; %d new thermal tensors remain initialized",
        len(state),
        len(thermal_missing),
    )


def _load_thermal_encoder_weights(
    model: ThermalPI0Pytorch,
    checkpoint_path: str | pathlib.Path,
    device: torch.device,
) -> None:
    """Load a standalone pretrained ThermalContactEncoder checkpoint."""
    if model.thermal_encoder is None:
        raise RuntimeError("thermal model was constructed without an encoder")
    path = pathlib.Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Thermal encoder checkpoint not found: {path}")

    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload.get("model") if isinstance(payload, Mapping) else None
    if not isinstance(state, Mapping):
        raise ValueError(
            f"{path} must contain a 'model' state_dict; found "
            f"{sorted(payload) if isinstance(payload, Mapping) else type(payload).__name__}"
        )

    prefixed_keys = any(
        name.startswith(("contact_encoder.", "module.contact_encoder."))
        for name in state
    )
    encoder_state = {}
    for name, value in state.items():
        if name.startswith("module.contact_encoder."):
            name = name.removeprefix("module.contact_encoder.")
        elif name.startswith("contact_encoder."):
            name = name.removeprefix("contact_encoder.")
        elif prefixed_keys:
            # Spatial checkpoints also contain the old geometry-based builder
            # and memory. They are not compatible with the state-only model.
            continue
        encoder_state[name] = value

    load_result = model.thermal_encoder.contact_encoder.load_state_dict(
        encoder_state,
        strict=False,
    )
    if load_result.unexpected_keys or load_result.missing_keys:
        raise RuntimeError(
            "Thermal encoder checkpoint mismatch: "
            f"unexpected={load_result.unexpected_keys}, "
            f"missing={load_result.missing_keys}"
        )
    logging.info("Loaded thermal encoder weights from %s", path)


def _enable_thermal_flow_parameters(model: ThermalPI0Pytorch) -> int:
    """Enable only thermal parameters used by the prefix/flow path.

    The current training contract has thermal observations but no privileged
    temperature/validity labels. The three encoder auxiliary heads therefore do
    not participate in backward and must stay frozen for DDP.
    """
    if model.thermal_encoder is None:
        raise RuntimeError("thermal model was constructed without an encoder")
    count = 0
    auxiliary_heads = (
        ".temp_mean_head.",
        ".temp_logvar_head.",
        ".valid_head.",
    )
    for name, parameter in model.named_parameters():
        if name.startswith("thermal_encoder."):
            uses_flow_gradient = not any(head in name for head in auxiliary_heads)
            parameter.requires_grad_(uses_flow_gradient)
            if uses_flow_gradient:
                count += parameter.numel()
    if count == 0:
        raise RuntimeError("thermal encoder has no trainable parameters")
    return count


def _freeze_thermal_auxiliary_heads(model: ThermalPI0Pytorch) -> None:
    """Keep unused supervised heads out of a flow-only DDP graph."""
    auxiliary_heads = (
        ".temp_mean_head.",
        ".temp_logvar_head.",
        ".valid_head.",
    )
    for name, parameter in model.named_parameters():
        if name.startswith("thermal_encoder.") and any(
            head in name for head in auxiliary_heads
        ):
            parameter.requires_grad_(False)


def _configure_thermal_trainability(
    model: ThermalPI0Pytorch,
    config: ThermalTrainConfig,
) -> None:
    if config.lora.enabled and config.thermal_stage is not None:
        raise ValueError("LoRA training and thermal_stage cannot be enabled together")

    if config.lora.enabled:
        replaced = inject_lora(model, config.lora)
        counts = configure_lora_training(model, config.lora)
        thermal_parameters = _enable_thermal_flow_parameters(model)
        logging.info(
            "Injected LoRA into %d linear layers: %s; enabled %d thermal parameters",
            len(replaced),
            counts,
            thermal_parameters,
        )
    elif config.thermal_stage is not None:
        counts = configure_stage(model, config.thermal_stage)
        _freeze_thermal_auxiliary_heads(model)
        logging.info("Configured thermal stage %d: %s", config.thermal_stage, counts)
    else:
        freeze_model(model, config)
        _enable_thermal_flow_parameters(model)


def move_thermal_observation(
    observation: Observation,
    device: torch.device,
) -> Observation:
    """Move Pi0.5 and thermal observation fields to the training device."""
    return Observation(
        images={
            key: value.to(device, non_blocking=True)
            for key, value in observation.images.items()
        },
        image_masks={
            key: value.to(device, non_blocking=True)
            for key, value in observation.image_masks.items()
        },
        state=observation.state.to(device, non_blocking=True),
        tokenized_prompt=observation.tokenized_prompt.to(device, non_blocking=True),
        tokenized_prompt_mask=observation.tokenized_prompt_mask.to(
            device,
            non_blocking=True,
        ),
        token_ar_mask=(
            None
            if observation.token_ar_mask is None
            else observation.token_ar_mask.to(device, non_blocking=True)
        ),
        token_loss_mask=(
            None
            if observation.token_loss_mask is None
            else observation.token_loss_mask.to(device, non_blocking=True)
        ),
        thermal_window=(
            None
            if observation.thermal_window is None
            else observation.thermal_window.to(device, non_blocking=True)
        ),
        thermal_window_time_mask=(
            None
            if observation.thermal_window_time_mask is None
            else observation.thermal_window_time_mask.to(device, non_blocking=True)
        ),
    )


def train_thermal_loop(config: ThermalTrainConfig) -> None:
    """Pi0.5 training loop with the thermal encoder in the autograd path."""
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or dist.get_rank() == 0
    set_seed(config.seed, local_rank)

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Created experiment checkpoint directory: %s", config.checkpoint_dir)
    logging.info("Created experiment log directory: %s", config.log_dir)

    if is_main:
        init_wandb(config, resuming=config.resume, enabled=config.wandb_enabled)

    world_size = dist.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        "Using batch size per GPU: %d (total batch size across %d GPUs: %d)",
        effective_batch_size,
        world_size,
        config.batch_size,
    )
    loader = build_datasets(config)

    object.__setattr__(config.model_config, "dtype", config.pytorch_training_precision)
    model = ThermalPI0Pytorch(
        config.model_config,
        config.thermal_config,
        thermal_loss_weights=config.thermal_loss_weights,
        thermal_num_heads=config.thermal_num_heads,
        thermal_dropout=config.thermal_dropout,
    ).to(device)

    if config.pytorch_weight_path is not None:
        logging.info("Loading dense Pi0.5 base from: %s", config.pytorch_weight_path)
        _load_dense_weights(model, config.pytorch_weight_path, device)
    if config.thermal_encoder_weight_path is not None:
        _load_thermal_encoder_weights(
            model,
            config.thermal_encoder_weight_path,
            device,
        )

    _configure_thermal_trainability(model, config)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        enable_gradient_checkpointing = True
    else:
        enable_gradient_checkpointing = False
    logging.info(
        "Gradient checkpointing enabled=%s",
        enable_gradient_checkpointing,
    )

    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_thermal_model_creation")

    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
            "max_split_size_mb:128,expandable_segments:True"
        )

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )

    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if is_main:
        n_trainable = sum(parameter.numel() for parameter in trainable_params)
        n_total = sum(parameter.numel() for parameter in model.parameters())
        logging.info(
            "Trainable params: %.2fM / %.2fM",
            n_trainable / 1e6,
            n_total / 1e6,
        )
    if not trainable_params:
        raise RuntimeError("thermal training has no trainable parameters")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.peak_lr,
        betas=(config.optimizer_b1, config.optimizer_b2),
        eps=config.optimizer_eps,
        weight_decay=config.optimizer_weight_decay,
    )

    global_step = 0
    if config.resume:
        global_step = load_checkpoint(
            model,
            optimizer,
            config.load_checkpoint_dir,
            device,
        )
        logging.info("Resumed thermal training from step %d", global_step)

    def lr_schedule(step: int) -> float:
        if step < config.warmup_steps:
            initial_lr = config.peak_lr / (config.warmup_steps + 1)
            return initial_lr + (config.peak_lr - initial_lr) * step / config.warmup_steps
        progress = min(
            1.0,
            (step - config.warmup_steps)
            / max(1, config.decay_steps - config.warmup_steps),
        )
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return config.end_lr + (config.peak_lr - config.end_lr) * cosine

    model.train()
    start_time = time.time()
    interval_infos: list[dict[str, float]] = []
    pbar = (
        tqdm.tqdm(
            total=config.num_train_steps,
            initial=global_step,
            desc="Thermal training",
            disable=not is_main,
        )
        if is_main
        else None
    )

    while global_step < config.num_train_steps:
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // max(1, len(loader)))

        for observation, actions in loader:
            if global_step >= config.num_train_steps:
                break

            observation = move_thermal_observation(observation, device)
            actions = actions.to(device=device, dtype=torch.float32)
            if observation.thermal_window is None:
                raise RuntimeError("data loader did not provide thermal_window")

            for group in optimizer.param_groups:
                group["lr"] = lr_schedule(global_step)

            policy = (
                model.module
                if isinstance(model, torch.nn.parallel.DistributedDataParallel)
                else model
            )
            loss_dict = policy.compute_loss_dict(observation, actions)
            loss = loss_dict["total"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite thermal loss at step {global_step}: {loss_dict}"
                )
            loss.backward()

            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_thermal_backward")

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.optimizer_clip_gradient_norm,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if config.zero_grad_double_check:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.detach_()
                        parameter.grad = None

            if is_main:
                interval_infos.append(
                    {
                        name: float(value.detach().mean())
                        for name, value in loss_dict.items()
                    }
                    | {
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "grad_norm": (
                            float(grad_norm)
                            if isinstance(grad_norm, torch.Tensor)
                            else float(grad_norm)
                        ),
                    }
                )

            if is_main and global_step % config.log_interval == 0 and interval_infos:
                elapsed = time.time() - start_time
                averages = {
                    name: float(np.mean([info[name] for info in interval_infos]))
                    for name in interval_infos[0]
                }
                logging.info(
                    "step=%d flow=%.4f total=%.4f lr=%.2e grad_norm=%.2f time=%.1fs",
                    global_step,
                    averages["flow"],
                    averages["total"],
                    averages["learning_rate"],
                    averages["grad_norm"],
                    elapsed,
                )
                if config.wandb_enabled:
                    wandb.log(
                        {
                            "loss": averages["total"],
                            "flow_loss": averages["flow"],
                            "learning_rate": averages["learning_rate"],
                            "grad_norm": averages["grad_norm"],
                            "step": global_step,
                            "time_per_step": elapsed / max(1, len(interval_infos)),
                        },
                        step=global_step,
                    )
                start_time = time.time()
                interval_infos = []

            global_step += 1
            save_checkpoint(
                model,
                optimizer,
                global_step,
                config,
                is_main,
                config.data_config,
            )
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {
                        "loss": f"{float(loss.detach()):.4f}",
                        "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                        "step": global_step,
                    }
                )

    if pbar is not None:
        pbar.close()
    if is_main and config.wandb_enabled:
        wandb.finish()
    cleanup_ddp()


def main(
    config_name: str,
    run_dir: str | None = None,
    exp_name: str | None = None,
    thermal_stage: int | None = None,
    thermal_window_size: int | None = None,
    thermal_signal_dim: int | None = None,
    thermal_num_heads: int | None = None,
    thermal_dropout: float | None = None,
) -> None:
    init_logging()
    from configs.configs import ALLCONFIGS

    if config_name not in ALLCONFIGS:
        raise ValueError(
            f"Unknown config name {config_name!r}. Available: {sorted(ALLCONFIGS)}"
        )

    bundle = ALLCONFIGS[config_name]
    base_train_config: TrainConfig = bundle["train_config"]
    configured_thermal = bundle.get("thermal_config")
    if configured_thermal is None:
        configured_thermal = ThermalPi0Config(enabled=True)
    elif isinstance(configured_thermal, Mapping):
        configured_thermal = ThermalPi0Config(**dict(configured_thermal))
    elif not isinstance(configured_thermal, ThermalPi0Config):
        raise TypeError(
            f"{config_name}.thermal_config must be ThermalPi0Config or mapping"
        )
    thermal_overrides = {}
    if thermal_window_size is not None:
        thermal_overrides["window_size"] = thermal_window_size
    if thermal_signal_dim is not None:
        thermal_overrides["signal_dim"] = thermal_signal_dim
    thermal_config = dataclasses.replace(configured_thermal, **thermal_overrides)
    if thermal_stage is None:
        thermal_stage = bundle.get("thermal_stage")
    if thermal_num_heads is None:
        thermal_num_heads = int(bundle.get("thermal_num_heads", 8))
    if thermal_dropout is None:
        thermal_dropout = float(bundle.get("thermal_dropout", 0.0))
    thermal_encoder_weight_path = bundle.get("thermal_encoder_weight_path")
    data_config = prepare_thermal_data_config(
        bundle["data_config"],
        thermal_config,
    )
    config = _thermal_train_config(
        base_train_config,
        thermal_config=thermal_config,
        thermal_stage=thermal_stage,
        thermal_num_heads=thermal_num_heads,
        thermal_dropout=thermal_dropout,
        thermal_loss_weights={},
        thermal_encoder_weight_path=thermal_encoder_weight_path,
    )
    if run_dir is not None:
        config.run_dir = run_dir
    if exp_name is not None:
        config.exp_name = exp_name
    config.data_config = data_config
    config.model_config = bundle["model_config"]

    if config.model_config.action_dim != 32:
        raise ValueError(
            "Thermal-π0.5 expects model action_dim=32 and pads robot state/actions "
            f"through DataConfig; got {config.model_config.action_dim}"
        )

    logging.info("Loaded thermal config from %r", config_name)
    logging.info(
        "Thermal window: %d x %d",
        thermal_config.window_size,
        thermal_config.signal_dim,
    )
    logging.info("Checkpoints -> %s", config.checkpoint_dir)
    train_thermal_loop(config)


if __name__ == "__main__":
    tyro.cli(main)
