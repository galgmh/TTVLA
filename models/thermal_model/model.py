"""Thermal-π0.5：直接接入热觉感知的 Pi0.5 策略。

本模型保持 ``pi05_model.model.PI0Pytorch`` 的 flow-matching、Action Expert
和采样接口不变，只把热觉编码器产生的 token 追加到
``[image | language | thermal]`` prefix。这样纯 Pi0.5 checkpoint 的骨干
参数可以直接复用，热觉模块则作为新增参数加载。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from pi05_model.config import Pi0Config
from pi05_model.model import PI0Pytorch, make_att_2d_masks
from thermal_model.config import ThermalPi0Config
from thermal_model.contact_encoder import ThermalContactEncoder
from thermal_model.memory_bank import ThermalMemoryBank
from thermal_model.observation import IntegratedThermalOutput
from thermal_model.pi05_training.losses import compute_thermal_losses
from thermal_model.prefix_adapter import ThermalPrefixAdapter
from thermal_model.spatial_memory import StateContactTokenBuilder, ThermalSpatialMemory

if TYPE_CHECKING:
    from thermal_model.pi05_training.labels import ThermalSupervision


class IntegratedThermalEncoder(nn.Module):
    """把当前热触觉窗口和内部完成接触记忆压成M个prefix token。"""

    def __init__(
        self,
        config: ThermalPi0Config,
        paligemma_width: int,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.config = config
        self.paligemma_width = paligemma_width
        self.contact_encoder = ThermalContactEncoder(
            signal_dim=config.signal_dim,
            latent_dim=config.thermal_latent_dim,
            logvar_min=config.contact_logvar_min,
            logvar_max=config.contact_logvar_max,
        )
        self.contact_builder = StateContactTokenBuilder(
            latent_dim=config.thermal_latent_dim,
            state_dim=8,
            hidden_dim=config.hidden_dim,
        )
        self.spatial_memory = ThermalSpatialMemory(
            hidden_dim=config.hidden_dim, num_spatial_tokens=config.num_spatial_tokens,
            num_heads=num_heads, dropout=dropout,
        )
        self.prefix_adapter = ThermalPrefixAdapter(
            hidden_dim=config.hidden_dim, paligemma_width=paligemma_width,
            adapter_hidden_dim=config.prefix_adapter_hidden_dim, gate_init=config.prefix_gate_init,
        )
        self.memory_bank = ThermalMemoryBank(
            config.memory_size, config.hidden_dim,
            on_threshold=config.contact_on_threshold,
            off_threshold=config.contact_off_threshold,
            on_steps=config.contact_on_steps,
            off_steps=config.contact_off_steps,
            momentum=config.active_token_momentum,
        )

    def reset_memory(self, batch_size: int | None = None, *, device=None, dtype=None) -> None:
        """新episode开始时调用；不传batch_size则完全清除，下一次前向自动初始化。"""
        if batch_size is None:
            self.memory_bank.clear()
            return
        parameter = next(self.parameters())
        self.memory_bank.reset(
            batch_size, device=parameter.device if device is None else torch.device(device),
            dtype=parameter.dtype if dtype is None else dtype,
        )

    def _get(self, observation, name: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        value = getattr(observation, name, None)
        if value is None:
            raise ValueError(f"thermal_enabled=True时observation.{name}不能为None")
        return value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device=device)

    def _validate_shapes(self, observation) -> None:
        required = ("thermal_window", "thermal_window_time_mask", "state")
        missing = [name for name in required if getattr(observation, name, None) is None]
        if missing:
            raise ValueError(f"thermal_enabled=True时observation缺少字段: {missing}")
        window = observation.thermal_window
        expected = (self.config.window_size, self.config.signal_dim)
        if window.dim() != 3 or tuple(window.shape[1:]) != expected:
            raise ValueError(f"thermal_window必须为[B,L,C]且L/C={expected}，得到{tuple(window.shape)}")
        if observation.thermal_window_time_mask.shape != window.shape[:2]:
            raise ValueError("thermal_window_time_mask必须为[B,L]")

    def _encode_current(self, observation):
        parameter = next(self.parameters())
        dtype, device = parameter.dtype, parameter.device
        window = self._get(observation, "thermal_window", dtype, device)
        time_mask = self._get(observation, "thermal_window_time_mask", dtype, device).bool()
        contact = self.contact_encoder(window, time_mask)
        state = self._get(observation, "state", dtype, device)[..., :8]
        token = self.contact_builder(contact.latent, state)
        return contact, token, time_mask.any(dim=1)

    def _memory_input(self, token, contact, window_present, *, update_memory: bool):
        probability = torch.sigmoid(contact.valid_logit)
        if update_memory:
            self.memory_bank.update(token, probability)
            return self.memory_bank.read_with_current(token, probability)
        # 训练batch默认相互独立：只使用当前临时token，不持久化跨样本状态。
        return token[:, None], window_present[:, None]

    def forward(self, observation, *, update_memory: bool = False) -> IntegratedThermalOutput:
        """把当前热觉记忆转换成供 π0.5 使用的 thermal prefix。"""
        self._validate_shapes(observation)
        parameter = next(self.parameters())
        dtype, device = parameter.dtype, parameter.device

        contact, current_token, present = self._encode_current(observation)
        tokens, token_mask = self._memory_input(
            current_token, contact, present, update_memory=update_memory
        )
        memory = self.spatial_memory(tokens, token_mask)
        prefix_tokens = self.prefix_adapter(memory.spatial_latents)
        prefix_mask = torch.ones(prefix_tokens.shape[:2], dtype=torch.bool, device=device)
        return IntegratedThermalOutput(
            prefix_tokens=prefix_tokens, prefix_mask=prefix_mask, contact=contact,
            spatial_latents=memory.spatial_latents,
        )


class ThermalPI0Pytorch(PI0Pytorch):
    """Pi0.5 policy with an online thermal-tactile prefix branch.

    ``thermal_config.enabled=False`` 时不创建任何热觉参数，前向和采样完全
    委托给父类，因此可与纯 Pi0.5 checkpoint 完全兼容。启用时，训练前向
    将热觉 prefix 与图像、语言 token 拼接；推理时同步更新在线接触记忆。
    """

    def __init__(
        self,
        config: Pi0Config,
        thermal_config: ThermalPi0Config | Mapping[str, Any] | None = None,
        *,
        thermal_loss_weights: Mapping[str, float] | None = None,
        thermal_num_heads: int = 8,
        thermal_dropout: float = 0.0,
    ) -> None:
        super().__init__(config)

        if thermal_config is None:
            thermal_config = getattr(config, "thermal", None)
        resolved_thermal_config = self._resolve_thermal_config(thermal_config)
        self.thermal_config = resolved_thermal_config
        self.thermal_encoder: IntegratedThermalEncoder | None = None
        self.thermal_loss_weights = dict(thermal_loss_weights or {})

        if resolved_thermal_config.enabled:
            paligemma_width = int(
                self.paligemma_with_expert.paligemma.language_model.config.hidden_size
            )
            self.thermal_encoder = IntegratedThermalEncoder(
                config=resolved_thermal_config,
                paligemma_width=paligemma_width,
                num_heads=thermal_num_heads,
                dropout=thermal_dropout,
            )

        # 父类在 __init__ 中编译的是父类方法。启用子类 sample_actions 后，
        # 替换 instance 属性，确保 torch.compile 包裹的是热觉采样路径。
        if config.pytorch_compile_mode is not None:
            self.__dict__.pop("sample_actions", None)
            self.sample_actions = torch.compile(
                self.sample_actions,
                mode=config.pytorch_compile_mode,
            )

    @staticmethod
    def _resolve_thermal_config(
        thermal_config: ThermalPi0Config | Mapping[str, Any] | None,
    ) -> ThermalPi0Config:
        if thermal_config is None:
            return ThermalPi0Config()
        if isinstance(thermal_config, ThermalPi0Config):
            return thermal_config
        if isinstance(thermal_config, Mapping):
            return ThermalPi0Config(**dict(thermal_config))
        raise TypeError(
            "thermal_config 必须是 ThermalPi0Config、mapping 或 None，"
            f"得到 {type(thermal_config).__name__}"
        )

    @property
    def thermal_enabled(self) -> bool:
        return self.thermal_encoder is not None

    def reset_thermal_memory(
        self,
        batch_size: int | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """重置在线接触记忆；每个新 episode 开始时调用一次。"""
        if self.thermal_encoder is None:
            return
        self.thermal_encoder.reset_memory(
            batch_size,
            device=device,
            dtype=dtype,
        )

    def _encode_thermal(
        self,
        observation,
        *,
        update_memory: bool,
    ) -> IntegratedThermalOutput:
        if self.thermal_encoder is None:
            raise RuntimeError("thermal_encoder 未启用")
        return self.thermal_encoder(observation, update_memory=update_memory)

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        thermal_tokens: torch.Tensor | None = None,
        thermal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造 ``[image | language | thermal]`` 双向 attention prefix。"""
        embs, pad_masks, att_marks = super().embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
        )
        if thermal_tokens is None:
            return embs, pad_masks, att_marks
        if thermal_mask is None:
            raise ValueError("提供 thermal_tokens 时必须同时提供 thermal_mask")
        if thermal_tokens.ndim != 3:
            raise ValueError(
                f"thermal_tokens 必须为 [B,M,W]，得到 {tuple(thermal_tokens.shape)}"
            )
        batch_size, num_thermal_tokens, width = thermal_tokens.shape
        if batch_size != embs.shape[0] or width != embs.shape[-1]:
            raise ValueError(
                "thermal_tokens 的 batch/width 必须与 Pi0.5 prefix 一致，"
                f"得到 {tuple(thermal_tokens.shape)} vs {tuple(embs.shape)}"
            )
        if thermal_mask.shape != (batch_size, num_thermal_tokens):
            raise ValueError(
                "thermal_mask 必须为 [B,M]，"
                f"得到 {tuple(thermal_mask.shape)}"
            )

        thermal_embs = thermal_tokens.to(dtype=embs.dtype, device=embs.device)
        thermal_pad = thermal_mask.to(dtype=torch.bool, device=embs.device)
        # prefix 的所有 token 同属一个完整 attention block。
        thermal_att = torch.zeros(
            batch_size,
            num_thermal_tokens,
            dtype=att_marks.dtype,
            device=att_marks.device,
        )
        return (
            torch.cat([embs, thermal_embs], dim=1),
            torch.cat([pad_masks, thermal_pad], dim=1),
            torch.cat([att_marks, thermal_att], dim=1),
        )

    def _forward_thermal_flow(
        self,
        observation,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, IntegratedThermalOutput]:
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=True)
        )
        thermal_output = self._encode_thermal(observation, update_memory=False)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            thermal_tokens=thermal_output.prefix_tokens,
            thermal_mask=thermal_output.prefix_mask,
        )
        suffix_embs, suffix_pad, suffix_att, adarms_cond = self.embed_suffix(
            state,
            x_t,
            time,
        )

        lm_dtype = (
            self.paligemma_with_expert.paligemma.language_model.layers[0]
            .self_attn.q_proj.weight.dtype
        )
        if lm_dtype == torch.bfloat16:
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_marks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_marks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_4d = self._mask_to_4d_additive(att_2d)

        def forward_func(
            prefix_embs,
            suffix_embs,
            att_2d_4d,
            position_ids,
            adarms_cond,
        ):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func,
            prefix_embs,
            suffix_embs,
            att_2d_4d,
            position_ids,
            adarms_cond,
        )
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(
            dtype=torch.float32
        )
        v_t = self._apply_checkpoint(self.action_out_proj, suffix_out)
        return F.mse_loss(u_t, v_t, reduction="none"), thermal_output

    def forward(
        self,
        observation,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """返回与纯 Pi0.5 相同形状的逐元素 flow-matching loss。"""
        if self.thermal_encoder is None:
            return super().forward(
                observation,
                actions,
                noise=noise,
                time=time,
            )
        loss, _ = self._forward_thermal_flow(
            observation,
            actions,
            noise=noise,
            time=time,
        )
        return loss

    def _thermal_loss_dict(
        self,
        thermal_output: IntegratedThermalOutput,
        supervision: ThermalSupervision,
    ) -> dict[str, torch.Tensor]:
        terms = compute_thermal_losses(
            thermal_output,
            supervision,
            self.thermal_loss_weights,
        )
        losses = dict(terms)
        for name in ("contact_temp", "contact_valid"):
            losses[f"weighted_{name}"] = (
                terms[name] * float(self.thermal_loss_weights.get(name, 1.0))
            )
        return losses

    def compute_loss_dict(
        self,
        observation,
        actions: torch.Tensor,
        supervision: ThermalSupervision | None = None,
        *,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """计算 flow loss 和可选热觉辅助 loss，供分阶段训练直接使用。"""
        if self.thermal_encoder is None:
            flow = super().forward(
                observation,
                actions,
                noise=noise,
                time=time,
            ).mean()
            return {"flow": flow, "total": flow}

        flow_elements, thermal_output = self._forward_thermal_flow(
            observation,
            actions,
            noise=noise,
            time=time,
        )
        flow = flow_elements.mean()
        losses: dict[str, torch.Tensor] = {"flow": flow}
        if supervision is not None:
            losses.update(self._thermal_loss_dict(thermal_output, supervision))
            losses["total"] = (
                flow
                + losses["weighted_contact_temp"]
                + losses["weighted_contact_valid"]
            )
        else:
            losses["total"] = flow
        return losses

    def compute_thermal_only_loss_dict(
        self,
        observation,
        supervision: ThermalSupervision | None,
    ) -> dict[str, torch.Tensor]:
        """只计算热觉监督项，用于编码器/热觉分支的独立优化。"""
        if self.thermal_encoder is None:
            raise RuntimeError("thermal_encoder 未启用")
        if supervision is None:
            raise ValueError("缺少 ThermalSupervision，无法计算热觉辅助损失")
        thermal_output = self._encode_thermal(observation, update_memory=False)
        losses = self._thermal_loss_dict(thermal_output, supervision)
        losses["total"] = (
            losses["weighted_contact_temp"] + losses["weighted_contact_valid"]
        )
        return losses

    @staticmethod
    def _thermal_diagnostics(
        thermal_output: IntegratedThermalOutput,
    ) -> dict[str, torch.Tensor]:
        return {
            "contact_probability": torch.sigmoid(
                thermal_output.contact.valid_logit
            ),
            "contact_temp_c": thermal_output.contact.temp_mean_c,
            "contact_temp_logvar": thermal_output.contact.temp_logvar,
            "thermal_prefix_norm": torch.linalg.vector_norm(
                thermal_output.prefix_tokens,
                dim=-1,
            ),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise: torch.Tensor | None = None,
        num_steps: int = 10,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """执行 Pi0.5 flow-matching 去噪，并可选返回热觉诊断。"""
        if self.thermal_encoder is None:
            actions = super().sample_actions(
                device,
                observation,
                noise=noise,
                num_steps=num_steps,
            )
            if return_diagnostics:
                return actions, {}
            return actions

        bsize = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (bsize, self.config.action_horizon, self.config.action_dim),
                device,
            )

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        thermal_output = self._encode_thermal(
            observation,
            update_memory=not self.training,
        )
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            thermal_tokens=thermal_output.prefix_tokens,
            thermal_mask=thermal_output.prefix_mask,
        )
        prefix_att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        prefix_position_ids = torch.cumsum(prefix_pad, dim=1) - 1
        prefix_att_2d_4d = self._mask_to_4d_additive(prefix_att_2d)

        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (  # noqa: SLF001
            "eager"
        )
        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            v_t = self.denoise_step(
                state,
                prefix_pad,
                past_key_values,
                x_t,
                time.expand(bsize),
            )
            x_t = x_t + dt * v_t
            time += dt

        if return_diagnostics:
            return x_t, self._thermal_diagnostics(thermal_output)
        return x_t


__all__ = ["IntegratedThermalEncoder", "ThermalPI0Pytorch"]
