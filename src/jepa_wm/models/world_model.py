"""Combined JEPA World Model wrapper."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_wm.config import ModelConfig
from jepa_wm.models.encoder import FactorizedTokenEncoder
from jepa_wm.models.predictor import GatedResidualPredictor


class JEPAWorldModel(nn.Module):
    """Joint-Embedding Predictive Architecture world model (~388k params)."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoder = FactorizedTokenEncoder(self.cfg)
        self.predictor = GatedResidualPredictor(self.cfg)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return self.encoder(frames)

    def encode_with_stats(self, frames: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.encoder.encode_with_stats(frames)

    def rollout_from_latents(
        self,
        z_curr: torch.Tensor,
        z_prev: torch.Tensor,
        actions: torch.Tensor,
        a_prev_init: torch.Tensor | None = None,
        has_prev_init: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictor.rollout(
            z_curr=z_curr,
            z_prev=z_prev,
            actions=actions,
            a_prev_init=a_prev_init,
            has_prev_init=has_prev_init,
        )

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def param_breakdown(self) -> dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        pred = sum(p.numel() for p in self.predictor.parameters())
        return {
            "encoder_total": enc,
            "predictor_total": pred,
            "total": enc + pred,
            "encoder_stem": sum(p.numel() for p in self.encoder.stem.parameters()),
            "encoder_attn_head": sum(p.numel() for p in self.encoder.attn_head.parameters()),
            "encoder_log_temp": int(self.encoder.log_temp.numel()),
            "encoder_metric": sum(p.numel() for p in self.encoder.metric.parameters()),
        }
