"""Gated identity-residual latent predictor with 2-frame history."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_wm.config import ModelConfig


class RMSNorm(nn.Module):
    """RMSNorm compatible with PyTorch 2.2+ (no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GatedResidualPredictor(nn.Module):
    """Predict z_{t+1} = z_t + sigmoid(g_t) * delta_t (+ linear action skip).

    Input vector:
        h_t = [z_t (D), z_t - z_{t-1} (D), a_t (A), a_{t-1} (A), m_t (1)]
    where m_t = 1 when t > 0 (valid previous frame) else 0 with dz = 0, a_{t-1} = 0.
    """

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        d = self.cfg.embed_dim
        a = self.cfg.action_dim
        h = self.cfg.hidden_dim

        in_dim = 2 * d + 2 * a + 1
        self.in_proj = nn.Linear(in_dim, h)
        self.norm1 = RMSNorm(h, eps=self.cfg.rms_eps)
        self.mid_proj = nn.Linear(h, h)
        self.norm2 = RMSNorm(h, eps=self.cfg.rms_eps)
        self.out_proj = nn.Linear(h, 2 * d)
        self.act = nn.SiLU()
        self.direct_a = (
            nn.Linear(2 * a, d, bias=False) if getattr(self.cfg, "direct_action_path", True) else None
        )
        self._init_weights()

    def _init_weights(self) -> None:
        d = self.cfg.embed_dim
        a = self.cfg.action_dim
        for layer in (self.in_proj, self.mid_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        # Near-identity output initialization: small delta, closed gate (sigmoid ≈ 0.1)
        nn.init.normal_(self.out_proj.weight[:d], mean=0.0, std=self.cfg.delta_init_std)
        nn.init.zeros_(self.out_proj.bias[:d])
        nn.init.normal_(self.out_proj.weight[d:], mean=0.0, std=self.cfg.delta_init_std)
        nn.init.constant_(self.out_proj.bias[d:], self.cfg.gate_bias_init)
        if self.direct_a is not None:
            nn.init.normal_(self.direct_a.weight[:, :a], mean=0.0, std=self.cfg.direct_a0_init_std)
            nn.init.zeros_(self.direct_a.weight[:, a:])

    def forward_step(
        self,
        z_curr: torch.Tensor,
        z_prev: torch.Tensor,
        a_curr: torch.Tensor,
        a_prev: torch.Tensor,
        has_prev: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step prediction returning (z_next, gate)."""
        b, d = z_curr.shape
        if isinstance(has_prev, (int, float)):
            mask = torch.full((b, 1), float(has_prev), device=z_curr.device, dtype=z_curr.dtype)
        else:
            mask = has_prev.reshape(b, 1).to(device=z_curr.device, dtype=z_curr.dtype)

        dz = torch.where(mask > 0.0, (z_curr - z_prev) * mask, torch.zeros_like(z_curr))
        ap = torch.where(mask > 0.0, a_prev * mask, torch.zeros_like(a_prev))
        h_in = torch.cat([z_curr, dz, a_curr, ap, mask], dim=-1)
        h = self.act(self.norm1(self.in_proj(h_in)))
        h = self.act(self.norm2(self.mid_proj(h)))
        out = self.out_proj(h)
        delta, gate_logits = out[..., :d], out[..., d:]

        if getattr(self.cfg, "fp32_latent", True):
            dev_type = z_curr.device.type if z_curr.device.type in ("cuda", "cpu") else "cpu"
            with torch.autocast(device_type=dev_type, enabled=False):
                gate = torch.sigmoid(gate_logits.float())
                z_next = z_curr.float() + gate * delta.float()
                if self.direct_a is not None:
                    a_cat = torch.cat([a_curr.float(), ap.float()], dim=-1)
                    z_next = z_next + self.direct_a(a_cat).float()
        else:
            gate = torch.sigmoid(gate_logits)
            z_next = z_curr + gate * delta
            if self.direct_a is not None:
                a_cat = torch.cat([a_curr, ap], dim=-1)
                z_next = z_next + self.direct_a(a_cat)
        return z_next, gate

    def rollout(
        self,
        z_curr: torch.Tensor,
        z_prev: torch.Tensor,
        actions: torch.Tensor,
        a_prev_init: torch.Tensor | None = None,
        has_prev_init: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively roll out K steps from (z_curr, z_prev)."""
        b, k, a_dim = actions.shape
        if a_prev_init is None:
            a_prev = torch.zeros(b, a_dim, device=actions.device, dtype=actions.dtype)
        else:
            a_prev = a_prev_init

        curr = z_curr
        prev = z_prev
        has_prev: torch.Tensor | float = has_prev_init
        preds = []
        gates = []
        for step in range(k):
            a_curr = actions[:, step]
            nxt, gate = self.forward_step(curr, prev, a_curr, a_prev, has_prev)
            preds.append(nxt)
            gates.append(gate)
            prev = curr
            curr = nxt
            a_prev = a_curr
            has_prev = 1.0

        return torch.stack(preds, dim=1), torch.stack(gates, dim=1)
