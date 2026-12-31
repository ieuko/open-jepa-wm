"""On-the-fly visual distractors for robustness stress tests.

Supports two distractor classes:
  1. Random Gaussian pixel noise (unpredictable, zero-mean, per-frame independent)
  2. Predictable moving geometric shapes (bouncing squares/disks unaffected by actions)
"""

from __future__ import annotations

import torch

from jepa_wm.config import DistractorConfig


class MovingShapesDistractor:
    """Renders deterministic bouncing shapes with random initial positions/velocities.

    Completely unaffected by agent actions — tests whether the world model
    filters out predictable, action-independent background distractors.
    """

    def __init__(
        self,
        num_shapes: int = 3,
        intensity: float = 0.35,
        min_size: int = 4,
        max_size: int = 8,
        img_size: int = 48,
    ) -> None:
        self.num_shapes = num_shapes
        self.intensity = intensity
        self.min_size = min_size
        self.max_size = max_size
        self.img_size = img_size

    def sample_params(
        self,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        s = self.num_shapes
        sz = float(self.img_size)
        sizes = torch.randint(
            self.min_size, self.max_size + 1, (batch_size, s), device=device, generator=generator
        ).float()
        pos0 = torch.rand((batch_size, s, 2), device=device, generator=generator) * (sz - sizes.unsqueeze(-1)).clamp(min=1.0)
        vel = (torch.rand((batch_size, s, 2), device=device, generator=generator) * 2.0 - 1.0) * 2.2
        is_circle = (torch.rand((batch_size, s), device=device, generator=generator) > 0.5).float()
        sign = torch.where(
            torch.rand((batch_size, s), device=device, generator=generator) > 0.5,
            torch.ones((batch_size, s), device=device),
            -torch.ones((batch_size, s), device=device),
        )
        return {"pos0": pos0, "vel": vel, "sizes": sizes, "is_circle": is_circle, "sign": sign}

    def render_sequence(
        self,
        frames: torch.Tensor,
        params: dict[str, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
        t_offset: int = 0,
    ) -> torch.Tensor:
        """Overlay bouncing shapes onto frames of shape (B, T, 1, H, W)."""
        b, t, c, h, w = frames.shape
        device = frames.device
        dtype = frames.dtype
        if params is None:
            params = self.sample_params(b, device=device, generator=generator)

        pos0 = params["pos0"]  # (B, S, 2)
        vel = params["vel"]  # (B, S, 2)
        sizes = params["sizes"]  # (B, S)
        is_circle = params["is_circle"]  # (B, S)
        sign = params["sign"]  # (B, S)

        ts = torch.arange(t_offset, t_offset + t, device=device, dtype=torch.float32).view(1, t, 1, 1)
        span_y = (float(h) - sizes).clamp(min=1.0).unsqueeze(1)  # (B, 1, S)
        span_x = (float(w) - sizes).clamp(min=1.0).unsqueeze(1)  # (B, 1, S)

        # Triangle-wave reflection for smooth bouncing trajectories
        raw_y = pos0[:, :, 0:1].unsqueeze(1) + vel[:, :, 0:1].unsqueeze(1) * ts  # (B, T, S, 1)
        raw_x = pos0[:, :, 1:2].unsqueeze(1) + vel[:, :, 1:2].unsqueeze(1) * ts
        sy = span_y.unsqueeze(-1)
        sx = span_x.unsqueeze(-1)
        py = sy - torch.abs((raw_y % (2.0 * sy)) - sy)  # (B, T, S, 1)
        px = sx - torch.abs((raw_x % (2.0 * sx)) - sx)  # (B, T, S, 1)

        cy = py.squeeze(-1) + 0.5 * sizes.unsqueeze(1)  # (B, T, S)
        cx = px.squeeze(-1) + 0.5 * sizes.unsqueeze(1)
        half = 0.5 * sizes.unsqueeze(1)  # (B, 1, S)

        grid_y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, h, 1)
        grid_x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, 1, w)

        py_min = py.squeeze(-1).unsqueeze(-1).unsqueeze(-1)
        px_min = px.squeeze(-1).unsqueeze(-1).unsqueeze(-1)
        sz_e = sizes.view(b, 1, -1, 1, 1)
        in_square = (
            (grid_y >= py_min)
            & (grid_y < py_min + sz_e)
            & (grid_x >= px_min)
            & (grid_x < px_min + sz_e)
        )

        dy = grid_y - cy.unsqueeze(-1).unsqueeze(-1)
        dx = grid_x - cx.unsqueeze(-1).unsqueeze(-1)
        half_e = half.unsqueeze(-1).unsqueeze(-1)
        in_circle = (dy * dy + dx * dx) <= (half_e * half_e)
        circ_mask = is_circle.view(b, 1, -1, 1, 1) > 0.5
        mask = torch.where(circ_mask, in_circle, in_square).to(dtype=dtype)

        overlay = (mask * sign.view(b, 1, -1, 1, 1).to(dtype=dtype) * self.intensity).sum(dim=2, keepdim=True)
        # Keep foreground dark/high-contrast shapes visible cleanly; blend mildly onto background
        return (frames + overlay).clamp(0.0, 1.0)


def apply_distractors_batch(
    frames: torch.Tensor,
    cfg: DistractorConfig,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply configured distractors to (B, T, 1, H, W) frames in [0, 1]."""
    if cfg.mode == "none":
        return frames
    out = frames
    if cfg.mode in ("moving_shapes", "both"):
        ms = MovingShapesDistractor(
            num_shapes=cfg.num_shapes,
            intensity=cfg.shape_intensity,
            min_size=cfg.shape_min_size,
            max_size=cfg.shape_max_size,
            img_size=frames.shape[-1],
        )
        out = ms.render_sequence(out, generator=generator)
    if cfg.mode in ("gaussian", "both"):
        noise = torch.randn(
            out.shape, device=out.device, dtype=out.dtype, generator=generator
        ) * cfg.gaussian_std
        out = (out + noise).clamp(0.0, 1.0)
    return out
