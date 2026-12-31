"""Multi-scale log-cosh autoregressive rollout prediction loss."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from jepa_wm.config import HORIZON_SCHEDULE_DEFAULT, LossConfig

SMOOTH_STAGES = (
    (300, 2),
    (600, 4),
    (1200, 8),
    (2000, 16),
    (3000, 25),
    (10**9, 32),
)
SMOOTH_RAMP_STEPS = 200
SPARSE7_HORIZONS = (1, 2, 4, 8, 16, 25, 32)
SPARSE7_WEIGHTS = (0.20, 0.10, 0.10, 0.15, 0.15, 0.20, 0.10)
STOCHASTIC_ANCHORS = (1, 2, 8, 16, 25, 32)


def log_cosh_loss(error: torch.Tensor, delta: float = 0.25) -> torch.Tensor:
    """Overflow-free scaled log-cosh loss: delta^2 * log(cosh(e / delta)).

    Behavior:
      - For |e| << delta: ~ 0.5 * e^2  (smooth L2 gradient near zero)
      - For |e| >> delta: ~ delta * (|e| - delta * log(2))  (robust L1 slope)
    """
    abs_e = error.abs()
    d = float(delta)
    if d <= 0.0:
        raise ValueError(f"log_cosh delta must be > 0, got {d}")
    # log(cosh(u)) = |u| + softplus(-2|u|) - log(2)
    return d * (abs_e + d * F.softplus(-2.0 * abs_e / d) - d * math.log(2.0))


def _base_horizon_weights(max_h: int, ar_mode: str) -> dict[int, float]:
    """Return normalized target weights over horizons <= max_h."""
    if max_h <= 0:
        return {1: 1.0}
    if ar_mode == "sparse7":
        pairs = [(h, w) for h, w in zip(SPARSE7_HORIZONS, SPARSE7_WEIGHTS) if h <= max_h]
        if not pairs:
            return {1: 1.0}
        tot = sum(w for _, w in pairs)
        return {h: w / tot for h, w in pairs}
    if ar_mode in ("dense", "stochastic_dense"):
        weights = {}
        for h in range(1, max_h + 1):
            w = 0.50 / float(max_h)
            if h == 1:
                w += 0.20
            elif h == 25:
                w += 0.20
            elif h == 32:
                w += 0.10
            weights[h] = w
        tot = sum(weights.values())
        return {h: w / tot for h, w in weights.items()}
    raise ValueError(f"Unknown ar_mode: {ar_mode}")


def get_horizon_schedule(
    step: int,
    max_horizon: int,
    use_curriculum: bool = True,
    curriculum_mode: str = "step",
    ar_mode: str = "sparse7",
    rng: np.random.Generator | None = None,
    stochastic_extra: int = 6,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return active rollout horizons and normalized weights for the given step."""
    if not use_curriculum:
        w_map = _base_horizon_weights(max_horizon, ar_mode)
    elif curriculum_mode == "step":
        if ar_mode == "sparse7":
            horizons = ()
            raw_w = ()
            for limit, hs, ws in HORIZON_SCHEDULE_DEFAULT:
                if step < limit:
                    pairs = [(h, w) for h, w in zip(hs, ws) if h <= max_horizon]
                    horizons = tuple(p[0] for p in pairs)
                    raw_w = tuple(p[1] for p in pairs)
                    break
            if not horizons:
                return (1,), (1.0,)
            tot = sum(raw_w)
            return horizons, tuple(w / tot for w in raw_w)
        # Step schedule for dense / stochastic_dense using same stage caps
        stage_h = max_horizon
        for limit, hs, _ in HORIZON_SCHEDULE_DEFAULT:
            if step < limit:
                stage_h = min(max(hs), max_horizon)
                break
        w_map = _base_horizon_weights(stage_h, ar_mode)
    elif curriculum_mode == "smooth":
        prev_h = 2
        curr_h = min(2, max_horizon)
        alpha = 1.0
        for limit, h_cap in SMOOTH_STAGES:
            h_eff = min(h_cap, max_horizon)
            if step < limit:
                curr_h = h_eff
                break
            prev_h = h_eff
            ramp_end = limit + SMOOTH_RAMP_STEPS
            if step < ramp_end:
                alpha = float(step - limit) / float(SMOOTH_RAMP_STEPS)
                # Look up next stage cap
                next_cap = max_horizon
                for lim2, h2 in SMOOTH_STAGES:
                    if lim2 > limit:
                        next_cap = min(h2, max_horizon)
                        break
                curr_h = next_cap
                break
        w_prev = _base_horizon_weights(prev_h, ar_mode)
        w_curr = _base_horizon_weights(curr_h, ar_mode)
        if alpha >= 1.0 or prev_h == curr_h:
            w_map = w_curr
        elif alpha <= 0.0:
            w_map = w_prev
        else:
            keys = sorted(set(w_prev.keys()) | set(w_curr.keys()))
            w_map = {h: (1.0 - alpha) * w_prev.get(h, 0.0) + alpha * w_curr.get(h, 0.0) for h in keys}
            w_map = {h: w for h, w in w_map.items() if w > 0.0}
    else:
        raise ValueError(f"Unknown curriculum_mode: {curriculum_mode}")

    if ar_mode == "stochastic_dense":
        anchors = [h for h in sorted(w_map.keys()) if h in STOCHASTIC_ANCHORS]
        pool = [h for h in sorted(w_map.keys()) if h not in STOCHASTIC_ANCHORS]
        if pool and stochastic_extra > 0:
            k_pick = min(stochastic_extra, len(pool))
            if rng is None:
                rng = np.random.default_rng()
            picked = sorted(int(x) for x in rng.choice(pool, size=k_pick, replace=False))
            ht_scale = float(len(pool)) / float(k_pick)
            out_map = {h: w_map[h] for h in anchors}
            for h in picked:
                out_map[h] = w_map[h] * ht_scale
            w_map = out_map

    hs_out = tuple(sorted(w_map.keys()))
    ws_out = tuple(float(w_map[h]) for h in hs_out)
    if not hs_out:
        return (1,), (1.0,)
    return hs_out, ws_out


def compute_multiscale_ar_loss(
    z_preds: torch.Tensor,
    z_targets: torch.Tensor,
    step: int,
    cfg: LossConfig,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-scale log-cosh autoregressive rollout loss.

    Args:
        z_preds: (B, K, D) predicted latents for horizons 1..K (with full gradient flow).
        z_targets: (B, K, D) target latents for horizons 1..K (detached ONLY for sg/ema).
        step: current training step (for horizon curriculum).
        cfg: LossConfig.
    """
    max_k = z_preds.shape[1]
    horizons, weights = get_horizon_schedule(
        step=step,
        max_horizon=max_k,
        use_curriculum=cfg.use_horizon_curriculum,
        curriculum_mode=getattr(cfg, "curriculum_mode", "step"),
        ar_mode=getattr(cfg, "ar_mode", "sparse7"),
        rng=rng,
    )

    total = z_preds.new_zeros(())
    metrics: dict[str, float] = {}
    for h, w in zip(horizons, weights):
        err = z_preds[:, h - 1] - z_targets[:, h - 1]
        lh = log_cosh_loss(err, delta=cfg.log_cosh_delta).mean()
        total = total + w * lh
        if h in SPARSE7_HORIZONS:
            metrics[f"pred_k{h}"] = float(lh.detach().item())

    metrics["pred_loss"] = float(total.detach().item())
    metrics["max_horizon"] = float(max(horizons))
    return total, metrics


def compute_step_velocity_loss(
    preds: torch.Tensor,
    z_targets: torch.Tensor,
    cfg: LossConfig | None = None,
    active_max_h: int | None = None,
    sparse_target_pos: dict[int, int] | None = None,
    vel_horizons: tuple[int, ...] | list[int] | None = None,
    delta: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute step-to-step latent velocity consistency loss for h >= 2.

    Matches predicted step displacement (preds[:, h-1] - preds[:, h-2]) against
    target latent step displacement (z_{t+h} - z_{t+h-1}) via scaled log-cosh.
    Respects active_max_h curriculum bounds and preserves strict -SG gradient flow.
    """
    horizons = (
        tuple(int(h) for h in vel_horizons)
        if vel_horizons is not None
        else (tuple(int(h) for h in cfg.vel_loss_horizons) if cfg is not None else (2, 3, 4))
    )
    d = float(delta) if delta is not None else (float(cfg.log_cosh_delta) if cfg is not None else 0.25)

    max_pred_h = int(preds.shape[1])
    cap_h = max_pred_h if active_max_h is None else min(int(active_max_h), max_pred_h)
    valid_hs = [h for h in horizons if 2 <= h <= cap_h]
    if not valid_hs:
        return preds.new_zeros((), dtype=torch.float32), {"vel_loss": 0.0}

    total = preds.new_zeros((), dtype=torch.float32)
    metrics: dict[str, float] = {}
    for h in valid_hs:
        v_pred = preds[:, h - 1].float() - preds[:, h - 2].float()
        if sparse_target_pos is not None:
            if h not in sparse_target_pos or (h - 1) not in sparse_target_pos:
                raise ValueError(
                    f"sparse_target_pos missing required horizons ({h - 1}, {h}) for velocity loss"
                )
            z_hi = z_targets[:, sparse_target_pos[h]].float()
            z_lo = z_targets[:, sparse_target_pos[h - 1]].float()
        else:
            if h - 1 >= z_targets.shape[1]:
                raise ValueError(
                    f"z_targets horizon length {z_targets.shape[1]} too short for velocity horizon h={h}"
                )
            z_hi = z_targets[:, h - 1].float()
            z_lo = z_targets[:, h - 2].float()
        v_tgt = z_hi - z_lo
        lh = log_cosh_loss(v_pred - v_tgt, delta=d).mean()
        total = total + lh
        metrics[f"vel_k{h}"] = float(lh.detach().item())

    total = total / float(len(valid_hs))
    metrics["vel_loss"] = float(total.detach().item())
    return total, metrics
