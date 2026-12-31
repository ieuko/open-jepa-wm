"""Zero-stop-gradient anti-collapse regularizer (KDR + top-k SGE floor).

Gradients flow symmetrically into the encoder with zero stop-gradient.
All distance matrices and eigendecompositions are evaluated in explicit FP32.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from jepa_wm.config import LossConfig


def _center(z: torch.Tensor) -> torch.Tensor:
    return z - z.mean(dim=0, keepdim=True)


def _pairwise_sq_dists(z: torch.Tensor) -> torch.Tensor:
    """Compute centered non-negative pairwise squared Euclidean distances (N, N) in FP32."""
    zc = _center(z.float())
    sq_norm = (zc * zc).sum(dim=-1, keepdim=True)
    d2 = sq_norm + sq_norm.t() - 2.0 * (zc @ zc.t())
    return d2.clamp(min=0.0)


def _subsample_rows(
    z: torch.Tensor,
    max_n: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if z.shape[0] <= max_n:
        return z
    idx = torch.randperm(z.shape[0], device=z.device, generator=generator)[:max_n]
    return z[idx]


def kernel_dispersion_loss(
    z: torch.Tensor,
    sigma: float = 0.5,
    max_n: int = 512,
    std_norm: bool = False,
    bounded: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, float]:
    """Isotropy-free RBF uniformity / Renyi-2 repulsion loss.

    When bounded=True (default):
        L_rep(Z) = mean_{i != j} exp(-||z_i - z_j||^2 / (2 * sigma^2))  in [0, 1]
    When bounded=False:
        L_rep(Z) = log( mean_{i != j} exp(-||z_i - z_j||^2 / (2 * sigma^2)) )

    Uses a fixed bandwidth (no detached batch statistics) so strict -SG holds.
    """
    if std_norm:
        raise ValueError(
            "Detached median bandwidth (std_norm=True) violates strict -SG. "
            "Use a fixed positive sigma instead."
        )
    z_sub = _subsample_rows(z.float(), max_n, generator=generator)
    n, _ = z_sub.shape
    if n < 2:
        return z.new_zeros(()), 0.0

    bw = float(sigma)
    if bw <= 0.0:
        raise ValueError(f"KDR bandwidth sigma must be > 0, got {bw}")
    bw2 = max(bw * bw, 1e-6)

    d2 = _pairwise_sq_dists(z_sub)
    logits = -d2 / (2.0 * bw2)
    eye_mask = torch.eye(n, dtype=torch.bool, device=z_sub.device)
    logits = logits.masked_fill(eye_mask, float("-inf"))
    log_num = torch.logsumexp(logits.reshape(-1), dim=0)
    log_denom = math.log(float(n * (n - 1)))
    log_mean = log_num - log_denom
    loss = torch.exp(log_mean) if bounded else log_mean
    return loss, bw


def _bounded_spectral_loss(
    z: torch.Tensor,
    top_k: int,
    gamma: float,
    alpha_tail: float = 0.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Top-K soft eigenvalue floor (no isotropy pressure on the tail)."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 in _bounded_spectral_loss, got {top_k}")
    n, d = z.shape
    if n < 2:
        return z.new_zeros(()), {"eig_top1": 0.0, "eig_topk": 0.0, "eig_tail": 0.0, "eig_gap": 0.0}
    zc = _center(z.float())
    cov = (zc.t() @ zc) / float(max(n - 1, 1))
    cov = 0.5 * (cov + cov.t())
    cov_reg = cov + eps * torch.eye(d, device=z.device, dtype=torch.float32)
    eigvals = torch.linalg.eigvalsh(cov_reg).clamp(min=0.0)
    eig_desc = eigvals.flip(0)

    k = min(top_k, d, n - 1)
    top_eigs = eig_desc[:k]
    tail_eigs = eig_desc[k:]

    floor_loss = F.relu(gamma - torch.sqrt(top_eigs + eps)).square().mean()
    tail_loss = tail_eigs.mean() if tail_eigs.numel() > 0 else z.new_zeros(())
    gap = float((eig_desc[k - 1] - eig_desc[k]).detach().item()) if k < d else 0.0
    loss = floor_loss + alpha_tail * tail_loss
    return loss, {
        "eig_top1": float(top_eigs[0].detach().item()),
        "eig_topk": float(top_eigs[-1].detach().item()),
        "eig_tail": float(tail_loss.detach().item()),
        "eig_gap": gap,
    }


def compute_kdr_sge_loss(
    z_seq: torch.Tensor,
    cfg: LossConfig,
    generator: torch.Generator | None = None,
    reg_indices: list[int] | tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Kernel Dispersion Regularization (KDR) + Hinge Norm Anchor + Top-K Spectral Floor (SGE).

    Boundedness guarantee:
      With kdr_use_hinge_norm=True (default), the quartic hinge
        mean_i relu(||z_i||^2 / D - c)^2
      grows as +r^4 while RBF repulsion is bounded in [0, 1], so the total
      objective is strictly bounded below as ||z|| -> inf.
    """
    dev_type = z_seq.device.type if z_seq.device.type in ("cuda", "cpu") else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        if reg_indices is not None:
            z_use = z_seq[:, list(reg_indices), :]
        else:
            z_use = z_seq
        b, t, d = z_use.shape
        z_frame = z_use.reshape(b * t, d).float()
        z_win = z_use.mean(dim=1).float()

        rep_frame, bw_f = kernel_dispersion_loss(
            z_frame,
            sigma=cfg.kdr_sigma,
            max_n=512,
            bounded=cfg.kdr_bounded_repulsion,
            generator=generator,
        )
        rep_win, bw_e = kernel_dispersion_loss(
            z_win,
            sigma=cfg.kdr_sigma,
            max_n=256,
            bounded=cfg.kdr_bounded_repulsion,
            generator=generator,
        )

        sq_per_dim = z_frame.square().mean(dim=-1)
        if cfg.kdr_use_hinge_norm:
            norm_anchor = F.relu(sq_per_dim - cfg.kdr_target_norm).square().mean()
        else:
            norm_anchor = sq_per_dim.mean()

        total = rep_frame + cfg.kdr_alpha_ep * rep_win + cfg.kdr_alpha_norm * norm_anchor
        metrics: dict[str, float] = {
            "reg_rep_frame": float(rep_frame.detach().item()),
            "reg_rep_ep": float(rep_win.detach().item()),
            "reg_norm_anchor": float(norm_anchor.detach().item()),
            "reg_bw_frame": bw_f,
            "reg_bw_ep": bw_e,
        }

        if cfg.sge_weight > 0.0:
            zf_sub = _subsample_rows(z_frame, 1024, generator=generator)
            sge_l, m_s = _bounded_spectral_loss(
                zf_sub,
                top_k=cfg.sge_top_k,
                gamma=cfg.sge_gamma,
                alpha_tail=0.0,
            )
            total = total + cfg.sge_weight * sge_l
            metrics["reg_sge"] = float(sge_l.detach().item())
            metrics["reg_eig_topk"] = m_s["eig_topk"]

        return total, metrics
