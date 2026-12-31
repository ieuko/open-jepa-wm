"""Unit tests for prediction losses, KDR+SGE anti-collapse loss, and training invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from jepa_wm.config import LossConfig, ModelConfig, TrainConfig
from jepa_wm.losses.anti_collapse import compute_kdr_sge_loss, kernel_dispersion_loss
from jepa_wm.losses.prediction import (
    compute_step_velocity_loss,
    get_horizon_schedule,
    log_cosh_loss,
)
from jepa_wm.models.world_model import JEPAWorldModel
from jepa_wm.train import train


def test_log_cosh_numerical_stability() -> None:
    e = torch.tensor([-1e4, -10.0, -0.01, 0.0, 0.01, 10.0, 1e4], dtype=torch.float32)
    val = log_cosh_loss(e, delta=0.15)
    assert torch.isfinite(val).all()
    assert val[3].item() == pytest.approx(0.0, abs=1e-6)
    assert (val >= 0.0).all()


def test_zero_stop_gradient_target_flow() -> None:
    """Verify gradients flow strictly into encoder via future rollout targets (zero stop-gradient)."""
    model = JEPAWorldModel(ModelConfig(action_dim=2))
    x_ctx = torch.rand(4, 2, 1, 48, 48)
    x_fut = torch.rand(4, 1, 1, 48, 48, requires_grad=True)
    a = torch.randn(4, 1, 2)

    z_ctx = model.encode(x_ctx)
    z_fut = model.encode(x_fut[:, 0])
    preds, _ = model.rollout_from_latents(z_ctx[:, 1], z_ctx[:, 0], a)
    loss = log_cosh_loss(preds[:, 0] - z_fut, delta=0.15).mean()
    loss.backward()

    assert x_fut.grad is not None
    assert float(x_fut.grad.abs().max().item()) > 0.0


def test_kdr_is_bounded_below_under_scaling() -> None:
    cfg = LossConfig()
    z_base = torch.randn(16, 8, 128)
    vals = []
    for scale in (0.1, 1.0, 3.0, 10.0, 30.0):
        loss, _ = compute_kdr_sge_loss(z_base * scale, cfg)
        assert torch.isfinite(loss)
        vals.append(float(loss.item()))
    # Quartic hinge norm anchor guarantees loss grows as scale -> inf
    assert vals[-1] > vals[1]


def test_kdr_rejects_detached_median_bandwidth() -> None:
    z = torch.randn(16, 32)
    with pytest.raises(ValueError, match="strict -SG"):
        kernel_dispersion_loss(z, sigma=0.5, std_norm=True)


def test_smooth_curriculum_and_stochastic_dense() -> None:
    rng = np.random.default_rng(42)
    hs0, ws0 = get_horizon_schedule(step=0, max_horizon=32, use_curriculum=True, curriculum_mode="smooth", ar_mode="stochastic_dense", rng=rng)
    assert max(hs0) == 2
    assert sum(ws0) == pytest.approx(1.0, abs=1e-5)

    hs_late, ws_late = get_horizon_schedule(step=5000, max_horizon=32, use_curriculum=True, curriculum_mode="smooth", ar_mode="stochastic_dense", rng=rng)
    assert 1 in hs_late and 25 in hs_late and 32 in hs_late
    assert len(hs_late) == 12  # 6 anchors + 6 stochastic extras


def test_step_velocity_loss_and_boundary_safety() -> None:
    cfg = LossConfig(vel_loss_horizons=(2, 3, 4, 8, 25))
    preds = torch.randn(4, 10, 128, requires_grad=True)
    targets = torch.randn(4, 10, 128, requires_grad=True)
    vloss, metrics = compute_step_velocity_loss(preds, targets, cfg=cfg, active_max_h=8)
    assert torch.isfinite(vloss)
    assert "vel_k8" in metrics and "vel_k25" not in metrics
    vloss.backward()
    assert preds.grad is not None and targets.grad is not None
    assert float(targets.grad.abs().max().item()) > 0.0


def test_label_invariance_auto_action_dim_and_exact_resume(tmp_path) -> None:
    """Training must be invariant to state labels, support 5D actions, and resume deterministically."""
    n_demos = 16
    ep_len = 36
    ep_ids = np.repeat(np.arange(n_demos, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_demos)
    total = len(ep_ids)
    pixels = np.random.default_rng(10).integers(0, 255, size=(total, 48, 48), dtype=np.uint8)
    actions = np.random.default_rng(11).normal(size=(total, 5)).astype(np.float32)
    states_a = np.random.default_rng(12).normal(size=(total, 10)).astype(np.float32)
    states_b = np.random.default_rng(99).normal(size=(total, 10)).astype(np.float32) * 100.0

    npz_a = tmp_path / "data_a.npz"
    npz_b = tmp_path / "data_b.npz"
    for p, st in ((npz_a, states_a), (npz_b, states_b)):
        np.savez(
            p,
            pixels=pixels,
            actions=actions,
            states=st,
            episode_idx=ep_ids,
            source_demo_id=ep_ids,
            step_idx=step_idx,
            train_episodes=np.arange(0, 12, dtype=np.int64),
            probe_episodes=np.arange(12, 14, dtype=np.int64),
            val_episodes=np.arange(14, 16, dtype=np.int64),
        )

    def _make_cfg(data_p, out_dir, total_steps=4, save_every=(2, 4), resume=""):
        return TrainConfig(
            data_path=str(data_p),
            output_dir=str(out_dir),
            total_steps=total_steps,
            lr_schedule_steps=4,
            batch_size=4,
            seq_len=34,
            device="cpu",
            amp_dtype="none",
            seed=42,
            save_every=save_every,
            save_latest_every=0,
            resume=resume,
        )

    # 1. Label-replacement invariance + auto 5D action_dim detection
    train(_make_cfg(npz_a, tmp_path / "run_a"), auto_action_dim=True)
    train(_make_cfg(npz_b, tmp_path / "run_b"), auto_action_dim=True)
    sd_a = torch.load(tmp_path / "run_a" / "ckpt_final.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    sd_b = torch.load(tmp_path / "run_b" / "ckpt_final.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    for k in sd_a:
        assert torch.allclose(sd_a[k], sd_b[k], atol=0.0, rtol=0.0), f"State label leak on {k}"

    # 2. Exact deterministic resume from step 2 -> step 4
    train(_make_cfg(npz_a, tmp_path / "run_split", total_steps=2, save_every=(2,)), auto_action_dim=True)
    train(
        _make_cfg(
            npz_a,
            tmp_path / "run_split",
            total_steps=4,
            save_every=(4,),
            resume=str(tmp_path / "run_split" / "ckpt_step2.pt"),
        ),
        auto_action_dim=True,
    )
    sd_res = torch.load(tmp_path / "run_split" / "ckpt_final.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    for k in sd_a:
        assert torch.allclose(sd_a[k], sd_res[k], atol=1e-6, rtol=0.0), f"Resume drift on {k}"
