"""Unit tests for OpenJEPA-WM model architecture and parameter budgets."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from jepa_wm.config import ModelConfig
from jepa_wm.models.world_model import JEPAWorldModel


def test_parameter_budgets_2d_and_5d() -> None:
    m2 = JEPAWorldModel(ModelConfig(action_dim=2))
    b2 = m2.param_breakdown()
    assert b2["encoder_total"] == 188_544
    assert b2["predictor_total"] == 199_680
    assert b2["total"] == 388_224
    assert m2.num_parameters() == 388_224

    m5 = JEPAWorldModel(ModelConfig(action_dim=5))
    b5 = m5.param_breakdown()
    assert b5["encoder_total"] == 188_544
    assert b5["predictor_total"] == 201_984
    assert b5["total"] == 390_528
    assert m5.num_parameters() == 390_528


def test_encoder_and_predictor_shapes() -> None:
    cfg = ModelConfig(action_dim=2)
    model = JEPAWorldModel(cfg)
    x4 = torch.rand(4, 1, 48, 48)
    z4 = model.encode(x4)
    assert z4.shape == (4, cfg.embed_dim)
    assert torch.isfinite(z4).all()

    x5 = torch.rand(2, 6, 1, 48, 48)
    z5, stats = model.encode_with_stats(x5)
    assert z5.shape == (2, 6, cfg.embed_dim)
    assert stats["attn_entropy"].shape == (2, 6, cfg.num_tokens)

    actions = torch.randn(2, 10, cfg.action_dim)
    preds, gates = model.rollout_from_latents(
        z_curr=z5[:, 1],
        z_prev=z5[:, 0],
        actions=actions,
        a_prev_init=torch.zeros(2, cfg.action_dim),
        has_prev_init=1.0,
    )
    assert preds.shape == (2, 10, cfg.embed_dim)
    assert gates.shape == (2, 10, cfg.embed_dim)
    assert (gates > 0.0).all() and (gates < 1.0).all()


def test_block_cayley_singular_value_bounds_and_grad() -> None:
    cfg = ModelConfig(action_dim=2)
    model = JEPAWorldModel(cfg)
    with torch.no_grad():
        model.encoder.metric.sing_logits.copy_(torch.randn_like(model.encoder.metric.sing_logits) * 10.0)
        model.encoder.metric.skew_u_triu.copy_(torch.randn_like(model.encoder.metric.skew_u_triu) * 2.0)
        model.encoder.metric.skew_v_triu.copy_(torch.randn_like(model.encoder.metric.skew_v_triu) * 2.0)

    mats = model.encoder.metric.compute_group_matrices()
    for g_idx in range(cfg.metric_groups):
        svals = torch.linalg.svdvals(mats[g_idx])
        assert float(svals.min().item()) >= cfg.metric_s_min - 1e-4
        assert float(svals.max().item()) <= cfg.metric_s_max + 1e-4

    x = torch.rand(2, 4, 1, 48, 48)
    a = torch.randn(2, 3, 2)
    z = model.encode(x)
    preds, _ = model.rollout_from_latents(z[:, 1], z[:, 0], a[:, :2], a_prev_init=a[:, 0])
    loss = (preds - z[:, 2:4]).square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad for {name}"


def test_near_identity_initialization() -> None:
    model = JEPAWorldModel(ModelConfig())
    z = torch.randn(8, 128)
    a = torch.zeros(8, 2)
    z_next, gate = model.predictor.forward_step(z, z, a, a, has_prev=0.0)
    assert gate.mean().item() == pytest.approx(0.1, abs=0.03)
    diff = (z_next - z).norm(dim=-1).mean().item()
    assert diff < 0.25


def test_no_final_layernorm_or_l2_norm_and_fp32_latent() -> None:
    model = JEPAWorldModel(ModelConfig(fp32_latent=True))
    for m in model.encoder.modules():
        assert not isinstance(m, nn.LayerNorm)

    x1 = torch.zeros(2, 1, 48, 48)
    x2 = torch.rand(2, 1, 48, 48)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        z1 = model.encode(x1)
        z2 = model.encode(x2)
        preds, _ = model.rollout_from_latents(z2, z1, torch.randn(2, 3, 2))
    assert z1.dtype == torch.float32
    assert z2.dtype == torch.float32
    assert preds.dtype == torch.float32
    norms = z2.norm(dim=-1)
    assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-2)
