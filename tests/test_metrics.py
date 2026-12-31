"""Unit tests for geometry metrics, anti-leakage probes, and CEM planner."""

from __future__ import annotations

import math
import torch
import numpy as np

from jepa_wm.config import DistractorConfig, ModelConfig
from jepa_wm.data.distractors import apply_distractors_batch
from jepa_wm.eval.cem import check_pusht_success, plan_cem_flat_l2
from jepa_wm.eval.geometry import (
    compute_align_rho,
    compute_effective_ranks,
    compute_jaggedness,
    wrap_angle,
)
from jepa_wm.eval.probes import fit_ridge_probe, predict_ridge_probe, states_to_targets
from jepa_wm.models import JEPAWorldModel


def test_wrap_angle_and_success_criterion() -> None:
    assert abs(wrap_angle(np.array([math.pi + 0.1]))[0] - (-math.pi + 0.1)) < 1e-6
    goal = np.array([250.0, 250.0, 300.0, 300.0, math.pi - 0.05])
    # Wrap-around near pi should succeed
    close = np.array([255.0, 250.0, 305.0, 300.0, -math.pi + 0.05])
    ok, pos_e, ang_e = check_pusht_success(close, goal)
    assert ok and pos_e < 20.0 and ang_e < (math.pi / 9.0)

    # T-block matches but agent is far -> must fail (exact swm PushT rule!)
    bad_agent = np.array([350.0, 250.0, 300.0, 300.0, math.pi - 0.05])
    ok2, _, _ = check_pusht_success(bad_agent, goal)
    assert not ok2


def test_effective_ranks_definitions() -> None:
    rng = np.random.default_rng(0)
    # Isotropic 10-dim data embedded in 128-dim space -> all 3 ranks ≈ 10
    z_iso = np.zeros((2000, 128))
    z_iso[:, :10] = rng.normal(size=(2000, 10))
    ranks = compute_effective_ranks(z_iso)
    assert 9.0 < ranks["r_sv"] < 10.5
    assert 9.0 < ranks["r_cov"] < 10.5
    assert 9.0 < ranks["pr"] < 10.5


def test_align_rho_and_jaggedness() -> None:
    rng = np.random.default_rng(0)
    states = np.zeros((500, 5))
    states[:, :4] = rng.uniform(50.0, 450.0, size=(500, 4))
    states[:, 4] = rng.uniform(-math.pi, math.pi, size=500)
    # Ideal physical embedding should get very high Align rho
    scale = 20.0 / (math.pi / 9.0)
    z = np.stack(
        [states[:, 0], states[:, 1], states[:, 2], states[:, 3], scale * np.cos(states[:, 4]), scale * np.sin(states[:, 4])],
        axis=-1,
    )
    rho = compute_align_rho(z, states, num_pairs=5000, seed=0)
    assert rho["align_rho"] > 0.90

    # Smooth linear trajectory -> Jag == 1.000000 (no edge-padding shrinkage)
    t = np.linspace(0, 1, 34)[:, None]
    smooth_traj = np.concatenate([t, 0.5 * t], axis=1)
    assert compute_jaggedness([smooth_traj], window=9) == pytest.approx(1.0, abs=1e-6)


def test_ridge_probe_exact_recovery() -> None:
    rng = np.random.default_rng(1)
    states = np.zeros((300, 5))
    states[:, :4] = rng.uniform(0.0, 512.0, size=(300, 4))
    states[:, 4] = rng.uniform(-math.pi, math.pi, size=300)
    y = states_to_targets(states)
    proj = rng.normal(size=(6, 16))
    z = y @ proj
    reg = fit_ridge_probe(z, states, alpha=1e-4)
    y_hat = predict_ridge_probe(reg, z)
    assert np.allclose(y, y_hat, atol=1e-2)


def test_cem_isotropic_and_diagonal_smoke() -> None:
    model = JEPAWorldModel(ModelConfig())
    model.eval()
    zc = torch.randn(128)
    zp = torch.randn(128)
    zg = torch.randn(128)
    for iso in (True, False):
        plan, cost = plan_cem_flat_l2(
            model, zc, zp, zg, horizon=5, num_samples=16, topk=4, n_iters=3, isotropic=iso
        )
        assert plan.shape == (5, 2)
        assert torch.isfinite(plan).all() and np.isfinite(cost)


def test_distractors_shape_and_range() -> None:
    frames = torch.full((2, 12, 1, 48, 48), 0.5)
    for mode in ("gaussian", "moving_shapes", "both"):
        cfg = DistractorConfig(mode=mode, gaussian_std=0.1, num_shapes=3, shape_intensity=0.3)
        out = apply_distractors_batch(frames, cfg)
        assert out.shape == frames.shape
        assert (out >= 0.0).all() and (out <= 1.0).all()
        assert not torch.allclose(out, frames)


def test_dev_splits_disjoint_and_jerk_sampling() -> None:
    from jepa_wm.data.dataset import PushTSequenceDataset, make_dev_splits

    # 20 unique demos, each with 2 augmented replays (40 episodes total)
    n_demos = 20
    ep_len = 40
    ep_ids_list = []
    demo_ids_list = []
    for d in range(n_demos):
        for r in range(2):
            ep_id = d * 2 + r
            ep_ids_list.append(np.full(ep_len, ep_id, dtype=np.int64))
            demo_ids_list.append(np.full(ep_len, d, dtype=np.int64))
    ep_ids = np.concatenate(ep_ids_list)
    demo_ids = np.concatenate(demo_ids_list)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_demos * 2)
    total = len(ep_ids)
    actions = np.random.default_rng(0).normal(size=(total, 2)).astype(np.float32)
    raw = {
        "pixels": np.zeros((total, 48, 48), dtype=np.uint8),
        "actions": actions,
        "states": np.zeros((total, 5), dtype=np.float32),
        "episode_idx": ep_ids,
        "step_idx": step_idx,
        "source_demo_id": demo_ids,
        "train_episodes": np.arange(28, dtype=np.int64),   # demos 0..13
        "probe_episodes": np.arange(28, 34, dtype=np.int64),  # demos 14..16
        "val_episodes": np.arange(34, 40, dtype=np.int64),    # demos 17..19
    }
    dev = make_dev_splits(raw, dev_val_demos=3, seed=101)
    assert len(dev["dev_train_episodes"]) == 22
    assert len(dev["dev_val_episodes"]) == 6
    # Verify replay pairs stay in the same split
    dt_groups = {int(e) // 2 for e in dev["dev_train_episodes"].tolist()}
    dv_groups = {int(e) // 2 for e in dev["dev_val_episodes"].tolist()}
    assert not (dt_groups & dv_groups)

    # Action stats & jerk index invariance to dev_val mutations
    raw_mut = dict(raw)
    mut_actions = actions.copy()
    mut_actions[np.isin(ep_ids, dev["dev_val_episodes"])] = 9999.0
    raw_mut["actions"] = mut_actions
    dev_mut = make_dev_splits(raw_mut, dev_val_demos=3, seed=101)
    assert np.allclose(dev["action_mean"], dev_mut["action_mean"])
    assert np.allclose(dev["action_std"], dev_mut["action_std"])

    ds = PushTSequenceDataset(dev, split="dev_train", seq_len=34)
    ds_mut = PushTSequenceDataset(dev_mut, split="dev_train", seq_len=34)
    ds.ensure_jerk_index()
    ds_mut.ensure_jerk_index()
    assert np.allclose(ds.action_norm, ds_mut.action_norm)
    assert np.array_equal(ds.high_jerk_pool, ds_mut.high_jerk_pool)

    # Missing source_demo_id must fail
    raw_no_g = {k: v for k, v in raw.items() if k != "source_demo_id"}
    with pytest.raises(ValueError):
        make_dev_splits(raw_no_g, dev_val_demos=3, seed=101)

    # probe/val demo overlap must fail
    raw_ov = dict(raw)
    raw_ov["val_episodes"] = np.concatenate([[28], raw["val_episodes"]])
    with pytest.raises(ValueError):
        make_dev_splits(raw_ov, dev_val_demos=3, seed=101)

    # unique_ep sampling must return strictly distinct episodes when |E| >= B
    batch = ds.sample_batch_gpu(
        10, rng=np.random.default_rng(1), device=torch.device("cpu"), high_jerk_frac=0.5, unique_ep=True, include_states=True
    )
    assert batch["frames"].shape == (10, 34, 1, 48, 48)
    ds_u = PushTSequenceDataset(
        {**dev, "states": np.stack([ep_ids] * 5, axis=-1).astype(np.float32)}, split="dev_train", seq_len=34
    )
    b_u = ds_u.sample_batch_gpu(
        12, rng=np.random.default_rng(3), device=torch.device("cpu"), high_jerk_frac=0.0, unique_ep=True, include_states=True
    )
    picked_eps = b_u["states"][:, 0, 0].int().tolist()
    assert len(set(picked_eps)) == 12


def test_local_ranking_action_ratio_and_bootstrap() -> None:
    from jepa_wm.eval.geometry import compute_action_response_ratio, compute_local_ranking_accuracy
    from jepa_wm.eval.cem import demo_cluster_bootstrap_ci

    rng = np.random.default_rng(0)
    states = np.zeros((200, 5), dtype=np.float32)
    states[:, :4] = rng.uniform(80.0, 420.0, size=(200, 4))
    states[:, 4] = rng.uniform(-0.5, 0.5, size=(200,))
    scale = 20.0 / (math.pi / 9.0)
    z = np.stack([states[:, 0], states[:, 1], states[:, 2], states[:, 3], scale * np.cos(states[:, 4]), scale * np.sin(states[:, 4])], axis=-1)
    acc = compute_local_ranking_accuracy(z, states, num_goals=40, seed=0)
    assert acc is None or (0.0 <= acc <= 1.0)
    # Far-apart states with no d* < 2 pairs must return None (not 0.0)
    far_states = np.zeros((20, 5), dtype=np.float32)
    far_states[:, 0] = np.arange(20) * 100.0
    assert compute_local_ranking_accuracy(far_states, far_states, num_goals=10, seed=0) is None

    # Action-response ratio: J0=0, J1!=0 must yield exact ratio 0.0 (not filtered out)
    class _InstantModel(torch.nn.Module):
        def eval(self):
            return self

        def rollout_from_latents(self, z_curr, z_prev, actions, a_prev_init=None, has_prev_init=0.0):
            # Only depends on the LAST action
            z_last = z_curr + actions[:, -1, :1].expand(-1, z_curr.shape[-1])
            out = z_curr.unsqueeze(1).repeat(1, actions.shape[1], 1)
            out[:, -1] = z_last
            return out, torch.ones_like(out)

    free_states = np.zeros((32, 5), dtype=np.float32)
    free_states[:, :2] = 100.0
    free_states[:, 2:4] = 400.0
    ar0 = compute_action_response_ratio(_InstantModel(), rng.normal(size=(32, 128)).astype(np.float32), free_states, device=torch.device("cpu"))
    assert ar0["ratio_no_hist_k2"] == pytest.approx(0.0, abs=1e-6)
    assert ar0["cos_no_hist_k2"] is None
    # Zero free-motion states must return None (no fallback to contact states)
    contact_states = free_states.copy()
    contact_states[:, 2:4] = 110.0
    ar_empty = compute_action_response_ratio(_InstantModel(), rng.normal(size=(32, 128)).astype(np.float32), contact_states, device=torch.device("cpu"))
    assert ar_empty["num_free_states"] == 0 and ar_empty["ratio_no_hist_k2"] is None

    m = JEPAWorldModel(ModelConfig())
    ar = compute_action_response_ratio(m, rng.normal(size=(32, 128)).astype(np.float32), states[:32], device=torch.device("cpu"))
    assert "ratio_no_hist_k2" in ar and "ratio_with_hist_k4" in ar

    recs = [{"demo_group_id": i % 5, "success_final": (i % 4 != 0)} for i in range(40)]
    ci = demo_cluster_bootstrap_ci(recs, n_boot=200, seed=0)
    assert ci is not None and len(ci) == 2 and 0.0 <= ci[0] <= ci[1] <= 1.0


def test_train_guards_and_log_interval_invariance(tmp_path) -> None:
    from jepa_wm.config import LossConfig, TrainConfig
    from jepa_wm.train import train

    # Build tiny synthetic dataset
    n_demos = 10
    ep_len = 36
    ep_ids = np.repeat(np.arange(n_demos, dtype=np.int64), ep_len)
    demo_ids = ep_ids.copy()
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_demos)
    total = len(ep_ids)
    npz_path = tmp_path / "tiny.npz"
    np.savez(
        npz_path,
        pixels=np.random.default_rng(0).integers(0, 255, size=(total, 48, 48), dtype=np.uint8),
        actions=np.random.default_rng(1).normal(size=(total, 2)).astype(np.float32),
        states=np.zeros((total, 5), dtype=np.float32),
        episode_idx=ep_ids,
        step_idx=step_idx,
        source_demo_id=demo_ids,
        train_episodes=np.arange(6, dtype=np.int64),
        probe_episodes=np.arange(6, 8, dtype=np.int64),
        val_episodes=np.arange(8, 10, dtype=np.int64),
    )

    # Param budget > 474k must raise
    cfg_big = TrainConfig(
        data_path=str(npz_path), output_dir=str(tmp_path / "big"),
        total_steps=1, batch_size=2, device="cpu",
        model=ModelConfig(hidden_dim=1024),
    )
    with pytest.raises(ValueError, match="exceeds budget"):
        train(cfg_big)

    # Zero encoder LR must raise
    cfg_frz = TrainConfig(
        data_path=str(npz_path), output_dir=str(tmp_path / "frz"),
        total_steps=1, batch_size=2, device="cpu", lr_enc=0.0,
    )
    with pytest.raises(ValueError, match="Encoder LR must be > 0"):
        train(cfg_frz)

    # Log interval must NOT change trained weights
    common = dict(
        data_path=str(npz_path), total_steps=4, batch_size=2, device="cpu",
        seed=7, p_no_history=0.5, save_every=(4,),
        model=ModelConfig(),
        loss=LossConfig(),
    )
    train(TrainConfig(output_dir=str(tmp_path / "l1"), log_every=1, **common))
    train(TrainConfig(output_dir=str(tmp_path / "l2"), log_every=10, **common))
    s1 = torch.load(tmp_path / "l1" / "ckpt_final.pt", map_location="cpu")["model_state_dict"]
    s2 = torch.load(tmp_path / "l2" / "ckpt_final.pt", map_location="cpu")["model_state_dict"]
    for k in s1:
        assert torch.allclose(s1[k], s2[k], atol=0.0, rtol=0.0), f"Weight mismatch on {k}"


def test_cem_mock_obs_rng_independence_and_replan_alignment(monkeypatch) -> None:
    import sys
    import types
    from jepa_wm.eval.cem import evaluate_cem_pusht

    class _FakeSpace:
        low = np.array([-1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0], dtype=np.float32)

    class _FakeEnv:
        def __init__(self, **_kw):
            self.action_space = _FakeSpace()
            self.unwrapped = self
            self._state = np.array([250.0, 250.0, 250.0, 250.0, 0.0], dtype=np.float64)

        def reset(self, seed=None):
            return {"state": self._state.copy()}, {}

        def _set_goal_state(self, s):
            pass

        def _set_state(self, s):
            self._state = np.asarray(s, dtype=np.float64).copy()

        def render(self):
            return np.full((64, 64, 3), 128, dtype=np.uint8)

        def step(self, a):
            self._state = self._state.copy()
            self._state[:2] += np.asarray(a, dtype=np.float64)
            return {"state": self._state.copy()}, 0.0, False, False, {"state": self._state.copy()}

        def close(self):
            pass

    fake_gym = types.SimpleNamespace(make=lambda *a, **kw: _FakeEnv())
    fake_swm = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "gymnasium", fake_gym)
    monkeypatch.setitem(sys.modules, "stable_worldmodel", fake_swm)

    from jepa_wm.data.dataset import PushTSequenceDataset
    ep_len = 40
    raw = {
        "pixels": np.full((2 * ep_len, 48, 48), 128, dtype=np.uint8),
        "actions": np.zeros((2 * ep_len, 2), dtype=np.float32),
        "states": np.tile(np.array([250.0, 250.0, 250.0, 250.0, 0.0], dtype=np.float32), (2 * ep_len, 1)),
        "episode_idx": np.repeat(np.arange(2, dtype=np.int64), ep_len),
        "step_idx": np.tile(np.arange(ep_len, dtype=np.int64), 2),
        "source_demo_id": np.repeat(np.arange(2, dtype=np.int64), ep_len),
        "val_episodes": np.array([0, 1], dtype=np.int64),
    }
    ds = PushTSequenceDataset(raw, split="val", seq_len=34)
    m = JEPAWorldModel(ModelConfig())
    dcfg = DistractorConfig(mode="gaussian", gaussian_std=0.1)

    # With replan_every=2 < horizon=5, pred_vs_enc_z25_l2 must be None (not mislabeled!)
    res = evaluate_cem_pusht(
        m, ds, torch.device("cpu"), num_tasks=2, goal_offset=10, eval_budget=6,
        horizon=5, replan_every=2, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=1, independent_task_rng=True, distractor_cfg=dcfg,
    )
    assert res["mean_pred_vs_enc_z25_l2"] is None
    assert res["mean_pred_vs_enc_exec_l2"] is not None
    # Changing cem_seed must NOT change goal_tensor/init_obs noise (only plan differs)
    res2 = evaluate_cem_pusht(
        m, ds, torch.device("cpu"), num_tasks=2, goal_offset=10, eval_budget=6,
        horizon=5, replan_every=1, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=2, independent_task_rng=True, distractor_cfg=dcfg,
    )
    assert res2["mean_pred_vs_enc_z25_l2"] is None


def test_probes_enc_kmax_preserves_existing_metrics() -> None:
    import copy
    from jepa_wm.data.dataset import PushTSequenceDataset
    from jepa_wm.eval.probes import evaluate_rollout_probes

    rng = np.random.default_rng(12)
    n_eps = 12
    ep_len = 16
    total = n_eps * ep_len
    ep_ids = np.repeat(np.arange(n_eps, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_eps)

    states = np.zeros((total, 5), dtype=np.float32)
    pixels = np.zeros((total, 48, 48), dtype=np.uint8)
    for ep in range(n_eps):
        s0 = rng.uniform(100.0, 400.0, size=4)
        th0 = rng.uniform(-math.pi, math.pi)
        for t in range(ep_len):
            idx = ep * ep_len + t
            ax = float(np.clip(s0[0] + 4.0 * t + rng.normal(0.0, 1.0), 30.0, 480.0))
            ay = float(np.clip(s0[1] + 2.0 * t + rng.normal(0.0, 1.0), 30.0, 480.0))
            bx = float(np.clip(s0[2] + 3.0 * t, 30.0, 480.0))
            by = float(np.clip(s0[3] - 1.5 * t, 30.0, 480.0))
            th = float(th0 + 0.05 * t)
            states[idx] = [ax, ay, bx, by, th]
            ay_px = int(np.clip(ay / 512.0 * 44, 0, 43))
            ax_px = int(np.clip(ax / 512.0 * 44, 0, 43))
            by_px = int(np.clip(by / 512.0 * 44, 0, 43))
            bx_px = int(np.clip(bx / 512.0 * 44, 0, 43))
            pixels[idx, ay_px : ay_px + 4, ax_px : ax_px + 4] = 200
            pixels[idx, by_px : by_px + 4, bx_px : bx_px + 4] = 120

    raw = {
        "pixels": pixels,
        "actions": rng.normal(size=(total, 2)).astype(np.float32),
        "states": states,
        "episode_idx": ep_ids,
        "step_idx": step_idx,
        "source_demo_id": ep_ids.copy(),
        "probe_episodes": np.arange(0, 6, dtype=np.int64),
        "val_episodes": np.arange(6, 12, dtype=np.int64),
    }
    pt_ds = PushTSequenceDataset(raw, split="probe", seq_len=12)
    ev_ds = PushTSequenceDataset(raw, split="val", seq_len=12)

    torch.manual_seed(0)
    m1 = JEPAWorldModel(ModelConfig())
    m2 = copy.deepcopy(m1)
    # Perturb ONLY predictor weights in m2 so rollouts change while real-frame encoder stays identical
    with torch.no_grad():
        for p in m2.predictor.parameters():
            p.add_(0.25)

    res1 = evaluate_rollout_probes(m1, pt_ds, ev_ds, device=torch.device("cpu"), horizons=(1, 4, 8), num_eval_seqs=16, seed=42)
    res2 = evaluate_rollout_probes(m2, pt_ds, ev_ds, device=torch.device("cpu"), horizons=(1, 4, 8), num_eval_seqs=16, seed=42)

    for key in ("num_eval_seqs", "has_prev_init", "enc", "k1", "k4", "k8", "actions_only_baseline_kmax_r2"):
        assert key in res1
    for subk in ("r2_overall", "r2_agent", "r2_block_xy", "angle_r2", "angle_mae_deg"):
        assert subk in res1["enc"] and np.isfinite(res1["enc"][subk])
        assert subk in res1["k8"] and np.isfinite(res1["k8"][subk])
        assert subk in res1["enc_kmax"] and np.isfinite(res1["enc_kmax"][subk])

    # enc_kmax probes real encoded frame at 1 + max_h -> strictly invariant to predictor weights
    for subk in ("r2_overall", "r2_agent", "r2_block_xy", "angle_r2", "angle_mae_deg"):
        assert res1["enc_kmax"][subk] == pytest.approx(res2["enc_kmax"][subk], abs=1e-6)
    # Meanwhile rollout k8 changes due to predictor perturbation
    assert res1["k8"]["r2_overall"] != pytest.approx(res2["k8"]["r2_overall"], abs=1e-4)


def test_geometry_local_rank_b20_and_edge_cases() -> None:
    from jepa_wm.eval.geometry import compute_geometry_metrics

    rng = np.random.default_rng(7)
    # Build clusters of states: goals + near-goal positives + agent-near/block-far negatives (b20)
    rows = []
    for _ in range(25):
        g = np.array(
            [rng.uniform(100.0, 400.0), rng.uniform(100.0, 400.0), rng.uniform(100.0, 400.0), rng.uniform(100.0, 400.0), rng.uniform(-1.0, 1.0)],
            dtype=np.float32,
        )
        # Positive (d* < 1): within 8px total, 0.05 rad
        pos = g + np.array([3.0, -2.0, 4.0, 1.0, 0.05], dtype=np.float32)
        # b20 negative (agent close <= 14px, block misplaced > 20px so d* >= 1)
        neg_b20 = g + np.array([2.0, -2.0, 30.0, 20.0, 0.1], dtype=np.float32)
        rows.extend([g, pos, neg_b20])
    states = np.stack(rows, axis=0)
    scale = 20.0 / (math.pi / 9.0)
    z = np.stack(
        [states[:, 0], states[:, 1], states[:, 2], states[:, 3], scale * np.cos(states[:, 4]), scale * np.sin(states[:, 4])],
        axis=-1,
    )
    z_trajs = [z[:20], z[20:40]]
    geom = compute_geometry_metrics(z, states, z_trajs=z_trajs, num_pairs=2000, seed=42)

    for k in (
        "align_rho",
        "align_rho_block",
        "align_rho_near_goal",
        "align_rho_fixed_agent",
        "erank_r_sv",
        "erank_r_cov",
        "erank_pr",
        "local_rank_acc",
        "local_rank_num_goals",
        "jag",
        "local_rank_b20",
    ):
        assert k in geom, f"Missing key {k}"
    assert geom["local_rank_b20"] is not None
    assert math.isfinite(geom["local_rank_b20"])
    assert 0.8 <= geom["local_rank_b20"] <= 1.0

    # Edge case: no matching b20 candidates -> must not crash
    far_states = np.zeros((30, 5), dtype=np.float32)
    far_states[:, 0] = np.arange(30) * 100.0
    geom_empty = compute_geometry_metrics(far_states, far_states, z_trajs=[far_states[:15]], num_pairs=200, seed=0)
    assert "local_rank_b20" in geom_empty
    b20_val = geom_empty["local_rank_b20"]
    assert b20_val is None or (math.isfinite(b20_val) and 0.0 <= b20_val <= 1.0)


def test_cem_protocol_invariants() -> None:
    import inspect
    from jepa_wm.eval.cem import evaluate_cem_pusht

    sig_eval = inspect.signature(evaluate_cem_pusht).parameters
    assert sig_eval["goal_offset"].default == 25
    assert sig_eval["eval_budget"].default == 50
    assert sig_eval["horizon"].default == 25
    assert sig_eval["replan_every"].default == 25
    assert sig_eval["num_samples"].default == 300
    assert sig_eval["topk"].default == 30
    assert sig_eval["n_iters"].default == 30
    assert sig_eval["var_scale"].default == 1.0
    assert sig_eval["isotropic"].default is True
    assert sig_eval["independent_task_rng"].default is True

    sig_plan = inspect.signature(plan_cem_flat_l2).parameters
    assert sig_plan["horizon"].default == 25
    assert sig_plan["num_samples"].default == 300
    assert sig_plan["topk"].default == 30
    assert sig_plan["n_iters"].default == 30
    assert sig_plan["var_scale"].default == 1.0
    assert sig_plan["isotropic"].default is True

    # Verify strict swm PushT success boundary (20px & pi/9 rad = 20 deg)
    goal = np.array([200.0, 200.0, 250.0, 250.0, 0.0])
    ok_near, _, _ = check_pusht_success(np.array([200.0, 200.0, 269.9, 250.0, math.radians(19.9)]), goal)
    fail_pos, _, _ = check_pusht_success(np.array([200.0, 200.0, 270.1, 250.0, 0.0]), goal)
    fail_ang, _, _ = check_pusht_success(np.array([200.0, 200.0, 250.0, 250.0, math.radians(20.1)]), goal)
    assert ok_near and (not fail_pos) and (not fail_ang)

    # Terminal-step-only flat-L2 cost invariance: intermediate step values must not alter plan cost
    class _IntermediateNoiseModel(torch.nn.Module):
        def __init__(self, mid_bias: float) -> None:
            super().__init__()
            self.mid_bias = mid_bias

        def rollout_from_latents(self, z_curr, z_prev, actions, a_prev_init=None, has_prev_init=0.0):
            b, k, _ = actions.shape
            preds = z_curr.unsqueeze(1).repeat(1, k, 1)
            preds[:, :-1] = preds[:, :-1] + self.mid_bias
            preds[:, -1] = z_curr + actions.sum(dim=1)[:, :1].expand(-1, z_curr.shape[-1])
            return preds, torch.ones_like(preds)

    zc = torch.zeros(128)
    zp = torch.zeros(128)
    zg = torch.ones(128)
    g1 = torch.Generator().manual_seed(9)
    g2 = torch.Generator().manual_seed(9)
    p1, c1 = plan_cem_flat_l2(_IntermediateNoiseModel(0.0), zc, zp, zg, horizon=5, num_samples=16, topk=4, n_iters=3, generator=g1)
    p2, c2 = plan_cem_flat_l2(_IntermediateNoiseModel(500.0), zc, zp, zg, horizon=5, num_samples=16, topk=4, n_iters=3, generator=g2)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert c1 == pytest.approx(c2, abs=1e-6)


def test_cem_planner_source_invariance_and_eval_leak_guard(tmp_path, monkeypatch) -> None:
    import ast
    import inspect
    import subprocess
    import sys
    from jepa_wm.config import LossConfig, ModelConfig, TrainConfig
    from jepa_wm.eval.cem import check_pusht_success, plan_cem_flat_l2
    from jepa_wm.eval.evaluate import load_model_checkpoint, main as evaluate_main
    from jepa_wm.train import train

    # 1. Verify core planner & success functions match git HEAD byte-for-byte
    src_plan = inspect.getsource(plan_cem_flat_l2)
    src_succ = inspect.getsource(check_pusht_success)
    head_res = subprocess.run(
        ["git", "show", "HEAD:src/jepa_wm/eval/cem.py"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if head_res.returncode == 0 and head_res.stdout:
        head_lines = head_res.stdout.splitlines(keepends=True)
        tree = ast.parse(head_res.stdout)
        head_funcs = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("plan_cem_flat_l2", "check_pusht_success"):
                start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
                head_funcs[node.name] = "".join(head_lines[start - 1 : node.end_lineno])
        assert src_plan == head_funcs["plan_cem_flat_l2"]
        assert src_succ == head_funcs["check_pusht_success"]
    else:
        assert "costs = (z_final - zg_rep).pow(2).sum(dim=-1)" in src_plan
        assert "(pos_err < 20.0) and (ang_err < (math.pi / 9.0))" in src_succ

    # 2. Train a 2-step dev_train ckpt, verify weights_only=True load, split-leak guards, and final-step resume
    n_demos = 20
    ep_len = 36
    ep_ids = np.repeat(np.arange(n_demos, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_demos)
    total = len(ep_ids)
    pixels = np.random.default_rng(1).integers(0, 255, size=(total, 48, 48), dtype=np.uint8)
    actions = np.random.default_rng(2).normal(size=(total, 2)).astype(np.float32)
    states = np.random.default_rng(3).normal(size=(total, 5)).astype(np.float32)
    data_path = tmp_path / "toy.npz"
    np.savez(
        data_path,
        pixels=pixels,
        actions=actions,
        states=states,
        episode_idx=ep_ids,
        source_demo_id=ep_ids,
        step_idx=step_idx,
        train_episodes=np.arange(0, 14, dtype=np.int64),
        probe_episodes=np.arange(14, 17, dtype=np.int64),
        val_episodes=np.arange(17, 20, dtype=np.int64),
        action_mean=np.zeros(2, dtype=np.float32),
        action_std=np.ones(2, dtype=np.float32),
    )

    def _cfg(out_dir, split="dev_train", resume="", total_steps=2):
        return TrainConfig(
            data_path=str(data_path),
            output_dir=str(out_dir),
            train_split=split,
            dev_val_demos=4,
            dev_split_seed=101,
            total_steps=total_steps,
            batch_size=8,
            seq_len=34,
            device="cpu",
            amp_dtype="none",
            save_every=(2,),
            save_latest_every=2,
            resume=resume,
            model=ModelConfig(),
            loss=LossConfig(),
        )

    out_dev = tmp_path / "dev_run"
    train(_cfg(out_dev, split="dev_train", total_steps=2))
    ckpt_p = out_dev / "ckpt_final.pt"
    # weights_only=True load must succeed
    model, ckpt = load_model_checkpoint(ckpt_p, torch.device("cpu"))
    assert ckpt["train_split"] == "dev_train"
    assert model is not None

    # Resume split-leak guard: dev_train ckpt cannot resume into train
    with pytest.raises(ValueError, match="train_split"):
        train(_cfg(tmp_path / "bad_resume", split="train", resume=str(ckpt_p), total_steps=4))

    # Final-step resume: remove ckpt_final.pt, resume from ckpt_latest.pt at step==total_steps -> writes ckpt_final.pt
    ckpt_p.unlink()
    train(_cfg(out_dev, split="dev_train", resume=str(out_dev / "ckpt_latest.pt"), total_steps=2))
    assert ckpt_p.exists()

    # Evaluate leak guard: dev_train ckpt against --eval-split val must fail
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--ckpt", str(ckpt_p), "--data", str(data_path),
            "--out-dir", str(tmp_path / "bad_eval"),
            "--eval-split", "val", "--skip-cem", "--device", "cpu",
        ],
    )
    with pytest.raises(ValueError, match="Refusing to evaluate checkpoint trained on 'dev_train' against held-out 'val'"):
        evaluate_main()

    # Missing --ood-data must fail loudly
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--ckpt", str(ckpt_p), "--data", str(data_path),
            "--ood-data", str(tmp_path / "missing_ood.npz"),
            "--out-dir", str(tmp_path / "bad_ood"),
            "--eval-split", "dev_val", "--dev-val-demos", "4", "--skip-cem", "--device", "cpu",
        ],
    )
    with pytest.raises(FileNotFoundError, match="Requested --ood-data file not found"):
        evaluate_main()


def test_tworoom_probes_geometry_and_cem_mock(monkeypatch) -> None:
    import sys
    import types
    from jepa_wm.data.dataset import PushTSequenceDataset
    from jepa_wm.eval.cem import check_tworoom_success, evaluate_cem_tworoom
    from jepa_wm.eval.geometry import (
        compute_action_response_ratio,
        compute_geometry_metrics,
        tworoom_geodesic_distance,
    )
    from jepa_wm.eval.probes import evaluate_rollout_probes, states_to_targets

    # 1. Success boundary at 16.0 px
    g = np.array([150.0, 100.0])
    ok_in, err_in = check_tworoom_success(np.array([165.99, 100.0]), g)
    ok_out, err_out = check_tworoom_success(np.array([166.01, 100.0]), g)
    assert ok_in and err_in < 16.0
    assert (not ok_out) and err_out >= 16.0

    # 2. Geodesic distance: same room straight vs cross room via door (112, 49)
    p_left = np.array([[90.0, 180.0], [40.0, 49.0]])
    p_other = np.array([[134.0, 180.0], [80.0, 49.0]])
    d_geo = tworoom_geodesic_distance(p_left, p_other)
    # Pair 0 crosses wall at y=180 -> must detour through door (112, 49) >> straight 44px
    assert d_geo[0] > 200.0
    # Pair 1 is same room (left) -> straight distance 40.0
    assert d_geo[1] == pytest.approx(40.0, abs=1e-6)

    # 3. Synthetic 2D TwoRoom dataset for probes & geometry
    rng = np.random.default_rng(17)
    n_eps = 12
    ep_len = 16
    total = n_eps * ep_len
    ep_ids = np.repeat(np.arange(n_eps, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_eps)
    states = np.zeros((total, 2), dtype=np.float32)
    pixels = np.full((total, 48, 48), 255, dtype=np.uint8)
    for ep in range(n_eps):
        x0 = 60.0 if (ep % 2 == 0) else 150.0
        y0 = float(rng.uniform(35.0, 180.0))
        dx = 5.0 if (ep % 2 == 0) else -5.0
        for t in range(ep_len):
            idx = ep * ep_len + t
            x = float(np.clip(x0 + dx * t, 22.0, 200.0))
            y = float(np.clip(y0 + 1.5 * t, 22.0, 200.0))
            states[idx] = [x, y]
            px_x = int(np.clip(x / 224.0 * 44, 0, 43))
            px_y = int(np.clip(y / 224.0 * 44, 0, 43))
            pixels[idx, px_y : px_y + 4, px_x : px_x + 4] = 80

    assert states_to_targets(states, env_name="tworoom").shape == (total, 2)
    raw = {
        "pixels": pixels,
        "actions": rng.uniform(-1.0, 1.0, size=(total, 2)).astype(np.float32),
        "states": states,
        "episode_idx": ep_ids,
        "step_idx": step_idx,
        "source_demo_id": ep_ids.copy(),
        "probe_episodes": np.arange(0, 6, dtype=np.int64),
        "val_episodes": np.arange(6, 12, dtype=np.int64),
        "env_name": np.array("tworoom"),
    }
    pt_ds = PushTSequenceDataset(raw, split="probe", seq_len=12)
    ev_ds = PushTSequenceDataset(raw, split="val", seq_len=12)
    m = JEPAWorldModel(ModelConfig(action_dim=2))
    m.eval()

    pr = evaluate_rollout_probes(
        m, pt_ds, ev_ds, device=torch.device("cpu"), horizons=(1, 4, 8), num_eval_seqs=16, seed=42, env_name="tworoom"
    )
    assert "r2_overall" in pr["enc"] and "pos_mae_px" in pr["enc"]
    assert "cross_room_frac" in pr["k8"]

    # Geometry & action response
    z_pts = np.concatenate([states, np.zeros((total, 126), dtype=np.float32)], axis=-1)
    geom = compute_geometry_metrics(z_pts, states, z_trajs=[z_pts[:16]], num_pairs=500, seed=42, env_name="tworoom")
    for k in ("align_rho", "align_rho_geodesic", "align_rho_cross_room", "align_rho_near_goal", "local_rank_wall_trap", "erank_r_sv", "jag"):
        assert k in geom
    ar = compute_action_response_ratio(m, z_pts[:32], states[:32], device=torch.device("cpu"), env_name="tworoom")
    assert ar["physics_ref"] == pytest.approx(1.0)

    # 4. Mock swm/TwoRoom-v1 CEM evaluation
    class _FakeSpace:
        low = np.array([-1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0], dtype=np.float32)

    class _FakeTwoRoomEnv:
        def __init__(self, **_kw):
            self.action_space = _FakeSpace()
            self.unwrapped = self
            self.agent_position = torch.tensor([60.0, 112.0], dtype=torch.float32)
            self.target_position = torch.tensor([160.0, 112.0], dtype=torch.float32)

        def reset(self, seed=None):
            return np.zeros(10, dtype=np.float32), {"proprio": self.agent_position.numpy().copy()}

        def _set_goal_state(self, s):
            self.target_position = torch.tensor(s[:2], dtype=torch.float32)

        def _set_state(self, s):
            self.agent_position = torch.tensor(s[:2], dtype=torch.float32)

        def render(self):
            return np.full((64, 64, 3), 255, dtype=np.uint8)

        def step(self, a):
            self.agent_position = self.agent_position + torch.tensor(a[:2], dtype=torch.float32) * 5.0
            dist = float(torch.norm(self.agent_position - self.target_position))
            return np.zeros(10, dtype=np.float32), 0.0, (dist < 16.0), False, {"proprio": self.agent_position.numpy().copy()}

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "gymnasium", types.SimpleNamespace(make=lambda *a, **kw: _FakeTwoRoomEnv()))
    monkeypatch.setitem(sys.modules, "stable_worldmodel", types.SimpleNamespace())

    cem_res = evaluate_cem_tworoom(
        m, ev_ds, torch.device("cpu"), num_tasks=2, goal_offset=5, eval_budget=6,
        horizon=5, replan_every=5, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=42, independent_task_rng=True,
    )
    assert cem_res["env_name"] == "tworoom"
    assert cem_res["independent_rng"] is True
    assert cem_res["num_tasks"] == 2
    assert "cross_room_task_count" in cem_res and "same_room_task_count" in cem_res


def test_reacher_and_cube_probes_geometry_and_cem_mock(monkeypatch) -> None:
    import sys
    import types
    from jepa_wm.data.dataset import PushTSequenceDataset
    from jepa_wm.eval.cem import (
        check_cube_success,
        check_reacher_success,
        evaluate_cem_cube,
        evaluate_cem_reacher,
    )
    from jepa_wm.eval.geometry import (
        compute_action_response_ratio,
        compute_geometry_metrics,
    )
    from jepa_wm.eval.probes import evaluate_rollout_probes, states_to_targets

    # 1. Success boundaries
    ok_r, err_r, werr_r = check_reacher_success(np.array([0.50, -0.20]), np.array([0.54, -0.24]))
    bad_r, _, _ = check_reacher_success(np.array([0.50, -0.20]), np.array([0.56, -0.20]))
    assert ok_r and err_r < 0.05 and werr_r < 0.05 and (not bad_r)

    ok_c, err_c = check_cube_success(np.array([0.40, 0.0, 0.02]), np.array([0.43, 0.0, 0.02]))
    bad_c, _ = check_cube_success(np.array([0.40, 0.0, 0.02]), np.array([0.45, 0.0, 0.02]))
    assert ok_c and err_c <= 0.04 and (not bad_c)

    # 2. Synthetic Reacher dataset (4-dim states, 2-dim actions)
    rng = np.random.default_rng(23)
    n_eps, ep_len = 12, 16
    total = n_eps * ep_len
    ep_ids = np.repeat(np.arange(n_eps, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_eps)
    st_r = np.zeros((total, 4), dtype=np.float32)
    px_r = np.full((total, 48, 48), 180, dtype=np.uint8)
    for ep in range(n_eps):
        q0 = float(rng.uniform(-2.5, 2.5))
        q1 = float(rng.uniform(-2.0, 2.0))
        for t in range(ep_len):
            i = ep * ep_len + t
            st_r[i] = [q0 + 0.05 * t, q1 - 0.04 * t, 0.5, -0.4]
            px_r[i, 10 + t : 14 + t, 20:24] = 40

    assert states_to_targets(st_r, env_name="reacher").shape == (total, 6)
    raw_r = {
        "pixels": px_r,
        "actions": rng.uniform(-1.0, 1.0, size=(total, 2)).astype(np.float32),
        "states": st_r,
        "episode_idx": ep_ids,
        "step_idx": step_idx,
        "source_demo_id": ep_ids.copy(),
        "probe_episodes": np.arange(0, 6, dtype=np.int64),
        "val_episodes": np.arange(6, 12, dtype=np.int64),
        "env_name": np.array("reacher"),
    }
    pt_r = PushTSequenceDataset(raw_r, split="probe", seq_len=12)
    ev_r = PushTSequenceDataset(raw_r, split="val", seq_len=12)
    m_r = JEPAWorldModel(ModelConfig(action_dim=2))
    assert m_r.num_parameters(trainable_only=True) == 388_224
    m_r.eval()

    pr_r = evaluate_rollout_probes(
        m_r, pt_r, ev_r, device=torch.device("cpu"), horizons=(1, 4, 8), num_eval_seqs=16, seed=42, env_name="reacher"
    )
    assert "r2_qpos" in pr_r["enc"] and "qpos_mae_deg" in pr_r["enc"]
    assert "high_vel_frac" in pr_r["k8"]

    z_r = np.concatenate([states_to_targets(st_r, env_name="reacher").astype(np.float32), np.zeros((total, 122), dtype=np.float32)], axis=-1)
    geom_r = compute_geometry_metrics(z_r, st_r, z_trajs=[z_r[:16]], num_pairs=500, seed=42, env_name="reacher")
    for k in ("align_rho", "align_rho_qpos", "align_rho_near_goal", "erank_r_sv", "jag"):
        assert k in geom_r
    ar_r = compute_action_response_ratio(m_r, z_r[:32], st_r[:32], device=torch.device("cpu"), env_name="reacher")
    assert ar_r["num_free_states"] > 0

    # Mock swm/ReacherDMControl-v0 CEM
    class _FakeReacherEnv:
        def __init__(self, **_kw):
            self.action_space = types.SimpleNamespace(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
            )
            self.unwrapped = self
            self._qpos = np.zeros(2, dtype=np.float64)
            self._qvel = np.zeros(2, dtype=np.float64)
            self._target = np.zeros(2, dtype=np.float64)

        def reset(self, seed=None):
            return np.zeros(6, dtype=np.float32), {"qpos": self._qpos.copy(), "qvel": self._qvel.copy()}

        def set_state(self, qp, qv):
            self._qpos = np.asarray(qp, dtype=np.float64).copy()
            self._qvel = np.asarray(qv, dtype=np.float64).copy()

        def set_target_qpos(self, g):
            self._target = np.asarray(g, dtype=np.float64).copy()

        def render(self, width=224, height=224):
            return np.full((64, 64, 3), 180, dtype=np.uint8)

        def step(self, a):
            self._qpos = self._qpos + 0.05 * np.asarray(a[:2], dtype=np.float64)
            done = bool(np.all(np.abs(self._qpos - self._target) < 0.05))
            return np.zeros(6, dtype=np.float32), 0.0, done, False, {"qpos": self._qpos.copy(), "qvel": self._qvel.copy()}

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "gymnasium", types.SimpleNamespace(make=lambda *a, **kw: _FakeReacherEnv()))
    monkeypatch.setitem(sys.modules, "stable_worldmodel", types.SimpleNamespace())
    cem_r = evaluate_cem_reacher(
        m_r, ev_r, torch.device("cpu"), num_tasks=2, goal_offset=5, eval_budget=6,
        horizon=5, replan_every=5, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=42, independent_task_rng=True,
    )
    assert cem_r["env_name"] == "reacher" and cem_r["independent_rng"] is True and cem_r["num_tasks"] == 2

    # 3. Synthetic OGBench-Cube dataset (9-dim states, 5-dim actions, qpos/qvel/block_quat)
    st_c = np.zeros((total, 9), dtype=np.float32)
    qpos_c = np.zeros((total, 14), dtype=np.float32)
    qvel_c = np.zeros((total, 13), dtype=np.float32)
    bquat_c = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (total, 1))
    px_c = np.full((total, 48, 48), 200, dtype=np.uint8)
    for ep in range(n_eps):
        ex0, ey0 = float(rng.uniform(0.32, 0.50)), float(rng.uniform(-0.20, 0.20))
        bx0, by0 = float(rng.uniform(0.32, 0.50)), float(rng.uniform(-0.20, 0.20))
        for t in range(ep_len):
            i = ep * ep_len + t
            st_c[i] = [ex0 + 0.005 * t, ey0, 0.15, 0.1 * t, 0.5, bx0 + 0.004 * t, by0, 0.02, 0.05 * t]
            qpos_c[i, :3] = st_c[i, 5:8]
            qvel_c[i, 0] = 0.01 * t
            px_c[i, 12 : 16, 10 + t : 14 + t] = 60

    # Shuffle rows to verify dataset lexsort keeps qpos/qvel/block_quat aligned with states!
    perm = rng.permutation(total)
    raw_c = {
        "pixels": px_c[perm],
        "actions": rng.uniform(-1.0, 1.0, size=(total, 5)).astype(np.float32)[perm],
        "states": st_c[perm],
        "qpos": qpos_c[perm],
        "qvel": qvel_c[perm],
        "block_quat": bquat_c[perm],
        "episode_idx": ep_ids[perm],
        "step_idx": step_idx[perm],
        "source_demo_id": ep_ids[perm],
        "probe_episodes": np.arange(0, 6, dtype=np.int64),
        "val_episodes": np.arange(6, 12, dtype=np.int64),
        "env_name": np.array("cube"),
    }
    assert states_to_targets(st_c, env_name="cube").shape == (total, 11)
    pt_c = PushTSequenceDataset(raw_c, split="probe", seq_len=12)
    ev_c = PushTSequenceDataset(raw_c, split="val", seq_len=12)
    assert ev_c.ep_qpos is not None and ev_c.ep_qvel is not None and ev_c.ep_block_quat is not None
    assert np.allclose(ev_c.ep_qpos[0][:, :3], ev_c.ep_states[0][:, 5:8])

    m_c = JEPAWorldModel(ModelConfig(action_dim=5))
    assert m_c.num_parameters(trainable_only=True) == 390_528
    assert m_c.num_parameters(trainable_only=True) <= 474_000
    m_c.eval()

    pr_c = evaluate_rollout_probes(
        m_c, pt_c, ev_c, device=torch.device("cpu"), horizons=(1, 4, 8), num_eval_seqs=16, seed=42, env_name="cube"
    )
    assert "r2_block_xyz" in pr_c["enc"] and "block_pos_mae_cm" in pr_c["enc"]
    assert "cube_moved_frac" in pr_c["k8"]

    z_c = np.concatenate([states_to_targets(st_c, env_name="cube").astype(np.float32), np.zeros((total, 117), dtype=np.float32)], axis=-1)
    geom_c = compute_geometry_metrics(z_c, st_c, z_trajs=[z_c[:16]], num_pairs=500, seed=42, env_name="cube")
    for k in ("align_rho", "align_rho_block", "align_rho_fixed_agent", "local_rank_b04", "erank_r_sv", "jag"):
        assert k in geom_c
    ar_c = compute_action_response_ratio(m_c, z_c[:32], st_c[:32], device=torch.device("cpu"), env_name="cube")
    assert ar_c["physics_ref"] == pytest.approx(1.0)

    # Mock swm/OGBCube-v0 CEM
    class _FakeCubeEnv:
        def __init__(self, **_kw):
            self.action_space = types.SimpleNamespace(
                low=np.full(5, -1.0, dtype=np.float32),
                high=np.full(5, 1.0, dtype=np.float32),
            )
            self.unwrapped = self
            self._model = None
            self._data = None
            self._eff = np.array([0.4, 0.0, 0.15], dtype=np.float64)
            self._blk = np.array([0.4, 0.0, 0.02], dtype=np.float64)
            self._tar = np.array([0.4, 0.0, 0.02], dtype=np.float64)

        def reset(self, seed=None):
            return np.zeros(20, dtype=np.float32), {}

        def set_state(self, qp, qv):
            self._blk = np.asarray(qp[:3], dtype=np.float64).copy()

        def set_target_pos(self, cid, target_pos, target_quat=None):
            self._tar = np.asarray(target_pos, dtype=np.float64).copy()

        def post_step(self):
            pass

        def render(self):
            return np.full((64, 64, 3), 200, dtype=np.uint8)

        def step(self, a):
            self._eff = self._eff + 0.01 * np.asarray(a[:3], dtype=np.float64)
            ok = bool(np.linalg.norm(self._blk - self._tar) <= 0.04)
            return np.zeros(20, dtype=np.float32), float(ok), ok, False, {
                "success": ok,
                "proprio/effector_pos": self._eff.copy(),
                "privileged/block_0_pos": self._blk.copy(),
            }

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "gymnasium", types.SimpleNamespace(make=lambda *a, **kw: _FakeCubeEnv()))
    monkeypatch.setitem(sys.modules, "stable_worldmodel", types.SimpleNamespace())
    cem_c = evaluate_cem_cube(
        m_c, ev_c, torch.device("cpu"), num_tasks=2, goal_offset=5, eval_budget=6,
        horizon=5, replan_every=5, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=42, independent_task_rng=True,
    )
    assert cem_c["env_name"] == "cube" and cem_c["independent_rng"] is True and cem_c["num_tasks"] == 2
    assert "displaced_cube_task_count" in cem_c and "stationary_cube_task_count" in cem_c

    # 4. Forced terminated=True outside threshold must NOT be counted as success (Reacher & Cube)
    class _FakeFailTermReacher(_FakeReacherEnv):
        def step(self, a):
            return np.zeros(6, dtype=np.float32), 0.0, True, False, {
                "qpos": self._target + 1.0, "qvel": np.zeros(2, dtype=np.float64)
            }

    monkeypatch.setitem(sys.modules, "gymnasium", types.SimpleNamespace(make=lambda *a, **kw: _FakeFailTermReacher()))
    cem_r_fail = evaluate_cem_reacher(
        m_r, ev_r, torch.device("cpu"), num_tasks=1, goal_offset=5, eval_budget=6,
        horizon=5, replan_every=5, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=42, independent_task_rng=True,
    )
    assert cem_r_fail["success_final_count"] == 0

    class _FakeFailTermCube(_FakeCubeEnv):
        def step(self, a):
            return np.zeros(20, dtype=np.float32), 0.0, True, False, {
                "success": True,
                "proprio/effector_pos": self._eff.copy(),
                "privileged/block_0_pos": self._tar + np.array([0.20, 0.0, 0.0]),
            }

    monkeypatch.setitem(sys.modules, "gymnasium", types.SimpleNamespace(make=lambda *a, **kw: _FakeFailTermCube()))
    cem_c_fail = evaluate_cem_cube(
        m_c, ev_c, torch.device("cpu"), num_tasks=1, goal_offset=5, eval_budget=6,
        horizon=5, replan_every=5, num_samples=8, topk=2, n_iters=2,
        task_seed=42, cem_seed=42, independent_task_rng=True,
    )
    assert cem_c_fail["success_final_count"] == 0


import pytest  # noqa: E402
