"""Leak-free OOD autoregressive linear probing for PushT states.

Key anti-leakage guarantees:
  1. Ridge probe is fitted ONLY on real-frame latents from `probe_train` episodes.
  2. The EXACT SAME fixed probe weights are applied to Enc, k1, k16, k32 rollouts
     on held-out / independent OOD episodes (never refitted per horizon!).
  3. Reports Agent XY, Block XY, Block (cos theta, sin theta), overall R^2,
     circular angle MAE (deg), contact-only subset R^2, plus copy-last and
     actions-only sanity baselines.
"""

from __future__ import annotations

import math
import numpy as np
import torch
from sklearn.linear_model import Ridge

from jepa_wm.data.dataset import PushTSequenceDataset
from jepa_wm.eval.geometry import wrap_angle


def states_to_targets(states: np.ndarray, env_name: str = "pusht") -> np.ndarray:
    """Convert raw environment states to linear-probe target vectors.

    - pusht: [ax, ay, bx, by, theta, ...] -> [ax, ay, bx, by, cos θ, sin θ]
    - tworoom: [ax, ay, ...] -> [ax, ay]
    - generic fallback: raw float64 state vector
    """
    if env_name == "pusht":
        theta = states[..., 4]
        return np.concatenate(
            [
                states[..., :4],
                np.cos(theta)[..., None],
                np.sin(theta)[..., None],
            ],
            axis=-1,
        ).astype(np.float64)
    if env_name == "tworoom":
        return states[..., :2].astype(np.float64)
    if env_name == "reacher":
        q0 = states[..., 0]
        q1 = states[..., 1]
        return np.concatenate(
            [
                np.cos(q0)[..., None],
                np.sin(q0)[..., None],
                np.cos(q1)[..., None],
                np.sin(q1)[..., None],
                states[..., 2:4],
            ],
            axis=-1,
        ).astype(np.float64)
    if env_name == "cube":
        eff_yaw = states[..., 3]
        blk_yaw = states[..., 8]
        return np.concatenate(
            [
                states[..., 0:3],
                np.cos(eff_yaw)[..., None],
                np.sin(eff_yaw)[..., None],
                states[..., 4:5],
                states[..., 5:8],
                np.cos(blk_yaw)[..., None],
                np.sin(blk_yaw)[..., None],
            ],
            axis=-1,
        ).astype(np.float64)
    return np.asarray(states, dtype=np.float64)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard variance-weighted R^2 score (uniform_average over target dims)."""
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    mean = y_true.mean(axis=0, keepdims=True)
    ss_tot = np.sum((y_true - mean) ** 2, axis=0)
    valid = ss_tot > 1e-10
    if not np.any(valid):
        return 0.0
    r2s = 1.0 - ss_res[valid] / ss_tot[valid]
    return float(np.mean(r2s))


def _angle_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute circular angle MAE (deg) and cos/sin R^2."""
    c_true, s_true = y_true[:, 4], y_true[:, 5]
    c_pred, s_pred = y_pred[:, 4], y_pred[:, 5]
    th_true = np.arctan2(s_true, c_true)
    th_pred = np.arctan2(s_pred, c_pred)
    err_deg = np.abs(wrap_angle(th_pred - th_true)) * (180.0 / math.pi)
    return {
        "angle_r2": _r2_score(y_true[:, 4:6], y_pred[:, 4:6]),
        "angle_mae_deg": float(np.mean(err_deg)),
    }


def _breakdown_metrics(y_true: np.ndarray, y_pred: np.ndarray, env_name: str = "pusht") -> dict[str, float]:
    if env_name == "tworoom":
        return {
            "r2_overall": _r2_score(y_true, y_pred),
            "r2_agent": _r2_score(y_true[:, 0:2], y_pred[:, 0:2]),
            "r2_x": _r2_score(y_true[:, 0:1], y_pred[:, 0:1]),
            "r2_y": _r2_score(y_true[:, 1:2], y_pred[:, 1:2]),
            "pos_mae_px": float(np.mean(np.linalg.norm(y_pred[:, :2] - y_true[:, :2], axis=-1))),
        }
    if env_name == "reacher":
        q0_true = np.arctan2(y_true[:, 1], y_true[:, 0])
        q0_pred = np.arctan2(y_pred[:, 1], y_pred[:, 0])
        q1_true = np.arctan2(y_true[:, 3], y_true[:, 2])
        q1_pred = np.arctan2(y_pred[:, 3], y_pred[:, 2])
        err0_deg = np.abs(wrap_angle(q0_pred - q0_true)) * (180.0 / math.pi)
        err1_deg = np.abs(wrap_angle(q1_pred - q1_true)) * (180.0 / math.pi)
        return {
            "r2_overall": _r2_score(y_true, y_pred),
            "r2_qpos": _r2_score(y_true[:, 0:4], y_pred[:, 0:4]),
            "r2_qvel": _r2_score(y_true[:, 4:6], y_pred[:, 4:6]),
            "qpos_mae_deg": float(np.mean(0.5 * (err0_deg + err1_deg))),
            "qpos_max_mae_deg": float(np.mean(np.maximum(err0_deg, err1_deg))),
        }
    if env_name == "cube":
        eff_err_cm = np.linalg.norm(y_pred[:, 0:3] - y_true[:, 0:3], axis=-1) * 100.0
        blk_err_cm = np.linalg.norm(y_pred[:, 6:9] - y_true[:, 6:9], axis=-1) * 100.0
        byaw_true = np.arctan2(y_true[:, 10], y_true[:, 9])
        byaw_pred = np.arctan2(y_pred[:, 10], y_pred[:, 9])
        byaw_mae_deg = float(np.mean(np.abs(wrap_angle(byaw_pred - byaw_true)) * (180.0 / math.pi)))
        return {
            "r2_overall": _r2_score(y_true, y_pred),
            "r2_effector_xyz": _r2_score(y_true[:, 0:3], y_pred[:, 0:3]),
            "r2_gripper": _r2_score(y_true[:, 5:6], y_pred[:, 5:6]),
            "r2_block_xyz": _r2_score(y_true[:, 6:9], y_pred[:, 6:9]),
            "r2_block_yaw": _r2_score(y_true[:, 9:11], y_pred[:, 9:11]),
            "effector_pos_mae_cm": float(np.mean(eff_err_cm)),
            "block_pos_mae_cm": float(np.mean(blk_err_cm)),
            "block_yaw_mae_deg": byaw_mae_deg,
        }
    if env_name != "pusht":
        return {"r2_overall": _r2_score(y_true, y_pred)}
    out = {
        "r2_overall": _r2_score(y_true, y_pred),
        "r2_agent": _r2_score(y_true[:, 0:2], y_pred[:, 0:2]),
        "r2_block_xy": _r2_score(y_true[:, 2:4], y_pred[:, 2:4]),
    }
    out.update(_angle_metrics(y_true, y_pred))
    return out


def fit_ridge_probe(
    z_train: np.ndarray,
    states_train: np.ndarray,
    alpha: float = 1.0,
    env_name: str = "pusht",
) -> Ridge:
    """Fit a standardized linear Ridge probe on real encoded probe-train latents."""
    y = states_to_targets(states_train, env_name=env_name)
    # Standardize y internally via manual scale so alpha treats XY and cos/sin fairly
    y_mean = y.mean(axis=0)
    y_std = np.maximum(y.std(axis=0), 1e-6)
    y_scaled = (y - y_mean) / y_std
    reg = Ridge(alpha=alpha)
    reg.fit(z_train.astype(np.float64), y_scaled)
    # Attach inverse transform metadata
    reg._y_mean = y_mean  # type: ignore[attr-defined]
    reg._y_std = y_std  # type: ignore[attr-defined]
    return reg


def predict_ridge_probe(reg: Ridge, z: np.ndarray) -> np.ndarray:
    y_scaled = reg.predict(z.astype(np.float64))
    return y_scaled * reg._y_std + reg._y_mean  # type: ignore[attr-defined]


@torch.no_grad()
def encode_dataset_frames(
    model: torch.nn.Module,
    dataset: PushTSequenceDataset,
    device: torch.device,
    max_frames: int = 8000,
    batch_size: int = 256,
    distractor_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode individual real frames from a dataset split."""
    model.eval()
    frames_all = []
    states_all = []
    for px, st in zip(dataset.ep_pixels, dataset.ep_states):
        frames_all.append(px)
        states_all.append(st)
    px_cat = np.concatenate(frames_all, axis=0)
    st_cat = np.concatenate(states_all, axis=0)

    if len(px_cat) > max_frames:
        idx = np.linspace(0, len(px_cat) - 1, max_frames).astype(np.int64)
        px_cat = px_cat[idx]
        st_cat = st_cat[idx]

    zs = []
    for s in range(0, len(px_cat), batch_size):
        e = min(s + batch_size, len(px_cat))
        x = torch.from_numpy(px_cat[s:e]).to(device=device, dtype=torch.float32).unsqueeze(1) / 255.0
        if distractor_fn is not None:
            x = distractor_fn(x.unsqueeze(1)).squeeze(1)
        z = model.encode(x)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0), st_cat


@torch.no_grad()
def evaluate_rollout_probes(
    model: torch.nn.Module,
    probe_train_ds: PushTSequenceDataset,
    eval_ds: PushTSequenceDataset,
    device: torch.device,
    horizons: tuple[int, ...] = (1, 16, 25, 32),
    num_eval_seqs: int = 512,
    ridge_alpha: float = 1.0,
    seed: int = 42,
    distractor_cfg=None,
    has_prev_init: float = 1.0,
    env_name: str = "pusht",
) -> dict:
    """Evaluate fixed ridge probe on Enc and purely autoregressive k-step rollouts."""
    from jepa_wm.data.distractors import apply_distractors_batch

    model.eval()
    max_h = max(horizons)
    seq_len = 2 + max_h
    if eval_ds.seq_len < seq_len:
        raise ValueError(f"eval_ds.seq_len ({eval_ds.seq_len}) must be >= {seq_len}")

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def _dist_fn(frames_5d: torch.Tensor) -> torch.Tensor:
        if distractor_cfg is None or distractor_cfg.mode == "none":
            return frames_5d
        return apply_distractors_batch(frames_5d, distractor_cfg, generator=gen)

    # 1. Fit probe strictly on real probe_train frames
    z_pt, st_pt = encode_dataset_frames(
        model, probe_train_ds, device=device, max_frames=8000, distractor_fn=_dist_fn
    )
    probe = fit_ridge_probe(z_pt, st_pt, alpha=ridge_alpha, env_name=env_name)

    # 2. Sample deterministic evaluation sequences from eval_ds
    rng = np.random.default_rng(seed)
    n_avail = len(eval_ds.window_starts)
    n_pick = min(num_eval_seqs, n_avail)
    chosen = rng.choice(n_avail, size=n_pick, replace=False)

    px_list, act_list, st_list = [], [], []
    for idx in chosen:
        s = int(eval_ds.window_starts[int(idx)])
        e = s + seq_len
        px_list.append(eval_ds.pixels[s:e])
        act_list.append(eval_ds.action_norm[s:e])
        st_list.append(eval_ds.states[s:e])

    px_arr = np.stack(px_list, axis=0)  # (N, T, H, W)
    act_norm = np.stack(act_list, axis=0)  # (N, T, A)
    st_arr = np.stack(st_list, axis=0)  # (N, T, S)

    # Encode and roll out in batches
    enc_targets_z = []
    enc_kmax_z = []
    pred_z_by_h: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    bs = 128
    for s in range(0, n_pick, bs):
        e = min(s + bs, n_pick)
        x = torch.from_numpy(px_arr[s:e]).to(device=device, dtype=torch.float32).unsqueeze(2) / 255.0
        x = _dist_fn(x)
        a = torch.from_numpy(act_norm[s:e].astype(np.float32)).to(device=device)

        z_init = model.encode(x[:, :2])  # (b, 2, D)
        z_t_eval = z_init[:, 1]
        enc_targets_z.append(z_t_eval.cpu().numpy())
        z_kmax_eval = model.encode(x[:, 1 + max_h])
        enc_kmax_z.append(z_kmax_eval.cpu().numpy())

        z_prev_in = z_init[:, 0] if has_prev_init > 0.0 else z_init[:, 1]
        a_prev_in = a[:, 0] if has_prev_init > 0.0 else torch.zeros_like(a[:, 0])
        preds, _ = model.rollout_from_latents(
            z_curr=z_init[:, 1],
            z_prev=z_prev_in,
            actions=a[:, 1 : 1 + max_h],
            a_prev_init=a_prev_in,
            has_prev_init=has_prev_init,
        )
        for h in horizons:
            pred_z_by_h[h].append(preds[:, h - 1].cpu().numpy())

    z_enc = np.concatenate(enc_targets_z, axis=0)
    z_enc_kmax = np.concatenate(enc_kmax_z, axis=0)
    y_t0 = states_to_targets(st_arr[:, 1], env_name=env_name)
    y_kmax = states_to_targets(st_arr[:, 1 + max_h], env_name=env_name)
    results: dict = {
        "num_eval_seqs": int(n_pick),
        "has_prev_init": float(has_prev_init),
        "enc": _breakdown_metrics(y_t0, predict_ridge_probe(probe, z_enc), env_name=env_name),
        "enc_kmax": _breakdown_metrics(y_kmax, predict_ridge_probe(probe, z_enc_kmax), env_name=env_name),
    }

    # Evaluate each horizon using the EXACT SAME fixed probe
    for h in horizons:
        z_h = np.concatenate(pred_z_by_h[h], axis=0)
        y_h = states_to_targets(st_arr[:, 1 + h], env_name=env_name)
        y_hat = predict_ridge_probe(probe, z_h)
        m = _breakdown_metrics(y_h, y_hat, env_name=env_name)

        if env_name == "pusht":
            # Block-moved subset (net displacement > 2px or |dtheta| > 1 deg)
            # Note: not true contact detection (named explicitly to avoid ambiguity).
            b_disp = np.linalg.norm(st_arr[:, 1 + h, 2:4] - st_arr[:, 1, 2:4], axis=-1)
            th_disp = np.abs(wrap_angle(st_arr[:, 1 + h, 4] - st_arr[:, 1, 4])) * (180.0 / math.pi)
            moved_mask = (b_disp > 2.0) | (th_disp > 1.0)
            if moved_mask.sum() >= 20:
                m["block_moved_frac"] = float(moved_mask.mean())
                m["block_moved_r2_overall"] = _r2_score(y_h[moved_mask], y_hat[moved_mask])
                m["block_moved_r2_block_xy"] = _r2_score(y_h[moved_mask, 2:4], y_hat[moved_mask, 2:4])
                m["block_moved_angle_r2"] = _r2_score(y_h[moved_mask, 4:6], y_hat[moved_mask, 4:6])
            else:
                m["block_moved_frac"] = float(moved_mask.mean())
        elif env_name == "tworoom":
            cross_mask = (st_arr[:, 1, 0] < 112.0) != (st_arr[:, 1 + h, 0] < 112.0)
            m["cross_room_frac"] = float(cross_mask.mean())
            if cross_mask.sum() >= 10:
                m["cross_room_r2_overall"] = _r2_score(y_h[cross_mask], y_hat[cross_mask])
                m["cross_room_pos_mae_px"] = float(
                    np.mean(np.linalg.norm(y_hat[cross_mask, :2] - y_h[cross_mask, :2], axis=-1))
                )
        elif env_name == "reacher":
            hv_mask = np.linalg.norm(st_arr[:, 1 + h, 2:4], axis=-1) > 1.0
            m["high_vel_frac"] = float(hv_mask.mean())
            if hv_mask.sum() >= 10:
                m["high_vel_r2_qpos"] = _r2_score(y_h[hv_mask, 0:4], y_hat[hv_mask, 0:4])
                q0_t = np.arctan2(y_h[hv_mask, 1], y_h[hv_mask, 0])
                q0_p = np.arctan2(y_hat[hv_mask, 1], y_hat[hv_mask, 0])
                q1_t = np.arctan2(y_h[hv_mask, 3], y_h[hv_mask, 2])
                q1_p = np.arctan2(y_hat[hv_mask, 3], y_hat[hv_mask, 2])
                e0 = np.abs(wrap_angle(q0_p - q0_t)) * (180.0 / math.pi)
                e1 = np.abs(wrap_angle(q1_p - q1_t)) * (180.0 / math.pi)
                m["high_vel_qpos_mae_deg"] = float(np.mean(0.5 * (e0 + e1)))
        elif env_name == "cube":
            b_disp = np.linalg.norm(st_arr[:, 1 + h, 5:8] - st_arr[:, 1, 5:8], axis=-1)
            moved_mask = b_disp > 0.01
            m["cube_moved_frac"] = float(moved_mask.mean())
            if moved_mask.sum() >= 10:
                m["cube_moved_r2_overall"] = _r2_score(y_h[moved_mask], y_hat[moved_mask])
                m["cube_moved_r2_block_xyz"] = _r2_score(y_h[moved_mask, 6:9], y_hat[moved_mask, 6:9])
                m["cube_moved_block_pos_mae_cm"] = float(
                    np.mean(np.linalg.norm(y_hat[moved_mask, 6:9] - y_h[moved_mask, 6:9], axis=-1) * 100.0)
                )

        # Sanity baseline: copy-last
        m["copy_last_r2"] = _r2_score(y_h, y_t0)
        results[f"k{h}"] = m

    # Leak-free actions-only baseline: fit strictly on probe_train_ds using ONLY actions (no y_t0, no eval labels)
    try:
        pt_avail = len(probe_train_ds.window_starts)
        pt_pick = min(max(n_pick, 512), pt_avail)
        pt_chosen = rng.choice(pt_avail, size=pt_pick, replace=False)
        pt_a = np.stack([probe_train_ds.action_norm[int(probe_train_ds.window_starts[i]) + 1 : int(probe_train_ds.window_starts[i]) + 1 + max_h].reshape(-1) for i in pt_chosen], axis=0)
        pt_y = states_to_targets(
            np.stack([probe_train_ds.states[int(probe_train_ds.window_starts[i]) + 1 + max_h] for i in pt_chosen], axis=0),
            env_name=env_name,
        )
        eval_a = act_norm[:, 1 : 1 + max_h].reshape(n_pick, -1)
        eval_y = states_to_targets(st_arr[:, 1 + max_h], env_name=env_name)
        reg_act = Ridge(alpha=10.0)
        reg_act.fit(pt_a, pt_y)
        results["actions_only_baseline_kmax_r2"] = _r2_score(eval_y, reg_act.predict(eval_a))
    except Exception:
        pass

    return results
