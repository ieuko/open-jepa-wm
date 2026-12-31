"""Latent geometry metrics: Align rho, Jaggedness, and all 3 erank definitions."""

from __future__ import annotations

import math
import numpy as np
from scipy.stats import spearmanr


def wrap_angle(delta: np.ndarray) -> np.ndarray:
    """Wrap angle differences to [-pi, pi]."""
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def physical_distance(s1: np.ndarray, s2: np.ndarray, angle_scale: float | None = None) -> np.ndarray:
    """Compute PushT physical distance consistent with swm success tolerances.

    swm PushT success threshold:
      sqrt(||dp_agent||^2 + ||dp_block||^2) < 20  AND  |wrap(dtheta)| < pi/9
    So angle_scale = 20 / (pi/9) places 1 threshold unit on equal footing.
    State layout assumed: [agent_x, agent_y, block_x, block_y, block_angle, ...].
    """
    if angle_scale is None:
        angle_scale = 20.0 / (math.pi / 9.0)
    dp = s1[..., :2] - s2[..., :2]
    db = s1[..., 2:4] - s2[..., 2:4]
    dtheta = wrap_angle(s1[..., 4] - s2[..., 4])
    d2 = (dp * dp).sum(axis=-1) + (db * db).sum(axis=-1) + (angle_scale * dtheta) ** 2
    return np.sqrt(np.maximum(d2, 0.0))


def block_distance(s1: np.ndarray, s2: np.ndarray, angle_scale: float | None = None) -> np.ndarray:
    """Compute T-block-only physical distance (x, y, theta)."""
    if angle_scale is None:
        angle_scale = 20.0 / (math.pi / 9.0)
    db = s1[..., 2:4] - s2[..., 2:4]
    dtheta = wrap_angle(s1[..., 4] - s2[..., 4])
    return np.sqrt(np.maximum((db * db).sum(axis=-1) + (angle_scale * dtheta) ** 2, 0.0))


def tworoom_geodesic_distance(
    s1: np.ndarray,
    s2: np.ndarray,
    wall_x: float = 112.0,
    door_xy: tuple[float, float] = (112.0, 49.0),
) -> np.ndarray:
    """Shortest doorway-respecting distance in TwoRoom (straight if same room, via door if opposite)."""
    p1 = np.asarray(s1[..., :2], dtype=np.float64)
    p2 = np.asarray(s2[..., :2], dtype=np.float64)
    euclid = np.linalg.norm(p1 - p2, axis=-1)
    same_room = (p1[..., 0] < wall_x) == (p2[..., 0] < wall_x)
    door = np.asarray(door_xy, dtype=np.float64)
    via_door = np.linalg.norm(p1 - door, axis=-1) + np.linalg.norm(door - p2, axis=-1)
    return np.where(same_room, euclid, via_door)


def reacher_distance(s1: np.ndarray, s2: np.ndarray, vel_scale: float = 0.1) -> np.ndarray:
    """Reacher physical distance combining circular joint angle diff (rad) and scaled velocity diff."""
    dq = wrap_angle(np.asarray(s1[..., :2], dtype=np.float64) - np.asarray(s2[..., :2], dtype=np.float64))
    dv = np.asarray(s1[..., 2:4], dtype=np.float64) - np.asarray(s2[..., 2:4], dtype=np.float64)
    d2 = (dq * dq).sum(axis=-1) + (vel_scale ** 2) * (dv * dv).sum(axis=-1)
    return np.sqrt(np.maximum(d2, 0.0))


def cube_distance(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """OGBench-Cube 3D physical distance combining end-effector XYZ and cube XYZ (meters)."""
    de = np.asarray(s1[..., 0:3], dtype=np.float64) - np.asarray(s2[..., 0:3], dtype=np.float64)
    db = np.asarray(s1[..., 5:8], dtype=np.float64) - np.asarray(s2[..., 5:8], dtype=np.float64)
    return np.sqrt(np.maximum((de * de).sum(axis=-1) + (db * db).sum(axis=-1), 0.0))


def compute_effective_ranks(z: np.ndarray) -> dict[str, float]:
    """Compute all three effective-rank definitions on centered latents (N, D).

    - r_sv:  exp(H(sigma_i / sum sigma_j))          (singular-value entropy)
    - r_cov: exp(H(sigma_i^2 / sum sigma_j^2))      (covariance eigenvalue entropy)
    - pr:    (sum sigma_i^2)^2 / sum sigma_i^4      (participation ratio, SVReg paper)
    """
    zc = z.astype(np.float64) - z.astype(np.float64).mean(axis=0, keepdims=True)
    if zc.shape[0] < 2:
        return {"r_sv": 0.0, "r_cov": 0.0, "pr": 0.0}
    s = np.linalg.svd(zc, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return {"r_sv": 0.0, "r_cov": 0.0, "pr": 0.0}

    p_sv = s / s.sum()
    r_sv = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-30))))

    lam = s * s
    p_cov = lam / lam.sum()
    r_cov = float(np.exp(-np.sum(p_cov * np.log(p_cov + 1e-30))))

    pr = float((lam.sum() ** 2) / np.sum(lam * lam))
    return {"r_sv": r_sv, "r_cov": r_cov, "pr": pr}


def compute_align_rho(
    z: np.ndarray,
    states: np.ndarray,
    num_pairs: int = 20000,
    seed: int = 42,
    env_name: str = "pusht",
) -> dict[str, float]:
    """Spearman correlation between flat-L2 latent distance and physical distance."""
    n = z.shape[0]
    if n < 4:
        if env_name == "tworoom":
            return {
                "align_rho": 0.0,
                "align_rho_geodesic": 0.0,
                "align_rho_cross_room": 0.0,
                "align_rho_near_goal": 0.0,
            }
        if env_name == "reacher":
            return {
                "align_rho": 0.0,
                "align_rho_qpos": 0.0,
                "align_rho_near_goal": 0.0,
            }
        return {"align_rho": 0.0, "align_rho_block": 0.0, "align_rho_near_goal": 0.0, "align_rho_fixed_agent": 0.0}

    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=num_pairs)
    j = rng.integers(0, n - 1, size=num_pairs)
    j = np.where(j >= i, j + 1, j)

    dz = np.linalg.norm(z[i] - z[j], axis=-1)

    def _safe_rho(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 20 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        val = spearmanr(a, b).statistic
        return float(val) if np.isfinite(val) else 0.0

    if env_name == "tworoom":
        dp_euclid = np.linalg.norm(states[i, :2] - states[j, :2], axis=-1)
        dp_geo = tworoom_geodesic_distance(states[i], states[j])
        cross_mask = (states[i, 0] < 112.0) != (states[j, 0] < 112.0)
        local_thresh = min(32.0, float(np.quantile(dp_euclid, 0.25)))
        local_mask = dp_euclid <= local_thresh
        return {
            "align_rho": _safe_rho(dz, dp_euclid),
            "align_rho_geodesic": _safe_rho(dz, dp_geo),
            "align_rho_cross_room": _safe_rho(dz[cross_mask], dp_geo[cross_mask]),
            "align_rho_near_goal": _safe_rho(dz[local_mask], dp_euclid[local_mask]),
        }

    if env_name == "reacher":
        dp_qpos = np.linalg.norm(wrap_angle(states[i, :2] - states[j, :2]), axis=-1)
        dp_full = reacher_distance(states[i], states[j])
        local_thresh = min(0.35, float(np.quantile(dp_qpos, 0.25)))
        local_mask = dp_qpos <= local_thresh
        return {
            "align_rho": _safe_rho(dz, dp_full),
            "align_rho_qpos": _safe_rho(dz, dp_qpos),
            "align_rho_near_goal": _safe_rho(dz[local_mask], dp_qpos[local_mask]),
        }

    if env_name == "cube":
        dp_full = cube_distance(states[i], states[j])
        dp_block = np.linalg.norm(states[i, 5:8] - states[j, 5:8], axis=-1)
        dp_eff = np.linalg.norm(states[i, 0:3] - states[j, 0:3], axis=-1)
        local_thresh = min(0.12, float(np.quantile(dp_full, 0.25)))
        local_mask = dp_full <= local_thresh
        fa_mask = dp_eff <= 0.05
        return {
            "align_rho": _safe_rho(dz, dp_full),
            "align_rho_block": _safe_rho(dz, dp_block),
            "align_rho_near_goal": _safe_rho(dz[local_mask], dp_full[local_mask]),
            "align_rho_fixed_agent": _safe_rho(dz[fa_mask], dp_block[fa_mask]),
        }

    dp_full = physical_distance(states[i], states[j])
    dp_block = block_distance(states[i], states[j])

    rho_full = _safe_rho(dz, dp_full)
    rho_block = _safe_rho(dz, dp_block)

    # Near-goal / local subset (bottom 25% physical distance, or <= 80 weighted units)
    local_thresh = min(80.0, float(np.quantile(dp_full, 0.25)))
    local_mask = dp_full <= local_thresh
    rho_local = _safe_rho(dz[local_mask], dp_full[local_mask])

    # Fixed-agent subset (agent moved < 25 px)
    agent_dist = np.linalg.norm(states[i, :2] - states[j, :2], axis=-1)
    fa_mask = agent_dist <= 25.0
    rho_fa = _safe_rho(dz[fa_mask], dp_block[fa_mask])

    return {
        "align_rho": rho_full,
        "align_rho_block": rho_block,
        "align_rho_near_goal": rho_local,
        "align_rho_fixed_agent": rho_fa,
    }


def compute_jaggedness(z_trajs: list[np.ndarray] | np.ndarray, window: int = 9) -> float:
    """Path-length ratio relative to moving-average-smoothed trajectory (MA-9).

    Compares the valid interior region [pad : T - pad] so linear trajectories
    give Jag == 1.000000 without edge-replication shrinkage bias.
    """
    ratios = []
    pad = window // 2
    for z in z_trajs:
        if len(z) < window + 2:
            continue
        csum = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z]), axis=0)
        smooth_valid = (csum[window:] - csum[:-window]) / float(window)
        raw_valid = z[pad : len(z) - pad]
        if len(smooth_valid) != len(raw_valid) or len(raw_valid) < 2:
            continue

        raw_len = float(np.linalg.norm(np.diff(raw_valid, axis=0), axis=-1).sum())
        smooth_len = float(np.linalg.norm(np.diff(smooth_valid, axis=0), axis=-1).sum())
        if smooth_len > 1e-8:
            ratios.append(raw_len / smooth_len)
    if not ratios:
        return 0.0
    return float(np.mean(ratios))


def compute_local_ranking_stats(
    z: np.ndarray,
    states: np.ndarray,
    num_goals: int = 512,
    seed: int = 42,
    env_name: str = "pusht",
) -> tuple[float | None, int]:
    """Fraction of goal comparisons where d* < 1 state is closer in latent L2 than 1 <= d* < 2.

    Returns (accuracy_or_none, num_valid_goals) so unevaluable cases are never conflated with 0.0.
    """
    n = z.shape[0]
    if n < 10:
        return None, 0
    rng = np.random.default_rng(seed)
    goal_idx = rng.choice(n, size=min(num_goals, n), replace=False)
    ang_thr = math.pi / 9.0
    scores = []
    for gi in goal_idx:
        s0 = states[gi]
        if env_name == "tworoom":
            dstar = np.linalg.norm(states[:, :2] - s0[:2], axis=-1) / 16.0
        elif env_name == "reacher":
            dstar = np.max(np.abs(wrap_angle(states[:, :2] - s0[:2])), axis=-1) / 0.05
        elif env_name == "cube":
            dstar = np.linalg.norm(states[:, 5:8] - s0[5:8], axis=-1) / 0.04
        else:
            dp = states[:, :2] - s0[:2]
            db = states[:, 2:4] - s0[2:4]
            pos_ratio = np.sqrt((dp * dp).sum(axis=-1) + (db * db).sum(axis=-1)) / 20.0
            ang_ratio = np.abs(wrap_angle(states[:, 4] - s0[4])) / ang_thr
            dstar = np.maximum(pos_ratio, ang_ratio)
        pos_mask = (dstar < 1.0) & (np.arange(n) != gi)
        neg_mask = (dstar >= 1.0) & (dstar < 2.0)
        if not np.any(pos_mask) or not np.any(neg_mask):
            continue
        dz = np.linalg.norm(z - z[gi], axis=-1)
        dp_pos = dz[pos_mask]
        dp_neg = dz[neg_mask]
        if len(dp_pos) > 32:
            dp_pos = rng.choice(dp_pos, size=32, replace=False)
        if len(dp_neg) > 64:
            dp_neg = rng.choice(dp_neg, size=64, replace=False)
        scores.append(float((dp_pos[:, None] < dp_neg[None, :]).mean()))
    if not scores:
        return None, 0
    return float(np.mean(scores)), int(len(scores))


def compute_local_ranking_accuracy(
    z: np.ndarray,
    states: np.ndarray,
    num_goals: int = 512,
    seed: int = 42,
    env_name: str = "pusht",
) -> float | None:
    """Return local ranking accuracy, or None if no valid goal comparisons exist."""
    acc, _ = compute_local_ranking_stats(z, states, num_goals=num_goals, seed=seed, env_name=env_name)
    return acc


def compute_local_ranking_wall_trap_stats(
    z: np.ndarray,
    states: np.ndarray,
    num_goals: int = 512,
    seed: int = 42,
    wall_x: float = 112.0,
    trap_radius: float = 48.0,
) -> tuple[float | None, int]:
    """TwoRoom wall-trap diagnostic: fraction of comparisons where a true same-room near-goal
    state (||s - s0||_2 < 16) is closer in latent L2 than an opposite-side-of-wall trap state
    ((x < wall_x) != (s0_x < wall_x) and ||s - s0||_2 <= trap_radius).
    """
    n = z.shape[0]
    if n < 10:
        return None, 0
    rng = np.random.default_rng(seed)
    goal_idx = rng.choice(n, size=min(num_goals, n), replace=False)
    scores = []
    for gi in goal_idx:
        s0 = states[gi]
        euclid = np.linalg.norm(states[:, :2] - s0[:2], axis=-1)
        same_room = (states[:, 0] < wall_x) == (s0[0] < wall_x)
        pos_mask = same_room & (euclid < 16.0) & (np.arange(n) != gi)
        neg_trap = (~same_room) & (euclid <= trap_radius)
        if not np.any(pos_mask) or not np.any(neg_trap):
            continue
        dz = np.linalg.norm(z - z[gi], axis=-1)
        dp_pos = dz[pos_mask]
        dp_neg = dz[neg_trap]
        if len(dp_pos) > 32:
            dp_pos = rng.choice(dp_pos, size=32, replace=False)
        if len(dp_neg) > 64:
            dp_neg = rng.choice(dp_neg, size=64, replace=False)
        scores.append(float((dp_pos[:, None] < dp_neg[None, :]).mean()))
    if not scores:
        return None, 0
    return float(np.mean(scores)), int(len(scores))


def compute_local_ranking_b20_stats(
    z: np.ndarray,
    states: np.ndarray,
    num_goals: int = 512,
    seed: int = 42,
    agent_thresh: float = 20.0,
    block_thresh: float = 20.0,
) -> tuple[float | None, int]:
    """Fraction of comparisons where a true near-goal state (d* < 1) is closer in latent L2
    than an agent-near, block-misplaced candidate (agent_err <= agent_thresh, block_err > block_thresh, d* >= 1).

    Returns (accuracy_or_none, num_valid_goals) without division by zero on empty sets.
    """
    n = z.shape[0]
    if n < 10:
        return None, 0
    rng = np.random.default_rng(seed)
    goal_idx = rng.choice(n, size=min(num_goals, n), replace=False)
    ang_thr = math.pi / 9.0
    scores = []
    for gi in goal_idx:
        s0 = states[gi]
        dp = states[:, :2] - s0[:2]
        db = states[:, 2:4] - s0[2:4]
        agent_err = np.linalg.norm(dp, axis=-1)
        block_err = np.linalg.norm(db, axis=-1)
        pos_ratio = np.sqrt((dp * dp).sum(axis=-1) + (db * db).sum(axis=-1)) / 20.0
        ang_ratio = np.abs(wrap_angle(states[:, 4] - s0[4])) / ang_thr
        dstar = np.maximum(pos_ratio, ang_ratio)
        pos_mask = (dstar < 1.0) & (np.arange(n) != gi)
        neg_b20_mask = (agent_err <= agent_thresh) & (block_err > block_thresh) & (dstar >= 1.0)
        if not np.any(pos_mask) or not np.any(neg_b20_mask):
            continue
        dz = np.linalg.norm(z - z[gi], axis=-1)
        dp_pos = dz[pos_mask]
        dp_neg = dz[neg_b20_mask]
        if len(dp_pos) > 32:
            dp_pos = rng.choice(dp_pos, size=32, replace=False)
        if len(dp_neg) > 64:
            dp_neg = rng.choice(dp_neg, size=64, replace=False)
        scores.append(float((dp_pos[:, None] < dp_neg[None, :]).mean()))
    if not scores:
        return None, 0
    return float(np.mean(scores)), int(len(scores))


def compute_local_ranking_cube_trap_stats(
    z: np.ndarray,
    states: np.ndarray,
    num_goals: int = 512,
    seed: int = 42,
    eff_thresh: float = 0.06,
    block_thresh: float = 0.04,
) -> tuple[float | None, int]:
    """OGBench-Cube trap diagnostic (3D analogue of PushT local_rank_b20):
    fraction of comparisons where a true near-goal state (||blk - blk0|| < 0.04 m and
    ||eff - eff0|| < 0.08 m) is closer in flat-L2 latent space than an arm-near,
    cube-misplaced candidate (||eff - eff0|| <= eff_thresh and ||blk - blk0|| > block_thresh).
    """
    n = z.shape[0]
    if n < 10:
        return None, 0
    rng = np.random.default_rng(seed)
    goal_idx = rng.choice(n, size=min(num_goals, n), replace=False)
    scores = []
    for gi in goal_idx:
        s0 = states[gi]
        eff_err = np.linalg.norm(states[:, 0:3] - s0[0:3], axis=-1)
        blk_err = np.linalg.norm(states[:, 5:8] - s0[5:8], axis=-1)
        pos_mask = (blk_err < block_thresh) & (eff_err < 0.08) & (np.arange(n) != gi)
        neg_trap = (eff_err <= eff_thresh) & (blk_err > block_thresh)
        if not np.any(pos_mask) or not np.any(neg_trap):
            continue
        dz = np.linalg.norm(z - z[gi], axis=-1)
        dp_pos = dz[pos_mask]
        dp_neg = dz[neg_trap]
        if len(dp_pos) > 32:
            dp_pos = rng.choice(dp_pos, size=32, replace=False)
        if len(dp_neg) > 64:
            dp_neg = rng.choice(dp_neg, size=64, replace=False)
        scores.append(float((dp_pos[:, None] < dp_neg[None, :]).mean()))
    if not scores:
        return None, 0
    return float(np.mean(scores)), int(len(scores))


def compute_action_response_ratio(
    model,
    z_points: np.ndarray,
    states_points: np.ndarray,
    device,
    eps: float = 1e-3,
    max_states: int = 256,
    env_name: str = "pusht",
) -> dict[str, float | int | None]:
    """Measure median free-motion action-response lag ratio R = <J_0, J_1> / ||J_1||^2.

    True PushT PD free-motion physics ratio is ~1.379; TwoRoom first-order velocity
    kinematics has exact physics_ref = 1.000. Diagnostic ONLY (never used in training).
    Uses strictly free-motion states (no fallback to contact/all states).
    Ratio validity requires ||J_1|| > 1e-8 only (so J_0 = 0, J_1 != 0 properly yields R = 0.0).
    """
    import torch

    if env_name == "tworoom":
        ax, ay = states_points[:, 0], states_points[:, 1]
        free_mask = (ax >= 32.0) & (ax <= 192.0) & (ay >= 32.0) & (ay <= 192.0) & (np.abs(ax - 112.0) >= 24.0)
        physics_ref: float | None = 1.0
    elif env_name == "reacher":
        free_mask = (np.abs(states_points[:, 1]) < 2.2) & (np.linalg.norm(states_points[:, 2:4], axis=-1) < 1.5)
        if int(free_mask.sum()) < 16:
            free_mask = np.abs(states_points[:, 1]) < 2.4
        physics_ref = None
    elif env_name == "cube":
        eb_dist = np.linalg.norm(states_points[:, 0:3] - states_points[:, 5:8], axis=-1)
        free_mask = (eb_dist > 0.10) & (states_points[:, 2] > 0.05)
        physics_ref = 1.0
    else:
        ab_dist = np.linalg.norm(states_points[:, :2] - states_points[:, 2:4], axis=-1)
        ax, ay = states_points[:, 0], states_points[:, 1]
        free_mask = (ab_dist > 180.0) & (ax >= 40.0) & (ax <= 472.0) & (ay >= 40.0) & (ay <= 472.0)
        physics_ref = 1.379
    idx = np.flatnonzero(free_mask)
    if len(idx) > max_states:
        idx = idx[:max_states]

    results: dict[str, float | int | None] = {"num_free_states": int(len(idx)), "physics_ref": physics_ref}
    if len(idx) == 0:
        for label in ("no_hist_k2", "with_hist_k4"):
            results[f"ratio_{label}"] = None
            results[f"cos_{label}"] = None
            results[f"valid_ratio_count_{label}"] = 0
            results[f"valid_cos_count_{label}"] = 0
        return results

    model.eval()
    z0 = torch.from_numpy(z_points[idx].astype(np.float32)).to(device=device)
    n = z0.shape[0]
    act_dim = int(getattr(getattr(model, "cfg", None), "action_dim", 2))

    with torch.no_grad():
        for label, has_prev, horizon, step_a0, step_a1 in (
            ("no_hist_k2", 0.0, 2, 0, 1),
            ("with_hist_k4", 1.0, 4, 2, 3),
        ):
            ratios = []
            cosines = []
            for dim_i in range(act_dim):
                a_base = torch.zeros((n, horizon, act_dim), device=device, dtype=torch.float32)
                a_p0 = a_base.clone()
                a_m0 = a_base.clone()
                a_p0[:, step_a0, dim_i] += eps
                a_m0[:, step_a0, dim_i] -= eps

                a_p1 = a_base.clone()
                a_m1 = a_base.clone()
                a_p1[:, step_a1, dim_i] += eps
                a_m1[:, step_a1, dim_i] -= eps

                zp0, _ = model.rollout_from_latents(z0, z0, a_p0, has_prev_init=has_prev)
                zm0, _ = model.rollout_from_latents(z0, z0, a_m0, has_prev_init=has_prev)
                zp1, _ = model.rollout_from_latents(z0, z0, a_p1, has_prev_init=has_prev)
                zm1, _ = model.rollout_from_latents(z0, z0, a_m1, has_prev_init=has_prev)

                j0 = (zp0[:, -1].float() - zm0[:, -1].float()) / (2.0 * eps)
                j1 = (zp1[:, -1].float() - zm1[:, -1].float()) / (2.0 * eps)
                n1_sq = (j1 * j1).sum(dim=-1)
                n0 = torch.sqrt((j0 * j0).sum(dim=-1))
                n1 = torch.sqrt(n1_sq)
                valid_r = n1 > 1e-8
                if bool(valid_r.any()):
                    dot_r = (j0[valid_r] * j1[valid_r]).sum(dim=-1)
                    ratios.append((dot_r / n1_sq[valid_r]).cpu().numpy())
                valid_c = (n0 > 1e-8) & (n1 > 1e-8)
                if bool(valid_c.any()):
                    dot_c = (j0[valid_c] * j1[valid_c]).sum(dim=-1)
                    cosines.append((dot_c / (n0[valid_c] * n1[valid_c])).cpu().numpy())
            if ratios:
                r_all = np.concatenate(ratios, axis=0)
                results[f"ratio_{label}"] = float(np.median(r_all))
                results[f"valid_ratio_count_{label}"] = int(len(r_all))
            else:
                results[f"ratio_{label}"] = None
                results[f"valid_ratio_count_{label}"] = 0
            if cosines:
                c_all = np.concatenate(cosines, axis=0)
                results[f"cos_{label}"] = float(np.median(c_all))
                results[f"valid_cos_count_{label}"] = int(len(c_all))
            else:
                results[f"cos_{label}"] = None
                results[f"valid_cos_count_{label}"] = 0
    return results


def compute_geometry_metrics(
    z_flat: np.ndarray,
    states_flat: np.ndarray,
    z_trajs: list[np.ndarray] | None = None,
    num_pairs: int = 20000,
    seed: int = 42,
    env_name: str = "pusht",
) -> dict[str, float | int | None]:
    """Compute complete suite of latent geometry diagnostics."""
    out: dict[str, float | int | None] = {}
    out.update(compute_align_rho(z_flat, states_flat, num_pairs=num_pairs, seed=seed, env_name=env_name))
    ranks = compute_effective_ranks(z_flat)
    out.update({f"erank_{k}": v for k, v in ranks.items()})
    lr_acc, lr_n = compute_local_ranking_stats(z_flat, states_flat, num_goals=512, seed=seed, env_name=env_name)
    out["local_rank_acc"] = lr_acc
    out["local_rank_num_goals"] = lr_n
    if env_name == "tworoom":
        wt_acc, wt_n = compute_local_ranking_wall_trap_stats(z_flat, states_flat, num_goals=512, seed=seed)
        out["local_rank_wall_trap"] = wt_acc
        out["local_rank_wall_trap_num_goals"] = wt_n
    elif env_name == "cube":
        b04_acc, b04_n = compute_local_ranking_cube_trap_stats(z_flat, states_flat, num_goals=512, seed=seed)
        out["local_rank_b04"] = b04_acc
        out["local_rank_b04_num_goals"] = b04_n
    elif env_name == "pusht":
        b20_acc, b20_n = compute_local_ranking_b20_stats(z_flat, states_flat, num_goals=512, seed=seed)
        out["local_rank_b20"] = b20_acc
        out["local_rank_b20_num_goals"] = b20_n
    if z_trajs is not None:
        out["jag"] = compute_jaggedness(z_trajs, window=9)
    return out
