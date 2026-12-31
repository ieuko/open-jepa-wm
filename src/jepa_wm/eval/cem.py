"""Strict open-loop flat-L2 CEM planner & swm/PushT-v1 evaluation harness.

Supports both:
  1. Strict isotropic CEM (single scalar sigma shared across all action coordinates
     in every iteration, matching MarcJSchmidt's Dec 9 protocol).
  2. Diagonal CEM (per-coordinate std updated from elites, matching swm 0.1.1 CEMSolver).

Planner invariance:
  - Flat L2 cost across all D=128 latent dimensions: ||z_hat_{t+H} - E(x_goal)||_2^2
  - No intermediate-step costs, no learned metric, no probe weighting, no whitening.
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch

from jepa_wm.data.dataset import PushTSequenceDataset
from jepa_wm.data.prepare_pusht import rgb_to_gray_48
from jepa_wm.eval.geometry import wrap_angle


def check_pusht_success(state: np.ndarray, goal_state: np.ndarray) -> tuple[bool, float, float]:
    """Exact stable-worldmodel 0.1.1 PushT success criterion.

    Success iff:
      sqrt(||dp_agent||^2 + ||dp_block||^2) < 20  AND  |wrap(dtheta)| < pi/9
    """
    dp = np.asarray(state[:2], dtype=np.float64) - np.asarray(goal_state[:2], dtype=np.float64)
    db = np.asarray(state[2:4], dtype=np.float64) - np.asarray(goal_state[2:4], dtype=np.float64)
    pos_err = float(math.sqrt(float((dp * dp).sum() + (db * db).sum())))
    ang_err = float(abs(wrap_angle(np.asarray(state[4] - goal_state[4], dtype=np.float64))))
    success = (pos_err < 20.0) and (ang_err < (math.pi / 9.0))
    return success, pos_err, ang_err


@torch.no_grad()
def plan_cem_flat_l2(
    model: torch.nn.Module,
    z_curr: torch.Tensor,
    z_prev: torch.Tensor,
    z_goal: torch.Tensor,
    a_prev: torch.Tensor | None = None,
    has_prev: float = 0.0,
    horizon: int = 25,
    action_dim: int = 2,
    num_samples: int = 300,
    topk: int = 30,
    n_iters: int = 30,
    var_scale: float = 1.0,
    isotropic: bool = True,
    action_min: torch.Tensor | None = None,
    action_max: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, float]:
    """Run flat-L2 CEM planning for a single state/goal pair.

    Args:
        z_curr, z_prev, z_goal: (D,) tensors on device.
        a_prev: optional (action_dim,) normalized previous action.
        has_prev: 1.0 if z_prev is distinct history frame else 0.0.
    Returns:
        best_actions: (horizon, action_dim) normalized action plan (final elite mean).
        best_cost: scalar float final cost of the mean plan.
    """
    device = z_curr.device
    dtype = z_curr.dtype
    d = z_curr.shape[0]
    flat_dim = horizon * action_dim

    mu = torch.zeros((horizon, action_dim), device=device, dtype=dtype)
    if isotropic:
        sigma_scalar = float(var_scale)
    else:
        sigma_diag = torch.full((horizon, action_dim), float(var_scale), device=device, dtype=dtype)

    zc_rep = z_curr.unsqueeze(0).expand(num_samples, d)
    zp_rep = z_prev.unsqueeze(0).expand(num_samples, d)
    zg_rep = z_goal.unsqueeze(0)  # (1, D)
    ap_rep = None if a_prev is None else a_prev.unsqueeze(0).expand(num_samples, action_dim)

    for _ in range(n_iters):
        eps = torch.randn(
            (num_samples, horizon, action_dim), device=device, dtype=dtype, generator=generator
        )
        if isotropic:
            cand = mu.unsqueeze(0) + sigma_scalar * eps
        else:
            cand = mu.unsqueeze(0) + sigma_diag.unsqueeze(0) * eps

        if action_min is not None and action_max is not None:
            cand = torch.maximum(torch.minimum(cand, action_max), action_min)

        preds, _ = model.rollout_from_latents(
            z_curr=zc_rep,
            z_prev=zp_rep,
            actions=cand,
            a_prev_init=ap_rep,
            has_prev_init=has_prev,
        )
        # Flat L2 cost on terminal predicted step ONLY
        z_final = preds[:, -1]  # (S, D)
        costs = (z_final - zg_rep).pow(2).sum(dim=-1)  # (S,)

        elite_idx = torch.topk(costs, k=topk, largest=False).indices
        elites = cand[elite_idx]  # (K, H, A)

        mu = elites.mean(dim=0)
        diff = elites - mu.unsqueeze(0)
        if isotropic:
            var = diff.pow(2).sum() / float(topk * flat_dim)
            sigma_scalar = float(torch.sqrt(var.clamp(min=1e-6)).item())
        else:
            var = diff.pow(2).mean(dim=0).clamp(min=1e-6)
            sigma_diag = torch.sqrt(var)

    # Evaluate final mean plan
    best_preds, _ = model.rollout_from_latents(
        z_curr=z_curr.unsqueeze(0),
        z_prev=z_prev.unsqueeze(0),
        actions=mu.unsqueeze(0),
        a_prev_init=None if a_prev is None else a_prev.unsqueeze(0),
        has_prev_init=has_prev,
    )
    best_cost = float((best_preds[0, -1] - z_goal).pow(2).sum().item())
    return mu, best_cost


def demo_cluster_bootstrap_ci(
    task_records: list[dict],
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float] | None:
    """Compute demo-group cluster bootstrap 95% CI for success_final_rate."""
    groups: dict[int, list[float]] = {}
    for r in task_records:
        gid = r.get("demo_group_id")
        if gid is None or int(gid) < 0:
            return None
        groups.setdefault(int(gid), []).append(1.0 if r["success_final"] else 0.0)
    if len(groups) < 2:
        return None
    keys = sorted(groups.keys())
    g_sum = np.array([sum(groups[k]) for k in keys], dtype=np.float64)
    g_cnt = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    rates = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def sample_eval_tasks(
    dataset: PushTSequenceDataset,
    num_tasks: int = 50,
    goal_offset: int = 25,
    seed: int = 42,
) -> list[tuple[int, int, int]]:
    """Sample deterministic contiguous (local_ep_idx, start_step, goal_step) tasks."""
    valid = []
    has_steps = hasattr(dataset, "step_idx") and hasattr(dataset, "ep_slices")
    for local_ep, st_arr in enumerate(dataset.ep_states):
        max_start = len(st_arr) - goal_offset - 1
        if max_start < 0:
            continue
        if has_steps:
            ep_s, ep_e = dataset.ep_slices[local_ep]
            steps = dataset.step_idx[ep_s:ep_e]
            for s in range(max_start + 1):
                seg = steps[s : s + goal_offset + 1]
                if len(seg) == goal_offset + 1 and bool(np.all(seg[1:] == seg[:-1] + 1)):
                    valid.append((local_ep, s, s + goal_offset))
        else:
            for s in range(max_start + 1):
                valid.append((local_ep, s, s + goal_offset))
    if len(valid) < num_tasks:
        raise ValueError(f"Requested {num_tasks} eval tasks, only {len(valid)} valid starts available.")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(valid), size=num_tasks, replace=False))
    return [valid[int(i)] for i in idx]


def _run_cem_task_subset(
    model: torch.nn.Module,
    task_items: list[dict],
    action_mean: np.ndarray,
    action_std: np.ndarray,
    device: torch.device,
    goal_offset: int,
    eval_budget: int,
    horizon: int,
    replan_every: int,
    num_samples: int,
    topk: int,
    n_iters: int,
    var_scale: float,
    isotropic: bool,
    t_seed: int,
    c_seed: int,
    independent_task_rng: bool,
    goal_source: str,
    img_size: int,
    distractor_cfg=None,
) -> list[dict]:
    """Run CEM evaluation on an explicit list of task specs (preserving global task_i)."""
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    from jepa_wm.data.distractors import MovingShapesDistractor

    model.eval()
    env = gym.make("swm/PushT-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
    unwrapped = env.unwrapped
    goal_env = (
        gym.make("swm/PushT-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
        if goal_source == "env_separate"
        else None
    )

    act_mean = torch.from_numpy(action_mean).to(device=device, dtype=torch.float32)
    act_std = torch.from_numpy(action_std).to(device=device, dtype=torch.float32)
    act_low_np = np.asarray(env.action_space.low, dtype=np.float32)
    act_high_np = np.asarray(env.action_space.high, dtype=np.float32)
    act_min_norm = (torch.from_numpy(act_low_np).to(device) - act_mean) / act_std
    act_max_norm = (torch.from_numpy(act_high_np).to(device) - act_mean) / act_std

    shared_gen = torch.Generator(device=device)
    shared_gen.manual_seed(c_seed)

    def _make_gen(task_i: int, replan_i: int) -> torch.Generator:
        if not independent_task_rng:
            return shared_gen
        g = torch.Generator(device=device)
        g.manual_seed(c_seed * 100003 + task_i * 101 + replan_i)
        return g

    def _make_obs_gen(task_i: int, obs_key: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed((t_seed + 17) * 1000003 + task_i * 997 + (obs_key + 1) * 31)
        return g

    def _read_env_state(target_env) -> np.ndarray | None:
        uw = target_env.unwrapped
        if hasattr(uw, "agent") and hasattr(uw, "block"):
            try:
                ap = uw.agent.position
                bp = uw.block.position
                ba = uw.block.angle
                return np.array([ap.x, ap.y, bp.x, bp.y, ba], dtype=np.float64)
            except Exception:
                return None
        return None

    def _gray_to_tensor(x: torch.Tensor, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        if distractor_cfg is not None and distractor_cfg.mode != "none":
            if distractor_cfg.mode in ("moving_shapes", "both") and dist_params is not None:
                ms = MovingShapesDistractor(
                    num_shapes=distractor_cfg.num_shapes,
                    intensity=distractor_cfg.shape_intensity,
                    min_size=distractor_cfg.shape_min_size,
                    max_size=distractor_cfg.shape_max_size,
                    img_size=img_size,
                )
                x = ms.render_sequence(x, params=dist_params, t_offset=t_idx)
            if distractor_cfg.mode in ("gaussian", "both"):
                noise = torch.randn(x.shape, device=device, generator=gen_arg or shared_gen) * distractor_cfg.gaussian_std
                x = (x + noise).clamp(0.0, 1.0)
        return x.squeeze(1)

    def _obs_to_tensor(rgb_img: np.ndarray, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        g48 = rgb_to_gray_48(rgb_img[None], size=img_size)[0]
        x = torch.from_numpy(g48).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
        return _gray_to_tensor(x, t_idx=t_idx, dist_params=dist_params, gen_arg=gen_arg)

    records: list[dict] = []
    for item in task_items:
        task_i = int(item["task_i"])
        start_step = int(item["start_step"])
        goal_step = int(item["goal_step"])
        ep_id = int(item["ep_id"])
        demo_gid = int(item["demo_group_id"])
        init_state = np.asarray(item["init_state"], dtype=np.float64)
        goal_state = np.asarray(item["goal_state"], dtype=np.float64)
        goal_pixel = item.get("goal_pixel", None)

        env.reset(seed=int(t_seed + task_i))
        is_oof = bool(
            min(init_state[0], init_state[1]) < 0
            or max(init_state[0], init_state[1]) > 512
            or min(goal_state[0], goal_state[1]) < 0
            or max(goal_state[0], goal_state[1]) > 512
        )

        task_dist_params_gen = _make_obs_gen(task_i, -1)
        dist_params = None
        if distractor_cfg is not None and distractor_cfg.mode in ("moving_shapes", "both"):
            ms = MovingShapesDistractor(
                num_shapes=distractor_cfg.num_shapes,
                intensity=distractor_cfg.shape_intensity,
                min_size=distractor_cfg.shape_min_size,
                max_size=distractor_cfg.shape_max_size,
                img_size=img_size,
            )
            dist_params = ms.sample_params(1, device=device, generator=task_dist_params_gen)

        goal_drift = 0.0
        goal_obs_gen = _make_obs_gen(task_i, 10000)
        if goal_source == "env_legacy":
            unwrapped._set_goal_state(goal_state)
            unwrapped._set_state(goal_state)
            st_after_g = _read_env_state(env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g[:4] - goal_state[:4]))
            goal_rgb = env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        elif goal_source == "env_separate":
            assert goal_env is not None
            goal_env.reset(seed=int(t_seed + task_i))
            goal_env.unwrapped._set_goal_state(goal_state)
            goal_env.unwrapped._set_state(goal_state)
            st_after_g = _read_env_state(goal_env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g[:4] - goal_state[:4]))
            goal_rgb = goal_env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        else:
            xg = torch.from_numpy(goal_pixel).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
            goal_tensor = _gray_to_tensor(xg, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)

        z_goal = model.encode(goal_tensor)[0]

        if goal_source == "env_separate":
            env.reset(seed=int(t_seed + task_i))
        unwrapped._set_goal_state(goal_state)
        unwrapped._set_state(init_state)
        st_after_i = _read_env_state(env)
        init_drift = float(np.linalg.norm(st_after_i[:4] - init_state[:4])) if st_after_i is not None else 0.0

        curr_rgb = env.render()
        z_curr = model.encode(_obs_to_tensor(curr_rgb, t_idx=0, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, 0)))[0]
        z_prev = z_curr
        a_prev_norm = None
        has_prev = 0.0

        ever_ok = False
        final_ok = False
        final_pos = float("inf")
        final_ag = float("inf")
        final_bk = float("inf")
        final_ang = float("inf")
        first_success_step = -1
        total_clip_count = 0
        total_act_dims = 0
        exec_oof = False
        plan1_pred_cost = float("nan")
        plan1_real_cost = float("nan")
        plan1_pred_vs_enc = float("nan")
        plan1_pred_vs_enc_z25 = float("nan")

        step_t = 0
        replan_i = 0
        while step_t < eval_budget:
            rem = eval_budget - step_t
            plan_h = min(horizon, rem)
            plan_gen = _make_gen(task_i, replan_i)
            plan_norm, plan_cost = plan_cem_flat_l2(
                model=model,
                z_curr=z_curr,
                z_prev=z_prev,
                z_goal=z_goal,
                a_prev=a_prev_norm,
                has_prev=has_prev,
                horizon=plan_h,
                action_dim=len(act_low_np),
                num_samples=num_samples,
                topk=topk,
                n_iters=n_iters,
                var_scale=var_scale,
                isotropic=isotropic,
                action_min=act_min_norm,
                action_max=act_max_norm,
                generator=plan_gen,
            )
            if replan_i == 0:
                plan1_pred_cost = float(plan_cost)
                p1_roll, _ = model.rollout_from_latents(
                    z_curr=z_curr.unsqueeze(0),
                    z_prev=z_prev.unsqueeze(0),
                    actions=plan_norm.unsqueeze(0),
                    a_prev_init=None if a_prev_norm is None else a_prev_norm.unsqueeze(0),
                    has_prev_init=has_prev,
                )
            else:
                p1_roll = None

            exec_steps = min(replan_every, rem, plan_h)
            prev_step_z = z_curr
            prev_boundary_z = None
            for k in range(exec_steps):
                a_norm_k = plan_norm[k]
                a_env_raw = (a_norm_k * act_std + act_mean).cpu().numpy()
                clipped = (a_env_raw < act_low_np) | (a_env_raw > act_high_np)
                total_clip_count += int(clipped.sum())
                total_act_dims += int(a_env_raw.size)
                a_env = np.clip(a_env_raw, act_low_np, act_high_np)
                obs, _, terminated, truncated, info = env.step(a_env)
                step_t += 1

                if isinstance(obs, dict) and "state" in obs:
                    curr_state = np.asarray(obs["state"], dtype=np.float64)
                elif "state" in info:
                    curr_state = np.asarray(info["state"], dtype=np.float64)
                else:
                    raise KeyError("Neither obs['state'] nor info['state'] returned by PushT env")
                if min(curr_state[0], curr_state[1]) < 0 or max(curr_state[0], curr_state[1]) > 512:
                    exec_oof = True
                ok, pe, ae = check_pusht_success(curr_state, goal_state)
                ag_e = float(np.linalg.norm(curr_state[:2] - goal_state[:2]))
                bk_e = float(np.linalg.norm(curr_state[2:4] - goal_state[2:4]))
                if ok and first_success_step < 0:
                    first_success_step = int(step_t)
                    ever_ok = True
                final_ok, final_pos, final_ang = ok, pe, ae
                final_ag, final_bk = ag_e, bk_e

                done_now = bool(terminated or truncated)
                need_real_end = replan_i == 0 and p1_roll is not None and (k == exec_steps - 1 or done_now)
                need_next_curr = (step_t < eval_budget) and not done_now and (k == exec_steps - 1)
                need_prev_boundary = (step_t < eval_budget) and not done_now and (exec_steps >= 2) and (k == exec_steps - 2)

                step_z = None
                if need_real_end or need_next_curr or need_prev_boundary:
                    obs_rgb = env.render()
                    obs_t = _obs_to_tensor(obs_rgb, t_idx=step_t, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, step_t))
                    step_z = model.encode(obs_t)[0]

                if need_real_end and p1_roll is not None and step_z is not None:
                    z_pred_exec = p1_roll[0, k]
                    plan1_real_cost = float((step_z - z_goal).pow(2).sum().item())
                    plan1_pred_vs_enc = float((z_pred_exec - step_z).norm().item())
                    if not (math.isfinite(plan1_real_cost) and math.isfinite(plan1_pred_vs_enc)):
                        raise ValueError(
                            f"Non-finite latent prediction metrics at task {task_i} step {step_t}: "
                            f"real_cost={plan1_real_cost}, pred_vs_enc={plan1_pred_vs_enc}"
                        )
                    if step_t == 25 and k == 24:
                        plan1_pred_vs_enc_z25 = plan1_pred_vs_enc

                if need_prev_boundary and step_z is not None:
                    prev_boundary_z = step_z

                if need_next_curr and step_z is not None:
                    if exec_steps == 1:
                        z_prev = prev_step_z
                        has_prev = 1.0
                    elif prev_boundary_z is not None:
                        z_prev = prev_boundary_z
                        has_prev = 1.0
                    else:
                        z_prev = step_z
                        has_prev = 0.0
                    z_curr = step_z
                    a_prev_norm = a_norm_k
                if done_now:
                    break
            replan_i += 1
            if terminated or truncated:
                break

        records.append(
            {
                "task_i": task_i,
                "ep_id": ep_id,
                "demo_group_id": demo_gid,
                "start_step": start_step,
                "goal_step": goal_step,
                "success_final": bool(final_ok),
                "success_ever": bool(ever_ok),
                "first_success_step": int(first_success_step),
                "actual_executed_steps": int(step_t),
                "pos_err": round(final_pos, 3),
                "agent_pos_err": round(final_ag, 3),
                "block_pos_err": round(final_bk, 3),
                "ang_err_deg": round(final_ang * (180.0 / math.pi), 3),
                "predicted_terminal_cost": round(plan1_pred_cost, 5) if np.isfinite(plan1_pred_cost) else None,
                "real_terminal_latent_cost": round(plan1_real_cost, 5) if np.isfinite(plan1_real_cost) else None,
                "pred_vs_enc_exec_l2": round(plan1_pred_vs_enc, 5) if np.isfinite(plan1_pred_vs_enc) else None,
                "pred_vs_enc_z25_l2": round(plan1_pred_vs_enc_z25, 5) if np.isfinite(plan1_pred_vs_enc_z25) else None,
                "action_clip_frac": round(total_clip_count / float(max(total_act_dims, 1)), 4),
                "agent_out_of_frame": is_oof,
                "exec_out_of_frame": exec_oof,
                "goal_state_drift": round(goal_drift, 4),
                "init_state_drift": round(init_drift, 4),
                "_raw_pos_err": float(final_pos),
                "_raw_ag_err": float(final_ag),
                "_raw_bk_err": float(final_bk),
                "_raw_ang_rad": float(final_ang),
                "_raw_goal_drift": float(goal_drift),
                "_raw_init_drift": float(init_drift),
                "_raw_pve_exec": float(plan1_pred_vs_enc) if np.isfinite(plan1_pred_vs_enc) else None,
                "_raw_pve_z25": float(plan1_pred_vs_enc_z25) if np.isfinite(plan1_pred_vs_enc_z25) else None,
            }
        )

    env.close()
    if goal_env is not None:
        goal_env.close()
    return records


def _cem_worker_entry(payload: dict) -> list[dict]:
    """Spawned worker entrypoint for parallel task-sharded CEM evaluation."""
    from dataclasses import asdict
    from jepa_wm.config import DistractorConfig, ModelConfig
    from jepa_wm.models.world_model import JEPAWorldModel

    device = torch.device(payload["device_str"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
    mcfg = ModelConfig(**payload["model_cfg_dict"])
    model = JEPAWorldModel(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    dcfg_dict = payload["distractor_cfg_dict"]
    dcfg = DistractorConfig(**dcfg_dict) if dcfg_dict is not None else None
    with torch.no_grad():
        return _run_cem_task_subset(
            model=model,
            task_items=payload["task_items"],
            action_mean=payload["action_mean"],
            action_std=payload["action_std"],
            device=device,
            goal_offset=payload["goal_offset"],
            eval_budget=payload["eval_budget"],
            horizon=payload["horizon"],
            replan_every=payload["replan_every"],
            num_samples=payload["num_samples"],
            topk=payload["topk"],
            n_iters=payload["n_iters"],
            var_scale=payload["var_scale"],
            isotropic=payload["isotropic"],
            t_seed=payload["t_seed"],
            c_seed=payload["c_seed"],
            independent_task_rng=True,
            goal_source=payload["goal_source"],
            img_size=payload["img_size"],
            distractor_cfg=dcfg,
        )


@torch.no_grad()
def evaluate_cem_pusht(
    model: torch.nn.Module,
    dataset: PushTSequenceDataset,
    device: torch.device,
    num_tasks: int = 50,
    goal_offset: int = 25,
    eval_budget: int = 50,
    horizon: int = 25,
    replan_every: int = 25,
    num_samples: int = 300,
    topk: int = 30,
    n_iters: int = 30,
    var_scale: float = 1.0,
    isotropic: bool = True,
    seed: int = 42,
    task_seed: int | None = None,
    cem_seed: int | None = None,
    independent_task_rng: bool = True,
    goal_source: str = "env_legacy",
    img_size: int = 48,
    distractor_cfg=None,
    num_workers: int = 1,
) -> dict:
    """Evaluate closed-budget open-loop flat-L2 CEM on swm/PushT-v1 tasks.

    Args:
        task_seed: RNG seed for sampling (ep, start, goal) tasks (defaults to `seed`).
        cem_seed: RNG seed for CEM sampling noise (defaults to `seed`).
        independent_task_rng: if True, seed each (task_i, replan_idx) independently so
            early termination on task i never shifts RNG draws on task i+1.
        goal_source:
            - "env_legacy": single env renders goal then resets to start (historical baseline).
            - "env_separate": dedicated goal_env renders goal without mutating main env.
            - "dataset": uses dataset.ep_pixels[local_ep][goal_step] directly as goal image.
    """
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    from jepa_wm.data.distractors import MovingShapesDistractor

    if goal_source not in ("env_legacy", "env_separate", "dataset"):
        raise ValueError(f"Unknown goal_source: {goal_source}")

    t_seed = seed if task_seed is None else int(task_seed)
    c_seed = seed if cem_seed is None else int(cem_seed)

    model.eval()
    tasks = sample_eval_tasks(dataset, num_tasks=num_tasks, goal_offset=goal_offset, seed=t_seed)

    if int(num_workers) > 1:
        if not independent_task_rng:
            raise ValueError("Parallel CEM evaluation (num_workers > 1) requires independent_task_rng=True.")
        import multiprocessing as mp
        from dataclasses import asdict

        t0 = time.time()
        all_items: list[dict] = []
        for task_i, (local_ep, start_step, goal_step) in enumerate(tasks):
            demo_gid = -1
            if getattr(dataset, "group_ids", None) is not None and dataset.group_ids is not None:
                ep_s, _ = dataset.ep_slices[local_ep]
                demo_gid = int(dataset.group_ids[ep_s])
            item = {
                "task_i": int(task_i),
                "ep_id": int(dataset.ep_ids[local_ep]),
                "demo_group_id": demo_gid,
                "start_step": int(start_step),
                "goal_step": int(goal_step),
                "init_state": dataset.ep_states[local_ep][start_step].astype(np.float64),
                "goal_state": dataset.ep_states[local_ep][goal_step].astype(np.float64),
            }
            if goal_source == "dataset":
                item["goal_pixel"] = dataset.ep_pixels[local_ep][goal_step].copy()
            all_items.append(item)

        n_w = min(int(num_workers), len(all_items))
        shards = [all_items[w::n_w] for w in range(n_w)]
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        mcfg_dict = asdict(model.cfg)
        dcfg_dict = asdict(distractor_cfg) if distractor_cfg is not None else None
        payloads = [
            {
                "task_items": shard,
                "model_cfg_dict": mcfg_dict,
                "model_state_dict": cpu_sd,
                "action_mean": dataset.action_mean.copy(),
                "action_std": dataset.action_std.copy(),
                "device_str": str(device),
                "goal_offset": goal_offset,
                "eval_budget": eval_budget,
                "horizon": horizon,
                "replan_every": replan_every,
                "num_samples": num_samples,
                "topk": topk,
                "n_iters": n_iters,
                "var_scale": var_scale,
                "isotropic": isotropic,
                "t_seed": t_seed,
                "c_seed": c_seed,
                "goal_source": goal_source,
                "img_size": img_size,
                "distractor_cfg_dict": dcfg_dict,
            }
            for shard in shards
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            shard_results = pool.map(_cem_worker_entry, payloads)
        merged = [r for sr in shard_results for r in sr]
        merged.sort(key=lambda r: int(r["task_i"]))

        successes_final = sum(int(r["success_final"]) for r in merged)
        successes_ever = sum(int(r["success_ever"]) for r in merged)
        pos_errs = [r["_raw_pos_err"] for r in merged]
        ag_errs = [r["_raw_ag_err"] for r in merged]
        bk_errs = [r["_raw_bk_err"] for r in merged]
        ang_errs = [r["_raw_ang_rad"] * (180.0 / math.pi) for r in merged]
        goal_drifts = [r["_raw_goal_drift"] for r in merged]
        init_drifts = [r["_raw_init_drift"] for r in merged]
        pred_enc_exec_l2s = [r["_raw_pve_exec"] for r in merged if r["_raw_pve_exec"] is not None]
        pred_enc_z25_l2s = [r["_raw_pve_z25"] for r in merged if r["_raw_pve_z25"] is not None]
        oof_count = sum(int(r["agent_out_of_frame"]) for r in merged)
        exec_oof_count = sum(int(r["exec_out_of_frame"]) for r in merged)
        fail_pos_only = 0
        fail_ang_only = 0
        fail_both = 0
        fail_agent_only_gt14 = 0
        fail_block_only_gt14 = 0
        for r in merged:
            if not r["success_final"]:
                pos_bad = r["_raw_pos_err"] >= 20.0
                ang_bad = r["_raw_ang_rad"] >= (math.pi / 9.0)
                if pos_bad and ang_bad:
                    fail_both += 1
                elif pos_bad:
                    fail_pos_only += 1
                elif ang_bad:
                    fail_ang_only += 1
                if r["_raw_ag_err"] > 14.142 and r["_raw_bk_err"] <= 14.142:
                    fail_agent_only_gt14 += 1
                elif r["_raw_bk_err"] > 14.142 and r["_raw_ag_err"] <= 14.142:
                    fail_block_only_gt14 += 1
        task_records = [{k: v for k, v in r.items() if not k.startswith("_raw_")} for r in merged]
        elapsed = time.time() - t0
        cluster_ci = demo_cluster_bootstrap_ci(task_records, n_boot=2000, seed=t_seed)
        return {
            "num_tasks": num_tasks,
            "task_seed": t_seed,
            "cem_seed": c_seed,
            "independent_task_rng": independent_task_rng,
            "goal_source": goal_source,
            "isotropic": isotropic,
            "horizon": horizon,
            "replan_every": replan_every,
            "eval_budget": eval_budget,
            "num_samples": num_samples,
            "topk": topk,
            "n_iters": n_iters,
            "success_final_count": successes_final,
            "success_final_rate": successes_final / float(num_tasks),
            "success_ever_count": successes_ever,
            "success_ever_rate": successes_ever / float(num_tasks),
            "cluster_bootstrap_95ci": cluster_ci,
            "mean_pos_err": float(np.mean(pos_errs)),
            "median_pos_err": float(np.median(pos_errs)),
            "mean_agent_pos_err": float(np.mean(ag_errs)),
            "median_agent_pos_err": float(np.median(ag_errs)),
            "mean_block_pos_err": float(np.mean(bk_errs)),
            "median_block_pos_err": float(np.median(bk_errs)),
            "mean_ang_err_deg": float(np.mean(ang_errs)),
            "median_ang_err_deg": float(np.median(ang_errs)),
            "fail_pos_only": fail_pos_only,
            "fail_ang_only": fail_ang_only,
            "fail_both": fail_both,
            "fail_agent_only_gt14": fail_agent_only_gt14,
            "fail_block_only_gt14": fail_block_only_gt14,
            "out_of_frame_count": oof_count,
            "exec_out_of_frame_count": exec_oof_count,
            "mean_goal_drift": float(np.mean(goal_drifts)),
            "mean_init_drift": float(np.mean(init_drifts)),
            "mean_pred_vs_enc_exec_l2": float(np.mean(pred_enc_exec_l2s)) if pred_enc_exec_l2s else None,
            "mean_pred_vs_enc_z25_l2": float(np.mean(pred_enc_z25_l2s)) if pred_enc_z25_l2s else None,
            "elapsed_sec": round(elapsed, 2),
            "tasks": task_records,
        }

    env = gym.make("swm/PushT-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
    unwrapped = env.unwrapped
    goal_env = (
        gym.make("swm/PushT-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
        if goal_source == "env_separate"
        else None
    )

    act_mean = torch.from_numpy(dataset.action_mean).to(device=device, dtype=torch.float32)
    act_std = torch.from_numpy(dataset.action_std).to(device=device, dtype=torch.float32)
    act_low_np = np.asarray(env.action_space.low, dtype=np.float32)
    act_high_np = np.asarray(env.action_space.high, dtype=np.float32)
    act_min_norm = (torch.from_numpy(act_low_np).to(device) - act_mean) / act_std
    act_max_norm = (torch.from_numpy(act_high_np).to(device) - act_mean) / act_std

    shared_gen = torch.Generator(device=device)
    shared_gen.manual_seed(c_seed)

    def _make_gen(task_i: int, replan_i: int) -> torch.Generator:
        if not independent_task_rng:
            return shared_gen
        g = torch.Generator(device=device)
        g.manual_seed(c_seed * 100003 + task_i * 101 + replan_i)
        return g

    def _make_obs_gen(task_i: int, obs_key: int) -> torch.Generator:
        """Observation/distractor RNG strictly independent of cem_seed."""
        g = torch.Generator(device=device)
        g.manual_seed((t_seed + 17) * 1000003 + task_i * 997 + (obs_key + 1) * 31)
        return g

    def _read_env_state(target_env) -> np.ndarray | None:
        uw = target_env.unwrapped
        if hasattr(uw, "agent") and hasattr(uw, "block"):
            try:
                ap = uw.agent.position
                bp = uw.block.position
                ba = uw.block.angle
                return np.array([ap.x, ap.y, bp.x, bp.y, ba], dtype=np.float64)
            except Exception:
                return None
        return None

    successes_final = 0
    successes_ever = 0
    pos_errs = []
    ang_errs = []
    ag_errs = []
    bk_errs = []
    goal_drifts = []
    init_drifts = []
    pred_enc_z25_l2s = []
    pred_enc_exec_l2s = []
    oof_count = 0
    exec_oof_count = 0
    fail_pos_only = 0
    fail_ang_only = 0
    fail_both = 0
    fail_agent_only_gt14 = 0
    fail_block_only_gt14 = 0
    task_records = []
    t0 = time.time()

    def _obs_to_tensor(rgb_img: np.ndarray, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        g48 = rgb_to_gray_48(rgb_img[None], size=img_size)[0]
        x = torch.from_numpy(g48).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
        return _gray_to_tensor(x, t_idx=t_idx, dist_params=dist_params, gen_arg=gen_arg)

    def _gray_to_tensor(x: torch.Tensor, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        if distractor_cfg is not None and distractor_cfg.mode != "none":
            if distractor_cfg.mode in ("moving_shapes", "both") and dist_params is not None:
                ms = MovingShapesDistractor(
                    num_shapes=distractor_cfg.num_shapes,
                    intensity=distractor_cfg.shape_intensity,
                    min_size=distractor_cfg.shape_min_size,
                    max_size=distractor_cfg.shape_max_size,
                    img_size=img_size,
                )
                x = ms.render_sequence(x, params=dist_params, t_offset=t_idx)
            if distractor_cfg.mode in ("gaussian", "both"):
                noise = torch.randn(x.shape, device=device, generator=gen_arg or shared_gen) * distractor_cfg.gaussian_std
                x = (x + noise).clamp(0.0, 1.0)
        return x.squeeze(1)  # (1, 1, H, W)

    for task_i, (local_ep, start_step, goal_step) in enumerate(tasks):
        env.reset(seed=int(t_seed + task_i))
        init_state = dataset.ep_states[local_ep][start_step].astype(np.float64)
        goal_state = dataset.ep_states[local_ep][goal_step].astype(np.float64)
        is_oof = bool(min(init_state[0], init_state[1]) < 0 or max(init_state[0], init_state[1]) > 512 or min(goal_state[0], goal_state[1]) < 0 or max(goal_state[0], goal_state[1]) > 512)
        if is_oof:
            oof_count += 1

        demo_gid = -1
        if getattr(dataset, "group_ids", None) is not None and dataset.group_ids is not None:
            ep_s, _ = dataset.ep_slices[local_ep]
            demo_gid = int(dataset.group_ids[ep_s])

        task_dist_params_gen = _make_obs_gen(task_i, -1)
        dist_params = None
        if distractor_cfg is not None and distractor_cfg.mode in ("moving_shapes", "both"):
            ms = MovingShapesDistractor(
                num_shapes=distractor_cfg.num_shapes,
                intensity=distractor_cfg.shape_intensity,
                min_size=distractor_cfg.shape_min_size,
                max_size=distractor_cfg.shape_max_size,
                img_size=img_size,
            )
            dist_params = ms.sample_params(1, device=device, generator=task_dist_params_gen)

        goal_drift = 0.0
        goal_obs_gen = _make_obs_gen(task_i, 10000)
        if goal_source == "env_legacy":
            unwrapped._set_goal_state(goal_state)
            unwrapped._set_state(goal_state)
            st_after_g = _read_env_state(env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g[:4] - goal_state[:4]))
            goal_rgb = env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        elif goal_source == "env_separate":
            assert goal_env is not None
            goal_env.reset(seed=int(t_seed + task_i))
            goal_env.unwrapped._set_goal_state(goal_state)
            goal_env.unwrapped._set_state(goal_state)
            st_after_g = _read_env_state(goal_env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g[:4] - goal_state[:4]))
            goal_rgb = goal_env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        else:
            px_g = dataset.ep_pixels[local_ep][goal_step]
            xg = torch.from_numpy(px_g).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
            goal_tensor = _gray_to_tensor(xg, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)

        z_goal = model.encode(goal_tensor)[0]
        goal_drifts.append(goal_drift)

        # Reset environment to start state with matching goal_state
        if goal_source == "env_separate":
            env.reset(seed=int(t_seed + task_i))
        unwrapped._set_goal_state(goal_state)
        unwrapped._set_state(init_state)
        st_after_i = _read_env_state(env)
        init_drift = float(np.linalg.norm(st_after_i[:4] - init_state[:4])) if st_after_i is not None else 0.0
        init_drifts.append(init_drift)

        curr_rgb = env.render()
        z_curr = model.encode(_obs_to_tensor(curr_rgb, t_idx=0, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, 0)))[0]
        z_prev = z_curr
        a_prev_norm = None
        has_prev = 0.0

        ever_ok = False
        final_ok = False
        final_pos = float("inf")
        final_ag = float("inf")
        final_bk = float("inf")
        final_ang = float("inf")
        first_success_step = -1
        total_clip_count = 0
        total_act_dims = 0
        exec_oof = False
        plan1_pred_cost = float("nan")
        plan1_real_cost = float("nan")
        plan1_pred_vs_enc = float("nan")
        plan1_pred_vs_enc_z25 = float("nan")

        step_t = 0
        replan_i = 0
        while step_t < eval_budget:
            rem = eval_budget - step_t
            plan_h = min(horizon, rem)
            plan_gen = _make_gen(task_i, replan_i)
            plan_norm, plan_cost = plan_cem_flat_l2(
                model=model,
                z_curr=z_curr,
                z_prev=z_prev,
                z_goal=z_goal,
                a_prev=a_prev_norm,
                has_prev=has_prev,
                horizon=plan_h,
                action_dim=len(act_low_np),
                num_samples=num_samples,
                topk=topk,
                n_iters=n_iters,
                var_scale=var_scale,
                isotropic=isotropic,
                action_min=act_min_norm,
                action_max=act_max_norm,
                generator=plan_gen,
            )
            if replan_i == 0:
                plan1_pred_cost = float(plan_cost)
                p1_roll, _ = model.rollout_from_latents(
                    z_curr=z_curr.unsqueeze(0),
                    z_prev=z_prev.unsqueeze(0),
                    actions=plan_norm.unsqueeze(0),
                    a_prev_init=None if a_prev_norm is None else a_prev_norm.unsqueeze(0),
                    has_prev_init=has_prev,
                )
            else:
                p1_roll = None

            exec_steps = min(replan_every, rem, plan_h)
            prev_step_z = z_curr
            prev_boundary_z = None
            for k in range(exec_steps):
                a_norm_k = plan_norm[k]
                a_env_raw = (a_norm_k * act_std + act_mean).cpu().numpy()
                clipped = (a_env_raw < act_low_np) | (a_env_raw > act_high_np)
                total_clip_count += int(clipped.sum())
                total_act_dims += int(a_env_raw.size)
                a_env = np.clip(a_env_raw, act_low_np, act_high_np)
                obs, _, terminated, truncated, info = env.step(a_env)
                step_t += 1

                if isinstance(obs, dict) and "state" in obs:
                    curr_state = np.asarray(obs["state"], dtype=np.float64)
                elif "state" in info:
                    curr_state = np.asarray(info["state"], dtype=np.float64)
                else:
                    raise KeyError("Neither obs['state'] nor info['state'] returned by PushT env")
                if min(curr_state[0], curr_state[1]) < 0 or max(curr_state[0], curr_state[1]) > 512:
                    exec_oof = True
                ok, pe, ae = check_pusht_success(curr_state, goal_state)
                ag_e = float(np.linalg.norm(curr_state[:2] - goal_state[:2]))
                bk_e = float(np.linalg.norm(curr_state[2:4] - goal_state[2:4]))
                if ok and first_success_step < 0:
                    first_success_step = int(step_t)
                    ever_ok = True
                final_ok, final_pos, final_ang = ok, pe, ae
                final_ag, final_bk = ag_e, bk_e

                done_now = bool(terminated or truncated)
                need_real_end = replan_i == 0 and p1_roll is not None and (k == exec_steps - 1 or done_now)
                need_next_curr = (step_t < eval_budget) and not done_now and (k == exec_steps - 1)
                need_prev_boundary = (step_t < eval_budget) and not done_now and (exec_steps >= 2) and (k == exec_steps - 2)

                step_z = None
                if need_real_end or need_next_curr or need_prev_boundary:
                    obs_rgb = env.render()
                    obs_t = _obs_to_tensor(obs_rgb, t_idx=step_t, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, step_t))
                    step_z = model.encode(obs_t)[0]

                if need_real_end and p1_roll is not None and step_z is not None:
                    z_pred_exec = p1_roll[0, k]
                    plan1_real_cost = float((step_z - z_goal).pow(2).sum().item())
                    plan1_pred_vs_enc = float((z_pred_exec - step_z).norm().item())
                    if not (math.isfinite(plan1_real_cost) and math.isfinite(plan1_pred_vs_enc)):
                        raise ValueError(
                            f"Non-finite latent prediction metrics at task {task_i} step {step_t}: "
                            f"real_cost={plan1_real_cost}, pred_vs_enc={plan1_pred_vs_enc}"
                        )
                    pred_enc_exec_l2s.append(plan1_pred_vs_enc)
                    if step_t == 25 and k == 24:
                        plan1_pred_vs_enc_z25 = plan1_pred_vs_enc
                        pred_enc_z25_l2s.append(plan1_pred_vs_enc_z25)

                if need_prev_boundary and step_z is not None:
                    prev_boundary_z = step_z

                # Preserve consecutive observations (t-1, t) for next replan's 2-frame history (reusing step_z)
                if need_next_curr and step_z is not None:
                    if exec_steps == 1:
                        z_prev = prev_step_z
                        has_prev = 1.0
                    elif prev_boundary_z is not None:
                        z_prev = prev_boundary_z
                        has_prev = 1.0
                    else:
                        z_prev = step_z
                        has_prev = 0.0
                    z_curr = step_z
                    a_prev_norm = a_norm_k
                if done_now:
                    break
            replan_i += 1
            if terminated or truncated:
                break

        if exec_oof:
            exec_oof_count += 1

        successes_final += int(final_ok)
        successes_ever += int(ever_ok)
        if not final_ok:
            pos_bad = final_pos >= 20.0
            ang_bad = final_ang >= (math.pi / 9.0)
            if pos_bad and ang_bad:
                fail_both += 1
            elif pos_bad:
                fail_pos_only += 1
            elif ang_bad:
                fail_ang_only += 1
            if final_ag > 14.142 and final_bk <= 14.142:
                fail_agent_only_gt14 += 1
            elif final_bk > 14.142 and final_ag <= 14.142:
                fail_block_only_gt14 += 1
        pos_errs.append(final_pos)
        ang_errs.append(final_ang * (180.0 / math.pi))
        ag_errs.append(final_ag)
        bk_errs.append(final_bk)
        task_records.append(
            {
                "task_i": task_i,
                "ep_id": int(dataset.ep_ids[local_ep]),
                "demo_group_id": demo_gid,
                "start_step": int(start_step),
                "goal_step": int(goal_step),
                "success_final": bool(final_ok),
                "success_ever": bool(ever_ok),
                "first_success_step": int(first_success_step),
                "actual_executed_steps": int(step_t),
                "pos_err": round(final_pos, 3),
                "agent_pos_err": round(final_ag, 3),
                "block_pos_err": round(final_bk, 3),
                "ang_err_deg": round(final_ang * (180.0 / math.pi), 3),
                "predicted_terminal_cost": round(plan1_pred_cost, 5) if np.isfinite(plan1_pred_cost) else None,
                "real_terminal_latent_cost": round(plan1_real_cost, 5) if np.isfinite(plan1_real_cost) else None,
                "pred_vs_enc_exec_l2": round(plan1_pred_vs_enc, 5) if np.isfinite(plan1_pred_vs_enc) else None,
                "pred_vs_enc_z25_l2": round(plan1_pred_vs_enc_z25, 5) if np.isfinite(plan1_pred_vs_enc_z25) else None,
                "action_clip_frac": round(total_clip_count / float(max(total_act_dims, 1)), 4),
                "agent_out_of_frame": is_oof,
                "exec_out_of_frame": exec_oof,
                "goal_state_drift": round(goal_drift, 4),
                "init_state_drift": round(init_drift, 4),
            }
        )

    env.close()
    if goal_env is not None:
        goal_env.close()
    elapsed = time.time() - t0
    cluster_ci = demo_cluster_bootstrap_ci(task_records, n_boot=2000, seed=t_seed)
    return {
        "num_tasks": num_tasks,
        "task_seed": t_seed,
        "cem_seed": c_seed,
        "independent_task_rng": independent_task_rng,
        "goal_source": goal_source,
        "isotropic": isotropic,
        "horizon": horizon,
        "replan_every": replan_every,
        "eval_budget": eval_budget,
        "num_samples": num_samples,
        "topk": topk,
        "n_iters": n_iters,
        "success_final_count": successes_final,
        "success_final_rate": successes_final / float(num_tasks),
        "success_ever_count": successes_ever,
        "success_ever_rate": successes_ever / float(num_tasks),
        "cluster_bootstrap_95ci": cluster_ci,
        "mean_pos_err": float(np.mean(pos_errs)),
        "median_pos_err": float(np.median(pos_errs)),
        "mean_agent_pos_err": float(np.mean(ag_errs)),
        "median_agent_pos_err": float(np.median(ag_errs)),
        "mean_block_pos_err": float(np.mean(bk_errs)),
        "median_block_pos_err": float(np.median(bk_errs)),
        "mean_ang_err_deg": float(np.mean(ang_errs)),
        "median_ang_err_deg": float(np.median(ang_errs)),
        "fail_pos_only": fail_pos_only,
        "fail_ang_only": fail_ang_only,
        "fail_both": fail_both,
        "fail_agent_only_gt14": fail_agent_only_gt14,
        "fail_block_only_gt14": fail_block_only_gt14,
        "out_of_frame_count": oof_count,
        "exec_out_of_frame_count": exec_oof_count,
        "mean_goal_drift": float(np.mean(goal_drifts)),
        "mean_init_drift": float(np.mean(init_drifts)),
        "mean_pred_vs_enc_exec_l2": float(np.mean(pred_enc_exec_l2s)) if pred_enc_exec_l2s else None,
        "mean_pred_vs_enc_z25_l2": float(np.mean(pred_enc_z25_l2s)) if pred_enc_z25_l2s else None,
        "elapsed_sec": round(elapsed, 2),
        "tasks": task_records,
    }


def check_tworoom_success(state: np.ndarray, goal_state: np.ndarray) -> tuple[bool, float]:
    """Exact stable-worldmodel TwoRoom-v1 success criterion: ||p_agent - p_goal||_2 < 16.0."""
    dp = np.asarray(state[:2], dtype=np.float64) - np.asarray(goal_state[:2], dtype=np.float64)
    pos_err = float(np.linalg.norm(dp))
    return bool(pos_err < 16.0), pos_err


def _run_cem_tworoom_task_subset(
    model: torch.nn.Module,
    task_items: list[dict],
    action_mean: np.ndarray,
    action_std: np.ndarray,
    device: torch.device,
    goal_offset: int,
    eval_budget: int,
    horizon: int,
    replan_every: int,
    num_samples: int,
    topk: int,
    n_iters: int,
    var_scale: float,
    isotropic: bool,
    t_seed: int,
    c_seed: int,
    independent_task_rng: bool,
    goal_source: str,
    img_size: int,
    distractor_cfg=None,
) -> list[dict]:
    """Run strict open-loop flat-L2 CEM evaluation on swm/TwoRoom-v1 tasks."""
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    from jepa_wm.data.distractors import MovingShapesDistractor

    model.eval()
    env = gym.make("swm/TwoRoom-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
    unwrapped = env.unwrapped
    goal_env = (
        gym.make("swm/TwoRoom-v1", max_episode_steps=2 * eval_budget + 10, render_mode="rgb_array")
        if goal_source == "env_separate"
        else None
    )

    act_mean = torch.from_numpy(action_mean).to(device=device, dtype=torch.float32)
    act_std = torch.from_numpy(action_std).to(device=device, dtype=torch.float32)
    act_low_np = np.asarray(env.action_space.low, dtype=np.float32)
    act_high_np = np.asarray(env.action_space.high, dtype=np.float32)
    act_min_norm = (torch.from_numpy(act_low_np).to(device) - act_mean) / act_std
    act_max_norm = (torch.from_numpy(act_high_np).to(device) - act_mean) / act_std

    shared_gen = torch.Generator(device=device)
    shared_gen.manual_seed(c_seed)

    def _make_gen(task_i: int, replan_i: int) -> torch.Generator:
        if not independent_task_rng:
            return shared_gen
        g = torch.Generator(device=device)
        g.manual_seed(c_seed * 100003 + task_i * 101 + replan_i)
        return g

    def _make_obs_gen(task_i: int, obs_key: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed((t_seed + 17) * 1000003 + task_i * 997 + (obs_key + 1) * 31)
        return g

    def _read_env_pos(target_env) -> np.ndarray | None:
        uw = target_env.unwrapped
        if hasattr(uw, "agent_position"):
            pos = uw.agent_position
            if torch.is_tensor(pos):
                return pos.detach().cpu().numpy().astype(np.float64)[:2]
            return np.asarray(pos, dtype=np.float64)[:2]
        return None

    def _gray_to_tensor(x: torch.Tensor, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        if distractor_cfg is not None and distractor_cfg.mode != "none":
            if distractor_cfg.mode in ("moving_shapes", "both") and dist_params is not None:
                ms = MovingShapesDistractor(
                    num_shapes=distractor_cfg.num_shapes,
                    intensity=distractor_cfg.shape_intensity,
                    min_size=distractor_cfg.shape_min_size,
                    max_size=distractor_cfg.shape_max_size,
                    img_size=img_size,
                )
                x = ms.render_sequence(x, params=dist_params, t_offset=t_idx)
            if distractor_cfg.mode in ("gaussian", "both"):
                noise = torch.randn(x.shape, device=device, generator=gen_arg or shared_gen) * distractor_cfg.gaussian_std
                x = (x + noise).clamp(0.0, 1.0)
        return x.squeeze(1)

    def _obs_to_tensor(rgb_img: np.ndarray, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        g48 = rgb_to_gray_48(rgb_img[None], size=img_size)[0]
        x = torch.from_numpy(g48).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
        return _gray_to_tensor(x, t_idx=t_idx, dist_params=dist_params, gen_arg=gen_arg)

    records: list[dict] = []
    for item in task_items:
        task_i = int(item["task_i"])
        start_step = int(item["start_step"])
        goal_step = int(item["goal_step"])
        ep_id = int(item["ep_id"])
        demo_gid = int(item["demo_group_id"])
        init_state = np.asarray(item["init_state"], dtype=np.float64)[:2]
        goal_state = np.asarray(item["goal_state"], dtype=np.float64)[:2]
        goal_pixel = item.get("goal_pixel", None)
        cross_room = bool((init_state[0] < 112.0) != (goal_state[0] < 112.0))

        env.reset(seed=int(t_seed + task_i))

        task_dist_params_gen = _make_obs_gen(task_i, -1)
        dist_params = None
        if distractor_cfg is not None and distractor_cfg.mode in ("moving_shapes", "both"):
            ms = MovingShapesDistractor(
                num_shapes=distractor_cfg.num_shapes,
                intensity=distractor_cfg.shape_intensity,
                min_size=distractor_cfg.shape_min_size,
                max_size=distractor_cfg.shape_max_size,
                img_size=img_size,
            )
            dist_params = ms.sample_params(1, device=device, generator=task_dist_params_gen)

        goal_drift = 0.0
        goal_obs_gen = _make_obs_gen(task_i, 10000)
        if goal_source == "env_legacy":
            unwrapped._set_goal_state(goal_state)
            unwrapped._set_state(goal_state)
            st_after_g = _read_env_pos(env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g - goal_state))
            goal_rgb = env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        elif goal_source == "env_separate":
            assert goal_env is not None
            goal_env.reset(seed=int(t_seed + task_i))
            goal_env.unwrapped._set_goal_state(goal_state)
            goal_env.unwrapped._set_state(goal_state)
            st_after_g = _read_env_pos(goal_env)
            if st_after_g is not None:
                goal_drift = float(np.linalg.norm(st_after_g - goal_state))
            goal_rgb = goal_env.render()
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        else:
            xg = torch.from_numpy(goal_pixel).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
            goal_tensor = _gray_to_tensor(xg, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)

        z_goal = model.encode(goal_tensor)[0]

        if goal_source == "env_separate":
            env.reset(seed=int(t_seed + task_i))
        unwrapped._set_goal_state(goal_state)
        unwrapped._set_state(init_state)
        st_after_i = _read_env_pos(env)
        init_drift = float(np.linalg.norm(st_after_i - init_state)) if st_after_i is not None else 0.0

        curr_rgb = env.render()
        z_curr = model.encode(_obs_to_tensor(curr_rgb, t_idx=0, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, 0)))[0]
        z_prev = z_curr
        a_prev_norm = None
        has_prev = 0.0

        ever_ok = False
        final_ok = False
        final_pos = float("inf")
        first_success_step = -1
        total_clip_count = 0
        total_act_dims = 0
        plan1_pred_cost = float("nan")
        plan1_real_cost = float("nan")
        plan1_pred_vs_enc = float("nan")
        plan1_pred_vs_enc_z25 = float("nan")

        step_t = 0
        replan_i = 0
        while step_t < eval_budget:
            rem = eval_budget - step_t
            plan_h = min(horizon, rem)
            plan_gen = _make_gen(task_i, replan_i)
            plan_norm, plan_cost = plan_cem_flat_l2(
                model=model,
                z_curr=z_curr,
                z_prev=z_prev,
                z_goal=z_goal,
                a_prev=a_prev_norm,
                has_prev=has_prev,
                horizon=plan_h,
                action_dim=len(act_low_np),
                num_samples=num_samples,
                topk=topk,
                n_iters=n_iters,
                var_scale=var_scale,
                isotropic=isotropic,
                action_min=act_min_norm,
                action_max=act_max_norm,
                generator=plan_gen,
            )
            if replan_i == 0:
                plan1_pred_cost = float(plan_cost)
                p1_roll, _ = model.rollout_from_latents(
                    z_curr=z_curr.unsqueeze(0),
                    z_prev=z_prev.unsqueeze(0),
                    actions=plan_norm.unsqueeze(0),
                    a_prev_init=None if a_prev_norm is None else a_prev_norm.unsqueeze(0),
                    has_prev_init=has_prev,
                )
            else:
                p1_roll = None

            exec_steps = min(replan_every, rem, plan_h)
            prev_step_z = z_curr
            prev_boundary_z = None
            terminated = False
            truncated = False
            for k in range(exec_steps):
                a_norm_k = plan_norm[k]
                a_env_raw = (a_norm_k * act_std + act_mean).cpu().numpy()
                clipped = (a_env_raw < act_low_np) | (a_env_raw > act_high_np)
                total_clip_count += int(clipped.sum())
                total_act_dims += int(a_env_raw.size)
                a_env = np.clip(a_env_raw, act_low_np, act_high_np)
                obs, _, terminated, truncated, info = env.step(a_env)
                step_t += 1

                if isinstance(info, dict) and "proprio" in info:
                    curr_state = np.asarray(info["proprio"], dtype=np.float64)[:2]
                elif isinstance(info, dict) and "state" in info:
                    curr_state = np.asarray(info["state"], dtype=np.float64)[:2]
                elif torch.is_tensor(obs):
                    curr_state = obs.detach().cpu().numpy().astype(np.float64)[:2]
                else:
                    curr_state = np.asarray(obs, dtype=np.float64)[:2]

                ok, pe = check_tworoom_success(curr_state, goal_state)
                if ok and first_success_step < 0:
                    first_success_step = int(step_t)
                    ever_ok = True
                final_ok, final_pos = ok, pe

                done_now = bool(terminated or truncated or ok)
                need_real_end = replan_i == 0 and p1_roll is not None and (k == exec_steps - 1 or done_now)
                need_next_curr = (step_t < eval_budget) and not done_now and (k == exec_steps - 1)
                need_prev_boundary = (step_t < eval_budget) and not done_now and (exec_steps >= 2) and (k == exec_steps - 2)

                step_z = None
                if need_real_end or need_next_curr or need_prev_boundary:
                    obs_rgb = env.render()
                    obs_t = _obs_to_tensor(obs_rgb, t_idx=step_t, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, step_t))
                    step_z = model.encode(obs_t)[0]

                if need_real_end and p1_roll is not None and step_z is not None:
                    z_pred_exec = p1_roll[0, k]
                    plan1_real_cost = float((step_z - z_goal).pow(2).sum().item())
                    plan1_pred_vs_enc = float((z_pred_exec - step_z).norm().item())
                    if not (math.isfinite(plan1_real_cost) and math.isfinite(plan1_pred_vs_enc)):
                        raise ValueError(
                            f"Non-finite latent prediction metrics at task {task_i} step {step_t}: "
                            f"real_cost={plan1_real_cost}, pred_vs_enc={plan1_pred_vs_enc}"
                        )
                    if step_t == 25 and k == 24:
                        plan1_pred_vs_enc_z25 = plan1_pred_vs_enc

                if need_prev_boundary and step_z is not None:
                    prev_boundary_z = step_z

                if need_next_curr and step_z is not None:
                    if exec_steps == 1:
                        z_prev = prev_step_z
                        has_prev = 1.0
                    elif prev_boundary_z is not None:
                        z_prev = prev_boundary_z
                        has_prev = 1.0
                    else:
                        z_prev = step_z
                        has_prev = 0.0
                    z_curr = step_z
                    a_prev_norm = a_norm_k
                if done_now:
                    break
            replan_i += 1
            if terminated or truncated or final_ok:
                break

        plan1_ok = bool(ever_ok and 1 <= first_success_step <= horizon)
        records.append(
            {
                "task_i": task_i,
                "ep_id": ep_id,
                "demo_group_id": demo_gid,
                "start_step": start_step,
                "goal_step": goal_step,
                "cross_room": cross_room,
                "success_final": bool(final_ok),
                "success_ever": bool(ever_ok),
                "plan1_success": plan1_ok,
                "first_success_step": int(first_success_step),
                "actual_executed_steps": int(step_t),
                "pos_err": round(final_pos, 3),
                "predicted_terminal_cost": round(plan1_pred_cost, 5) if np.isfinite(plan1_pred_cost) else None,
                "real_terminal_latent_cost": round(plan1_real_cost, 5) if np.isfinite(plan1_real_cost) else None,
                "pred_vs_enc_exec_l2": round(plan1_pred_vs_enc, 5) if np.isfinite(plan1_pred_vs_enc) else None,
                "pred_vs_enc_z25_l2": round(plan1_pred_vs_enc_z25, 5) if np.isfinite(plan1_pred_vs_enc_z25) else None,
                "action_clip_frac": round(total_clip_count / float(max(total_act_dims, 1)), 4),
                "goal_state_drift": round(goal_drift, 4),
                "init_state_drift": round(init_drift, 4),
                "_raw_pos_err": float(final_pos),
                "_raw_goal_drift": float(goal_drift),
                "_raw_init_drift": float(init_drift),
                "_raw_pve_exec": float(plan1_pred_vs_enc) if np.isfinite(plan1_pred_vs_enc) else None,
                "_raw_pve_z25": float(plan1_pred_vs_enc_z25) if np.isfinite(plan1_pred_vs_enc_z25) else None,
            }
        )

    env.close()
    if goal_env is not None:
        goal_env.close()
    return records


def _cem_tworoom_worker_entry(payload: dict) -> list[dict]:
    """Spawned worker entrypoint for parallel task-sharded TwoRoom CEM evaluation."""
    from jepa_wm.config import DistractorConfig, ModelConfig
    from jepa_wm.models.world_model import JEPAWorldModel

    device = torch.device(payload["device_str"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
    mcfg = ModelConfig(**payload["model_cfg_dict"])
    model = JEPAWorldModel(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    dcfg_dict = payload["distractor_cfg_dict"]
    dcfg = DistractorConfig(**dcfg_dict) if dcfg_dict is not None else None
    with torch.no_grad():
        return _run_cem_tworoom_task_subset(
            model=model,
            task_items=payload["task_items"],
            action_mean=payload["action_mean"],
            action_std=payload["action_std"],
            device=device,
            goal_offset=payload["goal_offset"],
            eval_budget=payload["eval_budget"],
            horizon=payload["horizon"],
            replan_every=payload["replan_every"],
            num_samples=payload["num_samples"],
            topk=payload["topk"],
            n_iters=payload["n_iters"],
            var_scale=payload["var_scale"],
            isotropic=payload["isotropic"],
            t_seed=payload["t_seed"],
            c_seed=payload["c_seed"],
            independent_task_rng=True,
            goal_source=payload["goal_source"],
            img_size=payload["img_size"],
            distractor_cfg=dcfg,
        )


@torch.no_grad()
def evaluate_cem_tworoom(
    model: torch.nn.Module,
    dataset: PushTSequenceDataset,
    device: torch.device,
    num_tasks: int = 50,
    goal_offset: int = 25,
    eval_budget: int = 50,
    horizon: int = 25,
    replan_every: int = 25,
    num_samples: int = 300,
    topk: int = 30,
    n_iters: int = 30,
    var_scale: float = 1.0,
    isotropic: bool = True,
    seed: int = 42,
    task_seed: int | None = None,
    cem_seed: int | None = None,
    independent_task_rng: bool = True,
    goal_source: str = "env_legacy",
    img_size: int = 48,
    distractor_cfg=None,
    num_workers: int = 1,
) -> dict:
    """Evaluate closed-budget strict open-loop flat-L2 CEM on swm/TwoRoom-v1 tasks."""
    if goal_source not in ("env_legacy", "env_separate", "dataset"):
        raise ValueError(f"Unknown goal_source: {goal_source}")

    t_seed = seed if task_seed is None else int(task_seed)
    c_seed = seed if cem_seed is None else int(cem_seed)
    model.eval()
    tasks = sample_eval_tasks(dataset, num_tasks=num_tasks, goal_offset=goal_offset, seed=t_seed)

    t0 = time.time()
    all_items: list[dict] = []
    for task_i, (local_ep, start_step, goal_step) in enumerate(tasks):
        demo_gid = -1
        if getattr(dataset, "group_ids", None) is not None and dataset.group_ids is not None:
            ep_s, _ = dataset.ep_slices[local_ep]
            demo_gid = int(dataset.group_ids[ep_s])
        item = {
            "task_i": int(task_i),
            "ep_id": int(dataset.ep_ids[local_ep]),
            "demo_group_id": demo_gid,
            "start_step": int(start_step),
            "goal_step": int(goal_step),
            "init_state": dataset.ep_states[local_ep][start_step].astype(np.float64),
            "goal_state": dataset.ep_states[local_ep][goal_step].astype(np.float64),
        }
        if goal_source == "dataset":
            item["goal_pixel"] = dataset.ep_pixels[local_ep][goal_step].copy()
        all_items.append(item)

    if int(num_workers) > 1:
        if not independent_task_rng:
            raise ValueError("Parallel CEM evaluation (num_workers > 1) requires independent_task_rng=True.")
        import multiprocessing as mp
        from dataclasses import asdict

        n_w = min(int(num_workers), len(all_items))
        shards = [all_items[w::n_w] for w in range(n_w)]
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        mcfg_dict = asdict(model.cfg)
        dcfg_dict = asdict(distractor_cfg) if distractor_cfg is not None else None
        payloads = [
            {
                "task_items": shard,
                "model_cfg_dict": mcfg_dict,
                "model_state_dict": cpu_sd,
                "action_mean": dataset.action_mean.copy(),
                "action_std": dataset.action_std.copy(),
                "device_str": str(device),
                "goal_offset": goal_offset,
                "eval_budget": eval_budget,
                "horizon": horizon,
                "replan_every": replan_every,
                "num_samples": num_samples,
                "topk": topk,
                "n_iters": n_iters,
                "var_scale": var_scale,
                "isotropic": isotropic,
                "t_seed": t_seed,
                "c_seed": c_seed,
                "goal_source": goal_source,
                "img_size": img_size,
                "distractor_cfg_dict": dcfg_dict,
            }
            for shard in shards
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            shard_results = pool.map(_cem_tworoom_worker_entry, payloads)
        merged = [r for sr in shard_results for r in sr]
        merged.sort(key=lambda r: int(r["task_i"]))
    else:
        merged = _run_cem_tworoom_task_subset(
            model=model,
            task_items=all_items,
            action_mean=dataset.action_mean,
            action_std=dataset.action_std,
            device=device,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            horizon=horizon,
            replan_every=replan_every,
            num_samples=num_samples,
            topk=topk,
            n_iters=n_iters,
            var_scale=var_scale,
            isotropic=isotropic,
            t_seed=t_seed,
            c_seed=c_seed,
            independent_task_rng=independent_task_rng,
            goal_source=goal_source,
            img_size=img_size,
            distractor_cfg=distractor_cfg,
        )

    successes_final = sum(int(r["success_final"]) for r in merged)
    successes_ever = sum(int(r["success_ever"]) for r in merged)
    plan1_successes = sum(int(r["plan1_success"]) for r in merged)
    cross_recs = [r for r in merged if r["cross_room"]]
    same_recs = [r for r in merged if not r["cross_room"]]
    cross_ok = sum(int(r["success_final"]) for r in cross_recs)
    same_ok = sum(int(r["success_final"]) for r in same_recs)

    pos_errs = [r["_raw_pos_err"] for r in merged]
    goal_drifts = [r["_raw_goal_drift"] for r in merged]
    init_drifts = [r["_raw_init_drift"] for r in merged]
    pred_enc_exec_l2s = [r["_raw_pve_exec"] for r in merged if r["_raw_pve_exec"] is not None]
    pred_enc_z25_l2s = [r["_raw_pve_z25"] for r in merged if r["_raw_pve_z25"] is not None]

    task_records = [{k: v for k, v in r.items() if not k.startswith("_raw_")} for r in merged]
    elapsed = time.time() - t0
    cluster_ci = demo_cluster_bootstrap_ci(task_records, n_boot=2000, seed=t_seed)
    return {
        "env_name": "tworoom",
        "num_tasks": num_tasks,
        "task_seed": t_seed,
        "cem_seed": c_seed,
        "independent_task_rng": independent_task_rng,
        "independent_rng": independent_task_rng,
        "goal_source": goal_source,
        "isotropic": isotropic,
        "horizon": horizon,
        "replan_every": replan_every,
        "eval_budget": eval_budget,
        "num_samples": num_samples,
        "topk": topk,
        "n_iters": n_iters,
        "success_final_count": successes_final,
        "success_final_rate": successes_final / float(num_tasks),
        "success_ever_count": successes_ever,
        "success_ever_rate": successes_ever / float(num_tasks),
        "plan1_success_count": plan1_successes,
        "plan1_success_rate": plan1_successes / float(num_tasks),
        "cross_room_task_count": len(cross_recs),
        "cross_room_success_count": cross_ok,
        "cross_room_success_rate": (cross_ok / float(len(cross_recs))) if cross_recs else None,
        "same_room_task_count": len(same_recs),
        "same_room_success_count": same_ok,
        "same_room_success_rate": (same_ok / float(len(same_recs))) if same_recs else None,
        "cluster_bootstrap_95ci": cluster_ci,
        "mean_pos_err": float(np.mean(pos_errs)),
        "median_pos_err": float(np.median(pos_errs)),
        "mean_goal_drift": float(np.mean(goal_drifts)),
        "mean_init_drift": float(np.mean(init_drifts)),
        "mean_pred_vs_enc_exec_l2": float(np.mean(pred_enc_exec_l2s)) if pred_enc_exec_l2s else None,
        "mean_pred_vs_enc_z25_l2": float(np.mean(pred_enc_z25_l2s)) if pred_enc_z25_l2s else None,
        "elapsed_sec": round(elapsed, 2),
        "tasks": task_records,
    }


def check_reacher_success(
    qpos: np.ndarray,
    goal_qpos: np.ndarray,
    threshold: float = 0.05,
) -> tuple[bool, float, float]:
    """Exact stable-worldmodel 0.1.1 ReacherQPosMatchTask success criterion.

    Success iff np.all(np.abs(qpos[:2] - goal_qpos[:2]) < 0.05) (per-joint rad).
    Also returns wrapped max circular error for 2pi shoulder-winding diagnostics.
    """
    q = np.asarray(qpos[:2], dtype=np.float64)
    g = np.asarray(goal_qpos[:2], dtype=np.float64)
    raw_diff = np.abs(q - g)
    max_raw = float(np.max(raw_diff))
    max_wrap = float(np.max(np.abs(wrap_angle(q - g))))
    return bool(np.all(raw_diff < threshold)), max_raw, max_wrap


def _run_cem_reacher_task_subset(
    model: torch.nn.Module,
    task_items: list[dict],
    action_mean: np.ndarray,
    action_std: np.ndarray,
    device: torch.device,
    goal_offset: int,
    eval_budget: int,
    horizon: int,
    replan_every: int,
    num_samples: int,
    topk: int,
    n_iters: int,
    var_scale: float,
    isotropic: bool,
    t_seed: int,
    c_seed: int,
    independent_task_rng: bool,
    goal_source: str,
    img_size: int,
    distractor_cfg=None,
) -> list[dict]:
    """Run strict open-loop flat-L2 CEM on swm/ReacherDMControl-v0 (task='qpos_match')."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    from jepa_wm.data.distractors import MovingShapesDistractor

    model.eval()
    env = gym.make(
        "swm/ReacherDMControl-v0",
        task="qpos_match",
        max_episode_steps=2 * eval_budget + 10,
        render_mode="rgb_array",
    )
    unwrapped = env.unwrapped
    goal_env = (
        gym.make(
            "swm/ReacherDMControl-v0",
            task="qpos_match",
            max_episode_steps=2 * eval_budget + 10,
            render_mode="rgb_array",
        )
        if goal_source == "env_separate"
        else None
    )

    act_mean = torch.from_numpy(action_mean).to(device=device, dtype=torch.float32)
    act_std = torch.from_numpy(action_std).to(device=device, dtype=torch.float32)
    act_low_np = np.asarray(env.action_space.low, dtype=np.float32)
    act_high_np = np.asarray(env.action_space.high, dtype=np.float32)
    act_min_norm = (torch.from_numpy(act_low_np).to(device) - act_mean) / act_std
    act_max_norm = (torch.from_numpy(act_high_np).to(device) - act_mean) / act_std

    shared_gen = torch.Generator(device=device)
    shared_gen.manual_seed(c_seed)

    def _make_gen(task_i: int, replan_i: int) -> torch.Generator:
        if not independent_task_rng:
            return shared_gen
        g = torch.Generator(device=device)
        g.manual_seed(c_seed * 100003 + task_i * 101 + replan_i)
        return g

    def _make_obs_gen(task_i: int, obs_key: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed((t_seed + 17) * 1000003 + task_i * 997 + (obs_key + 1) * 31)
        return g

    def _read_qpos_qvel(target_env, info_dict: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        if isinstance(info_dict, dict) and "qpos" in info_dict and "qvel" in info_dict:
            return (
                np.asarray(info_dict["qpos"], dtype=np.float64)[:2],
                np.asarray(info_dict["qvel"], dtype=np.float64)[:2],
            )
        uw = target_env.unwrapped
        if hasattr(uw, "env") and hasattr(uw.env, "physics"):
            try:
                return (
                    np.asarray(uw.env.physics.data.qpos[:2], dtype=np.float64),
                    np.asarray(uw.env.physics.data.qvel[:2], dtype=np.float64),
                )
            except Exception:
                return None
        return None

    def _render_rgb(target_env) -> np.ndarray:
        uw = target_env.unwrapped
        try:
            return uw.render(width=224, height=224)
        except TypeError:
            return target_env.render()

    def _gray_to_tensor(x: torch.Tensor, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        if distractor_cfg is not None and distractor_cfg.mode != "none":
            if distractor_cfg.mode in ("moving_shapes", "both") and dist_params is not None:
                ms = MovingShapesDistractor(
                    num_shapes=distractor_cfg.num_shapes,
                    intensity=distractor_cfg.shape_intensity,
                    min_size=distractor_cfg.shape_min_size,
                    max_size=distractor_cfg.shape_max_size,
                    img_size=img_size,
                )
                x = ms.render_sequence(x, params=dist_params, t_offset=t_idx)
            if distractor_cfg.mode in ("gaussian", "both"):
                noise = torch.randn(x.shape, device=device, generator=gen_arg or shared_gen) * distractor_cfg.gaussian_std
                x = (x + noise).clamp(0.0, 1.0)
        return x.squeeze(1)

    def _obs_to_tensor(rgb_img: np.ndarray, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        g48 = rgb_to_gray_48(rgb_img[None], size=img_size)[0]
        x = torch.from_numpy(g48).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
        return _gray_to_tensor(x, t_idx=t_idx, dist_params=dist_params, gen_arg=gen_arg)

    records: list[dict] = []
    for item in task_items:
        task_i = int(item["task_i"])
        start_step = int(item["start_step"])
        goal_step = int(item["goal_step"])
        ep_id = int(item["ep_id"])
        demo_gid = int(item["demo_group_id"])
        init_state = np.asarray(item["init_state"], dtype=np.float64)[:4]
        goal_state = np.asarray(item["goal_state"], dtype=np.float64)[:4]
        goal_pixel = item.get("goal_pixel", None)

        env.reset(seed=int(t_seed + task_i))

        task_dist_params_gen = _make_obs_gen(task_i, -1)
        dist_params = None
        if distractor_cfg is not None and distractor_cfg.mode in ("moving_shapes", "both"):
            ms = MovingShapesDistractor(
                num_shapes=distractor_cfg.num_shapes,
                intensity=distractor_cfg.shape_intensity,
                min_size=distractor_cfg.shape_min_size,
                max_size=distractor_cfg.shape_max_size,
                img_size=img_size,
            )
            dist_params = ms.sample_params(1, device=device, generator=task_dist_params_gen)

        goal_drift = 0.0
        goal_obs_gen = _make_obs_gen(task_i, 10000)
        if goal_source == "env_legacy":
            unwrapped.set_state(goal_state[:2], goal_state[2:4])
            unwrapped.set_target_qpos(goal_state[:2])
            qv_g = _read_qpos_qvel(env)
            if qv_g is not None:
                goal_drift = float(np.linalg.norm(np.concatenate(qv_g) - goal_state))
            goal_rgb = _render_rgb(env)
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        elif goal_source == "env_separate":
            assert goal_env is not None
            goal_env.reset(seed=int(t_seed + task_i))
            goal_env.unwrapped.set_state(goal_state[:2], goal_state[2:4])
            goal_env.unwrapped.set_target_qpos(goal_state[:2])
            qv_g = _read_qpos_qvel(goal_env)
            if qv_g is not None:
                goal_drift = float(np.linalg.norm(np.concatenate(qv_g) - goal_state))
            goal_rgb = _render_rgb(goal_env)
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        else:
            xg = torch.from_numpy(goal_pixel).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
            goal_tensor = _gray_to_tensor(xg, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)

        z_goal = model.encode(goal_tensor)[0]

        if goal_source == "env_separate":
            env.reset(seed=int(t_seed + task_i))
        unwrapped.set_state(init_state[:2], init_state[2:4])
        unwrapped.set_target_qpos(goal_state[:2])
        qv_i = _read_qpos_qvel(env)
        init_drift = float(np.linalg.norm(np.concatenate(qv_i) - init_state)) if qv_i is not None else 0.0

        curr_rgb = _render_rgb(env)
        z_curr = model.encode(_obs_to_tensor(curr_rgb, t_idx=0, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, 0)))[0]
        z_prev = z_curr
        a_prev_norm = None
        has_prev = 0.0

        ever_ok = False
        final_ok = False
        final_wrap_ok = False
        final_qerr = float("inf")
        final_wrap_qerr = float("inf")
        first_success_step = -1
        total_clip_count = 0
        total_act_dims = 0
        plan1_pred_cost = float("nan")
        plan1_real_cost = float("nan")
        plan1_pred_vs_enc = float("nan")
        plan1_pred_vs_enc_z25 = float("nan")

        step_t = 0
        replan_i = 0
        while step_t < eval_budget:
            rem = eval_budget - step_t
            plan_h = min(horizon, rem)
            plan_gen = _make_gen(task_i, replan_i)
            plan_norm, plan_cost = plan_cem_flat_l2(
                model=model,
                z_curr=z_curr,
                z_prev=z_prev,
                z_goal=z_goal,
                a_prev=a_prev_norm,
                has_prev=has_prev,
                horizon=plan_h,
                action_dim=len(act_low_np),
                num_samples=num_samples,
                topk=topk,
                n_iters=n_iters,
                var_scale=var_scale,
                isotropic=isotropic,
                action_min=act_min_norm,
                action_max=act_max_norm,
                generator=plan_gen,
            )
            if replan_i == 0:
                plan1_pred_cost = float(plan_cost)
                p1_roll, _ = model.rollout_from_latents(
                    z_curr=z_curr.unsqueeze(0),
                    z_prev=z_prev.unsqueeze(0),
                    actions=plan_norm.unsqueeze(0),
                    a_prev_init=None if a_prev_norm is None else a_prev_norm.unsqueeze(0),
                    has_prev_init=has_prev,
                )
            else:
                p1_roll = None

            exec_steps = min(replan_every, rem, plan_h)
            prev_step_z = z_curr
            prev_boundary_z = None
            terminated = False
            truncated = False
            for k in range(exec_steps):
                a_norm_k = plan_norm[k]
                a_env_raw = (a_norm_k * act_std + act_mean).cpu().numpy()
                clipped = (a_env_raw < act_low_np) | (a_env_raw > act_high_np)
                total_clip_count += int(clipped.sum())
                total_act_dims += int(a_env_raw.size)
                a_env = np.clip(a_env_raw, act_low_np, act_high_np)
                _obs, _, terminated, truncated, info = env.step(a_env)
                step_t += 1

                qv_now = _read_qpos_qvel(env, info if isinstance(info, dict) else None)
                if qv_now is None:
                    raise KeyError("Could not read qpos from ReacherDMControl-v0 step output.")
                curr_qpos = qv_now[0]
                ok_raw, max_qerr, wrap_qerr = check_reacher_success(curr_qpos, goal_state[:2])
                ok = bool(ok_raw)
                wrap_ok = bool(ok or (wrap_qerr < 0.05))
                if ok and first_success_step < 0:
                    first_success_step = int(step_t)
                    ever_ok = True
                final_ok = ok
                final_wrap_ok = wrap_ok
                final_qerr = max_qerr
                final_wrap_qerr = wrap_qerr

                done_now = bool(terminated or truncated or ok)
                need_real_end = replan_i == 0 and p1_roll is not None and (k == exec_steps - 1 or done_now)
                need_next_curr = (step_t < eval_budget) and not done_now and (k == exec_steps - 1)
                need_prev_boundary = (step_t < eval_budget) and not done_now and (exec_steps >= 2) and (k == exec_steps - 2)

                step_z = None
                if need_real_end or need_next_curr or need_prev_boundary:
                    obs_rgb = _render_rgb(env)
                    obs_t = _obs_to_tensor(obs_rgb, t_idx=step_t, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, step_t))
                    step_z = model.encode(obs_t)[0]

                if need_real_end and p1_roll is not None and step_z is not None:
                    z_pred_exec = p1_roll[0, k]
                    plan1_real_cost = float((step_z - z_goal).pow(2).sum().item())
                    plan1_pred_vs_enc = float((z_pred_exec - step_z).norm().item())
                    if not (math.isfinite(plan1_real_cost) and math.isfinite(plan1_pred_vs_enc)):
                        raise ValueError(
                            f"Non-finite latent prediction metrics at task {task_i} step {step_t}: "
                            f"real_cost={plan1_real_cost}, pred_vs_enc={plan1_pred_vs_enc}"
                        )
                    if step_t == 25 and k == 24:
                        plan1_pred_vs_enc_z25 = plan1_pred_vs_enc

                if need_prev_boundary and step_z is not None:
                    prev_boundary_z = step_z

                if need_next_curr and step_z is not None:
                    if exec_steps == 1:
                        z_prev = prev_step_z
                        has_prev = 1.0
                    elif prev_boundary_z is not None:
                        z_prev = prev_boundary_z
                        has_prev = 1.0
                    else:
                        z_prev = step_z
                        has_prev = 0.0
                    z_curr = step_z
                    a_prev_norm = a_norm_k
                if done_now:
                    break
            replan_i += 1
            if terminated or truncated or final_ok:
                break

        plan1_ok = bool(ever_ok and 1 <= first_success_step <= horizon)
        records.append(
            {
                "task_i": task_i,
                "ep_id": ep_id,
                "demo_group_id": demo_gid,
                "start_step": start_step,
                "goal_step": goal_step,
                "success_final": bool(final_ok),
                "success_ever": bool(ever_ok),
                "wrapped_success_final": bool(final_wrap_ok),
                "plan1_success": plan1_ok,
                "first_success_step": int(first_success_step),
                "actual_executed_steps": int(step_t),
                "qpos_err_rad": round(final_qerr, 5),
                "qpos_err_deg": round(final_qerr * (180.0 / math.pi), 3),
                "wrapped_qpos_err_deg": round(final_wrap_qerr * (180.0 / math.pi), 3),
                "predicted_terminal_cost": round(plan1_pred_cost, 5) if np.isfinite(plan1_pred_cost) else None,
                "real_terminal_latent_cost": round(plan1_real_cost, 5) if np.isfinite(plan1_real_cost) else None,
                "pred_vs_enc_exec_l2": round(plan1_pred_vs_enc, 5) if np.isfinite(plan1_pred_vs_enc) else None,
                "pred_vs_enc_z25_l2": round(plan1_pred_vs_enc_z25, 5) if np.isfinite(plan1_pred_vs_enc_z25) else None,
                "action_clip_frac": round(total_clip_count / float(max(total_act_dims, 1)), 4),
                "goal_state_drift": round(goal_drift, 5),
                "init_state_drift": round(init_drift, 5),
                "_raw_qerr_rad": float(final_qerr),
                "_raw_wrap_qerr_rad": float(final_wrap_qerr),
                "_raw_goal_drift": float(goal_drift),
                "_raw_init_drift": float(init_drift),
                "_raw_pve_exec": float(plan1_pred_vs_enc) if np.isfinite(plan1_pred_vs_enc) else None,
                "_raw_pve_z25": float(plan1_pred_vs_enc_z25) if np.isfinite(plan1_pred_vs_enc_z25) else None,
            }
        )

    env.close()
    if goal_env is not None:
        goal_env.close()
    return records


def _cem_reacher_worker_entry(payload: dict) -> list[dict]:
    """Spawned worker entrypoint for parallel task-sharded Reacher CEM evaluation."""
    from jepa_wm.config import DistractorConfig, ModelConfig
    from jepa_wm.models.world_model import JEPAWorldModel

    device = torch.device(payload["device_str"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
    mcfg = ModelConfig(**payload["model_cfg_dict"])
    model = JEPAWorldModel(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    dcfg_dict = payload["distractor_cfg_dict"]
    dcfg = DistractorConfig(**dcfg_dict) if dcfg_dict is not None else None
    with torch.no_grad():
        return _run_cem_reacher_task_subset(
            model=model,
            task_items=payload["task_items"],
            action_mean=payload["action_mean"],
            action_std=payload["action_std"],
            device=device,
            goal_offset=payload["goal_offset"],
            eval_budget=payload["eval_budget"],
            horizon=payload["horizon"],
            replan_every=payload["replan_every"],
            num_samples=payload["num_samples"],
            topk=payload["topk"],
            n_iters=payload["n_iters"],
            var_scale=payload["var_scale"],
            isotropic=payload["isotropic"],
            t_seed=payload["t_seed"],
            c_seed=payload["c_seed"],
            independent_task_rng=True,
            goal_source=payload["goal_source"],
            img_size=payload["img_size"],
            distractor_cfg=dcfg,
        )


@torch.no_grad()
def evaluate_cem_reacher(
    model: torch.nn.Module,
    dataset: PushTSequenceDataset,
    device: torch.device,
    num_tasks: int = 50,
    goal_offset: int = 25,
    eval_budget: int = 50,
    horizon: int = 25,
    replan_every: int = 25,
    num_samples: int = 300,
    topk: int = 30,
    n_iters: int = 30,
    var_scale: float = 1.0,
    isotropic: bool = True,
    seed: int = 42,
    task_seed: int | None = None,
    cem_seed: int | None = None,
    independent_task_rng: bool = True,
    goal_source: str = "env_legacy",
    img_size: int = 48,
    distractor_cfg=None,
    num_workers: int = 1,
) -> dict:
    """Evaluate closed-budget strict open-loop flat-L2 CEM on swm/ReacherDMControl-v0 tasks."""
    if goal_source not in ("env_legacy", "env_separate", "dataset"):
        raise ValueError(f"Unknown goal_source: {goal_source}")

    t_seed = seed if task_seed is None else int(task_seed)
    c_seed = seed if cem_seed is None else int(cem_seed)
    model.eval()
    tasks = sample_eval_tasks(dataset, num_tasks=num_tasks, goal_offset=goal_offset, seed=t_seed)

    t0 = time.time()
    all_items: list[dict] = []
    for task_i, (local_ep, start_step, goal_step) in enumerate(tasks):
        demo_gid = -1
        if getattr(dataset, "group_ids", None) is not None and dataset.group_ids is not None:
            ep_s, _ = dataset.ep_slices[local_ep]
            demo_gid = int(dataset.group_ids[ep_s])
        item = {
            "task_i": int(task_i),
            "ep_id": int(dataset.ep_ids[local_ep]),
            "demo_group_id": demo_gid,
            "start_step": int(start_step),
            "goal_step": int(goal_step),
            "init_state": dataset.ep_states[local_ep][start_step].astype(np.float64),
            "goal_state": dataset.ep_states[local_ep][goal_step].astype(np.float64),
        }
        if goal_source == "dataset":
            item["goal_pixel"] = dataset.ep_pixels[local_ep][goal_step].copy()
        all_items.append(item)

    if int(num_workers) > 1:
        if not independent_task_rng:
            raise ValueError("Parallel CEM evaluation (num_workers > 1) requires independent_task_rng=True.")
        import multiprocessing as mp
        from dataclasses import asdict

        n_w = min(int(num_workers), len(all_items))
        shards = [all_items[w::n_w] for w in range(n_w)]
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        mcfg_dict = asdict(model.cfg)
        dcfg_dict = asdict(distractor_cfg) if distractor_cfg is not None else None
        payloads = [
            {
                "task_items": shard,
                "model_cfg_dict": mcfg_dict,
                "model_state_dict": cpu_sd,
                "action_mean": dataset.action_mean.copy(),
                "action_std": dataset.action_std.copy(),
                "device_str": str(device),
                "goal_offset": goal_offset,
                "eval_budget": eval_budget,
                "horizon": horizon,
                "replan_every": replan_every,
                "num_samples": num_samples,
                "topk": topk,
                "n_iters": n_iters,
                "var_scale": var_scale,
                "isotropic": isotropic,
                "t_seed": t_seed,
                "c_seed": c_seed,
                "goal_source": goal_source,
                "img_size": img_size,
                "distractor_cfg_dict": dcfg_dict,
            }
            for shard in shards
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            shard_results = pool.map(_cem_reacher_worker_entry, payloads)
        merged = [r for sr in shard_results for r in sr]
        merged.sort(key=lambda r: int(r["task_i"]))
    else:
        merged = _run_cem_reacher_task_subset(
            model=model,
            task_items=all_items,
            action_mean=dataset.action_mean,
            action_std=dataset.action_std,
            device=device,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            horizon=horizon,
            replan_every=replan_every,
            num_samples=num_samples,
            topk=topk,
            n_iters=n_iters,
            var_scale=var_scale,
            isotropic=isotropic,
            t_seed=t_seed,
            c_seed=c_seed,
            independent_task_rng=independent_task_rng,
            goal_source=goal_source,
            img_size=img_size,
            distractor_cfg=distractor_cfg,
        )

    successes_final = sum(int(r["success_final"]) for r in merged)
    successes_ever = sum(int(r["success_ever"]) for r in merged)
    wrapped_final = sum(int(r["wrapped_success_final"]) for r in merged)
    plan1_successes = sum(int(r["plan1_success"]) for r in merged)

    qerrs_rad = [r["_raw_qerr_rad"] for r in merged]
    wrap_qerrs_deg = [r["_raw_wrap_qerr_rad"] * (180.0 / math.pi) for r in merged]
    goal_drifts = [r["_raw_goal_drift"] for r in merged]
    init_drifts = [r["_raw_init_drift"] for r in merged]
    pred_enc_exec_l2s = [r["_raw_pve_exec"] for r in merged if r["_raw_pve_exec"] is not None]
    pred_enc_z25_l2s = [r["_raw_pve_z25"] for r in merged if r["_raw_pve_z25"] is not None]

    task_records = [{k: v for k, v in r.items() if not k.startswith("_raw_")} for r in merged]
    elapsed = time.time() - t0
    cluster_ci = demo_cluster_bootstrap_ci(task_records, n_boot=2000, seed=t_seed)
    return {
        "env_name": "reacher",
        "num_tasks": num_tasks,
        "task_seed": t_seed,
        "cem_seed": c_seed,
        "independent_task_rng": independent_task_rng,
        "independent_rng": independent_task_rng,
        "goal_source": goal_source,
        "isotropic": isotropic,
        "horizon": horizon,
        "replan_every": replan_every,
        "eval_budget": eval_budget,
        "num_samples": num_samples,
        "topk": topk,
        "n_iters": n_iters,
        "success_final_count": successes_final,
        "success_final_rate": successes_final / float(num_tasks),
        "success_ever_count": successes_ever,
        "success_ever_rate": successes_ever / float(num_tasks),
        "wrapped_success_final_count": wrapped_final,
        "wrapped_success_final_rate": wrapped_final / float(num_tasks),
        "plan1_success_count": plan1_successes,
        "plan1_success_rate": plan1_successes / float(num_tasks),
        "cluster_bootstrap_95ci": cluster_ci,
        "mean_qpos_err_rad": float(np.mean(qerrs_rad)),
        "median_qpos_err_rad": float(np.median(qerrs_rad)),
        "mean_qpos_err_deg": float(np.mean(qerrs_rad) * (180.0 / math.pi)),
        "median_qpos_err_deg": float(np.median(qerrs_rad) * (180.0 / math.pi)),
        "mean_wrapped_qpos_err_deg": float(np.mean(wrap_qerrs_deg)),
        "mean_goal_drift": float(np.mean(goal_drifts)),
        "mean_init_drift": float(np.mean(init_drifts)),
        "mean_pred_vs_enc_exec_l2": float(np.mean(pred_enc_exec_l2s)) if pred_enc_exec_l2s else None,
        "mean_pred_vs_enc_z25_l2": float(np.mean(pred_enc_z25_l2s)) if pred_enc_z25_l2s else None,
        "elapsed_sec": round(elapsed, 2),
        "tasks": task_records,
    }


def check_cube_success(
    block_pos: np.ndarray,
    goal_block_pos: np.ndarray,
    threshold: float = 0.04,
) -> tuple[bool, float]:
    """Exact stable-worldmodel 0.1.1 / OGBench CubeEnv._compute_successes criterion.

    Success iff ||block_0_pos - goal_block_0_pos||_2 <= 0.04 m (4.0 cm).
    """
    err = float(
        np.linalg.norm(
            np.asarray(block_pos[:3], dtype=np.float64) - np.asarray(goal_block_pos[:3], dtype=np.float64)
        )
    )
    return bool(err <= threshold), err


def _run_cem_cube_task_subset(
    model: torch.nn.Module,
    task_items: list[dict],
    action_mean: np.ndarray,
    action_std: np.ndarray,
    device: torch.device,
    goal_offset: int,
    eval_budget: int,
    horizon: int,
    replan_every: int,
    num_samples: int,
    topk: int,
    n_iters: int,
    var_scale: float,
    isotropic: bool,
    t_seed: int,
    c_seed: int,
    independent_task_rng: bool,
    goal_source: str,
    img_size: int,
    distractor_cfg=None,
) -> list[dict]:
    """Run strict open-loop flat-L2 CEM on swm/OGBCube-v0 (env_type='single')."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    from jepa_wm.data.distractors import MovingShapesDistractor

    try:
        import mujoco
    except ImportError:
        mujoco = None  # type: ignore[assignment]

    model.eval()
    env_kwargs = dict(
        max_episode_steps=2 * eval_budget + 10,
        env_type="single",
        ob_type="states",
        multiview=False,
        width=224,
        height=224,
        visualize_info=False,
        terminate_at_goal=True,
        render_mode="rgb_array",
    )
    env = gym.make("swm/OGBCube-v0", **env_kwargs)
    goal_env = gym.make("swm/OGBCube-v0", **env_kwargs) if goal_source == "env_separate" else None

    act_mean = torch.from_numpy(action_mean).to(device=device, dtype=torch.float32)
    act_std = torch.from_numpy(action_std).to(device=device, dtype=torch.float32)
    act_low_np = np.asarray(env.action_space.low, dtype=np.float32)
    act_high_np = np.asarray(env.action_space.high, dtype=np.float32)
    act_min_norm = (torch.from_numpy(act_low_np).to(device) - act_mean) / act_std
    act_max_norm = (torch.from_numpy(act_high_np).to(device) - act_mean) / act_std

    shared_gen = torch.Generator(device=device)
    shared_gen.manual_seed(c_seed)

    def _make_gen(task_i: int, replan_i: int) -> torch.Generator:
        if not independent_task_rng:
            return shared_gen
        g = torch.Generator(device=device)
        g.manual_seed(c_seed * 100003 + task_i * 101 + replan_i)
        return g

    def _make_obs_gen(task_i: int, obs_key: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed((t_seed + 17) * 1000003 + task_i * 997 + (obs_key + 1) * 31)
        return g

    def _set_cube_sim_state(
        target_env,
        qpos: np.ndarray,
        qvel: np.ndarray,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None,
    ) -> None:
        uw = target_env.unwrapped
        uw.set_state(np.asarray(qpos, dtype=np.float64), np.asarray(qvel, dtype=np.float64))
        uw.set_target_pos(0, target_pos=np.asarray(target_pos, dtype=np.float64), target_quat=target_quat)
        if mujoco is not None and getattr(uw, "_model", None) is not None and getattr(uw, "_data", None) is not None:
            mujoco.mj_forward(uw._model, uw._data)
        if hasattr(uw, "post_step"):
            uw.post_step()

    def _read_cube_pos(target_env, info_dict: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        uw = target_env.unwrapped
        if getattr(uw, "_data", None) is not None and hasattr(uw, "_pinch_site_id"):
            try:
                eff = np.asarray(uw._data.site_xpos[uw._pinch_site_id], dtype=np.float64)[:3]
                blk = np.asarray(uw._data.joint("object_joint_0").qpos[:3], dtype=np.float64)
                return eff, blk
            except Exception:
                pass
        if isinstance(info_dict, dict):
            eff_k = "proprio/effector_pos" if "proprio/effector_pos" in info_dict else "proprio_effector_pos"
            blk_k = "privileged/block_0_pos" if "privileged/block_0_pos" in info_dict else "privileged_block_0_pos"
            if eff_k in info_dict and blk_k in info_dict:
                return (
                    np.asarray(info_dict[eff_k], dtype=np.float64)[:3],
                    np.asarray(info_dict[blk_k], dtype=np.float64)[:3],
                )
        return None

    def _render_rgb(target_env) -> np.ndarray:
        uw = target_env.unwrapped
        try:
            return uw.render()
        except Exception:
            return target_env.render()

    def _gray_to_tensor(x: torch.Tensor, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        if distractor_cfg is not None and distractor_cfg.mode != "none":
            if distractor_cfg.mode in ("moving_shapes", "both") and dist_params is not None:
                ms = MovingShapesDistractor(
                    num_shapes=distractor_cfg.num_shapes,
                    intensity=distractor_cfg.shape_intensity,
                    min_size=distractor_cfg.shape_min_size,
                    max_size=distractor_cfg.shape_max_size,
                    img_size=img_size,
                )
                x = ms.render_sequence(x, params=dist_params, t_offset=t_idx)
            if distractor_cfg.mode in ("gaussian", "both"):
                noise = torch.randn(x.shape, device=device, generator=gen_arg or shared_gen) * distractor_cfg.gaussian_std
                x = (x + noise).clamp(0.0, 1.0)
        return x.squeeze(1)

    def _obs_to_tensor(rgb_img: np.ndarray, t_idx: int, dist_params=None, gen_arg=None) -> torch.Tensor:
        g48 = rgb_to_gray_48(rgb_img[None], size=img_size)[0]
        x = torch.from_numpy(g48).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
        return _gray_to_tensor(x, t_idx=t_idx, dist_params=dist_params, gen_arg=gen_arg)

    records: list[dict] = []
    for item in task_items:
        task_i = int(item["task_i"])
        start_step = int(item["start_step"])
        goal_step = int(item["goal_step"])
        ep_id = int(item["ep_id"])
        demo_gid = int(item["demo_group_id"])
        init_state = np.asarray(item["init_state"], dtype=np.float64)
        goal_state = np.asarray(item["goal_state"], dtype=np.float64)
        init_qpos = np.asarray(item["init_qpos"], dtype=np.float64)
        init_qvel = np.asarray(item["init_qvel"], dtype=np.float64)
        goal_qpos = np.asarray(item["goal_qpos"], dtype=np.float64)
        goal_qvel = np.asarray(item["goal_qvel"], dtype=np.float64)
        goal_block_quat = (
            np.asarray(item["goal_block_quat"], dtype=np.float64)
            if item.get("goal_block_quat") is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        goal_pixel = item.get("goal_pixel", None)

        init_eff_pos = init_state[0:3]
        init_block_pos = init_state[5:8]
        goal_eff_pos = goal_state[0:3]
        goal_block_pos = goal_state[5:8]
        cube_displaced = bool(np.linalg.norm(goal_block_pos - init_block_pos) > 0.01)

        env.reset(seed=int(t_seed + task_i))

        task_dist_params_gen = _make_obs_gen(task_i, -1)
        dist_params = None
        if distractor_cfg is not None and distractor_cfg.mode in ("moving_shapes", "both"):
            ms = MovingShapesDistractor(
                num_shapes=distractor_cfg.num_shapes,
                intensity=distractor_cfg.shape_intensity,
                min_size=distractor_cfg.shape_min_size,
                max_size=distractor_cfg.shape_max_size,
                img_size=img_size,
            )
            dist_params = ms.sample_params(1, device=device, generator=task_dist_params_gen)

        goal_drift = 0.0
        goal_obs_gen = _make_obs_gen(task_i, 10000)
        if goal_source == "env_legacy":
            _set_cube_sim_state(env, goal_qpos, goal_qvel, goal_block_pos, goal_block_quat)
            pos_g = _read_cube_pos(env)
            if pos_g is not None:
                goal_drift = float(np.linalg.norm(pos_g[0] - goal_eff_pos) + np.linalg.norm(pos_g[1] - goal_block_pos))
            goal_rgb = _render_rgb(env)
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        elif goal_source == "env_separate":
            assert goal_env is not None
            goal_env.reset(seed=int(t_seed + task_i))
            _set_cube_sim_state(goal_env, goal_qpos, goal_qvel, goal_block_pos, goal_block_quat)
            pos_g = _read_cube_pos(goal_env)
            if pos_g is not None:
                goal_drift = float(np.linalg.norm(pos_g[0] - goal_eff_pos) + np.linalg.norm(pos_g[1] - goal_block_pos))
            goal_rgb = _render_rgb(goal_env)
            goal_tensor = _obs_to_tensor(goal_rgb, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)
        else:
            xg = torch.from_numpy(goal_pixel).to(device=device, dtype=torch.float32).view(1, 1, 1, img_size, img_size) / 255.0
            goal_tensor = _gray_to_tensor(xg, t_idx=goal_offset, dist_params=dist_params, gen_arg=goal_obs_gen)

        z_goal = model.encode(goal_tensor)[0]

        if goal_source == "env_separate":
            env.reset(seed=int(t_seed + task_i))
        _set_cube_sim_state(env, init_qpos, init_qvel, goal_block_pos, goal_block_quat)
        pos_i = _read_cube_pos(env)
        init_drift = (
            float(np.linalg.norm(pos_i[0] - init_eff_pos) + np.linalg.norm(pos_i[1] - init_block_pos))
            if pos_i is not None
            else 0.0
        )

        curr_rgb = _render_rgb(env)
        z_curr = model.encode(_obs_to_tensor(curr_rgb, t_idx=0, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, 0)))[0]
        z_prev = z_curr
        a_prev_norm = None
        has_prev = 0.0

        ever_ok = False
        final_ok = False
        final_blk_err = float("inf")
        final_eff_err = float("inf")
        first_success_step = -1
        total_clip_count = 0
        total_act_dims = 0
        plan1_pred_cost = float("nan")
        plan1_real_cost = float("nan")
        plan1_pred_vs_enc = float("nan")
        plan1_pred_vs_enc_z25 = float("nan")

        step_t = 0
        replan_i = 0
        while step_t < eval_budget:
            rem = eval_budget - step_t
            plan_h = min(horizon, rem)
            plan_gen = _make_gen(task_i, replan_i)
            plan_norm, plan_cost = plan_cem_flat_l2(
                model=model,
                z_curr=z_curr,
                z_prev=z_prev,
                z_goal=z_goal,
                a_prev=a_prev_norm,
                has_prev=has_prev,
                horizon=plan_h,
                action_dim=len(act_low_np),
                num_samples=num_samples,
                topk=topk,
                n_iters=n_iters,
                var_scale=var_scale,
                isotropic=isotropic,
                action_min=act_min_norm,
                action_max=act_max_norm,
                generator=plan_gen,
            )
            if replan_i == 0:
                plan1_pred_cost = float(plan_cost)
                p1_roll, _ = model.rollout_from_latents(
                    z_curr=z_curr.unsqueeze(0),
                    z_prev=z_prev.unsqueeze(0),
                    actions=plan_norm.unsqueeze(0),
                    a_prev_init=None if a_prev_norm is None else a_prev_norm.unsqueeze(0),
                    has_prev_init=has_prev,
                )
            else:
                p1_roll = None

            exec_steps = min(replan_every, rem, plan_h)
            prev_step_z = z_curr
            prev_boundary_z = None
            terminated = False
            truncated = False
            for k in range(exec_steps):
                a_norm_k = plan_norm[k]
                a_env_raw = (a_norm_k * act_std + act_mean).cpu().numpy()
                clipped = (a_env_raw < act_low_np) | (a_env_raw > act_high_np)
                total_clip_count += int(clipped.sum())
                total_act_dims += int(a_env_raw.size)
                a_env = np.clip(a_env_raw, act_low_np, act_high_np)
                _obs, _, terminated, truncated, info = env.step(a_env)
                step_t += 1

                pos_now = _read_cube_pos(env, info if isinstance(info, dict) else None)
                if pos_now is None:
                    raise KeyError("Could not read effector/block positions from OGBCube-v0 step output.")
                curr_eff_pos, curr_blk_pos = pos_now
                ok_pos, blk_err = check_cube_success(curr_blk_pos, goal_block_pos)
                eff_err = float(np.linalg.norm(curr_eff_pos - goal_eff_pos))
                ok = bool(ok_pos)
                if ok and first_success_step < 0:
                    first_success_step = int(step_t)
                    ever_ok = True
                final_ok = ok
                final_blk_err = blk_err
                final_eff_err = eff_err

                done_now = bool(terminated or truncated or ok)
                need_real_end = replan_i == 0 and p1_roll is not None and (k == exec_steps - 1 or done_now)
                need_next_curr = (step_t < eval_budget) and not done_now and (k == exec_steps - 1)
                need_prev_boundary = (step_t < eval_budget) and not done_now and (exec_steps >= 2) and (k == exec_steps - 2)

                step_z = None
                if need_real_end or need_next_curr or need_prev_boundary:
                    obs_rgb = _render_rgb(env)
                    obs_t = _obs_to_tensor(obs_rgb, t_idx=step_t, dist_params=dist_params, gen_arg=_make_obs_gen(task_i, step_t))
                    step_z = model.encode(obs_t)[0]

                if need_real_end and p1_roll is not None and step_z is not None:
                    z_pred_exec = p1_roll[0, k]
                    plan1_real_cost = float((step_z - z_goal).pow(2).sum().item())
                    plan1_pred_vs_enc = float((z_pred_exec - step_z).norm().item())
                    if not (math.isfinite(plan1_real_cost) and math.isfinite(plan1_pred_vs_enc)):
                        raise ValueError(
                            f"Non-finite latent prediction metrics at task {task_i} step {step_t}: "
                            f"real_cost={plan1_real_cost}, pred_vs_enc={plan1_pred_vs_enc}"
                        )
                    if step_t == 25 and k == 24:
                        plan1_pred_vs_enc_z25 = plan1_pred_vs_enc

                if need_prev_boundary and step_z is not None:
                    prev_boundary_z = step_z

                if need_next_curr and step_z is not None:
                    if exec_steps == 1:
                        z_prev = prev_step_z
                        has_prev = 1.0
                    elif prev_boundary_z is not None:
                        z_prev = prev_boundary_z
                        has_prev = 1.0
                    else:
                        z_prev = step_z
                        has_prev = 0.0
                    z_curr = step_z
                    a_prev_norm = a_norm_k
                if done_now:
                    break
            replan_i += 1
            if terminated or truncated or final_ok:
                break

        plan1_ok = bool(ever_ok and 1 <= first_success_step <= horizon)
        records.append(
            {
                "task_i": task_i,
                "ep_id": ep_id,
                "demo_group_id": demo_gid,
                "start_step": start_step,
                "goal_step": goal_step,
                "cube_displaced_gt_1cm": cube_displaced,
                "success_final": bool(final_ok),
                "success_ever": bool(ever_ok),
                "plan1_success": plan1_ok,
                "first_success_step": int(first_success_step),
                "actual_executed_steps": int(step_t),
                "block_pos_err_cm": round(final_blk_err * 100.0, 3),
                "effector_pos_err_cm": round(final_eff_err * 100.0, 3),
                "predicted_terminal_cost": round(plan1_pred_cost, 5) if np.isfinite(plan1_pred_cost) else None,
                "real_terminal_latent_cost": round(plan1_real_cost, 5) if np.isfinite(plan1_real_cost) else None,
                "pred_vs_enc_exec_l2": round(plan1_pred_vs_enc, 5) if np.isfinite(plan1_pred_vs_enc) else None,
                "pred_vs_enc_z25_l2": round(plan1_pred_vs_enc_z25, 5) if np.isfinite(plan1_pred_vs_enc_z25) else None,
                "action_clip_frac": round(total_clip_count / float(max(total_act_dims, 1)), 4),
                "goal_state_drift": round(goal_drift, 5),
                "init_state_drift": round(init_drift, 5),
                "_raw_blk_err_cm": float(final_blk_err * 100.0),
                "_raw_eff_err_cm": float(final_eff_err * 100.0),
                "_raw_goal_drift": float(goal_drift),
                "_raw_init_drift": float(init_drift),
                "_raw_pve_exec": float(plan1_pred_vs_enc) if np.isfinite(plan1_pred_vs_enc) else None,
                "_raw_pve_z25": float(plan1_pred_vs_enc_z25) if np.isfinite(plan1_pred_vs_enc_z25) else None,
            }
        )

    env.close()
    if goal_env is not None:
        goal_env.close()
    return records


def _cem_cube_worker_entry(payload: dict) -> list[dict]:
    """Spawned worker entrypoint for parallel task-sharded OGBench-Cube CEM evaluation."""
    from jepa_wm.config import DistractorConfig, ModelConfig
    from jepa_wm.models.world_model import JEPAWorldModel

    device = torch.device(payload["device_str"])
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
    mcfg = ModelConfig(**payload["model_cfg_dict"])
    model = JEPAWorldModel(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    dcfg_dict = payload["distractor_cfg_dict"]
    dcfg = DistractorConfig(**dcfg_dict) if dcfg_dict is not None else None
    with torch.no_grad():
        return _run_cem_cube_task_subset(
            model=model,
            task_items=payload["task_items"],
            action_mean=payload["action_mean"],
            action_std=payload["action_std"],
            device=device,
            goal_offset=payload["goal_offset"],
            eval_budget=payload["eval_budget"],
            horizon=payload["horizon"],
            replan_every=payload["replan_every"],
            num_samples=payload["num_samples"],
            topk=payload["topk"],
            n_iters=payload["n_iters"],
            var_scale=payload["var_scale"],
            isotropic=payload["isotropic"],
            t_seed=payload["t_seed"],
            c_seed=payload["c_seed"],
            independent_task_rng=True,
            goal_source=payload["goal_source"],
            img_size=payload["img_size"],
            distractor_cfg=dcfg,
        )


@torch.no_grad()
def evaluate_cem_cube(
    model: torch.nn.Module,
    dataset: PushTSequenceDataset,
    device: torch.device,
    num_tasks: int = 50,
    goal_offset: int = 25,
    eval_budget: int = 50,
    horizon: int = 25,
    replan_every: int = 25,
    num_samples: int = 300,
    topk: int = 30,
    n_iters: int = 30,
    var_scale: float = 1.0,
    isotropic: bool = True,
    seed: int = 42,
    task_seed: int | None = None,
    cem_seed: int | None = None,
    independent_task_rng: bool = True,
    goal_source: str = "env_legacy",
    img_size: int = 48,
    distractor_cfg=None,
    num_workers: int = 1,
) -> dict:
    """Evaluate closed-budget strict open-loop flat-L2 CEM on swm/OGBCube-v0 tasks."""
    if goal_source not in ("env_legacy", "env_separate", "dataset"):
        raise ValueError(f"Unknown goal_source: {goal_source}")
    if dataset.ep_qpos is None or dataset.ep_qvel is None:
        raise ValueError("evaluate_cem_cube requires dataset with 'qpos' and 'qvel' arrays.")

    t_seed = seed if task_seed is None else int(task_seed)
    c_seed = seed if cem_seed is None else int(cem_seed)
    model.eval()
    tasks = sample_eval_tasks(dataset, num_tasks=num_tasks, goal_offset=goal_offset, seed=t_seed)

    ep_qpos = dataset.ep_qpos
    ep_qvel = dataset.ep_qvel
    ep_bquat = dataset.ep_block_quat

    t0 = time.time()
    all_items: list[dict] = []
    for task_i, (local_ep, start_step, goal_step) in enumerate(tasks):
        demo_gid = -1
        if getattr(dataset, "group_ids", None) is not None and dataset.group_ids is not None:
            ep_s, _ = dataset.ep_slices[local_ep]
            demo_gid = int(dataset.group_ids[ep_s])
        item = {
            "task_i": int(task_i),
            "ep_id": int(dataset.ep_ids[local_ep]),
            "demo_group_id": demo_gid,
            "start_step": int(start_step),
            "goal_step": int(goal_step),
            "init_state": dataset.ep_states[local_ep][start_step].astype(np.float64),
            "goal_state": dataset.ep_states[local_ep][goal_step].astype(np.float64),
            "init_qpos": ep_qpos[local_ep][start_step].astype(np.float64),
            "init_qvel": ep_qvel[local_ep][start_step].astype(np.float64),
            "goal_qpos": ep_qpos[local_ep][goal_step].astype(np.float64),
            "goal_qvel": ep_qvel[local_ep][goal_step].astype(np.float64),
            "goal_block_quat": (
                ep_bquat[local_ep][goal_step].astype(np.float64)
                if ep_bquat is not None
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
        }
        if goal_source == "dataset":
            item["goal_pixel"] = dataset.ep_pixels[local_ep][goal_step].copy()
        all_items.append(item)

    if int(num_workers) > 1:
        if not independent_task_rng:
            raise ValueError("Parallel CEM evaluation (num_workers > 1) requires independent_task_rng=True.")
        import multiprocessing as mp
        from dataclasses import asdict

        n_w = min(int(num_workers), len(all_items))
        shards = [all_items[w::n_w] for w in range(n_w)]
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        mcfg_dict = asdict(model.cfg)
        dcfg_dict = asdict(distractor_cfg) if distractor_cfg is not None else None
        payloads = [
            {
                "task_items": shard,
                "model_cfg_dict": mcfg_dict,
                "model_state_dict": cpu_sd,
                "action_mean": dataset.action_mean.copy(),
                "action_std": dataset.action_std.copy(),
                "device_str": str(device),
                "goal_offset": goal_offset,
                "eval_budget": eval_budget,
                "horizon": horizon,
                "replan_every": replan_every,
                "num_samples": num_samples,
                "topk": topk,
                "n_iters": n_iters,
                "var_scale": var_scale,
                "isotropic": isotropic,
                "t_seed": t_seed,
                "c_seed": c_seed,
                "goal_source": goal_source,
                "img_size": img_size,
                "distractor_cfg_dict": dcfg_dict,
            }
            for shard in shards
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            shard_results = pool.map(_cem_cube_worker_entry, payloads)
        merged = [r for sr in shard_results for r in sr]
        merged.sort(key=lambda r: int(r["task_i"]))
    else:
        merged = _run_cem_cube_task_subset(
            model=model,
            task_items=all_items,
            action_mean=dataset.action_mean,
            action_std=dataset.action_std,
            device=device,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            horizon=horizon,
            replan_every=replan_every,
            num_samples=num_samples,
            topk=topk,
            n_iters=n_iters,
            var_scale=var_scale,
            isotropic=isotropic,
            t_seed=t_seed,
            c_seed=c_seed,
            independent_task_rng=independent_task_rng,
            goal_source=goal_source,
            img_size=img_size,
            distractor_cfg=distractor_cfg,
        )

    successes_final = sum(int(r["success_final"]) for r in merged)
    successes_ever = sum(int(r["success_ever"]) for r in merged)
    plan1_successes = sum(int(r["plan1_success"]) for r in merged)
    disp_recs = [r for r in merged if r["cube_displaced_gt_1cm"]]
    stat_recs = [r for r in merged if not r["cube_displaced_gt_1cm"]]
    disp_ok = sum(int(r["success_final"]) for r in disp_recs)
    stat_ok = sum(int(r["success_final"]) for r in stat_recs)

    blk_errs = [r["_raw_blk_err_cm"] for r in merged]
    eff_errs = [r["_raw_eff_err_cm"] for r in merged]
    goal_drifts = [r["_raw_goal_drift"] for r in merged]
    init_drifts = [r["_raw_init_drift"] for r in merged]
    pred_enc_exec_l2s = [r["_raw_pve_exec"] for r in merged if r["_raw_pve_exec"] is not None]
    pred_enc_z25_l2s = [r["_raw_pve_z25"] for r in merged if r["_raw_pve_z25"] is not None]

    task_records = [{k: v for k, v in r.items() if not k.startswith("_raw_")} for r in merged]
    elapsed = time.time() - t0
    cluster_ci = demo_cluster_bootstrap_ci(task_records, n_boot=2000, seed=t_seed)
    return {
        "env_name": "cube",
        "num_tasks": num_tasks,
        "task_seed": t_seed,
        "cem_seed": c_seed,
        "independent_task_rng": independent_task_rng,
        "independent_rng": independent_task_rng,
        "goal_source": goal_source,
        "isotropic": isotropic,
        "horizon": horizon,
        "replan_every": replan_every,
        "eval_budget": eval_budget,
        "num_samples": num_samples,
        "topk": topk,
        "n_iters": n_iters,
        "success_final_count": successes_final,
        "success_final_rate": successes_final / float(num_tasks),
        "success_ever_count": successes_ever,
        "success_ever_rate": successes_ever / float(num_tasks),
        "plan1_success_count": plan1_successes,
        "plan1_success_rate": plan1_successes / float(num_tasks),
        "displaced_cube_task_count": len(disp_recs),
        "displaced_cube_success_count": disp_ok,
        "displaced_cube_success_rate": (disp_ok / float(len(disp_recs))) if disp_recs else None,
        "stationary_cube_task_count": len(stat_recs),
        "stationary_cube_success_count": stat_ok,
        "stationary_cube_success_rate": (stat_ok / float(len(stat_recs))) if stat_recs else None,
        "cluster_bootstrap_95ci": cluster_ci,
        "mean_block_pos_err_cm": float(np.mean(blk_errs)),
        "median_block_pos_err_cm": float(np.median(blk_errs)),
        "mean_effector_pos_err_cm": float(np.mean(eff_errs)),
        "mean_goal_drift": float(np.mean(goal_drifts)),
        "mean_init_drift": float(np.mean(init_drifts)),
        "mean_pred_vs_enc_exec_l2": float(np.mean(pred_enc_exec_l2s)) if pred_enc_exec_l2s else None,
        "mean_pred_vs_enc_z25_l2": float(np.mean(pred_enc_z25_l2s)) if pred_enc_z25_l2s else None,
        "elapsed_sec": round(elapsed, 2),
        "tasks": task_records,
    }
