"""Convert official LeWM OGBench-Cube HDF5 dataset to 48x48 grayscale NPZ.

Also supports generating independent OOD episodes via swm/OGBCube-v0 and
running a physics & pixel replay audit against the live MuJoCo simulator.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from jepa_wm.data.dataset import make_episode_splits
from jepa_wm.data.prepare_pusht import rgb_to_gray_48
from jepa_wm.data.prepare_tworoom import _reconstruct_ep_step


def _get_h5_array(f: Any, candidates: tuple[str, ...]) -> np.ndarray:
    for k in candidates:
        if k in f:
            return np.asarray(f[k][:], dtype=np.float32)
    raise KeyError(f"None of keys {candidates} found in HDF5 keys {list(f.keys())}")


def convert_cube_h5_to_npz(
    h5_path: str | Path,
    out_path: str | Path,
    img_size: int = 48,
    train_frac: float = 0.80,
    probe_frac: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect and convert LeWM OGBench-Cube HDF5 file to compact 48x48 grayscale NPZ."""
    import h5py

    try:
        import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
    except ImportError:
        print("Warning: hdf5plugin not installed; compressed HDF5 datasets may fail to decode.")

    h5_path = Path(h5_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        print(f"HDF5 keys: {keys}")
        for k in keys:
            ds = f[k]
            if hasattr(ds, "shape"):
                print(f"  {k}: shape={ds.shape}, dtype={ds.dtype}")

        px_key = "pixels" if "pixels" in f else "obs"
        act_key = "action" if "action" in f else "actions"

        px_ds = f[px_key]
        n = int(f[act_key].shape[0])
        _ = px_ds[0]
        _ = px_ds[n // 2]
        _ = px_ds[n - 1]
        print(f"Verified HDF5 read access across {n} frames. Converting to {img_size}x{img_size} grayscale...")

        pixels_out = np.empty((n, img_size, img_size), dtype=np.uint8)
        chunk = 2048
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            pixels_out[s:e] = rgb_to_gray_48(px_ds[s:e], size=img_size, batch_size=chunk)
            if (s // chunk) % 50 == 0 or e == n:
                print(f"  processed {e}/{n} frames")

        actions = np.asarray(f[act_key][:], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[:, None]

        eff_pos = _get_h5_array(f, ("proprio_effector_pos", "proprio/effector_pos"))[:, :3]
        eff_yaw = _get_h5_array(f, ("proprio_effector_yaw", "proprio/effector_yaw")).reshape(n, -1)[:, :1]
        grip = _get_h5_array(f, ("proprio_gripper_opening", "proprio/gripper_opening")).reshape(n, -1)[:, :1]
        blk_pos = _get_h5_array(f, ("privileged_block_0_pos", "privileged/block_0_pos"))[:, :3]
        blk_yaw = _get_h5_array(f, ("privileged_block_0_yaw", "privileged/block_0_yaw")).reshape(n, -1)[:, :1]
        block_quat = _get_h5_array(f, ("privileged_block_0_quat", "privileged/block_0_quat"))[:, :4]
        qpos = _get_h5_array(f, ("qpos",))
        qvel = _get_h5_array(f, ("qvel",))

        # 9-dim physical state: [eff_x, eff_y, eff_z, eff_yaw, grip, blk_x, blk_y, blk_z, blk_yaw]
        states = np.concatenate([eff_pos, eff_yaw, grip, blk_pos, blk_yaw], axis=-1).astype(np.float32)

        episode_idx, step_idx = _reconstruct_ep_step(f, n)

        actions = np.nan_to_num(actions, nan=0.0)
        states = np.nan_to_num(states, nan=0.0)
        qpos = np.nan_to_num(qpos, nan=0.0)
        qvel = np.nan_to_num(qvel, nan=0.0)
        block_quat = np.nan_to_num(block_quat, nan=0.0)

        # Episode length statistics
        uniq_eps, ep_counts = np.unique(episode_idx, return_counts=True)
        n_eps = int(len(uniq_eps))
        n_ge_34 = int((ep_counts >= 34).sum())
        n_ge_26 = int((ep_counts >= 26).sum())
        ep_len_stats = {
            "num_episodes": n_eps,
            "min": int(ep_counts.min()),
            "p10": float(np.percentile(ep_counts, 10)),
            "median": float(np.median(ep_counts)),
            "p90": float(np.percentile(ep_counts, 90)),
            "max": int(ep_counts.max()),
            "count_ge_34": n_ge_34,
            "frac_ge_34": round(float(n_ge_34) / float(max(n_eps, 1)), 4),
            "count_ge_26": n_ge_26,
            "frac_ge_26": round(float(n_ge_26) / float(max(n_eps, 1)), 4),
        }
        print("Episode length stats:", ep_len_stats)

        start_mask = step_idx == 0
        s0_ep = episode_idx[start_mask]
        s0_st = states[start_mask]
        s0_keys = [tuple(np.round(x, 4).tolist()) for x in s0_st]
        n_unique_init = int(len(set(s0_keys))) if s0_keys else 0
        print(f"Episode starts: {int(start_mask.sum())}, unique rounded init states: {n_unique_init}")

        max_ep = int(episode_idx.max()) + 1
        lut = np.full(max_ep, -1, dtype=np.int64)
        if len(s0_ep) > 0 and n_unique_init < len(s0_ep):
            key_to_gid = {k: i for i, k in enumerate(sorted(set(s0_keys)))}
            for e, k in zip(s0_ep.tolist(), s0_keys):
                lut[int(e)] = key_to_gid[k]
            group_source = "rounded_init_state_4dp"
        else:
            for i, e in enumerate(uniq_eps.tolist()):
                lut[int(e)] = i
            group_source = "unique_episode_id"
        next_gid = int(lut.max()) + 1
        for e in uniq_eps.tolist():
            if lut[int(e)] < 0:
                lut[int(e)] = next_gid
                next_gid += 1
        group_ids = lut[episode_idx]

        train_eps, probe_eps, val_eps = make_episode_splits(
            episode_idx, train_frac=train_frac, probe_frac=probe_frac, seed=seed, group_ids=group_ids
        )
        tr_g = set(group_ids[np.isin(episode_idx, train_eps)].tolist())
        pr_g = set(group_ids[np.isin(episode_idx, probe_eps)].tolist())
        va_g = set(group_ids[np.isin(episode_idx, val_eps)].tolist())
        if (tr_g & pr_g) or (tr_g & va_g) or (pr_g & va_g):
            raise ValueError(
                f"Demo group overlap detected! tr&pr={len(tr_g & pr_g)}, tr&va={len(tr_g & va_g)}, pr&va={len(pr_g & va_g)}"
            )

        # Save raw 224x224 RGB frames for first 10 val episodes at step 0 for full-res audit
        audit_ep_ids = []
        audit_rgb224 = []
        for ep_id in val_eps.tolist():
            if len(audit_ep_ids) >= 10:
                break
            idx0 = np.flatnonzero((episode_idx == ep_id) & (step_idx == 0))
            if len(idx0) > 0:
                audit_ep_ids.append(int(ep_id))
                audit_rgb224.append(np.asarray(px_ds[int(idx0[0])], dtype=np.uint8))
        if audit_ep_ids:
            audit_rgb_path = out_path.with_name("cube_audit_rgb224.npz")
            np.savez(
                audit_rgb_path,
                ep_ids=np.asarray(audit_ep_ids, dtype=np.int64),
                rgb224=np.stack(audit_rgb224, axis=0),
            )
            print(f"Saved {len(audit_ep_ids)} raw RGB audit frames to {audit_rgb_path}")

    # Compute action stats STRICTLY on train split (zero leakage!)
    train_mask = np.isin(episode_idx, train_eps)
    valid_act = actions[train_mask]
    valid_act = valid_act[~np.isnan(valid_act).any(axis=1)]
    action_mean = valid_act.mean(axis=0).astype(np.float32)
    action_std = np.maximum(valid_act.std(axis=0).astype(np.float32), 1e-6)

    np.savez(
        out_path,
        pixels=pixels_out,
        actions=actions,
        states=states,
        qpos=qpos,
        qvel=qvel,
        block_quat=block_quat,
        episode_idx=episode_idx,
        step_idx=step_idx,
        source_demo_id=group_ids,
        train_episodes=train_eps,
        probe_episodes=probe_eps,
        val_episodes=val_eps,
        action_mean=action_mean,
        action_std=action_std,
        env_name=np.array("cube"),
    )

    summary = {
        "env_name": "cube",
        "out_path": str(out_path),
        "state_source": "eff_pos(3)+eff_yaw(1)+grip(1)+blk_pos(3)+blk_yaw(1)",
        "group_source": group_source,
        "num_frames": int(n),
        "num_episodes": n_eps,
        "unique_init_states": n_unique_init,
        "episode_lengths": ep_len_stats,
        "train_episodes": int(len(train_eps)),
        "probe_episodes": int(len(probe_eps)),
        "val_episodes": int(len(val_eps)),
        "train_groups": int(len(tr_g)),
        "probe_groups": int(len(pr_g)),
        "val_groups": int(len(va_g)),
        "state_dim": int(states.shape[1]),
        "qpos_dim": int(qpos.shape[1]),
        "qvel_dim": int(qvel.shape[1]),
        "state_min": states.min(axis=0).tolist(),
        "state_max": states.max(axis=0).tolist(),
        "action_dim": int(actions.shape[1]),
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
        "file_size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print("Saved summary:", json.dumps(summary, indent=2))
    return summary


def generate_cube_ood_episodes(
    out_path: str | Path,
    num_episodes: int = 256,
    ep_len: int = 60,
    img_size: int = 48,
    seed: int = 12345,
) -> dict[str, Any]:
    """Generate completely independent OOD OGBench-Cube episodes via swm/OGBCube-v0."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    env = gym.make(
        "swm/OGBCube-v0",
        max_episode_steps=ep_len + 10,
        env_type="single",
        ob_type="states",
        multiview=False,
        width=224,
        height=224,
        visualize_info=False,
        terminate_at_goal=False,
        render_mode="rgb_array",
    )
    unwrapped = env.unwrapped
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)

    all_px, all_act, all_st = [], [], []
    all_qpos, all_qvel, all_bquat = [], [], []
    all_ep, all_step = [], []

    for ep in range(num_episodes):
        env.reset(seed=int(seed + ep))
        unwrapped.post_step()
        heuristic_mode = (ep % 2) == 0
        goal_xyz = np.array(
            [rng.uniform(0.32, 0.53), rng.uniform(-0.25, 0.25), rng.uniform(0.02, 0.16)],
            dtype=np.float32,
        )
        momentum = rng.uniform(-1.0, 1.0, size=(5,)).astype(np.float32)

        for t in range(ep_len):
            raw_img = unwrapped.render()
            px48 = rgb_to_gray_48(raw_img[None], size=img_size)[0]
            ob_info = unwrapped.compute_ob_info()
            eff_pos = np.asarray(ob_info["proprio/effector_pos"], dtype=np.float32)[:3]
            eff_yaw = np.asarray(ob_info["proprio/effector_yaw"], dtype=np.float32).reshape(-1)[:1]
            grip = np.asarray(ob_info["proprio/gripper_opening"], dtype=np.float32).reshape(-1)[:1]
            blk_pos = np.asarray(ob_info["privileged/block_0_pos"], dtype=np.float32)[:3]
            blk_yaw = np.asarray(ob_info["privileged/block_0_yaw"], dtype=np.float32).reshape(-1)[:1]
            bquat = np.asarray(ob_info["privileged/block_0_quat"], dtype=np.float32)[:4]
            qpos = np.asarray(ob_info["qpos"], dtype=np.float32)
            qvel = np.asarray(ob_info["qvel"], dtype=np.float32)
            state = np.concatenate([eff_pos, eff_yaw, grip, blk_pos, blk_yaw], axis=-1)

            if heuristic_mode:
                if t < 15:
                    target_pos = blk_pos + np.array([0.0, 0.0, 0.02], dtype=np.float32)
                    g_cmd = -0.8
                elif t < 25:
                    target_pos = blk_pos
                    g_cmd = 0.8
                else:
                    target_pos = goal_xyz
                    g_cmd = 0.8
                delta = (target_pos - eff_pos) * 12.0
                yaw_cmd = float(rng.normal(0.0, 0.25))
                raw_a = np.array([delta[0], delta[1], delta[2], yaw_cmd, g_cmd], dtype=np.float32)
                jitter = rng.normal(0.0, 0.20, size=(5,)).astype(np.float32)
                action = np.clip(raw_a + jitter, low, high).astype(np.float32)
            else:
                momentum = 0.75 * momentum + 0.25 * rng.uniform(-1.0, 1.0, size=(5,)).astype(np.float32)
                action = np.clip(momentum * 1.4, low, high).astype(np.float32)

            all_px.append(px48)
            all_act.append(action)
            all_st.append(state)
            all_qpos.append(qpos)
            all_qvel.append(qvel)
            all_bquat.append(bquat)
            all_ep.append(ep)
            all_step.append(t)

            _obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break

    env.close()

    pixels = np.stack(all_px, axis=0).astype(np.uint8)
    actions = np.stack(all_act, axis=0).astype(np.float32)
    states = np.stack(all_st, axis=0).astype(np.float32)
    qpos_arr = np.stack(all_qpos, axis=0).astype(np.float32)
    qvel_arr = np.stack(all_qvel, axis=0).astype(np.float32)
    bquat_arr = np.stack(all_bquat, axis=0).astype(np.float32)
    episode_idx = np.asarray(all_ep, dtype=np.int64)
    step_idx = np.asarray(all_step, dtype=np.int64)
    ep_ids = np.unique(episode_idx)

    np.savez(
        out_path,
        pixels=pixels,
        actions=actions,
        states=states,
        qpos=qpos_arr,
        qvel=qvel_arr,
        block_quat=bquat_arr,
        episode_idx=episode_idx,
        step_idx=step_idx,
        source_demo_id=episode_idx.copy(),
        val_episodes=ep_ids,
        action_mean=actions.mean(axis=0).astype(np.float32),
        action_std=np.maximum(actions.std(axis=0).astype(np.float32), 1e-6),
        env_name=np.array("cube"),
    )
    summary = {
        "env_name": "cube",
        "out_path": str(out_path),
        "num_frames": int(len(pixels)),
        "num_episodes": int(len(ep_ids)),
        "file_size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    print("Generated OOD summary:", summary)
    return summary


def audit_cube_physics(
    npz_path: str | Path,
    out_json_path: str | Path,
    num_episodes: int = 10,
    horizon: int = 25,
    img_size: int = 48,
) -> dict[str, Any]:
    """Audit split disjointness, set_state drift, 25-step open-loop replay, and 48x48 + 224x224 pixel match."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import mujoco
    import stable_worldmodel  # noqa: F401

    npz_path = Path(npz_path)
    raw = np.load(npz_path, allow_pickle=False)
    episode_idx = raw["episode_idx"].astype(np.int64).reshape(-1)
    step_idx = raw["step_idx"].astype(np.int64).reshape(-1)
    pixels = raw["pixels"]
    actions = raw["actions"].astype(np.float32)
    states = raw["states"].astype(np.float32)
    qpos_all = raw["qpos"].astype(np.float32)
    qvel_all = raw["qvel"].astype(np.float32)
    group_ids = raw["source_demo_id"].astype(np.int64).reshape(-1)

    tr_eps = raw["train_episodes"].astype(np.int64)
    pr_eps = raw["probe_episodes"].astype(np.int64)
    va_eps = raw["val_episodes"].astype(np.int64)
    tr_g = set(group_ids[np.isin(episode_idx, tr_eps)].tolist())
    pr_g = set(group_ids[np.isin(episode_idx, pr_eps)].tolist())
    va_g = set(group_ids[np.isin(episode_idx, va_eps)].tolist())

    overlap = {
        "train_probe": len(tr_g & pr_g),
        "train_val": len(tr_g & va_g),
        "probe_val": len(pr_g & va_g),
    }

    rgb224_map: dict[int, np.ndarray] = {}
    audit_rgb_path = npz_path.with_name("cube_audit_rgb224.npz")
    if audit_rgb_path.exists():
        rgb_raw = np.load(audit_rgb_path, allow_pickle=False)
        for eid, img in zip(rgb_raw["ep_ids"].tolist(), rgb_raw["rgb224"]):
            rgb224_map[int(eid)] = img

    env = gym.make(
        "swm/OGBCube-v0",
        max_episode_steps=120,
        env_type="single",
        ob_type="states",
        multiview=False,
        width=224,
        height=224,
        visualize_info=False,
        terminate_at_goal=False,
        render_mode="rgb_array",
    )
    unwrapped = env.unwrapped

    checked = []
    diag_alt: dict[str, float] | None = None
    for ep_id in va_eps.tolist():
        if len(checked) >= num_episodes:
            break
        mask = episode_idx == ep_id
        st_ep = states[mask]
        qp_ep = qpos_all[mask]
        qv_ep = qvel_all[mask]
        act_ep = actions[mask]
        px_ep = pixels[mask]
        step_ep = step_idx[mask]
        order = np.argsort(step_ep)
        st_ep, qp_ep, qv_ep = st_ep[order], qp_ep[order], qv_ep[order]
        act_ep, px_ep, step_ep = act_ep[order], px_ep[order], step_ep[order]
        if len(st_ep) < horizon + 2 or not bool(np.all(step_ep[: horizon + 1] == np.arange(horizon + 1))):
            continue

        env.reset(seed=42 + len(checked))
        unwrapped.set_state(qp_ep[0].astype(np.float64), qv_ep[0].astype(np.float64))
        mujoco.mj_forward(unwrapped._model, unwrapped._data)
        unwrapped.post_step()

        eff_after = np.asarray(unwrapped._data.site_xpos[unwrapped._pinch_site_id], dtype=np.float64)[:3]
        blk_after = np.asarray(unwrapped._data.joint("object_joint_0").qpos[:3], dtype=np.float64)
        init_drift = float(
            np.linalg.norm(eff_after - st_ep[0, :3].astype(np.float64))
            + np.linalg.norm(blk_after - st_ep[0, 5:8].astype(np.float64))
        )

        rgb0_env = unwrapped.render()
        px0_env = rgb_to_gray_48(rgb0_env[None], size=img_size)[0]
        px0_mae = float(np.mean(np.abs(px0_env.astype(np.float32) - px_ep[0].astype(np.float32))))
        rgb224_mae = (
            float(np.mean(np.abs(rgb0_env.astype(np.float32) - rgb224_map[int(ep_id)].astype(np.float32))))
            if int(ep_id) in rgb224_map
            else None
        )

        # If pixel mismatch >= 2.0 on first episode, record diagnostic comparison with camera='front' and ob_type='pixels'
        if px0_mae >= 2.0 and diag_alt is None:
            diag_alt = {}
            for cam in ("front_pixels", "front"):
                try:
                    g_alt = rgb_to_gray_48(unwrapped.render(camera=cam)[None], size=img_size)[0]
                    diag_alt[f"states_{cam}_mae_u8"] = round(
                        float(np.mean(np.abs(g_alt.astype(np.float32) - px_ep[0].astype(np.float32)))), 4
                    )
                except Exception as exc:
                    diag_alt[f"states_{cam}_err"] = str(exc)  # type: ignore[assignment]
            try:
                env_px = gym.make(
                    "swm/OGBCube-v0",
                    max_episode_steps=120,
                    env_type="single",
                    ob_type="pixels",
                    multiview=False,
                    width=224,
                    height=224,
                    visualize_info=False,
                    terminate_at_goal=False,
                    render_mode="rgb_array",
                )
                env_px.reset(seed=42)
                env_px.unwrapped.set_state(qp_ep[0].astype(np.float64), qv_ep[0].astype(np.float64))
                mujoco.mj_forward(env_px.unwrapped._model, env_px.unwrapped._data)
                env_px.unwrapped.post_step()
                for cam in ("front_pixels", "front"):
                    g_alt = rgb_to_gray_48(env_px.unwrapped.render(camera=cam)[None], size=img_size)[0]
                    diag_alt[f"pixels_{cam}_mae_u8"] = round(
                        float(np.mean(np.abs(g_alt.astype(np.float32) - px_ep[0].astype(np.float32)))), 4
                    )
                env_px.close()
            except Exception as exc:
                diag_alt["pixels_err"] = str(exc)  # type: ignore[assignment]

        for t in range(horizon):
            env.step(act_ep[t])

        eff_25 = np.asarray(unwrapped._data.site_xpos[unwrapped._pinch_site_id], dtype=np.float64)[:3]
        blk_25 = np.asarray(unwrapped._data.joint("object_joint_0").qpos[:3], dtype=np.float64)
        replay_eff_25 = float(np.linalg.norm(eff_25 - st_ep[horizon, :3].astype(np.float64)))
        replay_blk_25 = float(np.linalg.norm(blk_25 - st_ep[horizon, 5:8].astype(np.float64)))
        rgb25_env = unwrapped.render()
        px25_env = rgb_to_gray_48(rgb25_env[None], size=img_size)[0]
        px25_mae = float(np.mean(np.abs(px25_env.astype(np.float32) - px_ep[horizon].astype(np.float32))))

        checked.append(
            {
                "ep_id": int(ep_id),
                "init_drift_m": round(init_drift, 6),
                "replay_eff_err_25_m": round(replay_eff_25, 6),
                "replay_blk_err_25_m": round(replay_blk_25, 6),
                "px0_mae_u8": round(px0_mae, 4),
                "px25_mae_u8": round(px25_mae, 4),
                "rgb224_mae_u8": round(rgb224_mae, 4) if rgb224_mae is not None else None,
            }
        )

    env.close()
    if not checked:
        raise ValueError("No valid val episodes found with contiguous length >= horizon + 2 for audit.")

    rgb_maes = [c["rgb224_mae_u8"] for c in checked if c["rgb224_mae_u8"] is not None]
    audit = {
        "env_name": "cube",
        "npz_path": str(npz_path),
        "num_checked_episodes": len(checked),
        "horizon": int(horizon),
        "group_overlap": overlap,
        "action_nan_count": int(np.isnan(actions).sum()),
        "action_inf_count": int(np.isinf(actions).sum()),
        "mean_init_drift_m": float(np.mean([c["init_drift_m"] for c in checked])),
        "max_init_drift_m": float(np.max([c["init_drift_m"] for c in checked])),
        "mean_replay_eff_err_25_m": float(np.mean([c["replay_eff_err_25_m"] for c in checked])),
        "max_replay_eff_err_25_m": float(np.max([c["replay_eff_err_25_m"] for c in checked])),
        "mean_replay_blk_err_25_m": float(np.mean([c["replay_blk_err_25_m"] for c in checked])),
        "max_replay_blk_err_25_m": float(np.max([c["replay_blk_err_25_m"] for c in checked])),
        "mean_px0_mae_u8": float(np.mean([c["px0_mae_u8"] for c in checked])),
        "max_px0_mae_u8": float(np.max([c["px0_mae_u8"] for c in checked])),
        "mean_px25_mae_u8": float(np.mean([c["px25_mae_u8"] for c in checked])),
        "max_px25_mae_u8": float(np.max([c["px25_mae_u8"] for c in checked])),
        "mean_rgb224_mae_u8": float(np.mean(rgb_maes)) if rgb_maes else None,
        "diag_alt_cameras": diag_alt,
        "episodes": checked,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(audit, indent=2))
    print("Cube Physics & Pixel Audit:", json.dumps(audit, indent=2))

    if any(v > 0 for v in overlap.values()):
        raise RuntimeError(f"Cube split group overlap detected: {overlap}")
    if audit["mean_px0_mae_u8"] >= 2.0 or audit["max_replay_blk_err_25_m"] >= 2e-3:
        raise RuntimeError(
            f"Cube physics/pixel audit FAILED: mean_px0_mae_u8={audit['mean_px0_mae_u8']:.4f}, "
            f"max_replay_blk_err_25_m={audit['max_replay_blk_err_25_m']:.6f}, diag_alt={diag_alt}"
        )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LeWM OGBench-Cube 48x48 grayscale datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert OGBench-Cube HDF5 to 48x48 grayscale NPZ.")
    p_conv.add_argument("--h5", required=True, help="Path to cube_single_expert.h5")
    p_conv.add_argument("--out", default="data/cube_48x48_gray.npz")
    p_conv.add_argument("--img-size", type=int, default=48)
    p_conv.add_argument("--seed", type=int, default=42)

    p_ood = sub.add_parser("generate-ood", help="Generate independent OOD OGBench-Cube episodes.")
    p_ood.add_argument("--out", default="data/cube_ood_eval.npz")
    p_ood.add_argument("--num-episodes", type=int, default=256)
    p_ood.add_argument("--ep-len", type=int, default=60)
    p_ood.add_argument("--img-size", type=int, default=48)
    p_ood.add_argument("--seed", type=int, default=12345)

    p_aud = sub.add_parser("audit", help="Run physics & pixel replay audit on OGBench-Cube NPZ.")
    p_aud.add_argument("--npz", default="data/cube_48x48_gray.npz")
    p_aud.add_argument("--out", default="results/ogbench_cube/dataset_physics_audit.json")
    p_aud.add_argument("--num-episodes", type=int, default=10)
    p_aud.add_argument("--horizon", type=int, default=25)
    p_aud.add_argument("--img-size", type=int, default=48)

    args = parser.parse_args()
    if args.cmd == "convert":
        convert_cube_h5_to_npz(args.h5, args.out, img_size=args.img_size, seed=args.seed)
    elif args.cmd == "generate-ood":
        generate_cube_ood_episodes(
            args.out, num_episodes=args.num_episodes, ep_len=args.ep_len, img_size=args.img_size, seed=args.seed
        )
    elif args.cmd == "audit":
        audit_cube_physics(
            args.npz, args.out, num_episodes=args.num_episodes, horizon=args.horizon, img_size=args.img_size
        )


if __name__ == "__main__":
    main()
