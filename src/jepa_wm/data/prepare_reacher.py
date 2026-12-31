"""Convert official LeWM Reacher HDF5 dataset to 48x48 grayscale NPZ.

Also supports generating independent OOD episodes via swm/ReacherDMControl-v0
and running a physics & pixel replay audit against the live MuJoCo simulator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from jepa_wm.data.dataset import make_episode_splits
from jepa_wm.data.prepare_pusht import rgb_to_gray_48
from jepa_wm.data.prepare_tworoom import _reconstruct_ep_step


def convert_reacher_h5_to_npz(
    h5_path: str | Path,
    out_path: str | Path,
    img_size: int = 48,
    train_frac: float = 0.80,
    probe_frac: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect and convert LeWM Reacher HDF5 file to compact 48x48 grayscale NPZ."""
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

        if "qpos" not in f or "qvel" not in f:
            raise KeyError(f"Expected 'qpos' and 'qvel' in Reacher HDF5 keys {keys}")
        qpos = np.asarray(f["qpos"][:], dtype=np.float32)[:, :2]
        qvel = np.asarray(f["qvel"][:], dtype=np.float32)[:, :2]
        states = np.concatenate([qpos, qvel], axis=-1).astype(np.float32)  # (N, 4): [q0, q1, v0, v1]

        episode_idx, step_idx = _reconstruct_ep_step(f, n)

        actions = np.nan_to_num(actions, nan=0.0)
        states = np.nan_to_num(states, nan=0.0)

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

        # Group episodes by rounded initial [qpos, qvel] (4 decimal places in rad)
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
            audit_rgb_path = out_path.with_name("reacher_audit_rgb224.npz")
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
        episode_idx=episode_idx,
        step_idx=step_idx,
        source_demo_id=group_ids,
        train_episodes=train_eps,
        probe_episodes=probe_eps,
        val_episodes=val_eps,
        action_mean=action_mean,
        action_std=action_std,
        env_name=np.array("reacher"),
    )

    summary = {
        "env_name": "reacher",
        "out_path": str(out_path),
        "state_source": "qpos[:2]+qvel[:2]",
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


def generate_reacher_ood_episodes(
    out_path: str | Path,
    num_episodes: int = 256,
    ep_len: int = 60,
    img_size: int = 48,
    seed: int = 12345,
) -> dict[str, Any]:
    """Generate completely independent OOD Reacher episodes via swm/ReacherDMControl-v0."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    env = gym.make(
        "swm/ReacherDMControl-v0",
        task="qpos_match",
        max_episode_steps=ep_len + 10,
        render_mode="rgb_array",
    )
    unwrapped = env.unwrapped
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)

    all_px, all_act, all_st, all_ep, all_step = [], [], [], [], []
    for ep in range(num_episodes):
        env.reset(seed=int(seed + ep))
        # Ensure episodes never terminate early
        unwrapped.env.task.target_qpos = None
        waypoint_mode = (ep % 2) == 0
        target_q = np.array([rng.uniform(-math.pi, math.pi), rng.uniform(-2.6, 2.6)], dtype=np.float32)
        momentum = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

        for t in range(ep_len):
            raw_img = unwrapped.render(width=224, height=224)
            px48 = rgb_to_gray_48(raw_img[None], size=img_size)[0]
            qpos = np.asarray(unwrapped.env.physics.data.qpos[:2], dtype=np.float32)
            qvel = np.asarray(unwrapped.env.physics.data.qvel[:2], dtype=np.float32)
            state = np.concatenate([qpos, qvel], axis=-1)

            if waypoint_mode:
                err = (target_q - qpos + math.pi) % (2.0 * math.pi) - math.pi
                pd_ctrl = 1.2 * err - 0.15 * qvel
                jitter = rng.normal(0.0, 0.25, size=(2,)).astype(np.float32)
                action = np.clip(pd_ctrl + jitter, low, high).astype(np.float32)
                if t == ep_len // 2:
                    target_q = np.array([rng.uniform(-math.pi, math.pi), rng.uniform(-2.6, 2.6)], dtype=np.float32)
            else:
                momentum = 0.75 * momentum + 0.25 * rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                action = np.clip(momentum * 1.4, low, high).astype(np.float32)

            all_px.append(px48)
            all_act.append(action)
            all_st.append(state)
            all_ep.append(ep)
            all_step.append(t)

            _obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break

    env.close()

    pixels = np.stack(all_px, axis=0).astype(np.uint8)
    actions = np.stack(all_act, axis=0).astype(np.float32)
    states = np.stack(all_st, axis=0).astype(np.float32)
    episode_idx = np.asarray(all_ep, dtype=np.int64)
    step_idx = np.asarray(all_step, dtype=np.int64)
    ep_ids = np.unique(episode_idx)

    np.savez(
        out_path,
        pixels=pixels,
        actions=actions,
        states=states,
        episode_idx=episode_idx,
        step_idx=step_idx,
        source_demo_id=episode_idx.copy(),
        val_episodes=ep_ids,
        action_mean=actions.mean(axis=0).astype(np.float32),
        action_std=np.maximum(actions.std(axis=0).astype(np.float32), 1e-6),
        env_name=np.array("reacher"),
    )
    summary = {
        "env_name": "reacher",
        "out_path": str(out_path),
        "num_frames": int(len(pixels)),
        "num_episodes": int(len(ep_ids)),
        "file_size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    print("Generated OOD summary:", summary)
    return summary


def audit_reacher_physics(
    npz_path: str | Path,
    out_json_path: str | Path,
    num_episodes: int = 10,
    horizon: int = 25,
    img_size: int = 48,
) -> dict[str, Any]:
    """Audit split disjointness, set_state drift, 25-step open-loop replay, and 48x48 + 224x224 pixel match."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    npz_path = Path(npz_path)
    raw = np.load(npz_path, allow_pickle=False)
    episode_idx = raw["episode_idx"].astype(np.int64).reshape(-1)
    step_idx = raw["step_idx"].astype(np.int64).reshape(-1)
    pixels = raw["pixels"]
    actions = raw["actions"].astype(np.float32)
    states = raw["states"].astype(np.float32)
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
    audit_rgb_path = npz_path.with_name("reacher_audit_rgb224.npz")
    if audit_rgb_path.exists():
        rgb_raw = np.load(audit_rgb_path, allow_pickle=False)
        for eid, img in zip(rgb_raw["ep_ids"].tolist(), rgb_raw["rgb224"]):
            rgb224_map[int(eid)] = img

    env = gym.make(
        "swm/ReacherDMControl-v0",
        task="qpos_match",
        max_episode_steps=120,
        render_mode="rgb_array",
    )
    unwrapped = env.unwrapped

    checked = []
    for ep_id in va_eps.tolist():
        if len(checked) >= num_episodes:
            break
        mask = episode_idx == ep_id
        st_ep = states[mask]
        act_ep = actions[mask]
        px_ep = pixels[mask]
        step_ep = step_idx[mask]
        order = np.argsort(step_ep)
        st_ep, act_ep, px_ep, step_ep = st_ep[order], act_ep[order], px_ep[order], step_ep[order]
        if len(st_ep) < horizon + 2 or not bool(np.all(step_ep[: horizon + 1] == np.arange(horizon + 1))):
            continue

        env.reset(seed=42 + len(checked))
        unwrapped.env.task.target_qpos = None
        unwrapped.set_state(st_ep[0, :2].astype(np.float64), st_ep[0, 2:4].astype(np.float64))

        qpos_after = np.asarray(unwrapped.env.physics.data.qpos[:2], dtype=np.float64)
        qvel_after = np.asarray(unwrapped.env.physics.data.qvel[:2], dtype=np.float64)
        init_drift = float(np.linalg.norm(np.concatenate([qpos_after, qvel_after]) - st_ep[0, :4].astype(np.float64)))

        rgb0_env = unwrapped.render(width=224, height=224)
        px0_env = rgb_to_gray_48(rgb0_env[None], size=img_size)[0]
        px0_mae = float(np.mean(np.abs(px0_env.astype(np.float32) - px_ep[0].astype(np.float32))))
        rgb224_mae = (
            float(np.mean(np.abs(rgb0_env.astype(np.float32) - rgb224_map[int(ep_id)].astype(np.float32))))
            if int(ep_id) in rgb224_map
            else None
        )

        for t in range(horizon):
            env.step(act_ep[t])

        qpos_25 = np.asarray(unwrapped.env.physics.data.qpos[:2], dtype=np.float64)
        replay_err_25 = float(np.linalg.norm(qpos_25 - st_ep[horizon, :2].astype(np.float64)))
        rgb25_env = unwrapped.render(width=224, height=224)
        px25_env = rgb_to_gray_48(rgb25_env[None], size=img_size)[0]
        px25_mae = float(np.mean(np.abs(px25_env.astype(np.float32) - px_ep[horizon].astype(np.float32))))

        checked.append(
            {
                "ep_id": int(ep_id),
                "init_drift_rad": round(init_drift, 6),
                "replay_err_25_rad": round(replay_err_25, 6),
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
        "env_name": "reacher",
        "npz_path": str(npz_path),
        "num_checked_episodes": len(checked),
        "horizon": int(horizon),
        "group_overlap": overlap,
        "action_nan_count": int(np.isnan(actions).sum()),
        "action_inf_count": int(np.isinf(actions).sum()),
        "mean_init_drift_rad": float(np.mean([c["init_drift_rad"] for c in checked])),
        "max_init_drift_rad": float(np.max([c["init_drift_rad"] for c in checked])),
        "mean_replay_err_25_rad": float(np.mean([c["replay_err_25_rad"] for c in checked])),
        "max_replay_err_25_rad": float(np.max([c["replay_err_25_rad"] for c in checked])),
        "mean_px0_mae_u8": float(np.mean([c["px0_mae_u8"] for c in checked])),
        "max_px0_mae_u8": float(np.max([c["px0_mae_u8"] for c in checked])),
        "mean_px25_mae_u8": float(np.mean([c["px25_mae_u8"] for c in checked])),
        "max_px25_mae_u8": float(np.max([c["px25_mae_u8"] for c in checked])),
        "mean_rgb224_mae_u8": float(np.mean(rgb_maes)) if rgb_maes else None,
        "episodes": checked,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(audit, indent=2))
    print("Reacher Physics & Pixel Audit:", json.dumps(audit, indent=2))

    if any(v > 0 for v in overlap.values()):
        raise RuntimeError(f"Reacher split group overlap detected: {overlap}")
    if audit["mean_px0_mae_u8"] >= 2.0 or audit["max_replay_err_25_rad"] >= 1e-3:
        raise RuntimeError(
            f"Reacher physics/pixel audit FAILED: mean_px0_mae_u8={audit['mean_px0_mae_u8']:.4f}, "
            f"max_replay_err_25_rad={audit['max_replay_err_25_rad']:.6f}"
        )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LeWM Reacher 48x48 grayscale datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert Reacher HDF5 to 48x48 grayscale NPZ.")
    p_conv.add_argument("--h5", required=True, help="Path to reacher.h5")
    p_conv.add_argument("--out", default="data/reacher_48x48_gray.npz")
    p_conv.add_argument("--img-size", type=int, default=48)
    p_conv.add_argument("--seed", type=int, default=42)

    p_ood = sub.add_parser("generate-ood", help="Generate independent OOD Reacher episodes.")
    p_ood.add_argument("--out", default="data/reacher_ood_eval.npz")
    p_ood.add_argument("--num-episodes", type=int, default=256)
    p_ood.add_argument("--ep-len", type=int, default=60)
    p_ood.add_argument("--img-size", type=int, default=48)
    p_ood.add_argument("--seed", type=int, default=12345)

    p_aud = sub.add_parser("audit", help="Run physics & pixel replay audit on Reacher NPZ.")
    p_aud.add_argument("--npz", default="data/reacher_48x48_gray.npz")
    p_aud.add_argument("--out", default="results/reacher/dataset_physics_audit.json")
    p_aud.add_argument("--num-episodes", type=int, default=10)
    p_aud.add_argument("--horizon", type=int, default=25)
    p_aud.add_argument("--img-size", type=int, default=48)

    args = parser.parse_args()
    if args.cmd == "convert":
        convert_reacher_h5_to_npz(args.h5, args.out, img_size=args.img_size, seed=args.seed)
    elif args.cmd == "generate-ood":
        generate_reacher_ood_episodes(
            args.out, num_episodes=args.num_episodes, ep_len=args.ep_len, img_size=args.img_size, seed=args.seed
        )
    elif args.cmd == "audit":
        audit_reacher_physics(
            args.npz, args.out, num_episodes=args.num_episodes, horizon=args.horizon, img_size=args.img_size
        )


if __name__ == "__main__":
    main()
