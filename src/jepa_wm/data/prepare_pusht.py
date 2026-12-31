"""Download/convert official LeWM PushT HDF5 dataset to 48x48 grayscale NPZ.

Also supports generating independent OOD episodes via swm/PushT-v1 for
zero-overlap autoregressive rollout probe evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from jepa_wm.data.dataset import make_episode_splits


def rgb_to_gray_48(images: np.ndarray, size: int = 48, batch_size: int = 4096) -> np.ndarray:
    """Convert (N, H, W, 3) or (N, 3, H, W) uint8 images to (N, size, size) uint8 grayscale."""
    n = images.shape[0]
    out = np.empty((n, size, size), dtype=np.uint8)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = images[start:end]
        if chunk.ndim == 4 and chunk.shape[-1] == 3:
            gray = (
                0.299 * chunk[..., 0].astype(np.float32)
                + 0.587 * chunk[..., 1].astype(np.float32)
                + 0.114 * chunk[..., 2].astype(np.float32)
            )
        elif chunk.ndim == 4 and chunk.shape[1] == 3:
            gray = (
                0.299 * chunk[:, 0].astype(np.float32)
                + 0.587 * chunk[:, 1].astype(np.float32)
                + 0.114 * chunk[:, 2].astype(np.float32)
            )
        elif chunk.ndim == 4 and chunk.shape[-1] == 1:
            gray = chunk[..., 0].astype(np.float32)
        elif chunk.ndim == 4 and chunk.shape[1] == 1:
            gray = chunk[:, 0].astype(np.float32)
        else:
            gray = chunk.astype(np.float32)

        t = torch.from_numpy(gray).unsqueeze(1)  # (B, 1, H, W)
        if t.shape[-2] != size or t.shape[-1] != size:
            t = F.interpolate(t, size=(size, size), mode="area")
        out[start:end] = t.squeeze(1).clamp(0.0, 255.0).round().byte().numpy()
    return out


def convert_h5_to_npz(
    h5_path: str | Path,
    out_path: str | Path,
    img_size: int = 48,
    train_frac: float = 0.80,
    probe_frac: float = 0.10,
    seed: int = 42,
) -> dict:
    """Inspect and convert a PushT HDF5 file to compact 48x48 grayscale NPZ."""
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
        ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
        st_key = "step_idx" if "step_idx" in f else "step"
        act_key = "action" if "action" in f else "actions"
        state_key = "state" if "state" in f else "states"

        px_ds = f[px_key]
        n = f[act_key].shape[0]
        # Verify filter availability early on first/middle/last frame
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
        states = np.asarray(f[state_key][:], dtype=np.float32)
        episode_idx = np.asarray(f[ep_key][:], dtype=np.int64).reshape(-1)
        step_idx = np.asarray(f[st_key][:], dtype=np.int64).reshape(-1)

        extra = {}
        if "proprio" in f:
            extra["proprio"] = np.asarray(f["proprio"][:], dtype=np.float32)
        group_ids = None
        if "source_demo_id" in f:
            group_ids = np.asarray(f["source_demo_id"][:], dtype=np.int64).reshape(-1)

    # Check initial-state uniqueness; if no source_demo_id exists and episodes repeat
    # initial states, group by rounded (ax, ay, bx, by, theta) to prevent demo leakage.
    start_mask = step_idx == 0
    s0_ep = episode_idx[start_mask]
    s0_keys = [tuple(np.round(x[:5], 1)) for x in states[start_mask]]
    n_unique_init = int(len(set(s0_keys))) if s0_keys else 0
    print(f"Episode starts: {int(start_mask.sum())}, unique rounded init states: {n_unique_init}")

    group_source = "source_demo_id"
    if group_ids is None and len(s0_ep) > 0 and n_unique_init < len(s0_ep):
        key_to_gid = {k: i for i, k in enumerate(sorted(set(s0_keys)))}
        max_ep = int(episode_idx.max()) + 1
        lut = np.full(max_ep, -1, dtype=np.int64)
        for e, k in zip(s0_ep, s0_keys):
            lut[int(e)] = key_to_gid[k]
        group_ids = lut[episode_idx]
        group_source = "rounded_init_state"
        print(f"Grouping by rounded initial state ({n_unique_init} unique demo groups) to prevent replay leakage.")

    train_eps, probe_eps, val_eps = make_episode_splits(
        episode_idx, train_frac=train_frac, probe_frac=probe_frac, seed=seed, group_ids=group_ids
    )
    if group_ids is not None:
        tr_g = set(group_ids[np.isin(episode_idx, train_eps)].tolist())
        pr_g = set(group_ids[np.isin(episode_idx, probe_eps)].tolist())
        va_g = set(group_ids[np.isin(episode_idx, val_eps)].tolist())
        assert not (tr_g & pr_g) and not (tr_g & va_g) and not (pr_g & va_g), "Demo group overlap detected!"
        extra["source_demo_id"] = group_ids

    # Compute action stats ONLY on train split (no leakage!)
    train_mask = np.isin(episode_idx, train_eps)
    valid_act = actions[train_mask]
    valid_act = valid_act[~np.isnan(valid_act).any(axis=1)]
    action_mean = valid_act.mean(axis=0).astype(np.float32)
    action_std = np.maximum(valid_act.std(axis=0).astype(np.float32), 1e-6)

    actions = np.nan_to_num(actions, nan=0.0)
    states = np.nan_to_num(states, nan=0.0)

    np.savez(
        out_path,
        pixels=pixels_out,
        actions=actions,
        states=states,
        episode_idx=episode_idx,
        step_idx=step_idx,
        train_episodes=train_eps,
        probe_episodes=probe_eps,
        val_episodes=val_eps,
        action_mean=action_mean,
        action_std=action_std,
        **extra,
    )

    summary = {
        "out_path": str(out_path),
        "num_frames": int(n),
        "num_episodes": int(len(np.unique(episode_idx))),
        "unique_init_states": n_unique_init,
        "used_source_demo_groups": group_ids is not None,
        "train_episodes": int(len(train_eps)),
        "probe_episodes": int(len(probe_eps)),
        "val_episodes": int(len(val_eps)),
        "state_dim": int(states.shape[1]),
        "action_dim": int(actions.shape[1]),
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
        "state_sample": states[0].tolist(),
        "file_size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    print("Saved summary:", summary)
    return summary


def generate_ood_episodes(
    out_path: str | Path,
    num_episodes: int = 256,
    ep_len: int = 60,
    img_size: int = 48,
    seed: int = 12345,
) -> dict:
    """Generate completely independent OOD PushT episodes via swm/PushT-v1.

    Uses relative [-1, 1] action space (stable-worldmodel 0.1.1 PushT default)
    and reads `obs['state']` (never calls non-existent `_get_state()`).
    Also records `n_contacts` when provided by env info.
    """
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    env = gym.make("swm/PushT-v1", max_episode_steps=ep_len + 5, render_mode="rgb_array")
    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)

    all_px, all_act, all_st, all_ep, all_step, all_contacts = [], [], [], [], [], []
    for ep in range(num_episodes):
        obs, info = env.reset(seed=int(seed + ep))
        push_mode = (ep % 5) < 3
        momentum = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

        for t in range(ep_len):
            raw_img = env.render()
            px48 = rgb_to_gray_48(raw_img[None], size=img_size)[0]
            if isinstance(obs, dict) and "state" in obs:
                state = np.asarray(obs["state"], dtype=np.float32)
            elif "state" in info:
                state = np.asarray(info["state"], dtype=np.float32)
            else:
                raise KeyError("Neither obs['state'] nor info['state'] available from PushT env")

            if push_mode and len(state) >= 4:
                delta = state[2:4] - state[:2]
                dir_vec = delta / (float(np.linalg.norm(delta)) + 1e-6)
                jitter = rng.normal(0.0, 0.45, size=(2,)).astype(np.float32)
                action = np.clip(dir_vec * 0.75 + jitter, -1.0, 1.0)
                action = np.clip(action, low, high).astype(np.float32)
            else:
                momentum = 0.75 * momentum + 0.25 * rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
                raw = np.clip(momentum * 1.4, -1.0, 1.0)
                action = np.clip(raw, low, high).astype(np.float32)

            all_px.append(px48)
            all_act.append(action)
            all_st.append(state)
            all_ep.append(ep)
            all_step.append(t)
            all_contacts.append(int(info.get("n_contacts", 0)))

            obs, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    env.close()

    pixels_arr = np.stack(all_px, axis=0)
    actions_arr = np.stack(all_act, axis=0)
    states_arr = np.stack(all_st, axis=0)
    ep_arr = np.asarray(all_ep, dtype=np.int64)
    step_arr = np.asarray(all_step, dtype=np.int64)
    contacts_arr = np.asarray(all_contacts, dtype=np.int32)

    np.savez(
        out_path,
        pixels=pixels_arr,
        actions=actions_arr,
        states=states_arr,
        episode_idx=ep_arr,
        step_idx=step_arr,
        n_contacts=contacts_arr,
        all_episodes=np.arange(num_episodes, dtype=np.int64),
    )
    summary = {
        "out_path": str(out_path),
        "num_episodes": num_episodes,
        "num_frames": int(len(ep_arr)),
        "contact_frac": float((contacts_arr > 0).mean()),
        "action_min": actions_arr.min(axis=0).tolist(),
        "action_max": actions_arr.max(axis=0).tolist(),
        "state_dim": int(states_arr.shape[1]),
        "file_size_mb": round(out_path.stat().st_size / 1e6, 2),
    }
    print("Generated OOD summary:", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PushT 48x48 grayscale datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert")
    p_conv.add_argument("--h5", required=True)
    p_conv.add_argument("--out", default="data/pusht_48x48_gray.npz")
    p_conv.add_argument("--img-size", type=int, default=48)
    p_conv.add_argument("--seed", type=int, default=42)

    p_ood = sub.add_parser("generate-ood")
    p_ood.add_argument("--out", default="data/pusht_ood_eval.npz")
    p_ood.add_argument("--num-episodes", type=int, default=256)
    p_ood.add_argument("--ep-len", type=int, default=60)
    p_ood.add_argument("--img-size", type=int, default=48)
    p_ood.add_argument("--seed", type=int, default=12345)

    args = parser.parse_args()
    if args.cmd == "convert":
        convert_h5_to_npz(args.h5, args.out, img_size=args.img_size, seed=args.seed)
    elif args.cmd == "generate-ood":
        generate_ood_episodes(
            args.out,
            num_episodes=args.num_episodes,
            ep_len=args.ep_len,
            img_size=args.img_size,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
