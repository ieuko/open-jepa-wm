"""In-memory PushT 48x48 grayscale sequence dataset with fast O(N log N) episode indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset


def load_pusht_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load preprocessed PushT npz file."""
    data = np.load(Path(path), allow_pickle=False)
    return {k: data[k] for k in data.files}


def _canonical_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return device


class PushTSequenceDataset(Dataset):
    """Samples contiguous sequences of length `seq_len` strictly within episodes.

    Uses a single lexsort pass (O(N log N)) and contiguous numpy array slicing
    instead of per-episode boolean scans so 2M+ frame datasets load in seconds.
    """

    def __init__(
        self,
        data: dict[str, np.ndarray],
        split: str = "train",
        seq_len: int = 34,
        action_mean: np.ndarray | None = None,
        action_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.split = split

        pixels = data["pixels"]  # (N, 48, 48) uint8
        actions = data["actions"].astype(np.float32)  # (N, 2)
        states = data["states"].astype(np.float32)  # (N, S)
        episode_idx = data["episode_idx"].astype(np.int64).reshape(-1)
        step_idx = data["step_idx"].astype(np.int64).reshape(-1)

        split_key = f"{split}_episodes"
        if split_key in data:
            allowed_eps = data[split_key].astype(np.int64)
            keep_mask = np.isin(episode_idx, allowed_eps)
        elif split == "all":
            keep_mask = np.ones(len(episode_idx), dtype=bool)
        else:
            raise KeyError(f"Split key '{split_key}' not found in dataset keys {list(data.keys())}")

        if action_mean is None and "action_mean" in data:
            self.action_mean = data["action_mean"].astype(np.float32)
        elif action_mean is not None:
            self.action_mean = np.asarray(action_mean, dtype=np.float32)
        else:
            self.action_mean = np.zeros(actions.shape[-1], dtype=np.float32)

        if action_std is None and "action_std" in data:
            self.action_std = np.maximum(data["action_std"].astype(np.float32), 1e-6)
        elif action_std is not None:
            self.action_std = np.maximum(np.asarray(action_std, dtype=np.float32), 1e-6)
        else:
            self.action_std = np.ones(actions.shape[-1], dtype=np.float32)

        # Subset once and sort lexicographically by (episode_idx, step_idx)
        px_sub = pixels[keep_mask]
        act_sub = actions[keep_mask]
        st_sub = states[keep_mask]
        ep_sub = episode_idx[keep_mask]
        step_sub = step_idx[keep_mask]

        # Skip sorting if already sorted by (episode_idx, step_idx)
        if len(ep_sub) > 1:
            sorted_ok = bool(
                np.all((ep_sub[1:] > ep_sub[:-1]) | ((ep_sub[1:] == ep_sub[:-1]) & (step_sub[1:] >= step_sub[:-1])))
            )
        else:
            sorted_ok = True

        if not sorted_ok:
            order = np.lexsort((step_sub, ep_sub))
            px_sub = px_sub[order]
            act_sub = act_sub[order]
            st_sub = st_sub[order]
            ep_sub = ep_sub[order]
            step_sub = step_sub[order]

        # Keep single contiguous backing arrays (zero duplicate copies per episode!)
        self.pixels = px_sub
        self.actions = act_sub
        self.states = st_sub
        self.step_idx = step_sub
        self.ep_idx_arr = ep_sub
        self.action_norm = ((act_sub - self.action_mean) / self.action_std).astype(np.float32)
        if "source_demo_id" in data:
            g_sub = data["source_demo_id"].astype(np.int64).reshape(-1)[keep_mask]
            if not sorted_ok:
                g_sub = g_sub[order]
            self.group_ids: np.ndarray | None = g_sub
        else:
            self.group_ids = None

        # Optional simulator-initialization arrays (e.g. OGBench-Cube qpos/qvel/block_quat).
        # Never accessed by training batches (`sample_batch_gpu`); evaluation-only.
        self.qpos: np.ndarray | None = None
        self.qvel: np.ndarray | None = None
        self.block_quat: np.ndarray | None = None
        for opt_attr, opt_key in (("qpos", "qpos"), ("qvel", "qvel"), ("block_quat", "block_quat")):
            if opt_key in data:
                opt_arr = data[opt_key].astype(np.float32)[keep_mask]
                if not sorted_ok:
                    opt_arr = opt_arr[order]
                setattr(self, opt_attr, opt_arr)

        # Find episode boundaries in O(N)
        ep_breaks = np.flatnonzero(ep_sub[1:] != ep_sub[:-1]) + 1
        ep_starts = np.concatenate([[0], ep_breaks])
        ep_ends = np.concatenate([ep_breaks, [len(ep_sub)]])

        self.ep_slices: list[tuple[int, int]] = []
        self.ep_ids: list[int] = []
        valid_starts_chunks: list[np.ndarray] = []

        for s, e in zip(ep_starts, ep_ends):
            length = e - s
            if length < self.seq_len:
                continue
            self.ep_slices.append((int(s), int(e)))
            self.ep_ids.append(int(ep_sub[s]))
            steps = step_sub[s:e]
            if np.all(steps[1:] == steps[:-1] + 1):
                valid_starts_chunks.append(np.arange(s, e - self.seq_len + 1, dtype=np.int64))
            else:
                run_start = 0
                for i in range(1, length):
                    if steps[i] != steps[i - 1] + 1:
                        if i - run_start >= self.seq_len:
                            valid_starts_chunks.append(np.arange(s + run_start, s + i - self.seq_len + 1, dtype=np.int64))
                        run_start = i
                if length - run_start >= self.seq_len:
                    valid_starts_chunks.append(np.arange(s + run_start, e - self.seq_len + 1, dtype=np.int64))

        if not valid_starts_chunks:
            raise ValueError(f"No valid windows of length {self.seq_len} found for split '{split}'.")

        self.window_starts = np.concatenate(valid_starts_chunks, axis=0)
        self.window_ep_ids = ep_sub[self.window_starts]
        self._offsets = np.arange(self.seq_len, dtype=np.int64)[None, :]  # (1, T)

        # Precompute per-window action jerk score max_t ||a_t - a_{t-1}|| strictly from actions
        # (used only when high_jerk_frac > 0 during training; zero state/label usage).
        self.window_jerk: np.ndarray | None = None
        self.high_jerk_pool: np.ndarray | None = None
        self._jerk_top_frac: float | None = None
        self.window_contact_score: np.ndarray | None = None
        self.contact_pool: np.ndarray | None = None
        self._contact_top_frac: float | None = None
        self._ep_to_windows: dict[int, np.ndarray] | None = None
        self._ep_to_hi_windows: dict[int, np.ndarray] | None = None
        self._ep_to_contact_windows: dict[int, np.ndarray] | None = None
        self._sorted_all_eps: np.ndarray | None = None
        self._sorted_hi_eps: np.ndarray | None = None
        self._sorted_ct_eps: np.ndarray | None = None
        self._hi_only_eps: np.ndarray | None = None
        self._ct_only_eps: np.ndarray | None = None
        self._shared_eps: np.ndarray | None = None
        self._gpu_pixels: torch.Tensor | None = None
        self._gpu_actions: torch.Tensor | None = None
        self._gpu_starts: torch.Tensor | None = None
        self._gpu_offsets: torch.Tensor | None = None

    def ensure_ep_window_index(self, include_hi: bool = False, include_contact: bool = False) -> None:
        if self._ep_to_windows is None:
            ep_map: dict[int, list[int]] = {}
            for wi, ep_id in enumerate(self.window_ep_ids.tolist()):
                ep_map.setdefault(int(ep_id), []).append(wi)
            self._ep_to_windows = {k: np.asarray(v, dtype=np.int64) for k, v in ep_map.items()}
            self._sorted_all_eps = np.asarray(sorted(self._ep_to_windows.keys()), dtype=np.int64)
        if include_hi and self._ep_to_hi_windows is None:
            assert self.high_jerk_pool is not None
            hi_map: dict[int, list[int]] = {}
            for wi in self.high_jerk_pool.tolist():
                ep_id = int(self.window_ep_ids[wi])
                hi_map.setdefault(ep_id, []).append(wi)
            self._ep_to_hi_windows = {k: np.asarray(v, dtype=np.int64) for k, v in hi_map.items()}
            self._sorted_hi_eps = np.asarray(sorted(self._ep_to_hi_windows.keys()), dtype=np.int64)
            self._hi_only_eps = None
            self._ct_only_eps = None
            self._shared_eps = None
        if include_contact and self._ep_to_contact_windows is None:
            assert self.contact_pool is not None
            ct_map: dict[int, list[int]] = {}
            for wi in self.contact_pool.tolist():
                ep_id = int(self.window_ep_ids[wi])
                ct_map.setdefault(ep_id, []).append(wi)
            self._ep_to_contact_windows = {k: np.asarray(v, dtype=np.int64) for k, v in ct_map.items()}
            self._sorted_ct_eps = np.asarray(sorted(self._ep_to_contact_windows.keys()), dtype=np.int64)
            self._hi_only_eps = None
            self._ct_only_eps = None
            self._shared_eps = None
        if include_hi and include_contact and self._shared_eps is None:
            assert self._ep_to_hi_windows is not None and self._ep_to_contact_windows is not None
            hi_set = set(self._ep_to_hi_windows.keys())
            ct_set = set(self._ep_to_contact_windows.keys())
            self._hi_only_eps = np.asarray(sorted(hi_set - ct_set), dtype=np.int64)
            self._ct_only_eps = np.asarray(sorted(ct_set - hi_set), dtype=np.int64)
            self._shared_eps = np.asarray(sorted(hi_set & ct_set), dtype=np.int64)

    def ensure_jerk_index(self, top_frac: float = 0.25) -> None:
        if not (0.0 < top_frac <= 1.0):
            raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
        if self.high_jerk_pool is not None and self._jerk_top_frac == top_frac:
            return
        # Action delta norm per frame transition within contiguous arrays
        da = np.linalg.norm(np.diff(self.action_norm, axis=0), axis=-1)  # (N-1,)
        jerks = np.empty(len(self.window_starts), dtype=np.float32)
        chunk = 16384
        offs = np.arange(self.seq_len - 1, dtype=np.int64)[None, :]
        for s in range(0, len(self.window_starts), chunk):
            e = min(s + chunk, len(self.window_starts))
            idx2d = self.window_starts[s:e, None] + offs
            jerks[s:e] = da[idx2d].max(axis=1)
        self.window_jerk = jerks
        thresh = float(np.quantile(jerks, 1.0 - top_frac))
        if thresh > 0.0:
            pool = np.flatnonzero(jerks >= thresh)
        else:
            pos = np.flatnonzero(jerks > 0.0)
            pool = pos if len(pos) > 0 else np.arange(len(self.window_starts), dtype=np.int64)
        self.high_jerk_pool = pool if len(pool) > 0 else np.arange(len(self.window_starts), dtype=np.int64)
        self._jerk_top_frac = top_frac
        self._ep_to_hi_windows = None

    def ensure_contact_index(self, top_frac: float = 0.25) -> None:
        """Vectorized chunked contact/visual-change index strictly from pixels & actions.

        Scores each transition within contiguous episode boundaries via:
            px_diff_frac[t] * (0.5 + ||a_{t+1} - a_t||_2)
        where px_diff_frac[t] = mean(|px[t+1] - px[t]| > 15), and aggregates max over window.
        Never accesses state or reward labels.
        """
        if not (0.0 < top_frac <= 1.0):
            raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
        if self.contact_pool is not None and self._contact_top_frac == top_frac:
            return
        n_frames = len(self.pixels)
        if n_frames < 2:
            self.window_contact_score = np.zeros(len(self.window_starts), dtype=np.float32)
            self.contact_pool = np.arange(len(self.window_starts), dtype=np.int64)
            self._contact_top_frac = top_frac
            self._ep_to_contact_windows = None
            return

        da = np.linalg.norm(np.diff(self.action_norm, axis=0), axis=-1).astype(np.float32)
        same_ep = (self.ep_idx_arr[1:] == self.ep_idx_arr[:-1]) & (self.step_idx[1:] == self.step_idx[:-1] + 1)
        px_diff_frac = np.zeros(n_frames - 1, dtype=np.float32)
        chunk = 8192
        for s in range(0, n_frames - 1, chunk):
            e = min(s + chunk, n_frames - 1)
            p0 = self.pixels[s:e].astype(np.int16)
            p1 = self.pixels[s + 1 : e + 1].astype(np.int16)
            frac = (np.abs(p1 - p0) > 15).reshape(e - s, -1).mean(axis=1, dtype=np.float32)
            px_diff_frac[s:e] = np.where(same_ep[s:e], frac, 0.0)

        frame_score = px_diff_frac * (0.5 + da)
        scores = np.empty(len(self.window_starts), dtype=np.float32)
        offs = np.arange(self.seq_len - 1, dtype=np.int64)[None, :]
        for s in range(0, len(self.window_starts), chunk):
            e = min(s + chunk, len(self.window_starts))
            idx2d = self.window_starts[s:e, None] + offs
            scores[s:e] = frame_score[idx2d].max(axis=1)

        self.window_contact_score = scores
        thresh = float(np.quantile(scores, 1.0 - top_frac))
        if thresh > 0.0:
            pool = np.flatnonzero(scores >= thresh)
        else:
            pos = np.flatnonzero(scores > 0.0)
            pool = pos if len(pos) > 0 else np.arange(len(self.window_starts), dtype=np.int64)
        self.contact_pool = pool if len(pool) > 0 else np.arange(len(self.window_starts), dtype=np.int64)
        self._contact_top_frac = top_frac
        self._ep_to_contact_windows = None

    def enable_gpu_cache(self, device: torch.device) -> None:
        device = _canonical_device(device)
        if device.type != "cuda" or self._gpu_pixels is not None:
            return
        self._gpu_pixels = torch.from_numpy(self.pixels).to(device=device, dtype=torch.uint8)
        self._gpu_actions = torch.from_numpy(self.action_norm).to(device=device, dtype=torch.float32)
        self._gpu_starts = torch.from_numpy(self.window_starts).to(device=device, dtype=torch.long)
        self._gpu_offsets = torch.arange(self.seq_len, device=device, dtype=torch.long)[None, :]

    @property
    def ep_pixels(self) -> list[np.ndarray]:
        return [self.pixels[s:e] for s, e in self.ep_slices]

    @property
    def ep_actions(self) -> list[np.ndarray]:
        return [self.actions[s:e] for s, e in self.ep_slices]

    @property
    def ep_states(self) -> list[np.ndarray]:
        return [self.states[s:e] for s, e in self.ep_slices]

    @property
    def ep_qpos(self) -> list[np.ndarray] | None:
        if self.qpos is None:
            return None
        return [self.qpos[s:e] for s, e in self.ep_slices]

    @property
    def ep_qvel(self) -> list[np.ndarray] | None:
        if self.qvel is None:
            return None
        return [self.qvel[s:e] for s, e in self.ep_slices]

    @property
    def ep_block_quat(self) -> list[np.ndarray] | None:
        if self.block_quat is None:
            return None
        return [self.block_quat[s:e] for s, e in self.ep_slices]

    def __len__(self) -> int:
        return int(len(self.window_starts))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = int(self.window_starts[idx])
        e = s + self.seq_len
        px = self.pixels[s:e]
        act = self.action_norm[s:e]
        st = self.states[s:e]
        return {
            "frames": torch.from_numpy(px.copy()).unsqueeze(1).float() / 255.0,
            "actions": torch.from_numpy(act.copy()),
            "states": torch.from_numpy(st.copy()),
            "start_idx": s,
        }

    def sample_batch_gpu(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        include_states: bool = False,
        high_jerk_frac: float = 0.0,
        unique_ep: bool = False,
        contact_sample_frac: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Vectorized contiguous batch sampling with high-jerk, contact, and unique-episode modes."""
        if high_jerk_frac < 0.0 or contact_sample_frac < 0.0:
            raise ValueError(
                f"Sampling fractions must be >= 0, got high_jerk_frac={high_jerk_frac}, "
                f"contact_sample_frac={contact_sample_frac}"
            )
        if high_jerk_frac + contact_sample_frac > 1.0 + 1e-12:
            raise ValueError(
                f"high_jerk_frac + contact_sample_frac must be <= 1.0, got "
                f"{high_jerk_frac} + {contact_sample_frac} = {high_jerk_frac + contact_sample_frac}"
            )

        n_win = len(self.window_starts)
        n_hi = min(batch_size, max(0, int(round(batch_size * high_jerk_frac)))) if high_jerk_frac > 0.0 else 0
        n_ct = (
            min(batch_size - n_hi, max(0, int(round(batch_size * contact_sample_frac))))
            if contact_sample_frac > 0.0
            else 0
        )
        n_uni = batch_size - n_hi - n_ct
        if n_hi > 0:
            self.ensure_jerk_index(top_frac=0.25)
            assert self.high_jerk_pool is not None
        if n_ct > 0:
            self.ensure_contact_index(top_frac=0.25)
            assert self.contact_pool is not None

        device = _canonical_device(device)
        if not unique_ep:
            parts = []
            if n_uni > 0:
                parts.append(rng.integers(0, n_win, size=n_uni))
            if n_hi > 0:
                parts.append(self.high_jerk_pool[rng.integers(0, len(self.high_jerk_pool), size=n_hi)])
            if n_ct > 0:
                parts.append(self.contact_pool[rng.integers(0, len(self.contact_pool), size=n_ct)])
            picks = np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.int64)
        else:
            # Strict episode-level sampling without replacement (zero duplicate episodes when |E| >= batch_size).
            self.ensure_ep_window_index(include_hi=(n_hi > 0), include_contact=(n_ct > 0))
            assert self._ep_to_windows is not None and self._sorted_all_eps is not None
            all_eps_arr = self._sorted_all_eps
            picked: list[int] = []
            seen_eps: set[int] = set()

            rem_hi = 0
            rem_ct = 0
            if n_hi > 0 and n_ct > 0:
                assert (
                    self._ep_to_hi_windows is not None
                    and self._ep_to_contact_windows is not None
                    and self._hi_only_eps is not None
                    and self._ct_only_eps is not None
                    and self._shared_eps is not None
                )
                hi_only = self._hi_only_eps
                ct_only = self._ct_only_eps
                shared = self._shared_eps

                take_hi_only = min(n_hi, len(hi_only))
                if take_hi_only > 0:
                    chosen = rng.choice(hi_only, size=take_hi_only, replace=False)
                    for ep_id in chosen.tolist():
                        w_arr = self._ep_to_hi_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                need_hi = n_hi - take_hi_only

                take_ct_only = min(n_ct, len(ct_only))
                if take_ct_only > 0:
                    chosen = rng.choice(ct_only, size=take_ct_only, replace=False)
                    for ep_id in chosen.tolist():
                        w_arr = self._ep_to_contact_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                need_ct = n_ct - take_ct_only

                if len(shared) > 0 and (need_hi > 0 or need_ct > 0):
                    shared_perm = rng.permutation(shared).tolist()
                    s_idx = 0
                    turn_ct = True
                    while s_idx < len(shared_perm) and (need_hi > 0 or need_ct > 0):
                        if turn_ct and need_ct > 0:
                            ep_id = int(shared_perm[s_idx])
                            w_arr = self._ep_to_contact_windows[ep_id]
                            picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                            seen_eps.add(ep_id)
                            need_ct -= 1
                            s_idx += 1
                        elif (not turn_ct) and need_hi > 0:
                            ep_id = int(shared_perm[s_idx])
                            w_arr = self._ep_to_hi_windows[ep_id]
                            picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                            seen_eps.add(ep_id)
                            need_hi -= 1
                            s_idx += 1
                        elif need_ct > 0:
                            ep_id = int(shared_perm[s_idx])
                            w_arr = self._ep_to_contact_windows[ep_id]
                            picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                            seen_eps.add(ep_id)
                            need_ct -= 1
                            s_idx += 1
                        elif need_hi > 0:
                            ep_id = int(shared_perm[s_idx])
                            w_arr = self._ep_to_hi_windows[ep_id]
                            picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                            seen_eps.add(ep_id)
                            need_hi -= 1
                            s_idx += 1
                        turn_ct = not turn_ct
                rem_hi = need_hi
                rem_ct = need_ct
            elif n_hi > 0:
                assert self._ep_to_hi_windows is not None and self._sorted_hi_eps is not None
                hi_eps = self._sorted_hi_eps
                take_hi = min(n_hi, len(hi_eps))
                if take_hi > 0:
                    chosen_hi = rng.choice(hi_eps, size=take_hi, replace=False)
                    for ep_id in chosen_hi.tolist():
                        w_arr = self._ep_to_hi_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                rem_hi = n_hi - take_hi
            elif n_ct > 0:
                assert self._ep_to_contact_windows is not None and self._sorted_ct_eps is not None
                ct_eps = self._sorted_ct_eps
                take_ct = min(n_ct, len(ct_eps))
                if take_ct > 0:
                    chosen_ct = rng.choice(ct_eps, size=take_ct, replace=False)
                    for ep_id in chosen_ct.tolist():
                        w_arr = self._ep_to_contact_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                rem_ct = n_ct - take_ct

            rem_uni = 0
            if n_uni > 0:
                if seen_eps:
                    seen_arr = np.fromiter(seen_eps, dtype=np.int64, count=len(seen_eps))
                    avail_uni = all_eps_arr[np.isin(all_eps_arr, seen_arr, assume_unique=True, invert=True)]
                else:
                    avail_uni = all_eps_arr
                take_uni = min(n_uni, len(avail_uni))
                if take_uni > 0:
                    chosen_uni = rng.choice(avail_uni, size=take_uni, replace=False)
                    for ep_id in chosen_uni.tolist():
                        w_arr = self._ep_to_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                rem_uni = n_uni - take_uni

            # Fill any pool deficits from remaining unseen episodes first so unique_ep holds whenever |E| >= batch_size
            for rem_count, fallback_pool in (
                (rem_hi, self.high_jerk_pool),
                (rem_ct, self.contact_pool),
                (rem_uni, None),
            ):
                if rem_count <= 0:
                    continue
                if seen_eps:
                    seen_arr = np.fromiter(seen_eps, dtype=np.int64, count=len(seen_eps))
                    avail_rem = all_eps_arr[np.isin(all_eps_arr, seen_arr, assume_unique=True, invert=True)]
                else:
                    avail_rem = all_eps_arr
                take_rem = min(rem_count, len(avail_rem))
                if take_rem > 0:
                    chosen_rem = rng.choice(avail_rem, size=take_rem, replace=False)
                    for ep_id in chosen_rem.tolist():
                        w_arr = self._ep_to_windows[int(ep_id)]
                        picked.append(int(w_arr[rng.integers(0, len(w_arr))]))
                        seen_eps.add(int(ep_id))
                leftover = rem_count - take_rem
                if leftover > 0:
                    if fallback_pool is not None:
                        for wi in fallback_pool[rng.integers(0, len(fallback_pool), size=leftover)].tolist():
                            picked.append(int(wi))
                    else:
                        for wi in rng.integers(0, n_win, size=leftover).tolist():
                            picked.append(int(wi))

            picks = np.asarray(picked, dtype=np.int64)

        if self._gpu_pixels is not None and not include_states and _canonical_device(self._gpu_pixels.device) == device:
            assert self._gpu_actions is not None and self._gpu_starts is not None and self._gpu_offsets is not None
            picks_t = torch.from_numpy(picks).to(device=device, dtype=torch.long)
            idx_2d = self._gpu_starts[picks_t][:, None] + self._gpu_offsets  # (B, T)
            frames_t = self._gpu_pixels[idx_2d].to(dtype=torch.float32).unsqueeze(2) / 255.0
            act_t = self._gpu_actions[idx_2d]
            return {"frames": frames_t, "actions": act_t}

        starts = self.window_starts[picks][:, None]  # (B, 1)
        idx_2d = starts + self._offsets  # (B, T)

        px = self.pixels[idx_2d]  # (B, T, H, W) uint8
        act = self.action_norm[idx_2d]  # (B, T, A) float32

        frames_t = torch.from_numpy(px).to(device=device, dtype=torch.float32).unsqueeze(2) / 255.0
        act_t = torch.from_numpy(act).to(device=device)
        out = {"frames": frames_t, "actions": act_t}
        if include_states:
            out["states"] = torch.from_numpy(self.states[idx_2d]).to(device=device)
        return out


def make_dev_splits(
    data: dict[str, np.ndarray],
    dev_val_demos: int = 15,
    seed: int = 101,
    require_group_ids: bool = True,
) -> dict[str, np.ndarray]:
    """Carve leak-free dev_train / dev_val strictly inside `train_episodes` by demo group.

    Leaves `probe_episodes` and `val_episodes` completely untouched for final evaluation.
    Recomputes `action_mean` and `action_std` strictly on `dev_train_episodes` so zero
    action statistics leak from `dev_val_episodes`.
    """
    episode_idx = data["episode_idx"].astype(np.int64).reshape(-1)
    train_eps = data["train_episodes"].astype(np.int64)
    probe_eps = data["probe_episodes"].astype(np.int64) if "probe_episodes" in data else np.empty(0, dtype=np.int64)
    val_eps = data["val_episodes"].astype(np.int64) if "val_episodes" in data else np.empty(0, dtype=np.int64)

    if "source_demo_id" not in data:
        if require_group_ids:
            raise ValueError(
                "Dataset is missing 'source_demo_id'. Demo-group IDs are required to guarantee "
                "zero leakage across augmented replays in dev_train/dev_val/probe/val."
            )
        group_ids = episode_idx
    else:
        group_ids = data["source_demo_id"].astype(np.int64).reshape(-1)
        if len(group_ids) != len(episode_idx):
            raise ValueError(
                f"source_demo_id length ({len(group_ids)}) != episode_idx length ({len(episode_idx)})"
            )

    # Verify each episode_idx maps to a unique source_demo_id
    first_eps, first_idx = np.unique(episode_idx, return_index=True)
    ep_to_g = {int(e): int(g) for e, g in zip(first_eps.tolist(), group_ids[first_idx].tolist())}
    expected_g = np.array([ep_to_g[int(e)] for e in episode_idx.tolist()], dtype=np.int64)
    if not np.array_equal(group_ids, expected_g):
        raise ValueError("Multiple source_demo_id values found within the same episode_idx!")

    train_groups = sorted({ep_to_g[int(e)] for e in train_eps.tolist()})
    if dev_val_demos <= 0 or dev_val_demos >= len(train_groups):
        raise ValueError(f"Invalid dev_val_demos={dev_val_demos} for {len(train_groups)} train demos")

    rng = np.random.default_rng(seed)
    perm_g = rng.permutation(np.asarray(train_groups, dtype=np.int64))
    dev_val_g = set(perm_g[:dev_val_demos].tolist())
    dev_train_g = set(perm_g[dev_val_demos:].tolist())

    dev_train_eps = np.sort([e for e in train_eps.tolist() if ep_to_g[int(e)] in dev_train_g]).astype(np.int64)
    dev_val_eps = np.sort([e for e in train_eps.tolist() if ep_to_g[int(e)] in dev_val_g]).astype(np.int64)

    # Strict disjointness checks (using exceptions, never assert) across all 6 pairs of demo groups
    probe_g = {ep_to_g[int(e)] for e in probe_eps.tolist()}
    val_g = {ep_to_g[int(e)] for e in val_eps.tolist()}
    pairs = [
        ("dev_train", dev_train_g, "dev_val", dev_val_g),
        ("dev_train", dev_train_g, "probe", probe_g),
        ("dev_train", dev_train_g, "val", val_g),
        ("dev_val", dev_val_g, "probe", probe_g),
        ("dev_val", dev_val_g, "val", val_g),
        ("probe", probe_g, "val", val_g),
    ]
    for name_a, ga, name_b, gb in pairs:
        overlap = ga & gb
        if overlap:
            raise ValueError(f"Demo-group overlap detected between {name_a} and {name_b}: {sorted(overlap)[:10]}")
    if len(dev_train_eps) + len(dev_val_eps) != len(train_eps):
        raise ValueError("dev_train_episodes + dev_val_episodes does not partition train_episodes!")

    # Recompute action normalization stats STRICTLY on dev_train frames (zero dev_val leakage)
    dev_train_mask = np.isin(episode_idx, dev_train_eps)
    dev_actions = data["actions"][dev_train_mask].astype(np.float64)
    if len(dev_actions) == 0 or not np.all(np.isfinite(dev_actions)):
        raise ValueError("Non-finite or empty actions in dev_train split when recomputing stats.")
    dev_action_mean = dev_actions.mean(axis=0).astype(np.float32)
    dev_action_std = np.maximum(dev_actions.std(axis=0), 1e-6).astype(np.float32)

    out = dict(data)
    out["dev_train_episodes"] = dev_train_eps
    out["dev_val_episodes"] = dev_val_eps
    out["action_mean"] = dev_action_mean
    out["action_std"] = dev_action_std
    out["dev_action_mean"] = dev_action_mean
    out["dev_action_std"] = dev_action_std
    return out


def make_episode_splits(
    episode_ids: np.ndarray,
    train_frac: float = 0.80,
    probe_frac: float = 0.10,
    seed: int = 42,
    group_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically split episodes into train / probe_train / val_heldout.

    If `group_ids` (e.g., source_demo_id) is provided, splits by group so
    no augmented replays of the same underlying demonstration leak across splits.
    """
    unique_eps, first_idx = np.unique(episode_ids, return_index=True)
    rng = np.random.default_rng(seed)
    if group_ids is not None:
        ep_groups = group_ids[first_idx]
        unique_groups = np.unique(ep_groups)
        perm_g = rng.permutation(unique_groups)
        ng = len(perm_g)
        n_tr = max(1, int(round(ng * train_frac)))
        n_pr = max(1, int(round(ng * probe_frac)))
        if n_tr + n_pr >= ng:
            n_pr = max(1, (ng - 1) // 2)
            n_tr = max(1, ng - 2 * n_pr)
        tr_g = set(perm_g[:n_tr].tolist())
        pr_g = set(perm_g[n_tr : n_tr + n_pr].tolist())
        train_eps = np.sort(unique_eps[[g in tr_g for g in ep_groups]])
        probe_eps = np.sort(unique_eps[[g in pr_g for g in ep_groups]])
        val_eps = np.sort(unique_eps[[(g not in tr_g and g not in pr_g) for g in ep_groups]])
        return train_eps, probe_eps, val_eps

    perm = rng.permutation(unique_eps)
    n = len(perm)
    n_train = max(1, int(round(n * train_frac)))
    n_probe = max(1, int(round(n * probe_frac)))
    if n_train + n_probe >= n:
        n_probe = max(1, (n - 1) // 2)
        n_train = max(1, n - 2 * n_probe)
    train_eps = np.sort(perm[:n_train])
    probe_eps = np.sort(perm[n_train : n_train + n_probe])
    val_eps = np.sort(perm[n_train + n_probe :])
    return train_eps, probe_eps, val_eps
