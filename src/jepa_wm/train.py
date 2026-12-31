"""Training script for OpenJEPA-WM (strict zero stop-gradient, ~388k params)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from jepa_wm.config import DistractorConfig, LossConfig, ModelConfig, TrainConfig
from jepa_wm.data.dataset import PushTSequenceDataset, load_pusht_npz, make_dev_splits
from jepa_wm.data.distractors import apply_distractors_batch
from jepa_wm.eval.geometry import compute_effective_ranks
from jepa_wm.losses.anti_collapse import compute_kdr_sge_loss
from jepa_wm.losses.prediction import (
    compute_step_velocity_loss,
    get_horizon_schedule,
    log_cosh_loss,
)
from jepa_wm.models.world_model import JEPAWorldModel


MAX_TRAINABLE_PARAMS = 474_000


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _flat_param_snapshot(params: list[torch.nn.Parameter]) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in params]).clone()


def _relative_update_ratio(before: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    after = torch.cat([p.detach().float().reshape(-1) for p in params])
    denom = float(before.norm().item()) + 1e-12
    return float((after - before).norm().item()) / denom


def grad_cosine_similarity(
    loss_a: torch.Tensor,
    loss_b: torch.Tensor,
    params: list[torch.nn.Parameter],
) -> float | None:
    """Measure cosine similarity between encoder gradients of pred loss and reg loss."""
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
    device = loss_a.device
    dot = torch.zeros((), device=device, dtype=torch.float32)
    na2 = torch.zeros((), device=device, dtype=torch.float32)
    nb2 = torch.zeros((), device=device, dtype=torch.float32)
    for a, b in zip(ga, gb):
        if a is None or b is None:
            continue
        af = a.detach().float()
        bf = b.detach().float()
        dot = dot + (af * bf).sum()
        na2 = na2 + (af * af).sum()
        nb2 = nb2 + (bf * bf).sum()
    denom = torch.sqrt(na2 * nb2)
    if float(denom.item()) < 1e-12:
        return None
    return float((dot / denom).item())


def _file_sha256(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clean_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Strip torch.compile `_orig_mod.` prefixes so checkpoints are portable."""
    return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in module.state_dict().items()}


def _to_safe_primitives(obj: Any) -> Any:
    """Convert numpy objects into pure-Python primitives safe for torch.load(weights_only=True)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _to_safe_primitives(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_safe_primitives(v) for v in obj)
    if isinstance(obj, list):
        return [_to_safe_primitives(v) for v in obj]
    return obj


def _serialize_np_legacy_state(state: tuple[Any, ...]) -> tuple[str, list[int], int, int, float]:
    return (str(state[0]), np.asarray(state[1], dtype=np.uint32).tolist(), int(state[2]), int(state[3]), float(state[4]))


def _deserialize_np_legacy_state(state: tuple[Any, ...] | list[Any]) -> tuple[str, np.ndarray, int, int, float]:
    return (str(state[0]), np.asarray(state[1], dtype=np.uint32), int(state[2]), int(state[3]), float(state[4]))


def save_checkpoint(
    path: Path,
    model: JEPAWorldModel,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    step: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = _to_safe_primitives(cfg.to_dict())
    payload = {
        "step": int(step),
        "model_state_dict": _clean_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_cfg": cfg_dict["model"],
        "loss_cfg": cfg_dict["loss"],
        "train_cfg": cfg_dict,
    }
    if extra:
        payload.update(extra)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train(cfg: TrainConfig, *, auto_action_dim: bool = False) -> dict[str, Any]:
    if cfg.seq_len < 3:
        raise ValueError(f"seq_len must be >= 3, got {cfg.seq_len}")
    if cfg.high_jerk_frac < 0.0 or cfg.high_jerk_frac > 1.0:
        raise ValueError(f"high_jerk_frac must be in [0, 1], got {cfg.high_jerk_frac}")

    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("highest" if (cfg.model.fp32_latent or cfg.amp_dtype == "none") else "high")
    data_sha256 = _file_sha256(cfg.data_path)

    raw = load_pusht_npz(cfg.data_path)
    dataset_action_dim = int(raw["actions"].shape[-1])
    if auto_action_dim:
        cfg.model.action_dim = dataset_action_dim
    elif dataset_action_dim != cfg.model.action_dim:
        raise ValueError(
            f"Dataset action_dim ({dataset_action_dim}) != ModelConfig.action_dim ({cfg.model.action_dim}). "
            "Pass matching --action-dim."
        )

    r_ckpt: dict[str, Any] | None = None
    if cfg.resume:
        resume_path = Path(cfg.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        r_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        r_tcfg = r_ckpt.get("train_cfg", {})
        r_split = r_ckpt.get("train_split", r_tcfg.get("train_split", None))
        if r_split is None or str(r_split) != cfg.train_split:
            raise ValueError(
                f"Refusing to resume checkpoint from train_split='{r_split}' into train_split='{cfg.train_split}'."
            )
        r_data_sha = r_ckpt.get("data_sha256", None)
        if data_sha256 is not None and r_data_sha != data_sha256:
            raise ValueError(f"Resume data_sha256 mismatch: ckpt={r_data_sha} vs cfg={data_sha256}")
        r_step = int(r_ckpt.get("step", 0))
        if r_step > cfg.total_steps:
            raise ValueError(f"Resume checkpoint step ({r_step}) exceeds total_steps ({cfg.total_steps}).")
        r_seed_val = r_tcfg.get("seed", None)
        if r_seed_val is not None and int(r_seed_val) != int(cfg.seed):
            raise ValueError(f"Resume seed mismatch: ckpt={r_seed_val} vs cfg={cfg.seed}")
        r_lcfg = r_ckpt.get("loss_cfg", None)
        if r_lcfg is not None and _to_safe_primitives(r_lcfg) != _to_safe_primitives(cfg.to_dict()["loss"]):
            raise ValueError("Resume loss_cfg mismatch; refusing to resume with altered loss configuration.")
        r_mcfg = r_ckpt.get("model_cfg", None)
        if r_mcfg is not None and _to_safe_primitives(r_mcfg) != _to_safe_primitives(cfg.to_dict()["model"]):
            raise ValueError("Resume model_cfg mismatch; refusing to load incompatible architecture.")
        r_dcfg = r_tcfg.get("distractor", None)
        if r_dcfg is not None and _to_safe_primitives(r_dcfg) != _to_safe_primitives(cfg.to_dict()["distractor"]):
            raise ValueError(f"Resume distractor mismatch: ckpt={r_dcfg} vs cfg={cfg.to_dict()['distractor']}")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    if cfg.train_split == "dev_train":
        raw = make_dev_splits(raw, dev_val_demos=cfg.dev_val_demos, seed=cfg.dev_split_seed)
        train_ds = PushTSequenceDataset(raw, split="dev_train", seq_len=cfg.seq_len)
    elif cfg.train_split == "train":
        train_ds = PushTSequenceDataset(raw, split="train", seq_len=cfg.seq_len)
    else:
        raise ValueError(f"Unsupported train_split '{cfg.train_split}'. Expected 'train' or 'dev_train'.")
    del raw

    if cfg.gpu_cache and device.type == "cuda":
        train_ds.enable_gpu_cache(device)
        print("Enabled GPU uint8 pixel cache.")

    model = JEPAWorldModel(cfg.model).to(device)
    param_info = model.param_breakdown()
    if param_info["total"] > MAX_TRAINABLE_PARAMS:
        raise ValueError(
            f"Model parameter count {param_info['total']:,} exceeds budget {MAX_TRAINABLE_PARAMS:,} ({param_info})"
        )
    print(f"Device={device} | Params={param_info['total']:,} ({param_info})")

    lr_enc = cfg.resolved_lr_enc()
    lr_pred = cfg.resolved_lr_pred()
    if lr_enc <= 0.0:
        raise ValueError(f"Encoder LR must be > 0 (got {lr_enc})")
    if not math.isfinite(float(cfg.grad_clip_enc)) or cfg.grad_clip_enc <= 0.0:
        raise ValueError(f"grad_clip_enc must be finite and > 0 (got {cfg.grad_clip_enc})")

    param_groups = [
        {"params": list(model.encoder.parameters()), "lr": lr_enc, "name": "encoder"},
        {"params": list(model.predictor.parameters()), "lr": lr_pred, "name": "predictor"},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    rng = np.random.default_rng(cfg.seed)
    ar_rng = np.random.default_rng(cfg.seed + 555)
    hist_gen = torch.Generator(device=device)
    hist_gen.manual_seed(cfg.seed + 333)
    diag_gen = torch.Generator(device=device)
    diag_gen.manual_seed(cfg.seed + 1234)
    reg_gen = torch.Generator(device=device)
    reg_gen.manual_seed(cfg.seed + 2345)
    dist_gen = torch.Generator(device=device)
    dist_gen.manual_seed(cfg.seed + 777)

    amp_enabled = cfg.amp_dtype in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp_dtype == "fp16" and device.type == "cuda"))

    start_step = 0
    if r_ckpt is not None:
        clean_sd = {
            k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v
            for k, v in r_ckpt["model_state_dict"].items()
        }
        model.load_state_dict(clean_sd)
        optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if r_ckpt.get("scaler_state_dict") is not None and scaler.is_enabled():
            scaler.load_state_dict(r_ckpt["scaler_state_dict"])
        start_step = int(r_ckpt.get("step", 0))
        rng_states = r_ckpt.get("rng_states", None)
        if rng_states is not None:
            random.setstate(tuple(rng_states["python_random"]))
            np.random.set_state(_deserialize_np_legacy_state(rng_states["np_global"]))
            rng.bit_generator.state = rng_states["np_batch_rng"]
            ar_rng.bit_generator.state = rng_states["np_ar_rng"]
            torch.set_rng_state(rng_states["torch_cpu"].cpu())
            if device.type == "cuda" and rng_states.get("torch_cuda_all") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng_states["torch_cuda_all"]])
            for g_name, gen_obj in (
                ("hist_gen", hist_gen),
                ("diag_gen", diag_gen),
                ("reg_gen", reg_gen),
                ("dist_gen", dist_gen),
            ):
                if g_name in rng_states:
                    gen_obj.set_state(rng_states[g_name].cpu())
        print(f"Resumed training from {cfg.resume} at step {start_step}/{cfg.total_steps}")

    if cfg.compile_model and hasattr(torch, "compile"):
        model.encoder.stem = torch.compile(model.encoder.stem)

    metrics_path = out_dir / "train_log.jsonl"
    if start_step > 0 and metrics_path.exists():
        kept_lines = []
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if int(rec.get("step", 0)) <= start_step:
                    kept_lines.append(line)
            except Exception:
                continue
        metrics_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "")
        log_mode = "a"
    else:
        log_mode = "w"

    def _capture_rng_states() -> dict[str, Any]:
        py_state = random.getstate()
        return {
            "python_random": (int(py_state[0]), tuple(int(x) for x in py_state[1]), py_state[2]),
            "np_global": _serialize_np_legacy_state(np.random.get_state()),
            "np_batch_rng": _to_safe_primitives(rng.bit_generator.state),
            "np_ar_rng": _to_safe_primitives(ar_rng.bit_generator.state),
            "torch_cpu": torch.get_rng_state().cpu(),
            "torch_cuda_all": [s.cpu() for s in torch.cuda.get_rng_state_all()] if device.type == "cuda" else None,
            "hist_gen": hist_gen.get_state().cpu(),
            "diag_gen": diag_gen.get_state().cpu(),
            "reg_gen": reg_gen.get_state().cpu(),
            "dist_gen": dist_gen.get_state().cpu(),
        }

    save_steps = set(cfg.save_every)
    save_latest_every = int(cfg.save_latest_every)
    enc_params = list(model.encoder.parameters())
    pred_params = list(model.predictor.parameters())
    lr_sched_steps = cfg.resolved_lr_schedule_steps()
    t_start = time.time()
    last_log: dict[str, Any] = {}

    model.train()
    with metrics_path.open(log_mode) as log_f:
        for step in range(start_step, cfg.total_steps):
            mult = lr_multiplier(step, lr_sched_steps, cfg.warmup_steps)
            optimizer.param_groups[0]["lr"] = lr_enc * mult
            optimizer.param_groups[1]["lr"] = lr_pred * mult

            batch = train_ds.sample_batch_gpu(
                cfg.batch_size,
                rng=rng,
                device=device,
                high_jerk_frac=cfg.high_jerk_frac,
                unique_ep=cfg.unique_ep_batch,
            )
            frames = apply_distractors_batch(batch["frames"], cfg.distractor, generator=dist_gen)
            actions = batch["actions"]

            is_big_bang_log = (step <= cfg.big_bang_until) and (step % cfg.big_bang_every == 0)
            step_1 = step + 1
            do_log = (
                (step % cfg.log_every == 0)
                or is_big_bang_log
                or (step_1 in save_steps)
                or (step_1 == cfg.total_steps)
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                active_hs, active_ws = get_horizon_schedule(
                    step=step,
                    max_horizon=cfg.seq_len - 2,
                    use_curriculum=cfg.loss.use_horizon_curriculum,
                    curriculum_mode=cfg.loss.curriculum_mode,
                    ar_mode=cfg.loss.ar_mode,
                    rng=ar_rng,
                )
                active_max_h = max(active_hs)

                need_full_seq = cfg.loss.ar_mode == "dense" and active_max_h >= cfg.seq_len - 2
                valid_vel_hs = (
                    [int(h) for h in cfg.loss.vel_loss_horizons if 2 <= int(h) <= active_max_h]
                    if cfg.loss.vel_loss_weight > 0.0
                    else []
                )
                base_reg_t = sorted({0, 1} | {1 + h for h in active_hs})
                mo_offsets = [int(o) for o in cfg.loss.multi_origin_offsets if o >= 1 and (o + 2) < cfg.seq_len]

                if need_full_seq:
                    z_seq = model.encode(frames)
                    z_curr_in, z_prev_in = z_seq[:, 1], z_seq[:, 0]
                    targets = z_seq[:, 2 : 2 + active_max_h]
                    z_reg = z_seq
                    sparse_target_pos = None
                    pos_map = None
                    reg_indices = base_reg_t
                else:
                    vel_idx: set[int] = set()
                    for vh in valid_vel_hs:
                        vel_idx.add(1 + vh)
                        vel_idx.add(1 + (vh - 1))
                    mo_idx: set[int] = set()
                    for off in mo_offsets:
                        mo_idx.add(off)
                        mo_idx.add(off + 1)
                        for h_s in active_hs:
                            if off + 1 + h_s < cfg.seq_len:
                                mo_idx.add(off + 1 + h_s)
                    req_idx = sorted(set(base_reg_t) | vel_idx | mo_idx)
                    idx_t = torch.tensor(req_idx, device=device, dtype=torch.long)
                    frames_sub = frames.index_select(1, idx_t)
                    z_sub = model.encode(frames_sub)
                    pos_map = {t_i: p_i for p_i, t_i in enumerate(req_idx)}
                    z_curr_in = z_sub[:, pos_map[1]]
                    z_prev_in = z_sub[:, pos_map[0]]
                    z_reg = z_sub
                    sparse_target_pos = {h: pos_map[1 + h] for h in active_hs}
                    for vh in valid_vel_hs:
                        sparse_target_pos[vh] = pos_map[1 + vh]
                        sparse_target_pos[vh - 1] = pos_map[vh]
                    targets = z_sub
                    reg_indices = [pos_map[t_i] for t_i in base_reg_t]

                if cfg.p_no_history >= 1.0:
                    has_prev = torch.zeros(cfg.batch_size, 1, device=device)
                elif cfg.p_no_history <= 0.0:
                    has_prev = torch.ones(cfg.batch_size, 1, device=device)
                else:
                    has_prev = (torch.rand(cfg.batch_size, 1, device=device, generator=hist_gen) >= cfg.p_no_history).float()

                preds, gates = model.rollout_from_latents(
                    z_curr=z_curr_in,
                    z_prev=z_prev_in,
                    actions=actions[:, 1 : 1 + active_max_h],
                    a_prev_init=actions[:, 0],
                    has_prev_init=has_prev,
                )

                with torch.autocast(device_type=device.type if device.type in ("cuda", "cpu") else "cpu", enabled=False):
                    pred_loss = preds.new_zeros((), dtype=torch.float32)
                    pred_metrics: dict[str, float] = {}
                    for h_s, w_s in zip(active_hs, active_ws):
                        tgt_s = (
                            targets[:, h_s - 1].float()
                            if sparse_target_pos is None
                            else targets[:, sparse_target_pos[h_s]].float()
                        )
                        lh_s = log_cosh_loss(preds[:, h_s - 1].float() - tgt_s, delta=cfg.loss.log_cosh_delta).mean()
                        pred_loss = pred_loss + w_s * lh_s
                        if h_s in (1, 2, 4, 8, 16, 25, 32):
                            pred_metrics[f"pred_k{h_s}"] = float(lh_s.detach().item())

                    if cfg.loss.vel_loss_weight > 0.0:
                        vel_loss, vel_metrics = compute_step_velocity_loss(
                            preds=preds.float(),
                            z_targets=targets.float(),
                            cfg=cfg.loss,
                            active_max_h=active_max_h,
                            sparse_target_pos=sparse_target_pos,
                        )
                        pred_loss = pred_loss + cfg.loss.vel_loss_weight * vel_loss
                        pred_metrics.update(vel_metrics)

                    if mo_offsets and cfg.loss.multi_origin_weight > 0.0:
                        mo_loss_sum = preds.new_zeros((), dtype=torch.float32)
                        mo_count = 0
                        for off in mo_offsets:
                            mo_hs = [(h_s, w_s) for h_s, w_s in zip(active_hs, active_ws) if off + 1 + h_s < cfg.seq_len]
                            if not mo_hs:
                                continue
                            mo_max_h = max(h_s for h_s, _ in mo_hs)
                            w_sum = sum(w_s for _, w_s in mo_hs)
                            if need_full_seq:
                                z_mo_curr, z_mo_prev = z_seq[:, off + 1], z_seq[:, off]
                            else:
                                assert pos_map is not None
                                z_mo_curr, z_mo_prev = z_sub[:, pos_map[off + 1]], z_sub[:, pos_map[off]]
                            mo_preds, _ = model.rollout_from_latents(
                                z_curr=z_mo_curr,
                                z_prev=z_mo_prev,
                                actions=actions[:, off + 1 : off + 1 + mo_max_h],
                                a_prev_init=actions[:, off],
                                has_prev_init=has_prev,
                            )
                            mo_l = preds.new_zeros((), dtype=torch.float32)
                            for h_s, w_s in mo_hs:
                                if need_full_seq:
                                    tgt_mo = z_seq[:, off + 1 + h_s].float()
                                else:
                                    assert pos_map is not None
                                    tgt_mo = z_sub[:, pos_map[off + 1 + h_s]].float()
                                mo_l = mo_l + (w_s / w_sum) * log_cosh_loss(
                                    mo_preds[:, h_s - 1].float() - tgt_mo, delta=cfg.loss.log_cosh_delta
                                ).mean()
                            mo_loss_sum = mo_loss_sum + mo_l
                            mo_count += 1
                        if mo_count > 0:
                            mo_avg = mo_loss_sum / float(mo_count)
                            mw = float(cfg.loss.multi_origin_weight)
                            pred_loss = (pred_loss + mw * mo_avg) / (1.0 + mw)
                            pred_metrics["pred_mo_loss"] = float(mo_avg.detach().item())

                    pred_metrics["pred_loss"] = float(pred_loss.detach().item())
                    pred_metrics["max_horizon"] = float(active_max_h)

                    reg_raw, reg_metrics = compute_kdr_sge_loss(
                        z_seq=z_reg.float(),
                        cfg=cfg.loss,
                        generator=reg_gen,
                        reg_indices=reg_indices,
                    )
                    reg_loss = cfg.loss.reg_weight * reg_raw
                    total_loss = pred_loss + reg_loss

            grad_cos = None
            if is_big_bang_log and cfg.loss.reg_weight > 0.0:
                grad_cos = grad_cosine_similarity(pred_loss, reg_loss, enc_params)

            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {total_loss.item()}")

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
            else:
                total_loss.backward()

            enc_gnorm = float(
                nn.utils.clip_grad_norm_(
                    model.encoder.parameters(), cfg.grad_clip_enc, error_if_nonfinite=True
                ).item()
            )
            pred_gnorm = float(
                nn.utils.clip_grad_norm_(
                    model.predictor.parameters(), cfg.grad_clip_pred, error_if_nonfinite=True
                ).item()
            )

            enc_snap = _flat_param_snapshot(enc_params) if do_log else None
            pred_snap = _flat_param_snapshot(pred_params) if do_log else None

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            u_e = _relative_update_ratio(enc_snap, enc_params) if enc_snap is not None else 0.0
            u_p = _relative_update_ratio(pred_snap, pred_params) if pred_snap is not None else 0.0

            if do_log:
                with torch.no_grad():
                    zf = z_reg.detach().float().reshape(-1, cfg.model.embed_dim)
                    if zf.shape[0] > 512:
                        idx_e = torch.randperm(zf.shape[0], device=zf.device, generator=diag_gen)[:512]
                        z_sub_np = zf[idx_e].cpu().numpy()
                    else:
                        z_sub_np = zf.cpu().numpy()
                    ranks = compute_effective_ranks(z_sub_np)
                    z_std = float(zf.std(dim=0).mean().item())
                    z_norm = float(zf.norm(dim=-1).mean().item())
                    gate_mean = float(gates.detach().float().mean().item())
                    gate_p90 = float(torch.quantile(gates.detach().float().reshape(-1), 0.90).item())
                record: dict[str, Any] = {
                    "step": step_1,
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "lr_enc": optimizer.param_groups[0]["lr"],
                    "lr_pred": optimizer.param_groups[1]["lr"],
                    "total_loss": float(total_loss.detach().item()),
                    "reg_weighted": float(reg_loss.detach().item()),
                    "enc_gnorm": enc_gnorm,
                    "pred_gnorm": pred_gnorm,
                    "u_enc": round(u_e, 6),
                    "u_pred": round(u_p, 6),
                    "grad_cos": grad_cos,
                    "z_std": z_std,
                    "z_norm": z_norm,
                    "gate_mean": gate_mean,
                    "gate_p90": gate_p90,
                    **ranks,
                    **pred_metrics,
                    **reg_metrics,
                }
                log_f.write(json.dumps(record) + "\n")
                log_f.flush()
                last_log = record
                if step_1 % cfg.log_every == 0 or step_1 == cfg.total_steps or step == 0:
                    print(
                        f"step={step_1:5d}/{cfg.total_steps} "
                        f"loss={record['total_loss']:.4f} "
                        f"pred={record['pred_loss']:.4f} "
                        f"reg={record['reg_weighted']:.4f} "
                        f"r_sv={record['r_sv']:.1f} "
                        f"gnorm=({enc_gnorm:.2f},{pred_gnorm:.2f}) "
                        f"t={record['elapsed_sec']:.1f}s"
                    )

            def _ckpt_extra() -> dict[str, Any]:
                return {
                    "action_mean": train_ds.action_mean.tolist(),
                    "action_std": train_ds.action_std.tolist(),
                    "train_split": cfg.train_split,
                    "dev_val_demos": cfg.dev_val_demos,
                    "dev_split_seed": cfg.dev_split_seed,
                    "data_sha256": data_sha256,
                    "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                    "rng_states": _capture_rng_states(),
                }

            if step_1 in save_steps:
                save_checkpoint(out_dir / f"ckpt_step{step_1}.pt", model, optimizer, cfg, step_1, extra=_ckpt_extra())
            if save_latest_every > 0 and (step_1 % save_latest_every == 0):
                save_checkpoint(out_dir / "ckpt_latest.pt", model, optimizer, cfg, step_1, extra=_ckpt_extra())

    save_checkpoint(
        out_dir / "ckpt_final.pt",
        model,
        optimizer,
        cfg,
        cfg.total_steps,
        extra={
            "action_mean": train_ds.action_mean.tolist(),
            "action_std": train_ds.action_std.tolist(),
            "train_split": cfg.train_split,
            "dev_val_demos": cfg.dev_val_demos,
            "dev_split_seed": cfg.dev_split_seed,
            "data_sha256": data_sha256,
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "rng_states": _capture_rng_states(),
        },
    )
    return last_log


def parse_args(argv: list[str] | None = None) -> tuple[TrainConfig, bool]:
    p = argparse.ArgumentParser(description="Train OpenJEPA-WM (strict zero stop-gradient).")
    p.add_argument("--data", default="data/pusht_48x48_gray.npz")
    p.add_argument("--output-dir", default="runs/pusht_seed42")
    p.add_argument("--action-dim", type=int, default=None, help="Action dim (auto-detected from dataset if omitted)")
    p.add_argument("--total-steps", type=int, default=15000)
    p.add_argument("--lr-schedule-steps", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=34)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-enc", type=float, default=None)
    p.add_argument("--lr-pred", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip-enc", type=float, default=0.5)
    p.add_argument("--grad-clip-pred", type=float, default=1.0)
    p.add_argument("--p-no-history", type=float, default=0.5)
    p.add_argument("--high-jerk-frac", type=float, default=0.25)
    p.add_argument("--train-split", default="train", choices=["train", "dev_train"])
    p.add_argument("--dev-val-demos", type=int, default=15)
    p.add_argument("--dev-split-seed", type=int, default=101)
    p.add_argument("--no-unique-ep-batch", action="store_true")
    p.add_argument("--gpu-cache", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--save-every", type=int, nargs="*", default=[6000, 15000])
    p.add_argument("--save-latest-every", type=int, default=2000)
    p.add_argument("--resume", default="")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log-every", type=int, default=200)

    # Loss & distractor overrides
    p.add_argument("--reg-weight", type=float, default=0.10)
    p.add_argument("--log-cosh-delta", type=float, default=0.15)
    p.add_argument("--kdr-sigma", type=float, default=0.5)
    p.add_argument("--sge-weight", type=float, default=0.05)
    p.add_argument("--sge-top-k", type=int, default=8)
    p.add_argument("--sge-gamma", type=float, default=0.45)
    p.add_argument("--vel-loss-weight", type=float, default=0.15)
    p.add_argument("--vel-loss-horizons", type=int, nargs="*", default=[2, 3, 4, 8, 25])
    p.add_argument("--multi-origin-offsets", type=int, nargs="*", default=[7])
    p.add_argument("--multi-origin-weight", type=float, default=0.25)
    p.add_argument("--distractor-mode", default="none", choices=["none", "gaussian", "moving_shapes"])
    p.add_argument("--gaussian-std", type=float, default=0.12)
    p.add_argument("--num-shapes", type=int, default=3)
    p.add_argument("--shape-intensity", type=float, default=0.35)

    a = p.parse_args(argv)
    mcfg = ModelConfig(action_dim=2 if a.action_dim is None else int(a.action_dim))
    lcfg = LossConfig(
        reg_weight=a.reg_weight,
        log_cosh_delta=a.log_cosh_delta,
        kdr_sigma=a.kdr_sigma,
        sge_weight=a.sge_weight,
        sge_top_k=a.sge_top_k,
        sge_gamma=a.sge_gamma,
        vel_loss_weight=a.vel_loss_weight,
        vel_loss_horizons=tuple(int(h) for h in a.vel_loss_horizons),
        multi_origin_offsets=tuple(int(o) for o in a.multi_origin_offsets),
        multi_origin_weight=a.multi_origin_weight,
    )
    dcfg = DistractorConfig(
        mode=a.distractor_mode,
        gaussian_std=a.gaussian_std,
        num_shapes=a.num_shapes,
        shape_intensity=a.shape_intensity,
    )
    tcfg = TrainConfig(
        data_path=a.data,
        output_dir=a.output_dir,
        seq_len=a.seq_len,
        batch_size=a.batch_size,
        total_steps=a.total_steps,
        lr_schedule_steps=a.lr_schedule_steps,
        warmup_steps=a.warmup_steps,
        lr=a.lr,
        lr_enc=a.lr_enc,
        lr_pred=a.lr_pred,
        weight_decay=a.weight_decay,
        grad_clip_enc=a.grad_clip_enc,
        grad_clip_pred=a.grad_clip_pred,
        p_no_history=a.p_no_history,
        high_jerk_frac=a.high_jerk_frac,
        unique_ep_batch=not a.no_unique_ep_batch,
        train_split=a.train_split,
        dev_val_demos=a.dev_val_demos,
        dev_split_seed=a.dev_split_seed,
        gpu_cache=a.gpu_cache,
        seed=a.seed,
        device=a.device,
        amp_dtype=a.amp,
        save_every=tuple(int(s) for s in a.save_every),
        save_latest_every=a.save_latest_every,
        resume=a.resume,
        compile_model=a.compile,
        log_every=a.log_every,
        model=mcfg,
        loss=lcfg,
        distractor=dcfg,
    )
    return tcfg, (a.action_dim is None)


def main() -> None:
    cfg, auto_action_dim = parse_args()
    train(cfg, auto_action_dim=auto_action_dim)


if __name__ == "__main__":
    main()
