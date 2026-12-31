"""Unified evaluation CLI producing JSON metrics (rollout probes, geometry, and CEM)."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import torch
import numpy as np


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


def _src_tree_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()

from jepa_wm.config import DistractorConfig, ModelConfig
from jepa_wm.data.dataset import PushTSequenceDataset, load_pusht_npz, make_dev_splits
from jepa_wm.eval.cem import (
    evaluate_cem_cube,
    evaluate_cem_pusht,
    evaluate_cem_reacher,
    evaluate_cem_tworoom,
)
from jepa_wm.eval.geometry import compute_action_response_ratio, compute_geometry_metrics
from jepa_wm.eval.probes import encode_dataset_frames, evaluate_rollout_probes
from jepa_wm.models.world_model import JEPAWorldModel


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


def load_model_checkpoint(ckpt_path: str | Path, device: torch.device) -> tuple[JEPAWorldModel, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    mcfg_dict = dict(ckpt.get("model_cfg", {}))
    mcfg = ModelConfig(**{k: v for k, v in mcfg_dict.items() if k in ModelConfig.__dataclass_fields__})
    model = JEPAWorldModel(mcfg).to(device)
    clean_sd = {
        k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v
        for k, v in ckpt["model_state_dict"].items()
    }
    model.load_state_dict(clean_sd)
    model.eval()
    return model, ckpt


@torch.no_grad()
def extract_manifold_data(
    model: torch.nn.Module,
    val_ds: PushTSequenceDataset,
    device: torch.device,
    num_points: int = 3000,
    num_trajs: int = 5,
    traj_len: int = 34,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Extract held-out embeddings + 5 held-out 34-step trajectories for 3D viewer."""
    z_all, st_all = encode_dataset_frames(
        model, val_ds, device=device, max_frames=num_points
    )
    rng = np.random.default_rng(seed)
    valid_eps = [i for i, st in enumerate(val_ds.ep_states) if len(st) >= traj_len]
    picked = rng.choice(valid_eps, size=min(num_trajs, len(valid_eps)), replace=False)

    traj_z_enc = []
    traj_z_roll = []
    traj_st = []
    for ep_l in picked:
        px = val_ds.ep_pixels[int(ep_l)][:traj_len]
        act = (val_ds.ep_actions[int(ep_l)][:traj_len] - val_ds.action_mean) / val_ds.action_std
        st = val_ds.ep_states[int(ep_l)][:traj_len]
        x = torch.from_numpy(px).to(device=device, dtype=torch.float32).unsqueeze(1) / 255.0
        a = torch.from_numpy(act.astype(np.float32)).to(device=device).unsqueeze(0)
        z_e = model.encode(x)  # (T, D)
        preds, _ = model.rollout_from_latents(
            z_curr=z_e[1:2],
            z_prev=z_e[0:1],
            actions=a[:, 1 : traj_len - 1],
            a_prev_init=a[:, 0],
            has_prev_init=1.0,
        )
        z_r = torch.cat([z_e[:2], preds[0]], dim=0)
        traj_z_enc.append(z_e.cpu().numpy())
        traj_z_roll.append(z_r.cpu().numpy())
        traj_st.append(st)

    return {
        "z_points": z_all.astype(np.float32),
        "states_points": st_all.astype(np.float32),
        "traj_z_enc": np.stack(traj_z_enc, axis=0).astype(np.float32),
        "traj_z_roll": np.stack(traj_z_roll, axis=0).astype(np.float32),
        "traj_states": np.stack(traj_st, axis=0).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained JEPA world model checkpoint.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="data/pusht_48x48_gray.npz")
    parser.add_argument("--ood-data", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-cem-tasks", type=int, default=200)
    parser.add_argument("--skip-cem", action="store_true")
    parser.add_argument("--diagonal-cem", action="store_true", help="Also run official swm diagonal CEM")
    parser.add_argument("--cem-samples", type=int, default=300)
    parser.add_argument("--cem-topk", type=int, default=30)
    parser.add_argument("--cem-iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-seed", type=int, default=None, help="Separate RNG seed for sampling eval tasks")
    parser.add_argument("--cem-seed", type=int, default=None, help="Separate RNG seed for CEM noise")
    parser.add_argument("--legacy-shared-rng", action="store_true", help="Use legacy shared RNG across tasks")
    parser.add_argument("--goal-source", default="env_legacy", choices=["env_legacy", "env_separate", "dataset"])
    parser.add_argument("--eval-split", default="val", choices=["val", "dev_val"])
    parser.add_argument("--dev-val-demos", type=int, default=15)
    parser.add_argument("--dev-split-seed", type=int, default=101)
    parser.add_argument("--distractor-mode", default="none")
    parser.add_argument("--gaussian-std", type=float, default=0.12)
    parser.add_argument("--num-shapes", type=int, default=3)
    parser.add_argument("--shape-intensity", type=float, default=0.35)
    parser.add_argument("--min-k32-r2-for-cem", type=float, default=-1e9, help="Skip CEM if val k32 R^2 is below this threshold")
    parser.add_argument("--cem-workers", type=int, default=1, help="Parallel worker processes for CEM task evaluation")
    parser.add_argument("--env-name", default="auto", choices=["auto", "pusht", "tworoom", "reacher", "cube"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model_checkpoint(args.ckpt, device=device)
    ckpt_tcfg = ckpt.get("train_cfg", {})
    ckpt_train_split = str(ckpt.get("train_split", ckpt_tcfg.get("train_split", "train")))
    ckpt_dev_val_demos = ckpt.get("dev_val_demos", ckpt_tcfg.get("dev_val_demos", None))
    ckpt_dev_split_seed = ckpt.get("dev_split_seed", ckpt_tcfg.get("dev_split_seed", None))
    ckpt_act_mean = np.asarray(ckpt["action_mean"], dtype=np.float32) if "action_mean" in ckpt else None
    ckpt_act_std = np.asarray(ckpt["action_std"], dtype=np.float32) if "action_std" in ckpt else None

    raw = load_pusht_npz(args.data)
    if args.env_name == "auto":
        env_name = str(raw["env_name"].item()) if "env_name" in raw else "pusht"
    else:
        env_name = str(args.env_name)
    if env_name not in ("pusht", "tworoom", "reacher", "cube"):
        raise ValueError(f"Unsupported env_name: {env_name!r}")
    if args.eval_split == "dev_val":
        if ckpt_train_split != "dev_train":
            raise ValueError(
                f"Refusing to evaluate checkpoint trained on '{ckpt_train_split}' against 'dev_val' "
                "(would overlap training demos)."
            )
        if ckpt_dev_val_demos is not None and int(ckpt_dev_val_demos) != int(args.dev_val_demos):
            raise ValueError(
                f"dev_val_demos mismatch: checkpoint={ckpt_dev_val_demos}, arg={args.dev_val_demos}"
            )
        if ckpt_dev_split_seed is not None and int(ckpt_dev_split_seed) != int(args.dev_split_seed):
            raise ValueError(
                f"dev_split_seed mismatch: checkpoint={ckpt_dev_split_seed}, arg={args.dev_split_seed}"
            )
        raw_dev = make_dev_splits(raw, dev_val_demos=args.dev_val_demos, seed=args.dev_split_seed)
        probe_train_ds = PushTSequenceDataset(
            raw_dev, split="probe", seq_len=34, action_mean=ckpt_act_mean, action_std=ckpt_act_std
        )
        val_ds = PushTSequenceDataset(
            raw_dev, split="dev_val", seq_len=34, action_mean=ckpt_act_mean, action_std=ckpt_act_std
        )
    else:
        if ckpt_train_split == "dev_train":
            raise ValueError(
                "Refusing to evaluate checkpoint trained on 'dev_train' against held-out 'val' split "
                "(dev_train models must be screened strictly on 'dev_val')."
            )
        probe_train_ds = PushTSequenceDataset(
            raw, split="probe", seq_len=34, action_mean=ckpt_act_mean, action_std=ckpt_act_std
        )
        val_ds = PushTSequenceDataset(
            raw, split="val", seq_len=34, action_mean=ckpt_act_mean, action_std=ckpt_act_std
        )

    dist_cfg = DistractorConfig(
        mode=args.distractor_mode,
        gaussian_std=args.gaussian_std,
        num_shapes=args.num_shapes,
        shape_intensity=args.shape_intensity,
    )

    eval_ds = val_ds
    ood_metrics = None
    ood_indomain_metrics = None
    if args.ood_data:
        ood_path = Path(args.ood_data)
        if not ood_path.exists():
            raise FileNotFoundError(f"Requested --ood-data file not found: {ood_path}")
        raw_ood = load_pusht_npz(ood_path)
        ood_ds = PushTSequenceDataset(
            raw_ood,
            split="all",
            seq_len=34,
            action_mean=val_ds.action_mean,
            action_std=val_ds.action_std,
        )
        ood_metrics = evaluate_rollout_probes(
            model, probe_train_ds, ood_ds, device=device, seed=args.seed, distractor_cfg=dist_cfg, env_name=env_name
        )
        # In-domain OOD split probe (128 OOD train eps -> 128 OOD test eps, zero overlap)
        ood_eps = np.unique(raw_ood["episode_idx"])
        if len(ood_eps) >= 64:
            half = len(ood_eps) // 2
            raw_ood_split = dict(raw_ood)
            raw_ood_split["probe_episodes"] = ood_eps[:half]
            raw_ood_split["val_episodes"] = ood_eps[half:]
            ood_pt_ds = PushTSequenceDataset(
                raw_ood_split, split="probe", seq_len=34,
                action_mean=val_ds.action_mean, action_std=val_ds.action_std,
            )
            ood_te_ds = PushTSequenceDataset(
                raw_ood_split, split="val", seq_len=34,
                action_mean=val_ds.action_mean, action_std=val_ds.action_std,
            )
            ood_indomain_metrics = evaluate_rollout_probes(
                model, ood_pt_ds, ood_te_ds, device=device, seed=args.seed, distractor_cfg=dist_cfg, env_name=env_name
            )

    probe_metrics = evaluate_rollout_probes(
        model, probe_train_ds, eval_ds, device=device, seed=args.seed, distractor_cfg=dist_cfg, has_prev_init=1.0, env_name=env_name
    )
    probe_no_hist_metrics = evaluate_rollout_probes(
        model, probe_train_ds, eval_ds, device=device, seed=args.seed, distractor_cfg=dist_cfg, has_prev_init=0.0, env_name=env_name
    )

    manifold = extract_manifold_data(model, val_ds, device=device, seed=args.seed)
    geom_metrics = compute_geometry_metrics(
        manifold["z_points"],
        manifold["states_points"],
        z_trajs=list(manifold["traj_z_enc"]),
        num_pairs=20000,
        seed=args.seed,
        env_name=env_name,
    )
    geom_metrics["evaluated_on"] = f"clean_{args.eval_split}"
    action_ratio = compute_action_response_ratio(
        model, manifold["z_points"], manifold["states_points"], device=device, env_name=env_name
    )

    t_seed = args.seed if args.task_seed is None else int(args.task_seed)
    c_seed = args.seed if args.cem_seed is None else int(args.cem_seed)
    indep_rng = not args.legacy_shared_rng

    results = {
        "env_name": env_name,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _file_sha256(args.ckpt),
        "data_sha256": _file_sha256(args.data),
        "ood_data_sha256": _file_sha256(args.ood_data) if args.ood_data else None,
        "cem_py_sha256": _file_sha256(Path(__file__).resolve().with_name("cem.py")),
        "src_tree_sha256": _src_tree_sha256(),
        "step": int(ckpt.get("step", -1)),
        "train_seed": ckpt_tcfg.get("seed", None),
        "eval_seed": int(args.seed),
        "task_seed": int(t_seed),
        "cem_seed": int(c_seed),
        "train_split": ckpt_train_split,
        "dev_val_demos": ckpt_dev_val_demos,
        "dev_split_seed": ckpt_dev_split_seed,
        "eval_split": args.eval_split,
        "goal_source": args.goal_source,
        "method": "kdr_sge",
        "param_count": model.num_parameters(trainable_only=False),
        "param_breakdown": model.param_breakdown(),
        "cem_cfg": {
            "num_tasks": int(args.num_cem_tasks),
            "num_samples": int(args.cem_samples),
            "topk": int(args.cem_topk),
            "n_iters": int(args.cem_iters),
            "independent_rng": bool(indep_rng),
            "diagonal_cem": bool(args.diagonal_cem),
            "cem_workers": int(args.cem_workers),
            "min_k32_r2_for_cem": float(args.min_k32_r2_for_cem),
            "skip_cem": bool(args.skip_cem),
        },
        "distractor_mode": args.distractor_mode,
        "distractor_cfg": asdict(dist_cfg),
        "probes_val": probe_metrics,
        "probes_val_no_hist": probe_no_hist_metrics,
        "probes_ood": ood_metrics,
        "probes_ood_indomain": ood_indomain_metrics,
        "geometry": geom_metrics,
        "action_response": action_ratio,
    }

    k32_r2 = float(probe_metrics.get("k32", {}).get("r2_overall", float("-inf")))
    if not args.skip_cem and k32_r2 < float(args.min_k32_r2_for_cem):
        results["cem_skipped_reason"] = (
            f"k32_r2 ({k32_r2:.4f}) < min_k32_r2_for_cem ({args.min_k32_r2_for_cem:.4f})"
        )
    elif not args.skip_cem:
        cem_fn_map = {
            "pusht": evaluate_cem_pusht,
            "tworoom": evaluate_cem_tworoom,
            "reacher": evaluate_cem_reacher,
            "cube": evaluate_cem_cube,
        }
        cem_fn = cem_fn_map[env_name]
        cem_iso = cem_fn(
            model=model,
            dataset=val_ds,
            device=device,
            num_tasks=args.num_cem_tasks,
            num_samples=args.cem_samples,
            topk=args.cem_topk,
            n_iters=args.cem_iters,
            isotropic=True,
            seed=args.seed,
            task_seed=t_seed,
            cem_seed=c_seed,
            independent_task_rng=indep_rng,
            goal_source=args.goal_source,
            distractor_cfg=dist_cfg,
            num_workers=args.cem_workers,
        )
        results["cem_strict_iso"] = {k: v for k, v in cem_iso.items() if k != "tasks"}
        (out_dir / "cem_strict_iso_tasks.json").write_text(json.dumps(cem_iso["tasks"], indent=2))

        if args.diagonal_cem:
            cem_diag = cem_fn(
                model=model,
                dataset=val_ds,
                device=device,
                num_tasks=args.num_cem_tasks,
                num_samples=args.cem_samples,
                topk=args.cem_topk,
                n_iters=args.cem_iters,
                isotropic=False,
                seed=args.seed,
                task_seed=t_seed,
                cem_seed=c_seed,
                independent_task_rng=indep_rng,
                goal_source=args.goal_source,
                distractor_cfg=dist_cfg,
                num_workers=args.cem_workers,
            )
            results["cem_diagonal"] = {k: v for k, v in cem_diag.items() if k != "tasks"}

    (out_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
