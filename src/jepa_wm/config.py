"""Configuration dataclasses for OpenJEPA-WM."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json
import math


HORIZON_SCHEDULE_DEFAULT = (
    (500, (1, 2), (0.6, 0.4)),
    (2000, (1, 2, 4, 8), (0.35, 0.25, 0.20, 0.20)),
    (5000, (1, 2, 4, 8, 16), (0.25, 0.15, 0.15, 0.20, 0.25)),
    (10**9, (1, 2, 4, 8, 16, 25, 32), (0.20, 0.10, 0.10, 0.15, 0.15, 0.20, 0.10)),
)


@dataclass
class ModelConfig:
    img_size: int = 48
    in_channels: int = 1
    embed_dim: int = 128
    action_dim: int = 2
    hidden_dim: int = 256
    num_groups: int = 8
    res48_blocks: int = 1
    res24_blocks: int = 2
    num_tokens: int = 32
    softmax_temp: float = 1.0
    metric_groups: int = 4
    metric_s_min: float = 0.65
    metric_s_max: float = 2.20
    metric_seed: int = 20261228
    invert_input: bool = True
    fp32_latent: bool = True
    direct_action_path: bool = True
    direct_a0_init_std: float = 0.01
    gate_bias_init: float = -2.1972246
    delta_init_std: float = 0.02
    rms_eps: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.img_size, bool) or not isinstance(self.img_size, int) or self.img_size < 8 or self.img_size % 2 != 0:
            raise ValueError(f"img_size must be an even int >= 8, got {self.img_size!r}")
        if isinstance(self.action_dim, bool) or not isinstance(self.action_dim, int) or self.action_dim < 1:
            raise ValueError(f"action_dim must be an int >= 1, got {self.action_dim!r}")
        if isinstance(self.num_tokens, bool) or not isinstance(self.num_tokens, int) or self.num_tokens < 1:
            raise ValueError(f"num_tokens must be an int >= 1, got {self.num_tokens!r}")
        if isinstance(self.metric_groups, bool) or not isinstance(self.metric_groups, int) or self.metric_groups < 1:
            raise ValueError(f"metric_groups must be an int >= 1, got {self.metric_groups!r}")
        if self.embed_dim % self.metric_groups != 0:
            raise ValueError(f"embed_dim ({self.embed_dim}) must be divisible by metric_groups ({self.metric_groups})")
        if (self.num_tokens * 2) % self.metric_groups != 0:
            raise ValueError(
                f"num_tokens * 2 ({self.num_tokens * 2}) must be divisible by metric_groups ({self.metric_groups})"
            )
        if not (0.0 < float(self.metric_s_min) < float(self.metric_s_max)):
            raise ValueError(
                f"Expected 0 < metric_s_min < metric_s_max, got ({self.metric_s_min}, {self.metric_s_max})"
            )


@dataclass
class LossConfig:
    reg_weight: float = 0.10
    log_cosh_delta: float = 0.15
    use_horizon_curriculum: bool = True
    curriculum_mode: str = "smooth"  # "smooth" | "step"
    ar_mode: str = "stochastic_dense"  # "stochastic_dense" | "dense" | "sparse7"
    kdr_sigma: float = 0.5
    kdr_alpha_ep: float = 1.0
    kdr_alpha_norm: float = 0.5
    kdr_target_norm: float = 1.0
    kdr_use_hinge_norm: bool = True
    kdr_bounded_repulsion: bool = True
    sge_weight: float = 0.05
    sge_top_k: int = 8
    sge_gamma: float = 0.45
    vel_loss_weight: float = 0.15
    vel_loss_horizons: tuple[int, ...] = (2, 3, 4, 8, 25)
    multi_origin_offsets: tuple[int, ...] = (7,)
    multi_origin_weight: float = 0.25

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.kdr_sigma)) or float(self.kdr_sigma) <= 0.0:
            raise ValueError(f"kdr_sigma must be finite and > 0, got {self.kdr_sigma!r}")
        if not math.isfinite(float(self.reg_weight)) or float(self.reg_weight) < 0.0:
            raise ValueError(f"reg_weight must be finite and >= 0, got {self.reg_weight!r}")
        if float(self.sge_weight) > 0.0 and (
            isinstance(self.sge_top_k, bool) or not isinstance(self.sge_top_k, int) or self.sge_top_k < 1
        ):
            raise ValueError(f"sge_top_k must be an int >= 1 when sge_weight > 0, got {self.sge_top_k!r}")


@dataclass
class DistractorConfig:
    mode: str = "none"  # "none" | "gaussian" | "moving_shapes"
    gaussian_std: float = 0.12
    num_shapes: int = 3
    shape_intensity: float = 0.35
    shape_min_size: int = 4
    shape_max_size: int = 8


@dataclass
class TrainConfig:
    data_path: str = "data/pusht_48x48_gray.npz"
    output_dir: str = "runs/pusht_seed42"
    seq_len: int = 34
    batch_size: int = 128
    total_steps: int = 15000
    lr_schedule_steps: int | None = None
    warmup_steps: int = 300
    lr: float = 1e-3
    lr_enc: float | None = None
    lr_pred: float | None = None
    weight_decay: float = 1e-4
    grad_clip_enc: float = 0.5
    grad_clip_pred: float = 1.0
    p_no_history: float = 0.5
    high_jerk_frac: float = 0.25
    unique_ep_batch: bool = True
    train_split: str = "train"  # "train" | "dev_train"
    dev_val_demos: int = 15
    dev_split_seed: int = 101
    gpu_cache: bool = False
    seed: int = 42
    device: str = "auto"
    amp_dtype: str = "bf16"  # "bf16" | "fp16" | "none"
    save_every: tuple[int, ...] = (6000, 15000)
    save_latest_every: int = 2000
    resume: str = ""
    compile_model: bool = False
    log_every: int = 200
    big_bang_until: int = 1000
    big_bang_every: int = 50
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    distractor: DistractorConfig = field(default_factory=DistractorConfig)

    def resolved_lr_enc(self) -> float:
        return self.lr if self.lr_enc is None else self.lr_enc

    def resolved_lr_pred(self) -> float:
        return self.lr if self.lr_pred is None else self.lr_pred

    def resolved_lr_schedule_steps(self) -> int:
        if self.lr_schedule_steps is None or self.lr_schedule_steps <= 0:
            return self.total_steps
        return int(self.lr_schedule_steps)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
