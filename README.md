[English](README.md) | [日本語](README_ja.md)

# OpenJEPA-WM

A small (~388k-parameter) JEPA world model for `48x48` grayscale observations, trained end-to-end without stop-gradient (`-SG`), EMA target networks, pixel decoders, or state/reward labels.

The same domain-agnostic architecture and training hyperparameters run unmodified across all four official [LeWorldModel](https://arxiv.org/abs/2603.19312) benchmarks: **PushT, TwoRoom, Reacher, and OGBench-Cube**.

![Benchmark Results](results/figures/benchmark.png)

## Results

Models are trained for 15,000 steps on disjoint splits (`80%` train / `10%` probe / `10%` held-out validation) and evaluated with 200-episode open-loop flat-L2 CEM planning (horizon 25, 50-step budget), averaged over 3 training seeds (`42, 43, 44`).

| Environment | Task | Params | Success Rate | 32-Step R² |
|---|---|---:|---:|---:|
| **PushT** (`swm/PushT-v1`) | 2D contact pushing | 388k | **90.2% ± 0.6%** | 0.950 |
| **TwoRoom** (`swm/TwoRoom-v1`) | 2D doorway navigation | 388k | **98.2% ± 1.5%** | 0.990 |
| **Reacher** (`swm/ReacherDMControl-v0`) | 2-joint torque reach | 388k | **97.3% ± 0.8%** | 0.976 |
| **OGBench-Cube** (`swm/OGBCube-v0`) | 3D arm + cube manipulation | 391k | **76.5% ± 1.0%** | 0.861 (cube) / 0.995 (arm) |

### Visual distractors (6k steps)

Trained and evaluated under matching visual noise with no invariance loss (200 episodes):

| Environment | Clean (15k) | Gaussian Noise (`σ = 0.12`) | Moving Shapes |
|---|---:|---:|---:|
| PushT | 90.2% | 83.5% | 84.0% |
| TwoRoom | 98.2% | 94.5% | 97.5% |
| Reacher | 97.3% | 84.0% | 29.0% |
| OGBench-Cube | 76.5% | 66.0% | 67.5% |

Known limitations:
- Long-horizon rollouts on unseen out-of-distribution PushT contact trajectories remain limited (`32-Step R² = 0.31`).
- On Reacher, moving background shapes occlude the thin 2-pixel arm against the checkerboard floor, dropping 6k success to `29.0%` without an explicit invariance objective.

Per-seed training logs and evaluation metrics are in [`results/pusht/`](results/pusht/), [`results/tworoom/`](results/tworoom/), [`results/reacher/`](results/reacher/), and [`results/ogbench_cube/`](results/ogbench_cube/).

## Model

```text
Frame I_t (1×48×48)
  └─► ResNet Stem (24×24×64) ─► 32-Head Spatial Attention (64-D) ─► Block-Cayley Projection ─► z_t (128-D)

Latent Rollout (k = 1..H):
  [z_t, z_t − z_{t-1}, a_t, a_{t-1}] ─► Gated Residual MLP + Linear Action Skip ─► ẑ_{t+1} (128-D)
```

### 1. Encoder (`FactorizedTokenEncoder`, 188,544 params)

- **ResNet stem + 32-token attention pooling**: Each inverted grayscale frame (`1 - I_t`, `48×48`) passes through a small GroupNorm–SiLU ResNet stem (`48×48 → 24×24×64`). Thirty-two attention heads with learnable temperatures compute spatial softmax weights over the `24×24` grid and pool expected 2D coordinates (`64-D`). This lets the encoder track multiple scene parts without assuming a fixed object count or 2D rigid-body kinematics.
- **Bounded Block-Cayley metric (`BlockCayleyMetric`)**: Under stop-gradient-free (`-SG`) training, an unconstrained linear projection tends to suffer singular-value collapse—shrinking task-relevant axes while stretching a few directions. Instead, we map `64-D → 128-D` via 4 orthogonal Cayley blocks (`M_g = Q_g U_g diag(s_g) V_g^T`, `U_g, V_g ∈ SO(16)`) whose singular values `s_g` are strictly bounded in `(0.65, 2.20)`. This keeps the projection well-conditioned (`κ < 3.4`), and omitting final `LayerNorm` or L2 normalization preserves Euclidean distance scale for planning.

### 2. Predictor (`GatedResidualPredictor`, 199,680 / 201,984 params)

- **2-frame history with dropout**: Because a single frame cannot represent velocity, the predictor takes `[z_t, m_t(z_t − z_{t-1}), a_t, m_t a_{t-1}, m_t]`, where `m_t ∈ {0, 1}` indicates whether a previous frame is present. During training, history is dropped 50% of the time (`m_t = 0`) so step-0 planning works cleanly without past frames.
- **Near-identity gated residual + linear action skip**: A 2-layer `RMSNorm`–`SiLU` MLP (`hidden_dim = 256`) updates the latent state in FP32 as `ẑ_{t+1} = z_t + σ(g_t) ⊙ Δ_t + W_a [a_t, m_t a_{t-1}]`. Initializing the gate mostly closed (`σ(g_t) ≈ 0.1`) keeps stationary objects stable over 25–32 autoregressive steps, while the linear action skip `W_a` gives actions a direct gradient path into latent displacements and reduces multi-step control lag.

### 3. Training without Stop-Gradient (`-SG`)

Gradients flow symmetrically through both predicted latents `ẑ_{t+h}` and encoded future targets `z_{t+h}` (no `.detach()`, no EMA target network). Without care, minimizing prediction error alone collapses `z` to a constant—yet forcing equal variance across all 128 dimensions (as in isotropic regularizers like VICReg or SIGReg) fills unused axes with background noise and degrades long-horizon planning.

We instead optimize `L = L_pred + 0.10 · L_reg` with an **isotropy-free** regularizer:

- **Multi-horizon rollout + velocity loss (`L_pred`)**: `log-cosh` (`δ = 0.15`) autoregressive prediction error smoothly ramped from horizon `H = 2 → 32` and evaluated from two origins per 34-frame window, paired with step-to-step latent velocity matching (`ẑ_{t+h} − ẑ_{t+h-1}` vs `z_{t+h} − z_{t+h-1}`).
- **Isotropy-free anti-collapse (`L_reg`)**: Fixed-bandwidth RBF kernel dispersion (`σ = 0.5`) on both individual frames and window means pushes distinct states apart without equalizing variance across all 128 axes; a quartic hinge norm anchor (`||z||² / D > 1`) prevents unbounded scale growth; and a light spectral floor (`γ = 0.45`) acts **only on the top 8 covariance singular values**, leaving the remaining 120 dimensions free to stay quiet.

### 4. Planning (Flat-L2 CEM)

At test time, the current observation and goal image are encoded into `128-D`. Isotropic Cross-Entropy Method (`300` candidates, `30` elites, `30` iterations, horizon `25`, replanned every `25` steps within a `50`-step budget) rolls out candidate action sequences in latent space and directly minimizes `||ẑ_{t+25} − z_goal||²`—with no reward model, learned value head, or task-specific cost shaping.

## Usage

```bash
# install & run unit tests
pip install -e ".[env,dev]"
python -m pytest -v tests

# prepare datasets (pusht | tworoom | reacher | cube | all)
bash scripts/prepare_data.sh pusht

# train (15k steps) and evaluate (200-episode CEM + rollout probes)
bash scripts/train_eval.sh pusht 42
```

Or run the Python CLIs directly (`action_dim` is auto-detected from the dataset):

```bash
python -m jepa_wm.train --data data/pusht_48x48_gray.npz --output-dir runs/pusht_seed42
python -m jepa_wm.eval.evaluate --ckpt runs/pusht_seed42/ckpt_final.pt --data data/pusht_48x48_gray.npz --ood-data data/pusht_ood_eval.npz --out-dir runs/pusht_seed42/eval
```

## License

MIT ([LICENSE](LICENSE))
