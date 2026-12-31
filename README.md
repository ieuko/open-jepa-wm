[English](README.md) | [日本語](README_ja.md)

# OpenJEPA-WM

A small (~388k-parameter) JEPA world model for `48x48` grayscale observations, trained end-to-end without stop-gradient (`-SG`), EMA target networks, pixel decoders, or state/reward labels.

The same domain-agnostic architecture and training hyperparameters run unmodified across all four official [LeWorldModel](https://arxiv.org/abs/2603.19312) benchmarks: **PushT, TwoRoom, Reacher, and OGBench-Cube**.

![Benchmark Results](results/figures/benchmark.png)

## Results

Models are trained for 15,000 steps on disjoint splits (`80%` train / `10%` probe / `10%` held-out validation) and evaluated with 200-episode open-loop flat-L2 CEM planning (horizon 25, 50-step budget), averaged over 3 training seeds (`42, 43, 44`). Because this uses a unified `48x48` grayscale (`frame_skip=1`, 30 CEM iterations, 200-episode) evaluation setup across all tasks, the numbers below are not an apples-to-apples comparison with the published LeWorldModel results.

| Environment | Task | Params | Success Rate | 32-Step $R^2$ |
|---|---|---:|---:|---:|
| **PushT** (`swm/PushT-v1`) | 2D contact pushing | 388k | **90.2% ± 0.6%** | 0.950 |
| **TwoRoom** (`swm/TwoRoom-v1`) | 2D doorway navigation | 388k | **98.2% ± 1.5%** | 0.990 |
| **Reacher** (`swm/ReacherDMControl-v0`) | 2-joint torque reach | 388k | **97.3% ± 0.8%** | 0.976 |
| **OGBench-Cube** (`swm/OGBCube-v0`) | 3D arm + cube manipulation | 391k | **76.5% ± 1.0%** | 0.861 (cube) / 0.995 (arm) |

### Visual distractors (6k steps)

Trained and evaluated under matching visual noise with no invariance loss (200 episodes):

| Environment | Clean (15k) | Gaussian Noise ($\sigma = 0.12$) | Moving Shapes |
|---|---:|---:|---:|
| PushT | 90.2% | 83.5% | 84.0% |
| TwoRoom | 98.2% | 94.5% | 97.5% |
| Reacher | 97.3% | 84.0% | 29.0% |
| OGBench-Cube | 76.5% | 66.0% | 67.5% |

Known limitations:
- Long-horizon rollouts on unseen out-of-distribution PushT contact trajectories remain limited (32-step $R^2 = 0.31$).
- On Reacher, moving background shapes occlude the thin 2-pixel arm against the checkerboard floor, dropping 6k success to `29.0%` without an explicit invariance objective.

Per-seed training logs and evaluation metrics are in [`results/pusht/`](results/pusht/), [`results/tworoom/`](results/tworoom/), [`results/reacher/`](results/reacher/), and [`results/ogbench_cube/`](results/ogbench_cube/).

## Model

### 1. Encoder (~189k params)

A lightweight ResNet stem maps each `48×48` grayscale frame to a `24×24` feature grid, where 32 spatial attention heads pool 2D token coordinates (64-D).

Under stop-gradient-free (`-SG`) training, a standard linear layer tends to collapse along most singular directions. We instead split the features into four blocks and project $64 \to 128$ dimensions using linear maps with bounded singular values (`BlockCayleyMetric`):

$$
M_g = Q_g U_g \mathrm{diag}(s_g) V_g^\top, \qquad s_g \in (0.65, 2.20)
$$

where $Q_g$ is a fixed semi-orthogonal frame and $U_g, V_g \in \mathrm{SO}(16)$ are parameterized via the Cayley transform. Bounding $s_g$ keeps the latent metric well-conditioned, and omitting final `LayerNorm` or $\ell_2$ normalization preserves Euclidean distance scale for planning.

### 2. Predictor (~200k params)

To infer velocity from grayscale frames, the predictor takes a 2-frame history $(z_t, z_t - z_{t-1}, a_t, a_{t-1})$, dropping the previous frame 50% of the time during training so step-0 planning works without history. A 2-layer residual MLP updates the latent state as:

$$
\hat z_{t+1} = z_t + \sigma(g_t) \odot \Delta_t + W_a [a_t, a_{t-1}]
$$

The gate $\sigma(g_t)$ is initialized near 0.1 so stationary objects do not drift over long rollouts, while the linear skip $W_a$ gives actions a direct path into latent displacements.

### 3. Stop-Gradient-Free Loss (`-SG`) & Planning

Gradients flow through both predictions $\hat z_{t+h}$ and encoded targets $z_{t+h}$ (no `.detach()`, no EMA target network):

$$
\mathcal L = \mathcal L_{\mathrm{pred}} + \lambda \mathcal L_{\mathrm{reg}}
$$

- **Prediction ($\mathcal L_{\mathrm{pred}}$)**: Multi-horizon `log-cosh` rollout error ($h = 1, \dots, 32$) plus latent velocity matching between $(\hat z_{t+h} - \hat z_{t+h-1})$ and $(z_{t+h} - z_{t+h-1})$.
- **Anti-collapse ($\mathcal L_{\mathrm{reg}}$)**: Equalizing variance across all 128 dimensions (as in VICReg or SIGReg) fills unused axes with background noise. Instead, we combine RBF kernel repulsion $\exp(-\lVert z_i - z_j \rVert_2^2 / 2\sigma^2)$, a soft hinge norm bound $\lVert z \rVert_2^2 / D \le 1$, and a variance floor on **only the top 8 covariance eigenvalues**, leaving the remaining dimensions free to stay quiet.

At test time, isotropic CEM rolls out candidate action sequences over horizon $H = 25$ and minimizes $\lVert \hat z_{t+H} - z_{\mathrm{goal}} \rVert_2^2$ directly, with no reward model or value head.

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
