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

- **Encoder (`FactorizedTokenEncoder`, 189k params)**: lightweight ResNet stem on inverted `48x48` grayscale frames, attention pooling into 32 tokens, and a bounded block-Cayley metric projection (`BlockCayleyMetric`, singular values in `(0.65, 2.20)`). No final LayerNorm or L2 normalization, preserving latent distance scale for flat-L2 CEM.
- **Predictor (`GatedResidualPredictor`, 200k–202k params)**: latent gated residual MLP with 2-frame history and a linear action skip connection.
- **Loss (strict `-SG`)**: RBF kernel dispersion (`σ = 0.5`) with a hinge norm anchor and a light floor on the top-8 covariance eigenvalues, jointly trained with multi-horizon `log-cosh` rollout prediction and latent velocity consistency.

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
