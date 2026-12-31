[English](README.md) | [日本語](README_ja.md)

# OpenJEPA-WM

`48×48` グレースケール画像から学習する小型 JEPA ワールドモデル（約 388k パラメータ）です。Stop-Gradient（`-SG`）、EMA ターゲットネットワーク、ピクセルデコーダ、状態・報酬ラベルを一切使わずに学習します。

同一のドメイン汎用アーキテクチャとハイパーパラメータのまま、[LeWorldModel](https://arxiv.org/abs/2603.19312) 公式の 4 環境（**PushT・TwoRoom・Reacher・OGBench-Cube**）すべてで検証しています。

![ベンチマーク結果](results/figures/benchmark.png)

## 結果

全 4 環境で重複なしの分割（`80%` train / `10%` probe / `10%` val）を用いて 15,000 ステップ学習し、200 エピソードの open-loop flat-L2 CEM（ホライズン 25、予算 50 ステップ）を 3 シード（`42, 43, 44`）で平均した結果です。

| 環境 | タスク | Params | 成功率 | 32-step R² |
|---|---|---:|---:|---:|
| **PushT** (`swm/PushT-v1`) | 2D 剛体接触押し出し | 388k | **90.2% ± 0.6%** | 0.950 |
| **TwoRoom** (`swm/TwoRoom-v1`) | 2D ドア経由移動 | 388k | **98.2% ± 1.5%** | 0.990 |
| **Reacher** (`swm/ReacherDMControl-v0`) | 2 関節トルク制御 | 388k | **97.3% ± 0.8%** | 0.976 |
| **OGBench-Cube** (`swm/OGBCube-v0`) | 3D アーム＋立方体操作 | 391k | **76.5% ± 1.0%** | 0.861（立方体）/ 0.995（腕） |

### 背景ノイズ耐性（6k steps）

ノイズ不変損失を入れず、同一ノイズ環境で学習・評価した結果（200 エピソード）です。

| 環境 | Clean（15k） | Gaussian Noise（`σ = 0.12`） | Moving Shapes（動く図形） |
|---|---:|---:|---:|
| PushT | 90.2% | 83.5% | 84.0% |
| TwoRoom | 98.2% | 94.5% | 97.5% |
| Reacher | 97.3% | 84.0% | 29.0% |
| OGBench-Cube | 76.5% | 66.0% | 67.5% |

既知の課題:
- 学習データから外れた未知の PushT 接触軌道（OOD）での 32 ステップ自己回帰予測は `R² = 0.31` にとどまります。
- Reacher の Moving Shapes では、チェッカーボード床上の細い 2 画素アームが移動図形で隠れるため、ノイズ不変損失なしでは 6k 成功率が `29.0%` まで低下します。

各シードの学習ログと評価指標は [`results/pusht/`](results/pusht/)、[`results/tworoom/`](results/tworoom/)、[`results/reacher/`](results/reacher/)、[`results/ogbench_cube/`](results/ogbench_cube/) にあります。

## モデル構成

- **Encoder（`FactorizedTokenEncoder`, 189k params）**: 反転した `48×48` グレースケール画像に軽量 ResNet ステムを適用し、32 トークンへ注意プーリングしたのち、特異値を `(0.65, 2.20)` に抑えた有界ブロック Cayley 計量射影（`BlockCayleyMetric`）で潜在空間へ写像します。flat-L2 CEM の距離スケールを保つため、末尾の LayerNorm や L2 正規化は入れていません。
- **Predictor（`GatedResidualPredictor`, 200k–202k params）**: 2 フレーム履歴と行動からの線形スキップ経路を持つ潜在空間のゲート付き残差 MLP です。
- **損失関数（厳密 `-SG`）**: RBF カーネル分散反発（`σ = 0.5`）＋ヒンジノルム制約＋上位 8 固有値フロア正則化を、マルチホライズンの `log-cosh` ロールアウト誤差および潜在速度一貫性損失と同時に最適化します。

## 使い方

```bash
# インストールと単体テスト
pip install -e ".[env,dev]"
python -m pytest -v tests

# データセットの準備（pusht | tworoom | reacher | cube | all）
bash scripts/prepare_data.sh pusht

# 学習（15k steps）と評価（200エピソード CEM + ロールアウトプローブ）
bash scripts/train_eval.sh pusht 42
```

Python CLI から直接実行する場合（行動次元 `action_dim` はデータセットから自動判定されます）:

```bash
python -m jepa_wm.train --data data/pusht_48x48_gray.npz --output-dir runs/pusht_seed42
python -m jepa_wm.eval.evaluate --ckpt runs/pusht_seed42/ckpt_final.pt --data data/pusht_48x48_gray.npz --ood-data data/pusht_ood_eval.npz --out-dir runs/pusht_seed42/eval
```

## ライセンス

MIT ([LICENSE](LICENSE))
