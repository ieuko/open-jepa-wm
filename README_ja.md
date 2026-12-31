[English](README.md) | [日本語](README_ja.md)

# OpenJEPA-WM

`48×48` グレースケール画像から学習する小型 JEPA ワールドモデル（約 388k パラメータ）です。Stop-Gradient（`-SG`）、EMA ターゲットネットワーク、ピクセルデコーダ、状態・報酬ラベルを一切使わずに学習します。

同一のドメイン汎用アーキテクチャとハイパーパラメータのまま、[LeWorldModel](https://arxiv.org/abs/2603.19312) 公式の 4 環境（**PushT・TwoRoom・Reacher・OGBench-Cube**）すべてで検証しています。

![ベンチマーク結果](results/figures/benchmark.png)

## 結果

全 4 環境で重複なしの分割（`80%` train / `10%` probe / `10%` val）を用いて 15,000 ステップ学習し、200 エピソードの open-loop flat-L2 CEM（ホライズン 25、予算 50 ステップ）を 3 シード（`42, 43, 44`）で平均した結果です。なお、全環境を `48×48` グレースケール（`frame_skip=1`・CEM 30 反復・200 エピソード）の独自統一プロトコルで評価しているため、LeWorldModel 原論文の掲載数値と同一条件（apples-to-apples）での直接比較ではありません。

| 環境 | タスク | Params | 成功率 | 32-step $R^2$ |
|---|---|---:|---:|---:|
| **PushT** (`swm/PushT-v1`) | 2D 剛体接触押し出し | 388k | **90.2% ± 0.6%** | 0.950 |
| **TwoRoom** (`swm/TwoRoom-v1`) | 2D ドア経由移動 | 388k | **98.2% ± 1.5%** | 0.990 |
| **Reacher** (`swm/ReacherDMControl-v0`) | 2 関節トルク制御 | 388k | **97.3% ± 0.8%** | 0.976 |
| **OGBench-Cube** (`swm/OGBCube-v0`) | 3D アーム＋立方体操作 | 391k | **76.5% ± 1.0%** | 0.861（立方体）/ 0.995（腕） |

### 背景ノイズ耐性（6k steps）

ノイズ不変損失を入れず、同一ノイズ環境で学習・評価した結果（200 エピソード）です。

| 環境 | Clean (15k) | Gaussian Noise ($\sigma = 0.12$) | Moving Shapes（動く図形） |
|---|---:|---:|---:|
| PushT | 90.2% | 83.5% | 84.0% |
| TwoRoom | 98.2% | 94.5% | 97.5% |
| Reacher | 97.3% | 84.0% | 29.0% |
| OGBench-Cube | 76.5% | 66.0% | 67.5% |

既知の課題:
- 学習データから外れた未知の PushT 接触軌道（OOD）での 32 ステップ自己回帰予測は $R^2 = 0.31$ にとどまります。
- Reacher の Moving Shapes では、チェッカーボード床上の細い 2 画素アームが移動図形で隠れるため、ノイズ不変損失なしでは 6k 成功率が `29.0%` まで低下します。

各シードの学習ログと評価指標は [`results/pusht/`](results/pusht/)、[`results/tworoom/`](results/tworoom/)、[`results/reacher/`](results/reacher/)、[`results/ogbench_cube/`](results/ogbench_cube/) にあります。

## モデル構成

### 1. Encoder（約 189k params）

軽量な ResNet ステムで `48×48` グレースケール画像を `24×24` の特徴マップへ変換し、32 個の空間注意ヘッドで 2 次元の期待座標（64 次元）を抽出します。

Stop-Gradient なし（`-SG`）の学習では通常の線形層が特異値崩壊を起こしやすいため、特徴を 4 ブロックに分け、特異値の範囲を制限した線形写像（`BlockCayleyMetric`）で $64 \to 128$ 次元へ変換します。

$$
M_g = Q_g U_g \mathrm{diag}(s_g) V_g^\top, \qquad s_g \in (0.65, 2.20)
$$

ここで $Q_g$ は固定の半直交行列であり、 $U_g, V_g \in \mathrm{SO}(16)$ は Cayley 変換で表現された直交行列です。特異値 $s_g$ を有界に保つことで表現の潰れを防ぎ、末尾の `LayerNorm` や $\ell_2$ 正規化を省くことでプランニングに必要なユークリッド距離スケールを維持します。

### 2. Predictor（約 200k params）

単一フレームからは速度が分からないため、2 フレーム分の履歴 $(z_t, z_t - z_{t-1}, a_t, a_{t-1})$ を入力とします（過去フレームがない初手でも計画できるよう、学習時は 50% の確率で前フレームをマスクします）。2 層の残差 MLP により次時刻の潜在状態を予測します。

$$
\hat z_{t+1} = z_t + \sigma(g_t) \odot \Delta_t + W_a [a_t, a_{t-1}]
$$

ゲート $\sigma(g_t)$ を 0.1 付近から始めることで長期ロールアウト時の静止物体のドリフトを抑え、線形スキップ $W_a$ で行動から潜在変位へ直接勾配を通します。

### 3. 損失関数（厳密 `-SG`）とプランニング

予測値 $\hat z_{t+h}$ と教師側 $z_{t+h}$ の両方にそのまま勾配を流し（`.detach()`・EMA なし）、以下の目的関数を最小化します。

$$
\mathcal L = \mathcal L_{\mathrm{pred}} + \lambda \mathcal L_{\mathrm{reg}}
$$

- **予測損失** ($\mathcal L_{\mathrm{pred}}$): 最大 32 ステップ先までの自己回帰 `log-cosh` 誤差と、ステップ間の潜在速度 $(\hat z_{t+h} - \hat z_{t+h-1})$ と $(z_{t+h} - z_{t+h-1})$ の一致誤差。
- **崩壊防止正則化** ($\mathcal L_{\mathrm{reg}}$): VICReg や SIGReg のように全 128 次元の分散を均等化すると、余った次元に背景ノイズが詰まります。本モデルでは RBF カーネル反発 $\exp(-\lVert z_i - z_j \rVert_2^2 / 2\sigma^2)$ とノルム上限 $\lVert z \rVert_2^2 / D \le 1$ に加え、共分散の**上位 8 固有値のみ**に下限を設けることで、残りの次元が不要なノイズを拾わないようにしています。

推論時は報酬モデルや価値関数を使わず、等方 CEM でホライズン $H = 25$ の行動列をロールアウトし、ゴール画像との潜在距離 $\lVert \hat z_{t+H} - z_{\mathrm{goal}} \rVert_2^2$ を直接最小化します。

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
