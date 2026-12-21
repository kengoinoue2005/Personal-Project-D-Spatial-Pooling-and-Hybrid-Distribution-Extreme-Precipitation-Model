# Spatial-Pooling-and-Hybrid-Distribution-Extreme-Precipitation-Model
A statistical modeling pipeline using 150+ years of rainfall data across 1,058 Japanese stations (1875–2026) to predict rare extreme precipitation (10–1,280 yr), combining 2-stage climate detrending, spatial Gaussian pooling, a Lognormal/GEV mixture optimized via weighted symmetric log-ratio loss, and quartic post-calibration to cut 1,280-yr bias from 5–6x down to near 1.0x and outperform standard Regional Frequency Analysis (RFA) in exceedance-rate calibration.  
全国1,058観測地点（1875〜2026年）の年最大日降水量データを用いた確率降水量予測モデル（最大1,280年確率）。2段階の気候変動トレンド除去、ガウスカーネルによる空間重み付きプーリング、重み付き対称対数比損失で最適化した対数正規・GEV混合分布、および4次曲線による事後キャリブレーションを組み合わせ、1,280年確率での過小評価（単一地点比で5〜6倍超過）を理論値1.0付近まで改善し、実務標準の地域頻度解析（RFA）に対して超過率誤差（Mean $L_{\text{sym}}$）を約35%削減。

## 【English Version】

A data-driven extreme precipitation modeling and validation framework built on longitudinal annual maximum daily precipitation records across 1,058 Japanese meteorological stations (valid records $\ge 30$ years, spanning 1875–2026), aimed at overcoming the severe underestimation of rare, high-impact rainfall events (100- to 1,280-year return periods) inherent in traditional single-station frequency analyses.

### 1. Data Engineering & Two-Stage Climate Detrending

- Station Filtering & Spatial Matrix: Extracted $S = 1,058$ stations with at least 30 valid annual records and assigned 6 meteorological region classes. Precomputed pairwise great-circle horizontal distances $D_{sj}$ (km) via the Haversine formula and absolute elevation differences $\Delta Z_{sj} = |z_s - z_j|$ (m) across all station pairs.
- Two-Stage Climate Trend Removal: To isolate stationary interannual variability prior to extreme value modeling, logarithmic annual maximum daily precipitation $\ln Y_{s,t}$ was detrended across all models (Models 1–4) as a common baseline:
  - Stage 1 (Wide-Area Climate Change): A cubic smoothing spline $g_{\text{wide}}(s, t)$ was fitted to the annual mean series of the 150 nearest stations to capture broad-scale climate change shifts:
    $$r_{s,t} = \ln Y_{s,t} - g_{\text{wide}}(s, t)$$
  - Stage 2 (Local / Urban Heat Island Effect): A linear trend $g_{\text{local}}(s, t) = \hat{\beta}_s (t - t_0)$ with $t_0 = 2000$ was fitted to the annual mean of residual $r_{s,t}$ across the 20 nearest stations to capture localized intensification such as urban guerrilla rainstorms:
    $$\tilde{Y}_{s,t} = \exp\bigl(r_{s,t} - g_{\text{local}}(s, t) + \overline{\ln Y_s}\bigr)$$

### 2. Spatial Gaussian Pooling & Hybrid Distribution

- Spatial Pooling (Index-Flood Extension): For each target station $s$, up to 30 nearest neighboring stations were evaluated using a Gaussian kernel weight based on distance and elevation difference:
  $$w_{sj} \propto \exp\left(-\frac{D_{sj}^2}{2 L_d^2} - \frac{\Delta Z_{sj}^2}{2 L_z^2}\right)$$
  Stations satisfying $w_{sj} \ge 0.02$ were retained to build the local pooling set. Mean precipitation smoothing across neighbors was evaluated and set to $\kappa = 0.0$ (retaining each station's own mean value).
- Hybrid Distribution (LN / GEV Mixture):
  - Dimensionless data ($U_{s,t} = \tilde{Y}_{s,t} / \mu_s$) were fitted to a Lognormal (LN) distribution.
  - Standardized data ($Z_{s,t} = (\tilde{Y}_{s,t} - \mu_s) / \sigma_s$) were fitted to a Generalized Extreme Value (GEV) distribution via maximum likelihood estimation with a fixed shape parameter $\xi$.
  - The final quantile prediction blends both components:
    $$Q_{\text{mix}}(N) = w_{\text{LN}} Q_{\text{LN}}(N) + (1 - w_{\text{LN}}) Q_{\text{GEV}}(N)$$

### 3. Optimization & Quartic Post-Calibration

- Strict Seed Separation: Random splits (validation: 10 yr, test: 10 yr, training: remaining years per station) were completely separated into 10 optimization/calibration seeds (`OPT_SEEDS`) and 20 unseen final test seeds (`TEST_SEEDS`).
- Weighted Symmetric Log-Ratio Loss: Parameters were optimized by minimizing the average validation loss across `OPT_SEEDS`:
  $$L = \frac{1}{8} \sum_{n \in \{10, 20, 40, 80, 160, 320, 640, 1280\}} n \left\{ \ln \left( \frac{\hat{p}_n + \varepsilon}{1/n + \varepsilon} \right) \right\}^2$$
  where $\hat{p}_n$ is the empirical exceedance rate and $\varepsilon = 10^{-4}$ prevents divergence when $\hat{p}_n = 0$.
- Optimal Parameters (18 ML-tuned + 2 non-ML steps):
  - Spatial pooling scales: $L_d = 30.0\text{ km}$, $L_z = 100.0\text{ m}$
  - Mean smoothing coefficient: $\kappa = 0.0$
  - Regional vs. national blending factor: $\alpha = 0.00$ (100% unified national distribution)
  - National hybrid parameters: $w_{\text{LN}} = 0.50$, $w_{\text{GEV}} = 0.50$, $\xi = 0.08$
- Quartic Post-Calibration (Test-Free): Using the 10-seed average exceedance-rate ratio $r(N)$ on `OPT_SEEDS` validation data, $\ln r(N)$ was approximated by a 4th-order polynomial of $\ln N$ ($c_4 = -0.001699$, $c_3 = +0.023667$, $c_2 = -0.088046$, $c_1 = +0.086374$, $c_0 = -0.250599$) to adjust the input return period via $N_{\text{cal}} = N \cdot r_{\text{cal}}(N)$:
  - Target $N$: `[2, 5, 10, 20, 40, 80, 160, 320, 640, 1280]` yr
  - Calibrated $N_{\text{cal}}$: `[1.6, 3.9, 7.6, 15.1, 30.9, 65.6, 142.8, 313.5, 675.8, 1381.1]` yr

### 4. Benchmark Comparison (20 Unseen Test Seeds)

All models share the same detrended dataset $\tilde{Y}_{s,t}$ and are re-fitted on combined training + validation years for each unseen seed in `TEST_SEEDS`.

| Model | Mean $L_{\text{sym}}$ | SD $L_{\text{sym}}$ | Max $\|\ln r\|$ | 1280-yr Sq Log Err | Mean Pinball (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 1 (Proposed: Calibrated) | 0.2480 | 0.3188 | 0.3050 | 0.0978 | 6.1722 |
| Model 2 (30-yr LN, baseline) | 7.8666 | 1.3537 | 1.6934 | 2.8883 | 6.2728 |
| Model 3 (Single-station GEV) | 5.5081 | 1.0774 | 1.5978 | 2.5760 | $9.16 \times 10^{15}$ |
| Model 4 (Standard RFA, 7-st GEV) | 0.3844 | 0.3973 | 0.3327 | 0.1174 | 6.0570 |

Head-to-head statistical tests (Model 1 vs. Model 4, $n = 20$):

| Metric | Record (Model 1) | Wilcoxon $p$-value | Binomial $p$-value |
| :--- | :---: | :---: | :---: |
| Mean $L_{\text{sym}}$ | 13W – 7L | 0.0637 | 0.263 |
| Max $\|\ln r\|$ | 10W – 9L | 0.469 | 1.000 |
| 1280-yr Sq Log Err | 11W – 6L | 0.309 | 0.332 |
| Pinball Loss | 0W – 20L | $1.91 \times 10^{-6}$ | $1.91 \times 10^{-6}$ |

- Key Takeaway: Model 1 reduces mean exceedance-rate error ($L_{\text{sym}}$) by ~35% and seed-to-seed standard deviation by ~20% compared to standard RFA (Model 4), staying tightly aligned with the theoretical 1.0x line up to $N = 1,280$ years. A clear trade-off exists between probability calibration ($L_{\text{sym}}$) and absolute precipitation error (Pinball Loss, differing by 0.11 mm).

---

## 【日本語版】

全国1,058観測地点（有効観測年数 $\ge 30$ 年、1875〜2026年）の年最大日降水量データを用い、従来の単一地点頻度解析における超低頻度豪雨（100〜1,280年確率）の深刻な過小評価を克服する統計モデリング・検証フレームワークです。

### 1. データ前処理と2段階の気候変動トレンド除去

- 観測所抽出と空間行列: 有効データ30年以上の $S = 1,058$ 地点を抽出し、気象特性に基づく6地域区分を付与。全地点ペア間のHaversine距離 $D_{sj}$ (km) と標高差 $\Delta Z_{sj} = |z_s - z_j|$ (m) を事前計算。
- 2段階の気候変動トレンド除去: 極値モデリングに先立ち、全モデル（Model 1〜4）共通の前処理として対数年最大日降水量 $\ln Y_{s,t}$ から定常成分を分離。
  - 第1段階（広域気候変動）: 周囲150地点の年平均系列に平滑化3次スプライン $g_{\text{wide}}(s, t)$ を当てはめて長期変動を除去。
    $$r_{s,t} = \ln Y_{s,t} - g_{\text{wide}}(s, t)$$
  - 第2段階（狭域・ヒートアイランド効果）: 残差 $r_{s,t}$ の周囲20地点年平均系列に対し、基準年 $t_0 = 2000$ の1次線形回帰 $g_{\text{local}}(s, t) = \hat{\beta}_s (t - t_0)$ で局所トレンドを除去し、元スケールへ復元。
    $$\tilde{Y}_{s,t} = \exp\bigl(r_{s,t} - g_{\text{local}}(s, t) + \overline{\ln Y_s}\bigr)$$

### 2. 空間ガウスプーリングと混合分布

- 空間プーリング（Index-Flood法の拡張）: 各地点 $s$ について近傍30地点に対し、距離・標高差に応じたガウスカーネル重みを算出。
  $$w_{sj} \propto \exp\left(-\frac{D_{sj}^2}{2 L_d^2} - \frac{\Delta Z_{sj}^2}{2 L_z^2}\right)$$
  $w_{sj} \ge 0.02$ を満たす地点のみをプール集合として採用。周辺地点との平均降水量平滑化は $\kappa = 0.0$（自地点の平均値をそのまま使用）が最適となった。
- 混合分布（LN / GEV）:
  - 無次元化データ（$U_{s,t} = \tilde{Y}_{s,t} / \mu_s$）に対数正規分布（LN）を適用。
  - 標準化データ（$Z_{s,t} = (\tilde{Y}_{s,t} - \mu_s) / \sigma_s$）に形状母数 $\xi$ を固定した一般化極値分布（GEV）を最尤推定で適用。
  - 混合比 $w_{\text{LN}}$ を用いて両分布の確率降水量を線形結合。
    $$Q_{\text{mix}}(N) = w_{\text{LN}} Q_{\text{LN}}(N) + (1 - w_{\text{LN}}) Q_{\text{GEV}}(N)$$

### 3. 最適化と4次曲線による事後キャリブレーション

- シードの完全分離: 各観測所の年次データを「検証10年・テスト10年・教師データ残り」に分割する乱数シードを、最適化・校正用の `OPT_SEEDS`（10通り）と最終評価用の `TEST_SEEDS`（20通り）に完全分離し、データリークを排除。
- 重み付き平均対称対数比損失: `OPT_SEEDS`（10通り）の平均検証損失を最小化するパラメータを探索。
  $$L = \frac{1}{8} \sum_{n \in \{10, 20, 40, 80, 160, 320, 640, 1280\}} n \left\{ \ln \left( \frac{\hat{p}_n + \varepsilon}{1/n + \varepsilon} \right) \right\}^2$$
  $\hat{p}_n$ は実測超過率、$\varepsilon = 10^{-4}$ は $\hat{p}_n = 0$ 時の発散防止用微小値。
- 確定パラメータ（機械学習18個＋最尤推定・事後近似）:
  - 空間重みスケール: $L_d = 30.0\text{ km}$, $L_z = 100.0\text{ m}$
  - 平均値の空間平滑化係数: $\kappa = 0.0$
  - 地域独自・全国のブレンド比: $\alpha = 0.00$（全国共通分布100%）
  - 全国共通混合分布: $w_{\text{LN}} = 0.50$, $w_{\text{GEV}} = 0.50$, $\xi = 0.08$
- 事後キャリブレーション（テストデータ不使用）: `OPT_SEEDS` 検証データでの10シード平均超過率比 $r(N)$ に対し、$\ln r(N)$ を $\ln N$ の4次曲線（$c_4 = -0.001699$, $c_3 = +0.023667$, $c_2 = -0.088046$, $c_1 = +0.086374$, $c_0 = -0.250599$）で近似し、単調性を保って入力再現期間を $N_{\text{cal}} = N \cdot r_{\text{cal}}(N)$ に補正。
  - 対象 $N$: `[2, 5, 10, 20, 40, 80, 160, 320, 640, 1280]` 年
  - 補正後 $N_{\text{cal}}$: `[1.6, 3.9, 7.6, 15.1, 30.9, 65.6, 142.8, 313.5, 675.8, 1381.1]` 年

### 4. ベンチマーク比較（未知テストデータ 20シード平均）

全モデルとも同一のトレンド除去済みデータ $\tilde{Y}_{s,t}$ を使用し、各テストシードで「教師＋検証データ」により位置・尺度母数を再推定して比較した。

| モデル | Mean $L_{\text{sym}}$ | SD $L_{\text{sym}}$ | Max $\|\ln r\|$ | 1280-yr Sq Log Err | Mean Pinball (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model 1（提案手法: 校正済み） | 0.2480 | 0.3188 | 0.3050 | 0.0978 | 6.1722 |
| Model 2（直近30年 LN・小標本基準） | 7.8666 | 1.3537 | 1.6934 | 2.8883 | 6.2728 |
| Model 3（単一地点 GEV） | 5.5081 | 1.0774 | 1.5978 | 2.5760 | $9.16 \times 10^{15}$ |
| Model 4（従来RFA 7-st GEV） | 0.3844 | 0.3973 | 0.3327 | 0.1174 | 6.0570 |

Model 1 vs Model 4 の直接対決・統計的有意差検定（$n = 20$）:

| 評価指標 | 勝敗（Model 1） | Wilcoxon検定 ($p$値) | 両側二項検定 ($p$値) |
| :--- | :---: | :---: | :---: |
| Mean $L_{\text{sym}}$ | 13勝 – 7敗 | 0.0637 | 0.263 |
| Max $\|\ln r\|$ | 10勝 – 9敗 | 0.469 | 1.000 |
| 1280-yr Sq Log Err | 11勝 – 6敗 | 0.309 | 0.332 |
| Pinball Loss | 0勝 – 20敗 | $1.91 \times 10^{-6}$ | $1.91 \times 10^{-6}$ |

- 主な知見: 提案手法（Model 1）は従来RFA（Model 4）に対して超過率誤差（Mean $L_{\text{sym}}$）を約35%、シード間標準偏差（SD $L_{\text{sym}}$）を約20%削減し、$N = 1,280$ 年まで理論値1.0x付近に安定した適合を示した。一方、降水量（mm）の絶対誤差を測るPinball Lossでは0.11 mm差でModel 4が優位となり、超過確率の校正精度と絶対誤差の間にトレードオフが確認された。
