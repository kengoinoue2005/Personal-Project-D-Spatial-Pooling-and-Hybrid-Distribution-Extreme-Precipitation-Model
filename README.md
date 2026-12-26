# ML model for estimationg extreme percipitation & flow rate
An end-to-end hydrological and statistical modeling framework built on long-term Japanese meteorological and river discharge records. This repository integrates two complementary projects covering both sides of the rainfall–runoff pipeline: 
- (1) nationwide extreme precipitation frequency analysis across 1,058 stations (1875–2026) for 10- to 1,280-year return periods
- (2) semi-distributed tank and nonlinear river routing modeling for hourly flood runoff forecasting in the Abe River basin (1996–2026). Together, they address rare flood risk quantification from extreme rainfall estimation down to watershed discharge simulation.

日本の長期気象・河川流量データに基づく、極端降水量の確率評価から河川流出・洪水予測までを一貫して扱う水文・統計モデリングフレームワーク。本リポジトリでは、
- (1) 全国1,058観測地点（1875〜2026年）の年最大日降水量を用いた10〜1,280年確率降水量予測モデル
- (2) 安倍川流域・奈良間観測所（1996〜2026年）の時間雨量・流量データを用いた準分布型タンク＆河道流下モデルの2つの成果物を統合し、極端気象から洪水流出に至る一連の現象をデータ駆動的かつ物理的な解釈性を保ちながら検証しています。

## (1)Extreme Percipitation Estimation From Past Data【English Version】

A data-driven extreme precipitation modeling and validation framework built on longitudinal annual maximum daily precipitation records across 1,058 Japanese meteorological stations (valid records $\ge 30$ years, spanning 1875–2026), aimed at overcoming the severe underestimation of rare, high-impact rainfall events (100- to 1,280-year return periods) inherent in traditional single-station frequency analyses.

### 1. Data Engineering & Two-Stage Climate Detrending

- Station Filtering & Spatial Matrix: Extracted $S = 1,058$ stations with at least 30 valid annual records and assigned 6 meteorological region classes. Precomputed pairwise great-circle horizontal distances $D_{sj}$ (km) via the Haversine formula and absolute elevation differences $\Delta Z_{sj} = |z_s - z_j|$ (m) across all station pairs.
- Two-Stage Climate Trend Removal: To isolate stationary interannual variability prior to extreme value modeling, logarithmic annual maximum daily precipitation $\ln Y_{s,t}$ was detrended across all models (Models 1–4) as a common baseline:
  - Stage 1 (Wide-Area Climate Change): A cubic smoothing spline $g_{\text{wide}}(s, t)$ was fitted to the annual mean series of the 150 nearest stations to capture broad-scale climate change shifts
  - Stage 2 (Local / Urban Heat Island Effect): A linear trend was fitted to the annual mean of residual across the 20 nearest stations to capture localized intensification such as urban guerrilla rainstorms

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

$$
L = \frac{1}{8} \sum_{n \in \{10, 20, 40, 80, 160, 320, 640, 1280\}} n \left[ \ln \left( \frac{\hat{p}_n + \varepsilon}{1/n + \varepsilon} \right) \right]^2
$$

where $\hat{p}_n$ is the empirical exceedance rate and $\varepsilon = 10^{-4}$ prevents divergence when $\hat{p}_n = 0$.- Optimal Parameters (18 ML-tuned + 2 non-ML steps):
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

## (1)過去の観測値からの極端豪雨の予測【日本語版】

全国1,058観測地点（有効観測年数 $\ge 30$ 年、1875〜2026年）の年最大日降水量データを用い、従来の単一地点頻度解析における超低頻度豪雨（100〜1,280年確率）の深刻な過小評価を克服する統計モデリング・検証フレームワークです。

### 1. データ前処理と2段階の気候変動トレンド除去

- 観測所抽出と空間行列: 有効データ30年以上の $S = 1,058$ 地点を抽出し、気象特性に基づく6地域区分を付与。全地点ペア間のHaversine距離 $D_{sj}$ (km) と標高差 $\Delta Z_{sj} = |z_s - z_j|$ (m) を事前計算。
- 2段階の気候変動トレンド除去: 極値モデリングに先立ち、全モデル（Model 1〜4）共通の前処理として対数年最大日降水量 $\ln Y_{s,t}$ から定常成分を分離。
  - 第1段階（広域気候変動）: 周囲150地点の年平均系列に平滑化3次スプラインを当てはめて長期変動を除去。
  - 第2段階（狭域・ヒートアイランド効果）: 残差の周囲20地点年平均系列に対し、1次線形回帰で局所トレンドを除去し、元スケールへ復元。

### 2. 空間ガウスプーリングと混合分布

- 空間プーリング（Index-Flood法の拡張）: 各地点 $s$ について近傍30地点に対し、距離・標高差に応じたガウスカーネル重みを算出。
  $$w_{sj} \propto \exp\left(-\frac{D_{sj}^2}{2 L_d^2} - \frac{\Delta Z_{sj}^2}{2 L_z^2}\right)$$
  $w_{sj} \ge 0.02$ を満たす地点のみをプール集合として採用。周辺地点との平均降水量平滑化は $\kappa = 0.0$（自地点の平均値をそのまま使用）が最適となった。
- 混合分布（LN / GEV）:
  - 無次元化データに対数正規分布（LN）を適用。
  - 標準化データに形状母数 $\xi$ を固定した一般化極値分布（GEV）を最尤推定で適用。
  - 混合比 $w_{\text{LN}}$ を用いて両分布の確率降水量を線形結合。
    $$Q_{\text{mix}}(N) = w_{\text{LN}} Q_{\text{LN}}(N) + (1 - w_{\text{LN}}) Q_{\text{GEV}}(N)$$

### 3. 最適化と4次曲線による事後キャリブレーション

- シードの完全分離: 各観測所の年次データを「検証10年・テスト10年・教師データ残り」に分割する乱数シードを、最適化・校正用の `OPT_SEEDS`（10通り）と最終評価用の `TEST_SEEDS`（20通り）に完全分離し、データリークを排除。
- 重み付き平均対称対数比損失: `OPT_SEEDS`（10通り）の平均検証損失を最小化するパラメータを探索。

$$
L = \frac{1}{8} \sum_{n \in \{10, 20, 40, 80, 160, 320, 640, 1280\}} n \left[ \ln \left( \frac{\hat{p}_n + \varepsilon}{1/n + \varepsilon} \right) \right]^2
$$

$\hat{p}_n$ は実測超過率。- 確定パラメータ（機械学習18個＋最尤推定・事後近似）:
  - 空間重みスケール: $L_d = 30.0\text{ km}$, $L_z = 100.0\text{ m}$
  - 平均値の空間平滑化係数: $\kappa = 0.0$
  - 地域独自・全国のブレンド比: $\alpha = 0.00$（全国共通分布100%）
  - 全国共通混合分布: $w_{\text{LN}} = 0.50$, $w_{\text{GEV}} = 0.50$, $\xi = 0.08$
- 事後キャリブレーション（テストデータ不使用）: `OPT_SEEDS` 検証データでの10シード平均超過率比r(N)に対し、ln r(N)をln Nの4次曲線（c_4 = -0.001699, $c_3 = +0.023667$, $c_2 = -0.088046$, $c_1 = +0.086374$, $c_0 = -0.250599$）で近似し、単調性を保って入力再現期間を $N_{\text{cal}} = N \cdot r_{\text{cal}}(N)$ に補正。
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

- 主な知見: 提案手法（Model 1）は従来RFA（Model 4）に対して超過率誤差（Mean $L_{\text{sym}}$）を約35%、シード間標準偏差（SD $L_{\text{sym}}$）を約20%削減し,N = 1,280年まで理論値1.0x付近に安定した適合を示した。一方、降水量（mm）の絶対誤差を測るPinball Lossでは0.11 mm差でModel 4が優位となり、超過確率の校正精度と絶対誤差の間にトレードオフが確認された。

## (2)Flow Rate Estimation From Percipitation【English Version】

A semi-distributed rainfall–runoff modeling and validation pipeline constructed on 27+ years of hourly rainfall and discharge observations at the Narama station (Abe River basin, Shizuoka Prefecture; catchment area $A = 112\text{ km}^2$), designed to overcome the structural limitations of traditional single-tank lumped storage-function models while preserving hydrological interpretability.

### 1. Hydrologically Grounded Model Extension

- Spatial Sub-Division & Dynamic Runoff Coefficient: Unlike lumped models that treat a watershed as a single uniform box, the basin was divided into three longitudinal zones ($z \in \{\text{upper}, \text{middle}, \text{lower}\}$) with distinct rainfall inputs (upper and lower gauge observations, plus their simple mean for the middle zone). To reflect rainfall-intensity dependency of infiltration and surface runoff, the effective runoff coefficient was modeled dynamically as $f_z = \min(1.0, M_z P_z^{t_z})$ rather than a fixed constant.
- 3-Zone × 3-Layer Tank Architecture: Each zone consists of three vertically stacked nonlinear tanks representing fast surface runoff, subsurface interflow, and slow groundwater baseflow. Outflows from each tank follow the power-law storage–discharge relation $S = K q^p$ (implemented implicitly in 10-minute sub-steps via Newton–Raphson with bisection fallback for numerical stability).
- Nonlinear River Channel Routing: Runoff discharged from the three slope tanks enters a series of nonlinear river sub-tanks ($n_{\text{sub}} = 3$ per zone) governed by $T_z(q) = L_z q^{-r_z}$, allowing flow velocity to increase with discharge magnitude and capturing channel travel-time lags from upstream to downstream.
- Steady-State Baseflow Initialization: At the beginning of the simulation period, the deepest (groundwater) tank and river sub-tanks are initialized to steady-state values derived from the initial observed baseflow $q_0$, while the surface and subsurface tanks start empty ($S_{0} = S_{1} = 0$).

### 2. Time-Series Ensembling for Stateful Models

- Preserving Internal Storage Continuity: Because the model contains 42 free parameters and 9 slope tanks (plus river sub-tanks) that carry persistent water storage states across time steps, naive random splitting or independent k-fold cross-validation breaks physical mass balance.
- Two-Phase Optimization & 10-Block Sequential Ensembling:
  - Phase 1 (Global Warm-Up): Trained on the full training dataset (excluding the most recent 3 years held out as test data) for 50 iterations to obtain a physically viable baseline parameter set and internal storage trajectory.
  - Phase 2 (10-Block Time-Series Ensembling): Partitioned the training period into 10 sequential blocks (with boundaries adjusted to avoid cutting through active storm events). Using the Phase 1 storage states at block boundaries (and steady-state baseflow only at the start of the first block), parameters and water states were sequentially refined across the 10 blocks to mitigate overfitting.

### 3. Validation Results & Critical Discussion

- Accuracy Comparison: Evaluated across 161,648 valid training hours (1996–2023) and 8,931 valid test hours (2023–2026), the extended model achieved full-period RMSE of 0.2299 mm/h (Train) and 0.2490 mm/h (Test), with NSE of 0.8931 (Train) and 0.8427 (Test)—outperforming the lumped storage-function baseline (Train RMSE = 0.2453 mm/h) without severe overfitting. Note that extreme flood events exceeding 15 mm/h did not occur during the valid test window (max observed test peak: 8.16 mm/h), meaning high-flow generalization remains to be validated on future severe storms.
- Physical Consistency & Identifiability: Optimized parameters broadly aligned with hydrological intuition: upper-layer tanks exhibited smaller $K$ (faster drainage) than deeper groundwater tanks, and river routing showed faster wave celerity at higher discharge. However, noticeable parameter divergence across the three zones (e.g., in the middle-zone runoff exponent) suggests susceptibility to local optima and parameter equifinality due to high degrees of freedom (42 parameters).
- Peak Underestimation & Future Directions: While hydrograph rising/recession shapes improved notably over lumped baselines, severe storm peaks remained underestimated (e.g., −43.13% at the 2012-06-19 record peak of 32.86 mm/h). Priority improvements include: (1) sharing parameters with similar expected physical properties across zones to reduce equifinality and avoid local optima, (2) adopting peak-weighted or log-transformed loss functions (since minimizing full-period RMSE is mathematically equivalent to maximizing NSE), (3) exploring stateful deep learning architectures (e.g., recurrent/neural state-space models), and (4) overcoming the spatial resolution bottleneck caused by interpolating between only two rainfall stations located over 10 km apart.

## (2)降水量からの流出量の予測【日本語版】

静岡県・安倍川水系の奈良間観測所（流域面積 $A = 112\text{ km}^2$）における27年以上の時間雨量・流量観測データを用いて構築した、準分布型タンク＆非線形河道流下モデル。従来の集中型（単一タンク）貯留関数法が抱える構造的制約を解消しつつ、水文学的な解釈性と数値計算の安定性を両立させることを目的としています。

### 1. 水文学の理解に即したモデル拡張

- 流域の空間3分割と動的流出係数: 流域全体を単一の箱として扱う集中型モデルとは異なり、上流・中流・下流の3区間に分割し、上流・下流の雨量観測値（中流は両者の単純平均）を入力として与えました。さらに降雨強度による浸透・流出特性の変化を表現するため、流出係数を定数ではなく $f_z = \min(1.0, M_z P_z^{t_z})$ と動的に定式化しました。
- 3地域×3層タンク構造: 各区間に表面流出・浸透表層流出・地下水貯留を表す3層の直列タンクを配置し、各流出口に非線形則 $S = K q^p$ を適用しました。計算の時間刻みは10分間隔とし、ニュートン法と二分法のハイブリッド陰解法により安定的に求解しています。
- 非線形河道直列サブタンク: 各タンクから河川へ流出した水は、区間ごとに直列接続された河道サブタンク($n_{\text{sub}} = 3$ per zone)を通過して下流へ流下します。流下特性に $T_z(q) = L_z q^{-r_z}$ を与えることで、水量が多いほど流下速度が増す物理的挙動と流達時間差を再現しました。
- 期間初めの定常初期値設定: 計算開始時点の貯留量については、初期観測流量 $q_0$ がすべて最下層（地下水）タンクからの基底流出で賄われ、表層・浸透層は空 ($S_{0} = S_{1} = 0$)であると仮定した定常値で初期化しています。

### 2. 「保存量」を持つモデルの時系列アンサンブル学習

- 内部状態の連続性確保: 本モデルは42個の自由パラメータに加え、合計9層の斜面タンクおよび河道サブタンクが前時刻の水の貯留量（状態量）を保持し続ける構造のため、単純なランダム分割や独立した交差検証では水収支の連続性が失われます。
- 2段階最適化と10分割シーケンシャル・アンサンブル:
  - 第1段階（全体ウォームアップ）: 直近3年間をテストデータとして分離した教師データ全体で50イタレーションの学習を行い、安定した初期パラメータと各時点のタンク貯留量軌跡を算出しました。
  - 第2段階（10分割アンサンブル学習）: 教師期間を降雨中と境界が重ならないように10分割し、各ブロック境界の貯留量には第1段階の結果を引き継ぎつつ（先頭ブロックのみ平常時の定常値で補完）、10ブロックにわたってパラメータと貯留量を逐次更新することで過学習を抑制しました。

### 3. 検証結果と考察

- 予測精度と汎化性能: 有効データである教師期間161,648時間（1996〜2023年）およびテスト期間8,931時間（2023〜2026年）において、全期間RMSEは教師 0.2299 mm/h・テスト 0.2490 mm/h、NSEは教師 0.8931・テスト 0.8427 を達成し、従来の集中型貯留関数法（教師RMSE = 0.2453 mm/h）を上回るとともに深刻な過学習は見られませんでした。なお、テスト期間中の有効データには15 mm/hを超える大規模出水が含まれないため（最大実測ピーク 8.16 mm/h）、極端豪雨に対する汎化性能の検証は今後の課題です。
- パラメータの物理的整合性と等価性: 上層タンクほど $K$ が小さく迅速に流出し、下層ほど貯留量が大きく緩やかに流出する傾向や、河道水量に応じて流下が速まる挙動は現実の物理現象と整合しています。一方、中流域の流出係数指数が上流・下流と大きく乖離する箇所もあり、自由度の高さ（42パラメータ）に起因する局所最適解や等価性の影響が示唆されました。
- ピーク過小評価の原因分析と改善策: 従来の集中型モデルに比べて立ち上がりや減衰を含むハイドログラフ形状の再現性は大きく向上したものの、最大出水（2012年6月19日・32.86 mm/h）のピーク誤差は −43.13% と過小評価が残りました。今後の優先的な改善策として、(1) 物理条件が類似するパラメータの区間間共通化による自由度削減・局所最適解対策、(2) ピーク重視の重み付き損失関数や対数変換誤差の導入（全期間RMSE最小化とNSE最大化は数学的に等価であるため）、(3) 状態量ベクトルを引き継ぐ時系列深層学習モデルの検討、(4) 10 km以上離れた2地点の観測値から補間する現行入力データの空間解像度限界の解消（レーダー・衛星降水量の活用）が挙げられます。
