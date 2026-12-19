# Spatial-Pooling-and-Hybrid-Distribution-Extreme-Precipitation-Model
A statistical modeling pipeline using 150+ years of rainfall data across 1,058 Japanese stations (1872–2026) to predict rare extreme precipitation (10–1,280 yr), combining 2-stage climate detrending, spatial Gaussian pooling, and a Lognormal/GEV mixture optimized via symmetric log-ratio loss to cut 1,000-yr bias from 5–8x down to near 1.0x and match standard Regional Frequency Analysis (RFA).  
全国1,058観測地点（1872〜2026年）の年最大日降水量データを用いた確率降水量予測モデル（最大1,280年確率）。2段階の気候変動トレンド除去、ガウスカーネルによる空間重み付きプーリング、対称対数比損失で最適化した対数正規・GEV混合分布を組み合わせ、1,000年確率での過小評価（単一地点比で5〜8倍超過）を理論値1.0付近まで改善し、実務標準の地域頻度解析（RFA）と互角以上のキャリブレーション精度を達成。

## 【English Version】

A data-driven extreme precipitation modeling and validation framework built on longitudinal annual maximum daily precipitation records across 1,058 Japanese meteorological stations (valid records $\ge 30$ years, spanning 1872–2026), aimed at overcoming the severe underestimation of rare, high-impact rainfall events (100- to 1,280-year return periods) inherent in traditional single-station frequency analyses.

### 1. Data Engineering & Two-Stage Climate Detrending

- **Station Filtering & Spatial Matrix**: Extracted $S = 1,058$ stations with at least 30 valid annual records. Precomputed pairwise great-circle horizontal distances $D_{sj}$ (km) via the Haversine formula and absolute elevation differences $\Delta Z_{sj} = |z_s - z_j|$ (m) across all station pairs.
- **Two-Stage Climate Trend Removal**: To isolate stationary interannual variability prior to extreme value modeling, logarithmic annual maximum daily precipitation $\ln Y_{s,t}$ was detrended across all models as a common baseline:
  - *Stage 1 (Wide-Area Climate Change)*: A cubic smoothing spline $g_{\text{wide}}(s, t)$ was fitted to the annual mean series of the 150 nearest stations to capture broad-scale climate change shifts:
    $$r_{s,t} = \ln Y_{s,t} - g_{\text{wide}}(s, t)$$
  - *Stage 2 (Local / Urban Heat Island Effect)*: A linear trend $g_{\text{local}}(s, t) = \hat{\beta}_s (t - t_0)$ with $t_0 = 2000$ was fitted to the annual mean of residual $r_{s,t}$ across the 20 nearest stations to capture localized intensification such as urban guerrilla rainstorms:
    $$\tilde{Y}_{s,t} = \exp\bigl(r_{s,t} - g_{\text{local}}(s, t)\bigr)$$
- **Leakage-Free Random Splitting & Re-training**: For each station, 10 years were randomly sampled for validation and 10 years for testing, with all remaining years assigned to training. Evaluation was repeated across 10 independent random seeds (`0, 1, 7, 42, 100, 123, 256, 512, 1024, 2026`) to eliminate sampling bias. After hyperparameter tuning, final models were re-trained on the combined training + validation sets before test evaluation.

### 2. Proposed Model Architecture & Constrained Optimization

#### Local Spatial Pooling (Data Augmentation)
For each target station $s$, the 30 nearest stations were weighted using a Gaussian kernel incorporating both horizontal distance and elevation difference:

$$w^{\text{data}}_{sj} = \frac{\exp\!\left(-\frac{D_{sj}^2}{2L_{d,\text{data}}^2} - \frac{\Delta Z_{sj}^2}{2L_{z,\text{data}}^2}\right)}{\sum_{k \in \text{NN}_{30}(s)} \exp\!\left(-\frac{D_{sk}^2}{2L_{d,\text{data}}^2} - \frac{\Delta Z_{sk}^2}{2L_{z,\text{data}}^2}\right)}$$

Stations with `w >= 0.02` were pooled using standardized anomalies $Z_{j,t} = (\tilde{Y}_{j,t} - \mu_j)/\sigma_j$ and dimensionless ratios $U_{j,t} = \tilde{Y}_{j,t}/\mu_j$.

#### Hybrid Distribution (Lognormal + GEV Mixture)
Rather than relying solely on the light-tailed Gumbel distribution, the model blends a Lognormal distribution (LN) and its generalized extreme value counterpart, the GEV distribution, with a globally shared shape parameter $\xi$ to prevent small-sample divergence ($\xi < 0$):

$$\hat{R}^{\text{LN}}_s(N) = \mu_s \exp\!\left(\hat{\mu}_{\ln, s} + \Phi^{-1}(\tau)\hat{\sigma}_{\ln, s}\right)$$

$$\hat{R}^{\text{GEV}}_s(N) = \mu_s + \sigma_s \left[\hat{a}_s - \frac{\hat{b}_s}{\xi}\Bigl(1 - (-\ln \tau)^{-\xi}\Bigr)\right]$$

$$\hat{R}^{\text{raw}}_s(N) = w_{\text{LN}}\,\hat{R}^{\text{LN}}_s(N) + (1 - w_{\text{LN}})\,\hat{R}^{\text{GEV}}_s(N)$$

where $\tau = 1 - 1/N$ is the non-exceedance probability for return period $N$.

#### Spatial Smoothing of Dimensionless Quantiles
To reduce station-to-station noise without propagating unstable local standard deviation ($\sigma_s$) errors, raw predictions were normalized by the local mean $\mu_j$ (Index-Flood principle), smoothed via a second Gaussian kernel $W^{\text{dist}}_{sj}$ parameterized by $(L_{d,\text{dist}}, L_{z,\text{dist}})$, and rescaled by $\mu_s$:

$$\hat{R}_s(N) = \mu_s \sum_{j=1}^{S} W^{\text{dist}}_{sj}\,\frac{\hat{R}^{\text{raw}}_j(N)}{\mu_j}$$

#### Symmetric Log-Ratio Loss Optimization
Standard squared ratio error penalizes 10x underestimation far more heavily than 0.1x overestimation. To treat both symmetrically across $\mathcal{N} = \{10, 20, 40, 80, 160, 320, 640, 1280\}$ years, all 6 hyperparameters were tuned using:

$$L_{\text{sym}} = \sum_{N \in \mathcal{N}} \left(\ln \frac{\hat{p}(N) + \varepsilon}{1/N + \varepsilon}\right)^2$$

where $\hat{p}(N)$ is the empirical exceedance rate and $\varepsilon = 10^{-4}$ prevents divergence.

- **Optimal Parameters** (Validation $L_{\text{sym}} = 0.0501$):
  - *Spatial Pooling Scales*: `L_d_data = 60.0 km`, `L_z_data = 100.0 m`
  - *Spatial Smoothing Scales*: `L_d_dist = 50.0 km`, `L_z_dist = 150.0 m`
  - *Distribution Parameters*: `w_LN = 90.0%`, `w_GEV = 10.0%`, `xi = 0.250`
  - This quantitatively confirms that a 100 m elevation difference in Japan produces a shift in extreme rainfall characteristics comparable to 50–60 km of horizontal distance.

### 3. Benchmark Models & 10-Seed Validation Results

All benchmark models were fitted on the identical detrended series $\tilde{Y}_{s,t}$:
- **Model ② (Simple Baseline)**: Single-station, most recent 30 years, Lognormal (MLE).
- **Model ③ (Single-Station Standard)**: Single-station, full record, GEV (L-Moments).
- **Model ④ (Industry-Standard RFA)**: Index-Flood method pooling the 7 nearest stations equally, GEV (L-Moments).

On log-log exceedance-ratio plots ($N = 2$–$1,280$ years), Model ② reached ~6.5x the theoretical exceedance rate at $N = 1,280$ years due to severe sample shortage, while Model ③ reached ~4.0x due to high estimation variance of $\xi$ from a single record. Both Model ① and Model ④ converged tightly around the theoretical `1.0x` line.

| Metric (lower is better) | Model ① Mean | Model ④ Mean | Record (① vs ④) | Winner |
| :--- | :---: | :---: | :---: | :---: |
| Symmetric Log-Ratio Loss ($L_{\text{sym}}$) | `0.18835` | `0.26590` | 6W – 4L | Model ① |
| Max Absolute Log Error ($\max |\ln r|$) | `0.28665` | `0.30472` | 6W – 4L | Model ① |
| 1,000-Year Squared Log-Ratio Error | `0.03520` | `0.05107` | 4W – 3L | Model ① |
| Mean Pinball Loss (mm) | `0.03304` | `0.03285` | 0W – 10L | Model ④ |

### 4. Limitations & Future Work

- **Continuous Loss Functions**: Replacing the discrete exceedance-count loss $L_{\text{sym}}$ with continuous, differentiable scoring rules such as Pinball Loss or CRPS during optimization may eliminate step-function noise.
- **Regional Regularization of $\xi$**: Introducing smooth spatial variation or block-wise constraints (e.g., Northern, Eastern, and Western Japan) for $\xi$ and $w_{\text{LN}}$ could combine the stability of Model ① with the local adaptability of Model ④.

---

## 【日本語版】

全国1,058観測地点（有効観測年数30年以上、1872〜2026年）の年最大日降水量時系列データを用いた極端降水量の確率予測および検証フレームワーク。従来の単一地点ごとの頻度解析が抱える、希少な豪雨（100年〜1,280年確率）の系統的な過小評価を解消することを目的としている。

### 1. データエンジニアリングと2段階の気候変動トレンド除去

- **対象地点の抽出と空間行列の構築**: 有効年数が30年以上の $S = 1,058$ 地点を抽出。全地点ペアについて、ハバーサインの公式による水平距離 $D_{sj}$ (km) と標高差 $\Delta Z_{sj} = |z_s - z_j|$ (m) を事前計算した。
- **2段階の気候変動成分除去**: 全モデルで公平な比較を行うため、対数変換後の年最大日降水量 $\ln Y_{s,t}$ から非定常成分を共通の前処理として除去した。
  - *第1段階（広域の気候変動成分）*: 地域全体での長期的な降水量変化を捉えるため、近傍150地点の年別平均時系列に対し、区分的3次多項式（平滑化3次スプライン） $g_{\text{wide}}(s, t)$ を当てはめて除去した。
    $$r_{s,t} = \ln Y_{s,t} - g_{\text{wide}}(s, t)$$
  - *第2段階（狭域・都市部ヒートアイランド成分）*: ヒートアイランド現象に伴う都市部のゲリラ豪雨などの局所変化を捕捉するため、残差 $r_{s,t}$ の近傍20地点年別平均に対し、基準年 $t_0 = 2000$ を起点とする1次関数（線形回帰） $g_{\text{local}}(s, t) = \hat{\beta}_s (t - t_0)$ を当てはめて除去した。
    $$\tilde{Y}_{s,t} = \exp\bigl(r_{s,t} - g_{\text{local}}(s, t)\bigr)$$
- **リーク防止のランダム分割と再学習**: 各地点の有効年から検証用10年・テスト用10年を完全にランダム抽出し、残りを教師データとした。単一分割の偶然性を排するため10種類のランダムシード（`0, 1, 7, 42, 100, 123, 256, 512, 1024, 2026`）で評価を実施。ハイパーパラメータ確定後は、データ不足を緩和するため教師データと検証データを統合して再学習を行った。

### 2. 提案モデルの構造と制約付き最適化

#### 局所空間重み付け（データ拡張）
対象地点 $s$ の近傍上位30地点に対し、水平距離と標高差によるガウスカーネル重み $w^{\text{data}}_{sj}$ を算出した。

$$w^{\text{data}}_{sj} = \frac{\exp\!\left(-\frac{D_{sj}^2}{2L_{d,\text{data}}^2} - \frac{\Delta Z_{sj}^2}{2L_{z,\text{data}}^2}\right)}{\sum_{k \in \text{NN}_{30}(s)} \exp\!\left(-\frac{D_{sk}^2}{2L_{d,\text{data}}^2} - \frac{\Delta Z_{sk}^2}{2L_{z,\text{data}}^2}\right)}$$

重みが `w >= 0.02` の近傍地点をプールし、標準化データ $Z_{j,t} = (\tilde{Y}_{j,t} - \mu_j)/\sigma_j$ および無次元化データ $U_{j,t} = \tilde{Y}_{j,t}/\mu_j$ を構成した。

#### 混合分布（対数正規分布 + GEV分布）
Gumbel分布のような裾の軽さによる過小評価を防ぐため、対数正規分布（LN）と、Gumbel分布をより一般化したGEV分布（一般化極値分布）を混合した。小標本での $\xi < 0$ 暴走を防ぐため、形状母数 $\xi$ は全国共通値として固定した。

$$\hat{R}^{\text{LN}}_s(N) = \mu_s \exp\!\left(\hat{\mu}_{\ln, s} + \Phi^{-1}(\tau)\hat{\sigma}_{\ln, s}\right)$$

$$\hat{R}^{\text{GEV}}_s(N) = \mu_s + \sigma_s \left[\hat{a}_s - \frac{\hat{b}_s}{\xi}\Bigl(1 - (-\ln \tau)^{-\xi}\Bigr)\right]$$

$$\hat{R}^{\text{raw}}_s(N) = w_{\text{LN}}\,\hat{R}^{\text{LN}}_s(N) + (1 - w_{\text{LN}})\,\hat{R}^{\text{GEV}}_s(N)$$

ここで $\tau = 1 - 1/N$ は再現期間 $N$ 年に対する非超過確率である。

#### 無次元分位点の空間平滑化（ならし処理）
推定誤差の大きい局所の標準偏差 $\sigma_s$ に依存せず「普段の雨量の何倍の豪雨が降るか」という倍率を周辺地点と共有するため、平均値 $\mu_j$ で割った無次元分位点を別のガウスカーネル $W^{\text{dist}}_{sj}$ で荷重平均し、元の平均値 $\mu_s$ を掛け戻した。

$$\hat{R}_s(N) = \mu_s \sum_{j=1}^{S} W^{\text{dist}}_{sj}\,\frac{\hat{R}^{\text{raw}}_j(N)}{\mu_j}$$

#### 対称対数比損失による最適化
通常の二乗誤差 $(r - 1)^2$ では10倍の過小評価と0.1倍の過大評価に非対称性が生じるため、両者を完全に平等に扱う対数比の二乗和を $\mathcal{N} = \{10, 20, 40, 80, 160, 320, 640, 1280\}$ 年に対して最小化した（$\varepsilon = 10^{-4}$）。

$$L_{\text{sym}} = \sum_{N \in \mathcal{N}} \left(\ln \frac{\hat{p}(N) + \varepsilon}{1/N + \varepsilon}\right)^2$$

- **最適パラメータ**（検証損失 $L_{\text{sym}} = 0.0501$）:
  - *かさまし用空間重み*: `L_d_data = 60.0 km`, `L_z_data = 100.0 m`
  - *分布平滑用空間重み*: `L_d_dist = 50.0 km`, `L_z_dist = 150.0 m`
  - *分布パラメータ*: `w_LN = 90.0%`, `w_GEV = 10.0%`, `xi = 0.250`
  - 日本の極端降水においては、標高差100 mの変化が水平距離50〜60 kmの移動と同程度の特性差を生むことがデータから定量的に示された。

### 3. 比較モデルと10シード検証結果

すべての比較モデルは同一の定常化データ $\tilde{Y}_{s,t}$ を用いて構築した。
- **モデル②（最シンプル基準）**: 単一地点・直近最大30年・対数正規分布（最尤法）。
- **モデル③（単一地点標準）**: 単一地点・全期間・GEV分布（L積率法）。
- **モデル④（実務標準RFA）**: Index-Flood法により近傍7地点を等重みでプールしたGEV分布（L積率法）。

両対数グラフ（$N = 2$〜$1,280$年）において、モデル②は標本数不足により1,280年確率で理論値の約6.5倍超過、モデル③は単一地点での $\xi$ 推定の分散過大により約4.0倍超過と直線的に悪化した。一方、モデル①とモデル④はいずれも理論値 `1.0x` の近傍に収束した。

| 評価指標（小さいほど優秀） | ①の平均 | ④の平均 | 勝敗（① vs ④） | 勝者 |
| :--- | :---: | :---: | :---: | :---: |
| 対称対数比損失（$L_{\text{sym}}$） | `0.18835` | `0.26590` | 6勝 4敗 | モデル① |
| 最大対数乖離（$\max \|\ln r\|$） | `0.28665` | `0.30472` | 6勝 4敗 | モデル① |
| 1,000年確率の対数比二乗誤差 | `0.03520` | `0.05107` | 4勝 3敗 | モデル① |
| 平均 Pinball Loss (mm) | `0.03304` | `0.03285` | 0勝 10敗 | モデル④ |

### 4. 限界と今後の課題

- **損失関数の連続化**: 超過回数の離散カウントに基づく $L_{\text{sym}}$ から、Pinball Loss や CRPS のような連続的・微分可能な損失関数へ移行することで、最適化時のノイズをさらに低減できる。
- **形状母数 $\xi$ の地域正則化**: 全国統一で固定した $\xi$ や $w_{\text{LN}}$ に対し、気候区分別（北日本・東日本・西日本など）の緩やかな地域差や空間正則化を導入することで、モデル①の安定性とモデル④の局所適応力の両立が期待される。
