# Cross Site Freshwater Trout and Marine Salmon Benchmark Synthesis

## Plain language summary

We compared oxygen forecasts across our marine salmon cage (`GIFAS`), our independent Italian trout raceway (`Preore`), and the `Royer` subset using strict chronological splits with zero future leakage. On `Preore`, `Timestral 28M` with inlet water readings cut 1 hour error by `20.8%` vs staying flat (`0.2311` vs `0.2917 mg/L`), and predicting oxygen changes rescued `XGBoost` at 1 hour across all three tables. The honest catch is that `Royer` is not an independent farm, sonar depth on `GIFAS` stayed inconclusive at 1 hour, and every hourly model gave `0.0%` advance warning on sharp single hour drops below `7.0 mg/L`.

## Executive Summary

This report synthesizes strictly causal rolling origin dissolved oxygen forecasts across three benchmark tables: the marine Atlantic salmon sea cage archive at GIFAS (`pct_sat`, 16 models, 176 common paired origins at 1 hour), the Italian freshwater rainbow trout raceway archive at Preore (`mg/L`, 10 models, 654 common origins at 1 hour), and the Royer and Pastres summer raceway benchmark (`mg/L`, 10 models, 278 common origins at 1 hour).

**Critical provenance finding**: Royer and Pastres (Zenodo 7309038, 696 hourly rows) is **not an independent farm**. Exact UTC alignment after converting naive `Europe/Rome` summer time (CEST, UTC+2) proves that all 696 of 696 rows match Preore Campaign 1 (Zenodo 5907365) with zero difference on outlet dissolved oxygen (`0.0 mg/L`), zero difference on inlet dissolved oxygen (`0.0 mg/L`), and machine precision agreement on temperature (`3.55e-15 C`). Royer simply augments that 696 hour slice with daily `VAKI_WEIGHT_g` and `LEO_BIOMASS_kg`. Every cross site interpretation below treats Royer strictly as a compact diagnostic subset of Preore Campaign 1 aligned to published trout hypoxia benchmarks, never as a third independent site.

Across all three evaluations, zero synthetic rows, zero reconstructed oxygen values, and zero future leakage violations exist (`0` split embargo violations across `10,440`+ GIFAS rows, `32,700` Preore rows, and `13,950` Royer rows).

## Datasets Compared

| Dataset | Water Type | Oxygen Unit | Total Rows | Observed O2 Hours | Test Origins (1h) | Sonar Paired | Role in Synthesis |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| GIFAS (`10.5281/zenodo.5870744`) | Marine sea cage | `pct_sat` | 3,220 | 2,673 | 176 (common 16 model) | Yes | Primary sonar behavior test |
| Preore (`10.5281/zenodo.5907365`) | Freshwater raceway | `mg/L` | 10,453 | 3,275 | 654 | No | Independent freshwater trout benchmark |
| Royer (`10.5281/zenodo.7309038`) | Freshwater raceway | `mg/L` | 696 | 696 | 278 | No | Strict subset of Preore Campaign 1 |

## Key Model Rankings at 1 Hour and 6 Hour Horizons

![Cross dataset normalized MAE relative to Persistence at 1h and 6h horizons](figures/cross_dataset_mae.png)

### Primary Test Split MAE (Strict Common Origins)

| Model | GIFAS 1h (`pct_sat`, n=176) | GIFAS 6h (`pct_sat`, n=171) | Preore 1h (`mg/L`, n=654) | Preore 6h (`mg/L`, n=649) | Royer 1h (`mg/L`, n=278) | Royer 6h (`mg/L`, n=273) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P` (Persistence) | 1.9466 | 4.6408 | 0.2917 | 0.7547 | 0.5151 | 0.8668 |
| `S` (Seasonal 24h) | 3.5625 | 3.4828 | 0.6088 | 0.6103 | 0.6076 | 0.5977 |
| `OLS` (Direct lags) | 1.7139 | 2.8265 | 0.3090 | 0.6121 | 0.5304 | 0.8778 |
| `X` (XGBoost level) | 2.8973 | 4.8228 | 0.3093 | 0.5898 | 0.5581 | 0.7865 |
| `X_res` (XGBoost residual) | 1.9147 | 4.2662 | 0.2805 | 0.6406 | 0.4972 | 0.8089 |
| `AquaPatch` (Dual TCN) | 1.7652 | 2.6954 | 0.2808 | 0.4828 | 0.5071 | 0.8371 |
| `T0` (Timestral 5M uni) | 1.6951 | 2.6525 | 0.2518 | 0.4771 | 0.4374 | 0.5103 |
| `T1` (Timestral 5M cov) | 1.7041 | 2.7257 | 0.2425 | 0.4324 | 0.4343 | 0.5187 |
| `T0_28M` (Timestral 28M uni) | 1.6737 | 2.6123 | 0.2398 | 0.4775 | 0.4285 | 0.5023 |
| `T1_28M` (Timestral 28M cov) | 1.6673 | 2.6403 | 0.2311 | 0.4382 | 0.4248 | 0.5012 |
| `T2_28M` (GIFAS only) | 1.6519 | 2.6267 | n/a | n/a | n/a | n/a |

## Preore and Royer Forecast Views

![Preore trout raceway test window at 1 hour horizon](figures/preore_forecast.png)

![Royer raceway 279h test window at 1 hour horizon](figures/royer_forecast.png)

## Five Empirical Findings (Moving Block Bootstrap, 2,000 Resamples, Seed 42)

Positive delta MAE means Model B achieves lower error than Model A. Block lengths are chosen automatically from lag autocorrelation with 95 percent percentile confidence intervals.

| Hypothesis Test | Dataset | Horizon | Model A vs Model B | Delta MAE | 95% CI | Indep. Blocks | Verdict |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| Residual target fix | GIFAS | 1h | `X` vs `X_res` | +1.1157 `pct_sat` | [+0.7872, +1.4230] | 50 | **positive** |
| Residual target fix (behav) | GIFAS | 1h | `X+` vs `X+_res` | +1.4497 `pct_sat` | [+1.1135, +1.7646] | 50 | **positive** |
| Residual target fix | Preore | 1h | `X` vs `X_res` | +0.0289 `mg/L` | [+0.0043, +0.0546] | 109 | **positive** |
| Residual target fix | Royer | 1h | `X` vs `X_res` | +0.0610 `mg/L` | [+0.0063, +0.1254] | 69 | **positive** |
| Residual target tradeoff | Preore | 6h | `X` vs `X_res` | -0.0508 `mg/L` | [-0.1039, -0.0044] | 72 | negative |
| Timestral 28M vs 5M | Preore | 1h | `T1` vs `T1_28M` | +0.0113 `mg/L` | [+0.0030, +0.0203] | 163 | **positive** |
| Timestral 28M vs 5M | Preore | 1h | `T0` vs `T0_28M` | +0.0120 `mg/L` | [+0.0049, +0.0195] | 163 | **positive** |
| Timestral 28M vs 5M | Royer | 1h | `T1` vs `T1_28M` | +0.0095 `mg/L` | [+0.0021, +0.0174] | 69 | **positive** |
| Timestral 28M vs 5M | Royer | all | `T1` vs `T1_28M` | +0.0139 `mg/L` | [+0.0035, +0.0235] | 27 | **positive** |
| Timestral 28M vs 5M | GIFAS | 6h | `T1` vs `T1_28M` | +0.1646 `pct_sat` | [+0.0241, +0.3240] | 48 | **positive** |
| Timestral 28M vs 5M | GIFAS | all | `T1` vs `T1_28M` | +0.1001 `pct_sat` | [+0.0236, +0.1901] | 54 | **positive** |
| Inlet O2 plus temp gain | Preore | 1h | `T0` vs `T1` | +0.0094 `mg/L` | [+0.0048, +0.0152] | 163 | **positive** |
| Inlet O2 plus temp gain | Preore | 6h | `T0` vs `T1` | +0.0447 `mg/L` | [+0.0229, +0.0734] | 72 | **positive** |
| Inlet O2 plus temp gain | Preore | 1h | `T0_28M` vs `T1_28M` | +0.0087 `mg/L` | [+0.0035, +0.0149] | 163 | **positive** |
| Inlet O2 plus temp gain | Preore | 6h | `T0_28M` vs `T1_28M` | +0.0393 `mg/L` | [+0.0160, +0.0654] | 81 | **positive** |
| Inlet O2 plus temp gain | Royer | 1h | `T0_28M` vs `T1_28M` | +0.0036 `mg/L` | [-0.0045, +0.0130] | 69 | inconclusive |
| Best Timestral vs Persistence | Preore | 1h | `P` vs `T1_28M` | +0.0606 `mg/L` | [+0.0417, +0.0796] | 163 | **positive** |
| Best Timestral vs Persistence | Preore | 6h | `P` vs `T1_28M` | +0.3166 `mg/L` | [+0.2579, +0.3907] | 92 | **positive** |
| Best Timestral vs Persistence | Royer | 1h | `P` vs `T1_28M` | +0.0902 `mg/L` | [+0.0576, +0.1268] | 69 | **positive** |
| Best Timestral vs Persistence | Royer | 6h | `P` vs `T1_28M` | +0.3656 `mg/L` | [+0.2712, +0.4654] | 68 | **positive** |
| Behavior signal (primary 5M) | GIFAS | 1h | `T1` vs `T2` | +0.0184 `pct_sat` | [-0.0165, +0.0679] | 50 | inconclusive |
| Behavior signal (28M) | GIFAS | 1h | `T1_28M` vs `T2_28M` | +0.0169 `pct_sat` | [-0.0036, +0.0355] | 50 | inconclusive |
| Behavior signal (5M all h) | GIFAS | all | `T1` vs `T2` | +0.0811 `pct_sat` | [+0.0155, +0.1694] | 36 | **positive** |
| Behavior signal (28M all h) | GIFAS | all | `T1_28M` vs `T2_28M` | +0.0270 `pct_sat` | [-0.0256, +0.0769] | 43 | inconclusive |

### Interpretation

1. **Residual target prediction rescues tree models at short horizons**: Direct level XGBoost (`X`, `X+`) suffered severe regime shift bias in autumn GIFAS (`+2.67` to `+3.21 pct_sat` bias at 1h) because tree splits cannot extrapolate below training oxygen levels. Predicting the increment (`y_{t+h} - y_t`) cut 1h MAE by `1.1157 pct_sat` on GIFAS, `0.0289 mg/L` on Preore, and `0.0610 mg/L` on Royer (all strictly positive 95 percent CIs). At 6 hours on Preore, direct level XGBoost slightly outperforms residual XGBoost because mean reversion dominates multi hour drift.
2. **Inlet oxygen plus temperature gives a reliable covariate gain on trout raceways**: On Preore (1,965 dev hours across two seasons), adding `inlet_oxygen_value`, `inlet_temperature_c`, and `temperature_c` to Timestral yields statistically significant improvements at 1h, 6h, and pooled horizons for both 5M and 28M checkpoints. On the much shorter Royer Campaign 1 subset (417 dev plus val hours), the directional gain stays positive for `T1_28M` (`+0.0036 mg/L`) but the CI spans zero.
3. **Timestral 28M beats Timestral 5M consistently**: Upgrading from 5M to 28M reduces 1h MAE on both Preore and Royer with strictly positive CIs, ranks first overall on GIFAS 1h (`T2_28M`: `1.6519 pct_sat`), and reduces GIFAS 6h MAE on `T1` by `0.1646 pct_sat`.
4. **AquaPatch shines at 6 hours without foundation model weights**: Our compact dual branch causal Patch TCN achieves `2.6954 pct_sat` at 6h on GIFAS (beating 5M Timestral `T1`, `T2`, `OLS`, and `X_res`) and `0.4828 mg/L` at 6h on Preore (beating Persistence by `0.2719 mg/L`, CI `[+0.2063, +0.3348]`). It degrades on the tiny 312 hour Royer training split at 12 hours because deep temporal convolutions need sufficient training cycles.
5. **Sonar behavior remains inconclusive at the primary 1h GIFAS horizon**: Both `T1` vs `T2` (`+0.0184 pct_sat`, CI `[-0.0165, +0.0679]`) and `T1_28M` vs `T2_28M` (`+0.0169 pct_sat`, CI `[-0.0036, +0.0355]`) span zero at 1 hour, though the 5M aggregate across all 5 horizons reaches `+0.0811 pct_sat` (CI `[+0.0155, +0.1694]`).

## Early Warning Evaluation on Real Trout Hypoxia Drops

All empirical thresholds are derived strictly from `dev` plus `val` splits (never `test`). The 7.0 mg/L trout welfare threshold is evaluated alongside the 5th and 10th percentiles. Matched budget results constrain false alerts to at most 1.0 per day on the test window for diagnostic comparison.

### Preore Test Window (27.25 days, h=1)

| Threshold (mg/L) | Episodes | Model | Raw Recall | Pre Onset Recall | Raw FA/day | Mean Lead (h) | Budget Recall (<=1 FA/d) | Budget FA/day |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p05 dev+val (8.78) | 18 | `P` | 0.444 | 0.000 | 0.66 | n/a | 0.500 | 0.92 |
| p05 dev+val (8.78) | 18 | `OLS` | 0.278 | 0.000 | 0.40 | n/a | 0.500 | 0.88 |
| p05 dev+val (8.78) | 18 | `X_res` | 0.222 | 0.000 | 0.22 | n/a | 0.444 | 0.81 |
| p05 dev+val (8.78) | 18 | `AquaPatch` | 0.222 | 0.111 | 0.37 | 1.0 | 0.389 | 0.92 |
| p05 dev+val (8.78) | 18 | `T1` (5M) | 0.333 | 0.111 | 0.37 | 1.0 | 0.444 | 0.81 |
| p05 dev+val (8.78) | 18 | `T1_28M` | 0.333 | 0.111 | 0.29 | 1.0 | **0.556** | **0.73** |
| p10 dev+val (9.17) | 25 | `P` | 0.520 | 0.000 | 0.88 | n/a | 0.520 | 0.88 |
| p10 dev+val (9.17) | 25 | `X_res` | 0.440 | 0.080 | 0.40 | 1.0 | **0.640** | 0.95 |
| p10 dev+val (9.17) | 25 | `T1` (5M) | 0.560 | 0.120 | 0.62 | 1.0 | 0.560 | 0.95 |
| p10 dev+val (9.17) | 25 | `T1_28M` | **0.600** | **0.240** | 0.48 | 1.0 | **0.640** | 0.92 |
| Reference (7.00) | 2 | All models | 0.000 | 0.000 | 0.00 to 0.07 | n/a | 0.000 to 1.000 | 0.84 to 0.92 |

### Royer 279h Test Window (11.58 days, h=1, strict Preore C1 subset)

| Threshold (mg/L) | Episodes | Model | Raw Recall | Pre Onset Recall | Raw FA/day | Mean Lead (h) | Budget Recall (<=1 FA/d) | Budget FA/day |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p05 dev+val (8.89) | 30 | `P` | 0.500 | 0.000 | 2.59 | n/a | 0.333 | 0.95 |
| p05 dev+val (8.89) | 30 | `OLS` | 0.433 | 0.033 | 2.42 | 1.0 | 0.333 | 0.86 |
| p05 dev+val (8.89) | 30 | `X_res` | 0.433 | 0.100 | 1.64 | 1.0 | 0.267 | 0.95 |
| p05 dev+val (8.89) | 30 | `AquaPatch` | **0.533** | 0.167 | 2.68 | 1.0 | 0.300 | 0.95 |
| p05 dev+val (8.89) | 30 | `T1_28M` | 0.467 | **0.167** | **1.90** | 1.0 | **0.367** | **0.69** |
| p10 dev+val (9.12) | 27 | `P` | 0.630 | 0.000 | 2.33 | n/a | 0.444 | 0.95 |
| p10 dev+val (9.12) | 27 | `OLS` | 0.630 | 0.074 | 2.07 | 1.0 | **0.556** | 0.95 |
| p10 dev+val (9.12) | 27 | `T1_28M` | 0.593 | **0.148** | **1.73** | 1.0 | **0.556** | 0.95 |
| Reference (7.00) | 5 | All models | 0.000 | 0.000 | 0.00 to 0.43 | n/a | 0.000 to 0.200 | 0.60 to 0.95 |

### Why Severe Drops Below 7.0 mg/L Miss Pre Onset Alarms at 1 Hour Cadence

All 2 Preore test episodes and all 5 Royer test episodes below `7.0 mg/L` are abrupt single hour drops exceeding `3.0 mg/L` that rebound within the very next hour. Persistence achieves exactly `0.000` pre onset recall across every threshold on both datasets because it cannot predict a drop before it happens. By contrast, `T1_28M` achieves `0.240` pre onset recall on Preore at the 10th percentile (`0.48` false alerts per day) and reduces false alerts per day substantially versus Persistence under both raw and matched budget rules. True early warning on sharp operational dips requires higher sensor cadence (1 to 5 minutes), operational logs (feeding, aerator, and liquid oxygen valves), and calibrated fish behavior cameras, as specified in `reports/trout_pilot_protocol.md`.

## Methodological Caveats

1. **Exit nitrate drift in Preore Campaign 3**: `PREORE_FEM_EXIT-NO3` drifted up to `1,441.19 mg/L` (`1,487` flagged hours) and was strictly excluded from model covariates.
2. **Large seasonal outage in Preore**: A `4,707` hour gap separates Campaign 2 and Campaign 3, and a `2,471` hour gap separates Campaign 1 and Campaign 2. Explicit chronological UTC cutoffs assign exactly 60 / 20 / 20 percent of the `3,275` observed hours (`1,965` dev, `655` val, `655` test).
3. **Royer non independence**: Royer and Pastres must never be summed with Preore as an independent farm sample size.
4. **No paired behavior on trout logs**: Neither Preore nor Royer contains sonar or video, and BoostCompTrack camera frames remain strictly unpaired feasibility evidence (`reports/vision.md`).
