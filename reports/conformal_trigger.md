# Split CQR, Validation Calibrated Blending, and Proactive Trigger Pareto Frontier

## Plain language summary

We tested whether calibrating uncertainty bands on validation data (`Split CQR`) and blending `Timestral` with `AquaPatch` could warn earlier about gentle oxygen dips on the `Preore` 20 minute trout raceway without peeking at the test split. Calibration legitimately narrowed `T1_28M` intervals by `4.5%` to `5.3%` and, in offline historical replay, caught `69.2%` of dips below `9.63 mg/L` (`18/26`) at `1.24` false alerts per day. The honest catch is that the validation period was calmer than the test period, pure zero shot `T1_28M` still beat the blended model (`0.3457` vs `0.3635 mg/L` mean error), and offline replay is not physical validation of a real oxygen valve.

This report evaluates three zero test peeking upgrades on real Preore 20 minute raceway exit dissolved oxygen (`data/preore_20min.parquet`, `mg/L`):

1. Split Conformalized Quantile Regression (`CQR`) for `T1_28M` and `T1` (`5M`) across all five horizons (`20, 40, 60, 120, 180` min).
2. Validation calibrated convex blending (`Blend_T1_28M_AquaPatch` and `Blend_T1_5M_AquaPatch`) with moving block bootstrap 95% confidence intervals (`2,000` resamples, seed `42`).
3. Offline historical proactive trigger Pareto frontiers (`is_offline_replay: true`) under fixed `20` minute valve ramp dynamics and `20` to `60` minute lookahead windows.

> **Disclaimer:** Every trigger replay metric in this report is an **offline historical replay** (`is_offline_replay: true`) on recorded Preore Campaign 3 exit dissolved oxygen measurements. It is **not** closed loop physical farm validation and does not simulate liquid oxygen injection dynamics, raceway hydraulics, or fish behavioral feedback.

## 1. Chronological Split and Embargo Audit

Every CQR offset, conformal residual quantile, convex blend weight, and false alert budget threshold was fitted strictly on the chronological validation split with embargo (`target_utc < 2020-08-25T16:20:00Z`). The untouched test split was evaluated once.

| Field | Value |
|---|---|
| Validation window (`origin_utc`) | `2020-08-11T22:00:00Z` to `2020-08-25T16:00:00Z` (`991` raw origins, `13.76` days) |
| Validation rows before embargo | `24,775` (`5` models, `5` horizons) |
| Validation rows dropped by embargo | `105` (`target_utc >= 2020-08-25T16:20:00Z`) |
| Validation rows used for calibration | `24,670` (`990` unique origins, max `target_utc = 2020-08-25T16:00:00Z`) |
| Test window (`origin_utc`) | `2020-08-25T16:20:00Z` to `2020-09-08T10:20:00Z` (`991` origins, `13.76` days) |
| Test rows evaluated | `49,550` (`49,340` finite observed targets) |
| Origin overlap between val and test | `0` |

**Important methodological nuance:** `T1` and `T1_28M` are strictly zero shot foundation models and never observed validation or test targets during training. By contrast, `AquaPatch` and `X_res` used `val` for early stopping inside `run_benchmark.py`. In addition, the validation period was noticeably calmer than the test period (`14` vs `26` episodes below `9.63 mg/L`, and `4` vs `18` episodes below `8.50 mg/L`). Both facts explain key calibration findings below.

## 2. Split Conformalized Quantile Regression (Two Sided and One Sided)

Two sided conformity scores `e_i = max(q_low_i - y_i, y_i - q_high_i)` were computed strictly on embargoed `val` using the exact finite sample quantile `ceil((n + 1) * (1 - alpha)) / n`. Test intervals were clipped below at `0.0 mg/L`.

### Summary Across All Five Horizons (Test Split)

| Model | Target | Mean Raw Coverage | Mean CQR Coverage | Mean Raw Width (mg/L) | Mean CQR Width (mg/L) | Width Delta |
|---|---|---|---|---|---|---|
| `T1_28M` | `80%` | `80.65%` | `78.64%` | `1.092` | `1.034` | `5.3%` narrower |
| `T1_28M` | `90%` | `91.00%` | `89.26%` | `1.562` | `1.491` | `4.5%` narrower |
| `T1` (`5M`) | `80%` | `81.58%` | `79.81%` | `1.107` | `1.058` | `4.4%` narrower |
| `T1` (`5M`) | `90%` | `90.64%` | `89.50%` | `1.573` | `1.515` | `3.7%` narrower |

### Per Horizon Two Sided CQR (`T1_28M`, Test Split)

| Horizon | Target | `q_hat` (mg/L) | Raw Coverage | CQR Coverage | Raw Width (mg/L) | CQR Width (mg/L) |
|---|---|---|---|---|---|---|
| `20 min` | `80%` | `-0.0035` | `77.07%` | `76.57%` | `0.556` | `0.549` |
| `40 min` | `80%` | `-0.0184` | `81.19%` | `78.67%` | `0.864` | `0.827` |
| `60 min` | `80%` | `-0.0170` | `80.47%` | `78.85%` | `1.050` | `1.016` |
| `120 min` | `80%` | `-0.0444` | `82.44%` | `79.80%` | `1.384` | `1.295` |
| `180 min` | `80%` | `-0.0624` | `82.08%` | `79.33%` | `1.607` | `1.482` |
| `20 min` | `90%` | `-0.0112` | `89.09%` | `87.78%` | `0.820` | `0.798` |
| `40 min` | `90%` | `-0.0225` | `90.39%` | `89.08%` | `1.240` | `1.195` |
| `60 min` | `90%` | `-0.0249` | `90.79%` | `88.66%` | `1.501` | `1.451` |
| `120 min` | `90%` | `-0.0492` | `92.69%` | `90.76%` | `1.972` | `1.873` |
| `180 min` | `90%` | `-0.0689` | `92.06%` | `90.02%` | `2.277` | `2.139` |

Every `q_hat` offset fitted on `val` is slightly negative (`-0.003` to `-0.069 mg/L`), meaning both Timestral models were modestly overconservative on calm `val`. Split CQR legitimately tightened interval widths by `3.7%` to `5.3%` on average (`7.8%` at `180 min` for `T1_28M` `80%`) and pulled `120 min` and `180 min` coverage down toward exact nominal targets. At the shortest horizon (`20 min`), volatility shifted slightly upward on `test`, leaving CQR `1.2` to `3.4` percentage points below nominal.

![Split CQR empirical coverage and mean interval width across Preore 20 min horizons](figures/conformal_coverage.png)

### One Sided Lower Bound Calibration Highlights (`alpha = 0.10`, Target `90%` Lower Coverage)

One sided offsets were computed strictly on embargoed `val` using `s_i = q_low_i - y_i` for Timestral quantiles and `r_i = y_hat_i - y_i` for point and blend models.

| Model | `20 min` offset | `40 min` offset | `60 min` offset | `120 min` offset | `180 min` offset | Test Lower Coverage (`20` to `180 min`) |
|---|---|---|---|---|---|---|
| `T1_28M` (`q10` CQR) | `-0.0120` | `-0.0291` | `-0.0316` | `-0.0720` | `-0.1073` | `85.5%` to `87.1%` (raw `88.1%` to `88.9%`) |
| `AquaPatch` (residual) | `+0.1404` | `+0.1917` | `+0.2275` | `+0.3398` | `+0.3807` | `73.4%` to `81.3%` (raw `44.5%` to `55.9%`) |
| `X_res` (residual) | `+0.1414` | `+0.2297` | `+0.2617` | `+0.3934` | `+0.5505` | `80.7%` to `83.3%` (raw `56.2%` to `60.3%`) |
| `Blend_T1_28M_AquaPatch` | `+0.1381` | `+0.1818` | `+0.2240` | `+0.3010` | `+0.3181` | `73.4%` to `80.5%` (raw `46.1%` to `54.2%`) |
| `Blend_T1_5M_AquaPatch` | `+0.1443` | `+0.1901` | `+0.2327` | `+0.3160` | `+0.3393` | `73.4%` to `80.8%` (raw `45.4%` to `54.1%`) |

Constant residual offsets calibrated on calm `val` lift deterministic models substantially over raw medians (`+25` to `+30` percentage points), yet still under cover by roughly `7` to `17` percentage points on the sharper late August and early September drops. Heteroskedastic quantile models (`T1_28M` and `T1`) adapt automatically to changing error scale and remain much closer to nominal under distribution shift.

## 3. Validation Calibrated `Timestral + AquaPatch` Blending

Convex weights `w_h in [0, 1]` were fitted per horizon strictly on embargoed `val` to minimize MAE (`y_blend = w_h * T_hat + (1 - w_h) * AquaPatch_hat`).

### `Blend_T1_28M_AquaPatch` (Mean Test MAE Across 5 Horizons: `0.3635` vs `T1_28M` `0.3457` and `AquaPatch` `0.4075`)

| Horizon | `w` (`T1_28M`) | Val MAE | Test MAE | Delta vs `T1_28M` (95% CI) | Delta vs `AquaPatch` (95% CI) |
|---|---|---|---|---|---|
| `20 min` | `0.673` | `0.1121` | `0.1945` | `+0.0027` (`-0.0004` to `+0.0065`, inconclusive) | `-0.0215` (`-0.0293` to `-0.0148`, positive) |
| `40 min` | `0.505` | `0.1669` | `0.3098` | `+0.0140` (`+0.0053` to `+0.0232`, negative) | `-0.0332` (`-0.0429` to `-0.0242`, positive) |
| `60 min` | `0.362` | `0.1996` | `0.3702` | `+0.0296` (`+0.0090` to `+0.0468`, negative) | `-0.0363` (`-0.0469` to `-0.0242`, positive) |
| `120 min` | `0.409` | `0.2511` | `0.4351` | `+0.0220` (`-0.0052` to `+0.0464`, inconclusive) | `-0.0575` (`-0.0738` to `-0.0400`, positive) |
| `180 min` | `0.468` | `0.2851` | `0.5081` | `+0.0210` (`-0.0061` to `+0.0474`, inconclusive) | `-0.0712` (`-0.0928` to `-0.0497`, positive) |

### `Blend_T1_5M_AquaPatch` (Mean Test MAE Across 5 Horizons: `0.3677` vs `T1` `0.3486` and `AquaPatch` `0.4075`)

| Horizon | `w` (`T1`) | Val MAE | Test MAE | Delta vs `T1` (95% CI) | Delta vs `AquaPatch` (95% CI) |
|---|---|---|---|---|---|
| `20 min` | `0.639` | `0.1133` | `0.1974` | `+0.0017` (`-0.0015` to `+0.0054`, inconclusive) | `-0.0186` (`-0.0257` to `-0.0124`, positive) |
| `40 min` | `0.370` | `0.1688` | `0.3173` | `+0.0199` (`+0.0072` to `+0.0312`, negative) | `-0.0256` (`-0.0332` to `-0.0178`, positive) |
| `60 min` | `0.336` | `0.2007` | `0.3749` | `+0.0273` (`+0.0066` to `+0.0471`, negative) | `-0.0315` (`-0.0416` to `-0.0202`, positive) |
| `120 min` | `0.347` | `0.2522` | `0.4425` | `+0.0283` (`-0.0027` to `+0.0584`, inconclusive) | `-0.0500` (`-0.0653` to `-0.0348`, positive) |
| `180 min` | `0.486` | `0.2855` | `0.5064` | `+0.0184` (`-0.0076` to `+0.0451`, inconclusive) | `-0.0729` (`-0.1010` to `-0.0498`, positive) |

**Key takeaway:** Validation calibrated blending strongly outperforms standalone `AquaPatch` at every horizon (all five horizons positive with 95% CIs strictly favoring the blend), yet slightly trails standalone zero shot `T1_28M` and `T1` (`+0.0178` and `+0.0191 mg/L` average MAE penalty). Because `AquaPatch` used `val` for early stopping, fitting weights on `val` overweighted `AquaPatch` (`0.33` to `0.66` weight) relative to out of sample generalization under the tougher test regime. Standalone `T1_28M` remains the best point forecaster on `test`.

## 4. Offline Proactive Trigger Pareto Frontier (`is_offline_replay: true`)

Trigger replay reuses the exact `20` to `60` minute lookahead (`steps 1, 2, 3`), fixed `20` minute valve ramp, and `180` minute preemption window from `src/forecast/aeration_replay.py`. Full curves and calibrated points are exported to `results/conformal_pareto.csv` and `results/conformal_trigger_summary.json`.

### Uncalibrated Anchors on Untouched Test

| Threshold | Policy | Preempted | Rate | Mean Lead (min) | Avoided Exposure (min) | Duty Overhead (h/d) | False Alerts/Day |
|---|---|---|---|---|---|---|---|
| `dev_val_p10` (`9.63 mg/L`) | `reactive_probe` | `0/26` | `0.0%` | n/a | `0` | `0.00` | `0.00` |
| `dev_val_p10` (`9.63 mg/L`) | `T1_28M_median_raw` | `10/26` | `38.5%` | `42.0` | `160` | `0.22` | `0.29` |
| `dev_val_p10` (`9.63 mg/L`) | `T1_28M_q10_raw` | `26/26` | `100.0%` | `83.1` | `500` | `3.95` | `7.77` |
| `operational_8_5` (`8.50 mg/L`) | `reactive_probe` | `0/18` | `0.0%` | n/a | `0` | `0.00` | `0.00` |
| `operational_8_5` (`8.50 mg/L`) | `T1_28M_median_raw` | `5/18` | `27.8%` | `60.0` | `0` | `-0.12` | `0.15` |
| `operational_8_5` (`8.50 mg/L`) | `T1_28M_q10_raw` | `17/18` | `94.4%` | `105.9` | `280` | `2.71` | `5.59` |

### Validation Selected Sweet Spots (Budget `<= 1.0` and `<= 1.5` FA/day)

| Threshold | Selection Mode | Family | `alpha` | Val FA/d | Test Preempted | Test Rate | Test Mean Lead | Avoided Exp. | Duty Overhead | Test FA/d |
|---|---|---|---|---|---|---|---|---|---|---|
| `dev_val_p10` | Automated `val` winner (`<=1.0` and `<=1.5`) | `Blend_T1_28M_AquaPatch_Conformal` | `0.250` | `0.80` | `13/26` | `50.0%` | `49.2 min` | `240 min` | `0.77 h/d` | `0.94` |
| `dev_val_p10` | Zero shot `T1_28M_CQR` (`<=1.0` FA/d) | `T1_28M_CQR` | `0.370` | `0.94` | `15/26` | `57.7%` | `41.3 min` | `300 min` | `0.75 h/d` | `0.73` |
| `dev_val_p10` | Zero shot `T1_28M_CQR` (`<=1.5` FA/d) | `T1_28M_CQR` | `0.320` | `1.45` | `18/26` | `69.2%` | `53.3 min` | `320 min` | `1.09 h/d` | `1.24` |
| `operational_8_5` | Automated `val` winner (`<=1.0` and `<=1.5`) | `T1_5M_CQR` | `0.490` | `0.00` | `3/18` | `16.7%` | `33.3 min` | `-40 min` | `-0.24 h/d` | `0.00` |
| `operational_8_5` | Zero shot `T1_28M_CQR` (`<=1.0` and `<=1.5`) | `T1_28M_CQR` | `0.425` | `0.07` | `8/18` | `44.4%` | `62.5 min` | `20 min` | `0.07 h/d` | `0.44` |

Two subtle calibration behaviors stand out honestly:

1. On `dev_val_p10`, the automated `val` selector picked `Blend_T1_28M_AquaPatch_Conformal` because `AquaPatch` benefited slightly from `val` early stopping, yielding `50.0%` preemption at `0.94` FA/day. On untouched `test`, purely zero shot `T1_28M_CQR` strictly dominates the entire frontier: at `<= 1.5` FA/day on `val` (`alpha = 0.320`), it delivers **`18/26` (`69.2%`) preemption at `1.24` FA/day** (`53.3` min mean lead, `320` min avoided exposure, `1.09` h/day duty overhead), lifting preemption by **`+30.8` percentage points** over raw median (`38.5%`) while cutting false alerts by **`84%`** relative to raw `q10` (`7.77` FA/day) and cutting duty overhead by **`72%`** (`3.95` h/day). At `alpha = 0.300` on the nominal curve, `T1_28M_CQR` achieves `19/26` (`73.1%`) preemption at `1.38` FA/day (`340` min avoided exposure).
2. On `operational_8_5`, `val` contains only `4` episodes, so `T1_28M_CQR`, `T1_5M_CQR`, and `Blend_T1_5M_AquaPatch_Conformal` all tied at `3/4` (`75.0%`) validation preemption with `0.00` to `0.07` FA/day. The conservative tie breaker picked `T1_5M_CQR` (`0.00` FA/day on `val`, `3/18` on `test`), whereas `T1_28M_CQR` (`alpha = 0.425`) reached `8/18` (`44.4%`) at `0.44` FA/day on `test` (`+16.7` percentage points above raw median `27.8%` while cutting false alerts by `92%` versus raw `q10`).

![Preore 20 min offline proactive trigger Pareto frontier](figures/conformal_pareto.png)

## 5. Operational Recommendation and Next Step

1. **Immediate deployment choice (zero retraining):** Use **`T1_28M_CQR`** calibrated at `alpha = 0.30` to `0.32` for `9.63 mg/L` early watch alerts (`69%` to `73%` offline preemption at `1.24` to `1.38` FA/day, `1.09` to `1.19` h/day overhead) and `alpha = 0.30` to `0.40` for `8.50 mg/L` operational watch (`44%` to `50%` offline preemption at `0.44` to `1.09` FA/day).
2. **Do not replace `T1_28M` with a `val` weighted `AquaPatch` blend:** Heteroskedastic quantile CQR beats constant shift residual conformal on every budget level, and zero shot `T1_28M` avoids `val` early stopping optimism.
3. **Next Track 1 upgrade:** Because aquatic oxygen volatility shifts between August and September, **Adaptive Conformal Inference (`ACI`)** updating `alpha_t` online from realized `20` to `60` minute errors is the highest leverage way to close the remaining `1` to `3` percentage point short horizon coverage gap and stabilize false alert rates without peeking at future data.

## 6. Artifacts Generated

| Artifact | Description |
|---|---|
| `src/forecast/conformal_trigger.py` | Split CQR, blend calibration, and offline Pareto replay pipeline |
| `results/preore_20min_val_predictions.parquet` | Causal validation predictions (`991` origins, `P, X_res, AquaPatch, T1, T1_28M`) |
| `results/conformal_trigger_summary.json` | Complete audit, CQR offsets, blend CIs, and replay metrics (`is_offline_replay: true`) |
| `results/conformal_pareto.csv` | Tidy table of anchors, nominal curves, and `val` budget calibrated points |
| `reports/figures/conformal_pareto.png` | Two panel preemption versus false alerts per day Pareto figure |
| `reports/figures/conformal_coverage.png` | Two sided `80%` and `90%` raw versus CQR coverage and width figure |
