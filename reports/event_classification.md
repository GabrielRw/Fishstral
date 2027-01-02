# Causal Pre Onset Low Oxygen Event Classification on Preore 20 Minute Data

## Plain language summary

We tested whether `timestral-ops` could classify upcoming low oxygen dips in the next 20 to 60 minutes directly on `Preore` 20 minute water data instead of forecasting the oxygen curve first. It honestly lost to direct forecasting on both thresholds (`0.678` vs `0.860` AUROC at `9.63 mg/L` and `0.696` vs `0.836` at `8.50 mg/L`), and also trailed a simple summary statistic logistic regression baseline on ranking. The root cause is that per window normalization throws away the exact distance between current oxygen and the alarm threshold in `mg/L`, and crashes below `7.0 mg/L` had too few training examples to train a classifier at all.

## Executive Verdict

On held out Preore 20 minute test data, `TimestralOps_5M_pure` achieved AUROC 0.678 and PR AUC 0.215 at `dev_val_p10` (9.63 mg/L), versus `SummaryStats_LogReg` (0.795 / 0.276) and `T1_28M_regression` (0.860 / 0.517). At `operational_8_5` (8.50 mg/L), `TimestralOps_5M_pure` achieved AUROC 0.696 and PR AUC 0.198, versus `SummaryStats_LogReg` (0.795 / 0.143) and `T1_28M_regression` (0.836 / 0.347). Pre onset ranking vs `SummaryStats_LogReg`: mixed or trailing. Pre onset ranking vs `T1_28M_regression`: did not surpass T1_28M_regression on both thresholds. Because `T1_28M_regression` already forecasts the full next 60 minute trajectory with a 28M parameter backbone and `dev` contains only 21 positive pre onset ticks at 8.50 mg/L, these results reflect true held out performance without test peeking or subsampling.

## Experimental Protocol and Causality Guarantees

Dataset: `data/preore_20min.parquet` (4,954 ticks, exact 20 minute cadence, zero gaps, drifting NO3 excluded).
Splits: `dev` 2,972 ticks (`2020-07-01T15:20:00Z` to `2020-08-11T21:40:00Z`), `val` 991 ticks (`2020-08-11T22:00:00Z` to `2020-08-25T16:00:00Z`), `test` 991 ticks (`2020-08-25T16:20:00Z` to `2020-09-08T10:20:00Z`).
Eligible origins (requiring 32 tick past history = 10.67 hours ending at `origin_utc` and full 20 to 60 minute target window inside the same split): `dev` 2938, `val` 988, `test` 988 (100 percent aligned with `T1_28M` in `results/preore_20min_predictions.parquet`).
Multivariate channels (6 clean channels): `oxygen_value`, `inlet_oxygen_value`, `temperature_c`, `inlet_temperature_c`, `ph`, and `nh4_mg_l`. Missingness on `dev` was 14.64 percent for inlet oxygen and inlet temperature (leading 435 ticks before the inlet probe started) and 0.0 percent for the remaining 4 channels; `val` had 0.0 percent missingness and `test` had 0.1 percent (final tick only). All missing values are filled strictly causally via forward fill with `dev` channel median fallback for leading NaNs.
Primary training formulation: classifiers train strictly on `dev` origins where `oxygen_value(t) >= threshold` with binary target `y_pre_onset = 1` when `min(oxygen_value[t+1 : t+4]) < threshold` (next 20 to 60 minutes). Conditioning on `oxygen_value(t) >= threshold` prevents the trivial shortcut of detecting readings that are already below threshold. Both `TimestralClassifier` models use `mistralai/Timestral-5M` on CPU with `encoding_mode="dual_causal"`, `shifts=(0, 8, 16, 24)`, `head="auto"`, and `scoring="mse"` (proper LOO squared error instead of majority class accuracy for rare events).
Subsampling note: Full 100 percent of eligible dev origins with DO(t) >= threshold were used for training (2662 windows for dev_val_p10 and 2923 windows for operational_8_5); zero dev subsampling was needed.
Strict causal future mutation check at `2020-09-01T13:00:00Z` (496 future rows set to 9999.0 and -9999.0): passed=True, window max diff=0.0e+00, LogReg prob diff=0.0e+00, TimestralOps pure prob diff=0.0e+00, TimestralOps hybrid prob diff=0.0e+00.

## Rare Acute Stress Reference (Below 7.0 mg/L)

No classifier was trained for `< 7.0 mg/L` because positive support in `dev` is too scarce to learn reliably: `dev` has 3 pre onset ticks (1 episode), `val` has 3 pre onset ticks (1 episode), and `test` has 18 pre onset ticks (6 episodes).

## Results: Dev plus val p10 (9.63 mg/L)

Test set counts: 681 eligible pre onset origins (65 positive, 9.5 percent), 355 total `y_any_next3` positives across 988 origins, and 26 contiguous low oxygen episodes. Dev training origins (`DO >= threshold`): 2662 (110 positive, 4.13 percent). Target `T1_28M` median operational false alert budget: 0.291 false alerts per day.

| Model | Pre onset AUROC | Pre onset PR AUC | Brier (raw) | Any next3 AUROC | Pre onset ep recall | Raw ep recall | Mean lead (min) | False alerts/day | Val F1 ep recall | Val F1 fa/d | Fit (s) | Predict (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_28M_regression` | 0.860 | 0.517 | n/a | 0.966 | 10/26 (38%) | 26/26 (100%) | 42.0 | 0.29 | n/a | n/a | 0.00 | 0.00 |
| `T1_28M_q10_ref` | 0.910 | 0.540 | n/a | 0.955 | 26/26 (100%) | 26/26 (100%) | 83.1 | 7.77 | n/a | n/a | 0.00 | 0.00 |
| `SummaryStats_LogReg` | 0.795 | 0.276 | 0.311 | 0.896 | 8/26 (31%) | 22/26 (85%) | 72.5 | 3.41 | 25/26 (96%) | 11.48 | 0.06 | 0.00 |
| `TimestralOps_5M_pure` | 0.678 | 0.215 | 0.142 | 0.651 | 1/26 (4%) | 6/26 (23%) | 40.0 | 0.22 | 9/26 (35%) | 2.11 | 111.05 | 78.81 |
| `TimestralOps_5M_hybrid` | 0.644 | 0.204 | 0.140 | 0.595 | 1/26 (4%) | 3/26 (12%) | 40.0 | 0.29 | 9/26 (35%) | 3.34 | 193.92 | 86.54 |

Oracle test matched budget diagnostic (exploring ranking power at the exact `T1_28M` median false alert rate without `val` to `test` base rate shift; NOT used for fitted thresholds):

1. `T1_28M_regression`: 10/26 (38.5% pre onset recall), mean lead 44.0 min, 0.29 false alerts per day.
1. `T1_28M_q10_ref`: 9/26 (34.6% pre onset recall), mean lead 28.9 min, 0.29 false alerts per day.
1. `SummaryStats_LogReg`: 2/26 (7.7% pre onset recall), mean lead 40.0 min, 0.29 false alerts per day.
1. `TimestralOps_5M_pure`: 1/26 (3.8% pre onset recall), mean lead 40.0 min, 0.22 false alerts per day.
1. `TimestralOps_5M_hybrid`: 1/26 (3.8% pre onset recall), mean lead 60.0 min, 0.29 false alerts per day.

`TimestralOps_5M_pure` selected head `combined:linear` with LOO MSE 0.0010, alpha=0.001, kernel=linear.
`TimestralOps_5M_hybrid` selected head `hybrid_last:linear` with LOO MSE 0.0005, alpha=0.001, kernel=linear.

## Results: Operational trout buffer (8.50 mg/L)

Test set counts: 929 eligible pre onset origins (50 positive, 5.4 percent), 94 total `y_any_next3` positives across 988 origins, and 18 contiguous low oxygen episodes. Dev training origins (`DO >= threshold`): 2923 (21 positive, 0.72 percent). Target `T1_28M` median operational false alert budget: 0.145 false alerts per day.

| Model | Pre onset AUROC | Pre onset PR AUC | Brier (raw) | Any next3 AUROC | Pre onset ep recall | Raw ep recall | Mean lead (min) | False alerts/day | Val F1 ep recall | Val F1 fa/d | Fit (s) | Predict (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_28M_regression` | 0.836 | 0.347 | n/a | 0.902 | 5/18 (28%) | 16/18 (89%) | 60.0 | 0.15 | n/a | n/a | 0.00 | 0.00 |
| `T1_28M_q10_ref` | 0.887 | 0.404 | n/a | 0.928 | 17/18 (94%) | 18/18 (100%) | 105.9 | 5.59 | n/a | n/a | 0.00 | 0.00 |
| `SummaryStats_LogReg` | 0.795 | 0.143 | 0.167 | 0.853 | 6/18 (33%) | 15/18 (83%) | 150.0 | 6.83 | 9/18 (50%) | 9.37 | 0.09 | 0.01 |
| `TimestralOps_5M_pure` | 0.696 | 0.198 | 0.104 | 0.718 | 4/18 (22%) | 5/18 (28%) | 75.0 | 0.80 | 2/18 (11%) | 0.22 | 98.80 | 75.00 |
| `TimestralOps_5M_hybrid` | 0.701 | 0.166 | 0.104 | 0.696 | 3/18 (17%) | 4/18 (22%) | 46.7 | 0.73 | 2/18 (11%) | 0.22 | 126.56 | 79.28 |

Oracle test matched budget diagnostic (exploring ranking power at the exact `T1_28M` median false alert rate without `val` to `test` base rate shift; NOT used for fitted thresholds):

1. `T1_28M_regression`: 4/18 (22.2% pre onset recall), mean lead 35.0 min, 0.07 false alerts per day.
1. `T1_28M_q10_ref`: 2/18 (11.1% pre onset recall), mean lead 20.0 min, 0.15 false alerts per day.
1. `SummaryStats_LogReg`: 0/18 (0.0% pre onset recall), mean lead n/a min, 0.15 false alerts per day.
1. `TimestralOps_5M_pure`: 1/18 (5.6% pre onset recall), mean lead 80.0 min, 0.15 false alerts per day.
1. `TimestralOps_5M_hybrid`: 0/18 (0.0% pre onset recall), mean lead n/a min, 0.07 false alerts per day.

`TimestralOps_5M_pure` selected head `combined:linear` with LOO MSE 0.0002, alpha=0.001, kernel=linear.
`TimestralOps_5M_hybrid` selected head `hybrid_combined:linear` with LOO MSE 0.0001, alpha=0.001, kernel=linear.

## Root Cause Analysis: Why Zero Shot Shape Classifiers Trail Forecasting

Inspection of `timestral_ops/encoder.py` confirms that both `TimestralEncoder.extract_dense_views` (default `global_norm=False` with causal per window scaling) and `RawMultiScaleConvExtractor._standardize_and_diff` (explicit per window z standardization `(x - mean) / std`) normalize each 32 tick window independently. That design works well for shape classification (such as feeding state recognition), but discards the raw absolute distance `oxygen_value(t) - threshold` in mg/L. In contrast, `T1_28M_regression` restores absolute scale to forecast future mg/L levels directly, and `SummaryStats_LogReg` receives unnormalized `last`, `mean`, `min`, and `max` oxygen levels. Additionally, the seasonal regime shift from `dev` (0.72 percent positive at 8.50 mg/L) to `test` (5.4 percent positive) causes `val` calibrated cutoffs to shift aggressively for `SummaryStats_LogReg` (3.41 and 6.83 false alerts per day). On `operational_8_5`, `TimestralOps_5M_pure` still beats `SummaryStats_LogReg` in PR AUC (0.198 vs 0.143) with far fewer false alerts per day (0.80 vs 6.83), but neither `TimestralOps` variant matches `T1_28M_regression` on either threshold.

## Runtime and Calibration Notes

Shared frozen Timestral 5M dual causal dense view extraction on Apple M4 CPU (4 threads): `dev` 34.63 s, `val` 13.66 s, `test` 40.56 s. Note on raw Brier score: `LOORidgeClassifier` and `LOOKernelRidgeClassifier` apply softmax to linear one hot `[0, 1]` regression scores, which compresses raw probabilities toward `[0.27, 0.73]` and inflates raw Brier score even when ranking (AUROC and PR AUC) is strong. Similarly, `SummaryStats_LogReg` uses `class_weight="balanced"`, which shifts raw probabilities upward relative to the low empirical base rate. Probability thresholds for alerts are always calibrated strictly on `val` (zero test peeking).

![Causal event classifier PR curves and operating points](figures/event_classifier_roc.png)
