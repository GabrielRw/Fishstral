# Fishstral Forecast Benchmark Report

## Overview

This report summarizes strictly causal rolling origin forecasts evaluated on the held out test split. Oxygen measurements are reported in `pct_sat`.

Primary verdict (`T1` minus `T2` at horizon `1` hours): **inconclusive** (delta MAE `0.0184` `pct_sat`, 95 percent block bootstrap interval from `-0.0165` to `0.0679`).

## Chronological Split Boundaries

Splits use common UTC date cutoffs across cages and probes with strict target embargo so no dev target enters validation and no validation target enters test.

| Split | Start UTC | End UTC | Unique timestamps |
| --- | --- | --- | --- |
| dev | `2019-05-21T09:00:00Z` | `2019-08-09T20:00:00Z` | 1932 |
| val | `2019-08-09T21:00:00Z` | `2019-09-05T16:00:00Z` | 644 |
| test | `2019-09-05T17:00:00Z` | `2019-10-02T12:00:00Z` | 644 |

## Paired Sonar Test Metrics

All models within each horizon share the exact same intersection of eligible origins where sonar is available. Because seasonal persistence (`S`) requires a prior 24 hour observation, the full 9 model intersection drops 24 origins where `S` is missing, whereas direct pairwise bootstrap comparisons below use all shared origins available for each pair.

| Horizon (h) | Model | Origins | Missing | MAE (pct_sat) | RMSE (pct_sat) | Bias (pct_sat) | Cov 80 | Cov 90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `P` | 176 | 0 | 1.9466 | 2.4884 | 0.0028 | n/a | n/a |
| 1 | `S` | 176 | 24 | 3.5625 | 4.8637 | 0.4455 | n/a | n/a |
| 1 | `X` | 176 | 0 | 2.8973 | 3.6427 | 2.6675 | n/a | n/a |
| 1 | `X+` | 176 | 0 | 3.3117 | 4.0138 | 3.2145 | n/a | n/a |
| 1 | `X+_lag1` | 176 | 0 | 3.4194 | 4.0900 | 3.3056 | n/a | n/a |
| 1 | `T0` | 176 | 0 | 1.6951 | 2.1692 | 0.1802 | 0.756 | 0.864 |
| 1 | `T1` | 176 | 0 | 1.7041 | 2.1785 | 0.1636 | 0.739 | 0.869 |
| 1 | `T2` | 176 | 0 | 1.7028 | 2.1725 | 0.2105 | 0.744 | 0.881 |
| 1 | `T2_lag1` | 176 | 0 | 1.7109 | 2.1841 | 0.2093 | 0.739 | 0.875 |
| 3 | `P` | 174 | 0 | 3.8593 | 4.8625 | -0.0340 | n/a | n/a |
| 3 | `S` | 174 | 24 | 3.4930 | 4.7904 | 0.4184 | n/a | n/a |
| 3 | `X` | 174 | 0 | 6.6089 | 7.6638 | 6.2385 | n/a | n/a |
| 3 | `X+` | 174 | 0 | 8.7167 | 9.5436 | 8.4976 | n/a | n/a |
| 3 | `X+_lag1` | 174 | 0 | 9.1891 | 9.9673 | 8.8585 | n/a | n/a |
| 3 | `T0` | 174 | 0 | 2.6006 | 3.4204 | 0.3406 | 0.736 | 0.891 |
| 3 | `T1` | 174 | 0 | 2.6189 | 3.4818 | 0.3601 | 0.770 | 0.874 |
| 3 | `T2` | 174 | 0 | 2.6105 | 3.4640 | 0.4143 | 0.759 | 0.879 |
| 3 | `T2_lag1` | 174 | 0 | 2.6166 | 3.4753 | 0.4116 | 0.759 | 0.879 |
| 6 | `P` | 171 | 0 | 4.6408 | 5.9979 | -0.0046 | n/a | n/a |
| 6 | `S` | 171 | 24 | 3.4828 | 4.8108 | 0.4525 | n/a | n/a |
| 6 | `X` | 171 | 0 | 4.8228 | 5.8246 | 4.5116 | n/a | n/a |
| 6 | `X+` | 171 | 0 | 5.4108 | 6.5743 | 5.2122 | n/a | n/a |
| 6 | `X+_lag1` | 171 | 0 | 5.4626 | 6.5647 | 5.2802 | n/a | n/a |
| 6 | `T0` | 171 | 0 | 2.6525 | 3.5128 | 0.3065 | 0.836 | 0.924 |
| 6 | `T1` | 171 | 0 | 2.7257 | 3.5992 | 0.4134 | 0.860 | 0.936 |
| 6 | `T2` | 171 | 0 | 2.7151 | 3.5796 | 0.4886 | 0.830 | 0.942 |
| 6 | `T2_lag1` | 171 | 0 | 2.7208 | 3.5896 | 0.4833 | 0.830 | 0.942 |
| 12 | `P` | 165 | 0 | 2.8387 | 3.6543 | 0.2565 | n/a | n/a |
| 12 | `S` | 165 | 24 | 3.6050 | 4.9664 | 0.4334 | n/a | n/a |
| 12 | `X` | 165 | 0 | 3.8035 | 4.8922 | 3.5568 | n/a | n/a |
| 12 | `X+` | 165 | 0 | 2.8132 | 3.8173 | 1.6034 | n/a | n/a |
| 12 | `X+_lag1` | 165 | 0 | 3.3834 | 4.5166 | 2.9388 | n/a | n/a |
| 12 | `T0` | 165 | 0 | 2.6225 | 3.5096 | 0.4514 | 0.848 | 0.933 |
| 12 | `T1` | 165 | 0 | 2.7721 | 3.6872 | 0.5299 | 0.873 | 0.921 |
| 12 | `T2` | 165 | 0 | 2.7247 | 3.6206 | 0.6149 | 0.879 | 0.921 |
| 12 | `T2_lag1` | 165 | 0 | 2.7367 | 3.6296 | 0.6219 | 0.885 | 0.927 |
| 24 | `P` | 156 | 0 | 3.5643 | 4.9414 | 0.7694 | n/a | n/a |
| 24 | `S` | 156 | 19 | 3.5643 | 4.9414 | 0.7694 | n/a | n/a |
| 24 | `X` | 156 | 0 | 5.4272 | 6.5886 | 5.3680 | n/a | n/a |
| 24 | `X+` | 156 | 0 | 5.4584 | 6.6247 | 5.3986 | n/a | n/a |
| 24 | `X+_lag1` | 156 | 0 | 5.4500 | 6.6175 | 5.3902 | n/a | n/a |
| 24 | `T0` | 156 | 0 | 3.1455 | 4.2410 | 0.8130 | 0.859 | 0.942 |
| 24 | `T1` | 156 | 0 | 3.5448 | 4.7926 | 1.0466 | 0.853 | 0.974 |
| 24 | `T2` | 156 | 0 | 3.3897 | 4.5021 | 1.0978 | 0.853 | 0.942 |
| 24 | `T2_lag1` | 156 | 0 | 3.3907 | 4.4903 | 1.0977 | 0.846 | 0.936 |

## Sensor Only Evaluation Across All Observed Hours

Sensor only models are evaluated separately across every observed oxygen hour without dropping hours that lack sonar.

| Horizon (h) | Model | Origins | Missing | MAE (pct_sat) | RMSE (pct_sat) | Bias (pct_sat) | Cov 80 | Cov 90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `P` | 185 | 0 | 1.9040 | 2.4486 | -0.0010 | n/a | n/a |
| 1 | `S` | 185 | 24 | 3.5184 | 4.8102 | 0.3979 | n/a | n/a |
| 1 | `X` | 185 | 0 | 2.8832 | 3.6159 | 2.6646 | n/a | n/a |
| 1 | `T0` | 185 | 0 | 1.6631 | 2.1361 | 0.1404 | 0.757 | 0.870 |
| 1 | `T1` | 185 | 0 | 1.6716 | 2.1475 | 0.1245 | 0.741 | 0.870 |
| 3 | `P` | 183 | 0 | 3.8356 | 4.8158 | 0.0329 | n/a | n/a |
| 3 | `S` | 183 | 24 | 3.5447 | 4.8350 | 0.3901 | n/a | n/a |
| 3 | `X` | 183 | 0 | 6.6726 | 7.6990 | 6.3204 | n/a | n/a |
| 3 | `T0` | 183 | 0 | 2.6270 | 3.4192 | 0.2780 | 0.727 | 0.885 |
| 3 | `T1` | 183 | 0 | 2.6367 | 3.4688 | 0.3017 | 0.765 | 0.869 |
| 6 | `P` | 180 | 0 | 4.5999 | 5.9290 | 0.1142 | n/a | n/a |
| 6 | `S` | 180 | 24 | 3.5457 | 4.8524 | 0.4547 | n/a | n/a |
| 6 | `X` | 180 | 0 | 4.9031 | 5.8871 | 4.6075 | n/a | n/a |
| 6 | `T0` | 180 | 0 | 2.6069 | 3.4598 | 0.2793 | 0.839 | 0.928 |
| 6 | `T1` | 180 | 0 | 2.6797 | 3.5437 | 0.3861 | 0.867 | 0.939 |
| 12 | `P` | 174 | 0 | 2.8995 | 3.7229 | 0.2474 | n/a | n/a |
| 12 | `S` | 174 | 24 | 3.5837 | 4.8995 | 0.4404 | n/a | n/a |
| 12 | `X` | 174 | 0 | 3.8061 | 4.8863 | 3.5360 | n/a | n/a |
| 12 | `T0` | 174 | 0 | 2.6855 | 3.5736 | 0.4098 | 0.839 | 0.925 |
| 12 | `T1` | 174 | 0 | 2.8295 | 3.7390 | 0.4703 | 0.856 | 0.914 |
| 24 | `P` | 162 | 0 | 3.5698 | 4.9197 | 0.7104 | n/a | n/a |
| 24 | `S` | 162 | 24 | 3.5698 | 4.9197 | 0.7104 | n/a | n/a |
| 24 | `X` | 162 | 0 | 5.3903 | 6.5315 | 5.3333 | n/a | n/a |
| 24 | `T0` | 162 | 0 | 3.1319 | 4.2146 | 0.7328 | 0.858 | 0.944 |
| 24 | `T1` | 162 | 0 | 3.5233 | 4.7538 | 0.9541 | 0.852 | 0.975 |

## Paired Decision Comparisons (Moving Block Bootstrap)

Positive delta MAE means the second model achieves lower error than the first model.

| Comparison | Horizon | Model A | Model B | Origins | Delta MAE (pct_sat) | 95% CI low | 95% CI high | Lag 1 AC | Block len | Indep blocks | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T1_minus_T2` | 1 | `T1` | `T2` | 200 | 0.0184 | -0.0165 | 0.0679 | 0.380 | 4 | 50 | inconclusive |
| `X_minus_Xplus` | 1 | `X` | `X+` | 200 | -0.3741 | -0.4829 | -0.2700 | 0.154 | 4 | 50 | negative |
| `T2_lag1_minus_T2` | 1 | `T2_lag1` | `T2` | 200 | 0.0058 | -0.0025 | 0.0145 | 0.018 | 4 | 50 | inconclusive |
| `strongest_baseline_minus_T2` | 1 | `P` | `T2` | 200 | 0.1741 | 0.0213 | 0.3143 | 0.028 | 4 | 50 | positive |
| `T1_minus_T2` | 3 | `T1` | `T2` | 198 | 0.0589 | -0.0108 | 0.1397 | 0.482 | 5 | 39 | inconclusive |
| `X_minus_Xplus` | 3 | `X` | `X+` | 198 | -1.9211 | -2.3473 | -1.5297 | 0.616 | 7 | 28 | negative |
| `T2_lag1_minus_T2` | 3 | `T2_lag1` | `T2` | 198 | 0.0066 | -0.0073 | 0.0193 | 0.055 | 4 | 49 | inconclusive |
| `strongest_baseline_minus_T2` | 3 | `S` | `T2` | 174 | 0.8826 | 0.3265 | 1.5605 | 0.443 | 4 | 43 | positive |
| `T1_minus_T2` | 6 | `T1` | `T2` | 195 | 0.0957 | -0.0083 | 0.2524 | 0.563 | 12 | 16 | inconclusive |
| `X_minus_Xplus` | 6 | `X` | `X+` | 195 | -0.7849 | -1.2639 | -0.4331 | 0.600 | 9 | 21 | negative |
| `T2_lag1_minus_T2` | 6 | `T2_lag1` | `T2` | 195 | 0.0037 | -0.0161 | 0.0217 | 0.065 | 4 | 48 | inconclusive |
| `strongest_baseline_minus_T2` | 6 | `S` | `T2` | 171 | 0.7676 | 0.2406 | 1.3907 | 0.422 | 4 | 42 | positive |
| `T1_minus_T2` | 12 | `T1` | `T2` | 189 | 0.0990 | -0.0036 | 0.2353 | 0.353 | 6 | 31 | inconclusive |
| `X_minus_Xplus` | 12 | `X` | `X+` | 189 | 0.5689 | -0.2162 | 1.3542 | 0.703 | 19 | 9 | inconclusive |
| `T2_lag1_minus_T2` | 12 | `T2_lag1` | `T2` | 189 | 0.0004 | -0.0288 | 0.0283 | 0.177 | 4 | 47 | inconclusive |
| `strongest_baseline_minus_T2` | 12 | `X+` | `T2` | 189 | 0.4303 | -0.1506 | 1.0994 | 0.558 | 8 | 23 | inconclusive |
| `strongest_sensor_baseline_minus_T2` | 12 | `P` | `T2` | 189 | -0.0037 | -0.2765 | 0.2563 | 0.217 | 4 | 47 | inconclusive |
| `T1_minus_T2` | 24 | `T1` | `T2` | 175 | 0.1495 | 0.0556 | 0.2698 | -0.014 | 4 | 43 | positive |
| `X_minus_Xplus` | 24 | `X` | `X+` | 175 | -0.0275 | -0.0476 | -0.0115 | 0.271 | 4 | 43 | negative |
| `T2_lag1_minus_T2` | 24 | `T2_lag1` | `T2` | 175 | 0.0051 | -0.0189 | 0.0274 | -0.114 | 4 | 43 | inconclusive |
| `strongest_baseline_minus_T2` | 24 | `P` | `T2` | 175 | 0.0310 | -0.3643 | 0.5086 | 0.582 | 6 | 29 | inconclusive |
| `T1_minus_T2` | all | `T1` | `T2` | 218 | 0.0811 | 0.0155 | 0.1694 | 0.431 | 6 | 36 | positive |
| `X_minus_Xplus` | all | `X` | `X+` | 218 | -0.5786 | -0.7920 | -0.3843 | 0.631 | 11 | 19 | negative |
| `T2_lag1_minus_T2` | all | `T2_lag1` | `T2` | 218 | 0.0071 | -0.0129 | 0.0254 | 0.059 | 4 | 54 | inconclusive |
| `strongest_baseline_minus_T2` | all | `P` | `T2` | 218 | 0.4557 | 0.0157 | 0.8943 | 0.547 | 18 | 12 | positive |

## Missing Sonar Diagnostic

Observed oxygen hours audited: 2673. Missing sonar rate overall: 0.379. Day missing rate: 0.404 (629 of 1558). Night missing rate: 0.343 (383 of 1115). Fisher exact p value (night versus day): 0.0016.

Oxygen mean when sonar is present: 87.3819 (median 92.1763). Oxygen mean when sonar is missing: 95.5609 (median 102.3437). Mann Whitney U p value: 0.0000.

## Early Warning Evaluation

Declared low oxygen threshold: 61.4988 `pct_sat`. Contiguous episodes in evaluation split: 0. Scarcity flag (fewer than 5 episodes): True.

| Model | Raw recall | Pre onset recall | Raw false alerts/day | Mean lead (h) | Budget recall | Budget false alerts/day | Budget lead (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `S` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X+` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X+_lag1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T0` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T2` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T2_lag1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |

## Reproducibility and Embargo Check

Target boundary embargo passed: True. Violations found: 0.

Figure output: `reports/figures/test_week_forecast.png`.
