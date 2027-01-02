# Fishstral GIFAS Forecast Benchmark Report

## Plain language summary

We tested `16` forecasting models on the held out `GIFAS` sea cage test window to answer one core question: does adding sonar fish swimming depth reduce 1 hour oxygen forecast error? It did not show a reliable gain: adding depth shifted 1 hour error by only `+0.0184 pct_sat` (an inconclusive tie spanning zero), while switching tree models to predict oxygen changes rather than raw levels cut 1 hour error sharply. The honest catch is that the test split only holds `176` common paired origins after a long September outage, and `Timestral 28M` (`1.6519 pct_sat`) edged out simpler models by a narrow margin rather than a dramatic leap.

## Overview

This report summarizes strictly causal rolling origin forecasts across 16 models evaluated on the held out GIFAS test split. Oxygen measurements are reported in `pct_sat` (percent saturation).

Primary verdict (`T1` minus `T2` at horizon `1` hours): **inconclusive** (delta MAE `0.0184` `pct_sat`, 95 percent moving block bootstrap interval from `-0.0165` to `0.0679`).

## Chronological Split Boundaries

Splits use common UTC date cutoffs across cages and probes with strict target embargo so no dev target enters validation and no validation target enters test.

| Split | Start UTC | End UTC | Unique timestamps |
| --- | --- | --- | --- |
| dev | `2019-05-21T09:00:00Z` | `2019-08-09T20:00:00Z` | 1932 |
| val | `2019-08-09T21:00:00Z` | `2019-09-05T16:00:00Z` | 644 |
| test | `2019-09-05T17:00:00Z` | `2019-10-02T12:00:00Z` | 644 |

## Paired Sonar Test Metrics (All 16 Models)

All 16 models within each horizon share the exact same intersection of eligible origins where sonar is available. Because seasonal persistence (`S`) requires a prior 24 hour observation, the full intersection drops origins where `S` is missing, whereas direct pairwise bootstrap comparisons below use all shared origins available for each pair.

| Horizon (h) | Model | Origins | Missing | MAE (pct_sat) | RMSE (pct_sat) | Bias (pct_sat) | Cov 80 | Cov 90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `P` | 176 | 0 | 1.9466 | 2.4884 | 0.0028 | n/a | n/a |
| 1 | `S` | 176 | 24 | 3.5625 | 4.8637 | 0.4455 | n/a | n/a |
| 1 | `OLS` | 176 | 0 | 1.7139 | 2.2381 | 0.0589 | n/a | n/a |
| 1 | `X` | 176 | 0 | 2.8973 | 3.6427 | 2.6675 | n/a | n/a |
| 1 | `X+` | 176 | 0 | 3.3117 | 4.0138 | 3.2145 | n/a | n/a |
| 1 | `X+_lag1` | 176 | 0 | 3.4194 | 4.0900 | 3.3056 | n/a | n/a |
| 1 | `X_res` | 176 | 0 | 1.9147 | 2.4597 | 0.1583 | n/a | n/a |
| 1 | `X+_res` | 176 | 0 | 1.9490 | 2.5000 | 0.4307 | n/a | n/a |
| 1 | `AquaPatch` | 176 | 0 | 1.7652 | 2.2685 | -0.0817 | n/a | n/a |
| 1 | `T0` | 176 | 0 | 1.6951 | 2.1692 | 0.1802 | 0.756 | 0.864 |
| 1 | `T1` | 176 | 0 | 1.7041 | 2.1785 | 0.1636 | 0.739 | 0.869 |
| 1 | `T2` | 176 | 0 | 1.7028 | 2.1725 | 0.2105 | 0.744 | 0.881 |
| 1 | `T2_lag1` | 176 | 0 | 1.7109 | 2.1841 | 0.2093 | 0.739 | 0.875 |
| 1 | `T0_28M` | 176 | 0 | 1.6737 | 2.1044 | 0.0996 | 0.767 | 0.892 |
| 1 | `T1_28M` | 176 | 0 | 1.6673 | 2.1314 | 0.1191 | 0.750 | 0.869 |
| 1 | `T2_28M` | 176 | 0 | 1.6519 | 2.1127 | 0.1265 | 0.756 | 0.886 |
| 3 | `P` | 174 | 0 | 3.8593 | 4.8625 | -0.0340 | n/a | n/a |
| 3 | `S` | 174 | 24 | 3.4930 | 4.7904 | 0.4184 | n/a | n/a |
| 3 | `OLS` | 174 | 0 | 3.1114 | 3.9829 | 0.2002 | n/a | n/a |
| 3 | `X` | 174 | 0 | 6.6089 | 7.6638 | 6.2385 | n/a | n/a |
| 3 | `X+` | 174 | 0 | 8.7167 | 9.5436 | 8.4976 | n/a | n/a |
| 3 | `X+_lag1` | 174 | 0 | 9.1891 | 9.9673 | 8.8585 | n/a | n/a |
| 3 | `X_res` | 174 | 0 | 3.8589 | 4.8404 | 0.0969 | n/a | n/a |
| 3 | `X+_res` | 174 | 0 | 3.9378 | 4.8979 | 0.7828 | n/a | n/a |
| 3 | `AquaPatch` | 174 | 0 | 2.9585 | 3.7383 | -0.0307 | n/a | n/a |
| 3 | `T0` | 174 | 0 | 2.6006 | 3.4204 | 0.3406 | 0.736 | 0.891 |
| 3 | `T1` | 174 | 0 | 2.6189 | 3.4818 | 0.3601 | 0.770 | 0.874 |
| 3 | `T2` | 174 | 0 | 2.6105 | 3.4640 | 0.4143 | 0.759 | 0.879 |
| 3 | `T2_lag1` | 174 | 0 | 2.6166 | 3.4753 | 0.4116 | 0.759 | 0.879 |
| 3 | `T0_28M` | 174 | 0 | 2.5275 | 3.2680 | 0.1400 | 0.828 | 0.897 |
| 3 | `T1_28M` | 174 | 0 | 2.5723 | 3.3401 | 0.2686 | 0.799 | 0.920 |
| 3 | `T2_28M` | 174 | 0 | 2.5494 | 3.3298 | 0.2766 | 0.793 | 0.925 |
| 6 | `P` | 171 | 0 | 4.6408 | 5.9979 | -0.0046 | n/a | n/a |
| 6 | `S` | 171 | 24 | 3.4828 | 4.8108 | 0.4525 | n/a | n/a |
| 6 | `OLS` | 171 | 0 | 2.8265 | 3.6940 | 0.3270 | n/a | n/a |
| 6 | `X` | 171 | 0 | 4.8228 | 5.8246 | 4.5116 | n/a | n/a |
| 6 | `X+` | 171 | 0 | 5.4108 | 6.5743 | 5.2122 | n/a | n/a |
| 6 | `X+_lag1` | 171 | 0 | 5.4626 | 6.5647 | 5.2802 | n/a | n/a |
| 6 | `X_res` | 171 | 0 | 4.2662 | 5.5149 | 0.3890 | n/a | n/a |
| 6 | `X+_res` | 171 | 0 | 4.2668 | 5.5683 | 0.3425 | n/a | n/a |
| 6 | `AquaPatch` | 171 | 0 | 2.6954 | 3.6712 | -0.3169 | n/a | n/a |
| 6 | `T0` | 171 | 0 | 2.6525 | 3.5128 | 0.3065 | 0.836 | 0.924 |
| 6 | `T1` | 171 | 0 | 2.7257 | 3.5992 | 0.4134 | 0.860 | 0.936 |
| 6 | `T2` | 171 | 0 | 2.7151 | 3.5796 | 0.4886 | 0.830 | 0.942 |
| 6 | `T2_lag1` | 171 | 0 | 2.7208 | 3.5896 | 0.4833 | 0.830 | 0.942 |
| 6 | `T0_28M` | 171 | 0 | 2.6123 | 3.4262 | 0.1419 | 0.854 | 0.930 |
| 6 | `T1_28M` | 171 | 0 | 2.6403 | 3.4898 | 0.2654 | 0.842 | 0.947 |
| 6 | `T2_28M` | 171 | 0 | 2.6267 | 3.4615 | 0.3013 | 0.871 | 0.942 |
| 12 | `P` | 165 | 0 | 2.8387 | 3.6543 | 0.2565 | n/a | n/a |
| 12 | `S` | 165 | 24 | 3.6050 | 4.9664 | 0.4334 | n/a | n/a |
| 12 | `OLS` | 165 | 0 | 2.6332 | 3.4679 | 0.5367 | n/a | n/a |
| 12 | `X` | 165 | 0 | 3.8035 | 4.8922 | 3.5568 | n/a | n/a |
| 12 | `X+` | 165 | 0 | 2.8132 | 3.8173 | 1.6034 | n/a | n/a |
| 12 | `X+_lag1` | 165 | 0 | 3.3834 | 4.5166 | 2.9388 | n/a | n/a |
| 12 | `X_res` | 165 | 0 | 2.6763 | 3.4867 | 0.1471 | n/a | n/a |
| 12 | `X+_res` | 165 | 0 | 2.6711 | 3.4700 | 0.3289 | n/a | n/a |
| 12 | `AquaPatch` | 165 | 0 | 2.7100 | 3.5360 | 0.0297 | n/a | n/a |
| 12 | `T0` | 165 | 0 | 2.6225 | 3.5096 | 0.4514 | 0.848 | 0.933 |
| 12 | `T1` | 165 | 0 | 2.7721 | 3.6872 | 0.5299 | 0.873 | 0.921 |
| 12 | `T2` | 165 | 0 | 2.7247 | 3.6206 | 0.6149 | 0.879 | 0.921 |
| 12 | `T2_lag1` | 165 | 0 | 2.7367 | 3.6296 | 0.6219 | 0.885 | 0.927 |
| 12 | `T0_28M` | 165 | 0 | 2.7693 | 3.6948 | 0.1248 | 0.861 | 0.933 |
| 12 | `T1_28M` | 165 | 0 | 2.7528 | 3.7482 | 0.2436 | 0.903 | 0.933 |
| 12 | `T2_28M` | 165 | 0 | 2.6906 | 3.6919 | 0.3557 | 0.885 | 0.927 |
| 24 | `P` | 156 | 0 | 3.5643 | 4.9414 | 0.7694 | n/a | n/a |
| 24 | `S` | 156 | 19 | 3.5643 | 4.9414 | 0.7694 | n/a | n/a |
| 24 | `OLS` | 156 | 0 | 3.3225 | 4.6191 | 1.2827 | n/a | n/a |
| 24 | `X` | 156 | 0 | 5.4272 | 6.5886 | 5.3680 | n/a | n/a |
| 24 | `X+` | 156 | 0 | 5.4584 | 6.6247 | 5.3986 | n/a | n/a |
| 24 | `X+_lag1` | 156 | 0 | 5.4500 | 6.6175 | 5.3902 | n/a | n/a |
| 24 | `X_res` | 156 | 0 | 3.4807 | 4.7610 | 1.4655 | n/a | n/a |
| 24 | `X+_res` | 156 | 0 | 3.4635 | 4.7278 | 1.5627 | n/a | n/a |
| 24 | `AquaPatch` | 156 | 0 | 3.3199 | 4.6303 | 0.5389 | n/a | n/a |
| 24 | `T0` | 156 | 0 | 3.1455 | 4.2410 | 0.8130 | 0.859 | 0.942 |
| 24 | `T1` | 156 | 0 | 3.5448 | 4.7926 | 1.0466 | 0.853 | 0.974 |
| 24 | `T2` | 156 | 0 | 3.3897 | 4.5021 | 1.0978 | 0.853 | 0.942 |
| 24 | `T2_lag1` | 156 | 0 | 3.3907 | 4.4903 | 1.0977 | 0.846 | 0.936 |
| 24 | `T0_28M` | 156 | 0 | 3.3909 | 4.7401 | 0.4290 | 0.859 | 0.936 |
| 24 | `T1_28M` | 156 | 0 | 3.4869 | 4.8759 | 0.5090 | 0.872 | 0.955 |
| 24 | `T2_28M` | 156 | 0 | 3.4698 | 4.7509 | 0.6501 | 0.865 | 0.936 |

## Sensor Only Evaluation Across All Observed Hours

Sensor only models are evaluated separately across every observed oxygen hour without dropping hours that lack sonar.

| Horizon (h) | Model | Origins | Missing | MAE (pct_sat) | RMSE (pct_sat) | Bias (pct_sat) | Cov 80 | Cov 90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `P` | 185 | 0 | 1.9040 | 2.4486 | -0.0010 | n/a | n/a |
| 1 | `S` | 185 | 24 | 3.5184 | 4.8102 | 0.3979 | n/a | n/a |
| 1 | `OLS` | 185 | 0 | 1.6830 | 2.2037 | 0.0554 | n/a | n/a |
| 1 | `X` | 185 | 0 | 2.8832 | 3.6159 | 2.6646 | n/a | n/a |
| 1 | `X_res` | 185 | 0 | 1.8750 | 2.4204 | 0.1589 | n/a | n/a |
| 1 | `AquaPatch` | 185 | 0 | 1.7323 | 2.2421 | -0.1103 | n/a | n/a |
| 1 | `T0` | 185 | 0 | 1.6631 | 2.1361 | 0.1404 | 0.757 | 0.870 |
| 1 | `T1` | 185 | 0 | 1.6716 | 2.1475 | 0.1245 | 0.741 | 0.870 |
| 1 | `T0_28M` | 185 | 0 | 1.6488 | 2.0779 | 0.0570 | 0.773 | 0.892 |
| 1 | `T1_28M` | 185 | 0 | 1.6329 | 2.0978 | 0.0888 | 0.757 | 0.870 |
| 3 | `P` | 183 | 0 | 3.8356 | 4.8158 | 0.0329 | n/a | n/a |
| 3 | `S` | 183 | 24 | 3.5447 | 4.8350 | 0.3901 | n/a | n/a |
| 3 | `OLS` | 183 | 0 | 3.1063 | 3.9521 | 0.2285 | n/a | n/a |
| 3 | `X` | 183 | 0 | 6.6726 | 7.6990 | 6.3204 | n/a | n/a |
| 3 | `X_res` | 183 | 0 | 3.8385 | 4.7987 | 0.1685 | n/a | n/a |
| 3 | `AquaPatch` | 183 | 0 | 2.9418 | 3.7042 | -0.0576 | n/a | n/a |
| 3 | `T0` | 183 | 0 | 2.6270 | 3.4192 | 0.2780 | 0.727 | 0.885 |
| 3 | `T1` | 183 | 0 | 2.6367 | 3.4688 | 0.3017 | 0.765 | 0.869 |
| 3 | `T0_28M` | 183 | 0 | 2.5790 | 3.2916 | 0.0547 | 0.820 | 0.891 |
| 3 | `T1_28M` | 183 | 0 | 2.5942 | 3.3318 | 0.2113 | 0.792 | 0.918 |
| 6 | `P` | 180 | 0 | 4.5999 | 5.9290 | 0.1142 | n/a | n/a |
| 6 | `S` | 180 | 24 | 3.5457 | 4.8524 | 0.4547 | n/a | n/a |
| 6 | `OLS` | 180 | 0 | 2.7978 | 3.6467 | 0.3423 | n/a | n/a |
| 6 | `X` | 180 | 0 | 4.9031 | 5.8871 | 4.6075 | n/a | n/a |
| 6 | `X_res` | 180 | 0 | 4.2078 | 5.4373 | 0.4992 | n/a | n/a |
| 6 | `AquaPatch` | 180 | 0 | 2.6887 | 3.6309 | -0.3434 | n/a | n/a |
| 6 | `T0` | 180 | 0 | 2.6069 | 3.4598 | 0.2793 | 0.839 | 0.928 |
| 6 | `T1` | 180 | 0 | 2.6797 | 3.5437 | 0.3861 | 0.867 | 0.939 |
| 6 | `T0_28M` | 180 | 0 | 2.5724 | 3.3802 | 0.1178 | 0.856 | 0.933 |
| 6 | `T1_28M` | 180 | 0 | 2.5946 | 3.4375 | 0.2510 | 0.850 | 0.950 |
| 12 | `P` | 174 | 0 | 2.8995 | 3.7229 | 0.2474 | n/a | n/a |
| 12 | `S` | 174 | 24 | 3.5837 | 4.8995 | 0.4404 | n/a | n/a |
| 12 | `OLS` | 174 | 0 | 2.6735 | 3.5054 | 0.5077 | n/a | n/a |
| 12 | `X` | 174 | 0 | 3.8061 | 4.8863 | 3.5360 | n/a | n/a |
| 12 | `X_res` | 174 | 0 | 2.7399 | 3.5587 | 0.1211 | n/a | n/a |
| 12 | `AquaPatch` | 174 | 0 | 2.7711 | 3.6009 | 0.0101 | n/a | n/a |
| 12 | `T0` | 174 | 0 | 2.6855 | 3.5736 | 0.4098 | 0.839 | 0.925 |
| 12 | `T1` | 174 | 0 | 2.8295 | 3.7390 | 0.4703 | 0.856 | 0.914 |
| 12 | `T0_28M` | 174 | 0 | 2.8506 | 3.7927 | 0.1024 | 0.845 | 0.931 |
| 12 | `T1_28M` | 174 | 0 | 2.8293 | 3.8276 | 0.2161 | 0.885 | 0.931 |
| 24 | `P` | 162 | 0 | 3.5698 | 4.9197 | 0.7104 | n/a | n/a |
| 24 | `S` | 162 | 24 | 3.5698 | 4.9197 | 0.7104 | n/a | n/a |
| 24 | `OLS` | 162 | 0 | 3.3093 | 4.5778 | 1.2231 | n/a | n/a |
| 24 | `X` | 162 | 0 | 5.3903 | 6.5315 | 5.3333 | n/a | n/a |
| 24 | `X_res` | 162 | 0 | 3.4768 | 4.7291 | 1.3960 | n/a | n/a |
| 24 | `AquaPatch` | 162 | 0 | 3.3154 | 4.6016 | 0.4782 | n/a | n/a |
| 24 | `T0` | 162 | 0 | 3.1319 | 4.2146 | 0.7328 | 0.858 | 0.944 |
| 24 | `T1` | 162 | 0 | 3.5233 | 4.7538 | 0.9541 | 0.852 | 0.975 |
| 24 | `T0_28M` | 162 | 0 | 3.3903 | 4.7275 | 0.3323 | 0.858 | 0.932 |
| 24 | `T1_28M` | 162 | 0 | 3.4774 | 4.8481 | 0.4153 | 0.870 | 0.957 |

## Key Pairwise Decision Comparisons (Moving Block Bootstrap)

All intervals use 2,000 moving block bootstrap resamples (seed 42) with autocorrelation selected block length. Positive delta MAE means Model B achieves lower error than Model A.

| Comparison | Horizon | Model A | Model B | Origins | Delta MAE (pct_sat) | 95% CI low | 95% CI high | Lag 1 AC | Block len | Indep blocks | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `T1_minus_T2` | 1 | `T1` | `T2` | 200 | 0.0184 | -0.0165 | 0.0679 | 0.380 | 4 | 50 | inconclusive |
| `T1_28M_minus_T2_28M` | 1 | `T1_28M` | `T2_28M` | 200 | 0.0169 | -0.0036 | 0.0355 | 0.008 | 4 | 50 | inconclusive |
| `X_minus_Xplus` | 1 | `X` | `X+` | 200 | -0.3741 | -0.4829 | -0.2700 | 0.154 | 4 | 50 | negative |
| `T2_lag1_minus_T2` | 1 | `T2_lag1` | `T2` | 200 | 0.0058 | -0.0025 | 0.0145 | 0.018 | 4 | 50 | inconclusive |
| `X_minus_X_res` | 1 | `X` | `X_res` | 200 | 1.1157 | 0.7872 | 1.4230 | 0.160 | 4 | 50 | positive |
| `Xplus_minus_Xplus_res` | 1 | `X+` | `X+_res` | 200 | 1.4497 | 1.1135 | 1.7646 | 0.201 | 4 | 50 | positive |
| `T0_minus_T0_28M` | 1 | `T0` | `T0_28M` | 200 | 0.0536 | -0.0185 | 0.1296 | -0.159 | 4 | 50 | inconclusive |
| `T1_minus_T1_28M` | 1 | `T1` | `T1_28M` | 200 | 0.0554 | -0.0123 | 0.1301 | -0.172 | 4 | 50 | inconclusive |
| `T2_minus_T2_28M` | 1 | `T2` | `T2_28M` | 200 | 0.0539 | -0.0071 | 0.1165 | -0.263 | 4 | 50 | inconclusive |
| `strongest_baseline_minus_best_timestral` | 1 | `OLS` | `T2_28M` | 200 | 0.0234 | -0.0735 | 0.1002 | -0.091 | 4 | 50 | inconclusive |
| `strongest_baseline_minus_T2` | 1 | `OLS` | `T2` | 200 | -0.0306 | -0.1473 | 0.0685 | -0.115 | 4 | 50 | inconclusive |
| `T1_minus_T2` | 3 | `T1` | `T2` | 198 | 0.0589 | -0.0108 | 0.1397 | 0.482 | 5 | 39 | inconclusive |
| `T1_28M_minus_T2_28M` | 3 | `T1_28M` | `T2_28M` | 198 | 0.0334 | -0.0132 | 0.0792 | 0.195 | 4 | 49 | inconclusive |
| `X_minus_Xplus` | 3 | `X` | `X+` | 198 | -1.9211 | -2.3473 | -1.5297 | 0.616 | 7 | 28 | negative |
| `T2_lag1_minus_T2` | 3 | `T2_lag1` | `T2` | 198 | 0.0066 | -0.0073 | 0.0193 | 0.055 | 4 | 49 | inconclusive |
| `X_minus_X_res` | 3 | `X` | `X_res` | 198 | 2.7586 | 1.9579 | 3.4720 | 0.478 | 4 | 49 | positive |
| `Xplus_minus_Xplus_res` | 3 | `X+` | `X+_res` | 198 | 4.6274 | 3.8917 | 5.2508 | 0.443 | 4 | 49 | positive |
| `T0_minus_T0_28M` | 3 | `T0` | `T0_28M` | 198 | 0.1047 | -0.0410 | 0.2604 | 0.227 | 4 | 49 | inconclusive |
| `T1_minus_T1_28M` | 3 | `T1` | `T1_28M` | 198 | 0.1053 | -0.0287 | 0.2427 | 0.286 | 4 | 49 | inconclusive |
| `T2_minus_T2_28M` | 3 | `T2` | `T2_28M` | 198 | 0.0798 | -0.0431 | 0.2085 | 0.168 | 4 | 49 | inconclusive |
| `strongest_baseline_minus_best_timestral` | 3 | `AquaPatch` | `T0_28M` | 198 | 0.2931 | 0.0140 | 0.5712 | 0.355 | 4 | 49 | positive |
| `strongest_baseline_minus_T2` | 3 | `AquaPatch` | `T2` | 198 | 0.1863 | -0.1046 | 0.4622 | 0.380 | 5 | 39 | inconclusive |
| `T1_minus_T2` | 6 | `T1` | `T2` | 195 | 0.0957 | -0.0083 | 0.2524 | 0.563 | 12 | 16 | inconclusive |
| `T1_28M_minus_T2_28M` | 6 | `T1_28M` | `T2_28M` | 195 | -0.0002 | -0.0566 | 0.0528 | -0.023 | 4 | 48 | inconclusive |
| `X_minus_Xplus` | 6 | `X` | `X+` | 195 | -0.7849 | -1.2639 | -0.4331 | 0.600 | 9 | 21 | negative |
| `T2_lag1_minus_T2` | 6 | `T2_lag1` | `T2` | 195 | 0.0037 | -0.0161 | 0.0217 | 0.065 | 4 | 48 | inconclusive |
| `X_minus_X_res` | 6 | `X` | `X_res` | 195 | 0.4917 | -0.3788 | 1.1648 | 0.571 | 6 | 32 | inconclusive |
| `Xplus_minus_Xplus_res` | 6 | `X+` | `X+_res` | 195 | 1.4343 | 0.5302 | 2.2469 | 0.535 | 6 | 32 | positive |
| `T0_minus_T0_28M` | 6 | `T0` | `T0_28M` | 195 | 0.0240 | -0.1701 | 0.1979 | -0.051 | 4 | 48 | inconclusive |
| `T1_minus_T1_28M` | 6 | `T1` | `T1_28M` | 195 | 0.1646 | 0.0241 | 0.3240 | 0.137 | 4 | 48 | positive |
| `T2_minus_T2_28M` | 6 | `T2` | `T2_28M` | 195 | 0.0687 | -0.0629 | 0.2028 | 0.136 | 4 | 48 | inconclusive |
| `strongest_baseline_minus_best_timestral` | 6 | `AquaPatch` | `T0_28M` | 195 | 0.0540 | -0.2216 | 0.3263 | 0.307 | 4 | 48 | inconclusive |
| `strongest_baseline_minus_T2` | 6 | `AquaPatch` | `T2` | 195 | -0.0544 | -0.3611 | 0.2376 | 0.334 | 4 | 48 | inconclusive |
| `T1_minus_T2` | 12 | `T1` | `T2` | 189 | 0.0990 | -0.0036 | 0.2353 | 0.353 | 6 | 31 | inconclusive |
| `T1_28M_minus_T2_28M` | 12 | `T1_28M` | `T2_28M` | 189 | 0.0614 | -0.0414 | 0.1567 | 0.567 | 5 | 37 | inconclusive |
| `X_minus_Xplus` | 12 | `X` | `X+` | 189 | 0.5689 | -0.2162 | 1.3542 | 0.703 | 19 | 9 | inconclusive |
| `T2_lag1_minus_T2` | 12 | `T2_lag1` | `T2` | 189 | 0.0004 | -0.0288 | 0.0283 | 0.177 | 4 | 47 | inconclusive |
| `X_minus_X_res` | 12 | `X` | `X_res` | 189 | 1.1074 | 0.5425 | 1.7961 | 0.503 | 5 | 37 | positive |
| `Xplus_minus_Xplus_res` | 12 | `X+` | `X+_res` | 189 | 0.5813 | -0.1347 | 1.3298 | 0.526 | 8 | 23 | inconclusive |
| `T0_minus_T0_28M` | 12 | `T0` | `T0_28M` | 189 | -0.1384 | -0.3143 | 0.0218 | 0.274 | 4 | 47 | inconclusive |
| `T1_minus_T1_28M` | 12 | `T1` | `T1_28M` | 189 | 0.0601 | -0.0715 | 0.1939 | 0.272 | 4 | 47 | inconclusive |
| `T2_minus_T2_28M` | 12 | `T2` | `T2_28M` | 189 | 0.0225 | -0.0994 | 0.1353 | 0.118 | 4 | 47 | inconclusive |
| `strongest_baseline_minus_best_timestral` | 12 | `OLS` | `T0` | 189 | -0.0884 | -0.2952 | 0.1191 | 0.377 | 5 | 37 | inconclusive |
| `strongest_baseline_minus_T2` | 12 | `OLS` | `T2` | 189 | -0.2004 | -0.4320 | 0.0272 | 0.345 | 5 | 37 | inconclusive |
| `T1_minus_T2` | 24 | `T1` | `T2` | 175 | 0.1495 | 0.0556 | 0.2698 | -0.014 | 4 | 43 | positive |
| `T1_28M_minus_T2_28M` | 24 | `T1_28M` | `T2_28M` | 175 | 0.0139 | -0.0595 | 0.0907 | -0.106 | 4 | 43 | inconclusive |
| `X_minus_Xplus` | 24 | `X` | `X+` | 175 | -0.0275 | -0.0476 | -0.0115 | 0.271 | 4 | 43 | negative |
| `T2_lag1_minus_T2` | 24 | `T2_lag1` | `T2` | 175 | 0.0051 | -0.0189 | 0.0274 | -0.114 | 4 | 43 | inconclusive |
| `X_minus_X_res` | 24 | `X` | `X_res` | 175 | 1.5309 | 0.4230 | 2.4172 | 0.635 | 8 | 21 | positive |
| `Xplus_minus_Xplus_res` | 24 | `X+` | `X+_res` | 175 | 1.5042 | 0.3289 | 2.4151 | 0.653 | 8 | 21 | positive |
| `T0_minus_T0_28M` | 24 | `T0` | `T0_28M` | 175 | -0.2013 | -0.5311 | 0.0503 | 0.451 | 6 | 29 | inconclusive |
| `T1_minus_T1_28M` | 24 | `T1` | `T1_28M` | 175 | 0.0915 | -0.1592 | 0.3123 | 0.545 | 7 | 25 | inconclusive |
| `T2_minus_T2_28M` | 24 | `T2` | `T2_28M` | 175 | -0.0441 | -0.3771 | 0.1804 | 0.588 | 10 | 17 | inconclusive |
| `strongest_baseline_minus_best_timestral` | 24 | `AquaPatch` | `T0` | 175 | 0.0835 | -0.2166 | 0.4643 | 0.539 | 5 | 35 | inconclusive |
| `strongest_baseline_minus_T2` | 24 | `AquaPatch` | `T2` | 175 | -0.1618 | -0.5127 | 0.2599 | 0.569 | 6 | 29 | inconclusive |
| `T1_minus_T2` | all | `T1` | `T2` | 218 | 0.0811 | 0.0155 | 0.1694 | 0.431 | 6 | 36 | positive |
| `T1_28M_minus_T2_28M` | all | `T1_28M` | `T2_28M` | 218 | 0.0270 | -0.0256 | 0.0769 | 0.426 | 5 | 43 | inconclusive |
| `X_minus_Xplus` | all | `X` | `X+` | 218 | -0.5786 | -0.7920 | -0.3843 | 0.631 | 11 | 19 | negative |
| `T2_lag1_minus_T2` | all | `T2_lag1` | `T2` | 218 | 0.0071 | -0.0129 | 0.0254 | 0.059 | 4 | 54 | inconclusive |
| `X_minus_X_res` | all | `X` | `X_res` | 218 | 1.2145 | 0.3021 | 1.8809 | 0.608 | 19 | 11 | positive |
| `Xplus_minus_Xplus_res` | all | `X+` | `X+_res` | 218 | 1.7776 | 0.9301 | 2.3351 | 0.611 | 12 | 18 | positive |
| `T0_minus_T0_28M` | all | `T0` | `T0_28M` | 218 | -0.0243 | -0.1122 | 0.0719 | 0.007 | 4 | 54 | inconclusive |
| `T1_minus_T1_28M` | all | `T1` | `T1_28M` | 218 | 0.1001 | 0.0236 | 0.1901 | 0.238 | 4 | 54 | positive |
| `T2_minus_T2_28M` | all | `T2` | `T2_28M` | 218 | 0.0461 | -0.0249 | 0.1220 | 0.090 | 4 | 54 | inconclusive |
| `strongest_baseline_minus_best_timestral` | all | `AquaPatch` | `T0` | 218 | 0.0170 | -0.1509 | 0.1841 | 0.313 | 7 | 31 | inconclusive |
| `strongest_baseline_minus_T2` | all | `AquaPatch` | `T2` | 218 | -0.0694 | -0.2725 | 0.1214 | 0.471 | 8 | 27 | inconclusive |

## Key Takeaways from Expanded Model Suite

1. **Residual target XGBoost fix (`X` minus `X_res` at 1h)**: delta MAE `1.1157` `pct_sat` (CI `0.7872` to `1.4230`, verdict `positive`).
2. **Residual target with behavior (`X+` minus `X+_res` at 1h)**: delta MAE `1.4497` `pct_sat` (CI `1.1135` to `1.7646`, verdict `positive`).
3. **Timestral 28M versus 5M at 1h**: `T0` minus `T0_28M` delta MAE `0.0536` `pct_sat` (`inconclusive`); `T1` minus `T1_28M` delta MAE `0.0554` `pct_sat` (`inconclusive`).
4. **Behavior signal with Timestral 28M (`T1_28M` minus `T2_28M` at 1h)**: delta MAE `0.0169` `pct_sat` (CI `-0.0036` to `0.0355`, verdict `inconclusive`).
5. **Strongest baseline versus best Timestral**: at 1h (`OLS` vs `T2_28M`), delta MAE `0.0234` `pct_sat` (`inconclusive`); at 6h (`AquaPatch` vs `T0_28M`), delta MAE `0.0540` `pct_sat` (`inconclusive`).

## Missing Sonar Diagnostic

Observed oxygen hours audited: 2673. Missing sonar rate overall: 0.379. Day missing rate: 0.404 (629 of 1558). Night missing rate: 0.343 (383 of 1115). Fisher exact p value (night versus day): 0.0016.

Oxygen mean when sonar is present: 87.3819 (median 92.1763). Oxygen mean when sonar is missing: 95.5609 (median 102.3437). Mann Whitney U p value: 0.0000.

## Early Warning Evaluation

Declared low oxygen threshold: 61.4988 `pct_sat` (10th percentile of dev and val only). Contiguous episodes in evaluation split: 0. Scarcity flag (fewer than 5 episodes): True.

| Model | Raw recall | Pre onset recall | Raw false alerts/day | Mean lead (h) | Budget recall | Budget false alerts/day | Budget lead (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `S` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `OLS` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X+` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X+_lag1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X_res` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `X+_res` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `AquaPatch` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T0` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T2` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T2_lag1` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T0_28M` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T1_28M` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |
| `T2_28M` | n/a | n/a | 0.000 | n/a | n/a | 0.933 | n/a |

## Reproducibility and Embargo Check

Target boundary embargo passed: True. Violations found: 0.

Figure output: `reports/figures/test_week_forecast.png`.
