# Fishstral Track 1 High Frequency Forecasting Benchmark and Offline Aeration Replay

## Plain language summary

We tested ten forecasting models on both the `Preore` 20 minute trout raceway and the Oman 5 minute tilapia pond, plus an offline historical replay of early oxygen valve starts. On `Preore`, `Timestral 28M` with inlet water readings won every horizon from 20 to 180 minutes (`0.1918` to `0.4871 mg/L` MAE), while `Timestral 5M` nearly tied it in half the CPU time. On the noisy Oman analog probe, every smooth model clustered around `0.44` to `0.51 mg/L` while naive persistence jumped to `0.7451 mg/L` at 30 minutes, and every model still gave `0.0%` advance warning on abrupt `Preore` crashes below `7.0 mg/L`.

## Executive Summary

This report evaluates ten strictly causal dissolved oxygen forecasting models on two real, open access high frequency aquaculture sensor streams: the Preore Campaign 3 freshwater trout raceway (20 minute cadence, 4,954 observed ticks, industrial optical probe) and the Oman low cost IoT Nile tilapia pond segment S3 (5 minute cadence, 515 observed windows, analog galvanic probe). It also documents an **offline historical proactive aeration trigger replay** (`is_offline_replay: true`) conducted strictly on recorded Preore 20 minute test data.

1. **Preore 20 minute raceway (`PREORE_20M`):** Zero shot `Timestral 28M T1` (with `temperature_c`, `inlet_oxygen_value`, `inlet_temperature_c`, `ph`, `nh4_mg_l`, and known calendar covariates; `NO3` strictly excluded) achieves the lowest MAE at every horizon from 20 minutes to 180 minutes (`0.1918` to `0.4871` mg/L; overall `0.3472` mg/L). Moving block bootstrap 95 percent confidence intervals (2,000 resamples, seed 42) strictly exclude zero in favor of `T1_28M` against Persistence (`P`), `OLS`, `X_res`, `AquaPatch`, and univariate `T0_28M` at **every individual horizon** (20, 40, 60, 120, and 180 minutes).
2. **Value of covariates at 20 minute resolution:** Adding inlet oxygen, temperature, pH, ammonium, and calendar features improves `Timestral 28M` at every horizon (`+0.0053` mg/L at 20 minutes, `+0.0108` at 40 minutes, `+0.0240` at 60 minutes, `+0.0467` at 120 minutes, `+0.0608` at 180 minutes; all 95 percent intervals strictly positive). Residual target learning dramatically outperforms direct level XGBoost (`X` minus `X_res` is `+0.1604` mg/L overall, CI `[+0.0429, +0.2885]`).
3. **Oman low cost IoT 5 minute pond (`OMAN_IOT_5M`):** Measurement noise dominates (step difference robust MAD sigma `0.583` mg/L, roughly 4.9 times Preore). Naive persistence (`P`) degrades sharply to `0.7451` mg/L at 30 minutes because it extrapolates high frequency sensor noise. Every smooth or mean reverting model clusters tightly between `0.44` and `0.51` mg/L, with `OLS` (`0.4833` overall) and `T1_28M` (`0.4902` overall) statistically tied (delta `-0.0070`, CI `[-0.0310, +0.0244]`). Covariates (`temperature_c`, `ph`) show no measurable gain on this noisy 42.9 hour stream.
4. **Early warning and offline aeration trigger replay (`is_offline_replay: true`):** At `dev_val_p10` (`9.63` mg/L, 26 test episodes), reactive probing preempts `0` of `26` episodes (`0.0%`). Proactive triggering using `T1_28M` median (20 to 60 minute lookahead, 20 minute valve ramp assumption) preempts `10` of `26` (`38.5%`, mean lead `42.0` minutes, `160` minutes exposure avoided, `+0.22` hours per day duty overhead, `0.29` false alerts per day). Using `T1_28M` lower quantile `q10` lifts preemption to `26` of `26` (`100.0%`, mean lead `83.1` minutes, `500` minutes avoided) and `17` of `18` (`94.4%`, mean lead `105.9` minutes, `280` minutes avoided) at `8.5` mg/L, but increases valve duty overhead to `+3.95` and `+2.71` hours per day and false alerts to `7.77` and `5.59` per day. Acute drops below `7.0` mg/L (`6` episodes on test) show `0.0%` pre onset recall for every median model across every horizon, reflecting unlogged daytime operational shocks.

## Experimental Protocol and Reproducibility

All benchmarks executed deterministically on CPU with `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `context_window=288`, `batch_size=16`, and seed `42`:

| Setting | Preore 20 Minute (`PREORE_20M`) | Oman IoT 5 Minute (`OMAN_IOT_5M`) |
| --- | --- | --- |
| Source table | `data/preore_20min.parquet` | `data/iot_5min.parquet` |
| Config file | `configs/preore_20min.yaml` | `configs/iot_5min.yaml` |
| Oxygen unit | `mg/L` | `mg/L` |
| Cadence | `20` minutes (`1/3` hour) | `5` minutes (`1/12` hour) |
| Total observed rows | `4,954` (`100.0%`) | `515` (`100.0%`) |
| Dev split (60%) | `2,972` rows (`2020-07-01T15:20:00Z` to `2020-08-11T21:40:00Z`) | `309` rows (`2026-03-28T08:55:00Z` to `2026-03-29T10:35:00Z`) |
| Val split (20%) | `991` rows (`2020-08-11T22:00:00Z` to `2020-08-25T16:00:00Z`) | `103` rows (`2026-03-29T10:40:00Z` to `2026-03-29T19:10:00Z`) |
| Test split (20%) | `991` rows (`2020-08-25T16:20:00Z` to `2020-09-08T10:20:00Z`) | `103` rows (`2026-03-29T19:15:00Z` to `2026-03-30T03:45:00Z`) |
| Forecast horizons (steps) | `[1, 2, 3, 6, 9]` | `[1, 3, 6, 12]` |
| Forecast horizons (minutes) | `[20, 40, 60, 120, 180]` | `[5, 15, 30, 60]` |
| Active sensor covariates | `temperature_c`, `inlet_oxygen_value`, `inlet_temperature_c`, `ph`, `nh4_mg_l` | `temperature_c`, `ph` |
| Excluded covariates | `NO3` (extreme drift up to `3,994.88` mg/L) | operational flags (identically zero) |
| Timestral 5M revision | `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f` | `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f` |
| Timestral 28M revision | `49b26409ac87b5935539a5d8ffe7f397b720db47` | `49b26409ac87b5935539a5d8ffe7f397b720db47` |
| End to end CPU runtime | `200.97` s (`3m 21s`, all 991 origins) | `9.65` s (all 103 origins) |

Per model CPU runtimes on Preore 20 minute (`991` origins, `4,955` rows each): `OLS` fit `0.01` s, `X` fit `0.86` s, `X_res` fit `0.35` s, `AquaPatch` fit `51.53` s (`14,063` parameters, best epoch `8`, best validation loss `0.0367`), `T0` inference `5.14` s, `T1` `37.49` s, `T0_28M` `11.13` s, and `T1_28M` `78.19` s. On Oman IoT 5 minute (`103` origins, `412` rows each): `AquaPatch` fit `1.70` s (`13,772` parameters, best epoch `3`, best validation loss `0.3469`), `T0` `0.29` s, `T1` `1.04` s, `T0_28M` `0.50` s, and `T1_28M` `2.55` s.

Note on independence: `data/preore_20min.parquet` is the higher resolution source behind the Campaign 3 portion of hourly `data/preore.parquet`, not an independent site. Neither dataset is synthetic, reconstructed, or paired with underwater video streams.

## Preore 20 Minute Trout Raceway Results

![Preore 20 minute trout raceway forecasting benchmark](figures/preore_20min_forecast.png)

### Common Origin Test Accuracy (`mg/L`)

Every model produced zero missing predictions across all eligible common origins: `990` at 20 minutes, `989` at 40 minutes, `988` at 60 minutes, `985` at 120 minutes, and `982` at 180 minutes.

| Model | 20 min MAE | 40 min MAE | 60 min MAE | 120 min MAE | 180 min MAE | 20 min RMSE | 60 min RMSE | 180 min RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P` | 0.2124 | 0.3433 | 0.4257 | 0.5535 | 0.6876 | 0.4383 | 0.7937 | 1.0270 |
| `S` | 0.8003 | 0.8006 | 0.8010 | 0.8023 | 0.8038 | 1.0639 | 1.0648 | 1.0677 |
| `OLS` | 0.2212 | 0.3800 | 0.4811 | 0.6612 | 0.8310 | 0.4204 | 0.7902 | 1.1211 |
| `X` | 0.2859 | 0.4839 | 0.5638 | 0.7315 | 0.8385 | 0.5157 | 0.8426 | 1.1205 |
| `X_res` | 0.2081 | 0.3235 | 0.3945 | 0.5337 | 0.6469 | 0.4204 | 0.7077 | 0.9338 |
| `AquaPatch` | 0.2160 | 0.3430 | 0.4064 | 0.4926 | 0.5793 | 0.4200 | 0.7111 | 0.8784 |
| `T0` | 0.2000 | 0.3129 | 0.3723 | 0.4740 | 0.5552 | 0.3957 | 0.6647 | 0.8157 |
| `T1` | 0.1957 | 0.2974 | 0.3476 | 0.4142 | 0.4880 | 0.3878 | 0.6319 | 0.7409 |
| `T0_28M` | 0.1971 | 0.3067 | 0.3645 | 0.4597 | 0.5479 | 0.3935 | 0.6608 | 0.8177 |
| `T1_28M` | **0.1918** | **0.2958** | **0.3405** | **0.4130** | **0.4871** | **0.3802** | **0.6180** | 0.7549 |

Probabilistic calibration for `T1_28M` stays close to nominal across horizons: empirical 80 percent / 90 percent coverage is `77.1% / 89.1%` (20 minutes), `81.2% / 90.4%` (40 minutes), `80.5% / 90.8%` (60 minutes), `82.4% / 92.7%` (120 minutes), and `82.1% / 92.1%` (180 minutes).

### Paired Moving Block Bootstrap 95 Percent Confidence Intervals

Convention: `delta = MAE(A) minus MAE(B)`. Positive values favor model `B`.

| Horizon | Comparison | MAE A | MAE B | Delta MAE | 95% CI | Block Len | Indep Blocks | Verdict |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 20 min | `P` minus `T1_28M` | 0.2124 | 0.1918 | +0.0206 | `[+0.0097, +0.0329]` | 4 | 247 | positive |
| 20 min | `OLS` minus `T1_28M` | 0.2212 | 0.1918 | +0.0294 | `[+0.0211, +0.0393]` | 4 | 247 | positive |
| 20 min | `X_res` minus `T1_28M` | 0.2081 | 0.1918 | +0.0163 | `[+0.0071, +0.0264]` | 4 | 247 | positive |
| 20 min | `AquaPatch` minus `T1_28M` | 0.2160 | 0.1918 | +0.0242 | `[+0.0147, +0.0356]` | 4 | 247 | positive |
| 20 min | `T0` minus `T1` | 0.2000 | 0.1957 | +0.0043 | `[-0.0001, +0.0097]` | 4 | 247 | inconclusive |
| 20 min | `T0_28M` minus `T1_28M` | 0.1971 | 0.1918 | +0.0053 | `[+0.0015, +0.0097]` | 4 | 247 | positive |
| 20 min | `X` minus `X_res` | 0.2859 | 0.2081 | +0.0777 | `[+0.0503, +0.1043]` | 6 | 165 | positive |
| 60 min | `P` minus `T1_28M` | 0.4257 | 0.3405 | +0.0851 | `[+0.0534, +0.1183]` | 5 | 197 | positive |
| 60 min | `OLS` minus `T1_28M` | 0.4811 | 0.3405 | +0.1405 | `[+0.1071, +0.1735]` | 9 | 109 | positive |
| 60 min | `X_res` minus `T1_28M` | 0.3945 | 0.3405 | +0.0539 | `[+0.0307, +0.0773]` | 5 | 197 | positive |
| 60 min | `AquaPatch` minus `T1_28M` | 0.4064 | 0.3405 | +0.0659 | `[+0.0340, +0.0928]` | 9 | 109 | positive |
| 60 min | `T0` minus `T1` | 0.3723 | 0.3476 | +0.0246 | `[+0.0137, +0.0371]` | 5 | 197 | positive |
| 60 min | `T0_28M` minus `T1_28M` | 0.3645 | 0.3405 | +0.0240 | `[+0.0130, +0.0358]` | 4 | 247 | positive |
| 180 min | `P` minus `T1_28M` | 0.6876 | 0.4871 | +0.2005 | `[+0.1335, +0.2730]` | 13 | 75 | positive |
| 180 min | `AquaPatch` minus `T1_28M` | 0.5793 | 0.4871 | +0.0922 | `[+0.0447, +0.1388]` | 10 | 98 | positive |
| 180 min | `T0_28M` minus `T1_28M` | 0.5479 | 0.4871 | +0.0608 | `[+0.0311, +0.0887]` | 10 | 98 | positive |
| All | `P` minus `T1_28M` | 0.4468 | 0.3472 | +0.0996 | `[+0.0664, +0.1306]` | 8 | 123 | positive |
| All | `OLS` minus `T1_28M` | 0.5162 | 0.3472 | +0.1690 | `[+0.1309, +0.2089]` | 16 | 61 | positive |
| All | `X_res` minus `T1_28M` | 0.4232 | 0.3472 | +0.0759 | `[+0.0518, +0.1006]` | 8 | 123 | positive |
| All | `AquaPatch` minus `T1_28M` | 0.4095 | 0.3472 | +0.0623 | `[+0.0352, +0.0887]` | 13 | 76 | positive |
| All | `T0` minus `T1` | 0.3839 | 0.3501 | +0.0338 | `[+0.0215, +0.0487]` | 11 | 90 | positive |
| All | `T0_28M` minus `T1_28M` | 0.3764 | 0.3472 | +0.0292 | `[+0.0171, +0.0416]` | 9 | 110 | positive |
| All | `X` minus `X_res` | 0.5836 | 0.4232 | +0.1604 | `[+0.0429, +0.2885]` | 76 | 13 | positive |
| All | `T1` minus `T1_28M` | 0.3501 | 0.3472 | +0.0029 | `[-0.0048, +0.0108]` | 6 | 165 | inconclusive |

Scaling from `Timestral 5M` to `Timestral 28M` yields a tiny, statistically inconclusive improvement (`+0.0029` mg/L overall, CI `[-0.0048, +0.0108]`), meaning the lightweight 5M checkpoint captures virtually all forecasting accuracy at less than half the CPU latency (`37.49` s vs `78.19` s).

### Short Horizon Early Warning Performance (Preore 20 Minute)

Thresholds `dev_val_p10` (`9.63` mg/L, `25` episodes on evaluated target timeline) and `operational_8_5` (`8.50` mg/L, `18` episodes) were set without test peeking. Context threshold `welfare_7_0` (`7.00` mg/L, `6` episodes) is also shown honestly:

| Threshold | Horizon | Model | Raw Recall | Pre Onset Recall | Pre Onset Hits | Mean Lead (min) | False Alerts per Day |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `dev_val_p10` (`9.63`) | 20 min | `P` | 80.0% | 0.0% | 0/25 | n/a | 1.75 |
| `dev_val_p10` (`9.63`) | 20 min | `T1_28M` | 80.0% | 16.0% | 4/25 | 20.0 | 1.24 |
| `dev_val_p10` (`9.63`) | 60 min | `P` | 68.0% | 20.0% | 5/25 | 60.0 | 3.79 |
| `dev_val_p10` (`9.63`) | 60 min | `X_res` | 68.0% | 28.0% | 7/25 | 60.0 | 3.35 |
| `dev_val_p10` (`9.63`) | 60 min | `AquaPatch` | 48.0% | 28.0% | 7/25 | 60.0 | 2.70 |
| `dev_val_p10` (`9.63`) | 60 min | `T1` | 60.0% | 32.0% | 8/25 | 50.0 | 2.55 |
| `dev_val_p10` (`9.63`) | 60 min | `T1_28M` | 60.0% | **40.0%** | **10/25** | 46.0 | **2.11** |
| `dev_val_p10` (`9.63`) | 120 min | `T1_28M` | 64.0% | 56.0% | 14/25 | 91.4 | 2.19 |
| `operational_8_5` (`8.50`) | 40 min | `T1_28M` | 44.4% | 22.2% | 4/18 | 25.0 | 1.09 |
| `operational_8_5` (`8.50`) | 60 min | `P` | 44.4% | 11.1% | 2/18 | 50.0 | 2.62 |
| `operational_8_5` (`8.50`) | 60 min | `T0_28M` | 44.4% | 27.8% | 5/18 | 44.0 | 1.24 |
| `operational_8_5` (`8.50`) | 60 min | `T1_28M` | 38.9% | 22.2% | 4/18 | 40.0 | 0.87 |
| `welfare_7_0` (`7.00`) | 20 to 180 min | All models | 0.0% to 83.3% | **0.0%** | **0/6** | n/a | 0.00 to 0.80 |

At `dev_val_p10` and 60 minute horizon, `T1_28M` doubles pre onset recall over Persistence (`40.0%` vs `20.0%`) while cutting false alerts nearly in half (`2.11` vs `3.79` per day). However, **every single model records `0/6` pre onset detections below `7.0` mg/L** because those extreme daytime events drop rapidly from normal baselines without prior dissolved oxygen warning.

## Oman Low Cost IoT 5 Minute Tilapia Results

![Oman low cost IoT 5 minute tilapia benchmark](figures/iot_5min_forecast.png)

All 10 models produced zero missing predictions across common origins (`102` at 5 minutes, `100` at 15 minutes, `97` at 30 minutes, `91` at 60 minutes).

| Model | 5 min MAE | 15 min MAE | 30 min MAE | 60 min MAE | 5 min RMSE | 30 min RMSE | 60 min RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P` | 0.4971 | 0.6074 | 0.7451 | 0.7319 | 0.6776 | 0.8778 | 0.8648 |
| `S` | 0.6742 | 0.6692 | 0.6548 | 0.6781 | 0.8292 | 0.8037 | 0.8248 |
| `OLS` | 0.4585 | **0.4875** | 0.5026 | 0.5097 | 0.5661 | 0.6004 | 0.6216 |
| `X` | 0.5002 | 0.4984 | **0.4837** | 0.4921 | 0.5715 | **0.5533** | 0.5625 |
| `X_res` | 0.4629 | 0.5056 | 0.5876 | 0.5284 | 0.6179 | 0.6964 | 0.6235 |
| `AquaPatch` | **0.4371** | 0.4898 | 0.5462 | 0.5991 | 0.5676 | 0.6408 | 0.6885 |
| `T0` | 0.4728 | 0.5128 | 0.5149 | **0.4855** | 0.5641 | 0.5829 | **0.5486** |
| `T1` | 0.4697 | 0.5102 | 0.5133 | 0.4890 | **0.5591** | 0.5796 | 0.5511 |
| `T0_28M` | 0.4651 | 0.5068 | 0.5100 | 0.4862 | 0.5594 | 0.5760 | 0.5527 |
| `T1_28M` | 0.4676 | 0.5076 | 0.5130 | 0.4872 | 0.5631 | 0.5789 | 0.5539 |

Notice the dramatic regime shift compared with the optical probe at Preore. Because the analog galvanic IoT probe has a 5 minute step difference MAD sigma of `0.583` mg/L (larger than the hourly diurnal signal), models cannot reliably track individual 5 minute swings:
1. Overall across all four horizons, `T1_28M` (`0.4902` mg/L) significantly beats Persistence (`0.6376`, delta `+0.1473`, CI `[+0.1075, +0.1988]`), `X_res` (`0.5169`, delta `+0.0266`, CI `[+0.0030, +0.0548]`), and `AquaPatch` (`0.5106`, delta `+0.0203`, CI `[+0.0049, +0.0362]`), simply by shrinking noisy spikes back toward the local level.
2. `OLS` (`0.4833`) is statistically indistinguishable from `T1_28M` (delta `-0.0070`, CI `[-0.0310, +0.0244]`, inconclusive).
3. Covariate effects (`T0_28M` minus `T1_28M`) are strictly inconclusive at every horizon (`-0.0016` overall, CI `[-0.0059, +0.0021]`).
4. `T1_28M` maintains well calibrated intervals even under severe noise (`77.5%` to `83.5%` for 80 percent interval; `86.3%` to `93.4%` for 90 percent interval).
5. Zero test rows fall below `7.0` mg/L (minimum `7.0370` mg/L). At `dev_val_p10` (`7.4412` mg/L, `8` to `9` fragmented episodes across `8.6` hours), smooth models predict near the mean (`~8.2` mg/L) and therefore trigger `0` alerts, whereas Persistence emits `23.75` to `28.48` false alerts per day chasing noise.

## Offline Historical Proactive Aeration Trigger Replay

![Offline historical aeration trigger replay](figures/aeration_replay.png)

> **Scientific Honesty Notice (`is_offline_replay: true`):** This section reports an **offline historical replay** on recorded Preore 20 minute raceway exit dissolved oxygen measurements (`results/aeration_replay.json`). It is **NOT** closed loop physical farm validation. It assumes a fixed 20 minute aeration valve ramp delay with no simulation of water exchange, gas transfer kinetics, power draw, or feedback effects on downstream dissolved oxygen.

Rules for strict fairness:
1. A proactive policy triggers at origin `t` if the minimum forecast across the 20, 40, and 60 minute horizons (steps 1, 2, 3) falls strictly below the operational threshold.
2. An episode is counted as **preempted** only if a trigger fires while observed DO is still at or above threshold, strictly after any previous episode ended, at least 20 minutes before episode onset, and within a 180 minute causal lookback window. Under this rule, the reactive probe scores exactly `0` preemptions (`0.0%`).
3. A **false alert** counts a proactive trigger fired while observed DO is at or above threshold with zero observed readings below threshold anywhere in `(t, t + 60 min]`.
4. Exposure accounting applies the fixed 20 minute ramp delay (`trigger[t]` activates aeration at `t + 20 min`). Duty overhead equals proactive trigger hours per day minus reactive trigger hours per day.

### Threshold 1: `dev_val_p10` (`9.63` mg/L, `26` test episodes, `13.76` days)

| Policy | Preempted | Preemption Rate | Mean Lead (min) | Avoided Exposure (min) | Duty Overhead (h/day) | False Alerts per Day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reactive probe (`DO < thr`) | 0/26 | 0.0% | n/a | 0 | 0.00 | 0.00 |
| `T1_28M` median | 10/26 | 38.5% | 42.0 | 160 | +0.22 | 0.29 |
| `T1_28M` q10 | **26/26** | **100.0%** | **83.1** | **500** | +3.95 | 7.77 |
| `T1` (5M) median | 9/26 | 34.6% | 44.4 | 60 | +0.15 | 0.22 |
| `AquaPatch` point | 11/26 | 42.3% | 52.7 | 120 | +0.56 | 0.65 |
| `X_res` point | 4/26 | 15.4% | 45.0 | 40 | +0.27 | 0.44 |

### Threshold 2: `operational_8_5` (`8.50` mg/L, `18` test episodes, `13.76` days)

| Policy | Preempted | Preemption Rate | Mean Lead (min) | Avoided Exposure (min) | Duty Overhead (h/day) | False Alerts per Day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reactive probe (`DO < thr`) | 0/18 | 0.0% | n/a | 0 | 0.00 | 0.00 |
| `T1_28M` median | 5/18 | 27.8% | 60.0 | 0 | -0.12 | 0.15 |
| `T1_28M` q10 | **17/18** | **94.4%** | **105.9** | **280** | +2.71 | 5.59 |
| `T1` (5M) median | 2/18 | 11.1% | 40.0 | -60 | -0.29 | 0.00 |
| `AquaPatch` point | 3/18 | 16.7% | 80.0 | -80 | -0.24 | 0.07 |
| `X_res` point | 3/18 | 16.7% | 86.7 | 0 | -0.02 | 0.07 |

Context: `6` test episodes fall strictly below `7.0` mg/L (`12` ticks total, `240` minutes). Note the negative avoided exposure for median only triggers at `8.50` mg/L: once an abrupt drop has already occurred, median point forecasts occasionally predict rapid recovery and deactivate early, whereas a reactive probe remains latched on while observed DO stays below threshold. In any real deployment, a proactive forecast trigger should therefore **OR** with the reactive hardware safety rule rather than replace it.

## Key Limitations and Operational Recommendations

1. **Median vs quantile risk control:** At Preore, `T1_28M` lower quantile `q10` achieves `94.4%` to `100.0%` preemption across operational buffers, versus `27.8%` to `38.5%` for median predictions, revealing a sharp preemption versus aeration cost frontier. Using an intermediate calibrated quantile (such as `q25`) alongside a reactive safety OR latch is the natural next offline ablation.
2. **Unlogged operational shocks:** Neither water quality dataset contains feeding schedules, valve commands, or pump telemetry. Abrupt daytime drops exceeding `2.0` mg/L within a single 20 minute tick cannot be preempted by dissolved oxygen history alone.
3. **Hardware sensor quality sets the floor:** Low cost analog galvanic sensors like `OMAN_IOT_5M` introduce `~0.58` mg/L step noise that prevents reliable short horizon hypoxia alerting. Industrial optical probes are essential for proactive closed loop aeration.
4. **Offline replay boundary:** All trigger figures above represent offline historical replay (`is_offline_replay: true`), not physical farm validation.

## Artifact Paths

1. Configurations: `configs/preore_20min.yaml`, `configs/iot_5min.yaml`
2. Predictions: `results/preore_20min_predictions.parquet` (`49,550` rows), `results/iot_5min_predictions.parquet` (`4,120` rows)
3. Metrics: `results/preore_20min_metrics.csv`, `results/iot_5min_metrics.csv`
4. Aeration replay: `src/forecast/aeration_replay.py`, `results/aeration_replay.json`
5. Figures: `reports/figures/preore_20min_forecast.png`, `reports/figures/iot_5min_forecast.png`, `reports/figures/aeration_replay.png`
