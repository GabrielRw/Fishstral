# Zero Shot Retrospective Sensor Gap Imputation Benchmark

## Plain language summary

We tested whether `timestral-ops` can fill missing gaps in past water probe records by looking at real readings both before and after each dropout. Across `48` masked gaps of `16`, `32`, and `64` steps on `Preore` and `GIFAS`, bidirectional `Timestral 5M` beat both straight line interpolation and forward only prediction on every single slice (`13.73%` lower error than linear on `Preore` and `16.98%` lower on `GIFAS`) at about `0.10 s` per gap on CPU. The honest catch is that looking into the future is strictly for retrospective historical logs (never live forecasting), and it can still miss a sudden deep plunge buried inside a long outage.

> **Strict causality boundary (`strictly_retrospective_offline_only: true`):** Bidirectional imputation reads real observed oxygen readings that occur **after** each masked gap. It is strictly valid for **offline historical gap recovery, compliance logs, and post hoc reporting**. Never run bidirectional imputation before forward forecasting, early warning evaluation, or any causal online benchmark.

## Summary Verdict

Across 48 deterministic non overlapping masked probe dropouts (8 blocks per length across 16, 32, and 64 steps on both sites, 128 ticks of real observed context on each side), `timestral_ops` bidirectional quantile fusion (`TimestralImputer`, CPU) beats both deterministic `linear_interpolation` and `timestral_5m_forward` on every single site and gap length tested, with 100% pass rate on all 192 per block integrity assertions (bit identical preservation of all observed entries, finite outputs, monotone ordering across all 21 quantile levels, and exact strategy matching).

* **Preore 20 minute trout raceway (`mg/L`, 896 total masked points):** `timestral_ops_5m_bidir` achieves the best overall point weighted MAE (`0.5499 mg/L`), cutting error by **13.73%** versus `linear_interpolation` and **28.20%** versus `timestral_5m_forward` at **0.0978 s** per block on CPU. Gains are modest on short `16` tick (`5.33 h`) gaps (1.39% for `5M`, 4.44% for `28M` versus linear) and largest on near diurnal `64` tick (`21.33 h`) outages (**18.07%** below linear, winning 8 of 8 blocks).
* **GIFAS sea cage hourly oxygen (`pct_sat`, 896 total masked points):** Both bidirectional models strongly outperform linear interpolation and forward only prediction across all gap lengths. `timestral_ops_5m_bidir` cuts point weighted MAE by **16.98%** versus linear and **49.59%** versus forward only (`2.2144 pct_sat`, **0.1110 s** per block); `timestral_ops_28m_bidir` cuts MAE by **17.60%** versus linear and **49.97%** versus forward only (`2.1980 pct_sat`, **0.1713 s** per block).
* **Model size recommendation:** `timestral_ops_5m_bidir` ties or beats `timestral_ops_28m_bidir` on 4 of 6 site and gap length combinations (Preore 32 ticks, Preore 64 ticks, GIFAS 16 h, and ties GIFAS 32 h) while running roughly **1.5x to 2.5x faster** on CPU. `Timestral-5M` bidirectional imputation is the practical default for offline historical gap recovery on both farms.
* **Critical operational caveat:** Bidirectional reconstruction smoothly bridges endpoints and widens its `80%` uncertainty band inside long gaps, but it cannot recover an unannounced acute trough buried inside a blind spot. On the highest range Preore `32` tick dropout (`2020-08-28T04:40:00Z` to `2020-08-28T15:00:00Z`), oxygen plunges to `5.84 mg/L` while both gap edges sit near `9.55` and `9.96 mg/L`. Compliance logs must always retain the imputed flag and uncertainty interval rather than substituting point medians for missing measurements.

![Zero shot retrospective sensor gap imputation benchmark comparison](figures/imputation_comparison.png)

## Experimental Protocol and Contiguous Segments

All four methods are strictly zero shot with zero fitting on either dataset. Every masked gap block sits inside a verified contiguous, regular cadence segment containing only genuine observed, non reconstructed, non synthetic measurements free of `sensor_air_exposure_suspect` or `oxygen_spike` quality flags. Each masked block has `128` clean observed ticks on its left side and `128` clean observed ticks on its right side (`>= 96` ticks required on both sides). Within each segment, blocks are placed evenly with strict non overlap.

| Site | Unit and cadence | Segment name | Exact UTC window | Length (ticks) | Blocks per length | Oxygen min / max (mean, std) | Split and quality notes |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `PREORE_20M` | `mg/L`, 20 min | `preore_20m_test_split` | `2020-08-25T16:20:00Z` to `2020-09-08T10:20:00Z` | 991 | 8 | 5.84 / 12.97 (10.21, 1.15) | Full Preore 20 minute test split. 990 rows carry `missing_depth_sensor`, 1 row carries `missing_inlet;missing_depth_sensor`. Exit DO is 100% observed. |
| `GIFAS` | `pct_sat`, 1 h | `gifas_clean_late_summer_a` | `2019-07-23T13:00:00Z` to `2019-08-26T18:00:00Z` | 822 | 7 | 35.47 / 110.27 (92.02, 17.40) | Clean segment excluding maintenance haul out and spike rows. Precedes forecasting test start (`2019-09-05T17:00:00Z`); zero shot only. |
| `GIFAS` | `pct_sat`, 1 h | `gifas_clean_late_summer_b` | `2019-08-27T10:00:00Z` to `2019-09-12T08:00:00Z` | 383 | 1 | 53.19 / 109.18 (85.08, 8.90) | Clean segment after August 26 maintenance haul out (`2019-08-26T19:00:00Z` to `2019-08-27T08:00:00Z`) and August 27 spike (`136.93 pct_sat`). Spans val to test boundary. |

### Pinned Checkpoints and Inference Settings

| Setting | Value |
| :--- | :--- |
| Device | CPU (`device="cpu"`) |
| `Timestral-5M` checkpoint | `mistralai/Timestral-5M` at SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f` (load time `0.48 s`) |
| `Timestral-28M` checkpoint | `mistralai/Timestral-28M` at SHA `49b26409ac87b5935539a5d8ffe7f397b720db47` (load time `0.92 s`) |
| Quantile levels | 21 levels (`0.01`, `0.05`, `0.10`, ..., `0.90`, `0.95`, `0.99`) |
| Pinball loss definition | Mean pinball loss over all masked gap points and all 21 quantile levels |
| `symmetric_averaging` / `clip_nonnegative` | `True` / `True` for all Timestral methods |
| `left_ctx` / `right_ctx` | `128` / `128` ticks |

Note that `linear_interpolation` is a deterministic point baseline and produces no predictive distribution, so its `pinball_loss`, `coverage_80`, and `mean_width_80` entries are reported as `NA`.

## Quantitative Results

### Preore 20 Minute Trout Raceway (`mg/L`)

| Gap length | Method | Blocks (pts) | MAE | RMSE | Pinball loss | 80% cov | Mean 80% width | Red vs Linear | Red vs Forward | Latency / blk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 ticks (5.33 h) | `linear_interpolation` | 8 (128) | 0.4487 | 0.6998 | NA | NA | NA | 0.00% | 15.70% | 0.0000 s |
| 16 ticks (5.33 h) | `timestral_5m_forward` | 8 (128) | 0.5323 | 0.7663 | 0.1833 | 85.2% | 1.6512 | -18.63% | 0.00% | 0.1094 s |
| 16 ticks (5.33 h) | `timestral_ops_5m_bidir` | 8 (128) | 0.4425 | 0.6587 | 0.1487 | 82.0% | 1.2551 | 1.39% | 16.87% | 0.0944 s |
| 16 ticks (5.33 h) | `timestral_ops_28m_bidir` | 8 (128) | **0.4288** | **0.6479** | **0.1470** | 78.1% | 1.2709 | **4.44%** | **19.44%** | 0.2808 s |
| 32 ticks (10.67 h) | `linear_interpolation` | 8 (256) | 0.5006 | 0.7802 | NA | NA | NA | 0.00% | 28.74% | 0.0000 s |
| 32 ticks (10.67 h) | `timestral_5m_forward` | 8 (256) | 0.7026 | 0.9975 | 0.2419 | 82.4% | 2.2918 | -40.33% | 0.00% | 0.0512 s |
| 32 ticks (10.67 h) | `timestral_ops_5m_bidir` | 8 (256) | **0.4695** | **0.7596** | **0.1752** | 79.3% | 1.5862 | **6.21%** | **33.17%** | 0.0934 s |
| 32 ticks (10.67 h) | `timestral_ops_28m_bidir` | 8 (256) | 0.4954 | 0.7780 | 0.1783 | 80.9% | 1.6031 | 1.04% | 29.48% | 0.2645 s |
| 64 ticks (21.33 h) | `linear_interpolation` | 8 (512) | 0.7530 | 0.9996 | NA | NA | NA | 0.00% | 12.03% | 0.0000 s |
| 64 ticks (21.33 h) | `timestral_5m_forward` | 8 (512) | 0.8560 | 1.1828 | 0.3076 | 82.0% | 3.1186 | -13.68% | 0.00% | 0.0726 s |
| 64 ticks (21.33 h) | `timestral_ops_5m_bidir` | 8 (512) | **0.6169** | **0.8759** | **0.2189** | 90.8% | 2.4000 | **18.07%** | **27.92%** | 0.1055 s |
| 64 ticks (21.33 h) | `timestral_ops_28m_bidir` | 8 (512) | 0.6661 | 0.9358 | 0.2341 | 86.9% | 2.3878 | 11.54% | 22.19% | 0.1967 s |

Preore block win counts for `timestral_ops_5m_bidir`: beats `linear_interpolation` on **3 of 8** blocks at 16 ticks, **6 of 8** at 32 ticks, and **8 of 8** at 64 ticks; beats `timestral_5m_forward` on **6 of 8**, **6 of 8**, and **4 of 8** blocks respectively. `timestral_ops_28m_bidir` beats `linear_interpolation` on **4 of 8**, **5 of 8**, and **7 of 8** blocks respectively. Notice how calibration stays tight across all lengths (`78.1%` to `90.8%` empirical coverage for the nominal `80%` band), and interval width narrows substantially relative to forward only forecasting (for example `1.5862 mg/L` versus `2.2918 mg/L` at 32 ticks).

### GIFAS Sea Cage Hourly Oxygen (`pct_sat`)

| Gap length | Method | Blocks (pts) | MAE | RMSE | Pinball loss | 80% cov | Mean 80% width | Red vs Linear | Red vs Forward | Latency / blk |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 h | `linear_interpolation` | 8 (128) | 2.5947 | 3.2751 | NA | NA | NA | 0.00% | -6.63% | 0.0003 s |
| 16 h | `timestral_5m_forward` | 8 (128) | 2.4334 | 3.5952 | 0.8338 | 76.6% | 7.6638 | 6.22% | 0.00% | 0.0574 s |
| 16 h | `timestral_ops_5m_bidir` | 8 (128) | **1.8896** | **2.4239** | **0.6350** | 85.9% | 7.1024 | **27.17%** | **22.35%** | 0.1230 s |
| 16 h | `timestral_ops_28m_bidir` | 8 (128) | 2.0099 | 2.5854 | 0.6739 | 82.0% | 7.2620 | 22.54% | 17.40% | 0.1506 s |
| 32 h | `linear_interpolation` | 8 (256) | 2.4366 | 3.1090 | NA | NA | NA | 0.00% | 23.92% | 0.0000 s |
| 32 h | `timestral_5m_forward` | 8 (256) | 3.2026 | 4.9951 | 1.0928 | 81.3% | 9.1317 | -31.43% | 0.00% | 0.0580 s |
| 32 h | `timestral_ops_5m_bidir` | 8 (256) | **1.9578** | **2.5690** | **0.6726** | 90.6% | 7.9037 | **19.65%** | **38.87%** | 0.1010 s |
| 32 h | `timestral_ops_28m_bidir` | 8 (256) | 1.9579 | 2.5783 | 0.6740 | 91.8% | 7.9777 | 19.65% | 38.87% | 0.2073 s |
| 64 h | `linear_interpolation` | 8 (512) | 2.8009 | 3.5395 | NA | NA | NA | 0.00% | 48.87% | 0.0000 s |
| 64 h | `timestral_5m_forward` | 8 (512) | 5.4781 | 8.7369 | 1.9010 | 74.4% | 11.4219 | -95.59% | 0.00% | 0.0617 s |
| 64 h | `timestral_ops_5m_bidir` | 8 (512) | 2.4239 | 3.1024 | 0.8184 | 86.9% | 8.8888 | 13.46% | 55.75% | 0.1090 s |
| 64 h | `timestral_ops_28m_bidir` | 8 (512) | **2.3651** | **3.0143** | **0.8091** | 89.6% | 9.3654 | **15.56%** | **56.83%** | 0.1559 s |

GIFAS block win counts for `timestral_ops_5m_bidir`: beats `linear_interpolation` on **8 of 8** blocks at 16 h, **7 of 8** at 32 h, and **5 of 8** at 64 h; beats `timestral_5m_forward` on **5 of 8**, **6 of 8**, and **7 of 8** blocks respectively. Empirical `80%` coverage is slightly conservative (`82.0%` to `91.8%`), which is safe for retrospective compliance auditing while still yielding narrower uncertainty bands than forward only extrapolation (`8.89` versus `11.42 pct_sat` at 64 h).

## Sample Reconstructed 32 Tick Preore Block

To inspect real behavior rather than averages alone, Panel B of [imputation_comparison.png](figures/imputation_comparison.png) plots the deterministically chosen highest range `32` tick Preore dropout (`block_idx=0`, `2020-08-28T04:40:00Z` to `2020-08-28T15:00:00Z`, `10.67 h`):

* Ground truth range inside the gap: **5.84 to 11.70 mg/L** (`ptp = 5.86 mg/L`, `std = 1.26 mg/L`).
* Observed boundary endpoints: `9.55 mg/L` immediately before dropout, `9.96 mg/L` immediately after recovery.
* Block MAE: `linear_interpolation` `0.7773 mg/L`, `timestral_5m_forward` `0.7260 mg/L`, `timestral_ops_5m_bidir` **`0.7007 mg/L`**, `timestral_ops_28m_bidir` `0.7143 mg/L`.
* `28M` bidirectional empirical `80%` coverage on this acute block: **65.6%** (below nominal `80%` because the sharp unannounced `5.84 mg/L` drop and `11.70 mg/L` spike occur cleanly inside the `10.7 h` outage).

The exact reconstructed trace is saved under `sample_preore_32_block` in [imputation_summary.json](../results/imputation_summary.json).

## Integrity Assertions and Runtime

Every single method passed every check on all 48 masked blocks (24 Preore plus 24 GIFAS):

| Method | Blocks checked | Bit identical observed | Finite outputs | Monotone 21 quantiles | Strategy match | Total CPU wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear_interpolation` | 48 | 48 / 48 | 48 / 48 | NA | NA | 0.01 s |
| `timestral_5m_forward` | 48 | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 | 3.30 s |
| `timestral_ops_5m_bidir` | 48 | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 | 5.03 s |
| `timestral_ops_28m_bidir` | 48 | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 | 10.06 s |

Observed preservation checks used exact `np.array_equal` on `float32` input values across both `filled_median` and every one of the 21 quantile slices.

## Artifacts and Reproduction

* Benchmark script: [imputation_benchmark.py](../src/eval/imputation_benchmark.py)
* Summary metrics CSV: [imputation_metrics.csv](../results/imputation_metrics.csv)
* Full structured summary and sample block trace JSON: [imputation_summary.json](../results/imputation_summary.json)
* Comparison figure: [imputation_comparison.png](figures/imputation_comparison.png)

```bash
/Volumes/Crucial\ X9/Fishstral/.venv/bin/python -m src.eval.imputation_benchmark
```
