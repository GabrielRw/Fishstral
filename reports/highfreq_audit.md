# High Frequency Dissolved Oxygen Sensor Audit Report

## Plain language summary

We audited two higher cadence real farm oxygen streams to see what hourly averaging hides: `Preore` Campaign 3 trout raceway logs at 20 minute steps (`4,954` clean readings) and the Oman low cost tilapia pond at 5 minute steps (`515` readings). Checking `Preore` every 20 minutes exposed nearly `1.0 mg/L` deeper oxygen lows (`5.84` vs `6.81 mg/L` hourly mean) and much sharper single step drops (`-3.27` vs `-2.31 mg/L`). The honest catch is that `Preore` exit nitrate drifted wildly up to `3,994.88 mg/L` and had to be excluded, `7` of `10` major drops began from flat baselines without warning, and the Oman analog probe had `4.9x` higher noise (`MAD sigma 0.583` vs `0.119 mg/L`).

## Overview and Provenance

This report documents Track 1 high frequency dissolved oxygen sensor data acquisition, alignment, noise profiling, rapid drop analysis, and chronological splits for two real open access aquaculture time series. Neither dataset is synthetic, reconstructed, or interpolated, and neither is paired with unrelated underwater video streams.

| Dataset | Output Table | Site ID | Cadence | Rows | Observed | Missing | Source License |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Preore Campaign 3 raceway (Italy) | `data/preore_20min.parquet` | `PREORE_20M` | 20 minutes (`1/3 h`) | 4954 | 4954 | 0 | `cc-by-4.0` |
| Oman low cost IoT Nile tilapia pond | `data/iot_5min.parquet` | `OMAN_IOT_5M` | 5 minutes (`1/12 h`) | 515 | 515 | 0 | `cc-by-4.0` |

### Provenance Details

1. **Preore Campaign 3** originates from the EU H2020 GAIN project open archive on Zenodo (`10.5281/zenodo.5907365`), already checksum verified and inventoried in `data/trout_manifest.csv`. Raw CSVs under `data/raw/preore/extracted/` supply exit dissolved oxygen (`PREORE_FEM_EXIT-ODO.csv`), exit temperature, exit salinity, exit pH, exit `NH4+`, exit dynamic probe depth (ending `2020-07-30 10:20:21+00:00`), and aligned entrance dissolved oxygen, temperature, pH, and `NH4+`. Exit `NO3` (`PREORE_FEM_EXIT-NO3.csv`) is **strictly excluded** because it drifts wildly across Campaign 3 (minimum `0.68`, median `124.64`, maximum `3994.88` mg/L). Modeled `UNIVE_MOD1` files are strictly excluded.
2. **Oman low cost IoT tilapia** originates from `AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset` (`10.3390/s26134242`, license `cc-by-4.0`, National University of Science and Technology, Muscat, Oman). Five files were fetched into `data/raw/iot_tilapia/` pinned at commit SHA `d95207b6f129c3de1f426ec90eed5a38f46832b8` on `2026-12-31T09:43:14Z` and inventoried with exact byte sizes, MD5, and SHA256 hashes in `data/highfreq_manifest.csv`:
   `data/processed/aggregated_data.csv` (130,779 bytes), `data/validation/validation_log_new.csv` (1,132,899 bytes), `data/events/event_logs_new.csv` (5,310 bytes), `docs/data_dictionary.md` (8,660 bytes), and `LICENSE` (905 bytes).

All processing is reproducible via `src/data/acquire_highfreq.py`. Canonical schema validation enforces UTC aware timestamps, strictly increasing unique timestamps, `available_at_utc >= time_utc`, single oxygen unit `mg/L`, `oxygen_reconstructed = False`, `is_synthetic = False`, and `NaN` sonar columns (`n_sonar_samples = 0`).

## Preore Campaign 3 (20 Minute Cadence)

![Preore Campaign 3 20 minute dissolved oxygen series and shock zoom](figures/preore_20min_series.png)

### Timestamp Alignment and Coverage

Raw exit timestamps span `2020-07-01T15:00:21+00:00` to `2020-09-08T10:00:21+00:00` at an exact 20 minute cadence (`4953` of `4953` raw intervals equal 20.0 minutes). Raw entrance timestamps span `2020-07-07T16:01:43+00:00` to `2020-09-08T09:45:04+00:00` (`4518` ticks), with one clock reset interval of `1401.0` seconds (23 minutes 21 seconds) near the start of the entrance record.

Every reading is assigned to its completed 20 minute UTC interval ending at `time_utc = floor("20min") + 20min` with `available_at_utc = time_utc` and `oxygen_available_at_utc = time_utc`. Entrance and exit readings pair cleanly with **100 percent overlap** across all `4518` entrance bins (`0` duplicates, `0` gaps on the regular grid).

| Metric | Value |
| --- | ---: |
| Canonical grid span (`time_utc`) | `2020-07-01T15:20:00+00:00` to `2020-09-08T10:20:00+00:00` |
| Total regular 20 minute rows / observed exit rows | 4954 / 4954 (100.00 percent) |
| Aligned entrance oxygen rows | 4518 (91.20 percent) |
| Dynamic exit depth sensor rows (`sensor_depth_m`) | 2075 (41.88 percent) |
| Exit oxygen min / p01 / p05 / p10 / median / mean / p99 / max (mg/L) | 5.84 / 8.12 / 9.04 / 9.42 / 10.85 / 10.93 / 13.99 / 14.53 |
| Entrance oxygen range (mg/L) | 7.67 to 15.52 |
| Exit temperature range (C) | 10.27 to 22.51 |
| Exit salinity range (psu, freshwater) | 0.00 to 0.10 |
| Exit pH range | 6.90 to 8.58 |
| Exit `NH4+` range (mg/L) | 0.03 to 3.22 |
| 20 minute step change std / robust MAD sigma (mg/L) | 0.288 / 0.119 |
| 20 minute step change mean absolute value (mg/L) | 0.148 |
| Autocorrelation lag 1 (20 min) / lag 3 (1 h) / lag 18 (6 h) | 0.974 / 0.909 / 0.589 |

Dynamic `sensor_depth_m` varies with raceway water level, so canonical `probe_depth_m` remains `NaN` to match `data/preore.parquet`.

### Chronological 60 / 20 / 20 Split

| Split | Rows | Share | Start (`time_utc`) | End (`time_utc`) | Drops > 1.0 mg/L | Drops > 1.5 mg/L | Drops > 2.0 mg/L |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Dev | 2972 | 60.0% | `2020-07-01T15:20:00+00:00` | `2020-08-11T21:40:00+00:00` | 14 | 2 | 2 |
| Val | 991 | 20.0% | `2020-08-11T22:00:00+00:00` | `2020-08-25T16:00:00+00:00` | 8 | 2 | 0 |
| Test | 991 | 20.0% | `2020-08-25T16:20:00+00:00` | `2020-09-08T10:20:00+00:00` | 19 | 6 | 4 |

All three splits contain clean continuous 20 minute coverage with zero missing oxygen rows. Rapid drops intensify toward late August and early September (`test` holds 19 of 41 drops exceeding 1.0 mg/L and 4 of 6 drops exceeding 2.0 mg/L).

### Rapid 20 Minute Drops and Low Oxygen Episodes

| Threshold or Event Metric | Count or Value | Hourly Mean Comparison (same window) |
| --- | ---: | ---: |
| Single step drop > 0.5 mg/L | 116 ticks | not tabulated |
| Single step drop > 1.0 mg/L | 41 ticks | 32 hours |
| Single step drop > 1.5 mg/L | 10 ticks | 11 hours |
| Single step drop > 2.0 mg/L | 6 ticks | 3 hours |
| Steepest single step drop (mg/L) | -3.27 (20 min) | -2.31 (1 h) |
| Minimum dissolved oxygen (mg/L) | 5.84 | 6.81 |

Hourly averaging hides nearly 1.0 mg/L of true minimum oxygen severity (`5.84` vs `6.81` mg/L) and dampens the sharpest drop from `-3.27` to `-2.31` mg/L.

| Low Oxygen Threshold | Threshold (mg/L) | Ticks Below | Contiguous Episodes | Longest Episode (ticks / h) |
| --- | ---: | ---: | ---: | ---: |
| Trout welfare reference | 7.00 | 14 | 8 | 3 (1.0 h) |
| Watch level | 8.50 | 83 | 30 | 12 (4.0 h) |
| Dev 5th percentile | 9.32 | 411 | 74 | 38 (12.7 h) |
| Dev 10th percentile | 9.62 | 706 | 86 | 65 (21.7 h) |
| Dev plus Val 10th percentile | 9.63 | 706 | 86 | 65 (21.7 h) |

### Shock Structure: Buildup Versus Abrupt Drop

Inspecting the 10 largest single tick 20 minute drops (`> 1.5` mg/L) reveals how high frequency resolution separates distinct failure mechanisms:

| Event Time (UTC) | `t-3` to `t-1` (mg/L) | Shock Tick `t0` (mg/L) | Next Tick `t+1` (mg/L) | 20 min Drop | Pre 60 min Delta | Next 20 min Rebound |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2020-07-30T11:00:00+00:00` | 11.40, 11.63, 11.69 | 8.42 | 11.73 | -3.27 | +0.42 | +3.31 |
| `2020-09-06T10:20:00+00:00` | 8.34, 8.38, 9.89 | 6.81 | 6.20 | -3.08 | +2.30 | -0.61 |
| `2020-09-03T10:40:00+00:00` | 10.16, 11.34, 10.86 | 8.08 | 6.61 | -2.78 | +0.95 | -1.47 |
| `2020-09-04T10:40:00+00:00` | 9.37, 10.02, 10.08 | 7.40 | 7.12 | -2.68 | +0.70 | -0.28 |
| `2020-08-28T08:00:00+00:00` | 9.83, 10.14, 8.85 | 6.28 | 5.84 | -2.57 | -0.84 | -0.44 |
| `2020-08-05T10:20:00+00:00` | 10.86, 10.22, 8.79 | 6.35 | 9.29 | -2.44 | -2.79 | +2.94 |
| `2020-08-27T08:00:00+00:00` | 10.28, 10.30, 10.26 | 8.33 | 7.83 | -1.93 | +0.16 | -0.50 |
| `2020-08-14T07:40:00+00:00` | 10.02, 10.24, 10.34 | 8.55 | 8.15 | -1.79 | +0.49 | -0.40 |
| `2020-08-12T11:40:00+00:00` | 9.00, 9.37, 7.99 | 6.29 | 7.45 | -1.70 | -0.46 | +1.16 |
| `2020-09-03T13:20:00+00:00` | 11.51, 11.33, 12.07 | 10.44 | 10.58 | -1.63 | -0.16 | +0.14 |

Three findings matter for forecasting design:
1. **Only 1 of 10 events** (`2020-07-30T11:00:00Z`) is an isolated single tick excursion that snaps back immediately (`-3.27` followed by `+3.31` mg/L; inlet also jumped from `7.67` to `11.75` mg/L). This pattern is consistent with a brief probe pull, cleaning pulse, or transient flow interruption.
2. **6 of 10 events continue falling on `t+1`**, reaching minima down to `5.84` mg/L. Nearly all cluster between `07:40` and `11:40` UTC (`09:40` to `13:40` local CEST), pointing to recurring daytime operational shocks such as feeding, cleaning, or aeration adjustments.
3. **3 of 10 events show visible multi step downward buildup** before the steepest tick (`2020-08-05` dropped `-2.79` mg/L across the prior hour; `2020-08-28` dropped `-1.29` mg/L in the prior 20 minutes; `2020-08-12` dropped `-1.38` mg/L in the prior 20 minutes). The remaining 7 begin from a flat or rising baseline, meaning pure lagged DO models cannot anticipate their exact onset without operational event logs (feeding, flow, aeration state).

## Oman Low Cost IoT Nile Tilapia (5 Minute Cadence)

![Oman low cost IoT 5 minute dissolved oxygen series and segments](figures/iot_5min_series.png)

### Inventory of All Contiguous Segments in `aggregated_data.csv`

`data/processed/aggregated_data.csv` contains `897` rows (`895` unique timestamps; `2` duplicate timestamps on `2026-03-27T00:25:00` and `2026-03-27T00:30:00`, deduplicated by keeping the higher `reading_count` row) from single sensor node `node_001` in Oman local time (GMT+4, `Asia/Muscat`, no DST). All `895` unique rows carry `valid_window = 1`, yet all four operational flag columns (`aerator_on`, `water_change`, `feeding`, `maintenance`) are identically `0`. The file breaks into 8 contiguous 5 minute segments:

| Segment | Start (GMT+4) | End (GMT+4) | Rows | Duration (h) | DO Min to Max (mg/L) | Median `do_std` | Diff Std | AC1 | Temp (C) | pH | Min Count |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| **S3 (selected)** | `2026-03-28 12:50:00` | `2026-03-30 07:40:00` | **515** | **42.92** | 6.70 to 10.09 | 0.618 | 0.613 | 0.529 | 23.05 to 28.76 | 7.51 to 8.99 | 9 |
| S2 | `2026-03-27 05:30:00` | `2026-03-27 17:00:00` | 139 | 11.58 | 4.59 to 9.05 | 0.474 | 0.383 | 0.883 | 26.42 to 29.40 | 8.03 to 8.87 | 15 |
| S1 | `2026-03-26 19:55:00` | `2026-03-27 03:10:00` | 88 | 7.33 | 6.21 to 8.74 | 0.502 | 0.406 | 0.677 | 26.95 to 27.03 | 8.12 to 8.22 | 12 |
| S6 | `2026-04-01 18:10:00` | `2026-04-02 00:10:00` | 73 | 6.08 | 4.71 to 8.33 | 0.521 | 0.655 | 0.586 | 27.15 to 28.66 | 7.42 to 8.04 | 33 |
| S7 | `2026-04-09 14:55:00` | `2026-04-09 19:05:00` | 51 | 4.25 | 5.71 to 13.03 | 0.686 | 0.877 | 0.812 | 26.77 to 30.88 | 7.22 to 8.45 | 24 |
| S8 | `2026-04-27 20:50:00` | `2026-04-27 22:10:00` | 17 | 1.42 | 2.41 to 3.70 | 0.440 | 0.359 | 0.456 | 32.92 to 33.10 | 10.30 to 10.33 | 13 |
| S4 | `2026-03-30 08:10:00` | `2026-03-30 08:35:00` | 6 | 0.50 | 7.56 to 9.21 | 0.638 | 0.428 | 0.954 | 24.26 to 24.29 | 7.50 to 7.51 | 5 |
| S5 | `2026-03-31 10:05:00` | `2026-03-31 10:30:00` | 6 | 0.50 | 7.74 to 9.10 | 0.514 | 0.456 | 0.443 | 23.77 to 23.84 | 7.19 to 7.22 | 27 |

**Selection rationale:** Segment S3 (`515` contiguous 5 minute windows, `42.92` hours) is by far the longest and cleanest gap free stream in `aggregated_data.csv`, carrying complete `temperature_c`, `ph`, `do_std`, `do_min`, `do_max`, and `reading_count` measurements. Per `event_logs_new.csv`, S3 begins roughly 1 hour after an 80 percent emergency water change (`2026-03-28 11:43:34` GMT+4) and finishes before the next logged pipe disconnection (`2026-03-30 21:03:07` GMT+4).

### Cross Check Against `validation_log_new.csv`

For completeness, `validation_log_new.csv` (`horizon_hours = 0.5`) was also audited:
1. Across all `793` timestamps overlapping `aggregated_data.csv` after rounding fractional second live timestamps to 5 minutes, `743` match identically (`< 1e-6` mg/L). The `50` mismatches occur strictly on April 1 and April 9 where live forecast timestamps carried fractional second offsets that rounded across 5 minute window boundaries.
2. Inside selected Segment S3, **all `515` of `515` rows match `validation_log_new.csv` identically (`max_abs_diff = 0.0` mg/L)**.
3. Later live deployment segments in `validation_log_new.csv` (April 3 to April 10, lengths 436, 395, 363, 198, and 190 rows) lack temperature and pH covariates and exhibit substantially higher high frequency noise (step diff std `0.971` to `1.308` mg/L; lag 1 autocorrelation dropping to `0.034` to `0.581`). Segment S3 from `aggregated_data.csv` is therefore clearly superior for controlled high frequency benchmarking.

### Selected Segment S3 Alignment, Noise, and Splits

Per `docs/data_dictionary.md`, timestamps in `aggregated_data.csv` mark the **start** of each 5 minute window in Oman local time (GMT+4). Converting to UTC and taking the completed interval ending gives `time_utc = start_utc + 5 minutes`, spanning `2026-03-28T08:55:00+00:00` to `2026-03-30T03:45:00+00:00` (`515` rows, `0` gaps, `available_at_utc = time_utc`).

| Metric | Value |
| --- | ---: |
| Total regular 5 minute rows / observed rows | 515 / 515 (100.00 percent) |
| Oxygen min / p01 / p05 / p10 / median / mean / p99 / max (mg/L) | 6.70 / 6.92 / 7.25 / 7.45 / 8.28 / 8.28 / 9.73 / 10.09 |
| Within window `do_std` min / median / mean / max (mg/L) | 0.189 / 0.618 / 0.628 / 1.234 |
| Raw 5 to 7 s readings per 5 min window (min / median / max) | 9 / 44 / 45 (`3` boundary rows `< 40`) |
| Windows flagged `high_within_window_std` (`do_std > 1.0`) | 16 (3.11 percent) |
| 5 minute step change std / robust MAD sigma (mg/L) | 0.613 / 0.583 |
| 5 minute step change mean absolute value (mg/L) | 0.483 |
| Autocorrelation lag 1 (5 min) / lag 12 (1 h) / lag 72 (6 h) | 0.529 / 0.197 / 0.169 |
| Temperature range (C) | 23.05 to 28.76 |
| pH range | 7.51 to 8.99 |

| Split | Rows | Share | Start (`time_utc`) | End (`time_utc`) |
| --- | ---: | ---: | --- | --- |
| Dev | 309 | 60.0% | `2026-03-28T08:55:00+00:00` | `2026-03-29T10:35:00+00:00` |
| Val | 103 | 20.0% | `2026-03-29T10:40:00+00:00` | `2026-03-29T19:10:00+00:00` |
| Test | 103 | 20.0% | `2026-03-29T19:15:00+00:00` | `2026-03-30T03:45:00+00:00` |

Rapid 5 minute drop counts on S3 are heavily influenced by sensor noise (`98` drops `> 0.5` mg/L, `28` drops `> 1.0` mg/L, `1` drop `> 1.5` mg/L, `0` drops `> 2.0` mg/L). Low oxygen episode counts are short and fragmented: `8` rows (`6` episodes, max `2` steps) fall below `7.0` mg/L, and `47` rows (`36` episodes, max `3` steps) fall below the Dev 10th percentile (`7.435` mg/L).

## Sensor Noise Comparison and Modeling Caveats

Comparing the industrial optical raceway probe (Preore) with the low cost analog galvanic IoT probe (Oman) highlights a sharp regime difference that downstream forecasters must respect:

| Characteristic | Preore Campaign 3 (`PREORE_20M`) | Oman IoT S3 (`OMAN_IOT_5M`) |
| --- | --- | --- |
| Probe technology | Industrial optical DO (raceway exit) | Gravity analog DO (low cost IoT) |
| Cadence | 20 minutes | 5 minutes |
| Total span | 68.8 days (`4954` ticks) | 42.9 hours (`515` windows) |
| Step diff robust sigma (mg/L) | `0.119` | `0.583` (`4.9x` higher) |
| Lag 1 autocorrelation | `0.974` | `0.529` |
| Lag 1 hour autocorrelation | `0.909` | `0.197` |
| Dominant risk for forecasters | Unlogged daytime operational shocks | Analog sensor noise floor near `0.6` mg/L |

### Caveats

1. **Oman IoT analog noise floor:** The Gravity analog DO sensor exhibits median within window standard deviation of `0.618` mg/L even after averaging roughly 44 raw 5 to 7 second samples per 5 minute window. Single step 5 minute forecasting models evaluated on `OMAN_IOT_5M` face an irreducible measurement noise floor close to `0.5` to `0.6` mg/L MAE/RMSE, and short threshold dips below `7.0` mg/L are frequently noise crossings rather than sustained hypoxia.
2. **Preore single site, missing operational logs:** `PREORE_20M` contains no feeding schedule, pump status, or liquid oxygen injection logs. Because 7 of the 10 abrupt drops start from a flat or rising baseline, lagged water quality sensors alone cannot reliably forecast the exact onset of operational step shocks.
3. **Preore Campaign 3 overlap with hourly `data/preore.parquet`:** `data/preore_20min.parquet` is the higher resolution raw source behind the Campaign 3 portion of `data/preore.parquet` (and is strictly disjoint in time from Royer and Pastres, which overlaps Campaign 1). Never treat `PREORE_20M` as an independent site relative to `PREORE`.
4. **Excluded drifting covariates:** `PREORE_FEM_EXIT-NO3.csv` drifts up to `3994.88` mg/L and is excluded. Oman `aggregated_data.csv` operational flag columns (`aerator_on`, `water_change`, `feeding`, `maintenance`) are all identically zero and are excluded in favor of citing `event_logs_new.csv`.
5. **No cross modality pairing:** Neither water quality file is paired with BoostCompTrack or UFFIA underwater videos.
