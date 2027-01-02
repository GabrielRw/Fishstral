# GIFAS Dataset Audit Report

## Plain language summary

We checked whether the public Norwegian salmon cage archive (`GIFAS`) really contains overlapping water probe oxygen readings and underwater sonar measurements of fish swimming depth. It does: out of `3,220` hourly rows from May to October 2019, `2,673` have real oxygen readings and `1,661` have both oxygen and sonar aligned cleanly after fixing a one hour timezone offset and excluding modeled files. The honest catch is that sonar is missing far more often during the day (`40.5%` vs `34.8%` at night proxy) and a `434` hour oxygen outage lands right inside the final test split, leaving only `210` observed oxygen hours (`201` paired with sonar) for final scoring.

## Provenance and Archive Verification

Real environmental sensor measurements and real hydroacoustic fish distribution observations were retrieved from Zenodo record `5870744` (`10.5281/zenodo.5870744`), titled "Dataset produced on the GIFAS pilot site as part of the GAIN project". The archive `PrecisionAquaculture.jl-main.zip` (7,384,095 bytes) matches the published MD5 checksum `4bdbebe343ee9c7adda6db874e654a5f` and has SHA256 `1fb99e88b9ff8a5ce06cec5838b5f063db000c00ae530a47b1ddd99978a1ce23`. License is `cc-by-4.0` (open access, attribution required). All 53 extracted files and the archive itself are inventoried in `data/manifest.csv`.

The repository also contains numerical model products under `norkyst_model/` and gridded atmospheric reanalysis under `weather_data/WeatherData.csv`. Those modeled files are **excluded** from `oxygen_value`, `temperature_c`, and `salinity` in `data/paired.parquet` so that all sensor rows strictly reflect physical in cage probe measurements.

## Overlap Verification and Target Probe Selection

Yes: real in cage dissolved oxygen measurements and real hydroacoustic fish distribution returns exist for the same pilot cage and overlap substantially in time.

| File | Modality | Raw Rows | Depth | Time Span (UTC) | Cadence |
| --- | --- | ---: | --- | --- | --- |
| `cage_sensors/Oxygen_12m.csv` | Measured dissolved oxygen | 16003 | 12 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Salinity_6m.csv` | Measured salinity | 16003 | 6 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Temperature_3m.csv` | Measured temperature | 16003 | 3 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Speed_5m.csv` | Measured current speed | 10945 | 5 m | 2019 May 02 13:06 to 2019 Jul 17 13:06 | 10 min |
| `cage_sensors/SpeedDirection_5m.csv` | Measured current direction | 10945 | 5 m | 2019 May 02 13:06 to 2019 Jul 17 13:06 | 10 min |
| `cage_sensors/all-abmdata.csv` | Hydroacoustic fish bins | 5927 | 0 to 20 m | 2019 Feb 20 19:00 to 2019 Oct 31 22:00 | 1 h |

Target selection is frozen before any model evaluation: `site_id = GIFAS`, `cage_id = cage_abm`, `probe_id = oxygen_12m`, `probe_depth_m = 12.0`. Only one dissolved oxygen probe exists in the archive, so selection is unique and unambiguous. The archive does not publish an internal numeric cage identifier.

![Sensor and sonar daily availability](figures/audit_coverage.png)

## Oxygen Unit Confirmation

The raw `Oxygen_12m.csv` header provides only `value` without a unit string. Measured hourly values span 30.41 to 136.93 (median 97.32, mean 90.48, 1st percentile 38.97, 99th percentile 111.79). In cold northern Norwegian seawater (7 to 14 C, salinity 31 to 33.5 PSU), 100 percent air saturation corresponds to roughly 8.4 to 9.7 mg/L, whereas spring and summer readings oscillate tightly between 95 and 112. Therefore the unit is unambiguously **percent saturation** (`pct_sat`). All rows in `data/paired.parquet` use `oxygen_unit = pct_sat`.

## Timestamp Alignment, Timezone, and DST Handling

1. Cage environmental CSV files (`Oxygen_12m.csv`, `Salinity_6m.csv`, `Temperature_3m.csv`) carry explicit `+00:00` UTC offsets with exact timestamp equality across all three files (`oxygen == salinity`: True, `oxygen == temperature`: True). Zero duplicate timestamps exist.
2. Minor logging jitter exists in the 10 min cage files: 1065 rows have non zero seconds (e.g., `:19:59` or `:49:59`) and 1778 rows drift by plus or minus 1 minute relative to exact 10 min marks. Resampling completed hours with `(time_utc - 1h, time_utc]` (`label="right"`, `closed="right"`) cleanly collects 6 readings per hour for 2,659 of 2,673 observed oxygen hours.
3. `all-abmdata.csv` contains naive local timestamps in `Europe/Oslo` time, verified by `DataDrivenAquaculture/docs/UtilityFunctions_ABM.R` (`tz = "Europe/Oslo"`), `julia_2021.ipynb` (subtracting 2 hours for summer CEST), and the March 31, 2019 spring forward skip (`01:00` jumps directly to `03:00`). Over the May to October paired window, `Europe/Oslo` is strictly CEST (UTC+2). Localizing to `Europe/Oslo` drops 1 nonexistent or ambiguous DST row outside the oxygen window (October 27, 2019 at `02:00` local).
4. Crucially, `UtilityFunctions_ABM.R` groups pings from hour `HH:00` through `HH:59:59` under the label `YYYYMMDD_HH` (left labeled). To prevent a 1 hour lookahead leak, we shift the UTC converted ABM hour label forward by 1 hour so `time_utc` represents the **end** of the completed observation hour for both sonar and oxygen. Cross correlation between `oxygen_value` and `school_depth_m` peaks precisely after this `+1h` completed hour alignment (`r = -0.1634` vs `-0.1494` unshifted).
5. `available_at_utc`, `oxygen_available_at_utc`, and `sonar_available_at_utc` are set to `time_utc` (never earlier than the completed hour) and `NaT` for missing modalities. Note that no real network ingestion or logger transmission delay is recorded in the archive; availability delay sensitivity is tested separately by forecasting models (`X+_lag1`, `T2_lag1`).

## Derived Sonar Features and Depth Bin Verification

`all-abmdata.csv` stores echo counts in 20 one meter depth bins labeled `"01"` through `"20"`. Checking against `UtilityFunctions_ABM.R` (`breaks = seq(0, 20), right = FALSE`) confirms bins represent `[0, 1), [1, 2), ..., [19, 20)` m with midpoints `0.5, 1.5, ..., 19.5` m. On all 4463 complete rows in the raw file, the recomputed weighted mean matches the archived `AverageDepth` column with median absolute difference 0.0021 m, 95th percentile 0.0101 m, maximum 0.2228 m, and signed mean difference -0.0008 m.

Formulas applied strictly on finite non negative bin counts `c_k` (no imputation, no backward filling, no zero filling of missing sonar returns):

| Feature | Definition |
| --- | --- |
| Denominator `W` | Sum of valid bin counts `c_k` across non null bins among `01` through `20` |
| `sonar_coverage` | `n_valid_bins / 20.0` when `n_valid_bins > 0` and `W > 0`, otherwise `0.0` |
| `school_depth_m` | `sum(d_k * c_k) / W`, where `d_k = k - 0.5` m; `NaN` when sonar is absent |
| `depth_spread_m` | `sqrt(sum(c_k * (d_k - school_depth_m)^2) / W)`; `NaN` when sonar is absent |
| `upper_share` | Share of valid acoustic count in upper 6 m (bins `01` through `06`, `[0, 6)` m); `NaN` when sonar is absent |
| `n_sonar_samples` | `1` when an hourly ABM row contains valid positive acoustic counts, `0` otherwise (raw ping counts are not included in the archive) |

Upstream R heuristics in `UtilityFunctions_ABM.R` had already set individual bin cells exceeding 15,000 counts to `NA` and masked entire hours with `AverageDepth > 11` m to `NA`. Within the paired table window, 88 total raw rows across the archive have partial bins (some bins masked above 15,000 while remaining bins remain valid).

## Paired Table Summary and Chronological Split Preview

| Metric | Value |
| --- | ---: |
| Paired table span (`time_utc`) | 2019 May 21 09:00 UTC to 2019 Oct 02 12:00 UTC |
| Total hourly rows | 3220 |
| Observed oxygen hours (`oxygen_observed = True`) | 2673 (83.0 pct) |
| Paired oxygen and sonar hours | 1661 (51.6 pct of all hours, 62.1 pct of oxygen hours) |
| Sonar only hours (missing oxygen) | 240 |
| Neither oxygen nor sonar | 307 |
| Reconstructed oxygen rows (`oxygen_reconstructed = True`) | 0 |
| Synthetic rows (`is_synthetic = True`) | 0 |
| Oxygen range (hourly mean, `pct_sat`) | 30.41 to 136.93 |
| Oxygen quartiles (25 / 50 / 75 pct, `pct_sat`) | 82.80 / 97.32 / 103.66 |

Chronological 60 / 20 / 20 split boundaries preview:

| Split | Start (UTC) | Total Hours | Observed Oxygen Hours | Paired Sonar Hours |
| --- | --- | ---: | ---: | ---: |
| `dev` (60 pct) | 2019 May 21 09:00 | 1932 | 1819 | 1110 |
| `val` (20 pct) | 2019 Aug 09 21:00 | 644 | 644 | 350 |
| `test` (20 pct) | 2019 Sep 05 17:00 | 644 | 210 | 201 |

Important split caveat: the longest oxygen outage (434 hours, September 12 to September 30, 2019) falls inside the final 20 percent `test` split, leaving 210 observed oxygen hours (201 paired with sonar) for final test scoring.

![One paired week of dissolved oxygen and school depth](figures/audit_one_week.png)

## Gaps and Missingness Diagnostics

Longest dissolved oxygen gaps (2 hours or longer):

| Hours Missing | Start (UTC) | End (UTC) |
| ---: | --- | --- |
| 434 | 2019-09-12 09:00 UTC | 2019-09-30 10:00 UTC |
| 99 | 2019-06-07 08:00 UTC | 2019-06-11 10:00 UTC |
| 6 | 2019-06-27 01:00 UTC | 2019-06-27 06:00 UTC |
| 4 | 2019-07-05 08:00 UTC | 2019-07-05 11:00 UTC |
| 3 | 2019-06-27 09:00 UTC | 2019-06-27 11:00 UTC |

Longest sonar gaps inside the paired window (12 hours or longer):

| Hours Missing | Start (UTC) | End (UTC) |
| ---: | --- | --- |
| 407 | 2019-05-21 09:00 UTC | 2019-06-07 07:00 UTC |
| 185 | 2019-07-25 19:00 UTC | 2019-08-02 11:00 UTC |
| 167 | 2019-09-12 10:00 UTC | 2019-09-19 08:00 UTC |
| 144 | 2019-08-21 09:00 UTC | 2019-08-27 08:00 UTC |
| 124 | 2019-06-07 09:00 UTC | 2019-06-12 12:00 UTC |
| 42 | 2019-06-24 14:00 UTC | 2019-06-26 07:00 UTC |

Preliminary missing sonar diagnostic over observed oxygen hours:
* Daylight proxy (06:00 to 18:00 UTC) missing sonar rate: 40.5 percent.
* Night proxy (19:00 to 05:00 UTC) missing sonar rate: 34.8 percent.
* Mean (median) oxygen when sonar is present: 87.38 (92.18) `pct_sat`.
* Mean (median) oxygen when sonar is missing: 95.56 (102.34) `pct_sat`.

Note that at 67 degrees north in May through July, UTC hour is only a crude proxy for light because polar daylight extends across nearly all 24 hours. The sonar sensor has no usable data before June 7, 2019 and experiences multi day block outages rather than isolated single hour dropouts.

## Low Oxygen Episodes (Threshold Below 70 pct Saturation)

Using a declared pilot warning threshold of **70.0 percent saturation** (a common Atlantic salmon welfare caution boundary; `dev` and `val` quantile thresholds may also be configured independently by the evaluator), there are **20** contiguous hourly episodes spanning **457** observed hours:

| Start (UTC) | End (UTC) | Hours | Min Oxygen (pct sat) | Paired Sonar Hours |
| --- | --- | ---: | ---: | ---: |
| 2019-07-06 12:00 UTC | 2019-07-06 13:00 UTC | 2 | 68.0 | 2 |
| 2019-07-06 21:00 UTC | 2019-07-07 02:00 UTC | 6 | 62.4 | 6 |
| 2019-07-07 11:00 UTC | 2019-07-07 15:00 UTC | 5 | 65.9 | 5 |
| 2019-07-07 22:00 UTC | 2019-07-08 04:00 UTC | 7 | 61.9 | 7 |
| 2019-07-08 10:00 UTC | 2019-07-08 18:00 UTC | 9 | 61.2 | 6 |
| 2019-07-08 21:00 UTC | 2019-07-15 11:00 UTC | 159 | 30.4 | 158 |
| 2019-07-15 13:00 UTC | 2019-07-17 11:00 UTC | 47 | 30.8 | 47 |
| 2019-08-16 20:00 UTC | 2019-08-16 22:00 UTC | 3 | 66.9 | 2 |
| 2019-08-17 06:00 UTC | 2019-08-17 12:00 UTC | 7 | 62.5 | 3 |
| 2019-08-17 16:00 UTC | 2019-08-18 14:00 UTC | 23 | 62.5 | 12 |
| 2019-08-18 16:00 UTC | 2019-08-19 12:00 UTC | 21 | 59.1 | 13 |
| 2019-08-19 17:00 UTC | 2019-08-19 22:00 UTC | 6 | 65.4 | 2 |
| 2019-08-20 00:00 UTC | 2019-08-20 00:00 UTC | 1 | 69.5 | 1 |
| 2019-08-20 06:00 UTC | 2019-08-20 14:00 UTC | 9 | 65.5 | 2 |
| 2019-08-20 18:00 UTC | 2019-08-25 14:00 UTC | 117 | 35.5 | 9 |
| 2019-08-28 17:00 UTC | 2019-08-28 22:00 UTC | 6 | 66.8 | 3 |
| 2019-08-29 01:00 UTC | 2019-08-29 09:00 UTC | 9 | 53.9 | 7 |
| 2019-08-29 13:00 UTC | 2019-08-29 21:00 UTC | 9 | 53.2 | 3 |
| 2019-08-30 02:00 UTC | 2019-08-30 10:00 UTC | 9 | 59.6 | 7 |
| 2019-08-30 20:00 UTC | 2019-08-30 21:00 UTC | 2 | 66.3 | 2 |

Notice that the most severe low oxygen episodes occur in mid July 2019 (minimum 30.4 percent saturation) and late August 2019 (minimum 35.5 percent saturation), with no episodes below 70 percent saturation inside the September 5 to October 2 test slice.

## Sensor Anomalies, Quality Flags, and Caveats

1. **August 25 to August 27, 2019 maintenance or air exposure event:** At `2019-08-25 08:30 UTC`, raw `Salinity_6m` plunged abruptly from 31.68 PSU to 0.25 PSU (reaching 0.008 PSU). Simultaneously `Temperature_3m` rose to 19.1 C (air temperature) and `Oxygen_12m` drifted to roughly 99.6 percent. Immediately upon resubmersion at `2019-08-27 08:20 UTC`, `Oxygen_12m` spiked to 166.15 percent before decaying back toward 103 percent over two hours. Raw `salinity` values below 25 PSU (306 ten minute rows, matching the original authors' notebook) are masked to `NaN` in `data/paired.parquet`, while observed oxygen rows remain retained and flagged with `salinity_lt_25_masked`, `oxygen_spike_gt_120_pct`, `temp_spike_gt_17_c`, and `sensor_air_exposure_suspect` so downstream sensitivity checks can inspect or exclude them transparently.
2. **July 23 and July 25, 2019 brief salinity drops:** One reading on July 23 (`0.047 PSU`, temperature `24.39 C`) and eleven readings on July 25 (`0.031 to 0.047 PSU`) are similarly masked to `NaN` and flagged.
3. **Current speed unit label quirk:** `Speed_5m.csv` labels its column `RCM-currentspeed_m/s`, yet values have median 6.05 and maximum 56.13, consistent with cm/s rather than m/s. It is excluded from the core paired table because coverage stops on July 17, 2019.
4. **No explicit sensor change log:** The Zenodo archive contains no maintenance or recalibration log. The 18 day September gap ends with a single `121.65` percent oxygen reading at `2019-09-30 10:49:59 UTC`, consistent with possible sensor servicing or replacement during the outage.
5. **Single probe depth vs school depth:** Dissolved oxygen is measured at a single fixed depth (12 m), temperature at 3 m, and salinity at 6 m. Vertical gradients within the net pen are not directly measured.

Hourly quality flag counts across all 3220 rows:

| Flag | Hours |
| --- | ---: |
| `missing_oxygen` | 547 |
| `missing_sonar` | 1319 |
| `ok` | 1620 |
| `oxygen_spike_gt_120_pct` | 2 |
| `partial_oxygen_hour` | 14 |
| `partial_sonar_bins` | 32 |
| `salinity_lt_25_masked` | 56 |
| `sensor_air_exposure_suspect` | 15 |
| `temp_spike_gt_17_c` | 15 |

## Synthetic Test Fixture

A deterministic 30 day hourly fixture (`720` rows, seed `42`) is saved at `data/fixtures/synthetic_paired.parquet` strictly for automated schema, evaluator, and causal leakage unit tests. Every row is explicitly tagged `is_synthetic = True` and must never enter benchmark results, reports, or web exports.
