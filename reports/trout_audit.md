# Freshwater Trout Dataset Audit Report

## Plain language summary

We audited two open access European freshwater rainbow trout raceway archives (`Preore` and `Royer`) to verify timestamps, units, sensor coverage, and data quality before modeling. The most important discovery was a provenance trap: all `696` hourly rows of `Royer` match `Preore` Campaign 1 exactly (`0.0 mg/L` oxygen difference after shifting summer time to UTC), meaning `Royer` is a subset of `Preore` rather than a separate farm. We also excluded modeled simulation files and confirmed that `Preore` spans three separate monitoring campaigns (`3,275` observed exit oxygen hours) separated by multi month gaps.

## Provenance and Archive Verification

Two open access freshwater rainbow trout archives from the EU H2020 GAIN project (grant 773330) were acquired from Zenodo, checksum verified, safely extracted, and inventoried into `data/trout_manifest.csv` (29 rows: 2 archives plus 27 extracted files). Both archives carry license `cc-by-4.0` with attribution required.

| Dataset | Zenodo DOI | Archive | Bytes | MD5 Verified | Extracted Files |
| --- | --- | --- | ---: | --- | ---: |
| Preore trout farm (Italy) | `10.5281/zenodo.5907365` | `preore_open_data_archive.zip` | 3896007 | `md5:d8e2c504ae83996ca82711b9b272e85c` | 25 |
| Royer and Pastres raceway | `10.5281/zenodo.7309038` | `royer_pastres.zip` | 12164 | `md5:f7571e6edc47bb8421205ce2161b0f20` | 2 |

Raw downloads remain immutable under `data/raw/preore/` and `data/raw/royer/`. No sonar or hydroacoustic data exists in either archive, so all sonar columns remain `NaN` with `n_sonar_samples = 0`. No BoostCompTrack vision data is paired with these sensor logs.

## Critical Cross Dataset Overlap Finding

Royer and Pastres (`IN.csv` and `OUT.csv`, 696 hourly rows each) contains naive timestamps formatted as `YYYY-MM-DD HH:MM:SS` with `:00:18` seconds on `IN.csv` and `:00:00` seconds on `OUT.csv`. Comparing against Preore UTC timestamps proves an exact match at an offset of minus 2 hours (`Europe/Rome` summer time, CEST, UTC+2):

1. Matched rows between Royer and Preore: 696 of 696 (100 percent).
2. Maximum absolute dissolved oxygen difference: 0.0 mg/L on outlet (`OUT.csv` vs `PREORE_FEM_EXIT-ODO.csv`) and 0.0 mg/L on inlet (`IN.csv` vs `PREORE_FEM_ENTRANCE-ODO.csv`).
3. Maximum absolute temperature difference: 3.55e-15 C on outlet.

Therefore, Royer and Pastres is a **strict 696 hour subset of Preore Campaign 1** augmented with daily biomass (`LEO_BIOMASS_kg`) and mean fish weight (`VAKI_WEIGHT_g`). Models evaluated across both files must **never** treat Royer as an independent out of sample site relative to Preore Campaign 1.

## Preore Archive Inventory and Modeled File Exclusion

The 25 CSV files extracted from Zenodo 5907365 fall into four groups:

1. Real entrance water quality sensors (`PREORE_FEM_ENTRANCE-*.csv`, 9 files, 6,141 rows each, exact shared timestamps): `ODO [mg/L]`, `Temp [C]`, `Sal [psu]`, `Cond [uS/cm]`, `Depth [m]`, `NH3 [mg/L]`, `NH4+ [mg/L]`, `NO3 -N [mg/L]`, and `pH`.
2. Real exit water quality sensors (`PREORE_FEM_EXIT-*.csv`, 9 files, 6,577 rows each except `Depth [m]` with 3,698 rows ending `2020-07-30 10:20:21+00:00`): same nine variables.
3. Real VAKI optical fish frame detections (`PREORE_VAKI-CF.csv`, `PREORE_VAKI-Length.csv`, `PREORE_VAKI-Weight.csv`, 223,051 individual fish events from `2019-07-03 12:39:40+00:00` to `2020-11-05 14:48:50+00:00`; plus `PREORE_VAKI-Weight_dailymean.csv`, 245 daily rows).
4. Modeled numerical outputs (`UNIVE_MOD1.DISSOLVED_OXYGEN_CON.concentration.4::59.csv`, 2,986 rows; `fish_consumption.5::60.csv`, 2,766 rows; `UNIVE_MOD1.FISH_WEIGHT.unive_trout.3::56.csv`, 4,547 rows). These modeled files are **strictly excluded** from observed oxygen targets and covariates. For reference only, the modeled oxygen concentration agrees with observed exit hourly oxygen across 2985 overlapping hours at Pearson `r = 0.7449` and MAE `0.7483` mg/L.

Minor character encoding mojibake exists in raw Preore header unit strings (`ÂµS/cm`, `Â°C`), representing microsiemens per centimeter and degrees Celsius.

## Target Probe Selection and Canonical Hourly Alignment

Target probes are frozen before any modeling:

| Dataset | `site_id` | `cage_id` | `probe_id` | `oxygen_unit` | Selection Rationale |
| --- | --- | --- | --- | --- | --- |
| Preore | `PREORE` | `raceway_fem` | `preore_fem_exit_odo` | `mg/L` | Higher coverage than entrance (6,577 vs 6,141 raw rows; 3,275 vs 3,129 observed hours) and directly measures raceway outflow oxygen after fish respiration |
| Royer | `ROYER` | `raceway_out` | `royer_out_odo` | `mg/L` | Measured outlet probe (`OUT.csv`); inlet probe (`IN.csv`) retained as covariate `inlet_oxygen_value` |

Dynamic probe depth readings vary continuously with water level (`PREORE_FEM_EXIT-Depth` ranges from `-0.044` to `0.750` m; `PREORE_FEM_ENTRANCE-Depth` ranges from `-0.681` to `-0.032` m indicating negative pressure offset drift), and Royer provides no sensor depth. Therefore canonical `probe_depth_m` is set to `NaN` while measured dynamic depths are retained as `sensor_depth_m` and `inlet_sensor_depth_m` in `data/preore.parquet`.

### Completed Hour Binning and Timezone Rules

1. Preore raw timestamps carry explicit `+00:00` UTC offsets. Campaign 1 and Campaign 2 record simultaneous hourly ticks at `HH:00:00` (exit) and `HH:00:18` (entrance). Campaign 3 records every 20 minutes (exit at `:00:21`, `:20:21`, `:40:21`; entrance at `:05:04`, `:25:04`, `:45:04`).
2. Royer raw timestamps are naive local time in `Europe/Rome` (CEST, UTC+2 during July 2019, zero DST transitions inside the window). Localizing to `Europe/Rome` and converting to UTC matches Preore exactly.
3. All raw samples falling in `[t minus 1 h, t)` are aggregated to the completed hour ending at `time_utc = t` (`floor('h') + 1 h`), with `available_at_utc = time_utc` and `oxygen_available_at_utc = time_utc` when observed. This guarantees zero forward looking timestamp leakage across both 1 hour and 20 minute sampling regimes and keeps simultaneous entrance and exit readings paired in the exact same hour.
4. Missing oxygen hours remain `NaN` with `oxygen_observed = False` and `n_oxygen_samples = 0`. Zero interpolation, reconstruction, or synthetic filling is applied (`oxygen_reconstructed = False`, `is_synthetic = False` everywhere).

## Preore Coverage, Campaigns, Gaps, and Oxygen Statistics

![Preore daily coverage and hourly dissolved oxygen](figures/preore_coverage.png)

| Metric | Value |
| --- | ---: |
| Canonical table (`data/preore.parquet`) span (`time_utc`) | `2019-06-30 23:00:00+00:00` to `2020-09-08 11:00:00+00:00` |
| Raw exit sensor span | `2019-06-30 22:00:00+00:00` to `2020-09-08 10:00:21+00:00` |
| Total regular hourly rows | 10453 |
| Observed exit oxygen hours | 3275 (31.33 percent) |
| Missing exit oxygen hours | 7178 across 2 gap(s) |
| Longest contiguous gap | 4707 hours |
| Observed inlet oxygen hours | 3129 |
| Observed exit depth sensor hours | 2315 |
| Observed VAKI fish frame hours | 3979 (223051 fish detections) |
| Oxygen min / 1st / median / mean / 99th / max (mg/L) | 5.26 / 7.84 / 10.42 / 10.49 / 13.78 / 14.33 |
| Exit temperature range (C) | 3.20 to 20.97 |
| Exit salinity range (psu, freshwater) | 0.00 to 0.16 |

### Preore Monitoring Campaigns

| Campaign | Start (UTC) | End (UTC) | Observed Hours | Raw Samples | Samples per Hour | Min (mg/L) | Median (mg/L) | Max (mg/L) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Campaign 1 | `2019-06-30 23:00:00+00:00` | `2019-08-01 14:00:00+00:00` | 760 | 760 | [1] | 6.04 | 9.57 | 11.34 |
| Campaign 2 | `2019-11-12 14:00:00+00:00` | `2019-12-18 12:00:00+00:00` | 863 | 863 | [1] | 5.26 | 10.57 | 12.81 |
| Campaign 3 | `2020-07-01 16:00:00+00:00` | `2020-09-08 11:00:00+00:00` | 1652 | 4954 | [1, 3] | 6.81 | 10.83 | 14.33 |

### Preore Contiguous Gaps

| Gap Start (UTC) | Gap End (UTC) | Duration (hours) |
| --- | --- | ---: |
| `2019-12-18 13:00:00+00:00` | `2020-07-01 15:00:00+00:00` | 4707 |
| `2019-08-01 15:00:00+00:00` | `2019-11-12 13:00:00+00:00` | 2471 |

### Preore Low Oxygen Episode Counts

Threshold sensitivity is computed on observed hourly exit dissolved oxygen, using both the 7.0 mg/L trout welfare reference and the 5th and 10th percentiles of the first 60 percent chronological observed hours (1965 hours ending before `2020-07-15 22:00:00+00:00`). Missing hours break contiguous episodes.

| Threshold Definition | Threshold (mg/L) | Hours Below | Contiguous Episodes | Longest Episode (h) |
| --- | ---: | ---: | ---: | ---: |
| Trout reference | 7.00 | 10 | 10 | 1 |
| 5th percentile of dev 60 percent | 8.62 | 126 | 58 | 11 |
| 10th percentile of dev 60 percent | 9.06 | 282 | 101 | 15 |
| 5th percentile full observed | 8.78 | 164 | 75 | 11 |
| 10th percentile full observed | 9.17 | 325 | 107 | 16 |

## Royer and Pastres Coverage, Split, and Oxygen Statistics

![Royer and Pastres hourly inlet and outlet dissolved oxygen series](figures/royer_series.png)

| Metric | Value |
| --- | ---: |
| Canonical table (`data/royer.parquet`) span (`time_utc`) | `2019-07-02 23:00:00+00:00` to `2019-07-31 22:00:00+00:00` |
| Raw `OUT.csv` span (CEST, UTC+2) | `2019-07-03 00:00:00` to `2019-07-31 23:00:00` |
| Raw `OUT.csv` span (UTC) | `2019-07-02 22:00:00+00:00` to `2019-07-31 21:00:00+00:00` |
| Total regular hourly rows | 696 |
| Observed outlet oxygen hours | 696 (100.00 percent) |
| Missing hours / longest gap | 0 / 0 hours |
| Outlet oxygen min / 1st / median / mean / 99th / max (mg/L) | 6.16 / 7.40 / 9.60 / 9.54 / 10.71 / 10.89 |
| Inlet oxygen range (mg/L) | 6.01 to 10.20 |
| Outlet temperature range (C) | 11.54 to 20.75 |
| `VAKI_WEIGHT_g` range (g) | 1158.93 to 1334.25 |
| `LEO_BIOMASS_kg` range (kg) | 20464 to 21443 |

### Chronological 417 h Train / 279 h Test Split

| Split | Hours | Completed Hour Start (`time_utc`) | Completed Hour End (`time_utc`) |
| --- | ---: | --- | --- |
| Train | 417 | `2019-07-02 23:00:00+00:00` | `2019-07-20 07:00:00+00:00` |
| Test | 279 | `2019-07-20 08:00:00+00:00` | `2019-07-31 22:00:00+00:00` |

At the raw timestamp level, the test split begins at `2019-07-20 09:00:00` CEST (`2019-07-20 07:00:00+00:00` UTC).

### Royer Low Oxygen Episode Counts

Thresholds are computed strictly on the 417 hour train split (`5th percentile = 8.89` mg/L; `10th percentile = 9.12` mg/L) alongside the 7.0 mg/L trout reference.

| Threshold Definition | Threshold (mg/L) | Full (696 h): Hours / Episodes | Train (417 h): Hours / Episodes | Test (279 h): Hours / Episodes |
| --- | ---: | ---: | ---: | ---: |
| Trout reference | 7.00 | 5 / 5 | 0 / 0 | 5 / 5 |
| 5th percentile train | 8.89 | 98 / 40 | 21 / 10 | 77 / 30 |
| 10th percentile train | 9.12 | 150 / 46 | 42 / 19 | 108 / 27 |

## Data Quality Caveats and Anomalies

1. **Severe exit nitrate probe drift in Preore Campaign 3**: While `PREORE_FEM_ENTRANCE-NO3` remains stable between 0.90 and 4.59 mg/L across 2020 July to September, `PREORE_FEM_EXIT-NO3` drifts sharply upward to medians of 35.98, 200.52, and 173.83 mg/L with extreme spikes up to 1441.19 mg/L (1487 hours flagged `exit_no3_drift_gt_20`). Downstream models should inspect or exclude exit nitrate in Campaign 3 rather than trusting raw levels blindly.
2. **Short entrance nutrient spikes in November 2019**: `PREORE_FEM_ENTRANCE-NO3` reaches 391.68 mg/L (67 hours flagged `inlet_no3_spike_gt_20`) and `PREORE_FEM_ENTRANCE-NH4+` reaches 40.65 mg/L (2 hours flagged `inlet_nh4_spike_gt_5`), consistent with brief calibration or servicing transients.
3. **Abrupt single hour oxygen dips**: Both Preore (10 hours flagged `oxygen_step_gt_3`) and Royer (3 hours flagged `oxygen_step_gt_3`) contain sharp 1 hour drops exceeding 3.0 mg/L that rebound within the next hour (for example `2019-11-15 08:00` UTC at 5.26 mg/L returning to 9.26 mg/L, and `2019-07-20 09:00` UTC at 6.16 mg/L returning to 9.65 mg/L). All raw measured dips are preserved unaltered because they may reflect real feeding, crowding, or aeration interruptions.
4. **Exit depth sensor stops early**: `PREORE_FEM_EXIT-Depth.csv` ends at `2020-07-30 10:20:21+00:00`, coinciding with a 3.27 mg/L jump in exit oxygen between `10:40:21` and `11:00:21` UTC, suggesting probe handling or maintenance.
5. **Very few severe hypoxia events below 7.0 mg/L**: Across all 3,275 observed hours in Preore only 10 hours fall below 7.0 mg/L (none below 5.0 mg/L), and in Royer only 5 hours fall below 7.0 mg/L (all inside the 279 hour test split). Relative percentile thresholds provide denser evaluation support, while 7.0 mg/L remains scarce and high variance.
6. **Non overlapping campaigns and cross dataset identity**: Preore spans three discontinuous seasonal blocks separated by gaps of 2,471 hours and 4,707 hours, so rolling window models must respect campaign boundaries rather than spanning multi month gaps. Royer is an exact subset of Preore Campaign 1 and must not be counted as an independent second farm.
7. **Salinity and freshwater context**: Preore salinity ranges from 0.00 to 0.16 psu (freshwater), and Royer provides no salinity column. Oxygen values in both archives are concentration (`mg/L`), distinct from GIFAS percent saturation (`pct_sat`).
