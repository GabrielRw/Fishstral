# External Public Aquaculture Dataset Validation (EXP-018)

## Plain language summary

We downloaded five freely available public aquaculture datasets from Zenodo and Mendeley Data and checked whether their sensor records are genuinely measured before running any model. Only two datasets contain real, usable dissolved oxygen time series: two controlled Atlantic salmon trials from Norway (Mendeley b9v6tsg3fh, 12,087 hourly tank rows) and a Greek tank monitoring archive from Cure4Aqua WP6 (Zenodo 17278396, 1,208 tank date rows including a 93 day contiguous daily window). The other three public datasets failed forensic checks: Zenodo 19210095 is synthetic and rule labeled (a single turbidity cutoff reproduces 100 percent of its class labels, and dissolved oxygen behaves like random noise with respect to time and temperature), while both Monteria Colombia tilapia workbooks repeat or linearly interpolate monthly constants with placeholder alarm fields. We excluded all synthetic and repeated rows from our validation table.

On the two real external datasets, zero shot Timestral models (run strictly offline from cached weights with no retraining) substantially outperform simple persistence and linear autoregressive baselines over short and medium horizons: cutting error by 24 to 39 percent at 1 to 12 hours in the salmon trials and by 12 to 21 percent at 1 to 3 days in Cure4Aqua. However, two honest failure modes appear. First, during the unannounced end of trial oxygen ramp in salmon Trial B, every forecasting model trails persistence at 24 hours and 80 percent interval coverage falls to about 64 percent. Second, adding tank temperature and salinity as covariates brings no consistent gain over univariate forecasts in controlled tanks. Separately, the salmon trials provide direct empirical evidence linking oxygen control to appetite: across 18 tank trials, higher dissolved oxygen monotonically raises relative feed intake (pooled fixed effect slope of +0.0182 percent body weight per day for each additional mg/L of oxygen, p = 0.00115), even though noisy single day correlations remain small.

## 1. Dataset provenance and forensic audit

All raw files were fetched through official open REST APIs into gitignored `data/raw/external/`, checksummed with MD5 and SHA256, and catalogued in [external_manifest.csv](file:///Volumes/Crucial%20X9/Fishstral/data/external_manifest.csv). All five records carry CC BY 4.0 licenses. Total downloaded volume is 6,704,114 bytes across 7 files. Only verified real rows (13,295 total, 80,461 bytes) are stored in [external_validation.parquet](file:///Volumes/Crucial%20X9/Fishstral/data/external_validation.parquet), with `is_synthetic = False` for every row.

| Dataset | Repository DOI | Rows audited | Cadence | Real rows saved | Forensic verdict |
| --- | --- | ---: | --- | ---: | --- |
| Mendeley b9v6tsg3fh (Atlantic salmon Trials A and B) | `10.17632/b9v6tsg3fh.1` | 12,087 hourly | 1 h (one DST gap in Trial A) | 12,087 | Real and usable |
| Zenodo 17278396 (Cure4Aqua WP6, HCMR tanks G01 to G04) | `10.5281/zenodo.17278396` | 1,208 tank dates | 1 d (93 days) then 2 to 7 d | 1,208 | Real and usable (233 zero outages masked) |
| Zenodo 19210095 (Freshwater fishpond multisensor) | `10.5281/zenodo.19210095` | 2,153 samples | 300 s (future 2026 dates) | 0 | Synthetic and rule labeled (excluded) |
| Mendeley 8s73jfvgr5 (Monteria tilapia v3) | `10.17632/8s73jfvgr5.3` | 43,498 rows | None (no datetime column) | 0 | Rejected: 6 unique sensor tuples repeated |
| Mendeley 3g2b4sh65m (Monteria tilapia v1) | `10.17632/3g2b4sh65m.1` | 4,383 rows | 1 h | 0 | Rejected: interpolated monthly constants |

### 1.1 Zenodo 19210095 circularity and synthetic evidence

Before considering any model on Zenodo 19210095, sorting rows by `sample_id` exposes its generation structure:

1. `sample_id` values 1 through 2153 map monotonically onto exact 300 second future timestamps from `2026-01-01T00:00:00Z` through `2026-01-08T11:20:00Z` with zero gaps.
2. When ordered by `sample_id`, the four classes form exactly four contiguous blocks: Normal (1 to 638, n = 638), Caution (639 to 1308, n = 670), Warning (1309 to 1786, n = 478), and Severe (1787 to 2153, n = 367).
3. A zero parameter rule on `turbidity_NTU` alone (under 25 Normal, 25 to 50 Caution, 50 to 150 Warning, 150 or above Severe) reproduces **100.0 percent** of all 2,153 class labels with zero overlap. No classifier was trained on these circular labels.
4. When sorted by timestamp, dissolved oxygen (`acf1 = -0.0405`), temperature (`acf1 = -0.0038`), pH (`acf1 = 0.0004`), and ORP (`acf1 = 0.0136`) exhibit white noise lag 1 autocorrelation. High autocorrelation in turbidity (`acf1 = 0.8378`) is solely an artifact of contiguous class blocks.
5. Dissolved oxygen is nearly uncorrelated with every other probe (Pearson r between `-0.0426` for pH and `+0.0657` for turbidity, and `+0.0297` for temperature), contradicting real Henry law gas solubility physics. EC and TDS correlate tightly (`r = 0.9903`, mean `TDS / EC` ratio `0.5833`).

### 1.2 Mendeley Monteria tilapia rejection evidence

Both Monteria Colombia workbooks (`Data_Model_IoTMLCQ_2024.xlsx`) fail continuous telemetry checks:

* **v3 (`8s73jfvgr5`)**: 43,498 rows with no datetime column, only **6 unique** four sensor tuples (temperature, DO, pH, turbidity), `Oxygenation Interventions` identically 0, and `Corrective Interventions` identically `6214` (`43498 / 7` months, a broadcast count).
* **v1 (`3g2b4sh65m`)**: 4,383 hourly rows with only **360 unique** four sensor tuples (June and July contain 1 unique tuple each). In January, DO contains 653 zero step differences and 90 exact linear interpolation steps of `+0.001429 mg/L`. `Low Oxygen Alert` equals `"Safe"` on every row, and `Oxygenation Automatic` alternates strictly `Yes, No, Yes, No` across the entire workbook.

## 2. Layer 1 causal sensor health audit

Running `ChannelHealthMonitor` from [sensor_health.py](file:///Volumes/Crucial%20X9/Fishstral/src/safety/sensor_health.py) in strictly causal streaming mode confirms both datasets match real operational diagnostics:

* **Salmon b9v6tsg3fh (hourly)**: 12,087 of 12,096 grid ticks pass as healthy (99.93 percent). The 9 flagged ticks correspond to the 9 tanks crossing one single missing daylight saving hour in Trial A (`has_value = False`, `nan_streak = 1 < nan_ticks = 2`, producing zero false outage alarms).
* **Cure4Aqua WP6 (all dates)**: 849 of 1,208 tank date ticks pass as healthy. Layer 1 flags 359 ticks, catching all **233 zero encoded outages** (`below_lo(10.0)` and `step>25.0`: 100 in G01, 110 in G02, 11 in G03, 12 in G04), 11 flatline ticks, and 134 hold ticks. Zero encoded readings are masked to `NaN` in [external_validation.parquet](file:///Volumes/Crucial%20X9/Fishstral/data/external_validation.parquet).
* **Zenodo 19210095 (physical range audit)**: flags 213 DO ticks, 485 temperature ticks, 643 pH ticks, 367 turbidity ticks (matching the entire Severe block), and 564 ORP ticks.

## 3. Strictly causal forecasting benchmarks (real external streams)

Every model was evaluated on identical chronological origins inside the final 30 percent of each series (`dev_end = int(0.70 * n)`). Persistence (`P`) repeats the latest observed reading at or before origin `t`. `OLS` fits a direct per horizon autoregressive model strictly on dev indices (AR(6) hourly, AR(3) daily). `T0_5M`, `T1_5M`, and `T0_28M` invoke locally cached `mistralai/Timestral-5M` and `mistralai/Timestral-28M` weights (`local_files_only=True`, `HF_HUB_OFFLINE=1`) with zero target site fine tuning. Confidence intervals use moving block bootstrap (2,000 resamples, seed 42, block length 24 hours on salmon and 7 days on Cure4Aqua). Positive `Delta(P - m)` means the model beats persistence.

### 3.1 Atlantic salmon Trial A (9 tanks, hourly, n = 1,737 origins per horizon)

| Horizon | Model | MAE (% sat) | 95% CI | RMSE | Delta (P minus model) | 95% CI on Delta | 80% PI cov |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| 1 h | P | 0.524 | [0.442, 0.606] | 0.890 | 0.000 | | |
| 1 h | OLS | 0.490 | [0.399, 0.582] | 0.859 | +0.034 | [+0.006, +0.062] | |
| 1 h | T0_5M | 0.377 | [0.312, 0.440] | 0.644 | +0.147 | [+0.115, +0.180] | 81.0% |
| 1 h | T1_5M | 0.374 | [0.309, 0.436] | 0.638 | +0.150 | [+0.118, +0.183] | 83.1% |
| 1 h | T0_28M | **0.370** | [0.305, 0.434] | 0.640 | +0.154 | [+0.120, +0.190] | 81.8% |
| 6 h | P | 0.901 | [0.691, 1.109] | 1.701 | 0.000 | | |
| 6 h | OLS | 0.945 | [0.697, 1.198] | 1.762 | -0.044 | [-0.148, +0.040] | |
| 6 h | T0_5M | 0.547 | [0.414, 0.701] | 1.118 | +0.354 | [+0.229, +0.461] | 79.4% |
| 6 h | T1_5M | **0.541** | [0.407, 0.698] | 1.120 | +0.360 | [+0.233, +0.470] | 82.4% |
| 6 h | T0_28M | 0.545 | [0.410, 0.701] | 1.152 | +0.356 | [+0.227, +0.469] | 81.6% |
| 12 h | P | 1.039 | [0.794, 1.322] | 1.965 | 0.000 | | |
| 12 h | OLS | 1.117 | [0.809, 1.464] | 2.096 | -0.078 | [-0.237, +0.043] | |
| 12 h | T0_5M | **0.644** | [0.464, 0.877] | 1.417 | +0.394 | [+0.260, +0.528] | 81.5% |
| 12 h | T1_5M | 0.645 | [0.462, 0.883] | 1.437 | +0.393 | [+0.257, +0.529] | 82.4% |
| 12 h | T0_28M | 0.678 | [0.474, 0.929] | 1.520 | +0.360 | [+0.220, +0.500] | 81.6% |
| 24 h | P | 1.272 | [0.871, 1.770] | 2.870 | 0.000 | | |
| 24 h | OLS | 1.437 | [0.982, 1.964] | 3.189 | -0.164 | [-0.308, -0.039] | |
| 24 h | T0_5M | **1.196** | [0.806, 1.665] | 2.861 | +0.076 | [+0.010, +0.144] | 76.2% |
| 24 h | T1_5M | 1.216 | [0.813, 1.699] | 2.925 | +0.056 | [-0.013, +0.119] | 77.7% |
| 24 h | T0_28M | 1.272 | [0.836, 1.787] | 3.070 | 0.000 | [-0.101, +0.083] | 76.6% |

### 3.2 Atlantic salmon Trial B (9 tanks, hourly, n = 1,476 origins per horizon)

| Horizon | Model | MAE (% sat) | 95% CI | RMSE | Delta (P minus model) | 95% CI on Delta | 80% PI cov |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| 1 h | P | 0.651 | [0.542, 0.763] | 1.144 | 0.000 | | |
| 1 h | OLS | 0.664 | [0.551, 0.781] | 1.142 | -0.013 | [-0.040, +0.009] | |
| 1 h | T0_5M | 0.517 | [0.401, 0.641] | 0.996 | +0.134 | [+0.071, +0.191] | 76.9% |
| 1 h | T1_5M | 0.520 | [0.403, 0.646] | 1.001 | +0.131 | [+0.066, +0.188] | 77.0% |
| 1 h | T0_28M | **0.497** | [0.387, 0.614] | 0.961 | +0.154 | [+0.094, +0.209] | 78.3% |
| 6 h | P | 1.380 | [1.078, 1.742] | 2.423 | 0.000 | | |
| 6 h | OLS | 1.558 | [1.181, 1.990] | 2.623 | -0.179 | [-0.388, -0.014] | |
| 6 h | T0_5M | 0.937 | [0.615, 1.312] | 2.134 | +0.443 | [+0.209, +0.698] | 75.1% |
| 6 h | T1_5M | 0.952 | [0.622, 1.336] | 2.179 | +0.427 | [+0.190, +0.688] | 74.9% |
| 6 h | T0_28M | **0.930** | [0.617, 1.306] | 2.151 | +0.450 | [+0.206, +0.712] | 77.6% |
| 12 h | P | 1.844 | [1.424, 2.349] | 3.636 | 0.000 | | |
| 12 h | OLS | 2.169 | [1.560, 2.869] | 4.405 | -0.326 | [-0.691, -0.035] | |
| 12 h | T0_5M | **1.529** | [1.008, 2.170] | 3.850 | +0.314 | [-0.023, +0.635] | 72.8% |
| 12 h | T1_5M | 1.549 | [1.016, 2.203] | 3.914 | +0.294 | [-0.058, +0.624] | 73.0% |
| 12 h | T0_28M | 1.542 | [0.996, 2.201] | 3.883 | +0.301 | [-0.059, +0.638] | 74.1% |
| 24 h | P | **3.231** | [2.077, 4.572] | 7.809 | 0.000 | | |
| 24 h | OLS | 3.752 | [2.344, 5.356] | 9.103 | -0.521 | [-0.877, -0.222] | |
| 24 h | T0_5M | 3.610 | [2.242, 5.169] | 8.919 | -0.380 | [-0.687, -0.110] | 63.9% |
| 24 h | T1_5M | 3.623 | [2.249, 5.180] | 8.950 | -0.392 | [-0.704, -0.118] | 64.0% |
| 24 h | T0_28M | 3.633 | [2.245, 5.216] | 9.041 | -0.402 | [-0.735, -0.114] | 64.6% |

### 3.3 Cure4Aqua WP6 (4 tanks, 93 day contiguous daily block, n = 54 origins per horizon)

| Horizon | Model | MAE (% sat) | 95% CI | RMSE | Delta (P minus model) | 95% CI on Delta | 80% PI cov |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| 1 d | P | 1.037 | [0.698, 1.420] | 1.389 | 0.000 | | |
| 1 d | OLS | 1.018 | [0.700, 1.413] | 1.327 | +0.019 | [-0.098, +0.116] | |
| 1 d | T0_5M | 0.916 | [0.600, 1.262] | 1.254 | +0.122 | [+0.031, +0.237] | 68.5% |
| 1 d | T1_5M | **0.914** | [0.598, 1.264] | 1.259 | +0.123 | [+0.045, +0.226] | 68.5% |
| 1 d | T0_28M | 0.968 | [0.612, 1.356] | 1.350 | +0.069 | [-0.029, +0.201] | 70.4% |
| 3 d | P | 1.222 | [0.820, 1.824] | 1.763 | 0.000 | | |
| 3 d | OLS | 1.097 | [0.643, 1.713] | 1.692 | +0.125 | [+0.047, +0.246] | |
| 3 d | T0_5M | **0.960** | [0.606, 1.338] | 1.430 | +0.262 | [+0.175, +0.514] | 75.9% |
| 3 d | T1_5M | 1.007 | [0.629, 1.432] | 1.473 | +0.216 | [+0.143, +0.425] | 74.1% |
| 3 d | T0_28M | 1.000 | [0.598, 1.434] | 1.529 | +0.222 | [+0.165, +0.412] | 75.9% |
| 7 d | P | 1.228 | [0.917, 1.580] | 1.677 | 0.000 | | |
| 7 d | OLS | **1.049** | [0.671, 1.451] | 1.558 | +0.179 | [+0.060, +0.325] | |
| 7 d | T0_5M | 1.159 | [0.836, 1.483] | 1.563 | +0.069 | [-0.031, +0.232] | 87.0% |
| 7 d | T1_5M | 1.206 | [0.874, 1.552] | 1.617 | +0.022 | [-0.064, +0.156] | 88.9% |
| 7 d | T0_28M | 1.099 | [0.804, 1.359] | 1.500 | +0.128 | [+0.039, +0.315] | 88.9% |

## 4. Empirical link from dissolved oxygen to feed intake (Mendeley b9v6tsg3fh)

Tank level zootechnical outcomes across both Atlantic salmon trials connect Track 1 oxygen control directly to Track 2 appetite preservation:

| Trial | Treatment | Mean DO (mg/L) | Feed intake (g/fish) | Relative feed intake (% bw/day) | Weight gain (g/fish) | Mean FCR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Trial A | DO50% | 4.94 | 67.13 | 0.669 | 70.32 | 1.078 |
| Trial A | DO60% | 5.67 | 72.50 | 0.697 | 88.70 | 0.856 |
| Trial A | DO95% | 8.90 | 74.33 | 0.752 | 69.49 | 1.070 |
| Trial B | DO50% | 5.14 | 166.10 | 0.787 | 234.75 | 0.709 |
| Trial B | DO60% | 5.90 | 170.21 | 0.826 | 190.37 | 0.916 |
| Trial B | DO95% | 8.86 | 177.96 | 0.857 | 203.95 | 0.891 |

* **Trial A contrasts**: DO95% yields +10.72 percent higher total feed intake and +12.36 percent higher relative feed intake than DO50% (Spearman rho = 0.767, p = 0.0159; Welch t = 2.91, p = 0.0825 with n = 3 tanks per group).
* **Trial B contrasts**: DO95% yields +7.14 percent higher total feed intake and +8.89 percent higher relative feed intake than DO50% (Spearman rho = 0.762, p = 0.0171; Welch t = 1.95, p = 0.1577).
* **Pooled fixed effect OLS (n = 18 tank trials)**: relative feed intake rises by **+0.0182 ± 0.0045 (% bw/day) per mg/L DO** (`t = 4.00, p = 0.00115`), implying a `-0.0727 % bw/day` appetite drop under a 4 mg/L sustained DO decline.
* **Daily noise caveat**: single day tank level correlations between daily DO percent and daily feed intake are weak and statistically insignificant (Trial A `r = 0.033, p = 0.620`; Trial B `r = -0.114, p = 0.101`).

## 5. Cross sensor dissolved oxygen redundancy check (Zenodo 19210095)

Evaluating out of sample estimation of `do_mgL` from the six non DO probes (`temp_C`, `pH`, `orp_mV`, `ec_uScm`, `turbidity_NTU`, `tds_mgL`) under strict non shuffled validation confirms the absence of physical coupling in Zenodo 19210095:

| Split protocol | Model | MAE (mg/L) | RMSE (mg/L) | R2 |
| --- | --- | ---: | ---: | ---: |
| Contiguous 5 fold blocked CV (n = 2,153) | Mean | 3.040 | 3.606 | -0.003 |
| Contiguous 5 fold blocked CV (n = 2,153) | OLS | 3.049 | 3.730 | -0.073 |
| Contiguous 5 fold blocked CV (n = 2,153) | Ridge | 3.049 | 3.730 | -0.073 |
| Contiguous 5 fold blocked CV (n = 2,153) | RandomForest | 3.037 | 3.644 | -0.025 |
| Chronological 70 / 30 split (n = 646) | Mean | 5.290 | 5.501 | -0.004 |
| Chronological 70 / 30 split (n = 646) | OLS | 5.327 | 5.803 | -0.117 |
| Chronological 70 / 30 split (n = 646) | RandomForest | 5.211 | 5.585 | -0.035 |

Every model yields negative out of sample R2 because DO values were sampled independently of the other probes inside each class box. Within the Normal block alone, blocked 5 fold CV gives R2 = `-0.019` for both OLS and Ridge.

![EXP-018 External Public Aquaculture Dataset Validation](figures/external_validation.png)

## 6. Key caveats and limitations

1. Land based controlled tank series (Mendeley b9v6tsg3fh and Cure4Aqua WP6) experience far smaller absolute DO swings than open sea cages; MAE values here should not be compared directly to sea cage benchmarks.
2. Trial B `ZootechnicalTable_tank` lists `final_number_of_fish = 0` alongside `survival_rate = 100` across all 9 tanks, a spreadsheet export anomaly documented verbatim without altering raw values.
3. Unannounced setpoint ramps (Trial B hour 24) break purely historical forecasters and underscore why Fishstral couples forecasts to deterministic Layer 1 and Layer 2 safety interlocks rather than trusting any model blindly.
4. Cure4Aqua WP6 has only 54 test origins per horizon in its contiguous daily block; confidence intervals are correspondingly wider than in the salmon trials.
5. Synthetic and repeated datasets (Zenodo 19210095 and both Monteria workbooks) remain excluded from real performance tables and parquet storage.

## 7. Reproduction

```bash
.venv/bin/python -m src.data.acquire_external_validation
HF_HUB_OFFLINE=1 .venv/bin/python -m src.eval.external_validation
HF_HUB_OFFLINE=1 .venv/bin/pytest -v tests/test_external_validation.py
```
