# French Rainbow Trout Raceway Passive Pilot Protocol

## Purpose and Empirical Motivation

This protocol specifies a concrete, passive, non interfering pilot deployment for a French rainbow trout (*Oncorhynchus mykiss*) concrete raceway farm. It is designed directly around four empirical findings from our multi site benchmark (`reports/benchmark.md`, `reports/trout_benchmark.md`, and `reports/vision.md`):

1. **Inlet oxygen plus temperature materially improves raceway forecasting**: On Preore, adding causal inlet dissolved oxygen and temperature reduced `T1_28M` MAE by `0.0087 mg/L` at 1h (95 percent CI `[+0.0035, +0.0149]`) and `0.0393 mg/L` at 6h (CI `[+0.0160, +0.0654]`).
2. **Hourly cadence cannot catch sudden hypoxia spikes**: All 7 test episodes below `7.0 mg/L` across Preore and Royer were abrupt single hour drops exceeding `3.0 mg/L` yielding `0.0` raw recall for every 1 hour model. Higher cadence sampling (1 to 5 minutes) and valve or feeding event logs are essential.
3. **Daylight and turbidity create missing data bias**: In GIFAS marine sonar logs, missingness skewed heavily between day and night (`p < 0.001`), threatening non random missingness (MNAR). Consistent raceway lighting and infrared imaging are mandatory.
4. **Learned detection substantially outperforms classical vision**: Fine tuning `YOLOv8n` plus two stage `ByteTrack` improved held out cross camera F1 at IoU `0.50` by `3.83x` (`0.1326` to `0.5085`) and reduced count MAE by `46.3` percent (`55.12` to `29.62`), while revealing remaining occlusion and distant fish limits that require site calibration.

## Phase 1: Site Layout and Sensor Instrumentation

Select two adjacent, hydraulically comparable raceways (one primary monitored unit plus one shadow control unit for seasonal transfer checks). All sensors log strictly to a passive local edge gateway with zero write access to existing farm control PLCs.

### Required Instrumentation

| Sensor Channel | Placement | Target Unit | Cadence | Purpose |
| --- | --- | --- | --- | --- |
| Optical dissolved oxygen (outlet) | Raceway exit weir, mid water depth, away from screen biofilm | `mg/L` and `pct_sat` | 1 min raw, 5 min aligned | Primary forecast target and farm welfare metric |
| Optical dissolved oxygen (inlet) | Immediately downstream of intake mixing zone | `mg/L` and `pct_sat` | 1 min raw, 5 min aligned | Leading hydraulic covariate (`T1` and `T2`) |
| Water temperature (inlet and outlet) | Co located with both optical DO probes | `C` | 1 min raw, 5 min aligned | Solubility and metabolic rate forcing |
| Raceway discharge flow meter | Intake channel weir or ultrasonic clamp on | `L/s` | 1 min raw, 5 min aligned | Residence time and oxygen mass balance |
| Feeder controller log | Passive serial or dry contact tap | `kg/event` plus UTC timestamp | Event based | Explains post feeding respiratory oxygen drops |
| Aerator and LOX valve state | Passive current clamp or relay status tap | binary plus duty cycle | 1 min | Separates natural hypoxia from actuator recovery |
| Optional pH and turbidity | Outlet station | `pH`, `NTU` | 5 min | Confounder control and camera quality stratification |

### Time Synchronization and Hygiene Rules

1. Run an NTP client pinned to a local GPS or LAN Stratum 1 server on the edge gateway; store all timestamps explicitly in UTC (`YYYY-MM-DDTHH:MM:SSZ`) with monotonic `available_at_utc` recorded on ingestion.
2. Perform weekly probe wiping and two point air saturated calibration checks, recording exact maintenance windows in a structured JSON log so cleaning transients are flagged rather than silently deleted.
3. Preserve raw missing readings as `NaN` with `oxygen_observed = False` and zero interpolation. Flag extreme step jumps (`> 3.0 mg/L` per hour) and chemical probe drift (analogous to Preore Campaign 3 exit nitrate drift reaching `1,441.19 mg/L`) automatically.
4. Compute all rolling averages and lags strictly over completed intervals `[t minus dt, t)` aligned to `time_utc = t`.

## Phase 2: Camera Setup and Spatial Calibration

Install two pairs of IP68 waterproof global shutter cameras (25 to 30 fps capability, recorded at 1 to 2 fps for continuous behavioral feature extraction with 10 second high rate bursts during feeding or oxygen drops):

| Camera | Mounting Position | Field of View | Rationale |
| --- | --- | --- | --- |
| Cam A (Inlet overhead) | Rigid gantry 2.0 to 2.5 m above water surface | Inlet third plus mixing plume | Captures inlet crowding before outlet DO crashes |
| Cam B (Outlet overhead) | Rigid gantry 2.0 to 2.5 m above water surface | Outlet third plus screen | Captures surface gasping and screen pinning |
| Cam C (Angled side or submerged) | Raceway wall bracket, 30 to 45 deg pitch | Water column cross section | Disambiguates surface versus bottom occupancy |

### Calibration and Illumination Plan

1. **Checkerboard homography calibration**: Prior to stocking or during low turbidity maintenance, capture a rigid waterproof checkerboard floating at water level across 9 grid positions per camera. Compute intrinsic distortion removal and pixel to metre planar homography matrices so every bounding box center maps directly to raceway coordinates `(x_m, y_m)` rather than uncalibrated pixels.
2. **Active lighting and near IR plan**: Mount diffused 850 nm near IR illuminators angled at 45 degrees (minimizing specular glare and fish phototaxis) to maintain continuous 24 hour visibility. Track frame luminance and Laplacian blur variance continuously to quantify any residual day versus night missingness via Fisher exact test.
3. **Glare and polarization**: Fit circular polarizing filters on overhead lenses and add matte sun hoods to eliminate midday surface sky reflections.
4. **Site specific detector fine tuning**: Annotate 150 to 250 local raceway frames across day, night IR, feeding, clear water, and high turbidity conditions before freezing detector weights. Keep at least two distinct recording days strictly untouched for final held out vision testing.

## Phase 3: Extracted Behavioral Features

Run `YOLOv8n` fine tuned on local raceway frames paired with two stage `ByteTrack` association (configured for continuous video at 2 to 5 fps to obtain valid cross frame tracking metrics including IDF1, which could not be scored on BoostCompTrack sparse snapshots). Aggregate per frame detections into strictly causal 5 minute completed bins:

| Feature Name | Definition (Calibrated Raceway Space) | Biological Hypothesis | Key Engineering Caveat |
| --- | --- | --- | --- |
| `inlet_crowding_index` | `(n_inlet_third minus n_outlet_third) / max(n_inlet_third, n_outlet_third)` | Trout crowd oxygenated inflow before outlet DO drops | Requires verified flow direction sign per camera |
| `spatial_entropy` | Normalized Shannon entropy over 3x3 raceway spatial grid (`0` to `1`) | Stress collapses normal uniform cruising into tight clusters | Sensitive to feeding pellet dispersion timing |
| `surface_zone_share` | Fraction of tracked fish in upper water column third (angled camera) | Severe hypoxia triggers aquatic surface respiration | Needs angled camera; overhead view alone conflates depth |
| `school_dispersion_norm` | Mean nearest neighbor distance divided by raceway width | Tightening indicates alarm or hypoxia crowding | Biased downward when distant small fish are occluded |
| `optical_flow_burst_velocity` | 95th percentile Farneback flow inside fish boxes (`m/s` after homography) | Pre hypoxia agitation or burst swimming spikes | Flag high flow frames caused by aeration bubbles |
| `feeding_cessation_score` | Ratio of post feed motion burst to trailing 14 day feeding baseline | Early anorexia precedes sublethal stress episodes | Must condition on logged feeder event timestamps |

Note on tracking continuity: BoostCompTrack evaluation proved that `YOLOv8n` plus `ByteTrack` jumped from `0.0516` to `0.4405` recall on occluded fish (`8.5x`), yet small distant fish recall remained `0.1729` and turbidity still elevated count MAE (`39.75` vs `19.50` in higher contrast). Consequently, `visible_count` must **never** be treated as total stock biomass, and every camera frame must output a quality mask (`turbidity_std`, `occlusion_frac`, `glare_pct`).

## Phase 4: Pre Registered Statistical Design

Freeze all splits, covariates, thresholds, and decision rules **prior to inspecting any test split outcomes**:

1. **Primary hypothesis**: Does adding causal vision behavioral features (`T2`) reduce dissolved oxygen forecast MAE compared to an identical model using only sensor, flow, feeding, and actuator logs (`T1`)?
2. **Primary horizon and cadence**: Evaluate at `15 min`, `30 min`, `60 min`, and `180 min` ahead on completed 5 minute bins, with `30 min` as the primary operational decision horizon (and `60 min` reported for continuity with GIFAS and Preore).
3. **Causal embargo splits**: Chronological `60 / 20 / 20` split (`dev`, `val`, `test`) over unique observed UTC bins with strict target embargo so zero `dev` targets cross into `val` and zero `val` targets cross into `test`. Reserve `test` strictly untouched until final reporting.
4. **Model suite**: Include Persistence (`P`), Direct OLS (`OLS`), residual target XGBoost (`X_res`, `X+_res`), dual branch `AquaPatch`, and zero shot `Timestral-28M` (`T0_28M`, `T1_28M`, `T2_28M`) with identical pinned SHA revisions.
5. **Statistical decision rule**: Compute paired `delta_MAE = MAE(T1_28M) minus MAE(T2_28M)` using moving block bootstrap (`2,000` resamples, seed `42`, lag autocorrelation selected block length). Declare **positive** only if the 95 percent CI lies strictly above zero across at least `8` independent temporal blocks; **negative** if strictly below zero; otherwise **inconclusive**.
6. **Early warning evaluation**: Derive `p05` and `p10` thresholds strictly on `dev` plus `val`, alongside fixed welfare references (`7.0 mg/L` stress watch and `5.5 mg/L` critical threshold). Score event recall, pre onset recall, false alerts per day, mean warning lead time, and matched `<= 1.0` false alert per day budget recall.
7. **Minimum sample and episode budget**: Based on Preore (25 episodes at `p10` over 27 days, only 2 episodes below `7.0 mg/L`) and GIFAS (`200` paired hours yielding inconclusive 1h CIs), collect at least **90 continuous days** across summer warm water months (targeting `>= 2,000` paired camera plus oxygen hours, `>= 30` independent temporal blocks, and `>= 15` distinct low oxygen excursions below `7.5 mg/L` or `>= 5` controlled natural dips below `7.0 mg/L`). Do **not** induce artificial hypoxia to generate events.

## Phase 5: Safety Isolation and Governance

1. **Passive read only deployment**: The pilot system operates strictly in shadow mode. Zero alerts drive automated LOX valves, aerators, feeders, or PLC interlocks during the pilot phase.
2. **Existing farm alarms remain authoritative**: Farm staff continue responding solely to existing certified oxygen probes and hardware backup alarms. Pilot dashboards carry an explicit banner stating research shadow status.
3. **Failure handling and uptime monitoring**: Dead sensor or camera watchdog notifications go exclusively to the research engineering team, never suppressing or crowding out operational farm alarm channels.
4. **Data retention and auditability**: Maintain SHA256 manifests for raw video clips, sensor CSVs, calibration checkerboards, model checkpoints, and prediction parquet outputs so every decision statistic remains fully reproducible.

## Phase 6: Go or No Go Readiness Checklist

| Gate | Requirement | Verification Artifact |
| --- | --- | --- |
| G1 | Passive tap verified with zero PLC write path | Electrical schematic and farm manager sign off |
| G2 | NTP UTC drift `< 1 s` across gateway and cameras | Edge clock audit log over 7 days |
| G3 | Optical probes calibrated and inlet/outlet co aligned | Weekly calibration JSON plus probe QC report |
| G4 | Checkerboard homography RMS error `< 0.03 m` | Per camera calibration report and overlay check |
| G5 | Night IR missingness differential `< 10` percentage points | Day vs night Fisher exact diagnostic |
| G6 | Local `YOLOv8n` plus `ByteTrack` held out F1 `>= 0.70` and IDF1 `>= 0.65` | Continuous 5 fps held out video eval report |
| G7 | Pre registered split boundaries and bootstrap script frozen | Versioned config YAML plus SHA256 manifest |
| G8 | Minimum `90` day summer collection completed with `>= 15` excursions | Audit summary and decision memo |
