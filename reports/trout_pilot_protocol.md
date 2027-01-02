# Dual Track French Rainbow Trout Raceway Passive Pilot Protocol

## Plain language summary

This protocol lays out how to safely test Fishstral on a real French rainbow trout raceway without touching or risking existing farm alarms. It puts industrial optical probes, discharge flow, feeder taps, and aerator or LOX switches on a read only edge computer alongside calibrated overhead and angled cameras for at least `90` summer days. The honest catch is that none of our offline logs or replays count as live validation, so all `11` readiness gates (`G1` through `G11`, including multi day camera baselines and cross tank feeding tests) must pass before any operator advisory step is even reviewed.

## Purpose and Dual Track Architecture

This protocol defines a passive, read only, non interfering pilot deployment for a French rainbow trout (*Oncorhynchus mykiss*) concrete raceway farm. It operationalizes the **Dual Track Architecture** established in `reports/decision_memo.md`:

* **Track 1 (Sensor first short horizon oxygen control)**: Captures hydraulic inertia, inlet and outlet dissolved oxygen, water temperature, discharge flow, feeding timestamps, and aerator or LOX valve state at 1 to 5 minute UTC cadence to forecast routine oxygen trends and trigger advisory early warnings.
* **Track 2 (School level camera intelligence for what probes miss)**: Runs calibrated overhead feeding and angled raceway cameras continuously with `YOLOv8n + ByteTrack` and lightweight motion features to detect feeding cessation, sudden agitation, surface crowding, and inlet piling that isolated water probes cannot observe.

Every empirical requirement below traces directly to observed Fishstral findings:

1. **Inlet oxygen and temperature improve raceway forecasts at every horizon**: On Preore 20 min, `T1_28M` achieved `0.1918 mg/L` MAE at 20 min and beat univariate `T0_28M` with strictly positive 95 percent CIs across 20 to 180 min (`+0.0053` to `+0.0608 mg/L`). Meanwhile `Timestral 5M` statistically tied `28M` (`+0.0029 mg/L`, `inconclusive`) in half the CPU runtime (`37.49` s vs `78.19` s).
2. **Abrupt daytime operational shocks defeat oxygen history alone**: Severe drops below `7.0 mg/L` scored **`0.0` percent pre onset recall** even at 20 minute cadence (0 of 6 episodes on Preore 20 min; 0 of 7 across hourly Preore and Royer). Sub 5 minute sampling plus passive feeder, flow, and valve logs are mandatory to attribute and detect shocks.
3. **Industrial optical probes are mandatory**: On Oman IoT 5 min, low cost analog galvanic sensor noise (`MAD sigma 0.583 mg/L`, `4.9x` Preore) prevented reliable hypoxia alerting. Only industrial optical DO probes support short horizon control.
4. **Offline replay and fault injection require live passive gating**: Both the aeration trigger replay (`is_offline_replay: true`, `38.5` percent median / `100.0` percent `q10` preemption at `9.63 mg/L`) and continuous camera fault injection (`is_offline_fault_injection: true`) are offline studies, never closed loop validation.
5. **Short camera baselines trigger drift false alarms**: A 20 second normal sea cage baseline produced **`11 / 20` raw MAD false alarms (`55.0` percent)** versus **`0 / 20` for `IsolationForest` alone** and `2 / 20` (`10.0` percent) with 3 second persistence. Production monitoring requires multi day baselines and persistence filtering.
6. **Same tank feeding accuracy is an upper bound**: UFFIA feeding clips share one fixed overhead indoor tank within 7 minutes on June 24, 2022 (`RandomForest` `0.7917` acc, `0.9375` cessation AUROC at `6.72x` real time CPU). Cross tank evaluation must be designed upfront.

Note on provenance honesty: Royer and Pastres (`Zenodo 7309038`) is a strict 696 hour subset of Preore Campaign 1 and never serves as an independent farm benchmark.

## Track 1: Sensor First Raceway Instrumentation

Select two adjacent, hydraulically comparable concrete raceways (one primary monitored unit plus one shadow control unit). Log strictly to a passive local edge gateway with zero write access to existing farm control PLCs.

### Required Track 1 Sensor Channels

| Channel | Placement | Unit | Cadence | Operational Role |
| --- | --- | --- | --- | --- |
| Optical DO (outlet) | Exit weir, mid depth, clear of screen biofilm | `mg/L` and `pct_sat` | 1 min raw, 5 min aligned | Primary forecast target and welfare metric |
| Optical DO (inlet) | Downstream of intake mixing zone | `mg/L` and `pct_sat` | 1 min raw, 5 min aligned | Leading hydraulic covariate (`T1` and `T2`) |
| Water temperature (inlet and outlet) | Co located with both optical DO probes | `C` | 1 min raw, 5 min aligned | Solubility and metabolic rate forcing |
| Raceway discharge flow | Intake weir or ultrasonic clamp on meter | `L/s` | 1 min raw, 5 min aligned | Residence time and oxygen mass balance |
| Feeder controller timestamps | Passive serial or dry contact tap | `kg` event plus UTC | Event driven | Attributes post feeding respiratory drops |
| Aerator and LOX valve state | Passive current clamp or relay tap | binary plus duty cycle | 1 min | Separates natural hypoxia from actuation |
| Optional pH, `NH4+`, turbidity | Outlet station | `pH`, `mg/L`, `NTU` | 5 min | Confounder control and camera QC strata |

### Time Synchronization and Data Hygiene Rules

1. **NTP synced UTC clock**: Pin edge gateway and all cameras to a local GPS or LAN Stratum 1 NTP server. Record timestamps strictly in UTC (`YYYY-MM-DDTHH:MM:SSZ`) with monotonic `available_at_utc` captured on ingest. Keep drift under `1` second over 7 days.
2. **Causal completed bins**: Compute every 5 minute feature, lag, and rolling statistic strictly over completed intervals `[t minus dt, t)` aligned to `time_utc = t`. Never interpolate or backfill missing oxygen readings; retain `NaN` with `oxygen_observed = False`.
3. **Automated drift and shock QC**: Flag step jumps exceeding `2.0 mg/L` per 20 minutes or `3.0 mg/L` per hour, plus chronic probe drift (analogous to Preore exit `NO3` reaching `3,994.88 mg/L`). Record weekly probe cleaning and two point air saturation calibrations in structured JSON logs.
4. **Probe noise verification**: Compute rolling 5 minute step difference robust MAD sigma weekly; require sigma `< 0.20 mg/L` (optical class) before enabling probabilistic forecast advisories.

## Track 2: Calibrated Camera Intelligence Setup

Deploy IP68 global shutter cameras (25 to 30 fps capable; continuous logging at 2 to 5 fps for tracking and feeding, with 10 second high rate bursts during feeding or DO excursions):

| Camera | Mounting Position | Field of View | Primary Track 2 Pillar |
| --- | --- | --- | --- |
| Cam A (Overhead feeding zone) | Rigid gantry 2.0 to 2.5 m above water | Feeder splash area and upper third | Feeding appetite and cessation (Pillar A) |
| Cam B (Overhead inlet or outlet) | Rigid gantry 2.0 to 2.5 m above water | Inlet mixing plume or outlet screen | Crowding index, spatial entropy, dispersion (Pillar B) |
| Cam C (Angled raceway wall) | Wall bracket, 30 to 45 deg pitch | Water column cross section | Surface zone share and `YOLOv8n + ByteTrack` (Pillar B and C) |

### Spatial Calibration, Lighting, and Baseline Hygiene

1. **Checkerboard homography calibration**: Before stocking or during clear water maintenance, capture a rigid floating waterproof checkerboard across 9 water level grid positions per camera. Derive intrinsic undistortion and pixel to metre planar homography matrices (target RMS error `< 0.03 m`) so centroids map to physical raceway coordinates `(x_m, y_m)` rather than uncalibrated pixels.
2. **Active 850 nm near IR and polarization**: Install diffused 850 nm near IR illuminators angled at 45 degrees plus circular polarizing filters and matte sun hoods. Track luminance and Laplacian variance continuously to keep day versus night missingness gap under `10` percentage points (Fisher exact test), preventing the MNAR bias observed in GIFAS marine sonar.
3. **Title card and non footage gating**: Enforce automated luma and Laplacian sharpness gates on every ingested camera window so blur fades, washdowns, or condensation outages are flagged `excluded_qc` rather than corrupting feature scalers.
4. **Detector fine tuning and IDF1 ground truth**: Annotate 150 to 250 local raceway frames across day, night IR, feeding, and turbidity strata to fine tune `YOLOv8n` plus two stage `ByteTrack`. Reserve at least two distinct recording days with dense continuous 5 fps tracks to compute real `IDF1` (omitted as `null` on sparse BoostCompTrack snapshots). Never treat visible fish count as total stock biomass.
5. **Multi day normal baseline for anomaly detection**: Replace the 20 second clip baseline that caused `55.0` percent raw MAD drift false alarms with a **rolling multi day baseline** (minimum 72 hours spanning day, night, and feeding cycles) stratified by light regime and feeder state.
6. **Persistence filtering and one sided lethargy channel**: Pair `IsolationForest` with a minimum **3 second to 10 second consecutive persistence filter** (which cut raw 40 s clip false alarms from `55.0` to `10.0` percent) to suppress swimming turn jitter. Add a dedicated **one sided rolling mean drop detector** (30 to 60 second window) specifically to catch slow lethargy or freeze events that symmetric 1 second MAD rules missed (`peak z 2.71` on 65 percent flow drop).
7. **Separate cross tank feeding evaluation**: Collect labeled `None`, `Weak`, `Medium`, and `Strong` feeding bouts across **both adjacent raceways and multiple weeks/lighting regimes**. Evaluate Track 2A feeding cessation strictly via **cross tank and cross day splits** (never same clip temporal splits), comparing multi feature CPU models (`RandomForest`, flow plus spatial entropy) against simple pixel differencing baselines that overfit fixed indoor lighting.

## Pre Registered Causal Evaluation Design

Freeze all split boundaries, covariate sets, quantile policies, and statistical tests prior to inspecting test split data:

1. **Primary Track 1 evaluation**: Chronological `60 / 20 / 20` split on completed 5 minute bins with strict zero crossing target embargo. Evaluate horizons `15`, `30` (primary), `60`, and `180` minutes across `P`, `OLS`, `X_res`, `AquaPatch`, `Timestral 5M` (`T0`, `T1`), and `Timestral 28M` (`T0_28M`, `T1_28M`). Report both MAE and probabilistic calibration (80 and 90 percent coverage).
2. **Primary Track 2 integration test (offline first)**: Test whether adding causal 5 minute Track 2 camera covariates (`inlet_crowding_index`, `spatial_entropy`, `surface_zone_share`, `school_dispersion_norm`, `feeding_cessation_score`, quality flags) improves `T2` over sensor only `T1` via moving block bootstrap (`2,000` resamples, seed `42`, autocorrelation block length, minimum `8` independent blocks). Declare **positive** only if the 95 percent CI sits strictly above zero.
3. **Offline proactive aeration replay gate**: On held out test windows, replay candidate policies (`q10`, `q25`, median) **OR latched with reactive hardware probes**, measuring preemption rate, avoided exposure, duty overhead (`h/day`), and false alerts per day. Separate unlogged operational shocks (`< 7.0 mg/L`) from gradual drawdowns in every scorecard.
4. **Minimum duration and excursion budget**: Operate passively for at least **90 continuous summer days**, targeting `>= 2,000` paired camera plus oxygen hours, `>= 30` independent temporal blocks, and `>= 15` natural low oxygen excursions below `7.5 mg/L` (never induce artificial hypoxia).

## Offline to Live Safety Gates and Farm Isolation

1. **Strict isolation from farm alarms and PLCs**: During the entire passive pilot, certified farm oxygen probes and hardware backup alarms remain solely authoritative. Zero pilot outputs may write to PLC registers, LOX valves, aerators, or feeders.
2. **Separate engineering watchdog**: Route sensor dropout, camera blur, or NTP drift alerts solely to research engineers, never mixing them into farm operator alarm channels.
3. **Shadow advisory progression**: Only after passing all readiness gates and accumulating 90 days of verified shadow performance may a separate phase review read only operator dashboards (still requiring human confirmation and a reactive hardware OR latch).
4. **Full SHA256 reproducibility**: Log SHA256 manifests for raw sensor tables, video clips, checkerboard images, fine tuned weights, configs, and exported JSON metrics.

## Go or No Go Readiness Checklist

| Gate | Track | Requirement | Verification Artifact |
| --- | --- | --- | --- |
| G1 | Governance | Passive read only tap verified, zero PLC write path | Electrical schematic and farm manager sign off |
| G2 | Track 1 | NTP UTC drift `< 1 s` across gateway and all cameras for 7 days | Edge clock audit log |
| G3 | Track 1 | Optical DO probe noise MAD sigma `< 0.20 mg/L` and inlet/outlet co aligned | Weekly calibration JSON and QC report |
| G4 | Track 1 | Feeder, flow (`L/s`), and aerator/LOX state logging verified | Event correlation audit against DO drops |
| G5 | Track 2 | Checkerboard homography RMS error `< 0.03 m` on all cameras | Per camera calibration report and overlay |
| G6 | Track 2 | Night IR missingness gap `< 10` percentage points vs day | Day vs night Fisher exact diagnostic |
| G7 | Track 2 | Local `YOLOv8n + ByteTrack` held out F1 `>= 0.70` and `IDF1 >= 0.65` | Continuous 5 fps held out video eval |
| G8 | Track 2 | Multi day baseline plus 3 s+ persistence keeps normal FA `< 1 / hour` | 72 h untouched baseline report |
| G9 | Track 2 | Cross tank feeding cessation AUROC `>= 0.85` across two raceways | Cross tank and cross day evaluation report |
| G10 | Statistical | Split boundaries, `T1` vs `T2` test, and bootstrap frozen | Versioned YAML plus SHA256 manifest |
| G11 | Duration | Minimum 90 summer days and `>= 15` natural excursions below `7.5 mg/L` | Final audit report and Dual Track memo |
