# Changelog

All notable changes to Fishstral are documented in this file. The format follows Keep a Changelog and uses semantic versioning.

## [0.9.0] (2027-01-02)

Aggregated 3 tab Web Studio UX removing duplicate charts and vertical walls, unifying all live interactive demos into a single 3 stage switcher on `Live Demo`, tightening `ROI & Pilot` with collapsible technical checklists, and splitting `Track 1: Oxygen lab` into 4 real sub tabs.

### Changed

* Collapsed top level navigation in `web/src/App.tsx` from 4 tabs to 3 clean segmented tabs (`Live Demo`, `ROI & Pilot`, `Technical Lab`; mobile labels `Demo`, `ROI`, `Lab`) inside a compact `57 px` sticky header.
* Streamlined `Live Demo` by removing the duplicate static `ForecastChart` and duplicate 2 column Oxygen and Camera summary cards, keeping one compact hero card (`6/6 (100%)` critical drops caught, `16/16` bad sensor episodes isolated, `6% to 28%` simulated oxygen savings, `Estimate my farm ROI`, `Open Technical Lab`, `Request 60 day shadow pilot`, and `Partner brief (EN / FR)`) directly above the interactive showcase.
* Converted `web/src/components/BacktestReplayView.tsx` into one unified 3 stage interactive switcher so all 3 live demos render in the exact same spot with zero vertical hunting and at most 1 trust badge per stage: `1. Oxygen Forecast Replay` (`Real farm archive`), `2. PID vs MPC Savings` (`Control simulation (EXP-017)`), and `3. Real Fish Camera Alerts` (`Standalone real video`).
* Tightened `ROI & Pilot` in `web/src/App.tsx` with `RoiCalculatorCard` at the top, a compact 2 column executive summary below, and collapsible `<details>` disclosures wrapping the full Dual Track pilot protocol (`G1` to `G11` readiness gates) and production readiness gap checklist.
* Replaced the sticky jump links inside `Track 1: Oxygen lab` (`web/src/components/AdvancedTabs.tsx`) with 4 real sub tabs rendering only the active panel: `Forecasts`, `Safety & PLC`, `Virtual Probe & MPC`, and `External Data & Ops`. Added optional `section` filtering to `web/src/components/IndustrialParityPanels.tsx` so `EXP-016` and `EXP-017` render cleanly apart from `EXP-018`.
* Refreshed `docs/assets/studio_simple.png` (`Live Demo` hero plus Stage 1 switcher) and `docs/assets/studio_backtest.png` (Stage 3 `Real Fish Camera Alerts`) at `1440x900` Light mode, and updated captions in `README.md`.

### Honest Disclosures

* Every verified benchmark metric, simulation label, single tank camera caveat, and hardware readiness disclaimer remains intact. `Real Fish Camera Alerts` continues to disclose standalone recordings (`BoostCompTrack`, Zenodo `16880877`, and `UFFIA`, Zenodo `11059975`) never fused with Preore oxygen timestamps and offline fault injection stress test previews.

## [0.8.0] (2027-01-02)

Interactive Backtest Replay, visual PID versus Conformal MPC control comparison, and standalone real fish demo videos with live synced telemetry inside the Web Studio and FastAPI backend.

### Added

* Compact web ready real fish demo videos built cleanly by `scripts/build_demo_videos.py` (reusing YOLOv8n and two stage ByteTrack at `5 fps`, `h264`, `yuv420p`, `+faststart`, no audio): `web/public/videos/boostcomptrack_tracked_40s.mp4` (`2.59 MB`, exact `40.0 s`, `824` unique confirmed tracks) and `web/public/videos/uffia_feeding_comparison.mp4` (`0.40 MB`, exact `16.0 s`, side by side strong feeding versus cessation after trimming `4.0 s` intro cards).
* FastAPI endpoint `GET /api/videos/{name}` in `src/api/server.py` with strict filename regex validation and path traversal protection (`400` invalid name, `404` missing file, `FileResponse` with `video/mp4`), plus cold CI safe tests in `tests/test_demo_videos.py` (`4` passed without `data/raw/`).
* New `videoUrl(filename)` helper in `web/src/hooks/useFishstralData.ts` routing to `/api/videos/...` in API mode and `${import.meta.env.BASE_URL}videos/...` in static and GitHub Pages builds.
* New `BacktestReplayView` (`web/src/components/BacktestReplayView.tsx`) mounted under a 4th top level `Backtest` tab (`Overview | Backtest | ROI & Pilot | Technical Lab`, compact `57 px` mobile header with zero horizontal overflow at `390x844`) plus a `Watch Backtest Replay` button on `Overview`:
  * Animated `Preore 20 min` oxygen backtest player (`991` real ticks, `13.8` days) with Play/Pause, `1x`/`4x`/`12x` speed, scrub slider, dynamic jump pills computed from the loaded series, strictly causal `20`/`40`/`60 min` `Timestral 28M` forecast cone aligned to origin `currentTick + 1`, threshold pills outside the SVG plot area, and side by side reactive versus 3 layer supervisor alert cards with scrollable event feed.
  * Visual side by side control comparison (`EXP-017`) across 3 scenarios (`nominal_feeding_window`, `positive_fouling_overview`, and `pump_flow_loss_window`) with synchronized oxygen and LOX valve opening SVGs, hover and touch scrub cursor, and exact verified KPI strip.
  * Standalone real fish video section with `boostcomptrack_tracked_40s.mp4` synced second by second into `track2_camera.json` telemetry (clean baseline plus offline fault injection preview modes for inlet piling and panic burst) and `uffia_feeding_comparison.mp4` (`91.7%` clean `25 fps` accuracy, `0.9922` cessation AUROC).
* Screenshot `docs/assets/studio_backtest.png` embedded in `README.md`.

### Honest Disclosures

* The real fish demo clips (`BoostCompTrack`, Zenodo `16880877`, and `UFFIA`, Zenodo `11059975`) are standalone recordings never captured at Preore and never fused with Preore oxygen timestamps.
* `Backtest` live Tier 1 visualization uses raw `T1_28M q10 <= 9.63 mg/L` across `20`, `40`, and `60 min`; `EXP-011` validation calibrated CQR offsets yielded the `EXP-014` `69.2%` silent preemption headline.
* Closed loop `PID` versus `Conformal MPC` traces remain `EXP-017` simulations (`probe_a_positive_fouling_masked_drop` honestly spends `25.6%` extra LOX versus under dosing `PID` to prevent `7,725 min` below `8.5 mg/L`).
* Camera inlet piling and panic burst preview modes are explicitly badged as offline fault injection stress tests (`EXP-008`), and `UFFIA` retains its same tank `7 min` caveat.

## [0.7.0] (2027-01-02)

UX overhaul and simplification release transforming the Web Studio landing experience for 30 second buyer and farmer clarity, elevating ROI and pilot planning to a top level tab, eliminating chart label overlap, and strengthening dark mode and mobile ergonomics.

### Changed

* Replaced the ambiguous Simple and Advanced switch in `web/src/App.tsx` with a clear 3 way top level segmented navigation bar (`Overview`, `ROI & Pilot`, and `Technical Lab`), keeping the sticky header compact at `61 px` on desktop and `57 px` on mobile (`390 px`, zero horizontal overflow).
* Hid the `Static export` badge and `Refresh data` button whenever the studio runs in static mode (shown only when `data.dataSource === 'api'`).
* Moved the 5 dataset selector bar out of the sticky header into `Technical Lab` as a non sticky bar with mobile horizontal scrolling, a right edge fade hint, and clean wrapping for long warning badges such as the `Royer` subset notice.
* Rebuilt `Overview` with a plain English hero headline, 3 human readable KPI tiles (`6/6 (100%)` critical drops caught, `16/16` bad sensor episodes isolated, `6% to 28%` simulated oxygen savings), direct CTAs (`Estimate my farm ROI`, `Open Technical Lab`, `Request 60 day shadow pilot`, and `Partner brief (EN / FR)`), the live `ForecastChart` directly below the hero without duplicate `Timestral 28M` summary copy, and a compact 2 column plain English summary reconciling `91.7%` clean `25 fps` appetite accuracy with the `79.2%` `5 fps` baseline.
* Elevated `RoiCalculatorCard`, `PilotProtocolPanel`, and `ProductionReadinessChecklist` into the top level `ROI & Pilot` tab with realistic defaults (`8` raceways, `300 t/yr`, `60,000 EUR/yr` LOX spend, `250 EUR/mo` fee yielding `3,624 EUR/yr` conservative `+624 EUR/yr` net at `9.9 mo` payback and `4,152 EUR/yr` nominal `2oo3` `+1,152 EUR/yr` net at `8.7 mo` payback). When savings fall below annual software cost, payback months are suppressed and replaced with the exact break even LOX spend.
* Removed the floating SVG alert threshold pill inside `web/src/components/ForecastChart.tsx` and moved it cleanly into the chart header row outside the SVG plotting area so it never overlaps plotted traces at any width.
* Added `@custom-variant dark` in `web/src/index.css` so Tailwind `dark:` utilities strictly follow `[data-theme="dark"]`, strengthened `Badge` `variant="new"` contrast (`#92400E` on `#FEF3C7` in Light mode, `#FDE68A` on dark amber tint in Dark mode), and added a sticky horizontal jump pill bar inside `Track 1: Oxygen lab` (`Forecasts`, `Safety & PLC`, `Virtual Probe`, `MPC vs PID`, `External Data`, `Imputation & Events`) linking to `scroll-mt-24` section anchors.
* Refreshed `docs/assets/studio_simple.png` with the new `1440x900` Light mode `Overview` screenshot.

### Honest Disclosures

* All euro savings, payback periods, and break even LOX thresholds remain derived from `EXP-017` closed loop simulation rates and must be verified on site during a 60 day read only shadow pilot.
* Camera benchmark summary notes explicitly distinguish `0/20` IsolationForest normal false alarms from `11/20` raw MAD z score false alarms on the single tank 40 s stream, and note that real `99.9%` oxygen autonomy requires two physical co located probes and `1 s` hardwired PLC switches.

## [0.6.0] (2027-01-02)

Partner ready release adding Apache License 2.0, the Pilot Inquiry issue form, a pure Python standard library read only shadow gateway with Docker packaging, bilingual English and French partner briefs, a PLC and Modbus integration guide with IEC 61131-3 Structured Text reference code, an interactive farm ROI calculator, and live GitHub Pages deployment for the Web Studio.

### Added

* Standard verbatim Apache License 2.0 at root `LICENSE` (`Copyright 2026-2027 Fishstral Contributors`), `license = { text = "Apache-2.0" }` metadata in `pyproject.toml` bumped to `0.6.0`, and `.github/ISSUE_TEMPLATE/pilot_inquiry.yml` for 60 day read only shadow pilot requests.
* Pure standard library read only shadow gateway (`src/edge/__init__.py`, `src/edge/shadow_gateway.py`) with strict `read_only=True` enforcement that blocks actuator coil writes and records `blocked_write_violation` audit entries, built in `--simulate` loopback generator covering nominal, probe drift, and flow trip phases routed through `src/safety/modbus_map.py` and `src/safety/plc_interlock.py`, NDJSON audit trail (`shadow_audit.jsonl`), slim `Dockerfile` (`python:3.12-slim`), `docker-compose.yml`, and unit tests (`tests/test_shadow_gateway.py`).
* Integrator and bilingual partner documentation: `docs/integration_guide.md` (physical isolation Mermaid diagram, exact Modbus RTU/TCP register map matching `src/safety/modbus_map.py`, IEC 61131-3 Structured Text snippet, Docker and Python quickstart, Safety and Liability Notice), `docs/partner_brief_en.md`, and `docs/partner_brief_fr.md`.
* GitHub Pages support and ROI tooling: `base` env configuration in `web/vite.config.ts`, `import.meta.env.BASE_URL` and `VITE_STATIC_ONLY` handling in `web/src/hooks/useFishstralData.ts`, `web/src/vite-env.d.ts`, interactive `RoiCalculatorCard` (`web/src/components/RoiCalculatorCard.tsx`) mounted in `Dual track pilot` tab, subtle partner callout in Simple mode (`web/src/App.tsx`), `.github/workflows/pages.yml`, and visual showcase assets (`docs/assets/studio_simple.png`, `docs/assets/mpc_vs_pid_benchmark.png`).
* Top of `README.md` quick action bar, embedded visual showcase, read only shadow mode quickstart, Safety and Liability Notice, and expanded governance checks in `tests/test_repo_governance.py`.

### Honest Disclosures

* All euro savings and payback periods in the ROI calculator and partner briefs apply `EXP-017` closed loop simulation rates (`6.04%` conservative single probe, `6.92%` `2oo3` nominal, `28.31%` negative fouling drift window) and are explicitly labeled as simulation estimates to verify on site during a 60 day read only shadow pilot.
* The shadow gateway loopback simulation is offline software verification only and does not represent certified safety instrumented system (SIS) compliance or live farm wiring.

## [0.5.0] (2027-01-02)

Industrial parity milestone adding the physics mass balance virtual third probe (`EXP-016`), `2oo3_hybrid` and `1oo2_virtual_audit` PLC voting with an IEC 61131-3 OpenPLC / Modbus RTU register map (`EXP-015` upgraded to `20/20` scenarios), closed loop `Industrial PID` versus `Fishstral Conformal MPC` simulation (`EXP-017`), free public external aquaculture dataset validation with forensic rejection of three invalid datasets (`EXP-018`), new API routes, Web Studio `IndustrialParityPanels`, and industrial system comparison documentation.

### Added

* Physics mass balance virtual third probe (`src/safety/virtual_probe.py`, `results/virtual_probe_summary.json`, `reports/virtual_probe.md`, `reports/figures/virtual_probe_cusum.png`, `tests/test_virtual_probe.py`) using Benson and Krause (1984) freshwater saturation, Arrhenius respiration, anchored EKF (`q_proc = 0.0001`, `r_meas = 1.0`), and validation calibrated Huberized two sided CUSUM.
* Backward compatible `2oo3_hybrid` and `1oo2_virtual_audit` voting modes in `src/safety/plc_interlock.py` (`20/20` deterministic scenarios in `results/plc_interlock_verification.json`) and pure stdlib IEC 61131-3 OpenPLC / Modbus RTU register contract (`src/safety/modbus_map.py`).
* Closed loop raceway control simulator and benchmark (`src/control/raceway_plant.py`, `src/control/mpc_benchmark.py`, `results/mpc_benchmark_summary.json`, `reports/mpc_benchmark.md`, `reports/figures/mpc_vs_pid_benchmark.png`, `tests/test_mpc_benchmark.py`) comparing `on_off_relay`, `industrial_pid`, `industrial_pid_ff`, `fishstral_conformal_mpc`, and `fishstral_mpc_2oo3` under real `Preore` test inlet forcing.
* Free public external validation acquisition, forensic audit, and zero shot evaluation pipeline (`src/data/acquire_external_validation.py`, `src/eval/external_validation.py`, `data/external_manifest.csv`, `data/external_validation.parquet`, `results/external_validation_summary.json`, `reports/external_validation.md`, `reports/figures/external_validation.png`, `tests/test_external_validation.py`).
* Web exports `web/public/data/virtual_probe.json`, `web/public/data/mpc_benchmark.json`, `web/public/data/external_validation.json`, refreshed `safety_supervisor.json` (with `20/20` PLC verification and Modbus map), `external_validation` provenance group (`9` manifests, `715` entries), and `3` new figures copied into `web/public/figures/` (`32` PNGs total).
* FastAPI endpoints `GET /api/virtual-probe`, `GET /api/mpc-benchmark`, and `GET /api/external-validation` (all reported in `GET /api/health`).
* Web Studio `IndustrialParityPanels` (`web/src/components/IndustrialParityPanels.tsx`) mounted inside `Track 1: Oxygen lab` with Mistral UI Kit tokens supporting Light and Dark themes.
* Experiment registry status `offline_control_simulation` in `scripts/validate_experiments.py`, updated `EXP-015`, and new entries `EXP-016`, `EXP-017`, and `EXP-018` (`18` total experiments).
* Concise industrial aquaculture system comparison table and plain language guides for `EXP-016`, `EXP-017`, and `EXP-018` in `README.md`.

### Scientific Findings

* **Virtual third probe (`EXP-016`, real archive plus injected drift)**: Anchored EKF (`mean K = 0.0005`) preserved **`99.5%`** of a slow `+1.0 mg/L` 7 day biofouling ramp versus **`13.2%`** for an unanchored Kalman filter, passing causal invariance (`max_state_diff = 0.0`). Validation MAE was **`0.4608 mg/L`** (`0` false drift episodes); clean test MAE was **`1.0481 mg/L`** (`0` positive, `2` negative episodes reflecting a real late summer shift). Directional CUSUM detected **`7/10`** injected profiles (`5/5` negative, `2/5` positive) versus **`1/5`** for fixed `> 14.0 mg/L`. Honest limit: all `6` test drops below `7.0 mg/L` show negative residuals (`-4.50` to `-6.27 mg/L`), yet single probe residuals cannot distinguish morning probe lifts from pump failures without dual co located probes or a flow switch. Royer biomass scaling changed MAE by `+0.0073 mg/L` (non independent subset).
* **Hybrid PLC interlock and Modbus RTU map (`EXP-015`, offline hardware emulation)**: Passed **`20/20`** deterministic scenarios (`14` baseline plus `6` hybrid `2oo3_hybrid` and `1oo2_virtual_audit`) at `0` tick delay with zero AI gating; CPU latency **`0.001153 ms/tick` mean** and **`0.001375 ms/tick` p99** (`< 1.0 ms` target).
* **Conformal MPC vs Industrial PID (`EXP-017`, closed loop control simulation)**: On clean sensors, `fishstral_conformal_mpc` and `fishstral_mpc_2oo3` cut liquid oxygen by **`6.04%`** and **`6.92%`** versus tuned `industrial_pid` (`521.12` and `516.22` vs `554.59 kg`), cutting `2oo3` valve travel by **`7.72%`**. Honest trade off: `industrial_pid_ff` achieved lower nominal RMSE (`0.3778` vs `0.4012` and `0.4352 mg/L`, `0` vs `189` and `878` minutes below `8.5 mg/L`). Under `-1.2 mg/L` Probe A fouling, `2oo3` isolated Probe A at tick `6,477` and saved **`28.31%`** LOX; under `+1.2 mg/L` fouling, it isolated Probe A at tick `6,685` and cut `< 8.5 mg/L` warning minutes by **`88.8%`** (`864` vs `7,725`). On sudden `65%` flow loss, Layer 1 PLC override tripped at `0` tick delay (`47` ticks).
* **Free public external validation (`EXP-018`, real external plus forensic audit)**: Of `5` open CC BY 4.0 datasets audited, **`3` were rejected** as invalid (`Zenodo 19210095` synthetic rule labeled with `100%` turbidity label accuracy, `Mendeley 8s73jfvgr5 v3` with `6` repeated tuples across `43,498` rows, and `Mendeley 3g2b4sh65m v1` interpolated monthly constants). On the **`2` real archives (`13,295` rows, `0` synthetic)**, zero shot Timestral beat persistence cleanly at `1` to `12 h` on Atlantic salmon Trials A and B (`1 h`: `0.3699` vs `0.5241` Trial A; `0.4967` vs `0.6510` Trial B) and `1` to `3 d` on Cure4Aqua WP6 (`1 d`: `0.9139` vs `1.0370`; `3 d`: `0.9602` vs `1.2222`), while trailing persistence at `24 h` during Trial B's unannounced ramp (`3.6105` vs `3.2309`). Higher DO raised relative feed intake across `18` tank trials (**`+12.36%`** Trial A, **`+8.89%`** Trial B, pooled fixed effect slope **`+0.0182`** pct bw/day per mg/L DO, **`p = 0.00115`**).

## [0.4.0] (2027-01-01)

Fail safe critical bypass for the three layer safety supervisor (`EXP-014` updated) and dependency free Layer 1 hardware ready PLC interlock module (`EXP-015`, offline hardware emulation).

### Added

* `fail_safe_critical_bypass: bool = True` and `secondary_colocated_probe: str | None = None` in `src/safety/supervisor.py` so uncorroborated single probe step guards or 2 tick persistence never silently blank a downward crash below `critical` (`7.0 mg/L` freshwater, `60%` marine) unless an independent physical signal confirms fault or out of water (`sal < 25 PSU`, explicit maintenance lockout, confirmed depth loss, or a healthy secondary co located DO probe staying safe).
* Dependency free Python stdlib only PLC interlock module `src/safety/plc_interlock.py` implementing 2oo2 and 1oo2 fail safe voting (`TIER_0_PROBE_DIVERGENCE`, instant `TIER_2_EMERGENCY_INTERLOCK`, and `MAINTENANCE_OVERRIDE` overridden by hardwired trips), CLI verification entrypoint (`python -m src.safety.plc_interlock`), and `results/plc_interlock_verification.json` explicitly tagged `is_offline_hardware_emulation: true`.
* Studio updates in `web/src/App.tsx` (Simple mode honest safety strip with `6/6` fail safe capture and hardware caveat), `web/src/components/SafetySupervisorPanel.tsx` (`6/6` capture plus compact Layer 1 PLC interlock readiness card labeled offline hardware emulation), and `src/eval/export_web_data.py` bundling `plc_interlock_verification` into `web/public/data/safety_supervisor.json`.
* Experiment registry update for `EXP-014` and new `EXP-015` (`offline_hardware_emulation`, `scripts/validate_experiments.py` updated to allow status), plain language 3 Layer Safety Supervisor overview in `README.md`, and cold CI unit tests in `tests/test_safety_supervisor.py`.

### Scientific Findings

* **Fail safe critical bypass (`EXP-014`, offline replay)**: Preore test critical capture below `7.0 mg/L` rose from `3/6` (`50.0%`) in `v0.3.0` to **`6/6` (`100.0%`)** at `0` tick delay (full archive `8/8`), while fault isolation stayed **`16/16` (`100.0%`)**, silent Tier 1 pre boost stayed **`18/26` (`69.2%`, `0` human pages)**, and GIFAS air exposure stayed **`0` spurious pages**. Preore test human pages rose from `0.29` to **`0.51` per day** (`6` critical drops plus `1` dual probe corroborated warning), still well below naive `< 8.5 mg/L` (`1.16` per day) and slightly above naive `< 7.0 mg/L` (`0.44` per day). All `8` archive drops below `7.0 mg/L` fall between `08:00` and `11:40 UTC` alongside recurring `ENTRANCE` lifts, so distinguishing real crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch.
* **Layer 1 PLC interlock readiness (`EXP-015`, offline hardware emulation)**: Passed **`14/14`** deterministic 2oo2/1oo2 voting, divergence isolation, hardwired trip override, single surviving probe fail safe, dual probe loss, and maintenance switch scenarios at `0` tick delay with zero AI gating. Measured CPU latency over `50,000` ticks: **`0.0011 ms/tick` mean**, **`0.0015 ms/tick` p99** (`< 1.0 ms/tick` target).

## [0.3.0] (2027-01-01)

Real Oman 1 min raw telemetry operational covariate ablation (`EXP-013`) and causal three layer safety supervisor benchmark (`EXP-014`) with honest trade offs and explicit production readiness gaps.

### Added

* Raw Oman 1 min telemetry acquisition and operational covariate ablation (`src/data/acquire_iot_raw_ops.py`, `data/iot_1min_ops.parquet`, `data/iot_raw_manifest.csv`, `reports/iot_ops_ablation.md`).
* Causal three layer safety supervisor (`src/safety/sensor_health.py`, `src/safety/supervisor.py`, `src/safety/benchmark_safety.py`, `results/safety_supervisor_summary.json`, `results/safety_incidents.csv`, `reports/safety_supervisor.md`) with future mutation causal invariance checks (`max_state_diff == 0`).
* Export bundle `web/public/data/safety_supervisor.json`, `iot_raw_ops` provenance group (`3` entries, total `708` across `8` groups), `3` new PNG figures (`iot_ops_events.png`, `safety_layers_benchmark.png`, `fault_isolation_timeline.png`, total `29` PNGs), FastAPI route `GET /api/safety-supervisor` and health reporting, and `SafetySupervisorPanel` plus `ProductionReadinessChecklist` inside the React studio.
* Experiment registry entries `EXP-013` and `EXP-014` (`14` total) and `tests/test_safety_supervisor.py`.

### Scientific Findings

* **Operational covariate ablation (`EXP-013`, null/negative result)**: Zero pump closed, maintenance, or aerator incident windows overlapped the live telemetry segment (`1` feeding and `19` water change windows in test). Residual XGBoost with manual ops covariates was significantly worse at `5`, `15`, and `30` min (`-0.0345 mg/L` at `15` min) due to out of range recency features; `Timestral-5M` differences stayed within `0.0009 mg/L`. Automated PLC signals are required.
* **Three layer safety supervisor (`EXP-014`, offline replay)**: Isolated `16/16` real fault episodes across Preore and GIFAS (`0` false NO3 or ODO drift tickets on healthy `ENTRANCE`), achieved `69.2%` silent preemption with `0` human pages, and cut Preore test human pages from `1.16` to `0.29` per day. Honest trade off: critical capture below `7.0 mg/L` was `3/6` vs `6/6` for the naive alarm (two Layer 1 isolations and one single tick dip; all critical episodes fall between `08:00` and `11:40 UTC` alongside recurring `ENTRANCE` probe lifts). Offline replay does NOT support `99.9%` recall with `0` false alarms without hardwired `1 s` PLC interlocks and co located dual probes.

## [0.2.0] (2027-01-01)

High ROI Dual Track upgrade adding split Conformalized Quantile Regression (`CQR`), a validation calibrated proactive trigger Pareto frontier on `PREORE_20M`, and multi source `YOLOv8n v2` plus two stage `ByteTrack` training across six annotated salmon datasets with verified zero `TS_train` leakage.

### Added

* Track 1 split `CQR` calibration, validation weighted convex blending (`Blend_T1_28M_AquaPatch` and `Blend_T1_5M_AquaPatch`), and offline proactive trigger Pareto frontier (`src/forecast/conformal_trigger.py`, `results/preore_20min_val_predictions.parquet`, `results/conformal_trigger_summary.json`, `results/conformal_pareto.csv`, `reports/conformal_trigger.md`, `conformal_pareto.png`, and `conformal_coverage.png`).
* Track 2 multi source `YOLOv8n v2` dataset acquisition and training pipeline (`src/vision/acquire_expanded_yolo.py`, `src/vision/train_eval_yolo_v2.py`, `data/vision_expanded_manifest.csv` with `524` entries, `results/yolo_v2_summary.json`, `reports/yolo_v2_benchmark.md`, `yolo_v2_progression.png`, and `yolo_v2_ts_annotated.png`).
* Web exports `web/public/data/conformal_trigger.json` and `web/public/data/yolo_v2.json`, refreshed `vision.json`, `track2_camera.json`, and `provenance.json` (`7` manifests, `705` entries total), plus `4` new PNGs copied to `web/public/figures/` (`26` PNGs total).
* FastAPI endpoints `GET /api/conformal-trigger` and `GET /api/yolo-v2` (both reported in `GET /api/health`).
* Mistral UI Kit studio components `ConformalTriggerCard` (`Track 1: Oxygen lab`), `YoloV2ProgressionCard` (`Track 2: Camera lab`), and live Simple mode summary strip KPIs.
* Integration tests in `tests/test_conformal_and_yolo_v2.py` verifying strict validation embargo, offline replay flags, Pareto rate bounds, zero `TS_train` leakage, provenance count (`705`), and HTTP `200` across all `26` PNG endpoints.
* Experiment Registry entries `EXP-011` and `EXP-012` (`12` registered experiments total).

### Scientific Findings

* **Split CQR and trigger Pareto (`EXP-011`)**: `T1_28M_CQR` tightened `80%` and `90%` interval widths by `5.3%` and `4.5%` on average and delivered `57.7%` offline preemption at `0.73 FA/day` (`alpha=0.370`) and `69.2%` at `1.24 FA/day` (`alpha=0.320`, `53.3 min` mean lead, `320 min` avoided exposure) versus `38.5%` raw median and `100.0%` raw `q10` (`7.77 FA/day`). Pure zero shot `T1_28M` (`0.3457` mean test MAE) beat the `val` weighted `AquaPatch` blend (`0.3635`) on untouched test because `AquaPatch` used `val` for early stopping.
* **Multi source `YOLOv8n v2` (`EXP-012`)**: Expanding from `25` single camera frames to `290` multi source frames (`5,160` boxes, `4,150` beyond `CS_train`, `0` `TS_train` overlaps) lifted untouched `TS_train` recall from `41.97%` to `61.86%` (`+19.9 pp`), F1 from `0.5085` to `0.5797`, and cut count MAE by `45.6%` (`29.62` to `16.12` fish per frame), while trading off lower precision (`-9.9 pp`, `0.6448` to `0.5455`) and overcounting bias (`+11.38` vs `-29.62`).

## [0.1.1] (2026-12-31)

### Fixed

* Narrowed Ultralytics result types for cold CI `mypy` checks and sped up CI runs (`7d52c1b`).

## [0.1.0] (2026-12-31)

First reproducible Dual Track release covering Track 1 dissolved oxygen forecasting, Track 2 standalone school camera intelligence, pinned `timestral-ops` (`v0.2.1`) benchmarks, interactive FastAPI plus React web studio, and repository governance.

### Added

* Track 1 sensor forecasting pipelines across five datasets (`PREORE_20M`, `OMAN_IOT_5M`, `PREORE`, `GIFAS`, and `ROYER` subset) with strict chronological UTC splits, dropped embargoes, moving block bootstrap confidence intervals (`2,000` resamples, seed `42`), and causal future mutation invariance tests.
* Model suite spanning Persistence (`P`), 24 h seasonal persistence (`S`), direct `OLS`, direct and residual `XGBoost` (`X`, `X+`, `X+_lag1`, `X_res`, `X+_res`), compact dual branch `AquaPatch`, and pinned zero shot `mistralai/Timestral-5M` and `mistralai/Timestral-28M` forecasters.
* Offline proactive aeration trigger replay (`src/forecast/aeration_replay.py`) on `PREORE_20M` with explicit `is_offline_replay: true` labeling and fixed `20 min` valve ramp assumption.
* Track 2 standalone camera benchmarks: UFFIA overhead feeding appetite (`src/vision/feeding_benchmark.py`), BoostCompTrack 40 s continuous school tracking and offline anomaly fault injection (`src/vision/continuous_anomaly.py`), and BoostCompTrack cross camera `YOLOv8n` plus two stage `ByteTrack` evaluation (`src/vision/benchmark_vision.py`).
* Pinned `timestral-ops` (`v0.2.1`, commit `ea3727b1d693e161ba740e7473d1f3f25bc2f7ae`, Apache 2.0) integration across retrospective probe gap imputation (`src/eval/imputation_benchmark.py`), deduplicated `25 fps` temporal feeding classification (`src/vision/feeding_timestral.py`), and causal pre onset event classification (`src/forecast/event_classifier.py`).
* Six provenance manifests (`181` entries total) with MD5 and SHA256 hashes, `14` Markdown reports, `22` PNG figures, FastAPI backend serving `/api/timestral-ops` and `/api/figures/`, and Mistral UI Kit Dual Track web studio with Light and Dark themes.
* Repository governance and CI tooling: `pyproject.toml` dev extras (`ruff`, `mypy`, `build`, `types-PyYAML`), GitHub Actions CI and release workflows, `main` branch ruleset, local git hook and repo setup scripts, PR and issue templates, `CONTRIBUTING.md`, Architecture Decision Records (`docs/decisions/`), structured Experiment Registry (`experiments/registry.yaml`), `scripts/validate_experiments.py`, and governance tests (`tests/test_repo_governance.py`).

### Changed

* Pivoted Fishstral from routine 1 hour marine sonar depth oxygen forecasting to the Dual Track architecture separating sensor control from school camera intelligence (see [ADR 0001](docs/decisions/0001-dual-track-pivot.md)).
* Reconciled `ruff` linting, formatting, and `mypy` typing cleanly across `src/`, `tests/`, and `scripts/` with zero behavioral or numerical changes.
* Added a clean `pytest.skip` fallback to `tests/test_new_models.py` when cached `Timestral-28M` weights are absent on a fresh offline CI runner, matching `tests/test_leakage.py` while keeping local cached verification active.

### Fixed

* Excluded severely drifting Preore exit nitrate (`NO3` up to `3,994.88 mg/L` in Campaign 3) and identically zero Oman IoT operational flag columns from causal sensor covariates.
* Detected and removed exact period `6` telecine duplicate frames inside UFFIA MP4 files before temporal feeding sequence classification, isolating the raw `15 fps` period `3` phase shortcut (`1.0000` artifact).
* Corrected Track 2 `EventClassifierCard` captioning and removed duplicate warning icon rendering on `ImputationBenchmarkCard`.

### Scientific Findings

* **Sonar depth ablation inconclusive (`EXP-001`)**: Adding GIFAS sonar depth shifted 1 h MAE by `+0.0184 pct_sat` (`Timestral 5M`) and `+0.0169 pct_sat` (`Timestral 28M`), both inconclusive with `37.9` percent day versus night missingness.
* **Royer subset identity (`EXP-003`)**: Royer and Pastres (`696 h`) matches Preore Campaign 1 identically in UTC (`0.0 mg/L` oxygen difference, `3.55e-15 C` temperature difference) and is not an independent validation farm.
* **Residual modeling and zero shot priors (`EXP-001` to `EXP-005`)**: Residual target `XGBoost` beat direct `XGBoost` by `+1.1157 pct_sat` on GIFAS; `T1_28M` won primary horizon MAE on Preore 20 min (`0.1918 mg/L`), Preore 1 h (`0.2311 mg/L`), and Royer (`0.4248 mg/L`); `AquaPatch` won Oman IoT 5 min (`0.4371 mg/L`) under heavy analog noise (`MAD sigma 0.583 mg/L`).
* **Selective `timestral-ops` adoption (`EXP-007`, `EXP-009`, `EXP-010`)**: Bidirectional `TimestralImputer` won `6/6` slices offline (`5M bidir` CPU default at `~0.09` to `0.12 s/block`); deduplicated `25 fps` `TimestralOps_5M_pure` reached `0.9167` accuracy and `0.9922` cessation AUROC on UFFIA; `TimestralClassifier` lost honestly to `T1_28M` regression for threshold crossing alerts (`0.6785` vs `0.8596` AUROC at `9.63 mg/L`) because per window z normalization discards absolute `DO - threshold` distance.

### Known Limitations

* Abrupt daytime operational shocks below `7.0 mg/L` scored `0.0%` pre onset recall across every tested model (`0` of `6` episodes on Preore 20 min; `0` of `7` on hourly Preore and Royer); hardware fail safe alarms remain mandatory.
* Offline aeration trigger replay (`EXP-004`) and anomaly fault injections (`EXP-008`) are not closed loop or field hypoxia validations; `sudden_freeze_lethargy` went undetected on the injected channel (peak z `2.7069`).
* UFFIA feeding clips (`EXP-007`) share one fixed indoor tank over a 7 minute span on June 24, 2022 (`Medium` test support `n=1`); cross tank validation is required before deployment.
* Track 2 `IDF1` is omitted (`null`) because LabelMe `group_id` resets per frame.
* Legacy `pixtral-large-24-11` was retired May 31, 2026; GA Mistral vision alternatives are recorded with status `not_run_missing_api_key`.
