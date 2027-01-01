# Changelog

All notable changes to Fishstral are documented in this file. The format follows Keep a Changelog and uses semantic versioning.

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
