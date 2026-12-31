# Changelog

All notable changes to Fishstral are documented in this file. The format follows Keep a Changelog and uses semantic versioning.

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
