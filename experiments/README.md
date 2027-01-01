# Fishstral Experiment Registry

The canonical machine readable record lives in [registry.yaml](registry.yaml) and is validated automatically by [scripts/validate_experiments.py](../scripts/validate_experiments.py) and `tests/test_repo_governance.py`.

## Verified Experiments

| ID | Title | Track | Status | Headline Result |
| --- | --- | --- | --- | --- |
| `EXP-001` | GIFAS 16 model oxygen and sonar depth ablation | Track 1 | `verified` | Sonar depth inconclusive (`+0.0184` 5M, `+0.0169` 28M `pct_sat`); `X_res` beats `X` by `+1.1157` |
| `EXP-002` | Preore 1 h freshwater trout benchmark | Track 1 | `verified` | `T1_28M` wins 1 h MAE (`0.2311 mg/L`); `T1` wins 6 h (`0.4324 mg/L`) |
| `EXP-003` | Royer and Pastres 417/279 subset audit and benchmark | Track 1 | `verified` | `T1_28M` wins 1 h MAE (`0.4248 mg/L`); exact `696 h` subset of Preore C1 |
| `EXP-004` | Preore 20 min forecasting and offline aeration replay | Track 1 | `offline_replay` | `T1_28M` wins all horizons (`0.1918 mg/L` at 20 min); `38.5%` median / `100.0%` q10 offline preemption at `9.63 mg/L` |
| `EXP-005` | Oman low cost IoT 5 min tilapia benchmark | Track 1 | `verified` | `AquaPatch` wins 5 min MAE (`0.4371 mg/L`) under `MAD sigma 0.583` noise |
| `EXP-006` | BoostCompTrack OpenCV vs YOLOv8n plus ByteTrack | Track 2 | `verified` | `3.83x` F1 gain (`0.1326` to `0.5085`) and `46.3%` count MAE cut on `TS_train` |
| `EXP-007` | UFFIA 5 fps baseline vs clean dedup 25 fps Timestral Ops | Track 2 | `verified` | `TimestralOps_5M_pure` reaches `0.9167` acc and `0.9922` cessation AUROC; period `6` telecine audit caught raw `15 fps` shortcut |
| `EXP-008` | BoostCompTrack 40 s continuous anomaly stress test | Track 2 | `offline_fault_injection` | `824` tracks (max `24.60 s`), `0/20` normal false alarms for `IsolationForest`, 3 of 4 fault channels detected |
| `EXP-009` | Preore 20 min causal pre onset event classifier | Track 1 | `verified` | Honest loss: `TimestralOps_5M_pure` `0.6785` vs `T1_28M` regression `0.8596` AUROC at `9.63 mg/L` |
| `EXP-010` | Bidirectional retrospective probe gap imputation | Cross cutting | `offline_retrospective` | Wins `6/6` slices over linear and forward only; `5M bidir` recommended CPU default (`~0.09` to `0.12 s/block`) |
| `EXP-011` | Preore 20 min split CQR and trigger Pareto frontier | Track 1 | `offline_replay` | `T1_28M_CQR`: `69.2%` preemption at `1.24 FA/day` (`alpha=0.32`); pure zero shot `T1_28M` beats `AquaPatch` blend |
| `EXP-012` | Multi source `YOLOv8n v2` plus `ByteTrack` benchmark | Track 2 | `verified` | `290` frames / `5,160` boxes, `0` `TS_train` leaks; `61.9%` recall (`+19.9 pp`), `-45.6%` MAE vs `v1`, precision `-9.9 pp` |
| `EXP-013` | Oman 1 min raw telemetry operational covariate ablation | Track 1 | `verified` | Null/negative manual ops lift (`0` pump shutoffs overlapped telemetry; `X_res` worse at 5, 15, 30 min; `T1_5M` max diff `0.0009 mg/L`) |
| `EXP-014` | Causal three layer safety supervisor real fault benchmark | Track 1 | `verified` | `16/16` faults isolated, `6/6` Preore test critical `< 7.0 mg/L` capture (`0` tick bypass), `69.2%` silent preemption (`0` pages), `0.51` vs `1.16` pages/day, `0` GIFAS air pages, `0` false drift tickets |
| `EXP-015` | Layer 1 hardware ready PLC interlock offline emulation | Track 1 | `offline_hardware_emulation` | `14/14` deterministic 2oo2/1oo2 scenarios passed (`0` tick, zero AI gating); `0.0011 ms/tick` mean, `0.0015 ms/tick` p99 (`< 1.0 ms` target) |

## Schema Rules for Adding New Runs

Every entry appended to [registry.yaml](registry.yaml) must include:

* `id`: unique identifier matching `EXP-NNN` (for example `EXP-011`)
* `title`: concise description of the experiment
* `track`: one of `track1`, `track2`, or `cross_cutting`
* `status`: one of `verified`, `offline_replay`, `offline_retrospective`, `offline_fault_injection`, `offline_hardware_emulation`, or `superseded`
* `model_versions`: pinned repos, commit SHAs, and baseline identifiers
* `dataset`: mapping containing `name`, `source`, `split`, and non empty `caveats`
* `seed`: deterministic random seed used for evaluation and bootstrap intervals
* `key_metrics`: mapping of exact verified numbers with clear units
* `verdict`: honest interpretation including negative or inconclusive findings
* `reproduction_command`: exact CLI command that regenerates the experiment
* `artifacts`: list of existing relative repository paths verified on disk

Run the validator after any edit:

```bash
.venv/bin/python scripts/validate_experiments.py
```
