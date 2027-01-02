# Fishstral Experiment Registry

The canonical machine readable record lives in [registry.yaml](registry.yaml) and is validated automatically by [scripts/validate_experiments.py](../scripts/validate_experiments.py) and `tests/test_repo_governance.py`.

## Plain language scorecard (before the technical table)

Think of these 18 experiments as an honest report card separated into what clearly worked, what showed promise with caveats, what failed or stayed inconclusive, and what still needs real hardware on a farm:

* **Genuinely strong results:** Forecasting dissolved oxygen ahead with `Timestral` on clean optical probes (`EXP-002`, `EXP-004`), generalizing zero shot to two real external aquaculture archives while rejecting three invalid public datasets (`EXP-018`), isolating real sensor faults with zero false drift tickets on healthy inlet probes (`EXP-014`), preserving `99.5%` of slow biofouling drift with an anchored physics virtual third probe (`EXP-016`), filling past sensor gaps for historical records (`EXP-010`), upgrading cross camera fish detection (`EXP-006`, `EXP-012` recall jump with a precision trade), and checking deterministic 2oo2/1oo2/2oo3 PLC interlock logic plus Modbus RTU mapping offline (`EXP-015`, offline emulation only).
* **Promising, with important caveats:** Cutting liquid oxygen use versus tuned Industrial PID in closed loop physics simulation (`EXP-017`, `offline_control_simulation` only; `PID+FF` held lower nominal RMSE), preempting gentle dips earlier with calibrated uncertainty bounds (`EXP-011`, offline replay only), telling feeding from stopping on overhead video (`EXP-007`, same tank recorded inside seven minutes with a tiny `Medium` test slice), and detecting sharp camera disturbances (`EXP-008`, 40 second clip with frequent baseline drift false alarms and synthetic fault injections).
* **Failed, weak, or inconclusive:** Adding sonar fish swimming depth to improve 1 hour salmon oxygen forecasts (`EXP-001`, inconclusive tie), relying on a noisy low cost analog probe (`EXP-005`, noise dominates), treating `Royer` as an extra farm (`EXP-003`, actually a slice of `Preore`), classifying upcoming oxygen drops with per window normalized embeddings (`EXP-009`, lost to direct forecasting), and feeding manual Oman phone notes into forecast models (`EXP-013`, null or negative lift because zero pump shutoffs overlapped telemetry).
* **Still requires physical farm hardware:** Real `99.9%` safety with very few false alarms cannot be proven on offline historical files alone. It requires installing two optical outlet probes side by side, hardwired 1 second pump/flow/LOX/power switches, calibrated cameras across multiple days and tanks, and running a safe passive shadow trial on a working trout farm.

## Verified Experiments

| ID | Title | Plain language meaning | Track | Status | Headline Result |
| --- | --- | --- | --- | --- | --- |
| `EXP-001` | GIFAS 16 model oxygen and sonar depth ablation | Tested whether watching how deep salmon swim helps predict oxygen 1 hour ahead; it basically tied sensor only forecasts, while predicting oxygen changes instead of raw levels helped tree models a lot. | Track 1 | `verified` | Sonar depth inconclusive (`+0.0184` 5M, `+0.0169` 28M `pct_sat`); `X_res` beats `X` by `+1.1157` |
| `EXP-002` | Preore 1 h freshwater trout benchmark | Tested oxygen forecasting on hourly Italian trout raceway logs; `Timestral` beat simple guessing cleanly, especially when given inlet water readings. | Track 1 | `verified` | `T1_28M` wins 1 h MAE (`0.2311 mg/L`); `T1` wins 6 h (`0.4324 mg/L`) |
| `EXP-003` | Royer and Pastres 417/279 subset audit and benchmark | Checked whether a second public trout dataset was an independent farm; exact matching proved it is a 696 hour slice of `Preore` Campaign 1, not a new farm. | Track 1 | `verified` | `T1_28M` wins 1 h MAE (`0.4248 mg/L`); exact `696 h` subset of Preore C1 |
| `EXP-004` | Preore 20 min forecasting and offline aeration replay | Re ran `Preore` at 20 minute steps; `Timestral` won every horizon, though offline valve replay is historical only and sudden daytime crashes still gave zero advance warning. | Track 1 | `offline_replay` | `T1_28M` wins all horizons (`0.1918 mg/L` at 20 min); `38.5%` median / `100.0%` q10 offline preemption at `9.63 mg/L` |
| `EXP-005` | Oman low cost IoT 5 min tilapia benchmark | Tested a cheaper analog oxygen probe; raw sensor jitter swamped forecasting models, showing industrial optical probes are needed for dependable warnings. | Track 1 | `verified` | `AquaPatch` wins 5 min MAE (`0.4371 mg/L`) under `MAD sigma 0.583` noise |
| `EXP-006` | BoostCompTrack OpenCV vs YOLOv8n plus ByteTrack | Compared classical image processing against a fine tuned `YOLOv8n` detector on a separate camera; the neural model spotted far more fish and cut counting error nearly in half. | Track 2 | `verified` | `3.83x` F1 gain (`0.1326` to `0.5085`) and `46.3%` count MAE cut on `TS_train` |
| `EXP-007` | UFFIA 5 fps baseline vs clean dedup 25 fps Timestral Ops | Measured whether camera motion models can tell feeding from stopping; after removing duplicated video frames, accuracy reached `91.7%`, though all clips came from one tank in seven minutes. | Track 2 | `verified` | `TimestralOps_5M_pure` reaches `0.9167` acc and `0.9922` cessation AUROC; period `6` telecine audit caught raw `15 fps` shortcut |
| `EXP-008` | BoostCompTrack 40 s continuous anomaly stress test | Watched 40 seconds of swimming video for sudden changes; sharp shifts stood out above drift, but a 20 second baseline caused many false alarms and sudden lethargy went missed. | Track 2 | `offline_fault_injection` | `824` tracks (max `24.60 s`), `0/20` normal false alarms for `IsolationForest`, 3 of 4 fault channels detected |
| `EXP-009` | Preore 20 min causal pre onset event classifier | Tried classifying upcoming low oxygen dips directly with `timestral-ops`; it honestly lost to regular forecasting because per window scaling dropped exact oxygen levels in `mg/L`. | Track 1 | `verified` | Honest loss: `TimestralOps_5M_pure` `0.6785` vs `T1_28M` regression `0.8596` AUROC at `9.63 mg/L` |
| `EXP-010` | Bidirectional retrospective probe gap imputation | Tested filling missing past probe readings by looking both before and after each gap; worked cleanly for historical logs, never for live forecasting. | Cross cutting | `offline_retrospective` | Wins `6/6` slices over linear and forward only; `5M bidir` recommended CPU default (`~0.09` to `0.12 s/block`) |
| `EXP-011` | Preore 20 min split CQR and trigger Pareto frontier | Calibrated forecast error bands on validation data to balance early valve starts against false alarms; caught more gentle dips in offline replay without touching test data. | Track 1 | `offline_replay` | `T1_28M_CQR`: `69.2%` preemption at `1.24 FA/day` (`alpha=0.32`); pure zero shot `T1_28M` beats `AquaPatch` blend |
| `EXP-012` | Multi source `YOLOv8n v2` plus `ByteTrack` benchmark | Trained the fish detector on six public image sets with zero test leakage; recall and count accuracy jumped strongly while precision dipped and counts shifted slightly high. | Track 2 | `verified` | `290` frames / `5,160` boxes, `0` `TS_train` leaks; `61.9%` recall (`+19.9 pp`), `-45.6%` MAE vs `v1`, precision `-9.9 pp` |
| `EXP-013` | Oman 1 min raw telemetry operational covariate ablation | Tested whether manual phone notes about farm tasks helped 1 minute forecasts; they hurt or gave zero gain because logged pump shutoffs did not overlap live sensor windows. | Track 1 | `verified` | Null/negative manual ops lift (`0` pump shutoffs overlapped telemetry; `X_res` worse at 5, 15, 30 min; `T1_5M` max diff `0.0009 mg/L`) |
| `EXP-014` | Causal three layer safety supervisor real fault benchmark | Wrapped forecasts in fault isolation, silent pre boost, and immediate critical alarm bypass; isolated every recorded fault and caught all test crashes below `7.0 mg/L`, though morning probe lifts still confound real farm logs. | Track 1 | `verified` | `16/16` faults isolated, `6/6` Preore test critical `< 7.0 mg/L` capture (`0` tick bypass), `69.2%` silent preemption (`0` pages), `0.51` vs `1.16` pages/day, `0` GIFAS air pages, `0` false drift tickets |
| `EXP-015` | Layer 1 hardware ready PLC interlock offline emulation and Modbus RTU map | Built a pure Python emergency interlock simulating two probes, optional virtual third probe (`2oo3_hybrid`), and hardwired farm switches with no AI in the alarm path; passed all 20 offline scenarios fast, awaiting real farm wiring. | Track 1 | `offline_hardware_emulation` | `20/20` deterministic scenarios passed (`0` tick, zero AI gating); `0.001153 ms/tick` mean, `0.001375 ms/tick` p99 (`< 1.0 ms` target); Modbus map added |
| `EXP-016` | Physics mass balance virtual third probe (EKF plus CUSUM) | Predicted exit oxygen from inlet oxygen, water temperature, and Benson and Krause saturation to spot slow sensor drift; caught `7/10` injected drifts versus `1/5` fixed high alarm, though single probe residuals cannot separate morning probe lifts from pump failures. | Track 1 | `verified` | `99.5%` drift preserved (`0.0` causal diff); `0.4608` val / `1.0481` test MAE; `7/10` directional CUSUM recall vs `1/5` fixed `> 14.0 mg/L` |
| `EXP-017` | Closed loop Industrial PID vs Fishstral Conformal MPC simulation | Simulated a trout raceway driven by real Preore inlet data comparing PID and Conformal MPC; saved oxygen and valve wear cleanly during biofouling while `PID+FF` held lower nominal RMSE and PLC override tripped at `0` ticks on flow loss. | Track 1 | `offline_control_simulation` | Nominal LOX `-6.04%` / `-6.92%` vs PID; neg fouling `-28.31%` LOX; pos fouling `864` vs `7,725` min `< 8.5 mg/L`; `47` tick flow loss override |
| `EXP-018` | Free public external validation and forensic audit | Audited five open aquaculture datasets; threw out three synthetic or repeated tables, validated `Timestral` zero shot on two real tank archives, and linked higher oxygen to higher salmon feed intake. | Cross cutting | `verified` | `13,295` real rows (`0` synthetic), `3/5` rejected; Trial A/B `1h` to `12h` and Cure4Aqua `1d` to `3d` beat `P`; `+12.36%` / `+8.89%` rel feed (`p=0.00115`) |

## Schema Rules for Adding New Runs

Every entry appended to [registry.yaml](registry.yaml) must include:

* `id`: unique identifier matching `EXP-NNN` (for example `EXP-011`)
* `title`: concise description of the experiment
* `track`: one of `track1`, `track2`, or `cross_cutting`
* `status`: one of `verified`, `offline_replay`, `offline_retrospective`, `offline_fault_injection`, `offline_hardware_emulation`, `offline_control_simulation`, or `superseded`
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
