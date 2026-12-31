# ADR 0001: Dual Track Pivot

* Status: Accepted
* Date: 2026-12-31
* Deciders: Fishstral research and engineering team

## Context

The initial Fishstral hypothesis asked whether adding marine hydroacoustic sonar school depth features (`school_depth_m`, `depth_spread_m`, `upper_share`, and `sonar_coverage`) reduces routine 1 hour dissolved oxygen forecasting error relative to water quality sensors alone.

Evidence across our verified benchmarks falsified that hypothesis as a primary product direction and revealed a sharper operational opportunity:

1. **Inconclusive sonar depth ablation on GIFAS (`EXP-001`)**: On `paired_sonar` (`n=176` to `200` overlapping hours, `10.5281/zenodo.5870744`), adding sonar depth shifted 1 hour MAE by only `+0.0184 pct_sat` for `Timestral 5M` (`T1` minus `T2`, 95 percent moving block bootstrap CI spans zero) and `+0.0169 pct_sat` for `Timestral 28M` (`T1_28M` minus `T2_28M`, CI spans zero). Sonar coverage suffered `37.9` percent day versus night missingness.
2. **Direct residual modeling and foundation priors dominate routine forecasting**: Residual target `XGBoost` (`X_res`) improved 1 hour MAE over direct level `XGBoost` (`X`) by `+1.1157 pct_sat` (`35.4` percent) on GIFAS. Across Preore 1 hour (`EXP-002`), Preore 20 minute (`EXP-004`), and Royer (`EXP-003`), zero shot `T1_28M` using only water quality and inlet hydraulic sensors won primary horizon MAE.
3. **Royer is not an independent validation farm (`EXP-003`)**: Audit of Royer and Pastres (`10.5281/zenodo.7309038`) established an exact `696` hour UTC match against Preore Campaign 1 (`0.0 mg/L` outlet and inlet dissolved oxygen difference, `3.55e-15 C` temperature difference), adding only daily biomass and weight estimates.
4. **Abrupt daytime raceway shocks defeat routine forecasting alone**: Below `7.0 mg/L`, severe operational shocks recorded `0.0` percent pre onset recall across every tested model even at 20 minute cadence (`0` of `6` episodes on Preore 20 minute; `0` of `7` on hourly Preore and Royer). Meanwhile, at the operational `dev_val_p10` threshold (`9.63 mg/L`), `T1_28M` doubled pre onset recall over Persistence (`40.0` percent versus `20.0` percent) and preempted `38.5` percent of episodes offline using median forecasts (`100.0` percent using `q10` with higher duty overhead).
5. **High frequency cadence exposes sensor noise trade offs (`EXP-005`)**: On Oman low cost IoT 5 minute tilapia windows (`MAD sigma 0.583 mg/L`, `4.9x` Preore), smooth predictors (`AquaPatch` at `0.4371 mg/L`, `OLS`, `X`, and `Timestral`) outperformed naive Persistence (`0.4971 mg/L` at 5 min, `0.7451 mg/L` at 30 min).
6. **Cameras excel at fish behavior that probes cannot see (`EXP-006`, `EXP-007`, `EXP-008`)**: Standalone camera benchmarks delivered strong feeding cessation detection on UFFIA (`RandomForest` `0.7917` accuracy, `0.9375` cessation AUROC at `6.72x` real time CPU), robust continuous tracking (`824` confirmed tracks up to `24.60 s` max duration on BoostCompTrack 40 s), and a `3.83x` F1 gain from fine tuning `YOLOv8n` plus `ByteTrack` on `CS_train` evaluated untouched on `TS_train`.

## Decision

Fishstral pivots from a single sonar augmented 1 hour oxygen forecasting pipeline to a **Dual Track Architecture**:

* **Track 1 (Sensor first short horizon oxygen control)**: Focus strictly causal forecasting on 5 minute to 24 hour horizons using optical dissolved oxygen probes, inlet hydraulics, calibrated probabilistic quantiles, and offline proactive aeration trigger replays. Exclude drifting covariates such as Preore exit `NO3` and never pair unrelated behavioral archives with sensor series.
* **Track 2 (School level camera intelligence)**: Evaluate standalone overhead and underwater cameras strictly for what water quality probes miss: feeding appetite and cessation detection, continuous school tracking and behavioral anomaly safety nets, and cross camera fish detector generalization.

Both tracks converge in a passive French rainbow trout raceway pilot protocol (`reports/trout_pilot_protocol.md`) requiring synchronized multi camera and probe logging before any closed loop actuation.

## Alternatives considered

1. **Continue investing in marine sonar depth fusion for 1 hour oxygen MAE**: Rejected because two pinned foundation model scales produced inconclusive gains (`~0.017` to `0.018 pct_sat`) while incurring `37.9` percent missingness and zero applicability to indoor or shallow trout raceways.
2. **Replace oxygen probes with cameras**: Rejected because probes provide direct physical `mg/L` measurements with calibrated intervals, while cameras cannot detect gradual dissolved oxygen drift prior to visible fish distress.
3. **Treat Royer as a separate benchmark farm**: Rejected after exact UTC audit proved strict subset identity with Preore Campaign 1.

## Consequences

* Positive: Clear separation of engineering responsibilities, honest alignment between sensors and operational value, zero cross domain contamination, and concrete pilot readiness gates (`G1` to `G11`).
* Negative: Track 2 behavioral metrics remain standalone until paired trout raceway pilot data is collected; acute `< 7.0 mg/L` operational shocks still require redundant hardware alarms and fail safe aeration relays.
* Follow up: Evaluate operational time series adapters (`timestral-ops`) separately for Track 1 and Track 2 tasks (see [ADR 0002](0002-timestral-ops-evaluation.md)).

## Evidence links

* [reports/decision_memo.md](../../reports/decision_memo.md)
* [reports/benchmark.md](../../reports/benchmark.md)
* [reports/trout_audit.md](../../reports/trout_audit.md)
* [reports/highfreq_benchmark.md](../../reports/highfreq_benchmark.md)
* [reports/trout_pilot_protocol.md](../../reports/trout_pilot_protocol.md)
* [experiments/registry.yaml](../../experiments/registry.yaml)
