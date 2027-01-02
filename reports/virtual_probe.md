# EXP 016: physics mass balance virtual third probe, 2oo3 hybrid PLC voting, and Modbus RTU map

## Plain language summary

We built a physics based virtual third dissolved oxygen probe (`src/safety/virtual_probe.py`) that predicts raceway exit oxygen from inlet oxygen, water temperature, Benson and Krause freshwater saturation, and diurnal respiration rhythms without peeking at future data. By anchoring an Extended Kalman Filter tightly to the physical mass balance (`99.5%` of a slow `+1.0 mg/L` 7 day biofouling ramp preserved in the innovation residual, compared to only `13.2%` for an unanchored Kalman filter), the system can flag slow sensor drift with a two sided CUSUM detector calibrated strictly on validation water. We also extended the deterministic PLC interlock (`src/safety/plc_interlock.py`) with backward compatible 2oo3 hybrid voting and 1oo2 virtual auditing, and documented an IEC 61131-3 OpenPLC / Modbus RTU register contract (`src/safety/modbus_map.py`). All hardware execution remains offline software emulation (`is_offline_hardware_emulation: true`), and all drift injection benchmarks are explicitly tagged (`is_injected_drift_eval: true`).

## 1. Provenance, splits, and honesty disclosures

| Item | Value | Notes |
|---|---|---|
| Primary archive | `data/preore_20min.parquet` | 4,954 observed 20 minute rows; 2,537 dev rows with raw inlet probe |
| Exact chronological split | `dev` 2,972 / `val` 991 / `test` 991 | From `configs/preore_20min.yaml` (`val_start_utc` 2020/08/11 22:00 UTC, `test_start_utc` 2020/08/25 16:20 UTC) |
| Secondary biomass check | `data/royer.parquet` | 696 hourly rows; **NOT an independent farm** (strict subset of Preore Campaign 1, Zenodo 7309038) |
| Injected drift evaluation | `is_injected_drift_eval: true` | Synthetic ramps and steps added strictly to real Preore test observations |
| PLC interlock verification | `is_offline_hardware_emulation: true` | Pure Python stdlib simulation; never wired to a live farm PLC or RS485 bus |
| Causal invariance proof | `max_state_diff == 0.0` | Verified across `x_pred`, `x_post`, `innovation`, `s_pos`, `s_neg`, `drift_flag` under `+9999.0` and `-9999.0` future mutations at row 4,023 |

Benson and Krause (1984) freshwater oxygen saturation at 1 atm (`pressure_atm = 1.0`, since Preore lacks a barometric sensor): `14.6208 mg/L` at 0 C, `11.2879 mg/L` at 10 C, `10.0839 mg/L` at 15 C, `9.0924 mg/L` at 20 C, and `8.2635 mg/L` at 25 C.

## 2. Anchored EKF mass balance model and clean test accuracy

Fitted strictly on `dev` using physically constrained least squares (`g_in = 0.0839`, `k_sat = 0.0134`, `r0 = 0.0528` with Arrhenius temperature factor `1.07^(T - 15)`, `b_dt = -0.0943`, diurnal 1st and 2nd harmonics, stable Jacobian `F = 0.9027`). Process noise `q_proc = 0.0001` and measurement noise `r_meas = 1.0` keep the mean Kalman gain at `0.0005`.

| Split | Rows | EKF MAE (mg/L) | EKF RMSE (mg/L) | Residual bias (mg/L) | Residual median (mg/L) | Residual std (mg/L) | False / drift alarm episodes |
|---|---|---|---|---|---|---|---|
| Validation (`val`) | 991 | 0.4608 | 0.7338 | -0.1651 | +0.0249 | 0.7150 | 0 |
| Clean test (`test`) | 991 | 1.0481 | 1.4271 | -0.9539 | -0.8041 | 1.0614 | 0 positive, 2 negative |

Honest finding on unmodified Preore test: exit minus inlet DO widened from `-1.41 mg/L` in `dev` and `-1.43 mg/L` in `val` to `-2.02 mg/L` in `test`, even though cooler water (`13.88 C` vs `16.38 C` in `val`) raised Benson and Krause saturation by `+0.55 mg/L`. Without biomass, flow meter, or maintenance logs on Preore Campaign 3, the anchored physics probe faithfully reports this real late summer negative shift (`2` negative drift episodes on unmodified test, `0` positive drift episodes).

### Why anchoring matters: Kalman gain ablation (`+1.0 mg/L` 7 day ramp)

| Setting | `q_proc` | `r_meas` | Mean gain `K` | Clean test MAE (mg/L) | Clean test RMSE (mg/L) | Drift preserved (mg/L) | Drift preserved (%) |
|---|---|---|---|---|---|---|---|
| `pure_physical_anchor_q0` | 0.0 | 1.0 | 0.0000 | 1.0525 | 1.4320 | 1.0000 | 100.0% |
| `anchored_ekf_q1e4` (selected) | 0.0001 | 1.0 | 0.0005 | 1.0481 | 1.4271 | 0.9951 | 99.5% |
| `moderate_ekf_q1e3` | 0.001 | 1.0 | 0.0053 | 1.0115 | 1.3859 | 0.9544 | 95.4% |
| `loose_ekf_q2e2` | 0.02 | 0.2 | 0.2166 | 0.4605 | 0.7246 | 0.3368 | 33.7% |
| `unanchored_kf_q2e1` | 0.2 | 0.1 | 0.7213 | 0.2710 | 0.4883 | 0.1323 | 13.2% |

An unanchored Kalman filter achieves lower apparent MAE (`0.2710 mg/L`) only by chasing the drifting probe and erasing `86.8%` of slow biofouling drift.

## 3. Controlled biofouling drift injection (`is_injected_drift_eval: true`)

Two sided Huberized CUSUM parameters calibrated strictly on `val` (`mu0 = +0.0249`, `sigma0 = 0.4416`, `k_sigma = 0.5`, `clip_z = 3.0`, `margin = 1.15`): `h_pos = 54.43`, `h_neg = 307.32`, `h_sym = 307.32`. Clean test baseline has `12` ticks `< 7.0 mg/L` and `0` ticks `> 14.0 mg/L`.

| Profile | Directional CUSUM detected | Dir TTD (h) | Dir drift at detect (mg/L) | Symmetric CUSUM detected | Fixed `< 7.0` ticks | Fixed `> 14.0` ticks |
|---|---|---|---|---|---|---|
| `ramp_pos_0_5_7d` | False | n/a | n/a | False | 4 (down 8) | 0 |
| `ramp_pos_0_5_14d` | False | n/a | n/a | False | 6 (down 6) | 0 |
| `ramp_pos_1_0_7d` | True | 131.67 | +0.7853 | False | 2 (down 10) | 0 |
| `ramp_pos_1_0_14d` | False | n/a | n/a | False | 2 (down 10) | 0 |
| `ramp_neg_1_0_7d` | True | 92.00 | -0.5487 | True | 25 (up 13) | 0 |
| `ramp_neg_1_0_14d` | True | 112.67 | -0.3414 | True | 21 (up 9) | 0 |
| `ramp_neg_1_3_7d` | True | 80.00 | -0.6203 | True | 37 (up 25) | 0 |
| `ramp_neg_1_3_14d` | True | 108.67 | -0.4281 | True | 32 (up 20) | 0 |
| `step_pos_1_5` | True | 7.00 | +1.5000 | True | 0 (down 12) | 9 |
| `step_neg_1_5` | True | 41.33 | -1.5000 | True | 61 (up 49) | 0 |

Overall recall on raw unmodified Preore test: directional CUSUM `7/10` (`70.0%`, `5/5` negative drift and `2/5` positive drift); symmetric CUSUM `6/10` (`60.0%`); fixed `> 14.0 mg/L` alarm `1/5` (`20.0%`) on positive drift. Positive biofouling ramps (`+0.5` and `+1.0 mg/L`) were partly masked by the real `-0.8041 mg/L` median late summer residual shift on raw test. Critically, fixed DO threshold alarms fail silently under upward drift: `+1.5 mg/L` drops `< 7.0 mg/L` ticks from `12` to `0` while tripping `> 14.0 mg/L` only `9` times, whereas downward drift floods operators with up to `49` extra `< 7.0 mg/L` ticks.

![Preore virtual probe, injected biofouling CUSUM traces, and EKF drift preservation](figures/virtual_probe_cusum.png)

## 4. Honest audit of Preore's 6 test drops below 7.0 mg/L

| Episode start (UTC) | Ticks | Min exit DO (mg/L) | Inlet DO at min (mg/L) | EKF pred at min (mg/L) | Innovation at min (mg/L) |
|---|---|---|---|---|---|
| 2020/08/28 08:00 | 2 | 5.84 | 14.54 | 11.327 | -5.487 |
| 2020/09/03 11:00 | 1 | 6.61 | 13.82 | 12.884 | -6.274 |
| 2020/09/05 08:40 | 2 | 6.71 | 12.23 | 11.386 | -4.676 |
| 2020/09/06 10:20 | 2 | 6.20 | 14.03 | 11.851 | -5.651 |
| 2020/09/07 08:20 | 3 | 6.66 | 13.39 | 11.515 | -4.855 |
| 2020/09/08 09:20 | 2 | 6.26 | 13.50 | 12.126 | -5.866 |

All `6` episodes (`12` ticks) produce large negative innovation residuals (minimum per episode `-4.676` to `-6.274 mg/L`; across all `12` ticks `-4.500` to `-6.274 mg/L`) because inlet oxygen remained high (`11.88` to `14.54 mg/L`). However, **single probe physics residuals alone cannot separate unlogged morning probe lifts from real pump or flow stoppages**, because stagnant exit water depletes while inlet stays oxygenated in both cases. Physical separation still requires dual co located exit probes or a hardwired flow switch / pump current transducer.

## 5. Secondary Royer biomass check (non independent subset)

`data/royer.parquet` is a strict 696 hour subset of Preore Campaign 1 (`dev` 417, `val` 139, `test` 140) and is **not an independent farm**. Over that 29 day window, `leo_biomass_kg` ranges from `20,464` to `21,443 kg` (mean `20,850.0`, std `284.3`, under `1.5%` coefficient of variation).

| Model | Test MAE (mg/L) | Test RMSE (mg/L) | Test bias (mg/L) | Residual std (mg/L) | Jacobian `F` |
|---|---|---|---|---|---|
| Without biomass | 0.8368 | 1.0455 | -0.2275 | 1.0205 | 0.5989 |
| With `leo_biomass_kg` | 0.8441 | 1.0510 | -0.2479 | 1.0213 | 0.5909 |

Delta (`with - without`): `+0.0073 mg/L`. With nearly constant biomass over 29 days, scaling Arrhenius respiration by daily biomass provides no measurable accuracy improvement on this short subset.

## 6. Hybrid 2oo3 PLC interlock and OpenPLC / Modbus RTU map

`src/safety/plc_interlock.py` remains 100 percent backward compatible when `virtual_do_ok` is False. When `virtual_do_ok` is True and `virtual_do_mg_l` is finite inside range:

1. Diverging dual physical probes activate `2oo3_hybrid` median voting, flagging the outlier farthest from `virtual_do_mg_l` as `suspect_probe`, and firing instant `TIER_2_EMERGENCY_INTERLOCK` if the 2oo3 median falls below `7.0 mg/L`.
2. A single surviving physical probe at or above `7.0 mg/L` emits `TIER_0_PROBE_DIVERGENCE` (`1oo2_virtual_audit`) whenever `virtual_cusum_drift` is True or `abs(probe - virtual_do_mg_l) >= virtual_divergence_mg_l` (`1.5 mg/L`), while still firing instant `TIER_2_EMERGENCY_INTERLOCK` if the surviving probe drops below `7.0 mg/L`.
3. Two agreeing critical physical probes (`2oo2_dual_drop`), dual probe loss (`0oo2_dual_probe_loss`), and all hardwired utility trips always override the virtual probe immediately.

Verification (`results/plc_interlock_verification.json`, `is_offline_hardware_emulation: true`): `20/20` scenarios passed (`14` existing plus `6` new hybrid scenarios), mean latency `0.001153 ms/tick`, p99 latency `0.001375 ms/tick` (under `1.0 ms` target). `src/safety/modbus_map.py` maps all inputs, outputs, and coils to IEC 61131-3 OpenPLC addresses (`%IW0` to `%IW5`, `%QW0` to `%QW4`, `%QX0.0` to `%QX0.3`, `%IX0.0` to `%IX0.2`) using scaled `int16` registers (`0.01` resolution, `-32768` invalid sentinel) with deterministic round trip helpers.
