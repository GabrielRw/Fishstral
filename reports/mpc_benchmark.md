# EXP-017: Closed loop control benchmark comparing Industrial PID and Fishstral Conformal MPC

## Plain language summary

We built a simulated rainbow trout raceway driven by real water inlet oxygen and temperature logs from the `Preore` farm (`13.75` days of untouched test data) and pitted five oxygen controllers against each other across clean operation, two kinds of slow sensor biofouling, and a sudden pump failure. On clean sensors, `Fishstral Conformal MPC` used `6.04%` to `6.92%` less liquid oxygen than a tuned `Industrial PID` (`521.12` and `516.22 kg` vs `554.59 kg`), and adding the `2oo3` physics virtual probe cut valve travel by `7.72%`, while trading slightly more gentle dips into the `8.13` to `8.50 mg/L` band (`189` and `878` minutes vs `0` for `Industrial PID`). When Probe A fouled downward by `1.2 mg/L`, the `2oo3` controller isolated the bad probe at day `4.50` and saved `28.31%` oxygen versus PID (`517.31` vs `721.60 kg`). When Probe A fouled upward by `1.2 mg/L`, single probe controllers spent `7,084` to `8,075` minutes below `8.5 mg/L` (`7.01` to `7.53 mg/L` minimum), whereas `2oo3` isolated Probe A at day `4.64` and cut warning minutes by `88.8%` (`864` vs `7,725` minutes, minimum `8.02 mg/L`).

Disclaimer: this report is a physics simulation (`is_closed_loop_control_simulation: true`), not closed loop validation on live fish or physical valves. All numbers below are measured from deterministic seed `42` runs with zero external downloads and zero test peeking.

## 1. Plant model and real data forcing

The simulator (`src/control/raceway_plant.py`) models a commercial freshwater rainbow trout raceway at `Preore` and `Royer` scale on `1` minute ticks integrated with `4` substep `RK4`:

| Parameter | Value | Physical basis |
| --- | ---: | --- |
| Raceway volume | `240.0 m3` | Typical flow through trout raceway (`40 m x 6 m x 1.0 m`) |
| Nominal flow | `12.0 m3/min` | `20` minute hydraulic retention time (`3` exchanges per hour) |
| Hydraulic inlet delay | `6 min` | Discrete ring buffer pipe and channel lag |
| LOX valve actuator lag | `3.0 min` | First order lag, rate limit `0.25 / min`, concave kLa saturation |
| Oxygen transfer efficiency | `0.85` | Pressurized pure oxygen cone mass transfer |
| Stocking biomass | `18,000 kg` | `75 kg/m3` commercial trout raceway density |
| Base respiration | `0.255 mg/(L min)` | Q10 factor `2.1` referenced to `15.0 C` |
| Feeding SDA surges | `3x / day` | `07:00`, `12:00`, `17:00 UTC`, `+50%` peak with random appetite and timing jitter |
| Process disturbance | `AR(1)` | `phi = 0.96`, `sigma = 0.009 mg/(L min)` |
| Freshwater saturation | Benson and Krause (1984) | Standard `1 atm` polynomial |

Real inlet dissolved oxygen and temperature traces come strictly from `data/preore_20min.parquet` using exact chronological splits from `configs/preore_20min.yaml`, smoothly interpolated to `1` minute ticks with shape preserving `PCHIP` interpolation:

* Validation split (tuning and conformal calibration): `2020-08-11T22:00:00Z` to `2020-08-25T16:00:00Z` (`19,801` ticks, `13.75` days).
* Test split (untouched evaluation): `2020-08-25T16:20:00Z` to `2020-09-08T10:20:00Z` (`19,801` ticks, `13.75` days).

## 2. Controllers, sensor redundancy, and validation calibration

Every parameter was tuned strictly on validation and frozen before running test. Note that the `industrial_pid` and `industrial_pid_ff` grid searches selected parameters at the upper edge of our search grid (`kp = 0.75`, `ki = 0.14`, `ff_gain = 0.85`), meaning an even wider grid could tighten reactive PID tracking slightly further.

| Controller | Sensor input | Layer 1 PLC flow interlock | Biofouling handling | Validation tuned settings |
| --- | --- | --- | --- | --- |
| `on_off_relay` | Single Probe A | No | None, follows fouled Probe A | ON `< 8.5 mg/L`, OFF `> 9.5 mg/L` |
| `industrial_pid` | Single Probe A | No | None, follows fouled Probe A | Setpoint `9.0`, deadband `0.15`, `kp 0.75`, `ki 0.14`, `kd 0.10`, `1 min` debounce |
| `industrial_pid_ff` | Single Probe A | No | None, adds nominal meal bias | Same PID plus meal `ff_gain 0.85` |
| `fishstral_conformal_mpc` | Single Probe A | Yes (`0` tick) | None in single probe mode | `60 min` lookahead, `ref 8.95`, `w_lox 0.35`, `w_track 1.20`, `w_slew 0.60`, `w_warn 18.0`, `w_crit 220.0`, `observer_gain 0.035` |
| `fishstral_mpc_2oo3` | Probe A, Probe B, inline physics EKF (`2oo3`) | Yes (`0` tick) | Median voting plus anchored two sided CUSUM isolation | Same MPC plus `slack 0.22`, `threshold 12.0`, `ekf_q_do 0.008`, `ekf_q_bias 0.0`, `ekf_r_probe 0.02` |

The MPC predictor is strictly causal: it reads only current and past inlet readings (including water already inside the `6` minute pipe buffer), forecasts future inlet DO with a `6` hour exponential mean reversion filter, and never inspects future forcing rows. One sided split conformal lower margins were calibrated on `1,939` validation origins at `alpha = 0.15` (finite sample level `0.850438`), giving `q = 0.2276 mg/L` at `10` minutes, `0.4700 mg/L` at `30` minutes, and `0.6091 mg/L` at `60` minutes.

Clean validation EKF `2oo3` audit (`src/control/mpc_benchmark.py`, zero imports from `virtual_probe.py`): `RMSE = 0.0370 mg/L`, maximum clean CUSUM statistic `1.2591`, `0` false drift detections, anchored threshold `12.0 mg/L`.

## 3. Head to head results on untouched Preore test forcing

All metrics below are measured directly from `results/mpc_benchmark_summary.json` (`is_closed_loop_control_simulation: true`, `seed = 42`).

### Scenario 1: `nominal_real_inlet` (clean dual probes)

| Controller | LOX (kg) | LOX savings vs PID | Valve TV | Wear reduction vs PID | Min `< 7.0` | Min `< 8.5` | Min DO (mg/L) | RMSE vs 9.0 | Drift tick | Mean / p99 step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `on_off_relay` | 601.04 | -8.38% | 1068.0 | -81.50% | 0 | 1050 | 8.103 | 0.670 | None | 0.000 / 0.000 |
| `industrial_pid` | 554.59 | 0.00% | 588.4 | 0.00% | 0 | 0 | 8.553 | 0.382 | None | 0.003 / 0.007 |
| `industrial_pid_ff` | 549.09 | +0.99% | 581.3 | +1.20% | 0 | 0 | 8.548 | 0.378 | None | 0.004 / 0.008 |
| `fishstral_conformal_mpc` | 521.12 | +6.04% | 582.2 | +1.06% | 0 | 189 | 8.251 | 0.401 | None | 0.294 / 0.591 |
| `fishstral_mpc_2oo3` | 516.22 | +6.92% | 543.0 | +7.72% | 0 | 878 | 8.132 | 0.435 | None | 0.299 / 0.609 |

### Scenario 2: `probe_a_negative_biofouling` (Probe A drifts `-1.2 mg/L`, days `3` to `10`)

| Controller | LOX (kg) | LOX savings vs PID | Valve TV | Wear reduction vs PID | Min `< 7.0` | Min `< 8.5` | Min DO (mg/L) | RMSE vs 9.0 | Drift tick / probe | Mean / p99 step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `on_off_relay` | 773.07 | -7.13% | 1274.0 | -97.98% | 0 | 443 | 8.148 | 1.160 | None | 0.000 / 0.000 |
| `industrial_pid` | 721.60 | 0.00% | 643.5 | 0.00% | 0 | 0 | 8.553 | 0.898 | None | 0.004 / 0.008 |
| `industrial_pid_ff` | 718.42 | +0.44% | 654.9 | -1.77% | 0 | 0 | 8.548 | 0.891 | None | 0.004 / 0.008 |
| `fishstral_conformal_mpc` | 647.13 | +10.32% | 644.9 | -0.22% | 0 | 38 | 8.386 | 0.663 | None | 0.293 / 0.586 |
| `fishstral_mpc_2oo3` | 517.31 | +28.31% | 548.5 | +14.76% | 0 | 768 | 8.131 | 0.432 | `6477` (`probe_a`) | 0.287 / 0.593 |

### Scenario 3: `probe_a_positive_fouling_masked_drop` (Probe A drifts `+1.2 mg/L`, days `3` to `10`)

| Controller | LOX (kg) | LOX savings vs PID | Valve TV | Wear reduction vs PID | Min `< 7.0` | Min `< 8.5` | Min DO (mg/L) | RMSE vs 9.0 | Drift tick / probe | Mean / p99 step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `on_off_relay` | 443.75 | -8.14% | 800.0 | -64.45% | 0 | 7084 | 7.008 | 0.804 | None | 0.000 / 0.000 |
| `industrial_pid` | 410.36 | 0.00% | 486.5 | 0.00% | 0 | 7725 | 7.532 | 0.726 | None | 0.004 / 0.007 |
| `industrial_pid_ff` | 403.12 | +1.76% | 464.1 | +4.60% | 0 | 8075 | 7.519 | 0.749 | None | 0.004 / 0.008 |
| `fishstral_conformal_mpc` | 408.53 | +0.45% | 494.3 | -1.60% | 0 | 7988 | 7.484 | 0.706 | None | 0.261 / 0.572 |
| `fishstral_mpc_2oo3` | 515.43 | -25.60% | 548.3 | -12.72% | 0 | 864 | 8.020 | 0.434 | `6685` (`probe_a`) | 0.311 / 0.618 |

### Scenario 4: `sudden_pump_flow_loss` (`65%` flow drop for `45` minutes on day `7`)

| Controller | LOX (kg) | LOX savings vs PID | Valve TV | Wear reduction vs PID | Min `< 7.0` | Min `< 8.5` | Min DO (mg/L) | RMSE vs 9.0 | PLC override ticks | Mean / p99 step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `on_off_relay` | 602.29 | -8.38% | 1070.0 | -80.88% | 0 | 1059 | 8.103 | 0.670 | 0 | 0.000 / 0.000 |
| `industrial_pid` | 555.72 | 0.00% | 591.6 | 0.00% | 0 | 0 | 8.553 | 0.382 | 0 | 0.004 / 0.007 |
| `industrial_pid_ff` | 550.39 | +0.96% | 582.8 | +1.49% | 0 | 0 | 8.548 | 0.378 | 0 | 0.003 / 0.004 |
| `fishstral_conformal_mpc` | 525.15 | +5.50% | 581.6 | +1.69% | 0 | 189 | 8.251 | 0.482 | 47 | 0.284 / 0.594 |
| `fishstral_mpc_2oo3` | 519.92 | +6.44% | 543.0 | +8.21% | 0 | 878 | 8.132 | 0.511 | 47 | 0.277 / 0.585 |

![Closed loop raceway benchmark comparing PID and Conformal MPC](figures/mpc_vs_pid_benchmark.png)

## 4. Honest trade offs and failure mode analysis

1. **Nominal oxygen savings versus tight setpoint tracking:** On clean sensors, `industrial_pid_ff` achieved the lowest RMSE against `9.0 mg/L` (`0.378` vs `0.401` and `0.435` for MPC) and zero minutes below `8.5 mg/L`. Conformal MPC saved `6.04%` to `6.92%` LOX by letting DO glide closer to the lower operating margin (`mean 9.036` to `9.052` vs `9.146` to `9.165 mg/L`) rather than holding rigid error above `9.0`.
2. **Compute latency:** PID completes in `0.003` to `0.004 ms` per tick. Conformal MPC averages `0.261` to `0.311 ms` per tick (`p99 <= 0.618 ms`), still orders of magnitude faster than a `1` minute or `1` second PLC control cycle.
3. **Biofouling requires sensor redundancy:** Single probe `fishstral_conformal_mpc` cannot catch slow Probe A drift on its own. It still wasted `+126.01 kg` LOX on negative fouling compared to its clean run and spent `7,988` minutes below `8.5 mg/L` on positive fouling. Anchoring the physics virtual third probe (`ekf_q_bias = 0.0`) with a dual probe disagreement freeze guard was critical: during development, an unanchored `ekf_q_bias` allowed slow drift to pull the virtual probe toward fouled Probe A and falsely isolate Probe B.
4. **Positive fouling LOX sign flip is expected:** In Scenario 3, `fishstral_mpc_2oo3` used `25.60%` more LOX than PID (`515.43` vs `410.36 kg`) precisely because PID was blinded into under dosing oxygen (`7,725` minutes below `8.5 mg/L`, min `7.532 mg/L`) while `2oo3` maintained safe DO (`mean 9.033 mg/L`, min `8.020 mg/L`).
5. **Pump flow loss override trades brief hyperoxia for guaranteed survival:** On day `7`, the Layer 1 PLC low flow interlock tripped at `0` tick delay (`47` override ticks including the `2` tick recovery hold) and opened the valve to `1.0`, pushing DO temporarily to roughly `15.8 mg/L` because the real inlet DO was high (`> 12 mg/L`). Reactive PID stayed near `9.0 mg/L` without dipping below `7.0 mg/L` in that specific `45` minute window. On a real farm, pairing the flow interlock with an upper DO cap prevents unnecessary hyperoxia during mild flow reductions.
6. **Simulation caveat and metabolic disturbance aliasing:** This model matches `Preore` inlet DO, inlet temperature, and raceway hydraulic scale, but uses simplified well mixed tank dynamics, an idealized first order valve curve, and no fish behavioral avoidance or real liquid oxygen pipeline boil off losses. During synthetic stress testing, we also observed that a large transient unmodeled metabolic drop (`-0.047 mg/(L min)`) coinciding in sign with early biofouling can temporarily align a pure physics virtual probe with the drifting sensor; long run `Preore` evaluation avoided this aliasing, isolating `probe_a` cleanly on both drifts.
