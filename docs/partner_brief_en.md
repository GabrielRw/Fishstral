# Fishstral Partner Brief (English)

**Open source oxygen intelligence and drift auditing for trout raceways**

Prepared for aquaculture equipment distributors, PLC integrators, liquid oxygen (LOX) suppliers, and trout farm managers.

## The Farmer Problem

Trout raceways run on tight dissolved oxygen margins. Three everyday problems cost farms money and sleep:

1. **Liquid oxygen waste.** Fixed threshold relays and conservative PID loops over inject oxygen during calm periods to stay safe before feedings or warm afternoons.
2. **Silent biofouling drift.** A single optical probe coated in algae slowly reads higher than reality, hiding low oxygen stress until fish lose appetite or worse.
3. **Nuisance alarms.** Morning probe lifts, rinsing, and single sensor glitches page staff unnecessarily, eroding trust in real emergency warnings.

## Zero Risk Offer: 60 Day Read Only Shadow Pilot

Fishstral sits beside your existing OxyGuard controller, PLC cabinet, and emergency LOX solenoids in strict **Read Only Shadow Mode**.

* Zero writes to valves, relays, or alarm coils (`read_only=True` enforced in software and blocked in audit logs).
* Pure Python standard library edge gateway (`src/edge/shadow_gateway.py`) with Docker Compose packaging.
* Delivers a factual 60 day audit comparing existing alarms and LOX usage against Fishstral virtual probe drift alerts and proactive oxygen forecasts.

## Verified Evidence and Honest Limits

Every number below comes from reproducible experiments on real public datasets or clearly labeled offline simulations.

| Experiment | Validation Type | Verified Result | Honest Limitation |
| --- | --- | --- | --- |
| `EXP-004` Proactive trigger replay | Offline historical replay | `38.5%` median (`100%` raw `q10` at `7.77 FA/day`) preemption on Preore 20 min | Not closed loop valve control; fixed 20 min ramp assumption |
| `EXP-014` Three layer safety supervisor | Offline historical replay | `16/16` fault episodes isolated; `6/6` test critical drops caught at `0` tick delay; `0.51` vs `1.16` human pages per day | All `8` archive drops occurred `08:00` to `11:40 UTC` alongside probe lifts; hardware switches required |
| `EXP-015` Hybrid PLC interlock | Offline hardware emulation | `20/20` deterministic scenarios passed (`2oo2`, `1oo2`, `2oo3_hybrid`); `0.0012 ms/tick` mean latency | Verified in Python stdlib software, not yet wired to a live farm PLC |
| `EXP-016` Virtual third probe | Real archive plus injected drift | Anchored EKF preserves `99.5%` of slow drift (vs `13.2%` unanchored); `7/10` injected profiles caught | Clean test MAE `1.0481 mg/L`; single probe cannot separate lifts from pump loss |
| `EXP-017` Conformal MPC vs PID | Closed loop simulation | `6.04%` (single probe) and `6.92%` (`2oo3`) LOX saved vs tuned PID; `28.31%` saved during negative fouling; `88.8%` fewer warning minutes under positive fouling | Simulation estimate; `industrial_pid_ff` held tighter nominal RMSE (`0.3778` vs `0.4012 mg/L`) |
| `EXP-018` External validation | Real external plus forensic audit | `13,295` real rows kept; `3` of `5` public datasets forensically rejected; `+8.89%` to `+12.36%` feed intake at high DO (`p = 0.00115`) | Zero shot models trail persistence at `24 h` during unannounced Trial B setpoint ramp |

We never claim `99%` autonomous safety or `0` false alarms from offline archives alone.

## Illustrative Annual LOX Savings (Simulation Estimates)

Values below apply `EXP-017` **simulation estimates** (`6.04%` conservative single probe, `6.92%` `2oo3` nominal, `28.31%` during biofouling episodes) to illustrative farm LOX budgets. **These are simulation estimates to verify on site during a 60 day read only shadow pilot.**

| Annual LOX Spend (EUR) | Conservative `6.04%` (EUR/yr) | `2oo3` Nominal `6.92%` (EUR/yr) | Upside During Drift `28.31%` (EUR/yr) |
| --- | --- | --- | --- |
| `20,000` | `1,208` | `1,384` | `5,662` |
| `50,000` | `3,020` | `3,460` | `14,155` |
| `100,000` | `6,040` | `6,920` | `28,310` |

## Hardware Compatibility

* **Protocols:** Modbus RTU over RS485 (`9600` baud `8N1`) and Modbus TCP read only mirrors.
* **Probes:** Yosemitech Y504-A, generic RS485 optical dissolved oxygen probes, and scaled `%IW` mirrors from OxyGuard or analog 4 to 20 mA transmitters.
* **Controllers:** OpenPLC, Siemens S7 (TIA Portal SCL), Codesys, and Linux industrial gateways running Docker.
* **License:** Apache License 2.0 (free to inspect, audit, and integrate).

## Next Step

Request a 60 day read only shadow pilot or partner call:
[https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml](https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml)

Technical resources: [PLC Integration Guide](integration_guide.md) | [Live Interactive Demo](https://gabrielrw.github.io/Fishstral/) | [Version francaise](partner_brief_fr.md)
