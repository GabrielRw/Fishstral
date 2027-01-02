# Fishstral

**[Live Interactive Demo](https://gabrielrw.github.io/Fishstral/)** | **[Partner Brief (English)](docs/partner_brief_en.md)** | **[Note Partenaire (Francais)](docs/partner_brief_fr.md)** | **[PLC Integration Guide](docs/integration_guide.md)** | **[Request a Shadow Pilot](https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml)** | **[Apache 2.0 License](LICENSE)**

![Fishstral Live Demo landing screen with compact hero and 3 stage interactive switcher](docs/assets/studio_simple.png)

![Fishstral Live Demo Stage 3 showing standalone real fish camera alerts with live synced telemetry](docs/assets/studio_backtest.png)

![EXP-017 closed loop simulation comparing Industrial PID and Fishstral Conformal MPC](docs/assets/mpc_vs_pid_benchmark.png)

The studio organizes every benchmark into 3 clean top level tabs: **Live Demo** (a compact hero above a unified 3 stage switcher for the `991` tick Preore 20 min causal oxygen replay, simulated Industrial PID versus Fishstral Conformal MPC `EXP-017`, and standalone `BoostCompTrack` and `UFFIA` real fish videos with live synced telemetry), **ROI & Pilot** (farm calculator, 2 column executive summary, and collapsible `G1` to `G11` protocol and readiness checklists), and **Technical Lab** (5 dataset selector with 4 real sub tabs inside `Track 1: Oxygen lab`).

## Quickstart for Integrators (Read Only Shadow Mode)

Fishstral includes a pure Python standard library shadow gateway (`src/edge/shadow_gateway.py`, zero PyTorch or ML dependencies) that reads mirrored raceway scans through the Modbus register contract (`src/safety/modbus_map.py`), evaluates deterministic `2oo3_hybrid` PLC logic (`src/safety/plc_interlock.py`), refuses every actuator coil write (`read_only=True`), and writes an NDJSON audit log (`shadow_audit.jsonl`).

```bash
python3 -m src.edge.shadow_gateway --simulate --smoke-ticks 60 --output-dir shadow_logs
```

Or run in Docker Compose (mounts `./shadow_logs:/data/logs`):

```bash
docker compose up --build
```

See the [PLC Integration Guide](docs/integration_guide.md) for the physical isolation flowchart, exact Modbus RTU / TCP register table, and IEC 61131-3 Structured Text (`ST`) snippet for OpenPLC, Siemens S7, and Codesys.

> **Safety and Liability Notice:** Fishstral is open source research and shadow auditing software licensed under the Apache License 2.0. It is not a certified safety instrumented system (SIS) and must never replace existing OxyGuard controllers, hardwired flow and power interlocks, emergency LOX solenoids, or manual escalation procedures. All financial and oxygen savings figures are simulation estimates to verify on site during a 60 day read only shadow pilot.

## What is Fishstral? (The short version)

Fishstral is an open source project built with Mistral AI tools that helps trout farms avoid sudden low oxygen emergencies before fish get hurt. It pairs water sensor forecasts with simple cameras so farmers get early warnings and spot behavior changes that water probes cannot see.

## The problem on a real fish farm

On a trout farm, thousands of fish swim inside long, narrow concrete channels of flowing water called raceways. Just like people in a crowded room need fresh air, fish breathe dissolved oxygen in the water. When a pump slows down, water warms up on a hot afternoon, or fish eat a big meal and breathe harder, oxygen levels can drop fast enough to stress or kill fish in under an hour.

## Our first idea (and what real data honestly taught us)

At first, we wondered if watching how deep fish swim could warn farmers about oxygen drops an hour early. When we tested that idea on real Norwegian salmon logs and Italian trout logs, watching fish swimming depth barely changed the forecast error (`+0.02%` oxygen saturation, basically a tie). Adding a second water probe right where fresh water enters the channel helped far more.

## How Fishstral works today (Two simple jobs plus a 3 Layer Safety Supervisor)

Instead of forcing one tool to do everything, Fishstral splits the problem into two clear jobs wrapped inside a strict safety net:

1. **Job 1: Early oxygen warnings from water probes.** Probes measure oxygen and water temperature every `5` to `20` minutes, and Mistral's `Timestral` model forecasts the next `20` to `60` minutes so farmers have a head start to open oxygen valves. If a sensor glitches or drops out for a few hours, `timestral-ops` can also fill in missing past readings afterwards for clean farm records (strictly for past logs, never for live guessing).
2. **Job 2: Simple cameras for what probes cannot see.** A water probe only measures one tiny spot and cannot tell if fish suddenly stopped eating or if something dangerous entered the channel. Watching how the whole group of fish moves at `25` frames per second (without needing to track every single fish) tells feeding excitement apart from loss of appetite (`91.7%` accuracy in our test) and spots sudden group panic or crowding near the water entrance.
3. **The 3 Layer Safety Supervisor (`v0.3.0` and `v0.4.0`).** Smart models can make mistakes when a probe is lifted into the air or starts drifting. Our safety supervisor wraps forecasts in three strict checks:
   * **Layer 1 (Sensor health and PLC interlock readiness):** Catches dead, stuck, lifted, or drifting probes (`16/16` real archive fault episodes isolated with zero false nitrate or oxygen drift tickets on healthy inlet probes). In `v0.4.0`, `EXP-015` adds a pure Python, zero AI hardware ready PLC interlock emulator (`0.0011 ms/tick` mean, `14/14` offline scenarios passed) designed for two side by side outlet probes plus hardwired pump, flow, LOX pressure, and power switches.
   * **Layer 2 (Automated context, not phone notes):** Oman farm tests showed manual phone notes missed real pump shutoffs, so live pump and flow signals must come straight from farm PLC hardware.
   * **Layer 3 (Silent pre boost and fail safe emergency alarm):** When forecasts predict a mild dip, Fishstral quietly boosts oxygen early (`18/26`, or `69.2%`, preempted with `0` human phone alarms). When a probe crashes below the critical danger mark (`7.0 mg/L`), the `v0.4.0` fail safe bypass refuses to stay silent unless another physical signal confirms the probe is out of water or broken: catching **`6/6` (`100%`)** of Preore test critical drops immediately at `0` tick delay (up from `3/6` in `v0.3.0`), while keeping **`0` spurious pages** during GIFAS sea cage air exposures and cutting pages to `0.51` per day versus `1.16` per day for a naive `< 8.5 mg/L` alarm.

## What is real versus what comes next

Every chart and number in this repository comes from real public fish farm datasets, not made up data (and offline hardware emulation in `EXP-015` is explicitly labeled `is_offline_hardware_emulation: true`). You can explore the results in the included local web app using **Simple mode** (quick summary and main forecast chart) or **Advanced mode** (every model, statistical test, safety scorecard, and camera experiment). Being brutally honest: offline logs alone cannot guarantee `99.9%` safety with near zero false alarms because all `8` archive drops below `7.0 mg/L` happened between `08:00` and `11:40 UTC` during recurring probe lifts. Reaching real farm reliability requires installing physical `1 s` PLC switches (flow switch, pump current, LOX tank pressure, aerator power) plus **two co located outlet probes** side by side in the same French trout raceway during a safe passive shadow trial alongside existing farm alarms.

## Technical Summary: Dual Track Architecture

Fishstral separates what water quality probes forecast best from what cameras detect best across five real aquaculture sensor tables and three standalone camera benchmarks, culminating in a passive pilot protocol for a French rainbow trout raceway farm.

* **Track 1 (Sensor first short horizon oxygen control)**: Evaluates strictly causal dissolved oxygen forecasting from 5 minute to 24 hour horizons using industrial optical probes, inlet hydraulics, calibrated probabilistic quantiles, and an offline proactive aeration trigger replay.
* **Track 2 (School level camera intelligence for what probes miss)**: Evaluates standalone feeding appetite and cessation detection, continuous 40 second school tracking with anomaly safety net analysis, and cross camera fish detector generalization.

Why Fishstral pivoted away from using fish depth to reduce routine 1 hour oxygen MAE: on the GIFAS marine salmon archive, adding sonar depth shifted 1 hour MAE by only `+0.0184 pct_sat` (`Timestral 5M`, inconclusive) and `+0.0169 pct_sat` (`Timestral 28M`, inconclusive), suffered `37.9` percent day versus night missingness, and missed abrupt `3+ mg/L` operational shocks that strike trout raceways.

## Data Sources and Provenance (9 Manifests, 715 Entries)

All archives are kept strictly separated by domain. Raw downloads remain inside gitignored `data/raw/` with MD5 and SHA256 hashes recorded across nine manifests totaling `715` entries (`web/public/data/provenance.json`):

* **Preore 20 min raceway (`PREORE_20M`, `highfreq` plus `trout` manifests)**: Preore Campaign 3 (Zenodo `10.5281/zenodo.5907365`, license `cc-by-4.0`), `4,954` contiguous 20 minute ticks (`mg/L`), industrial optical probe. Higher resolution source behind the Campaign 3 slice of hourly Preore (not an independent farm relative to hourly Preore). Exit `NO3` drifted up to `3,994.88 mg/L` and is strictly excluded.
* **Oman low cost IoT 5 min pond (`OMAN_IOT_5M`, `highfreq` manifest, 5 entries)**: Nile tilapia segment S3 (`10.3390/s26134242`, license `cc-by-4.0`), `515` contiguous 5 minute windows (`mg/L`, `42.92` hours), analog galvanic probe (`MAD sigma 0.583 mg/L`, `4.9x` Preore). Operational flag columns are identically zero and excluded.
* **Oman raw 1 min telemetry and operator logs (`iot_raw_ops` manifest, 3 entries)**: `20,874` real 1 min rows (`is_synthetic: false`, `oxygen_reconstructed: false`, `10.3390/s26134242`, license `cc-by-4.0`) paired with `40` operator logged events for `EXP-013`.
* **Preore 1 h raceway (`trout` manifest, 29 entries)**: Three campaigns of Italian rainbow trout raceway water logs (`10.5281/zenodo.5907365`, `3,275` observed hours, `mg/L`), no sonar or video.
* **GIFAS sea cage (`gifas` manifest, 54 entries)**: Norwegian Atlantic salmon dissolved oxygen (`pct_sat`) paired with hydroacoustic sonar school depth (`10.5281/zenodo.5870744`, license `cc-by-4.0`).
* **Royer and Pastres subset (`trout` manifest)**: **Strict 696 hour subset of Preore Campaign 1** (`10.5281/zenodo.7309038`, exact UTC match after CEST to UTC conversion, `0.0 mg/L` outlet and inlet oxygen difference, `3.55e-15 C` temperature difference), augmented with daily `VAKI_WEIGHT_g` and `LEO_BIOMASS_kg`. Royer is **not an independent farm**.
* **UFFIA feeding demo clips (`feeding` manifest, 6 entries)**: Four labeled overhead tank clips (`None`, `Weak`, `Medium`, `Strong`) from `FishMaster93/UFFIA_demopage`, standalone camera benchmark never paired with sensor logs.
* **BoostCompTrack continuous 40 s clip (`continuous_video` manifest, 1 entry)**, **annotated frames (`vision` manifest, 86 entries)**, and **expanded multi source detector frames (`vision_expanded` manifest, 524 entries)**: Standalone underwater camera tracking and cross camera detection (`10.5281/zenodo.16880877` plus Mendeley Healthy and Loser Salmon `10.17632/rvrt4zs969.1`, license `cc-by-4.0`), never paired with GIFAS or trout logs.
* **External public aquaculture validation (`external_validation` manifest, 7 entries)**: Five open CC BY 4.0 datasets audited in `EXP-018`. Two real archives (`Mendeley b9v6tsg3fh` Atlantic salmon Trials A and B, `12,087` hourly rows; `Zenodo 17278396` Cure4Aqua WP6, `1,208` tank dates with `233` zero outages masked) were saved in `data/external_validation.parquet` (`13,295` real rows, `0` synthetic). Three invalid datasets (`Zenodo 19210095`, `Mendeley 8s73jfvgr5 v3`, `Mendeley 3g2b4sh65m v1`) were forensically rejected and excluded.

## Track 1: Sensor First Short Horizon Oxygen Control

Sixteen models are evaluated on GIFAS and ten sensor only models on Preore 20 min, Oman IoT 5 min, Preore 1 h, and Royer subset with strict chronological UTC splits, zero embargo violations across all five prediction tables, zero synthetic or reconstructed targets, and moving block bootstrap 95 percent confidence intervals (`2,000` resamples, seed `42`):

* Classical and statistical: Persistence (`P`), 24 hour seasonal persistence (`S`), direct multi horizon `OLS`.
* Gradient boosted trees: direct level `XGBoost` (`X`, `X+`, `X+_lag1`) and residual target `XGBoost` (`X_res`, `X+_res`).
* Compact neural forecaster: `AquaPatch` (dual branch causal Patch TCN).
* Zero shot foundation models: `mistralai/Timestral-5M` (SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`) and `mistralai/Timestral-28M` (SHA `49b26409ac87b5935539a5d8ffe7f397b720db47`).

### Verified Track 1 Forecasting Results

**In plain language:** We tested whether software can predict dissolved oxygen levels from 5 minutes to 3 hours ahead across five real fish farm sensor datasets, comparing Mistral's `Timestral` models against simpler baselines. On clean optical probes at the Italian trout farm (`Preore`), `Timestral` predicted oxygen well enough to cut typical error well below simply assuming water stays unchanged, and the smaller `5M` version nearly tied the larger `28M` version in half the computer time. On the noisy low cost Oman probe, measurement jitter swallowed those differences, and the `Royer` dataset turned out to be a smaller slice of `Preore` rather than a separate farm.

| Dataset | Cadence | Unit | Primary Horizon Winner (MAE) | Secondary Highlight | Notes |
| --- | --- | --- | --- | --- | --- |
| `preore_20min` (`n=990` at 20 min) | 20 min | `mg/L` | `T1_28M` (`0.1918`) | `T1_28M` wins every horizon (20 to 180 min) | `5M` ties `28M` (`+0.0029`, inconclusive) in half the CPU time |
| `iot_5min` (`n=102` at 5 min) | 5 min | `mg/L` | `AquaPatch` (`0.4371`) | `OLS` wins 15 min, `X` wins 30 min, `T0` wins 60 min | All smooth models crush `P` (`0.7451` at 30 min); noise `MAD sigma 0.583` |
| `preore` (`n=654` at 1 h) | 1 h | `mg/L` | `T1_28M` (`0.2311`) | `T1` (`0.4324`) at 6 h (`42.7%` below `P`) | Inlet DO plus temp gain strictly positive at 1 h and 6 h |
| `gifas` (`n=176` at 1 h) | 1 h | `pct_sat` | `T2_28M` (`1.6519`) | `X_res` beats `X` by `+1.1157 pct_sat` | Depth test inconclusive (`+0.0184` 5M, `+0.0169` 28M) |
| `royer` (`n=278` at 1 h) | 1 h | `mg/L` | `T1_28M` (`0.4248`) | `T1_28M` (`0.5012`) at 6 h | Strict 696 h subset of Preore C1, not an independent farm |

Early warning and **offline proactive aeration trigger replay (`is_offline_replay: true`, NOT closed loop physical validation)**:

**In plain language:** Forecasting numbers only matter on a farm if they trigger oxygen valves early enough without waking staff constantly. On historical `Preore` logs, our three layer safety supervisor isolated every recorded sensor fault (`16/16`), handled gentle dips silently without paging people (`18/26`), and immediately paged every critical crash below `7.0 mg/L` (`6/6` on the test slice), while our pure Python PLC interlock emulation passed all `14` offline hardware scenarios. The honest catch is that manual phone notes from the Oman farm missed real pump shutoffs, sudden daytime crashes still cannot be foreseen from past water oxygen alone, and all `8` archive drops below `7.0 mg/L` happened during morning hours alongside probe lifts, so real farm safety still needs physical switches and two probes side by side.

* On Preore 20 min at `dev_val_p10` (`9.63 mg/L`, 60 min horizon), `T1_28M` doubles pre onset recall over Persistence (`40.0%`, 10 of 25, versus `20.0%`, 5 of 25) while cutting false alerts nearly in half (`2.11` versus `3.79` per day).
* **Three layer safety supervisor (`EXP-014`, `reports/safety_supervisor.md`)**: On offline replay across Preore and GIFAS real archives (`causal_invariance` `max_state_diff == 0`), with `v0.4.0` fail safe critical bypass enabled, the supervisor isolated **`16/16` real fault episodes** (`0` false NO3 or ODO drift tickets on healthy `ENTRANCE`), captured **`6/6` (`100%`)** Preore test critical drops below `7.0 mg/L` at `0` tick delay (up from `3/6` in `v0.3.0`; full archive `8/8`), achieved **`69.2%` silent preemption (`18/26`) with `0` human pages**, held **`0` spurious GIFAS air exposure pages**, and kept Preore test human pages at **`0.51` per day** versus `1.16` per day for naive `< 8.5 mg/L` (`0.44` for naive `< 7.0 mg/L`). Honest limitation: all `8` archive drops below `7.0 mg/L` fall in `08:00` to `11:40 UTC` alongside recurring `ENTRANCE` lifts. In `EXP-015` (`src/safety/plc_interlock.py`, `is_offline_hardware_emulation: true`), the dependency free stdlib PLC interlock passed **`14/14`** 2oo2/1oo2 scenarios at **`0.0011 ms/tick` mean (`0.0015 ms/tick` p99)**. In `EXP-013` (`reports/iot_ops_ablation.md`), manual phone note covariates gave **null or negative lift** (`0` pump shutoffs overlapped live telemetry; `X_res` was worse at `5`, `15`, and `30` min; `T1_5M` max diff `0.0009 mg/L`). Offline replay does **NOT** support `99.9%` recall with `0` false alarms without hardwired `1 s` PLC interlocks and co located dual probes.
* In offline historical trigger replay on Preore 20 min (`results/aeration_replay.json`, fixed 20 min valve ramp assumption, 26 episodes at `9.63 mg/L`), reactive probing preempts `0.0%`, `T1_28M` median preempts `38.5%` (mean lead `42.0` min, `160` min avoided, `+0.22` h/day overhead, `0.29` false alerts/day), and `T1_28M q10` preempts `100.0%` (`83.1` min lead, `500` min avoided, `+3.95` h/day overhead, `7.77` false alerts/day).
* **Split CQR and proactive trigger Pareto frontier (`EXP-011`, `reports/conformal_trigger.md`)**: Fitted strictly on embargoed validation (`990` origins, `105` rows dropped, zero test overlap), zero shot `T1_28M_CQR` tightens `80%` and `90%` widths by `5.3%` and `4.5%` and reaches **`57.7%` preemption at `0.73 FA/day`** (`alpha=0.370`) and **`69.2%` at `1.24 FA/day`** (`alpha=0.320`, `53.3 min` mean lead, `320 min` avoided exposure). Pure zero shot `T1_28M` (`0.3457` mean test MAE) beats the `val` weighted `AquaPatch` blend (`0.3635`) on untouched test because `AquaPatch` used `val` for early stopping.
* **Abrupt shock limit**: Severe daytime operational shocks below `7.0 mg/L` scored **`0.0%` pre onset recall** across every model even at 20 minute cadence (0 of 6 episodes on Preore 20 min; 0 of 7 on hourly Preore and Royer).

## Industrial Parity (`v0.5.0`): Virtual Third Probe, Conformal MPC, and External Validation

### Comparison to industrial aquaculture systems

| Capability | OxyGuard, Pentair, Innovasea | AKVA Observe, Aquabyte, ReelData | Fishstral (`v0.5.0`, open source) |
| --- | --- | --- | --- |
| Primary focus | Certified dissolved oxygen probes, PID valve loops, and hardware alarms | Commercial cameras for feeding, biomass, welfare, and sea lice | Unified open stack combining Track 1 oxygen control, Track 2 cameras, and strict safety audits |
| Sensor drift and redundancy | Dual probes, manual calibration, and fixed threshold alarms | Not designed for outlet DO mass balance drift checks | Anchored EKF virtual third probe (`EXP-016`), `2oo3_hybrid` PLC emulator (`EXP-015`), and OpenPLC / Modbus RTU map |
| Oxygen control logic | Fixed threshold relay or tuned `PID` / `PID+FF` control | Not a DO valve controller | Conformal lookahead MPC benchmarked head to head against `PID` and `PID+FF` in simulation (`EXP-017`) |
| Camera feeding and tracking | Usually sold separately or absent | Proprietary cloud models trained on large private fleets | Open CPU/edge `UFFIA` feeding classifier (`91.7%` acc) and `YOLOv8n v2` plus `ByteTrack` |
| Transparency and validation | Closed firmware and vendor claims | Private internal datasets | Reproducible benchmarks, `18` registered experiments, forensic rejection of `3` synthetic public datasets (`EXP-018`) |
| Live farm certification | Production certified on commercial farms | Production deployed on commercial farms | Research prototype requiring physical `1 s` PLC switches, dual co located optical probes, and a `90` day shadow trial |

### Virtual Third Probe, 2oo3 Hybrid PLC, and Modbus RTU Map (`EXP-016`, `EXP-015`)

**In plain language:** If a single oxygen probe gets coated with slime (biofouling) and slowly reads too high, a normal farm alarm stays quiet even as real oxygen drops. We built a math based backup reading ("virtual third probe") using inlet oxygen, water temperature, and physical gas solubility rules so Fishstral notices when a probe slowly drifts apart from physics. We also upgraded our pure Python PLC interlock simulator so it can vote two physical probes against the virtual probe (`2oo3_hybrid`) and speak the standard Modbus RTU register language used by farm controllers. The honest catch is that on a single probe archive, a dirty morning probe lift and a sudden pump stoppage look the same in the math, so real farms still need two physical probes side by side plus a hardwired flow switch.

* Anchored physics EKF (`src/safety/virtual_probe.py`, [reports/virtual_probe.md](reports/virtual_probe.md)): keeps mean Kalman gain at `0.0005` so **`99.5%`** of a slow `+1.0 mg/L` 7 day biofouling ramp survives in the innovation residual (versus **`13.2%`** for an unanchored Kalman filter), passing causal invariance (`max_state_diff = 0.0`).
* Clean Preore accuracy: validation MAE **`0.4608 mg/L`** (`0` false drift episodes), clean test MAE **`1.0481 mg/L`** (`0` positive, `2` negative episodes reflecting a real late summer shift). Under controlled drift injection (`is_injected_drift_eval: true`), directional CUSUM catches **`7/10`** profiles (`5/5` negative, `2/5` positive) versus **`1/5`** for a fixed `> 14.0 mg/L` alarm.
* Hybrid PLC and Modbus map (`src/safety/plc_interlock.py`, `src/safety/modbus_map.py`, `is_offline_hardware_emulation: true`): passes **`20/20`** deterministic scenarios (`14` baseline plus `6` `2oo3_hybrid` and `1oo2_virtual_audit`) at `0` tick delay with zero AI gating (`0.001153 ms/tick` mean, `0.001375 ms/tick` p99).
* Honest caveats: all `6` Preore test drops below `7.0 mg/L` show large negative residuals (`-4.50` to `-6.27 mg/L`), yet single probe residuals cannot separate morning probe lifts from pump failures. Royer (`696 h`, non independent subset) biomass scaling shifted MAE by `+0.0073 mg/L`.

### Closed Loop Industrial PID versus Fishstral Conformal MPC (`EXP-017`)

**In plain language:** Before touching a real oxygen valve, we built a realistic trout raceway simulation driven by actual inlet water logs from the Italian `Preore` farm and let five controllers compete for nearly two weeks across clean probes, drifting probes, and a sudden pump failure. On clean sensors, `Fishstral Conformal MPC` used about `6%` to `7%` less liquid oxygen than a tuned `Industrial PID`, though `PID` with feedforward held the oxygen line slightly tighter around `9.0 mg/L`. Where `Fishstral` really shone was sensor trouble: when one probe drifted downward, the `2oo3` controller spotted the bad sensor and saved `28.31%` oxygen; when one probe drifted upward and blinded `PID`, the `2oo3` controller cut low oxygen warning minutes by `88.8%`; and when the pump suddenly failed, the hardwired PLC safety layer snapped the valve open immediately at `0` tick delay.

* Clean inlet scenario (`nominal_real_inlet`, `is_closed_loop_control_simulation: true`, [reports/mpc_benchmark.md](reports/mpc_benchmark.md)): `fishstral_conformal_mpc` (`521.12 kg`) and `fishstral_mpc_2oo3` (`516.22 kg`) save **`6.04%`** and **`6.92%`** LOX versus tuned `industrial_pid` (`554.59 kg`), cutting `2oo3` valve travel by **`7.72%`**. Honest trade off: `industrial_pid_ff` achieved lower nominal RMSE (`0.3778` vs `0.4012` and `0.4352 mg/L`, `0` vs `189` and `878` minutes below `8.5 mg/L`).
* Biofouling and pump failure scenarios: under `-1.2 mg/L` Probe A fouling, `fishstral_mpc_2oo3` isolates Probe A at tick `6,477` and saves **`28.31%`** LOX (`517.31` vs `721.60 kg`); under `+1.2 mg/L` fouling, it isolates Probe A at tick `6,685` and cuts warning minutes below `8.5 mg/L` by **`88.8%`** (`864` vs `7,725 min`). On a `65%` pump flow loss, Layer 1 PLC override trips in `0` ticks (`47` override ticks including `2` tick hold).

### Free Public External Validation and Forensic Audit (`EXP-018`)

**In plain language:** To prove Fishstral does not only work on its original datasets, we downloaded five freely available public aquaculture datasets and acted like detectives before running any AI. Three of the five public datasets failed basic physics and honesty checks (one generated fake labels from a single turbidity cutoff, and two repeated or stretched monthly constants), so we threw all three out. On the two genuine external farm datasets (Norwegian Atlantic salmon trials and Greek Cure4Aqua tanks), Mistral's `Timestral` models beat simple guessing straight out of the box with no retraining, though every model struggled when operators changed oxygen setpoints without warning. Better yet, the real salmon trials directly proved why oxygen control matters for feeding: fish given higher oxygen consistently ate more feed.

* Forensic rejection audit ([reports/external_validation.md](reports/external_validation.md)): retained **`13,295` verified real rows (`0` synthetic)** in `data/external_validation.parquet` and rejected **`3` of `5`** public CC BY 4.0 datasets (`Zenodo 19210095`, `100%` turbidity rule circularity and white noise DO; `Mendeley 8s73jfvgr5 v3`, only `6` unique 4 sensor tuples across `43,498` rows; `Mendeley 3g2b4sh65m v1`, interpolated monthly constants and constant `"Safe"` alert).
* Zero shot generalization: beats Persistence cleanly at `1` to `12 h` on Atlantic salmon Trial A (`1 h`: `0.3699` vs `0.5241`; `12 h`: `0.6441` vs `1.0386`) and Trial B (`1 h`: `0.4967` vs `0.6510`; `6 h`: `0.9297` vs `1.3797`), and at `1` to `3 d` on Cure4Aqua WP6 (`1 d`: `0.9139` vs `1.0370`; `3 d`: `0.9602` vs `1.2222`). Honest limit: all models trail Persistence at `24 h` during Trial B's unannounced end of trial ramp (`3.6105` vs `3.2309`).
* Dissolved oxygen to feed intake link (`18` salmon tank trials): DO95% raised relative feed intake by **`+12.36%`** (Trial A) and **`+8.89%`** (Trial B) versus DO50%, with pooled fixed effect OLS slope **`+0.0182`** pct bw/day per mg/L DO (`t = 4.00`, **`p = 0.00115`**).

## Track 2: School Level Camera Intelligence

All Track 2 evaluations are strictly standalone and never paired with GIFAS or Preore water quality logs.

**In plain language:** Water probes only measure one tiny point, so we separately tested whether simple cameras can tell when fish stop eating, track a moving school through murky frames, and spot crowding or panic. The camera models ran fast on CPU or Apple Silicon, separated feeding from stopping with strong accuracy on short clips, and improved fish counting significantly when trained across six camera sources (`YOLOv8n v2`) instead of one. The honest catch is that the feeding clips all came from a single tank recorded within seven minutes, the 40 second tracking clip triggered frequent false alarms when fish drifted normally without a longer baseline, and sudden lethargy went undetected, so these cameras still need multi day testing across real trout raceways.

* **Pillar A: Feeding appetite and cessation (`UFFIA` demo clips)**: 10 lightweight CPU optical flow, frame diff, entropy, and Laplacian features run at **`6.72x` real time on CPU** (`148.76 ms` per 1 s window). Automated luma and Laplacian gating trims 3 s title cards and fade transitions (`12` `excluded_intro` windows). Under strict per clip chronological splitting with a dropped `5.0 s` embargo (`61` train, `20` embargo, `24` test), `RandomForestClassifier` achieves **`0.7917` 4 class accuracy**, **`0.7417` macro F1**, **`0.9375` feeding versus cessation AUROC**, and **`1.0000` strong frenzy AUROC**. *Caveat*: All four demo clips share the same fixed overhead indoor tank within 7 minutes on June 24, 2022 (`Medium` has 1 test window); results are a same tank temporal upper bound requiring cross tank validation.
* **Pillar B: Continuous tracking and anomaly safety net (`BoostCompTrack` 40 s AVI)**: Fine tuned `YOLOv8n` plus two stage `ByteTrack` on 200 frames (`5.0` fps) maintained **`824` unique confirmed tracks** (mean `2.36 s`, **max `24.60 s`**) with **`2,514` Stage 2 low confidence occlusion recoveries (`28.24%` of matches)**. Fit on seconds 0 to 19 and tested on normal seconds 20 to 39, raw 1 s MAD drift triggered **`11 / 20` false alarms (`55.0%`)** versus **`0 / 20` (`0.0%`) for `IsolationForest` alone** and `2 / 20` (`10.0%`) with 3 s persistence. *Offline fault injection (`is_offline_fault_injection: true`, NOT field hypoxia)*: `inlet_piling_shift` (delay `0 s`, peak z `10.66`), `panic_burst_shock` (delay `0 s`, peak z `8.20`), and `surface_crowding_ramp` (delay `1 s`, peak z `15.49`) broke cleanly above baseline drift, whereas `sudden_freeze_lethargy` (65% flow drop) went undetected on the injected channel (peak z `2.71`, score delta `+0.052`).
* **Pillar C: Cross camera detector benchmark (`BoostCompTrack` frames)**: Fine tuning `YOLOv8n v1` strictly on `CS_train` plus two stage `ByteTrack` delivered a **`3.83x` F1 jump** (`0.1326` to `0.5085` at IoU `0.50`) and a **`46.3%` count MAE cut** (`55.12` to `29.62`) on untouched `TS_train`. Expanding training in **`YOLOv8n v2` (`EXP-012`, `reports/yolo_v2_benchmark.md`)** across six sources (`290` frames, `5,160` boxes, `0` `TS_train` leaks) raised untouched `TS_train` recall to **`61.86%` (`+19.9 pp`)**, F1 to **`0.5797`**, and cut count MAE by **`45.6%`** (`16.12` fish/frame) versus `v1`, trading off lower precision (`-9.9 pp`, `0.5455`) and overcounting (`+11.38` bias). `IDF1` is honestly omitted (`null`) because LabelMe `group_id` resets per frame. Legacy `pixtral-large-24-11` was retired May 31, 2026; GA alternatives (`mistral-large-4-0`, `mistral-small-2603`, `ministral-8b-2512`, `ministral-14b-2512`) are recorded with API status `not_run_missing_api_key`.

## Timestral Ops Benchmark Suite (`v0.2.1`, Apache 2.0)

Pinned in `pyproject.toml` to `timestral-ops` commit `ea3727b1d693e161ba740e7473d1f3f25bc2f7ae` (CPU only, bundled in `web/public/data/timestral_ops.json`, served at `/api/timestral-ops`). All three outcomes are reported transparently:

**In plain language:** We tested the open source `timestral-ops` toolkit on three jobs to see where it actually helps and where it falls short. It worked well at filling past sensor dropouts for clean historical records and classified clean `25` fps feeding clips accurately once we caught and removed a hidden video duplication glitch that had caused fake perfect scores. However, it honestly lost to direct oxygen forecasting when trying to predict upcoming low oxygen events because its per window scaling threw away the exact oxygen level in `mg/L`.

| Experiment | Task and Causality | Result | Key Caveat or Root Cause |
| --- | --- | --- | --- |
| Retrospective gap imputation (`src/eval/imputation_benchmark.py`) | Zero shot bidirectional recovery (`strictly_retrospective_offline_only: true`, reads data after each gap) | **Wins `6 / 6` slices** over both Linear interpolation and `5M` Forward across `PREORE_20M` and `GIFAS` (`16`, `32`, `64` steps); `48 / 48` block checks passed on all 4 methods; `5M bidir` recommended CPU default (`~0.10 s/block`) | Strictly offline historical recovery and compliance logs only; never run before forward forecasting |
| Track 2A temporal feeding (`src/vision/feeding_timestral.py`) | Frozen `Timestral-5M` sequence classifier (`6` motion channels, `5.0 s` dropped embargo, `12` excluded intro, `61` train, `20` embargo, `24` test) | Clean deduplicated `25 fps` `TimestralOps_5M_pure`: **`0.9167` acc**, **`0.8662` macro F1**, **`0.9922` cessation AUROC** (versus original `5 fps` `RandomForest` `0.7917` acc, `0.7417` macro F1) | Exact period `6` telecine duplication audit caught a frozen period `3` phase shortcut at raw `15 fps` (`1.0000` artifact); June 24, 2022 same tank 7 minute caveat and `Medium` `n=1` test support remain |
| Track 1 pre onset event classification (`src/forecast/event_classifier.py`) | Strictly causal `dual_causal` multivariate event classification on `Preore 20 min` (`9,880` test rows, `0.0` mutation diff) | **Honest loss vs `T1_28M` regression**: `TimestralOps_5M_pure` scores `0.678` AUROC (`0.215` PR AUC) vs `T1_28M_regression` `0.860` (`0.517`) at `9.63 mg/L` and `0.696` vs `0.836` at `8.50 mg/L` | Per window z normalization (`global_norm=False` and `RawMultiScaleConvExtractor`) discards absolute DO minus threshold distance in `mg/L` that regression and summary statistics retain; acute `< 7.0 mg/L` skipped due to scarcity |

## Repository Structure

```text
configs/                    Pinned YAMLs (benchmark, preore, royer, preore_20min, iot_5min)
src/data/                   GIFAS, trout, and high frequency acquisition and audit scripts
src/forecast/               Causal models, run_benchmark, aeration_replay, and event_classifier
src/eval/                   Splits, metrics, bootstrap, multi_dataset, imputation_benchmark, export_web_data
src/vision/                 BoostCompTrack, YOLOv8n/ByteTrack, feeding_benchmark, feeding_timestral, continuous_anomaly
src/control/                Closed loop raceway plant simulation and Conformal MPC vs PID benchmark
src/safety/                 Sensor health, causal supervisor, virtual third probe, PLC interlock, Modbus RTU map
src/api/server.py           FastAPI backend serving 5 datasets, replay, conformal trigger, Track 2, YOLO v2, timestral_ops, virtual_probe, mpc_benchmark, external_validation, and 32 PNGs
tests/                      85 pytest checks across schema, embargo, invariance, Dual Track, vision, timestral_ops, conformal, safety supervisor, PLC interlock, virtual probe, Conformal MPC, external validation, and YOLO v2
data/                       9 manifests (715 entries total), normalized parquets, synthetic fixture
results/                    Metrics CSVs, predictions parquets, replay, conformal, feeding, anomaly, YOLO v2, timestral_ops, virtual probe, MPC benchmark, and external validation JSONs
reports/                    21 Markdown reports plus 32 PNG figures in reports/figures/
web/                        React, Vite, Tailwind, and Mistral UI Kit Dual Track studio
```

## Reproducible Commands

Data acquisition and audit:

```bash
.venv/bin/python -m src.data.acquire_gifas
.venv/bin/python -m src.data.audit_gifas
.venv/bin/python -m src.data.acquire_trout
.venv/bin/python -m src.data.audit_trout
.venv/bin/python -m src.data.acquire_highfreq
```

Track 1 forecasting benchmarks and offline proactive aeration replay:

```bash
.venv/bin/python -m src.forecast.run_benchmark --config configs/benchmark.yaml --data data/paired.parquet --out results/predictions.parquet --split test --only-evaluable-origins
.venv/bin/python -m src.forecast.run_benchmark --config configs/preore.yaml --data data/preore.parquet --out results/preore_predictions.parquet --split test --only-evaluable-origins
.venv/bin/python -m src.forecast.run_benchmark --config configs/royer.yaml --data data/royer.parquet --out results/royer_predictions.parquet --split test --only-evaluable-origins
.venv/bin/python -m src.forecast.run_benchmark --config configs/preore_20min.yaml --data data/preore_20min.parquet --out results/preore_20min_predictions.parquet --split test --only-evaluable-origins
.venv/bin/python -m src.forecast.run_benchmark --config configs/iot_5min.yaml --data data/iot_5min.parquet --out results/iot_5min_predictions.parquet --split test --only-evaluable-origins
.venv/bin/python -m src.forecast.aeration_replay
```

Track 2 standalone camera benchmarks and Timestral Ops experiments:

```bash
.venv/bin/python -m src.vision.acquire_vision
.venv/bin/python -m src.vision.benchmark_vision
.venv/bin/python -m src.vision.acquire_feeding
.venv/bin/python -m src.vision.feeding_benchmark
.venv/bin/python -m src.vision.continuous_anomaly
.venv/bin/python -m src.forecast.event_classifier
.venv/bin/python -m src.vision.feeding_timestral
.venv/bin/python -m src.eval.imputation_benchmark
```

Evaluation, web data export, and full test suite (`85` passed, `0` failed, `0` skipped):

```bash
.venv/bin/python -m src.eval.report --data data/paired.parquet --predictions results/predictions.parquet --config configs/benchmark.yaml --manifest data/manifest.csv --vision-json results/vision_summary.json
.venv/bin/python -m src.eval.multi_dataset
.venv/bin/python -m src.eval.export_web_data
.venv/bin/pytest -v
```

## Dual Track Web Studio (FastAPI plus Mistral UI Kit)

Start the backend and frontend locally:

```bash
.venv/bin/uvicorn src.api.server:app --port 8000
cd web && npm run dev
```

Build and type check production bundle:

```bash
cd web && npx tsc --noEmit && npm run build
```

Studio features:
* Persistent 5 dataset selector (`Preore 20 min`, `IoT 5 min`, `Preore 1 h`, `GIFAS sea cage`, `Royer subset`) with track/cadence tags and an explicit Royer non independence badge.
* Simple mode Dual Track Summary Strip answering both Track 1 oxygen control and Track 2 camera intelligence at a glance, plus a compact live `Timestral Ops benchmarks.` outcome strip and a minute and hour horizon `ForecastChart`.
* Advanced mode across four tabs: `Track 1: Oxygen lab` (including the badged `Offline replay` aeration trigger card, `Split CQR and proactive trigger frontier.` card, `3 layer safety supervisor architecture.` and `Oman 1 min operational covariate ablation.` panel, `IndustrialParityPanels` for `EXP-016` virtual probe, `EXP-017` Conformal MPC vs PID, and `EXP-018` external validation, `Timestral Ops pre onset event classifier.` card, and `Offline retrospective only` probe gap imputation card), `Track 2: Camera lab` (UFFIA feeding appetite, `Temporal feeding with Timestral Ops.` with separated telecine shortcut audit table, BoostCompTrack 40 s continuous anomaly safety net with `Offline stress test` table, `Multi source YOLOv8n v2 progression.`, and YOLOv8n v1 detector benchmark), `Data audit` (site figures plus searchable 715 row 9 group provenance manifest), and `Dual track pilot` (G1 to G11 readiness gates, production readiness gap checklist, pinned SHAs, CLI commands, and rendered Decision Memo).
* Calibrated Light and Dark themes with `localStorage` persistence. All `32` PNG figures in `web/public/figures/` load via `/api/figures/`, and `/api/safety-supervisor`, `/api/virtual-probe`, `/api/mpc-benchmark`, `/api/external-validation`, `/api/conformal-trigger`, `/api/yolo-v2`, and `/api/timestral-ops` serve the latest ROI, industrial parity, and `timestral-ops` bundles.

## Reports and Protocol

* [reports/decision_memo.md](reports/decision_memo.md) (Dual Track strategic decision memo)
* [reports/virtual_probe.md](reports/virtual_probe.md) (Physics mass balance virtual third probe, 2oo3 hybrid PLC, and Modbus RTU map)
* [reports/mpc_benchmark.md](reports/mpc_benchmark.md) (Closed loop Industrial PID versus Fishstral Conformal MPC simulation)
* [reports/external_validation.md](reports/external_validation.md) (Free public external aquaculture dataset validation and forensic audit)
* [reports/safety_supervisor.md](reports/safety_supervisor.md) (Three layer causal safety supervisor and fail safe critical bypass)
* [reports/iot_ops_ablation.md](reports/iot_ops_ablation.md) (Oman 1 minute raw telemetry operational covariate ablation)
* [reports/conformal_trigger.md](reports/conformal_trigger.md) (Split CQR calibration and proactive trigger Pareto frontier)
* [reports/yolo_v2_benchmark.md](reports/yolo_v2_benchmark.md) (Multi source YOLOv8n v2 cross camera benchmark)
* [reports/trout_pilot_protocol.md](reports/trout_pilot_protocol.md) (Dual Track French rainbow trout raceway passive pilot protocol)
* [reports/imputation_benchmark.md](reports/imputation_benchmark.md) (Retrospective bidirectional probe gap imputation)
* [reports/feeding_timestral.md](reports/feeding_timestral.md) (Clean 25 fps temporal feeding and period 6 telecine audit)
* [reports/event_classification.md](reports/event_classification.md) (Causal pre onset low oxygen event classification)
* [reports/highfreq_audit.md](reports/highfreq_audit.md)
* [reports/highfreq_benchmark.md](reports/highfreq_benchmark.md)
* [reports/feeding_appetite.md](reports/feeding_appetite.md)
* [reports/continuous_anomaly.md](reports/continuous_anomaly.md)
* [reports/audit.md](reports/audit.md)
* [reports/trout_audit.md](reports/trout_audit.md)
* [reports/benchmark.md](reports/benchmark.md)
* [reports/trout_benchmark.md](reports/trout_benchmark.md)
* [reports/vision.md](reports/vision.md)

## Repository workflow and governance

* [CONTRIBUTING.md](CONTRIBUTING.md) (branch naming, Conventional Commits, pull request workflow, local hooks, and causality rules)
* [CHANGELOG.md](CHANGELOG.md) (release history and scientific findings for `v0.1.0`, `v0.1.1`, `v0.2.0`, `v0.3.0`, `v0.4.0`, `v0.5.0`, and `v0.6.0`)
* [experiments/README.md](experiments/README.md) (index of all 18 verified experiments backed by [experiments/registry.yaml](experiments/registry.yaml))
* [docs/decisions/README.md](docs/decisions/README.md) (Architecture Decision Records covering the Dual Track pivot and selective `timestral-ops` adoption)
* [.github/workflows/ci.yml](.github/workflows/ci.yml) and [.github/workflows/release.yml](.github/workflows/release.yml) (automated Python, web, and release checks)
* [scripts/setup_github_repo.sh](scripts/setup_github_repo.sh) (opt in bootstrap helper for creating the remote repository and applying [.github/ruleset-main.json](.github/ruleset-main.json))
