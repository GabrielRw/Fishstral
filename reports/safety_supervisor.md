# EXP 014: three layer causal safety supervisor versus a naive single probe alarm

## Plain language summary

We wrapped our oxygen forecasts inside a three layer safety supervisor that separates broken sensors from real emergencies, quietly boosts oxygen on gentle dips, and refuses to stay silent on sudden crashes below `7.0 mg/L`. In offline replay across real `Preore` and `GIFAS` archives, it isolated all `16/16` recorded sensor faults, handled `18/26` (`69.2%`) gentle dips silently with zero human pages, kept `0` false pages during `GIFAS` air exposure events, and immediately paged all `6/6` `Preore` test drops below `7.0 mg/L` (`0.51` pages/day vs `1.16` for naive `< 8.5 mg/L`). The honest catch is that all `8` archive drops below `7.0 mg/L` occurred between `08:00` and `11:40 UTC` alongside recurring inlet probe lifts, so real farm reliability still requires two probes side by side plus hardwired PLC switches.

Offline replay on real archives already on disk. This is not closed loop physical validation. Every number below is measured, none is a target. Nothing here supports a claim of 99.9 percent recall with zero false alarms.

## 1. What was built

| Layer | Module | Role |
|---|---|---|
| 1 | `src/safety/sensor_health.py` | causal streaming health: stale or outage, air exposure or out of bounds, dual probe drift, maintenance lockout |
| 2 | `results/conformal_trigger_summary.json` | calibrated `T1_28M_CQR` lower bound at alpha 0.320 (val budget 1.5 false alerts per day) |
| 3 | `src/safety/supervisor.py` | state machine: NORMAL, TIER_0_FAULT_ISOLATED, TIER_1_SILENT_PREBOOST, TIER_2_HUMAN_ALARM |

Tier 2 pages a human on consensus (critical breach persisting at least 2 consecutive ticks, two healthy probes both below the warn level, or pump closed plus falling DO). With fail safe critical bypass enabled (default since v0.4.0), an uncorroborated downward crash below the critical threshold pages immediately at 0 tick delay unless an independent physical signal confirms fault or out of water (salinity below 25 PSU, explicit maintenance lockout, confirmed depth loss, or a healthy secondary co located DO probe staying safe). The naive baseline pages whenever one raw reading is below a threshold.

## 2. Headline before versus after (measured)

| Metric | Naive single probe | 3 Layer Supervisor | Scope |
|---|---|---|---|
| Human pages per day, threshold 8.5 mg/L naive | 1.16 | 0.51 | Preore test window, 13.76 days |
| Human pages per day, threshold 7.0 mg/L naive | 0.44 | 0.51 | Preore test window |
| Human pages per day, full archive, naive 7.0 | 0.12 | 0.13 | Preore 68.8 days |
| Fault episodes isolated | 0 of 16 (no fault concept) | 16 of 16 (100.0%) | Preore, GIFAS real faults |
| Silent preemption of dips below 9.63 mg/L | 0 of 26 (reactive) | 18 of 26 (69.2%), 0 human pages | Preore test |
| Critical episodes below 7.0 mg/L paged | 6 of 6 | 6 of 6 (100.0%, 95 percent Wilson 0.61 to 1.00) | Preore test |
| Spurious hypoxia pages inside GIFAS labeled faults (naive at 60 percent sat) | 1 | 0 | GIFAS raw 10 minute |

Honest reading: with fail safe critical bypass enabled, the supervisor captures all 6 of 6 Preore test critical episodes below 7.0 mg/L (8 of 8 full archive) at 0 tick delay while keeping 16 of 16 fault isolation, 18 of 26 (69.2%) silent pre boost, and 0 spurious GIFAS air exposure pages. Preore test human pages rise from 0.29 (v0.3.0) to 0.51 per day (6 critical episodes plus 1 dual probe corroborated warning), still well below naive below 8.5 mg/L (1.16 per day) and slightly above naive below 7.0 mg/L (0.44 per day). Caveat: all 8 full archive drops below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lift tickets, so distinguishing real hypoxia crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch.

## 3. Experiment a: Preore real multi sensor faults (20 minute ticks)

EXIT NO3 drift (peak 3994.88 mg/L, ENTRANCE NO3 range 0.90 to 4.59 mg/L). Label is a hindsight centred rolling median rule (label only, never used by the detector). Label onset 2020/07/08 01:00 UTC. Causal detection 2020/07/08 04:20 UTC, latency 10 ticks (200 minutes) after label onset. Per tick isolation recall 99.78% over 4493 labeled ticks (95 percent Wilson 0.996 to 0.999).

Caveat: the ENTRANCE NO3 probe only came online on 2020/07/07 16:20 UTC, after EXIT NO3 had already climbed from about 1 to about 10 mg/L. The earlier rise (July 1 to July 7) is unscored because no reference probe existed. Only one real drift episode exists, so the recall is a single episode result.

EXIT Depth death: last reading 2020/07/30 10:40 UTC. Flag raised on consecutive missing tick number 3 (delay 2 ticks after the first missing tick). Per tick recall 99.93% over 2879 ticks.

Combined: 2 of 2 fault episodes isolated, per tick recall 99.84%.

False maintenance tickets on ENTRANCE probes: ENTRANCE NO3 tickets 0. Across all ENTRANCE channels 21 tickets (0.31 per day), of which 15 coincide with a physical 0.5 m ENTRANCE depth loss (probe lifted, so not false) and 6 are uncorroborated (no independent maintenance log exists to call them false or true). Drift tickets on ENTRANCE probes: 0. False drift tickets on the paired ODO probes: 0.

Naive comparison: a naive single probe alarm has no fault isolation (recall 0 percent, no tickets). A naive nitrate above 20 mg/L alarm would be active for 4443 ticks (23 onsets) on the drifting probe.

## 4. Experiment b: Preore real oxygen episodes

Episodes are contiguous ticks of EXIT ODO below a threshold. Supervisor Layer 1 parameters were set after inspecting these archives (in sample). The Tier 1 forecast offsets were fitted on embargoed validation and are scored on the untouched test window.

| Window | Naive below 9.63 per day | Naive below 8.5 per day | Naive below 7.0 per day | Supervisor pages per day | Supervisor tickets per day |
|---|---|---|---|---|---|
| Test window (13.8 days) | 1.02 | 1.16 | 0.44 | 0.51 | 0.65 |
| Full archive (68.8 days) | 0.78 | 0.39 | 0.12 | 0.13 | 0.51 |

Test window: 6 critical episodes below 7.0 mg/L (1 single tick, 5 of two or more ticks). Naive pages all 6 including 1 single tick nuisance spike(s). Supervisor paged 6 of 6 (100.0%), 5 of 5 of the multi tick episodes. Pages not matching a critical episode: 1. Page reasons: {'fail_safe_critical_bypass': 6, 'dual_probe_corroborated': 1}.

Full archive: 8 critical episodes below 7.0 mg/L (3 single tick, 5 of two or more ticks). Naive pages all 8 including 3 single tick nuisance spike(s). Supervisor paged 8 of 8 (100.0%), 5 of 5 of the multi tick episodes. Pages not matching a critical episode: 1. Page reasons: {'fail_safe_critical_bypass': 8, 'dual_probe_corroborated': 1}.

Episode detail (full archive, critical below 7.0 mg/L):

| Start | Ticks | Min DO | Supervisor paged | Offset ticks | Miss reason |
|---|---|---|---|---|---|
| 2020/08/05 10:20 UTC | 1 | 6.35 | True | 0 | n/a |
| 2020/08/12 11:40 UTC | 1 | 6.29 | True | 0 | n/a |
| 2020/08/28 08:00 UTC | 2 | 5.84 | True | 0 | n/a |
| 2020/09/03 11:00 UTC | 1 | 6.61 | True | 0 | n/a |
| 2020/09/05 08:40 UTC | 2 | 6.71 | True | 0 | n/a |
| 2020/09/06 10:20 UTC | 2 | 6.20 | True | 0 | n/a |
| 2020/09/07 08:20 UTC | 3 | 6.66 | True | 0 | n/a |
| 2020/09/08 09:20 UTC | 2 | 6.26 | True | 0 | n/a |

Important: these critical episodes are defined only by a threshold on the same probe. All 8 archive drops below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lift tickets, so distinguishing real crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch. There is no independent welfare ground truth, so capture rate here is agreement with a threshold rule, not with fish outcomes.

Tier 1 silent preboost (test window, T1_28M_CQR alpha 0.320):

| Threshold | Episodes | Preempted (supervisor gated) | Rate | Mean lead min | Forecast only replay preempted | False alerts per day | Human pages from Tier 1 |
|---|---|---|---|---|---|---|---|
| 9.63 mg/L (alpha 0.320) | 26 | 18 | 69.2% | 53.3 | 18 | 1.16 | 0 |
| 8.50 mg/L | 18 | 8 | 44.4% | 62.5 | 8 | 0.51 | 0 |

Alignment check: raw Preore CSVs rebuilt on the 20 minute grid match `data/preore_20min.parquet` exactly (max abs difference 0.0 mg/L over 4954 ticks).

## 5. Experiment c: GIFAS real air exposure and outages

Aug 25 to 27, 2019 event (raw 10 minute sensors): minimum salinity 0.008 PSU, maximum DO 166.15 percent saturation on resubmersion. Exposure 2019/08/25 08:30 UTC to 2019/08/27 08:00 UTC (47.7 hours). Supervisor blanked the DO probe 0 ticks after the first low salinity tick and confirmed the lockout after 1 ticks (10 minutes per tick). Naive alarm at 60 percent saturation fired 1 hypoxia page onset(s) (29 alarm ticks) in the event window, all of them caused by a probe that was out of the water. Supervisor human pages in the same window: 0.

Outages (NaN streak of at least 3 ticks): 7 of 7 episodes isolated, per tick recall 99.577% over 3309 ticks. The longest outage is 435 hours. Air exposure (salinity below 25 PSU): 7 of 7 episodes isolated, per tick recall 100.00%. The supervisor also isolated 8.8 hours outside the labels (settle holds and step guards), which is blind time it costs.

Caveat: the salinity below 25 PSU rule is the same rule the archive builder used to flag air exposure, so air exposure recall verifies the plumbing and the settle logic, not an independent discovery. The outage label (missing samples) is objective.

| Naive and supervisor critical (percent sat) | Naive pages per day | Naive pages inside labeled faults | Supervisor pages per day | Supervisor pages inside labeled faults |
|---|---|---|---|---|
| 50 | 0.17 | 2 | 0.16 | 0 |
| 60 | 0.28 | 1 | 0.25 | 0 |
| 70 | 0.17 | 1 | 0.15 | 0 |

Hourly `data/paired.parquet` replay (salinity mask flag re injected as an out of range salinity; missing oxygen runs of [99, 6, 3, 4, 434] hours, so the long outage is 434 hours): outages 5 of 5 isolated (per tick recall 98.17%), air exposure 7 of 7 isolated, headline naive pages inside labeled faults 0, supervisor 0.

## 6. Oman tilapia tank (secondary, aligned operator event log)

Raw readings on a 5 minute grid (2026/03/26 20:00 UTC to 2026/04/27 22:20 UTC, 32.1 days). Operator logged Maintenance, Water Change and power off entries set an explicit maintenance flag (50 ticks). Outage episodes 8 (8 isolated). Naive below 4 mg/L: 1 page onsets (0 inside logged maintenance). Supervisor: 1 page onsets (0 inside logged maintenance), 33 tickets. NOT exercised: no pump closed ticks are aligned with the logged readings (the logged pump closed events predate the raw logging start)

Wave 2 `iot_1min_ops` replay included (20874 one minute ticks over 14.5 days, 7 outage episodes of which 7 isolated, 132 explicit maintenance or water change ticks, 0 pump closed ticks). Naive below 4 mg/L: 0 page onsets. Naive below 5 mg/L: 6 page onsets (0 inside logged water change). Supervisor: 0 page onsets, 24 tickets. Pump path: NOT exercised: no pump closed ticks are aligned with the logged readings (the logged pump closed events predate the raw logging start).

## 7. Causal invariance verification

* preore_20min_with_forecast: 10 random cuts on 4954 rows, every input column strictly after the cut replaced by junk (NaN, plus and minus 1e6, random draws). max_state_diff 0, max_decision_diff 0, max_truncation_diff 0, passed True.
* gifas_raw_10min_aug_sep_2019: 6 random cuts on 5328 rows, every input column strictly after the cut replaced by junk (NaN, plus and minus 1e6, random draws). max_state_diff 0, max_decision_diff 0, max_truncation_diff 0, passed True.

Scope limit: the invariance holds for the supervisor given its inputs. The Tier 1 forecast at origin t is read from the precomputed prediction file. Its causality depends on the upstream forecasting pipeline (tested separately), not on this check.

## 8. Synthetic logic checks (not real metrics)

* pump_closed_plus_falling_do_pages_at_7_9_mg_l: True
* same_trace_without_pump_signal_pages: False
* two_healthy_probes_below_warn_page: True
* maintenance_flag_suppresses_critical_page: True
* maintenance_flag_opens_ticket: True
* jump_to_critical_pages_on_first_low_tick: True
* gradual_decline_pages_on_first_critical_tick: True
* uncorroborated_single_tick_dip_pages_immediately: True
* legacy_no_bypass_suppresses_single_tick_dip: True
* colocated_safe_probe_suppresses_single_probe_crash: True

## 9. What is verified offline and what still needs physical hardware

| Item | Verified offline | Blocks 99.9 percent with zero false alarm autonomy | Still required |
|---|---|---|---|
| Layer 1 causal sensor health (outage, flatline, range, step, depth loss, air exposure) | True | False | parameters were set after inspecting these archives (in sample); needs a held out farm |
| Dual probe drift detection | True | True | co located dual probes at the SAME outlet; Preore pairs sit at different points so natural inlet to outlet differences are not separable from drift |
| Tier 1 silent preboost from calibrated forecast | True | True | live closed loop valve and LOX feedback to measure real avoided exposure; offline replay assumes a fixed 20 minute ramp |
| Tier 2 actuator or pump closed plus falling DO consensus | False | True | hardwired 1 second flow switch and pump current transducer wired to the PLC |
| Independent physical interlocks | False | True | hardwired 1 second PLC interlocks: flow switch, pump current, LOX tank pressure |
| Live closed loop valve feedback | False | True | valve position and LOX flow feedback into the supervisor |
| Multi farm and multi season validation | False | True | several farms and at least one full seasonal cycle with operator labelled incidents |
| Ground truth for hypoxia incidents | False | True | operator confirmed incident log and independent reference DO measurements |

This system must not be deployed as an unattended sole safeguard. It still requires a hardwired 1 second PLC flow switch, pump current sensing, LOX tank pressure interlocks, co located dual probes at the same outlet, live closed loop valve feedback, and multi farm seasonal validation before any autonomy claim.

## 10. Known limitations

* Offline replay only. No closed loop actuation was measured.
* Layer 1 thresholds were chosen after inspecting the same archives, so detection results are in sample. No held out farm exists.
* Fault labels are hindsight or rule based (EXIT NO3 drift: centred median rule; air exposure: salinity below 25 PSU, the archive builder's own rule). Only outage labels are objective.
* Only one real drift episode, one real probe death, and one documented air exposure event with full sensors exist. Episode level recall has wide uncertainty.
* Critical oxygen episodes are threshold defined on the same probe. They may include measurement artefacts. No operator confirmed welfare ground truth.
* With fail_safe_critical_bypass=True (default since v0.4.0), uncorroborated single probe crashes below critical page at 0 tick delay (6 of 6 Preore test, 8 of 8 full archive) unless confirmed by an independent physical signal; distinguishing real crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch.
* The pump closed plus falling DO path and co located dual probe corroboration are not exercised by any real archive (synthetic unit checks only).
* Preore ENTRANCE and EXIT probes are not co located, so inlet to outlet differences are not separable from drift except at catastrophic scale.
* The Tier 1 forecast at origin t is read from a precomputed prediction file. Its causality is inherited from the upstream pipeline.

Files: `results/safety_supervisor_summary.json`, `results/safety_incidents.csv`, `reports/figures/safety_layers_benchmark.png`, `reports/figures/fault_isolation_timeline.png`. Runtime 4.7 seconds.
