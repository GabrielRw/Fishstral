# Fishstral Decision Memo: Dual Track Architecture

## Plain language summary

This memo explains why Fishstral stopped trying to predict routine 1 hour oxygen levels from fish swimming depth and instead split into two focused tracks. Adding sonar depth barely changed oxygen error on the Norwegian salmon archive (`+0.0184 pct_sat`, statistically inconclusive), missed lots of daylight hours, and could not anticipate abrupt raceway drops below `7.0 mg/L`. Today, Track 1 uses clean optical water probes for short horizon oxygen warnings, while Track 2 uses standalone cameras to spot feeding changes and group agitation, leading toward a safe passive pilot on a French trout farm.

## Decision Question and Strategic Pivot

Fishstral began with a single question: do causal fish school depth summaries derived from in cage sonar reduce routine 1 hour dissolved oxygen forecast error relative to an identical sensor only foundation model?

The empirical answer on the GIFAS marine Atlantic salmon archive (`pct_sat`, 16 models, 176 common paired origins at 1 hour) is **INCONCLUSIVE** (`ci_spans_zero`). Adding sonar depth features to `Timestral 5M` (`T1` minus `T2`) shifted 1 hour MAE by only `+0.0184 pct_sat` (T1 MAE `1.7041`, T2 MAE `1.7028` on the common 16 model intersection; paired bootstrap `+0.0184`, 95 percent CI `-0.0165` to `+0.0679` across 200 paired origins and 50 independent blocks). Upgrading to `Timestral 28M` (`T1_28M` minus `T2_28M`) showed the same inconclusive margin: `+0.0169 pct_sat` (95 percent CI `-0.0036` to `+0.0355`).

Three structural realities forced a pivot away from trying to beat routine 1 hour sensor MAE with fish depth alone:

1. **Marginal and inconclusive depth gain**: Routine 1 hour oxygen levels are governed primarily by recent hydraulic inertia, temperature, and inflow oxygen rather than school depth shifts.
2. **Missing not at random (MNAR) sonar gaps**: Across observed GIFAS oxygen hours, `37.9` percent lack sonar readings, and missingness differs sharply between day and night (`p < 0.001`), risking biased behavioral covariates when light or turbidity degrades.
3. **Abrupt operational shocks dominate acute risk**: On freshwater trout raceways (Preore and Royer), severe dips below `7.0 mg/L` plunge by `3+ mg/L` inside a single hour and rebound rapidly. Every 1 hour model scored `0.0` percent pre onset recall on those events, proving that neither hourly cadence nor unlogged fish depth alone can preempt sudden shocks.

Fishstral therefore adopts a **Dual Track Architecture** separating what water quality probes forecast best from what cameras detect best:

* **Track 1 (Sensor first short horizon oxygen control)**: Industrial optical probes, inlet and outlet hydraulics, calibrated probabilistic quantiles, and high cadence sampling (1 to 20 minutes) to forecast routine trends and preempt gradual oxygen drawdowns.
* **Track 2 (School level camera intelligence for what probes miss)**: Standalone continuous underwater and overhead video monitoring focused on feeding cessation, sudden agitation, crowding shifts, and occlusion robust tracking.

## Track 1: Sensor First Short Horizon Oxygen Control

### Marine Baseline and Residual Target Fix (`GIFAS`, `pct_sat`)

Across the 16 model GIFAS suite (primary horizon 1 hour, strict target embargo with 0 violations), the residual target fix delivered the largest tabular model improvement: predicting the increment (`y_{t+h} - y_t`) instead of absolute oxygen level cut `XGBoost` 1 hour MAE by `1.1157 pct_sat` (`X` minus `X_res`, 95 percent CI `+0.7872` to `+1.4230`, verdict `positive`) and by `1.4497 pct_sat` with behavior features (`X+` minus `X+_res`, 95 percent CI `+1.1135` to `+1.7646`). Direct level trees suffered severe autumn regime shift bias (`+2.67` to `+3.21 pct_sat`). On `GIFAS`, `T2_28M` achieved the lowest 1 hour MAE (`1.6519 pct_sat`), while `OLS` (`1.7139`) remained statistically tied with `T2_28M` (`+0.0234 pct_sat`, `inconclusive`). Zero contiguous low oxygen episodes fell below `61.4988 pct_sat` inside the paired test split (`scarcity flag: True`).

### Hourly Freshwater Trout Benchmark (`Preore` and `Royer`, `mg/L`)

On the independent Preore freshwater rainbow trout raceway (`Zenodo 5907365`, 3,275 observed hours across three campaigns, `NO3` strictly excluded due to drift up to `1,441.19 mg/L`), zero shot `Timestral 28M` with causal inlet oxygen and temperature (`T1_28M`) achieved `0.2311 mg/L` MAE at 1 hour (`20.8` percent below Persistence at `0.2917`) and `0.4382 mg/L` at 6 hours (`41.9` percent below Persistence at `0.7547`). Adding inlet oxygen and temperature improved `T1_28M` reliably (`+0.0087 mg/L` at 1 hour, CI `+0.0035` to `+0.0149`; `+0.0393 mg/L` at 6 hours, CI `+0.0160` to `+0.0654`). Compact dual branch `AquaPatch` excelled at 6 hours (`0.4828 mg/L`) without foundation model weights.

**Provenance disclosure (`Royer` non independence)**: Royer and Pastres (`Zenodo 7309038`, 696 hourly rows) is **NOT an independent farm**. After converting naive `Europe/Rome` summer time to UTC, all 696 of 696 rows match Preore Campaign 1 exactly (`0.0 mg/L` difference on outlet and inlet DO). On that diagnostic subset, `T1_28M` scored `0.4248 mg/L` MAE at 1 hour (`17.5` percent below Persistence at `0.5151`). Royer is never summed with Preore as independent sample size.

### High Frequency Trout Raceway (`Preore 20 min`, `mg/L`)

Reprocessing Preore Campaign 3 at native 20 minute cadence (`4,954` contiguous ticks, zero gaps, `NO3` excluded due to drift up to `3,994.88 mg/L`) revealed nearly `1.0 mg/L` of severe hypoxia masked by hourly averaging (`5.84 mg/L` raw minimum versus `6.81 mg/L` hourly mean; sharpest 20 minute drop `-3.27 mg/L` versus `-2.31 mg/L` hourly).

1. **Foundation model dominance at every horizon**: `T1_28M` achieved the lowest MAE at every horizon from 20 to 180 minutes (`0.1918` mg/L at 20 min, `0.2958` at 40 min, `0.3405` at 60 min, `0.4130` at 120 min, `0.4871` at 180 min; overall `0.3472` mg/L), beating `P`, `OLS`, `X_res`, `AquaPatch`, and `T0_28M` with strictly positive 95 percent moving block bootstrap CIs at every individual horizon.
2. **Inlet DO plus temperature gain confirmed**: Adding covariates improved `T1_28M` over `T0_28M` at every horizon (`+0.0053` mg/L at 20 min, `+0.0240` at 60 min, `+0.0608` at 180 min; all CIs strictly positive).
3. **5M ties 28M at half the CPU cost**: `T1` (5M) versus `T1_28M` (28M) differed by only `+0.0029 mg/L` overall (95 percent CI `-0.0048` to `+0.0108`, `inconclusive`) while cutting CPU inference latency by more than half (`37.49` s versus `78.19` s across 991 origins).
4. **Early warning doubled at `p10`**: At `dev_val_p10` (`9.63 mg/L`, 60 min horizon), `T1_28M` doubled pre onset recall over Persistence (`40.0` percent, 10 of 25 episodes, versus `20.0` percent, 5 of 25) while cutting false alerts nearly in half (`2.11` versus `3.79` per day).
5. **Abrupt shock limitation**: Even at 20 minute cadence, **every model scored `0.0` percent pre onset recall (0 of 6 episodes)** on severe daytime operational shocks below `7.0 mg/L`. Without feeder, valve, or flow logs, pure water history cannot anticipate flat baseline crashes.

### Offline Proactive Aeration Trigger Replay (`is_offline_replay: true`)

On the untouched Preore 20 minute test split (`13.76` days, fixed 20 minute valve ramp assumption), proactive 20 to 60 minute lookahead triggering (`results/aeration_replay.json`) is explicitly labeled **`is_offline_replay: true`** and is **NOT closed loop physical validation**.

| Policy (`dev_val_p10`, `9.63 mg/L`, 26 episodes) | Preempted | Preemption Rate | Mean Lead (min) | Avoided Exposure (min) | Duty Overhead (h/day) | False Alerts / Day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reactive probe (`DO < threshold`) | 0 / 26 | 0.0% | n/a | 0 | 0.00 | 0.00 |
| `T1_28M` median | 10 / 26 | 38.5% | 42.0 | 160 | +0.22 | 0.29 |
| `T1_28M` lower quantile `q10` | 26 / 26 | 100.0% | 83.1 | 500 | +3.95 | 7.77 |
| `AquaPatch` point | 11 / 26 | 42.3% | 52.7 | 120 | +0.56 | 0.65 |

At `8.50 mg/L` (`18` episodes), `T1_28M q10` preempted `17` of `18` (`94.4` percent, `280` min avoided, `+2.71` h/day overhead, `5.59` false alerts/day). Median predictions alone occasionally shut off early during rebounds, yielding negative avoided exposure at `8.50 mg/L` for `T1` median (`-60` min) and `AquaPatch` (`-80` min). Any future live controller must OR proactive forecast triggers with a reactive hardware safety latch.

### Hardware Floor on Low Cost Probes (`Oman IoT 5 min`, `mg/L`)

On the Oman low cost analog galvanic Nile tilapia stream (Segment S3, `515` contiguous 5 minute windows, `42.92` hours), measurement noise dominates: step difference robust MAD sigma is `0.583 mg/L` (`4.9x` higher than Preore optical probe sigma `0.119 mg/L`). All smooth models crushed naive Persistence (`P`: `0.7451 mg/L` at 30 min, `0.6376` overall), which extrapolates raw noise. `AquaPatch` won at 5 min (`0.4371 mg/L`), `OLS` won at 15 min (`0.4875`), `X` won at 30 min (`0.4837`) with `OLS` close (`0.5026`), and `T0` won at 60 min (`0.4855`). Overall `OLS` (`0.4833`) and `T1_28M` (`0.4902`) were statistically tied (`-0.0070`, CI `-0.0310` to `+0.0244`, `inconclusive`), and covariates showed zero measurable gain. Industrial optical probes are mandatory for reliable short horizon hypoxia control.

## Track 2: School Level Camera Intelligence for What Probes Miss

All Track 2 vision benchmarks are **strictly standalone** and are never paired with GIFAS or Preore water quality logs.

### Pillar A: Feeding Appetite and Cessation (`UFFIA` Demo Clips)

Using 10 lightweight CPU school level optical flow, frame difference, spatial entropy, and Laplacian features (5 fps inside 1 s windows, resized to `320 x 180`), feature extraction ran at **6.72x real time on CPU** (`148.76` ms per 1 s window). Automated physical gating (luma `>= 60.0` and Laplacian energy `>= 50` percent of clip bright median) uncovered and removed 3 second black title cards and blur fade transitions across all four clips (`12` `excluded_intro` windows), preventing `94M+` variance spikes that previously crippled `StandardScaler`.

With strict per clip chronological splitting and a dropped `5.0` second embargo (`61` train, `20` embargo, `24` untouched test windows), `RandomForestClassifier` achieved **`0.7917` 4 class accuracy**, **`0.7417` macro F1**, **`0.9375` feeding versus cessation AUROC** (`0.8000` cessation F1), and **`1.0000` strong frenzy AUROC**. Top features across every ranking criterion were `diff_p95`, `diff_mean`, and `grid_motion_entropy`.

**Honest caveat**: On screen timestamps show all four demonstration clips share the **same fixed overhead indoor tank within 7 minutes on June 24, 2022** (`Strong` `14:38`, `Medium` `14:40`, `Weak` `14:42`, `None` `14:45`), and `Medium.mp4` yields only `1` test window after intro trimming and embargo. These figures represent a **same tank temporal upper bound**; cross tank, cross lighting, and cross farm validation (for example full AV FFIA) is required before production feed stop deployment.

### Pillar B: Continuous School Tracking and Anomaly Detection (`BoostCompTrack` 40 s AVI)

On the real continuous 40 second `Korsneset_Merd07_22228352` clip (`1224 x 1024`, 200 frames sampled at 5.0 fps), fine tuned `YOLOv8n` plus two stage `ByteTrack` maintained **`824` unique confirmed tracks** (mean `2.36` s, **max `24.60` s**), recovering **`2,514` Stage 2 low confidence occlusion matches (`28.24` percent of all matched updates)**. End to end MPS latency averaged `277.85` ms/frame (`3.60` fps; Farneback flow took `52.2` percent, ByteTrack only `1.2` percent).

Fit strictly on seconds 0 to 19 and evaluated untouched on normal seconds 20 to 39, the raw 1 second composite detector generated **`11 / 20` false alarms (`55.0` percent, `33.0` alerts/min)**. **All 11 came from raw MAD drift (`mad_max_z >= 3.5`)** caused by normal lateral school milling across the camera frame, while **`IsolationForest` alone triggered `0 / 20` (`0.0` percent)**. A post hoc 3 second consecutive persistence filter dropped false alarms to `2 / 20` (`10.0` percent, `6.0`/min), demonstrating why production deployment requires multi minute/multi day baselines plus persistence filtering.

**Offline fault injection disclosure (`is_offline_fault_injection: true`)**: Perturbations applied offline to copies of seconds 20 to 39 at second 26 are **NOT field hypoxia events**. Reporting exact channel attribution avoids confounding by second 26 baseline drift: `inlet_piling_shift` (channel delay `0` s, peak z `10.66`), `panic_burst_shock` (delay `0` s, peak z `8.20`), and `surface_crowding_ramp` (delay `1` s, peak z `15.49`) broke cleanly above drift, whereas `sudden_freeze_lethargy` (65 percent flow drop) stayed inside normal speed variability (peak z `2.71`, max score delta `+0.052`, undetected on injected channel).

### Pillar C: Cross Camera Detector Upgrade and Vision API Audit

Training `YOLOv8n` strictly on `CS_train` (25 train frames, 6 internal val frames) and pairing it with two stage `ByteTrack` delivered a **`3.83x` F1 jump** (`0.1326` to `0.5085` at IoU `0.50`) and a **`46.3` percent count MAE cut** (`55.12` to `29.62`) on untouched cross camera `TS_train`, including `8.5x` recall gain on occluded salmon (`0.0516` to `0.4405`). Because BoostCompTrack lacks persistent cross frame IDs, **`IDF1` is honestly omitted (`null`)**. Live Mistral documentation verification confirmed `pixtral-large-24-11` was deprecated February 27, 2026 and retired May 31, 2026; GA alternatives (`mistral-large-4-0`, `mistral-small-2603`, `ministral-8b-2512`, `ministral-14b-2512`) are logged in `results/vision_summary.json`, while API inference remains `not_run_missing_api_key`.

## Next Step

Execute the **Dual Track French Rainbow Trout Raceway Passive Pilot** (`reports/trout_pilot_protocol.md`) combining Track 1 industrial optical probes plus operational event logs at 1 to 5 minute NTP synced UTC cadence with Track 2 calibrated overhead and angled cameras, multi day baseline anomaly modeling, and strictly separate cross tank feeding evaluation.
