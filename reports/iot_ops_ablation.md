# EXP-013: Layer 2 operational covariate ablation (Oman tilapia IoT, 1 minute)

## Plain language summary

We tested whether adding `40` real operator logged farm events (feeding, water changes, pump notes, maintenance) to 1 minute oxygen telemetry from the Oman tilapia pond improved short horizon forecasts. It did not: adding manual notes made residual `XGBoost` worse at `5`, `15`, and `30` minutes and left `Timestral 5M` basically unchanged (maximum difference `0.0009 mg/L`). The honest reason is simple: manual phone logs missed live hardware overlap, with `0` logged pump shutoffs inside the live sensor windows, showing that real automation needs direct PLC switch signals instead of handwritten notes.

Real ~6 second raw telemetry from `AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset` (commit `d95207b6f129c3de1f426ec90eed5a38f46832b8`, DOI 10.3390/s26134242, license CC BY 4.0) is aggregated into completed 1 minute UTC windows and joined to all 40 real operator logged events. Every row has `is_synthetic=False` and `oxygen_reconstructed=False`. No oxygen target is interpolated.

## 1. Timestamp alignment

* Raw readings: naive ISO 8601 (no tz offset), documented as local Oman time GMT+4.
* Event log `start_time`, `end_time`, `timestamp_logged`: naive local clock timestamp with minute resolution.
* Conversion applied to both clocks: tz_localize('Asia/Muscat') then tz_convert('UTC') for both (UTC = local minus 4 h). Oman (Asia/Muscat) has no DST.
* Event spans are treated as `[start minute, end minute + 1 minute)` because the log has minute resolution. A 1 minute window `[T minus 1 min, T)` carries a flag when it intersects that span.
* Recency features use an event only once it is known, meaning at the later of the span end and the operator `timestamp_logged`. `mins_since_*` is T minus that event span end.
* Clock consistency check: the operator `reading_id_start` counter versus the live raw file row position gives a constant implied offset for events 32 to 40. Median offset 6896 rows, maximum deviation 21 rows (2.3 minutes at the median 6.56 s sampling). A 4 hour clock mismatch would move the offset by about 2196 rows, so both clocks agree to within a few minutes. Events 29 to 31 carry small reading ids from a reset counter and cannot be checked this way.
* Limitation: water changes leave no detectable step in temperature or pH in the 1 minute series at any tested shift (scan of plus or minus 6 hours), so alignment rests on the dataset documentation plus the reading id consistency check, not on a physical response.

## 2. Raw stream handling

| Item | Value |
|---|---|
| Offline raw rows | 41663 |
| Live raw rows | 102670 |
| Offline out of order rows | 23 |
| Offline duplicate timestamps dropped | 541 |
| Offline rows used (before live main segment) | 38080 |
| Offline rows excluded (concurrent with live main segment, conflicting values, or after the event log) | 3042 |
| Zero DO glitch rows dropped | 2 |
| Raw rows used | 140748 |
| 1 minute rows (full grid) | 20874 |
| Observed oxygen windows (at least 3 valid readings) | 15519 |

Continuous segments (gap over 10 minutes starts a new segment):

| Segment | Start UTC | End UTC | Hours | Observed | Feeding | Water change | Pump closed | Maintenance | Aerator |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-03-26T15:57:00+00:00 | 2026-03-26T23:19:00+00:00 | 7.383 | 443 | 0 | 0 | 0 | 0 | 0 |
| 1 | 2026-03-27T01:34:00+00:00 | 2026-03-27T13:14:00+00:00 | 11.683 | 697 | 1 | 0 | 0 | 0 | 0 |
| 2 | 2026-03-28T08:53:00+00:00 | 2026-03-30T03:42:00+00:00 | 42.833 | 2567 | 0 | 0 | 0 | 0 | 0 |
| 3 | 2026-03-30T04:15:00+00:00 | 2026-03-30T04:42:00+00:00 | 0.467 | 26 | 0 | 0 | 0 | 0 | 0 |
| 4 | 2026-03-31T06:02:00+00:00 | 2026-03-31T06:36:00+00:00 | 0.583 | 30 | 0 | 0 | 0 | 0 | 0 |
| 5 | 2026-04-01T09:58:00+00:00 | 2026-04-01T10:30:00+00:00 | 0.55 | 33 | 0 | 0 | 0 | 0 | 0 |
| 6 | 2026-04-01T14:12:00+00:00 | 2026-04-01T20:19:00+00:00 | 6.133 | 368 | 0 | 0 | 0 | 0 | 0 |
| 7 | 2026-04-02T06:31:00+00:00 | 2026-04-10T03:50:00+00:00 | 189.333 | 11355 | 6 | 82 | 0 | 0 | 0 |

## 3. Event overlap audit (40 real events)

| Event class | Logged | Inside real telemetry | Inside ablation segment |
|---|---|---|---|
| feeding | 12 | 7 | 6 |
| water_change | 9 | 4 | 4 |
| pump_closed | 2 | 0 | 0 |
| pump_opened | 2 | 2 | 2 |
| maintenance | 1 | 0 | 0 |
| aerator_incident | 2 | 0 | 0 |
| fish_weight | 3 | 0 | 0 |
| other | 9 | 4 | 0 |
| total | 40 | 17 | 12 |

Events 1 to 15 precede the first raw reading (2026 03 26 19:56 local) and further events fall in telemetry gaps, so they cannot enter any window. Only feeding and water change events occur inside the ablation segment. Pump closed, maintenance, and aerator incident flags are therefore constant zero in the ablation segment, and `mins_since_pump_closed` is only a linear clock since the last pump closure on 2026 03 26.

## 4. Ablation design

* Segment 7: 2026-04-02T06:31:00+00:00 to 2026-04-10T03:50:00+00:00, 11360 windows (11355 observed).
* Strict chronological 60/20/20 split: train 6816, val 2272, test 2272 rows. Val starts 2026-04-07T00:07:00+00:00, test starts 2026-04-08T13:59:00+00:00. Train origins need their target before val start, val origins need their target before test start.
* Event windows by split: train (feeding 4, water change 63, pump closed 0, maintenance 0, aerator incident 0); val (feeding 1, water change 0, pump closed 0, maintenance 0, aerator incident 0); test (feeding 1, water change 19, pump closed 0, maintenance 0, aerator incident 0). Windows are 1 minute, so a 20 minute water change is about 20 windows.
* Models: `P` persistence; `X_res_sensor_only` residual XGBoost (DO lags, rolling mean and std, temperature, pH, `do_intra_min_std`, hour of day); `X_res_with_ops` the identical model plus 5 flags and 3 recency features; `T0_5M`, `T1_5M_sensor`, `T1_5M_with_ops` zero shot Timestral 5M (revision `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`, context 288, CPU). T1 uses past covariates plus calendar known covariates; the ops variant adds the 8 operational channels as past covariates.
* XGBoost: 400 trees, depth 4, learning rate 0.05, early stopping 30 on val, seed 42, one model per horizon, residual target `y(t+h) minus y(t)`.
* All models are scored on identical test origins per horizon (oxygen observed at origin and target). Bootstrap: moving block, block 60 origins, 2000 resamples, seed 42, on per origin absolute error differences.

Test origins per horizon: 5 min: 2263, 15 min: 2253, 30 min: 2238, 60 min: 2208.

## 5. Test MAE (mg/L)

| Model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| P | 0.7718 | 0.8131 | 0.8796 | 0.9309 |
| X_res_sensor_only | 0.6126 | 0.6316 | 0.6684 | 0.7284 |
| X_res_with_ops | 0.6270 | 0.6661 | 0.7472 | 0.7420 |
| T0_5M | 0.6009 | 0.6330 | 0.6673 | 0.7277 |
| T1_5M_sensor | 0.5990 | 0.6339 | 0.6701 | 0.7283 |
| T1_5M_with_ops | 0.6000 | 0.6337 | 0.6694 | 0.7286 |
| X_res_ops_informative_only | 0.6308 | 0.6838 | 0.7552 | 0.7440 |
| X_res_ops_recency_only | 0.6407 | 0.7082 | 0.7559 | 0.7437 |
| X_res_ops_flags_only | 0.6103 | 0.6340 | 0.6680 | 0.7313 |

## 6. Paired differences with 95% moving block bootstrap CIs

Positive values mean the first model has the larger error, so operational covariates help.

| Comparison | Horizon | Mean diff (mg/L) | 95% CI | Verdict |
|---|---|---|---|---|
| X_res_sensor_only_minus_with_ops | 5 | -0.0144 | [-0.0257, -0.0063] | ops_harmful |
| T1_5M_sensor_minus_with_ops | 5 | -0.0009 | [-0.0020, +0.0002] | inconclusive |
| X_res_sensor_only_minus_ops_informative_only | 5 | -0.0182 | [-0.0311, -0.0081] | ops_harmful |
| X_res_sensor_only_minus_ops_recency_only | 5 | -0.0281 | [-0.0446, -0.0153] | ops_harmful |
| X_res_sensor_only_minus_ops_flags_only | 5 | +0.0023 | [-0.0014, +0.0061] | inconclusive |
| P_minus_best_model (best: T1_5M_sensor) | 5 | +0.1728 | [+0.1513, +0.1956] | best_beats_persistence |
| X_res_sensor_only_minus_with_ops | 15 | -0.0345 | [-0.0521, -0.0200] | ops_harmful |
| T1_5M_sensor_minus_with_ops | 15 | +0.0001 | [-0.0017, +0.0013] | inconclusive |
| X_res_sensor_only_minus_ops_informative_only | 15 | -0.0521 | [-0.0743, -0.0343] | ops_harmful |
| X_res_sensor_only_minus_ops_recency_only | 15 | -0.0766 | [-0.1058, -0.0528] | ops_harmful |
| X_res_sensor_only_minus_ops_flags_only | 15 | -0.0023 | [-0.0072, +0.0014] | inconclusive |
| P_minus_best_model (best: X_res_sensor_only) | 15 | +0.1815 | [+0.1602, +0.2029] | best_beats_persistence |
| X_res_sensor_only_minus_with_ops | 30 | -0.0789 | [-0.0979, -0.0577] | ops_harmful |
| T1_5M_sensor_minus_with_ops | 30 | +0.0007 | [-0.0016, +0.0020] | inconclusive |
| X_res_sensor_only_minus_ops_informative_only | 30 | -0.0869 | [-0.1053, -0.0653] | ops_harmful |
| X_res_sensor_only_minus_ops_recency_only | 30 | -0.0876 | [-0.1169, -0.0554] | ops_harmful |
| X_res_sensor_only_minus_ops_flags_only | 30 | +0.0004 | [-0.0052, +0.0053] | inconclusive |
| P_minus_best_model (best: T0_5M) | 30 | +0.2123 | [+0.1815, +0.2380] | best_beats_persistence |
| X_res_sensor_only_minus_with_ops | 60 | -0.0135 | [-0.0491, +0.0318] | inconclusive |
| T1_5M_sensor_minus_with_ops | 60 | -0.0004 | [-0.0019, +0.0011] | inconclusive |
| X_res_sensor_only_minus_ops_informative_only | 60 | -0.0155 | [-0.0461, +0.0172] | inconclusive |
| X_res_sensor_only_minus_ops_recency_only | 60 | -0.0152 | [-0.0521, +0.0263] | inconclusive |
| X_res_sensor_only_minus_ops_flags_only | 60 | -0.0029 | [-0.0123, +0.0058] | inconclusive |
| P_minus_best_model (best: T0_5M) | 60 | +0.2032 | [+0.1623, +0.2381] | best_beats_persistence |

`P_minus_best_model` selects the best non persistence model on the test MAE itself, which is optimistic for the best model. The sensor minus ops comparisons are fixed in advance.

## 7. Event conditioned diagnostic (test origins within 60 minutes after or during an event)

| Horizon | Origins near event | P MAE | X_res_sensor_only MAE | X_res_with_ops MAE |
|---|---|---|---|---|
| 5 | 124 | 0.8724 | 0.6890 | 0.6721 |
| 15 | 124 | 0.8921 | 0.6275 | 0.6503 |
| 30 | 124 | 0.8525 | 0.6027 | 0.6745 |
| 60 | 124 | 0.8923 | 0.6004 | 0.6719 |

## 8. Verdict

No supported operational lift. Operational covariates are not helpful: the XGBoost with_ops model is significantly worse than sensor_only at horizons [5, 15, 30] min, and the Timestral differences are not distinguishable from zero. T1_5M sensor minus with_ops differs by at most 0.0009 mg/L in absolute mean, with supported lift at: none; harmful at: none. The flags only XGBoost variant is significant at: none. The likely cause of the full X_res with_ops harm is the three mins_since_* features, which drift monotonically and partly leave the training range in val and test, so trees cannot extrapolate them (the recency only variant is the worst). Only 1 feeding window and 19 water change windows fall in the test split (2 real events), and pump closed, maintenance and aerator incident flags are constant zero in the whole segment, so the design has very low power to detect event effects. This is a null or negative finding for this dataset, not evidence that operational events never matter.

## 9. Caveats

* The operator logged events after the fact. Active flags during an event assume the operator or actuator state is available in real time; `mins_since_*` uses only events already logged.
* Only one continuous segment with events is long enough for a 60/20/20 split, and very few events fall in val and test. The design has low power for event effects.
* The dataset is a single 180 L tank with noisy low cost sensors (1 minute DO has large intra minute noise), so absolute errors are dominated by sensor noise.
* Figure: `reports/figures/iot_ops_events.png`. Summary JSON: `results/iot_ops_ablation_summary.json`. Data: `data/iot_1min_ops.parquet`, `data/iot_raw_manifest.csv`.
