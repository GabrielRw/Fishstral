# Fishstral Track 2B: Continuous School Level Tracking and Anomaly Detection

## Plain language summary

We ran our fine tuned `YOLOv8n` detector and `ByteTrack` tracker over a real 40 second underwater salmon video to see if a camera can maintain fish tracks and flag sudden group stress without pairing to water logs. Tracking worked well (`824` tracks lasting up to `24.60 s`, recovering `2,514` occluded matches), and three injected stress patterns (crowding, panic burst, and piling) spiked clearly above normal drift. The honest catch is that fitting on only 20 seconds of video caused `11` false alarms in `20` normal seconds from ordinary fish movement (`55.0%`), `IsolationForest` stayed conservative with `0/20` false alarms alone, and sudden lethargy went undetected, while all fault tests were synthetic offline injections rather than real hypoxia.

## Executive Summary

We downloaded and verified the real continuous 40 second BoostCompTrack underwater salmon cage clip (`Korsneset_Merd07_22228352`, Zenodo `10.5281/zenodo.16880877`, CC BY 4.0 license) and processed 200 uniformly sampled frames at 5.0 fps (exact 0.2 s spacing). Using the existing fine tuned YOLOv8n weights trained solely on `CS_train`, two stage ByteTrack tracking, and uncalibrated pixel space raceway behavioral features, the pipeline maintained continuous tracks averaging 2.36 s (max 24.60 s) with 2,514 Stage 2 low confidence occlusion recoveries (28.24% of all matched updates).

A strictly causal school level anomaly detector combining multivariate robust MAD z scores (`MAD * 1.4826`, threshold 3.5) and `IsolationForest` (seed 42) was fit strictly on seconds 0 to 19 and evaluated untouched on normal seconds 20 to 39. On the raw 1 second stream, natural lateral school drift across the camera frame caused **11 false alarms in 20 normal seconds (55.0% false alarm rate, 33.0 false alerts per minute)**. All 11 came from the MAD component (`isoforest_score` alone triggered 0 of 20 seconds).

An explicitly labeled **offline controlled fault injection sensitivity check** (`is_offline_fault_injection: true`, NOT field hypoxia events) was run on independent copies of untouched seconds 20 to 39 with perturbations injected at second 26. Reporting both raw composite triggers and channel specific attribution exposes an important engineering finding: `inlet_piling_shift` (delay 0 s, peak z 10.66), `panic_burst_shock` (delay 0 s, peak z 8.20), and `surface_crowding_ramp` (channel delay 1 s, peak z 15.49) clearly break above natural baseline variability, whereas `sudden_freeze_lethargy` (65% flow drop) stays within normal swimming speed fluctuations (peak injected channel z 2.71, max score delta 0.052 over normal).

This video is **never** paired with GIFAS or Preore water quality logs. All spatial and motion metrics remain in uncalibrated pixel space pending intrinsic and stereo camera calibration.

## Data Verification and Manifest

| Field | Value |
| :--- | :--- |
| Source dataset | BoostCompTrack (DOI `10.5281/zenodo.16880877`, CC BY 4.0) |
| Clip file | `20240508_121121_1715170281739114875_Korsneset_Merd07_22228352_B2Ave_cAIge.avi-0000_00h02m40s_00h00m40s_win.avi` |
| Retrieval endpoint | Zenodo REST API content URL (web `?download=1` returned HTTP 429) |
| Size | 78,879,666 bytes (75.23 MB) |
| MD5 (verified) | `65768e42ecd754662f1e3451dfdf44da` |
| SHA256 | `a58dc321076649e8a64dd8e88603208bdc8d71a41c941f29c483225253ada7ce` |
| Resolution | 1224 x 1024 pixels |
| Native FPS and frames | 25.0 fps, 1,000 frames (40.00 s reported; 39.84 s effective through sampled frame 995) |
| Manifest path | [continuous_video_manifest.csv](file:///Volumes/Crucial%20X9/Fishstral/data/continuous_video_manifest.csv) (matches 14 column schema of [manifest.csv](file:///Volumes/Crucial%20X9/Fishstral/data/manifest.csv)) |

## Continuous Tracking and Latency Metrics

The pipeline reuses the validated YOLOv8n and ByteTrack configuration from `results/vision_summary.json` (`imgsz=640`, `track_high_thresh=0.35`, `track_low_thresh=0.10`, `new_track_thresh=0.35`, `match_thresh_high=0.25`, `match_thresh_low=0.15`, `track_buffer=3`, `min_hits=1`, `fuse_score=True`) on Apple Silicon MPS.

| Metric | Value |
| :--- | :--- |
| Sample rate and spacing | 5.0 fps (0.2 s exact frame spacing) |
| Frames processed | 200 consecutive sampled frames |
| Visible detections per frame (conf >= 0.35) | mean 36.06, max 58 |
| Active confirmed tracks per frame | mean 48.63, max 81 |
| Unique confirmed tracks | 824 |
| Unique tentative tracks | 0 (`min_hits=1` confirms tracks on birth) |
| Total tracks created / removed | 824 created, 799 removed |
| Mean continuous track length | 11.80 frames (2.36 s) |
| Max continuous track length | 123 frames (24.60 s) |
| ByteTrack Stage 1 high confidence matches | 6,389 |
| ByteTrack Stage 2 low confidence recoveries | 2,514 (28.24% of Stage 1 plus Stage 2 matches) |

Note why active tracks (mean 48.63) exceed visible high confidence detections (mean 36.06): Stage 2 recovers low confidence detections (`0.10 <= conf < 0.35`) into already confirmed tracks, preserving continuity through temporary blur and partial occlusion.

### Steady State Per Frame Latency (MPS, 1 warmup frame excluded)

| Stage | Mean (ms) | Std (ms) | Median (ms) | P95 (ms) |
| :--- | :--- | :--- | :--- | :--- |
| YOLOv8n detection (`detect_ms`) | 129.37 | 108.30 | 89.38 | 313.85 |
| ByteTrack update (`track_ms`) | 3.40 | 2.93 | 2.43 | 9.23 |
| Raceway features and Farneback flow (`features_ms`) | 145.07 | 103.54 | 108.20 | 321.95 |
| Total per frame (`total_ms`) | 277.85 | 192.16 | 203.17 | 632.34 |

End to end throughput averaged **3.60 fps** (near real time for 5.0 fps target sampling; Farneback dense optical flow accounts for 52.2% of runtime and ByteTrack accounts for just 1.2%).

![Continuous 40 second tracking timeline](file:///Volumes/Crucial%20X9/Fishstral/reports/figures/continuous_school_timeline.png)

## Strictly Causal Baseline Anomaly Evaluation

All detector parameters were fit strictly on seconds 0 to 19 (20 seconds) and frozen before scoring untouched seconds 20 to 39 (20 seconds). Seven per second school features were monitored: `active_tracks_mean`, `optical_flow_mean_px`, `optical_flow_p95_px`, `surface_zone_share`, `inlet_crowding_index`, `spatial_entropy`, and `school_dispersion_norm`.

Composite score rule: `anomaly_score = max(mad_max_z / 3.5, isoforest_score / 0.6527)`, triggering when `anomaly_score >= 1.0`. The `IsolationForest` threshold (0.6527) was derived strictly from the baseline score distribution (median 0.4854, max 0.6027).

### Baseline Feature Scales (Fit on Seconds 0 to 19)

| Feature | Baseline Median | Scaled MAD (`* 1.4826`) | Effective Scale |
| :--- | :--- | :--- | :--- |
| `active_tracks_mean` | 59.8000 | 18.2360 | 18.2360 |
| `optical_flow_mean_px` | 13.1140 | 4.2491 | 4.2491 |
| `optical_flow_p95_px` | 45.3010 | 16.7489 | 16.7489 |
| `surface_zone_share` | 0.5112 | 0.0275 | 0.0300 (floor) |
| `inlet_crowding_index` | -0.3861 | 0.0927 | 0.0927 |
| `spatial_entropy` | 0.9291 | 0.0209 | 0.0209 |
| `school_dispersion_norm` | 0.0517 | 0.0061 | 0.0061 |

### Untouched Normal Evaluation (Seconds 20 to 39)

| Metric | Value |
| :--- | :--- |
| In sample baseline fit alerts (seconds 0 to 19) | 1 (second 0 only) |
| False alarm count (seconds 20 to 39) | **11 / 20** |
| False alarm rate | **0.5500 (55.0%)** |
| False alerts per minute (`alerts / (20/60)`) | **33.00 / min** |
| MAD component only (`mad_max_z >= 3.5`) | 11 / 20 (55.0%) |
| `IsolationForest` component only (`>= 0.6527`) | 0 / 20 (0.0%) |
| Flagged seconds | 21, 22, 24, 25, 26, 31, 34, 35, 37, 38, 39 |
| Test `mad_max_z` mean / max | 3.6794 / 5.8044 |
| Test `isoforest_score` mean / max | 0.5629 / 0.6311 |
| Test `anomaly_score` mean / max | 1.1119 / 1.6584 |

Dominant features driving the 11 false alarms: `inlet_crowding_index` (5 seconds), `surface_zone_share` (3 seconds), `school_dispersion_norm` (2 seconds), and `spatial_entropy` (1 second). Inspecting the timeline explains why: a 20 second window captures only a single swimming pass in a real sea cage. Between seconds 20 and 39 the school drifted laterally across the camera field of view (`inlet_crowding_index` swung from -0.39 to +0.15 and back to -0.61) and partially exited the frame (`visible_count_mean` fell from 41.2 at second 20 to 15.4 at second 39, lifting `school_dispersion_norm` from 0.056 to 0.086).

As a post hoc diagnostic ablation on the same clip (not used for primary reporting or threshold tuning), requiring consecutive alert persistence reduces single second jitter: 2 consecutive seconds gives 6 alerts (30.0%, 18.0/min), and 3 consecutive seconds gives 2 alerts (10.0%, 6.0/min). Production deployment will require a longer rolling baseline (several minutes to hours) plus multi second persistence logic to handle normal swimming turns.

## Offline Controlled Fault Injection Sensitivity Check

> **Important disclosure (`is_offline_fault_injection: true`):** All results below come from synthetic perturbations applied offline to independent copies of the untouched normal baseline signal stream (seconds 20 to 39) starting at second 26 (leaving seconds 20 to 25 unperturbed pre injection). They measure detector mathematical sensitivity only and are **NOT** real field hypoxia or stress events.

Because the untouched normal stream itself flagged second 26 due to lateral school drift (`confounded_by_baseline_drift_at_onset: true`), reporting raw composite `detection_delay_s` alone would overstate sensitivity (all four modes show raw delay 0 s). The table below therefore reports **both** raw composite trigger metrics and exact **injected channel attribution** (`injected_channel_delay_s` and `max_score_delta_vs_normal` relative to the clean curve).

| Fault Mode | Raw Detected | Raw Delay (s) | Channel Detected | Channel Delay (s) | Channel Peak z | Pre Inject FA (20 to 25 s) | Post Recall (26 to 39 s) | Peak `mad_max_z` | Peak Score | Max Score Delta vs Normal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sudden_freeze_lethargy` (65% flow drop) | True | 0 (confounded) | **False** | null | 2.7069 | 4 | 0.5000 (7/14) | 5.8044 | 1.6584 | 0.0521 |
| `panic_burst_shock` (+180% flow, +20% entropy) | True | 0 | **True** | **0** | 8.1961 | 4 | 0.8571 (12/14) | 8.1961 | 2.3417 | 1.2362 |
| `surface_crowding_ramp` (+0.35 over 5 s) | True | 0 (confounded) | **True** | **1** | 15.4867 | 4 | 1.0000 (14/14) | 15.4867 | 4.4248 | 3.3334 |
| `inlet_piling_shift` (+0.45 crowding index) | True | 0 | **True** | **0** | 10.6607 | 4 | 1.0000 (14/14) | 10.6607 | 3.0459 | 1.3876 |

![Offline controlled fault injection sensitivity check](file:///Volumes/Crucial%20X9/Fishstral/reports/figures/anomaly_sensitivity.png)

### Key Scientific Takeaways

1. **Non stationary real cage baseline:** A 20 second baseline is too short for a static symmetric MAD threshold of 3.5 across 7 features on unsmoothed 1 second aggregates. Natural school milling triggered 11 false alarms in 20 seconds (33.0/min).
2. **Sharp faults vs subtle lethargy:** Acute surges (`panic_burst_shock`), persistent piling (`inlet_piling_shift`), and gradual vertical crowding (`surface_crowding_ramp`) produce unmistakable spikes well above normal drift (channel peak z from 8.20 to 15.49, score deltas +1.24 to +3.33). By contrast, a 65% optical flow drop (`sudden_freeze_lethargy`) stays inside normal low speed pauses (`4.6 px` vs median `13.11 px`, MAD `4.25 px`), reaching only z 2.71. Detecting lethargy reliably will require a lower one sided sustained rolling mean threshold (for example over 30 to 60 s) rather than a symmetric 1 second MAD rule.
3. **IsolationForest calibration:** With only 20 baseline samples, `IsolationForest` remained conservative (0 false alarms on untouched seconds, peaking at 0.6311 vs threshold 0.6527) and missed most faults alone, confirming it requires substantially more baseline duration to learn tight normal school geometry.
4. **Confounding transparency:** Always pairing synthetic fault injection curves against the unperturbed baseline curve prevents mistaking background false alarms for genuine fault detections.

## Outputs Produced

1. [continuous_anomaly.py](file:///Volumes/Crucial%20X9/Fishstral/src/vision/continuous_anomaly.py): end to end tracking, feature aggregation, causal anomaly detection, offline fault injection, and plotting script (supports `--reanalyze-only` for fast diagnostic regeneration).
2. [continuous_video_manifest.csv](file:///Volumes/Crucial%20X9/Fishstral/data/continuous_video_manifest.csv): 14 column provenance manifest with verified MD5 and SHA256 hashes.
3. [continuous_tracks.csv](file:///Volumes/Crucial%20X9/Fishstral/results/continuous_tracks.csv): 40 rows (seconds 0 to 39) of aggregated school signals, anomaly scores, and baseline alerts.
4. [anomaly_summary.json](file:///Volumes/Crucial%20X9/Fishstral/results/anomaly_summary.json): machine readable tracking metrics, latency percentiles, causal detector parameters, real baseline FA statistics, and explicitly labeled offline fault injection results.
5. [continuous_school_timeline.png](file:///Volumes/Crucial%20X9/Fishstral/reports/figures/continuous_school_timeline.png): 5 panel 40 s continuous tracking and anomaly score timeline.
6. [anomaly_sensitivity.png](file:///Volumes/Crucial%20X9/Fishstral/reports/figures/anomaly_sensitivity.png): untouched normal score vs all 4 offline fault injection curves.
