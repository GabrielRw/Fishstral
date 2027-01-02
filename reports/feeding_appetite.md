# Fishstral Track 2A: School Level Fish Feeding Appetite and Cessation Detection

## Plain language summary

We tested whether lightweight camera motion features running fast on CPU (`6.72x` real time) can tell four levels of fish feeding intensity apart without tracking individual fish. After automatically removing 3 second black title cards and fade blurs, `RandomForest` reached `79.17%` four class accuracy and `0.9375` AUROC for separating active feeding from stopping on untouched chronological test windows. The honest catch is that all four demonstration clips show the same fixed indoor tank within seven minutes on June 24, 2022, and `Medium` leaves only `1` test window, so real cross tank validation is still required.

## Scope and Provenance

This report benchmarks lightweight CPU school level motion and surface disturbance features for four class fish feeding intensity classification, feeding versus cessation detection, and strong frenzy detection on the four labeled FFIA demonstration videos published in `FishMaster93/UFFIA_demopage` (commit `ad46770b995b7fa8cb151f5af7dbb8856180b810`, retrieved `2026-12-31T09:43:23Z`).

The demonstration repository accompanies Cui et al., *Multimodal Fish Feeding Intensity Assessment in Aquaculture* (`https://arxiv.org/pdf/2309.05058`, code `https://github.com/FishMaster93/U-FFIA`, full AV FFIA dataset `https://zenodo.org/records/11059975`, ethics approval cited in `index.html`: Welfare and Ethical Committee of China Agricultural University, Ref: `AW30901202-5-1`). All four videos, `README.md`, and `index.html` are recorded with exact source URLs, sizes, MD5 hashes, SHA256 hashes, and license notes in [feeding_manifest.csv](../data/feeding_manifest.csv) matching the 14 column schema of `data/manifest.csv`.

This track is a strictly standalone camera behavioral benchmark. **These clips are never paired with GIFAS dissolved oxygen or sonar logs or with Preore freshwater trout water logs.**

| Video file | Label | Size (bytes) | Resolution | FPS | Decoded / reported frames | Duration (s) | MD5 | SHA256 prefix |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `None.mp4` | None | 42,630,237 | 1920 x 1080 | 30.0 | 1,025 / 1,025 | 34.17 | `8c39e820c68f6d03c4a0f479427318cd` | `1999e04705a7d162` |
| `Weak.mp4` | Weak | 44,917,146 | 1920 x 1080 | 30.0 | 1,064 / 1,064 | 35.47 | `5a64f63d526741562493517c9277510d` | `d034775ce4df494e` |
| `Medium.mp4` | Medium | 22,084,470 | 1920 x 1080 | 30.0 | 511 / 511 | 17.03 | `ebbf2515603ff116f62529805b21729f` | `9e0ca5419b337109` |
| `Strong.mp4` | Strong | 39,989,323 | 1920 x 1080 | 30.0 | 950 / 950 | 31.67 | `06166797d0fa3aa3b9a49d121560c1e6` | `ce92f9393b7bc194` |

Note on camera viewpoint and license: visual inspection of the actual frames shows a **fixed overhead camera** viewing one circular aquaculture tank (not a submerged lens). On screen timestamps confirm all four demonstration clips come from the same tank on June 24, 2022 within a seven minute span (`Strong` `14:38`, `Medium` `14:40`, `Weak` `14:42`, `None` `14:45`). Repository `FishMaster93/UFFIA_demopage` has no explicit SPDX license file, so reuse terms must be verified before external redistribution.

## Data Hygiene: Automatic Intro Title Card Filtering

Visual inspection of the raw extracted timelines immediately uncovered a black title card and Gaussian blur fade in transition at the beginning of every FFIA demonstration MP4 lasting roughly `2.1` s to `2.8` s (no outro cards were present). Leaving those transitions in place caused Laplacian energy variance spikes exceeding `94,000,000` (versus roughly `1,000` to `4,000` on real tank footage), which badly distorted `StandardScaler` normalization inside `LogisticRegression` (raw untrimmed accuracy `0.3929`, cessation AUROC `0.6491`).

To remove non footage frames cleanly without touching labels or hardcoding timestamps, [feeding_benchmark.py](../src/vision/feeding_benchmark.py) applies a label free physical gate on every 1 s window:

* Minimum sampled frame mean grayscale luminance `>= 60.0`.
* Minimum sampled frame Laplacian energy `>= 50%` of the clip median among bright frames (catching residual blur fade frames such as `None.mp4` at `2.0` s to `2.1` s).

This gate marks exactly 3 leading seconds (`0.0` to `3.0` s, 12 total windows) as `excluded_intro` in [feeding_windows.csv](../results/feeding_windows.csv), retaining all 117 raw 1 s windows in the CSV for full auditability and leaving 105 clean tank footage windows for chronological splitting.

## Chronological Split With 5 Second Embargo

Inside each clip, clean tank footage windows are partitioned strictly in time with a dropped 5 second embargo buffer separating training from testing. Assertions verify zero overlap and an exact `5.0` s end to start gap (`6.0` s start to start gap) between the last training window and the first test window for every clip.

| Clip | Label | Raw 1 s | Excluded intro | Clean 1 s | Train range (s) | Train n | Embargo range (s) | Embargo n | Test range (s) | Test n | End to start gap (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: |
| `none_clip` | None | 34 | 3 | 31 | 3 to 21 | 18 | 21 to 26 | 5 | 26 to 34 | 8 | 5.0 |
| `weak_clip` | Weak | 35 | 3 | 32 | 3 to 22 | 19 | 22 to 27 | 5 | 27 to 35 | 8 | 5.0 |
| `medium_clip` | Medium | 17 | 3 | 14 | 3 to 11 | 8 | 11 to 16 | 5 | 16 to 17 | 1 | 5.0 |
| `strong_clip` | Strong | 31 | 3 | 28 | 3 to 19 | 16 | 19 to 24 | 5 | 24 to 31 | 7 | 5.0 |
| **Total** | **All** | **117** | **12** | **105** | **Per clip** | **61** | **Dropped** | **20** | **Tail** | **24** | **5.0** |

Because `Medium.mp4` lasts only `17.03` s (`14` clean seconds after intro removal), reserving 60% for training (`8` s) and dropping a `5` s embargo leaves only **1 chronological test window** for `Medium`. Per class `Medium` precision, recall, and macro F1 therefore carry high variance.

## Lightweight School Level Features and CPU Latency

No individual fish detector or tracker is required. Each non overlapping 1 second window samples 5 frames cleanly at `5` fps (offsets `0.0`, `0.2`, `0.4`, `0.6`, `0.8` s), resizes working frames to `320 x 180` pixels with `INTER_AREA`, converts to grayscale, and extracts 10 school level features:

* `flow_mean`, `flow_std`, `flow_p95`: Farneback dense optical flow magnitude statistics across the 4 consecutive sampled frame pairs.
* `flow_burst_frac`: fraction of flow pixels exceeding the **90th percentile derived strictly from train split pixels** (`1.3672` px per frame step; embargo and test pixels never touched).
* `diff_mean`, `diff_p95`: absolute grayscale pixel difference mean and 95th percentile across the 4 pairs.
* `top_third_motion_share`: share of total flow magnitude energy located in the top third of the frame.
* `grid_motion_entropy`: normalized `3 x 3` spatial Shannon entropy of flow magnitude in `[0, 1]` (lower values indicate concentrated fish aggregation).
* `splash_energy`: mean positive delta of high frequency Laplacian energy across consecutive sampled frames in the window.
* `splash_energy_var`: variance of per frame Laplacian energy across the 5 sampled frames in the window.

Measured CPU latency across all 117 raw windows (585 sampled frames, executed concurrently with other local CPU tasks):

| Stage | Total (s) | Latency (ms per window) | Latency (ms per frame) |
| --- | ---: | ---: | ---: |
| Video decode and resize (`1920 x 1080` to `320 x 180`) | 11.49 | 98.17 | 19.63 |
| Dense optical flow, frame diff, entropy, Laplacian | 5.92 | 50.59 | 10.12 |
| **End to end extraction** | **17.41** | **148.76** | **29.75** |

At `148.76` ms per 1 s window, extraction runs at **6.72x real time** on CPU alone (classifier inference adds `0.02` ms per window for `LogisticRegression` and `0.51` ms per window for `RandomForestClassifier`).

![1 s optical flow and splash energy timelines across all four UFFIA clips with intro, train, embargo, and test bands](figures/feeding_activity_timeline.png)

## Benchmark Results on Untouched Chronological Test Windows

All models and threshold baselines were fit strictly on the `61` train windows with deterministic seed `42` and evaluated once on the `24` untouched chronological test windows (`None`: `8`, `Weak`: `8`, `Medium`: `1`, `Strong`: `7`).

| Model | 4 class Acc | Macro F1 | None F1 | Weak F1 | Medium F1 (n=1) | Strong F1 | Feed vs Cess AUROC | Cessation (None) F1 | Feeding F1 | Strong vs Red AUROC | Strong F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flow_mean` threshold baseline | 0.4167 | 0.3702 | 0.3077 | 0.2500 | 0.0000 | 0.9231 | 0.9219 | 0.7619 | 0.8148 | 1.0000 | 0.9231 |
| `diff_mean` threshold baseline | 0.7917 | 0.7078 | 1.0000 | 0.5455 | 0.2857 | 1.0000 | 1.0000 | 0.9412 | 0.9677 | 1.0000 | 1.0000 |
| `LogisticRegression` (scaled, balanced) | 0.5417 | 0.5238 | 0.4286 | 0.2667 | 0.4000 | 1.0000 | 0.8750 | 0.4286 | 0.7647 | 1.0000 | 1.0000 |
| `RandomForestClassifier` (200 trees, depth 6) | **0.7917** | **0.7417** | 0.8000 | 0.6667 | 0.5000 | 1.0000 | **0.9375** | 0.8000 | 0.9091 | **1.0000** | 1.0000 |

Key takeaways:

* **Random Forest leads multi feature classification** with `0.7917` accuracy (`19 / 24`), `0.7417` macro F1, `0.9375` feeding versus cessation AUROC (`0.8000` cessation F1, `0.9091` feeding F1), and `1.0000` strong frenzy versus reduced appetite AUROC (`1.0000` strong F1).
* **Simple `diff_mean` separates `None`, `Weak`, `Medium`, and `Strong` monotonically on this single tank clip** (train medians: `1.32`, `1.49`, `1.87`, `2.88`), reaching `0.7917` accuracy, `1.0000` feeding versus cessation AUROC, and `1.0000` strong frenzy AUROC. That remarkably clean separation reflects controlled constant lighting and a fixed camera mount on the same tank, and must **not** be expected to survive lighting flicker, turbidity shifts, or surface waves across farms.
* **Optical flow alone (`flow_mean`) conflates `None` and `Weak`** (train medians `0.372` versus `0.356` px per step), because background drift and sparse fish cruising overlap at low appetite. Combining `diff_mean`, `diff_p95`, and spatial aggregation (`grid_motion_entropy`) resolves much of that ambiguity.
* **Linear `LogisticRegression` struggles on the `None` versus `Weak` boundary** (`0.5417` accuracy, `0.4286` cessation F1) relative to `RandomForestClassifier`, consistent with nonlinear interactions between frame differencing magnitude and spatial clustering entropy across only `61` training windows.
* **Exact confusion matrices** (`None`, `Weak`, `Medium`, `Strong` rows by predicted columns):
  * `RandomForestClassifier`: `[[6, 2, 0, 0], [1, 5, 2, 0], [0, 0, 1, 0], [0, 0, 0, 7]]`
  * `LogisticRegression`: `[[3, 5, 0, 0], [3, 2, 3, 0], [0, 0, 1, 0], [0, 0, 0, 7]]`

![Confusion matrices for Logistic Regression and Random Forest plus binary operational task AUROC and F1 comparison](figures/feeding_confusion.png)

## Feature Importance (Train Split Only)

Feature rankings were computed strictly on the `61` train windows (never peeking at test labels) using Random Forest Gini importance, train permutation importance (`30` repeats, macro F1), and standardized Logistic Regression mean absolute coefficients:

| Rank (RF Gini) | Feature | RF Gini | RF train perm mean | LR mean abs std coef | LR train perm mean |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `diff_p95` | 0.2298 | 0.0354 | 1.0896 | 0.3264 |
| 2 | `diff_mean` | 0.2255 | 0.0633 | 0.8793 | 0.2464 |
| 3 | `grid_motion_entropy` | 0.1374 | **0.0748** | 0.7065 | 0.1822 |
| 4 | `flow_p95` | 0.0878 | 0.0000 | 0.4130 | 0.0855 |
| 5 | `flow_std` | 0.0864 | 0.0000 | 0.3325 | 0.0681 |
| 6 | `flow_mean` | 0.0724 | 0.0023 | 0.4139 | 0.0873 |
| 7 | `flow_burst_frac` | 0.0683 | 0.0000 | 0.3262 | 0.0293 |
| 8 | `top_third_motion_share` | 0.0615 | 0.0000 | 0.4184 | 0.0595 |
| 9 | `splash_energy_var` | 0.0166 | 0.0000 | 0.1719 | 0.0261 |
| 10 | `splash_energy` | 0.0143 | 0.0000 | 0.0631 | 0.0153 |

Every importance criterion agrees on the **same top three features**: `diff_p95`, `diff_mean`, and `grid_motion_entropy`. Physically, `grid_motion_entropy` drops as feeding intensifies (from `~0.91` during `Weak` and `None` down to `~0.74` during `Strong`) because hungry fish concentrate tightly beneath the feeder zone, confirming the qualitative aggregation pattern described on the UFFIA demonstration page.

## Scientific Honesty and Deployment Caveats

1. **Same tank temporal upper bound**: single clip chronological splits measure same tank temporal generalization within one continuous video per class. They represent an **upper bound**, not expected field accuracy.
2. **Same recording session across all four clips**: on screen camera overlays show `Strong` (`14:38`), `Medium` (`14:40`), `Weak` (`14:42`), and `None` (`14:45`) were recorded on June 24, 2022 in the exact same circular tank. Background texture, lighting, water clarity, and camera placement can correlate with class identity.
3. **Very small `Medium` test support**: after automatic `3` s intro filtering and the `5` s embargo, `Medium.mp4` contributes only `1` chronological test window.
4. **No cross farm validation yet**: before deploying appetite based feed stop controllers in production tanks or sea cages, models must be trained and evaluated on multi session, cross tank, cross lighting, cross stocking density, and cross farm datasets such as full AV FFIA (`https://zenodo.org/records/11059975`).
5. **High sensitivity of pixel difference baselines to non fish disturbances**: while `diff_mean` performed remarkably well under fixed indoor lighting, glare, rain ripples, shadows, and suspended sediment can easily corrupt pixel differencing in outdoor cages. Multi feature models combining spatial entropy, flow statistics, and optional hydrophone audio fusion (as demonstrated in U FFIA) are strongly preferred for field robustness.
6. **Strict non pairing with sensor logs**: these standalone behavioral clips are never merged with GIFAS marine oxygen or Preore trout water logs.
7. **Unverified demo page license**: `FishMaster93/UFFIA_demopage` omits an explicit SPDX license file; confirm reuse permissions before redistributing video frames or derivatives.

## Reproduced Artifacts

* [acquire_feeding.py](../src/vision/acquire_feeding.py)
* [feeding_benchmark.py](../src/vision/feeding_benchmark.py)
* [feeding_manifest.csv](../data/feeding_manifest.csv)
* [feeding_windows.csv](../results/feeding_windows.csv) (`117` total rows: `12` `excluded_intro`, `61` `train`, `20` `embargo`, `24` `test`)
* [feeding_summary.json](../results/feeding_summary.json)
* [feeding_confusion.png](figures/feeding_confusion.png)
* [feeding_activity_timeline.png](figures/feeding_activity_timeline.png)
