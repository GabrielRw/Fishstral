# Fishstral Track 2A Experiment 2: Temporal Feeding Classification With TimestralClassifier

## Plain language summary

We tested frozen `Timestral 5M` inside `timestral-ops` to classify feeding intensity from short motion sequences on the same four overhead tank videos. First, our audit caught a serious hidden trap: raw `15` fps sampling created fake perfect `1.0000` scores because duplicated frames from a `25` to `30` fps conversion gave each clip a telltale rhythm. After removing duplicates cleanly to recover true `25` fps motion, `TimestralOps_5M_pure` hit `91.67%` accuracy and `0.9922` cessation AUROC at `2.98x` real time on CPU, though the single tank seven minute session limit, a residual `12.5` Hz ripple, and `1` `Medium` test window mean these remain upper bounds.

## Executive Summary and Honest Verdict

This experiment evaluates frozen `mistralai/Timestral-5M` (HuggingFace SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`, CPU only) wrapped in `timestral_ops.classifier.TimestralClassifier` for multivariate school level feeding intensity classification on the four UFFIA demonstration videos (`None.mp4`, `Weak.mp4`, `Medium.mp4`, `Strong.mp4`), matching the exact `1` s window boundaries, labels, and chronological splits from [feeding_windows.csv](../results/feeding_windows.csv) and [feeding_summary.json](../results/feeding_summary.json) (`12` `excluded_intro`, `61` `train`, `20` `embargo` with exact `5.0` s end to start gap, `24` `test`).

**Critical data hygiene discovery:** evaluating raw `15` fps sequences (`stride 2` native `30` fps frames, `T = 15`) immediately produced a suspicious `1.0000` accuracy, `1.0000` macro F1, and `1.0000` cessation AUROC across all `TimestralOps` variants. Auditing native `30` fps frame differences uncovered **exact period 6 frame duplication** across all four MP4 files (a `25.00` fps source converted to `30.00` fps telecine, where exactly `1 / 6` of frames are near duplicates with `diff_mean <= 0.1154` versus `>= 0.3246` for real motion). Because the duplicate offset `mod 6` differs by clip (`None`: `1`, `Weak`: `3`, `Medium`: `4`, `Strong`: `4`), naive `15` fps windows aligned to `1` s boundaries expose a frozen period `3` phase trough (`t % 3 == 0` for `None`, `1` for `Weak`, `2` for `Medium` and `Strong`). Even with per window instance normalization enabled, `TimestralClassifier` latches onto that encoding phase shortcut. **Those naive `1.0000` scores must not be cited as fish feeding accuracy.**

To obtain an honest, artifact free comparison, we applied label free duplicate frame removal (`diff_mean < 0.15`), which cleanly recovers **exactly `25` unique frames (`24` uniform `40` ms transitions, zero duplicates, zero resampling beat) in every one of the `105` valid windows**. On this clean `dedup_25fps` benchmark (`T = 24`):

* **Versus original `5` fps static baselines:** `TimestralOps_5M_pure` (`combined:linear`) improves 4 class accuracy from `0.7917` to **`0.9167`** (`22 / 24`), macro F1 from `0.7417` to **`0.8662`**, feeding versus cessation AUROC from `0.9375` to **`0.9922`**, and cessation F1 from `0.8000` to **`0.8571`**, while tying strong frenzy AUROC at `1.0000`.
* **Versus fair same rate `25` fps dedup baselines:** `TimestralOps_5M_pure` beats sequence summary `RandomForest` (`RF_seq_stats`) on accuracy (`0.9167` vs `0.8750`), cessation AUROC (`0.9922` vs `0.9453`), cessation F1 (`0.8571` vs `0.8235`), and feeding F1 (`0.9412` vs `0.9032`), **ties** simple `diff_mean` on accuracy (`0.9167`), and **trails** both `diff_mean` (`0.9365`) and `RF_seq_stats` (`0.9059`) on macro F1 solely because one `None` window was predicted as `Medium` (`Medium` has only `n = 1` test window).
* **Residual signal caution:** even after removing the period `6` telecine duplicates, the underlying `25` fps clips retain a small period `2` (`12.5` Hz) even versus odd frame difference ripple whose polarity differs between `None`/`Weak` and `Medium`/`Strong`. Together with the same tank recording session caveat below, all scores here remain strict **same tank upper bounds**.

This track is a strictly standalone overhead camera behavioral benchmark. **These clips are never paired with GIFAS dissolved oxygen or sonar logs or with Preore freshwater trout water logs.**

## Telecine Artifact Audit (25 fps to 30 fps Frame Duplication)

Direct inspection of consecutive native `30.00` fps grayscale frames (`320 x 180`, valid footage starting at frame `90`, `t = 3.0` s) reveals exact period `6` duplication in every clip:

| Clip | Label | Reported frames | Median `diff_mean` by `frame % 6` (`0`..`5`) | Dup offset `mod 6` | Dup fraction | Est true fps | Max dropped dup diff | Min kept real diff | Naive `15` fps trough `t % 3` | Naive `15` fps `lag 3` autocorr | Clean `25` fps `lag 3` autocorr |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none_clip` | None | 1,025 | `[0.4442, 0.0419, 0.4483, 0.4431, 0.4487, 0.4438]` | 1 | 0.1667 | 25.00 | 0.0950 | 0.3246 | 0 | `+0.6668` | `-0.2689` |
| `weak_clip` | Weak | 1,064 | `[0.4707, 0.4529, 0.4619, 0.0397, 0.4680, 0.4589]` | 3 | 0.1667 | 25.00 | 0.0955 | 0.3384 | 1 | `+0.6868` | `-0.3013` |
| `medium_clip` | Medium | 511 | `[0.6682, 0.6652, 0.6890, 0.6669, 0.0476, 0.6663]` | 4 | 0.1667 | 25.00 | 0.0917 | 0.5240 | 2 | `+0.7897` | `-0.3951` |
| `strong_clip` | Strong | 950 | `[1.1038, 1.0886, 1.0938, 1.0847, 0.0402, 1.1001]` | 4 | 0.1667 | 25.00 | 0.1154 | 0.8341 | 2 | `+0.8992` | `-0.4584` |

Notice the wide physical separation (`2.8x` gap) between duplicate frames (`<= 0.1154`) and real motion frames (`>= 0.3246`). Deduplicating at fixed threshold `0.15` recovers exactly `25` unique frames in every single one of the `105` valid windows (`31` `None`, `32` `Weak`, `14` `Medium`, `28` `Strong`), yielding `T = 24` uniform `40` ms transitions with zero duplicates and zero resampling beat.

Secondary residual note: on the deduplicated `25` fps sequences, lag `1` autocorrelation remains slightly negative and lag `2` slightly positive (`None`: `lag 1 = -0.1250`, `lag 2 = +0.2138`; `Weak`: `-0.1988`, `+0.2303`; `Medium`: `-0.3200`, `+0.3516`; `Strong`: `-0.3602`, `+0.3940`). Spot checking `t = 3.0` s confirms a small `12.5` Hz even versus odd step difference ripple (`None`: `0.471` vs `0.520`; `Weak`: `0.471` vs `0.553`; `Medium`: `0.847` vs `0.697`; `Strong`: `1.190` vs `1.084`) while mean frame luminance stays constant (`115` to `116`). That ripple is consistent with camera encoding or lighting flicker and could still carry clip correlated signal when evaluating within the same four videos.

## Exact Splits, Channels, and Timestral Configuration

All evaluations match [feeding_windows.csv](../results/feeding_windows.csv) identically (`zero_overlap_verified = true`, `min_gap_end_to_start_s = 5.0` s for every clip):

* **Totals:** `117` raw `1` s windows (`12` `excluded_intro`, `61` `train`, `20` `embargo`, `24` `test`).
* **Test support:** `None`: `8`, `Weak`: `8`, `Medium`: `1`, `Strong`: `7`.
* **Six school level channels (`320 x 180` grayscale, zero individual fish tracking):** `flow_mean`, `flow_p95`, `diff_mean`, `diff_p95`, `top_third_motion_share`, and `splash_energy` (absolute delta of per frame Laplacian variance between adjacent frames).
* **Model geometry (`mistralai/Timestral-5M`, SHA `bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f`):** `patch_size = 32`, `d_model = 192`, `num_layers = 8`, `encoding_mode = "dual_causal"`, `head = "auto"`, `seed = 42`, `device = "cpu"`.
* **Handling sequence lengths `T = 24` and `T = 15`:** because `patch_size = 32` exceeds both `T = 24` and `T = 15`, `TimestralClassifier`'s default `min_series_len = 128` linearly upsamples each window to length `128` before dense shifted patching with `shifts = (0, 8, 16, 24)` (`17` dense tokens per variate), while `RawMultiScaleConvExtractor` in `hybrid` mode runs directly on the raw unupsampled window. We also include explicit `no_upsample` ablations (`min_series_len = 24`, `shifts = (0, 4, 8, 12)`, `3` dense tokens) confirming every variant runs cleanly with zero errors.
* **Normalization detail:** in `dual_causal` mode (`global_norm = False`), `TimestralEncoder` performs per window per channel instance normalization, removing absolute inter class amplitude shifts (such as `diff_mean` level) while preserving within window temporal shape.

## Before Versus After Results on Untouched Chronological Test Windows (`n = 24`)

### Primary Clean Comparison: Original `5` fps Baselines vs Artifact Free `25` fps Dedup (`T = 24`)

| Suite | Model | `T` | `shifts` | 4 class Acc | Macro F1 | Cessation AUROC | Cessation F1 | Feeding F1 | Frenzy AUROC | Frenzy F1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5` fps static | `flow_mean_baseline` | 1 | none | 0.4167 | 0.3702 | 0.9219 | 0.7619 | 0.8148 | 1.0000 | 0.9231 |
| `5` fps static | `diff_mean_baseline` | 1 | none | 0.7917 | 0.7078 | 1.0000 | 0.9412 | 0.9677 | 1.0000 | 1.0000 |
| `5` fps static | `LogisticRegression` | 1 | none | 0.5417 | 0.5238 | 0.8750 | 0.4286 | 0.7647 | 1.0000 | 1.0000 |
| `5` fps static | `RandomForest` | 1 | none | 0.7917 | 0.7417 | 0.9375 | 0.8000 | 0.9091 | 1.0000 | 1.0000 |
| `25` fps dedup | `diff_mean_baseline` | 24 | none | **0.9167** | **0.9365** | **1.0000** | 0.6957 | 0.7200 | **1.0000** | **1.0000** |
| `25` fps dedup | `RF_seq_stats` (30 stats) | 24 | none | 0.8750 | 0.9059 | 0.9453 | 0.8235 | 0.9032 | **1.0000** | **1.0000** |
| `25` fps dedup | `TimestralOps_5M_pure` | 24 to 128 | `(0,8,16,24)` | **0.9167** | 0.8662 | 0.9922 | **0.8571** | **0.9412** | **1.0000** | **1.0000** |
| `25` fps dedup | `TimestralOps_5M_hybrid` | 24 to 128 | `(0,8,16,24)` | 0.8750 | 0.6829 | 0.9922 | **0.8571** | **0.9412** | **1.0000** | **1.0000** |
| `25` fps dedup | `TimestralOps_5M_pure_noup` | 24 | `(0,4,8,12)` | **0.9167** | 0.7020 | **1.0000** | **0.8571** | **0.9412** | **1.0000** | **1.0000** |
| `25` fps dedup | `TimestralOps_5M_hybrid_noup` | 24 | `(0,4,8,12)` | **0.9167** | 0.7020 | **1.0000** | **0.8571** | **0.9412** | **1.0000** | **1.0000** |

### Secondary Shortcut Audit: Raw Naive `15` fps (`T = 15`, Frozen Period `3` Telecine Phase)

| Suite | Model | `T` | `shifts` | 4 class Acc | Macro F1 | Cessation AUROC | Cessation F1 | Feeding F1 | Frenzy AUROC | Frenzy F1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15` fps raw* | `diff_mean_baseline` | 15 | none | 0.8750 | 0.9059 | 0.9844 | 0.6667 | 0.6667 | 1.0000 | 1.0000 |
| `15` fps raw* | `RF_seq_stats` (30 stats) | 15 | none | 0.9583 | 0.9686 | 0.9609 | 0.9333 | 0.9697 | 1.0000 | 1.0000 |
| `15` fps raw* | `TimestralOps_5M_pure`* | 15 to 128 | `(0,8,16,24)` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `15` fps raw* | `TimestralOps_5M_hybrid`* | 15 to 128 | `(0,8,16,24)` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

*Compromised by the clip specific period `3` telecine phase artifact documented above; included strictly as a diagnostic audit.*

### Exact Clean `25` fps Dedup Confusion Matrices (`None`, `Weak`, `Medium`, `Strong`)

* `diff_mean_baseline`: `[[6, 2, 0, 0], [0, 8, 0, 0], [0, 0, 1, 0], [0, 0, 0, 7]]` (`None` F1 `0.8571`, `Weak` F1 `0.8889`, `Medium` F1 `1.0000`, `Strong` F1 `1.0000`)
* `RF_seq_stats`: `[[7, 1, 0, 0], [2, 6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 7]]` (`None` F1 `0.8235`, `Weak` F1 `0.8000`, `Medium` F1 `1.0000`, `Strong` F1 `1.0000`)
* `TimestralOps_5M_pure`: `[[6, 1, 1, 0], [0, 8, 0, 0], [0, 0, 1, 0], [0, 0, 0, 7]]` (`None` F1 `0.8571`, `Weak` F1 `0.9412`, `Medium` F1 `0.6667`, `Strong` F1 `1.0000`)
* `TimestralOps_5M_hybrid`: `[[6, 1, 1, 0], [0, 8, 0, 0], [0, 0, 0, 1], [0, 0, 0, 7]]` (`None` F1 `0.8571`, `Weak` F1 `0.9412`, `Medium` F1 `0.0000`, `Strong` F1 `0.9333`)

![Comparison of original 5 fps baselines, clean deduplicated 25 fps models, and raw 15 fps telecine phase shortcut audit alongside the best clean TimestralOps confusion matrix](figures/feeding_timestral_comparison.png)

## Internal Leave One Out Selection Reported by TimestralClassifier

On the `61` chronological train windows (zero peeking at embargo or test), `TimestralClassifier` consistently favored linear LOO Ridge (`alpha = 0.001`) on concatenated mid and final layer `dual_causal` embeddings over cosine/RBF kernel heads:

| Suite | Variant | `selected_mode` | `last:linear` LOO (acc / MSE) | `combined:linear` LOO (acc / MSE) | `combined:kernel` LOO (acc / MSE) | `hybrid_combined:linear` LOO (acc / MSE) |
| --- | --- | --- | --- | --- | --- | --- |
| `25` fps dedup | `TimestralOps_5M_pure` | `combined:linear` | `1.0000 / 0.000302` | `1.0000 / 0.000148` | `0.8197 / 0.090447` | n/a |
| `25` fps dedup | `TimestralOps_5M_hybrid` | `hybrid_combined:linear` | `1.0000 / 0.000302` | `1.0000 / 0.000148` | `0.8197 / 0.090447` | `1.0000 / 0.000076` |
| `15` fps raw* | `TimestralOps_5M_pure`* | `combined:linear` | `1.0000 / 0.000126` | `1.0000 / 0.000066` | `0.9508 / 0.030176` | n/a |
| `15` fps raw* | `TimestralOps_5M_hybrid`* | `hybrid_combined:linear` | `1.0000 / 0.000126` | `1.0000 / 0.000066` | `0.9508 / 0.030176` | `1.0000 / 0.000038` |

Notice how `combined:kernel` LOO accuracy drops sharply from `0.9508` (on raw `15` fps with the telecine phase shortcut) down to `0.8197` (on clean deduplicated `25` fps), providing an independent internal confirmation that removing frame duplication genuinely eliminated a massive shortcut. Also notice `hybrid` lowers train LOO MSE (`0.000076` vs `0.000148`) yet performs worse on test macro F1 (`0.6829` vs `0.8662`), consistent with slight overfitting across `61` train windows in very high dimensional linear space.

## CPU Latency

Measured on CPU without GPU acceleration (`320 x 180` working resolution):

| Pipeline / Model | Extraction ms/window | Fit ms total | Predict ms/window | Total ms/window (extract plus predict) | Real time factor vs `1` s window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original `5` fps `RandomForest` | 148.76 | 287.16 | 0.51 | 149.27 | `6.70x` |
| Clean `25` fps dedup `RF_seq_stats` | 306.06 | 144.40 | 0.34 | 306.40 | `3.26x` |
| Clean `25` fps dedup `TimestralOps_5M_pure` | 306.06 | 2,380.44 | 29.47 | 335.53 | `2.98x` |
| Clean `25` fps dedup `TimestralOps_5M_hybrid` | 306.06 | 3,060.01 | 27.10 | 333.16 | `3.00x` |
| Clean `25` fps dedup `TimestralOps_5M_pure_noup` | 306.06 | 1,143.00 | 15.30 | 321.36 | `3.11x` |

Even on CPU alone, `TimestralOps_5M_pure` runs end to end (decode, deduplicate, optical flow, Laplacian, and `Timestral-5M` dual causal encoding) in `335.53` ms per `1` s window (**`2.98x` real time**), with classifier inference accounting for only `29.47` ms per window.

## Limitations and Scientific Caveats

1. **Same tank June 24, 2022 seven minute upper bound:** all four demo clips originate from the same circular tank on June 24, 2022 within seven minutes (`Strong` `14:38`, `Medium` `14:40`, `Weak` `14:42`, `None` `14:45`). Single clip chronological splits test same tank temporal generalization only and represent a strict upper bound on real world performance.
2. **Telecine shortcut warning:** naive `15` fps sampling without deduplication triggers a frozen period `3` duplicate phase unique to `None` and `Weak`, inflating `TimestralOps` to a spurious `1.0000`. Always audit native frame difference periodicity on public aquaculture videos before running temporal models.
3. **Residual `12.5` Hz ripple:** even after deduplicating to `25` unique frames per second, an odd/even step difference ripple remains in the MP4 streams with opposite polarity between `None`/`Weak` and `Medium`/`Strong`.
4. **Tiny `Medium` test support:** `Medium.mp4` yields only `1` chronological test window after automatic `3` s intro filtering and the `5` s embargo, so a single misclassification shifts macro F1 dramatically (`0.9365` vs `0.8662` vs `0.7020`).
5. **Cross farm validation required:** multi session, cross tank, cross lighting, cross stocking density, and cross farm validation (such as full AV FFIA on Zenodo `11059975`) is mandatory before field deployment.
6. **Strict non pairing with sensor logs:** these standalone overhead tank camera videos are never paired with GIFAS marine oxygen/sonar logs or Preore freshwater trout water logs.
7. **License note:** `FishMaster93/UFFIA_demopage` omits an explicit SPDX license file; verify reuse terms before external redistribution.

## Reproduced Artifacts

* [feeding_timestral.py](../src/vision/feeding_timestral.py)
* [feeding_timestral_summary.json](../results/feeding_timestral_summary.json)
* [feeding_timestral_comparison.png](figures/feeding_timestral_comparison.png)
* [feeding_timestral.md](feeding_timestral.md)
