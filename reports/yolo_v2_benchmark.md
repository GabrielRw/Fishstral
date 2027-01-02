# Fishstral Track 2: YOLOv8n v2 Multi Source Upgrade

## Plain language summary

We expanded our salmon detector training set from one camera (`25` frames) to six public sources (`290` frames, `5,160` boxes) with zero leakage into the untouched test camera (`TS_train`). On that separate camera, recall jumped from `41.97%` to `61.86%`, F1 rose from `0.5085` to `0.5797`, and counting error dropped by `45.6%` (`29.62` to `16.12` fish per frame). The honest trade off is that precision fell from `64.48%` to `54.55%` and the detector flipped from undercounting by `29.6` fish to overcounting by `11.4` fish per frame, while `IDF1` remains unavailable without persistent track labels.

## Summary

`v2` fine tunes `yolov8n.pt` on 290 annotated salmon frames from six sources (5,160 boxes, of which 4,150 come from sources beyond `CS_train`). It is evaluated on `TS_train` (`Korsneset_Merd07_20240502`, camera `22228352`, 8 dense frames, 679 ground truth boxes), which never entered training, dataset splitting, or confidence threshold tuning.

On that untouched cross camera session, `v2` versus `v1` (single camera, 25 frames):

| Metric (IoU 0.50 unless noted) | `v1` | `v2` | Change |
| --- | ---: | ---: | ---: |
| Recall | 0.4197 | 0.6186 | +0.1989 |
| Precision | 0.6448 | 0.5455 | -0.0993 |
| F1 | 0.5085 | 0.5797 | +0.0712 |
| Recall at IoU 0.25 | 0.5184 | 0.7305 | +0.2121 |
| Count MAE (fish per frame) | 29.62 | 16.12 | -13.50 |
| Count bias (fish per frame) | -29.62 | +11.38 | sign flipped |

Recall and count MAE improved clearly, F1 improved modestly, and precision fell. `v1` undercounted by about 30 fish per frame, whereas `v2` now overcounts by about 11. The trade is real and should not be read as a pure win.

## Sources and Provenance

| Source | Licence | Archive or DOI | Raw frames | Kept frames | Kept boxes | Label format | Resolution |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `CS_train` (already held by `v1`) | CC BY 4.0 | Zenodo 16880877 | 31 | 31 | 1,010 | LabelMe JSON | 4242 x 4242 |
| `CS_val.zip` | CC BY 4.0 | Zenodo 16880877 | 6 | 6 | 871 | LabelMe JSON | 4242 x 4242 |
| `TBW_train_1.zip` | CC BY 4.0 | Zenodo 16880877 | 12 | 12 | 558 | LabelMe JSON | 2448 x 2048 |
| `TBW_train_2.zip` | CC BY 4.0 | Zenodo 16880877 | 12 | 12 | 376 | LabelMe JSON | 2448 x 2048 |
| `TBW_train_3.zip` | CC BY 4.0 | Zenodo 16880877 | 22 | 22 | 595 | LabelMe JSON | 2448 x 2048 |
| Healthy and Loser Salmon | CC BY 4.0 | Mendeley `10.17632/rvrt4zs969.1` | 207 | 207 | 1,750 | YOLO txt | 1920 x 1080 |
| **Total** | | | **290** | **290** | **5,160** | | |

Extra boxes beyond `CS_train`: 4,150 (`871 + 558 + 376 + 595 + 1,750`).

* Zenodo archives were fetched through the REST content endpoint (`/api/records/16880877/files/<key>/content`). All four MD5 checksums matched the record (`b67cbb79...`, `5960b62a...`, `bc79352c...`, `47117ead...`) and SHA256 hashes are stored in `data/vision_expanded_manifest.csv`.
* Mendeley delivered all 207 `.jpg` images and 207 matching `.txt` labels (plus `data.yaml` and `ReadMe.txt`). The duplicate `.png` and `.json` copies (414 files) were skipped. Every file's SHA256 matched the Mendeley API value.
* The Mendeley original classes were `healthy` (1,319 boxes) and `loser` (431 boxes). Both were consolidated into single class `0` (`salmon`). All 1,750 boxes passed normalized `[0, 1]` xywh validation. Zero invalid boxes were skipped in any source.
* Provenance: 524 rows with the exact 14 column schema of `data/manifest.csv`, every `local_path` verified to exist under `data/raw/`.
* `CS_val` frames (`GH030031`) come from the same GoPro rig as `CS_train` (`GH010031`) but a different video, so `v2` still has no second camera view of the `TS_train` scene type. The `TBW` frames are from cage 15 in March 2023, and the Mendeley frames are a separate salmon dataset.

## Zero `TS_train` Leakage Audit

1. SHA256 hashes were computed for all 8 `TS_train` frames.
2. Every candidate image (filename, full path, and SHA256) across all six sources was checked against those hashes and against the `TS_train` session tokens (`korsneset`, `merd07`, `22228352`, `20240502_084036`, `1714639236339055959`, `b2add_caige`).
3. A second check used image SHA256 to drop duplicate frames across sources.
4. After the dataset was built, all 290 written train and val images were re hashed and re checked again before training began.

| Check | Result |
| --- | ---: |
| `TS_train` frames fingerprinted | 8 |
| Candidate frames excluded for SHA256 match | 0 |
| Candidate frames excluded for session or prefix match | 0 |
| Candidate frames excluded as cross source duplicates | 0 |
| Unreadable or unlabeled frames | 0 |
| Final train and val images matching `TS_train` | 0 of 290 |

The zero exclusion counts are a genuine result, not a skipped step: the five Zenodo sessions use different camera, cage, and date prefixes (`GH010031`, `GH030031`, `cage15` on 20230309 and 20230311), and the Mendeley frames are named `image_NNN`. Exclusion rules are live in code and would have fired on any match. Note that the filename check can only catch prefix reuse, so a different crop of the same scene under a new name would be caught only by visual review, not by this audit.

## Dataset Split

`CS_train` keeps the `v1` split (first 25 frames for train, last 6 for internal val) so the 6 frame `CS` validation is apples to apples. Every other source is split by session tail: the last 15 percent of each session (at least one frame) goes to val.

| Source | Train frames | Val frames |
| --- | ---: | ---: |
| `CS_train` | 25 | 6 |
| `CS_val` | 5 | 1 |
| `TBW_train_1` | 10 | 2 |
| `TBW_train_2` | 10 | 2 |
| `TBW_train_3` | 19 | 3 |
| Healthy and Loser Salmon | 176 | 31 |
| **Total** | **245 (4,337 boxes)** | **45 (823 boxes)** |

## Training

`yolov8n.pt`, Apple M4 MPS, `amp=False`, `imgsz=640`, `batch=8`, `epochs=45` (all 45 ran, early stop not triggered with `patience=15`), `AdamW`, `lr0=0.001`, `lrf=0.05`, `seed=42`, `mosaic=0.8`, `close_mosaic=10`, `fliplr=0.5`, `degrees=10`, `scale=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.3`, `deterministic=False` (MPS lacks a deterministic kernel). Training took 877.3 seconds. Weights: `data/raw/vision/yolo_v2_dataset/runs/salmon_yolov8n_v2/weights/best.pt` (gitignored).

Ultralytics metrics on the 45 image multi source internal val: `mAP50=0.8439`, `mAP50_95=0.5550`, precision `0.8660`, recall `0.7473`. These are not comparable with the `v1` `CS` only numbers (`mAP50_95=0.4544` on 6 frames) because the validation sets differ.

## Confidence Threshold Tuning (Internal Val Only)

The ByteTrack high threshold was swept from 0.10 to 0.70 on the 45 internal val images (`TS_train` never used). Selection rule: best F1 at IoU 0.50, ties broken by lower count MAE. The sweep tied at `conf=0.35` and `conf=0.40` (F1 0.8025); `0.35` won on lower MAE (4.13). Selected: `track_high_thresh=0.35`, `track_low_thresh=0.10`, the same values `v1` used.

| conf | Precision | Recall | F1 | MAE |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.7353 | 0.8335 | 0.7813 | 4.27 |
| 0.30 | 0.7726 | 0.8092 | 0.7905 | 4.11 |
| **0.35** | 0.8104 | 0.7947 | 0.8025 | 4.13 |
| 0.40 | 0.8375 | 0.7704 | 0.8025 | 4.27 |
| 0.50 | 0.8839 | 0.7217 | 0.7946 | 4.60 |

A `CS_train` only 6 frame sweep would have chosen `0.25` (F1 0.8699). The multi source val picks a stricter threshold because Mendeley frames dominate it. This threshold was not revised after seeing `TS_train` results.

## Three Generation Comparison

### Untouched held out `TS_train` (8 frames, 679 GT boxes)

| Metric | `v0` Classical plus Kalman | `v1` YOLOv8n `CS_train` plus ByteTrack | `v2` YOLOv8n Multi Source plus ByteTrack |
| --- | ---: | ---: | ---: |
| Precision at IoU 0.50 | 0.2422 | **0.6448** | 0.5455 |
| Recall at IoU 0.50 | 0.0913 | 0.4197 | **0.6186** |
| F1 at IoU 0.50 | 0.1326 | 0.5085 | **0.5797** |
| Precision at IoU 0.25 | 0.4062 | **0.7964** | 0.6442 |
| Recall at IoU 0.25 | 0.1532 | 0.5184 | **0.7305** |
| Count MAE | 55.12 | 29.62 | **16.12** |
| Count bias | -52.88 | -29.62 | +11.38 |
| Predicted boxes | 256 | 442 | 770 |
| Large salmon recall (n=113) | 0.0619 | 0.8053 | **0.9115** |
| Medium salmon recall (n=433) | 0.0878 | 0.3949 | **0.6790** |
| Small salmon recall (n=133) | 0.1278 | 0.1729 | 0.1729 |
| Occluded salmon recall (n=252) | 0.0516 | 0.4405 | **0.6508** |
| ByteTrack Stage 1 matches | not applicable | 136 | 288 |
| ByteTrack Stage 2 recoveries | not applicable | 121 | 237 |
| Tracks created | 203 | 185 | 245 |
| Mean track length (frames) | 1.26 | 2.39 | 3.14 |
| Latency (ms per frame) | 64.2 | 72.0 | 45.5 |
| IDF1 | null | null | null |

### `CS_train` internal val (6 frames, 118 GT boxes)

Note that `v2` trained on these 25 `CS_train` frames but not on these 6, the same as `v1`. The threshold differs between generations only through each generation's own tuning.

| Metric | `v0` | `v1` | `v2` |
| --- | ---: | ---: | ---: |
| Precision at IoU 0.50 | 0.5495 | 0.7984 | **0.8500** |
| Recall at IoU 0.50 | 0.4237 | 0.8390 | **0.8644** |
| F1 at IoU 0.50 | 0.4785 | 0.8182 | **0.8571** |
| Precision at IoU 0.25 | 0.6703 | 0.8468 | **0.8667** |
| Recall at IoU 0.25 | 0.5169 | **0.8898** | 0.8814 |
| Count MAE | 5.17 | 1.00 | 1.00 |
| Count bias | -4.50 | +1.00 | +0.33 |
| Large salmon recall | 0.7333 | 1.0000 | 1.0000 |
| Occluded salmon recall | 0.2188 | 0.6562 | **0.7500** |
| ByteTrack Stage 1 / Stage 2 | not applicable | 28 / 10 | 27 / 8 |
| Latency (ms per frame) | 64.5 | 165.8 | 141.6 |

## Interpretation and Honest Caveats

1. **Recall gain is the main result.** Adding 4,150 boxes from other cameras lifted untouched `TS_train` recall at IoU 0.50 by 19.9 points (0.4197 to 0.6186) and medium salmon recall from 0.39 to 0.68. Occluded salmon recall rose from 0.44 to 0.65. Count MAE fell 46 percent.
2. **Precision fell and the count now overshoots.** `v2` emits 770 boxes against 679 ground truth boxes, so precision at IoU 0.50 dropped 9.9 points. The Mendeley frames are mostly large, well separated fish in 1920 x 1080 scenes, which likely pushes the model toward more confident, larger detections and duplicate boxes in dense crowds. A higher confidence threshold would trade recall for precision, but it was deliberately left at the internal val choice to avoid tuning on the test session.
3. **Small distant salmon did not improve.** Recall on small salmon is unchanged at 0.1729, so the domain gap for faint, far away fish remains. The single frame figure (frame 1030) shows `v2` slightly below `v1` on that one frame (38 of 73 versus 40 of 73 matched), a reminder that aggregate gains do not hold on every frame.
4. **Small test set.** `TS_train` has 8 frames from one session and one camera. Differences of a few points in precision or recall sit within plausible frame to frame noise, and there is no confidence interval here.
5. **Latency is not a like for like comparison.** `v1` timings came from an earlier run; `v2` was measured warm on the same machine in a single pass. Treat the 45.5 versus 72.0 ms difference as indicative only. The `CS` frames (4242 x 4242) dominate the higher latency figures.
6. **IDF1 is `null`.** Neither `TS_train` nor `CS_train` carries persistent ground truth track IDs (`group_id` resets every frame and frames are 100 to 1,000 video frames apart), so tracking accuracy is not measured. Stage 1 and Stage 2 counts are descriptive only.
7. **Healthy versus loser distinction is discarded.** Merging both classes into `salmon` loses the welfare relevant signal in that dataset, which this detector does not attempt to predict.

## Figures

![Progression of v0, v1, and v2 on the untouched held out TS_train session](figures/yolo_v2_progression.png)

![Untouched TS_train frame 1030 with v1 and v2 predictions against green ground truth](figures/yolo_v2_ts_annotated.png)

## Files

* `src/vision/acquire_expanded_yolo.py`, `src/vision/train_eval_yolo_v2.py`
* `data/vision_expanded_manifest.csv` (524 provenance rows)
* `results/yolo_v2_summary.json`, `results/vision_summary.json` (new `yolo_v2_upgrade` section, all earlier keys untouched)
* `data/raw/vision/yolo_v2_dataset/acquisition_audit.json` (per source audit, gitignored with the dataset)
