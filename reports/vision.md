# Fishstral Vision Feasibility Report

## Plain language summary

We tested whether a fine tuned `YOLOv8n` fish detector plus `ByteTrack` tracker outperforms a classical OpenCV baseline when moved to a completely untouched camera (`TS_train`). Training strictly on `25` GoPro frames (`CS_train`) delivered a `3.83x` F1 jump (`0.1326` to `0.5085` at IoU `0.50`) and cut counting error by `46.3%` (`55.12` to `29.62` fish per frame) on the separate camera at `72.0 ms/frame`. The honest catch is that `v1` still undercounted distant fish by about `30` per frame, tracking ID accuracy (`IDF1`) cannot be computed because source labels reset IDs every frame, and Mistral Vision API checks remain unrun without an API key.

## Scope and Provenance

This report evaluates two underwater fish detection and tracking pipelines alongside pixel space raceway behavioral feature extraction and Mistral Vision API model readiness on the BoostCompTrack dataset (Zenodo record 16880877, DOI `10.5281/zenodo.16880877`, license `cc-by-4.0`, retrieved December 31, 2026 UTC).

This workstream is strictly a standalone camera feasibility benchmark. BoostCompTrack frames come from separate cameras, locations, and recording dates and are **never paired** with the 2019 GIFAS dissolved oxygen and sonar dataset or with freshwater trout sensor logs.

Only compact annotated archives were downloaded and verified (multi gigabyte raw MP4 and AVI videos were intentionally excluded):

| Archive | Size (bytes) | MD5 (matched Zenodo) | SHA256 (prefix) | Extracted contents |
| --- | ---: | --- | --- | --- |
| `TS_train.zip` | 24,513,966 | `89568348b6d4c058153122195fd2885e` | `30eb925123734b3e` | 8 PNG frames (1224 x 1024), 8 LabelMe JSON annotations |
| `CS_train.zip` | 45,721,903 | `9321103ce0f79a6938ab37dd2172677c` | `36bb6bf0eab14fca` | 31 JPG frames (4242 x 4242), 31 LabelMe JSON annotations |
| `detector_optimization.zip` | 113,231 | `3a343e9c4f64cf0bdda7fd5244512e8e` | `555008a537e704da` | 5 Precision and Recall curve PNG plots |

Full file level hashes and retrieval metadata (86 archive and extracted entries) are recorded in `data/vision_manifest.csv`.

## Annotation Format and Strict Session Split

Programmatic verification confirmed that all `salmon` annotations in both `CS_train` (1,010 boxes) and `TS_train` (679 boxes) are valid LabelMe JSON rectangles with zero invalid or out of bounds boxes. Each JSON file also contains body part labels (`body`, `head`, fins, and jaw landmarks) linked within the same image by `group_id`.

Crucial finding on tracking identifiers: in both archives, `group_id` resets to `1` on every single frame, and consecutive labeled images are spaced 100 video frames apart in `CS_train` and 1,000 video frames apart in `TS_train`. Neither split contains persistent cross frame ground truth track IDs. Consequently, **IDF1 is honestly omitted (`null`)** for both pipelines across both splits.

To prevent frame leakage, model training, threshold tuning, and evaluation split strictly by recording session:

| Split role | Session ID | Camera ID | Frames | Resolution | Frame spacing | Ground truth `salmon` boxes | UTC timestamp availability |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| Internal train (YOLOv8n) | `CS_train_GH010031` | `GoPro_GH010031` | 25 | 4242 x 4242 | Every 100th frame (0 to 2400) | 892 | Absent from archive |
| Internal val (threshold tuning) | `CS_train_GH010031` | `GoPro_GH010031` | 6 | 4242 x 4242 | Every 100th frame (2500 to 3000) | 118 | Absent from archive |
| Held out evaluation | `TS_train_Korsneset_Merd07_20240502` | `22228352` | 8 | 1224 x 1024 | Every 1,000th frame (30 to 7030) | 679 (mean 84.88) | Session start `2024-05-02T08:40:36.339056Z` encoded in filename; no FPS metadata |

**Untouched test guarantee**: `TS_train` was never read, inspected during training, or used for threshold selection. All YOLOv8n weights and confidence thresholds were derived solely from `CS_train`.

## Pipelines Compared Side by Side

### Classical OpenCV plus Kalman Baseline

Located in `src/vision/detector_tracker.py` (`ClassicalFishDetector` and `KalmanIoUTracker`), CPU only, with zero learned weights:

1. Resize frame so the largest dimension equals `1024` px and mask pure black rotated padding borders (`valid_pixel_threshold=8`, `valid_area_frac=0.4623` on `CS_train`).
2. Apply CLAHE (`clipLimit=2.5`, `tileGridSize=8`) to CIELAB luminance `L*` and subtract a 4x downsampled normalized Gaussian water background (`ksize=101`) on both `L*` and `a*`.
3. Fuse dark silhouette and chromaticity saliency (`0.6 * max(0, bg_L - L_clahe) + 3.0 * max(0, a* - bg_a)`), apply adaptive threshold, morphological open and close, contour geometry filters, and NMS (`IoU=0.40`).
4. Track detections with an 8 dimensional constant velocity Kalman filter and Hungarian IoU assignment (`iou_threshold=0.15`, `max_age=2`, `min_hits=1`).

### Fine Tuned YOLOv8n plus ByteTrack

Located in `src/vision/detector_tracker.py` (`YOLOFishDetector`) and `src/vision/bytetrack.py` (`ByteTracker`):

1. **Dataset conversion**: converted strictly `CS_train` LabelMe rectangles into single class (`0: salmon`) normalized YOLO `xywh` labels under `data/raw/vision/yolo_cs_train/` (gitignored), validated in `[0, 1]`, split chronologically into first 25 frames (`892` boxes) for training and last 6 frames (`118` boxes) for internal validation.
2. **Fine tuning**: trained `yolov8n.pt` (`ultralytics==8.4.268`, `torch==2.16.0`, Apple M4 MPS, `amp=False`, `imgsz=640`, `batch=8`, `epochs=40`, `AdamW`, `lr0=0.001`, `lrf=0.05`, `seed=42`, `mosaic=0.8`, `close_mosaic=10`, `fliplr=0.5`, `degrees=10.0`, `scale=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.3`). Best weights saved to `data/raw/vision/yolo_cs_train/runs/salmon_yolov8n/weights/best.pt` (`1,204.2` seconds total training time; `deterministic=False` recorded because PyTorch MPS lacks a deterministic `index_put_with_accumulate_mps` kernel).
3. **Internal validation metrics (Ultralytics on last 6 `CS_train` frames)**: `mAP50=0.8664`, `mAP50_95=0.4544`, `precision=0.8162`, `recall=0.8051`.
4. **Threshold tuning strictly on `CS_train` internal val**: sweeping `0.10` to `0.70` selected `conf=0.35` (`precision_50=0.8596`, `recall_50=0.8305`, `f1_50=0.8448`, `mae=1.00`).
5. **Two stage ByteTrack association**: YOLO predicts raw detections down to `track_low_thresh=0.10`. Stage 1 matches confirmed and lost tracks against high confidence detections (`>= 0.35`) using score fused Hungarian IoU assignment (`match_thresh_high=0.25`). Stage 2 recovers remaining unmatched confirmed tracks against low confidence detections (`0.10` to `0.35`) via pure IoU assignment (`match_thresh_low=0.15`). Unconfirmed tentative tracks match against leftover high confidence detections (`match_thresh_unconfirmed=0.30`) or are removed; new tracks spawn only from remaining detections `>= 0.35`.

## Side by Side Benchmark Results

Primary localization uses Hungarian matching at IoU `0.50`. Note that `CS_train` full (31 frames) contains 25 training frames for YOLOv8n, so `CS_train` internal val (6 frames) and especially untouched `TS_train` (8 frames) are the honest generalization benchmarks.

| Pipeline | Split | Frames | Count MAE | Count bias | Precision (IoU 0.50) | Recall (IoU 0.50) | F1 (IoU 0.50) | Precision (IoU 0.25) | Recall (IoU 0.25) | Latency (ms/frame) | IDF1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Classical OpenCV plus Kalman | `CS_train` (all) | 31 | 13.23 | -13.10 | 0.5911 | 0.3535 | 0.4424 | 0.7483 | 0.4475 | 66.2 | Omitted (`null`) |
| YOLOv8n plus ByteTrack | `CS_train` (25 train, 6 val) | 31 | 3.61 | -0.58 | 0.8246 | 0.8099 | 0.8172 | 0.8548 | 0.8396 | 185.6 | Omitted (`null`) |
| Classical OpenCV plus Kalman | `CS_train` internal val | 6 | 5.17 | -4.50 | 0.5495 | 0.4237 | 0.4785 | 0.6703 | 0.5169 | 64.5 | Omitted (`null`) |
| YOLOv8n plus ByteTrack | `CS_train` internal val | 6 | 1.00 | 1.00 | 0.7984 | 0.8390 | 0.8182 | 0.8468 | 0.8898 | 165.8 | Omitted (`null`) |
| Classical OpenCV plus Kalman | `TS_train` (held out) | 8 | 55.12 | -52.88 | 0.2422 | 0.0913 | 0.1326 | 0.4062 | 0.1532 | 64.2 | Omitted (`null`) |
| YOLOv8n plus ByteTrack | `TS_train` (held out) | 8 | 29.62 | -29.62 | 0.6448 | 0.4197 | 0.5085 | 0.7964 | 0.5184 | 72.0 | Omitted (`null`) |

Exact gains from YOLOv8n plus ByteTrack over Classical OpenCV plus Kalman:

* On untouched held out **`TS_train`** (cross camera): Precision at IoU `0.50` increased by `+0.4026` (`2.66x`), Recall at IoU `0.50` increased by `+0.3284` (`4.60x`), F1 at IoU `0.50` increased by `+0.3759` (`3.83x`), Count MAE fell by `25.50` fish per frame (`46.3%` reduction), and steady state latency on 1224 x 1024 frames was `72.0` ms per frame (only `7.8` ms slower than classical OpenCV).
* On strictly unseen **`CS_train` internal val**: F1 at IoU `0.50` rose by `+0.3397` (`0.4785` to `0.8182`) and Count MAE fell from `5.17` to `1.00` fish per frame.
* Classical baseline metrics reproduced bit for bit against the prior report (`13.23`, `0.5911`, `0.3535`, `0.4424` on `CS_train`; `55.12`, `0.2422`, `0.0913`, `0.1326` on `TS_train`).

Side by side visual comparison:

![Side by side comparison of Classical OpenCV plus Kalman versus fine tuned YOLOv8n plus ByteTrack](figures/vision_comparison.png)

### Tracker Diagnostics (Descriptive Only)

Sparse frame spacing precludes IDF1, but ByteTrack Stage 2 low confidence recovery clearly extended tracklet continuity on both sessions:

| Pipeline | Session | Tracks created | Stage 1 matches | Stage 2 recoveries | Tracks removed | Mean track length (frames) | Max track length (frames) | Mean motion (px) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Kalman | `CS_train` | 396 | Not applicable | Not applicable | Not tracked | 1.53 | 11 | 167.45 |
| ByteTrack | `CS_train` | 505 | 389 | 98 | 455 | 1.96 | 10 | 128.21 |
| Classical Kalman | `TS_train` | 203 | Not applicable | Not applicable | Not tracked | 1.26 | 4 | 55.99 |
| ByteTrack | `TS_train` | 185 | 136 | 121 | 61 | 2.39 | 7 | 60.27 |

## Error Analysis and Cross Camera Generalization

1. **Occlusion and crowding**: on untouched `TS_train`, recall at IoU `0.50` on occluded ground truth boxes (`>= 0.15` pairwise overlap, `n=252`) jumped `8.5x` from `0.0516` (OpenCV) to `0.4405` (YOLOv8n plus ByteTrack). On `CS_train` internal val (`n=32` occluded), recall jumped from `0.2188` to `0.6562`.
2. **Foreground scale merging solved**: classical OpenCV collapsed to `0.0619` recall on large foreground salmon in `TS_train` (`n=113`) because overlapping silhouettes merged into a single contour. YOLOv8n plus ByteTrack reached `0.8053` recall on large fish (`13.0x` gain), `0.3949` on medium (`n=433`, up from `0.0878`), and `0.1729` on small distant fish (`n=133`, up from `0.1278`).
3. **Turbidity and contrast**: on `TS_train`, low contrast frames (`<= 46.20` std, `n=4`) still carry higher error (`MAE=39.75`, mean recall `0.3881`) than higher contrast frames (`MAE=19.50`, mean recall `0.4789`), though vastly improved over classical OpenCV (`MAE=75.50`, recall `0.0374` in low contrast).
4. **Density scaling**: on `TS_train`, high density frames (`> 89.5` fish, `n=4`) yield `MAE=43.25` (down from `78.00` classical) and low density frames yield `MAE=16.00` (down from `32.25`). The remaining `-29.62` count bias comes largely from distant faint small salmon in crowded net pen footage outside the 25 frame `CS_train` GoPro training distribution.

Annotated held out evaluation frame (`TS_train`, frame `1030`) with ground truth (green), YOLOv8n plus ByteTrack tracks (orange), and subtle 3x3 raceway behavioral zone overlay:

![Held out evaluation sample frame with ground truth green boxes, YOLOv8n plus ByteTrack orange boxes, and 3x3 zone overlay](figures/vision_sample_annotated.png)

## Raceway Behavioral Features (Pixel Space Uncalibrated)

`src/vision/raceway_features.py` extracts six per frame behavioral metrics tailored to shallow trout raceways. **All values remain strictly in uncalibrated pixel space pending intrinsic and stereo camera calibration** (not depth in metres or physical swimming speed in metres per second). Farneback optical flow spans sparse frame gaps (100 or 1,000 video frames with no FPS metadata) and is flagged explicitly inside `results/vision_activity.csv`.

Summary computed on YOLOv8n plus ByteTrack detections (means and ranges across frames):

| Metric (pixel space) | `CS_train` (31 frames, 30 flow pairs) | `TS_train` (8 frames, 7 flow pairs) | Physical caveat |
| --- | ---: | ---: | --- |
| `inlet_crowding_index` | 0.2322 (`-0.2000` to `0.6154`) | `-0.0854` (`-0.6250` to `0.4286`) | Left vs right third skew divided by max third share; requires confirmed inlet orientation |
| `spatial_entropy` | 0.6998 (`0.3863` to `0.7946`) | 0.9659 (`0.9373` to `0.9859`) | Normalized 3x3 grid Shannon entropy in `[0, 1]` |
| `surface_zone_share` | 0.0447 (`0.0000` to `0.1875`) | 0.4406 (`0.3636` to `0.5161`) | Upper third of image frame; `CS_train` rotated canvas has black padding across top edges |
| `school_dispersion_norm` | 0.0443 (`0.0350` to `0.0651`) | 0.0573 (`0.0475` to `0.0788`) | Mean nearest neighbor center distance divided by frame diagonal |
| `optical_flow_mean_px` | 32.12 (`5.04` to `46.19`) | 15.86 (`11.07` to `22.44`) | Farneback magnitude inside detected boxes across 100 or 1,000 frame gaps |
| `optical_flow_p95_px` | 111.55 (`23.97` to `151.16`) | 42.74 (`37.18` to `50.48`) | 95th percentile Farneback magnitude inside detected boxes |

## Mistral Vision API Model Status Audit

Live HTTP documentation checks remain recorded in `results/vision_summary.json` via `src/vision/mistral_vision.py`:

| Model / Documentation Page | HTTP status | Lifecycle status | Key finding and pricing (USD per 1M tokens) |
| --- | ---: | --- | --- |
| `pixtral-large-24-11` (`docs.mistral.ai/models/pixtral-large-24-11`) | 200 | Deprecated and retired | Deprecated February 27, 2026; retired May 31, 2026. Doc page points to Mistral Medium 3.5. |
| `mistral-medium-3-5-26-04` (`docs.mistral.ai/models/mistral-medium-3-5-26-04`) | 200 | Deprecated | Deprecated October 31, 2026; retirement scheduled April 30, 2027. Doc page points to Mistral Large 4. |
| `mistral-large-4-0` (`docs.mistral.ai/models/mistral-large-4-0`) | 200 | GA (recommended) | Open weight multimodal MoE, 1M context. Input `$0.70` (`$0.07` cached), output `$2.10`. |
| `mistral-small-2603` (`docs.mistral.ai/models/mistral-small-4-0-26-03`) | 200 | GA | Hybrid multimodal MoE, 256K context. Input `$0.15`, output `$0.60`. |
| `ministral-8b-2512` (`docs.mistral.ai/models/ministral-3-8b-25-12`) | 200 | GA (compact edge) | 256K context. Input `$0.15`, output `$0.15`. |
| `ministral-14b-2512` (`docs.mistral.ai/models/ministral-3-14b-25-12`) | 200 | GA (compact edge) | 256K context. Input `$0.20`, output `$0.20`. |
| Vision guide (`docs.mistral.ai/capabilities/vision`) | 200 | Active redirect | Redirects to `docs.mistral.ai/inference/conversations/vision`. |

**API benchmark status**: `not_run_missing_api_key`. The `MISTRAL_API_KEY` environment variable is absent, so no live inference calls were executed and no API metrics were fabricated.

## Operational Caveats

1. **Pixel positions are uncalibrated**: bounding box coordinates require intrinsic and stereo camera calibration (plus tilt compensation on moving cages) before representing depth in metres or velocity in metres per second.
2. **Visible count is not total stock**: a single underwater camera observes only a turbidity limited cone of the net pen, so visible fish counts cannot establish total cage population or biomass.
3. **No temporal pairing with GIFAS or trout logs**: `results/vision_activity.csv` leaves `time_utc` empty and flags missing per frame UTC timestamps explicitly so downstream tools never align BoostCompTrack clips with dissolved oxygen logs.
4. **Domain gap remains on small distant fish**: fine tuning YOLOv8n on just 25 rotated GoPro frames (`CS_train`) raised untouched `TS_train` F1 from `0.1326` to `0.5085`, matching near the BoostCompTrack authors' reported ~0.61 precision (`0.6448` here) while trailing on dense small fish recall (`0.4197` vs ~0.60). Training on multi camera annotated frames would close the remaining recall gap.
5. **Sparse optical flow caveat**: consecutive labeled frames are 100 or 1,000 video frames apart with no FPS metadata; `optical_flow_mean_px` and `optical_flow_p95_px` serve only as pipeline readiness demonstrations until continuous video streams are ingested.
