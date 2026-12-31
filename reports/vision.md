# Fishstral Vision Feasibility Report

## Scope and Provenance

This report evaluates classical underwater fish detection, short track association, and Mistral Vision API model readiness on the BoostCompTrack dataset (Zenodo record 16880877, DOI `10.5281/zenodo.16880877`, license `cc-by-4.0`, retrieved December 31, 2026 UTC).

This workstream is strictly a standalone camera feasibility benchmark. BoostCompTrack frames come from separate cameras, locations, and recording dates and are **never paired** with the 2019 GIFAS dissolved oxygen and sonar dataset.

Only compact annotated archives were downloaded and verified (multi gigabyte raw MP4 and AVI videos were intentionally excluded):

| Archive | Size (bytes) | MD5 (matched Zenodo) | SHA256 (prefix) | Extracted contents |
| --- | ---: | --- | --- | --- |
| `TS_train.zip` | 24,513,966 | `89568348b6d4c058153122195fd2885e` | `30eb925123734b3e` | 8 PNG frames (1224 x 1024), 8 LabelMe JSON annotations |
| `CS_train.zip` | 45,721,903 | `9321103ce0f79a6938ab37dd2172677c` | `36bb6bf0eab14fca` | 31 JPG frames (4242 x 4242), 31 LabelMe JSON annotations |
| `detector_optimization.zip` | 113,231 | `3a343e9c4f64cf0bdda7fd5244512e8e` | `555008a537e704da` | 5 Precision and Recall curve PNG plots |

Full file level hashes and retrieval metadata (86 archive and extracted entries) are recorded in `data/vision_manifest.csv`.

## Annotation Format and Session Split

Programmatic verification confirmed that all `salmon` annotations in both `CS_train` (1,010 boxes) and `TS_train` (679 boxes) are valid LabelMe JSON rectangles with zero invalid or out of bounds boxes. Each JSON file also contains body part labels (`body`, `head`, fins, and jaw landmarks) linked within the same image by `group_id`.

Crucial finding on tracking identifiers: in both archives, `group_id` resets to `1` on every single frame, and consecutive labeled images are spaced 100 video frames apart in `CS_train` and 1,000 video frames apart in `TS_train`. Neither split contains persistent cross frame ground truth track IDs. Consequently, **IDF1 is honestly omitted (`null`)** for both splits.

To prevent frame leakage, evaluation splits strictly by recording session:

| Split role | Session ID | Camera ID | Frames | Resolution | Frame spacing | Ground truth `salmon` boxes | UTC timestamp availability |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| Calibration | `CS_train_GH010031` | `GoPro_GH010031` | 31 | 4242 x 4242 | Every 100th frame | 1,010 (mean 32.58) | Absent from archive |
| Held out evaluation | `TS_train_Korsneset_Merd07_20240502` | `22228352` | 8 | 1224 x 1024 | Every 1,000th frame | 679 (mean 84.88) | Session start `2024-05-02T08:40:36.339056Z` encoded in filename; no FPS metadata for frame offsets |

Visual inspection of `CS_train` revealed a critical preprocessing detail: the GoPro footage sits rotated on a 4242 x 4242 canvas padded with pure black borders (mean valid pixel fraction `0.4623`). Masking invalid border pixels prevents false contours along canvas diagonals.

## Classical OpenCV Detector and Tracker Pipeline

The CPU only pipeline lives in `src/vision/detector_tracker.py` and requires no neural network weights. Every parameter was calibrated strictly on `CS_train` and frozen before running `TS_train`:

1. **Resolution normalization and border masking**: resize frame so the largest dimension equals `1024` px, exclude black padding pixels (`max(B, G, R) > 8`), and erode padding boundaries by `12` px when invalid area exceeds 2%.
2. **Underwater contrast enhancement**: convert to CIELAB color space, apply CLAHE (`clipLimit=2.5`, `tileGridSize=8`) to luminance `L*`, and smooth `L*` and `a*` channels with a 5 x 5 Gaussian filter.
3. **Normalized background subtraction**: estimate local water illumination and color using a 4x downsampled normalized Gaussian blur (`ksize=101`) inside the valid mask to remove vertical sunlight gradients without darkening canvas borders.
4. **Saliency fusion**: compute `0.6 * max(0, bg_L - L_clahe) + 3.0 * max(0, a* - bg_a)`. On `CS_train`, 66.8% of annotated salmon are darker than their local water ring and 80.4% show higher `a*` (neutral silver or pink fish against green sea water).
5. **Thresholding and morphology**: apply adaptive threshold `max(6.0, mean + 0.10 * std)`, morphological open (`3 x 3` ellipse) and close (`7 x 7` ellipse), external contour extraction, geometric filtering (area fraction `0.00035` to `0.14`, aspect ratio `1.05` to `8.0`, extent `>= 0.30`, solidity `>= 0.40`), and Non Maximum Suppression (`IoU=0.40`, cap `150` boxes).
6. **Multi object tracking**: 8 dimensional constant velocity OpenCV Kalman filter (`[cx, cy, w, h, vx, vy, vw, vh]`) paired with Hungarian optimal assignment (`scipy.optimize.linear_sum_assignment`) at `iou_threshold=0.15`, `max_age=2`, and `min_hits=1`.

## Benchmark Results

Primary localization uses Hungarian matching at IoU `0.50`. Secondary IoU `0.25` metrics are reported purely as partial localization context.

| Split | Frames | Mean GT count | Mean predicted count | Count MAE | Count bias | Precision (IoU 0.50) | Recall (IoU 0.50) | F1 (IoU 0.50) | Precision (IoU 0.25) | Recall (IoU 0.25) | IDF1 | Mean CPU ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `CS_train` (calibration) | 31 | 32.58 | 19.48 | 13.23 | -13.10 | 0.5911 | 0.3535 | 0.4424 | 0.7483 | 0.4475 | Omitted (no persistent IDs) | 840.1 |
| `TS_train` (held out) | 8 | 84.88 | 32.00 | 55.12 | -52.88 | 0.2422 | 0.0913 | 0.1326 | 0.4062 | 0.1532 | Omitted (no persistent IDs) | 1,333.9 |

Short tracker summaries (descriptive only, because sparse frame sampling interrupts identity continuity):

| Split | Tracks created | Mean track length (frames) | Max track length (frames) | Mean matched center motion (px) |
| --- | ---: | ---: | ---: | ---: |
| `CS_train` (calibration) | 396 | 1.53 | 11 | 167.45 |
| `TS_train` (held out) | 203 | 1.26 | 4 | 55.99 |

## Error Analysis

Stratified diagnostics explain both the calibration ceiling and the sharp cross camera domain shift on held out `TS_train`:

1. **Occlusion and crowding**: on `CS_train`, recall at IoU `0.50` drops from `0.3875` on isolated ground truth boxes (n=813) to `0.2132` on occluded boxes with pairwise GT overlap `>= 0.15` (n=197). On `TS_train`, recall drops from `0.1148` isolated (n=427) to `0.0516` occluded (n=252). Classical contour merging routinely fuses overlapping fish into one bounding box.
2. **Turbidity and contrast**: on `TS_train`, frames below the median contrast standard deviation (`46.20`) suffer severe under detection (MAE `75.50`, mean recall `0.0374`) compared with higher contrast frames (MAE `34.75`, mean recall `0.1846`).
3. **Fish density**: higher density frames consistently inflate count errors. On `CS_train`, MAE rises from `7.53` (17 low density frames, `<= 33` fish) to `20.14` (14 high density frames, `> 33` fish). On `TS_train`, MAE rises from `32.25` (4 low density frames, `<= 89.5` fish) to `78.00` (4 high density frames, `> 89.5` fish).
4. **Object scale and camera domain shift**: on `CS_train`, larger foreground fish achieve `0.5359` recall versus `0.2130` for small distant fish. On `TS_train`, large foreground fish actually drop to `0.0619` recall because multiple large overlapping salmon in the center frame merge into a single contour (`ID 30` in the sample figure). Grays and murky water in `TS_train` also lack the strong green background contrast that drove `a*` chromaticity gain on `CS_train`.

Visual example of these failure modes on held out frame 1030 of `TS_train`:

![Held out evaluation sample frame with ground truth green boxes and predicted orange track boxes](figures/vision_sample_annotated.png)

## Mistral Vision API Model Status Audit

Live HTTP documentation checks were performed on December 31, 2026 UTC via `src/vision/mistral_vision.py`:

| Model / Documentation Page | HTTP status | Lifecycle status | Key finding and pricing (USD per 1M tokens) |
| --- | ---: | --- | --- |
| `pixtral-large-24-11` (`docs.mistral.ai/models/pixtral-large-24-11`) | 200 | Deprecated and retired | Deprecated February 27, 2026; retired May 31, 2026. Doc page points to Mistral Medium 3.5. |
| `mistral-medium-3-5-26-04` (`docs.mistral.ai/models/mistral-medium-3-5-26-04`) | 200 | Deprecated | Deprecated October 31, 2026; retirement scheduled April 30, 2027. Doc page points to Mistral Large 4. |
| `mistral-large-4-0` (`docs.mistral.ai/models/mistral-large-4-0`) | 200 | GA (recommended) | Open weight multimodal MoE, 1M context. Input `$0.70` (`$0.07` cached), output `$2.10`. |
| `mistral-small-2603` (`docs.mistral.ai/models/mistral-small-4-0-26-03`) | 200 | GA | Hybrid multimodal MoE, 256K context. Input `$0.15`, output `$0.60`. |
| `ministral-8b-2512` (`docs.mistral.ai/models/ministral-3-8b-25-12`) | 200 | GA (compact edge) | 256K context. Input `$0.15`, output `$0.15`. |
| `ministral-14b-2512` (`docs.mistral.ai/models/ministral-3-14b-25-12`) | 200 | GA (compact edge) | 256K context. Input `$0.20`, output `$0.20`. |
| Vision guide (`docs.mistral.ai/capabilities/vision`) | 200 | Active redirect | Redirects to `docs.mistral.ai/inference/conversations/vision`. |

**API benchmark status**: `not_run_missing_api_key`. The `MISTRAL_API_KEY` environment variable is absent, so no live inference calls were executed and no API metrics were fabricated. The benchmark harness in `src/vision/mistral_vision.py` is ready to run against `mistral-large-4-0` whenever a key is supplied and logs `model_id`, `prompt`, `frame_resolution`, `latency_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `predicted_count`, and `raw_response`.

## Operational Caveats

1. **Pixel positions are uncalibrated**: bounding box vertical coordinates require intrinsic and stereo camera calibration (plus tilt compensation on moving cages) before they can represent depth in metres.
2. **Visible count is not total stock**: a single underwater camera sees only a turbidity limited cone of the net pen, so visible fish counts cannot establish total cage population or biomass.
3. **No temporal pairing with GIFAS**: `results/vision_activity.csv` leaves `time_utc` empty and flags missing per frame UTC timestamps explicitly so downstream tools never align these clips with 2019 GIFAS dissolved oxygen readings.
4. **Classical baseline versus learned detectors**: the BoostCompTrack authors' own precision and recall curves (`detector_optimization.zip`) show trained YOLOv5 detectors reaching roughly `0.61` precision and `0.60` recall on their data. Our CPU OpenCV baseline demonstrates the much lower cross camera ceiling (`0.2422` precision, `0.0913` recall at IoU `0.50` on held out `TS_train`) of handcrafted color and luminance segmentation under industrial cage crowding.
