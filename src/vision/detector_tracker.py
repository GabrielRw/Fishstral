"""Classical OpenCV underwater fish detector and Kalman Hungarian IoU tracker.

CPU only, deterministic, fully parameterized via DetectorConfig and
TrackerConfig. No deep learning weights required.

Pipeline overview:
1. Scale frame so max(height, width) == working_max_dim for camera invariance.
2. Mask out black rotation padding borders (e.g., tilted GoPro canvas).
3. Apply CLAHE on CIELAB luminance (L*) to boost low contrast underwater fish.
4. Estimate smooth local water background via large Gaussian blur inside the
   valid mask using normalized convolution (avoids border darkening bias).
5. Fuse two complementary underwater cues:
   a) Local dark silhouette residual: max(0, bg_L - L_clahe)
   b) Local chromaticity residual: max(0, a* - bg_a) (silver/neutral fish vs green water)
   c) Optional bright glint residual: max(0, L_clahe - bg_L) weighted lightly
6. Threshold the combined saliency map, clean with morphological open/close,
   extract external contours, filter by normalized area and aspect ratio, and
   apply Non Maximum Suppression (NMS).
7. Track detections across frames using an 8D constant velocity Kalman filter
   and Hungarian optimal assignment on IoU cost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class DetectorConfig:
    working_max_dim: int = 1024
    valid_pixel_threshold: int = 8
    valid_border_erode_px: int = 12
    clahe_clip_limit: float = 2.5
    clahe_tile_grid: int = 8
    bg_blur_ksize: int = 101
    weight_dark_l: float = 0.6
    weight_bright_l: float = 0.0
    weight_chroma_a: float = 3.0
    saliency_threshold: float = 6.0
    adaptive_sigma_k: float = 0.10
    use_adaptive_threshold: bool = True
    morph_open_ksize: int = 3
    morph_close_ksize: int = 7
    min_box_area_frac: float = 0.00035
    max_box_area_frac: float = 0.14
    min_aspect_ratio: float = 1.05
    max_aspect_ratio: float = 8.0
    min_solidity: float = 0.40
    min_extent: float = 0.30
    nms_iou_threshold: float = 0.40
    max_detections_per_frame: int = 150

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackerConfig:
    iou_threshold: float = 0.15
    max_age: int = 2
    min_hits: int = 1
    process_noise: float = 1e-2
    measurement_noise: float = 1e-1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class YOLODetectorConfig:
    weights_path: str = "data/raw/vision/yolo_cs_train/runs/salmon_yolov8n/weights/best.pt"
    imgsz: int = 960
    conf_threshold: float = 0.25
    nms_iou_threshold: float = 0.50
    max_detections_per_frame: int = 300
    device: str = "mps"
    valid_pixel_threshold: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class YOLOFishDetector:
    """Fine tuned YOLOv8n underwater fish detector with unified diagnostics."""

    def __init__(self, config: YOLODetectorConfig | None = None) -> None:
        self.config = config or YOLODetectorConfig()
        import torch
        from ultralytics import YOLO

        resolved_device = self.config.device
        if resolved_device == "mps" and not torch.backends.mps.is_available():
            resolved_device = "cpu"
        self.device = resolved_device
        self._model = YOLO(str(self.config.weights_path))

    def detect(
        self,
        bgr_image: np.ndarray,
        conf_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Detect salmon bounding boxes in original image coordinates."""
        cfg = self.config
        conf = cfg.conf_threshold if conf_override is None else float(conf_override)
        h0, w0 = bgr_image.shape[:2]

        raw_results = self._model.predict(
            source=bgr_image,
            imgsz=cfg.imgsz,
            conf=conf,
            iou=cfg.nms_iou_threshold,
            max_det=cfg.max_detections_per_frame,
            device=self.device,
            verbose=False,
        )
        res: Any = raw_results[0] if isinstance(raw_results, list) else next(iter(raw_results))
        boxes: Any = getattr(res, "boxes", None)

        if boxes is not None and len(boxes) > 0:
            xyxy: Any = boxes.xyxy
            scores: Any = boxes.conf
            boxes_np = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else xyxy
            scores_np = scores.cpu().numpy() if hasattr(scores, "cpu") else scores
            boxes_arr = np.asarray(boxes_np, dtype=np.float32)
            scores_arr = np.asarray(scores_np, dtype=np.float32)
            boxes_arr[:, [0, 2]] = np.clip(boxes_arr[:, [0, 2]], 0.0, float(w0))
            boxes_arr[:, [1, 3]] = np.clip(boxes_arr[:, [1, 3]], 0.0, float(h0))
        else:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
            scores_arr = np.zeros((0,), dtype=np.float32)

        diagnostics = compute_frame_diagnostics(
            bgr_image=bgr_image,
            boxes_xyxy=boxes_arr,
            valid_pixel_threshold=cfg.valid_pixel_threshold,
            extra={"confidence_threshold_used": round(conf, 4)},
        )
        return boxes_arr, scores_arr, diagnostics


def compute_frame_diagnostics(
    bgr_image: np.ndarray,
    boxes_xyxy: np.ndarray,
    valid_pixel_threshold: int = 8,
    working_max_dim: int = 1024,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute consistent image quality and occupancy diagnostics."""
    h0, w0 = bgr_image.shape[:2]
    scale = min(1.0, float(working_max_dim) / float(max(h0, w0)))
    if scale < 1.0:
        work_w = max(1, int(round(w0 * scale)))
        work_h = max(1, int(round(h0 * scale)))
        work = cv2.resize(bgr_image, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work = bgr_image
        work_h, work_w = h0, w0

    valid = (work.max(axis=2) > valid_pixel_threshold).astype(np.uint8)
    valid_frac = float(valid.mean())
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    valid_l = l_chan[valid > 0]
    lap = cv2.Laplacian(l_chan, cv2.CV_32F)
    blur_var = float(lap[valid > 0].var()) if valid_l.size else 0.0
    contrast_std = float(valid_l.std()) if valid_l.size else 0.0
    mean_luma = float(valid_l.mean()) if valid_l.size else 0.0
    occupancy_pct = 0.0
    if len(boxes_xyxy) > 0:
        occ_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        for b in boxes_xyxy * scale:
            xi1, yi1 = max(0, int(b[0])), max(0, int(b[1]))
            xi2, yi2 = min(work_w, int(b[2])), min(work_h, int(b[3]))
            occ_mask[yi1:yi2, xi1:xi2] = 1
        occupancy_pct = float(occ_mask[valid > 0].mean() * 100.0)

    out: dict[str, float] = {
        "valid_area_frac": round(valid_frac, 4),
        "mean_luma": round(mean_luma, 2),
        "contrast_std": round(contrast_std, 2),
        "blur_laplacian_var": round(blur_var, 2),
        "image_occupancy_pct": round(occupancy_pct, 3),
    }
    if extra:
        out.update(extra)
    return out


def compute_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a: Any = boxes_a
    b: Any = boxes_b
    xa1 = np.maximum(a[:, None, 0], b[None, :, 0])
    ya1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xa2 = np.minimum(a[:, None, 2], b[None, :, 2])
    ya2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.asarray(np.where(union > 0.0, inter / union, 0.0), dtype=np.float32)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        ious = compute_iou_matrix(boxes[idx : idx + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return keep


def _normalized_gaussian_blur(channel: np.ndarray, mask: np.ndarray, ksize: int) -> np.ndarray:
    """Fast normalized Gaussian background estimate using 4x downsampling."""
    h, w = channel.shape[:2]
    ds = 4
    sh, sw = max(8, h // ds), max(8, w // ds)
    sk = max(5, int(round(ksize / ds)))
    if sk % 2 == 0:
        sk += 1
    mask_f = mask.astype(np.float32)
    ch_s = cv2.resize(channel * mask_f, (sw, sh), interpolation=cv2.INTER_AREA)
    mk_s = cv2.resize(mask_f, (sw, sh), interpolation=cv2.INTER_AREA)
    num_s = cv2.GaussianBlur(ch_s, (sk, sk), 0)
    den_s = cv2.GaussianBlur(mk_s, (sk, sk), 0)
    bg_s = np.where(den_s > 1e-3, num_s / np.maximum(den_s, 1e-3), 0.0)
    bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.where(mask > 0, bg, channel)


class ClassicalFishDetector:
    """Resolution invariant classical OpenCV underwater fish detector."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=(self.config.clahe_tile_grid, self.config.clahe_tile_grid),
        )
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.morph_open_ksize, self.config.morph_open_ksize)
        )
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.morph_close_ksize, self.config.morph_close_ksize)
        )
        self._border_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                max(3, self.config.valid_border_erode_px * 2 + 1),
                max(3, self.config.valid_border_erode_px * 2 + 1),
            ),
        )

    def detect(self, bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Detect fish bounding boxes in original image coordinates.

        Returns:
            boxes_xyxy: (N, 4) float32 array in original pixel coordinates.
            scores: (N,) float32 array of saliency confidence scores.
            diagnostics: summary metrics for image quality and occupancy.
        """
        cfg = self.config
        h0, w0 = bgr_image.shape[:2]
        scale = min(1.0, float(cfg.working_max_dim) / float(max(h0, w0)))
        if scale < 1.0:
            work_w = max(1, int(round(w0 * scale)))
            work_h = max(1, int(round(h0 * scale)))
            work = cv2.resize(bgr_image, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work = bgr_image
            work_h, work_w = h0, w0

        # Valid pixel mask removes black rotated border triangles on tilted footage
        raw_valid = (work.max(axis=2) > cfg.valid_pixel_threshold).astype(np.uint8)
        # Only erode interior borders when substantial invalid padding exists
        valid_frac = float(raw_valid.mean())
        if valid_frac < 0.98:
            valid = cv2.erode(raw_valid, self._border_kernel, iterations=1)
        else:
            valid = raw_valid
        valid_area = max(1, int(valid.sum()))

        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        a_chan = lab[:, :, 1].astype(np.float32)

        l_clahe = self._clahe.apply(l_chan).astype(np.float32)
        l_smooth = cv2.GaussianBlur(l_clahe, (5, 5), 0)
        a_smooth = cv2.GaussianBlur(a_chan, (5, 5), 0)

        bg_l = _normalized_gaussian_blur(l_smooth, valid, cfg.bg_blur_ksize)
        bg_a = _normalized_gaussian_blur(a_smooth, valid, cfg.bg_blur_ksize)

        dark_res = np.maximum(0.0, bg_l - l_smooth)
        bright_res = np.maximum(0.0, l_smooth - bg_l)
        chroma_res = np.maximum(0.0, a_smooth - bg_a)

        saliency = (
            cfg.weight_dark_l * dark_res
            + cfg.weight_bright_l * bright_res
            + cfg.weight_chroma_a * chroma_res
        )
        saliency = np.where(valid > 0, saliency, 0.0).astype(np.float32)

        valid_sal = saliency[valid > 0]
        sal_mean = float(valid_sal.mean()) if valid_sal.size else 0.0
        sal_std = float(valid_sal.std()) if valid_sal.size else 1.0
        if cfg.use_adaptive_threshold:
            thresh = max(cfg.saliency_threshold, sal_mean + cfg.adaptive_sigma_k * sal_std)
        else:
            thresh = cfg.saliency_threshold

        binary = ((saliency >= thresh) & (valid > 0)).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._open_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._close_kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = cfg.min_box_area_frac * valid_area
        max_area = cfg.max_box_area_frac * valid_area

        cand_boxes: list[list[float]] = []
        cand_scores: list[float] = []
        for cnt in contours:
            cnt_area = float(cv2.contourArea(cnt))
            if cnt_area < min_area or cnt_area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            box_area = float(bw * bh)
            if box_area <= 0.0:
                continue
            if box_area < min_area or box_area > max_area * 1.5:
                continue
            ar = max(float(bw), float(bh)) / max(1.0, min(float(bw), float(bh)))
            if ar < cfg.min_aspect_ratio or ar > cfg.max_aspect_ratio:
                continue
            extent = cnt_area / box_area
            if extent < cfg.min_extent:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = cnt_area / hull_area if hull_area > 0.0 else 0.0
            if solidity < cfg.min_solidity:
                continue

            roi_sal = saliency[y : y + bh, x : x + bw]
            score = float(np.percentile(roi_sal, 85)) if roi_sal.size else 0.0
            inv_s = 1.0 / scale
            cand_boxes.append([x * inv_s, y * inv_s, (x + bw) * inv_s, (y + bh) * inv_s])
            cand_scores.append(score)

        if cand_boxes:
            boxes_arr = np.asarray(cand_boxes, dtype=np.float32)
            scores_arr = np.asarray(cand_scores, dtype=np.float32)
            keep = _nms_xyxy(boxes_arr, scores_arr, cfg.nms_iou_threshold)
            keep = keep[: cfg.max_detections_per_frame]
            boxes_arr = boxes_arr[keep]
            scores_arr = scores_arr[keep]
        else:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
            scores_arr = np.zeros((0,), dtype=np.float32)

        # Diagnostics on valid image region
        valid_l = l_chan[valid > 0]
        lap = cv2.Laplacian(l_chan, cv2.CV_32F)
        blur_var = float(lap[valid > 0].var()) if valid_l.size else 0.0
        contrast_std = float(valid_l.std()) if valid_l.size else 0.0
        mean_luma = float(valid_l.mean()) if valid_l.size else 0.0
        occupancy_pct = 0.0
        if len(boxes_arr) > 0:
            occ_mask = np.zeros((work_h, work_w), dtype=np.uint8)
            for b in boxes_arr * scale:
                xi1, yi1 = max(0, int(b[0])), max(0, int(b[1]))
                xi2, yi2 = min(work_w, int(b[2])), min(work_h, int(b[3]))
                occ_mask[yi1:yi2, xi1:xi2] = 1
            occupancy_pct = float(occ_mask[valid > 0].mean() * 100.0)

        diagnostics = {
            "valid_area_frac": round(valid_frac, 4),
            "mean_luma": round(mean_luma, 2),
            "contrast_std": round(contrast_std, 2),
            "blur_laplacian_var": round(blur_var, 2),
            "saliency_threshold_used": round(float(thresh), 2),
            "image_occupancy_pct": round(occupancy_pct, 3),
        }
        return boxes_arr, scores_arr, diagnostics


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + w * 0.5
    cy = float(box[1]) + h * 0.5
    return np.array([cx, cy, w, h], dtype=np.float32)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = (
        float(state[0]),
        float(state[1]),
        max(1.0, float(state[2])),
        max(1.0, float(state[3])),
    )
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


class _KalmanTrack:
    def __init__(self, track_id: int, box_xyxy: np.ndarray, cfg: TrackerConfig) -> None:
        self.track_id = track_id
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * cfg.process_noise
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * cfg.measurement_noise
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)

        meas = _xyxy_to_cxcywh(box_xyxy)
        self.kf.statePost = np.array(
            [meas[0], meas[1], meas[2], meas[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float32
        ).reshape(8, 1)
        self.last_center = meas[:2].copy()
        self.last_box = box_xyxy.astype(np.float32).copy()
        self.last_displacement_px: float | None = None
        self.age = 0
        self.hits = 1
        self.time_since_update = 0

    def predict(self) -> np.ndarray:
        pred = self.kf.predict().reshape(-1)
        self.age += 1
        self.time_since_update += 1
        return _cxcywh_to_xyxy(pred[:4])

    def update(self, box_xyxy: np.ndarray) -> None:
        meas = _xyxy_to_cxcywh(box_xyxy)
        self.last_displacement_px = float(np.linalg.norm(meas[:2] - self.last_center))
        self.last_center = meas[:2].copy()
        self.last_box = box_xyxy.astype(np.float32).copy()
        self.kf.correct(meas.reshape(4, 1))
        self.hits += 1
        self.time_since_update = 0


class KalmanIoUTracker:
    """Multi object tracker using Kalman motion prediction and Hungarian IoU matching."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._next_id = 1
        self._tracks: list[_KalmanTrack] = []
        self.total_tracks_created = 0
        self.track_lengths: dict[int, int] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []
        self.total_tracks_created = 0
        self.track_lengths = {}

    def update(self, detections_xyxy: np.ndarray) -> tuple[list[dict[str, Any]], float | None]:
        """Advance tracker one frame and return active confirmed tracks + mean motion."""
        cfg = self.config
        predicted_boxes = [trk.predict() for trk in self._tracks]
        det_boxes = np.asarray(detections_xyxy, dtype=np.float32).reshape(-1, 4)

        matched_pairs: list[tuple[int, int]] = []
        unmatched_dets = list(range(len(det_boxes)))

        if predicted_boxes and len(det_boxes) > 0:
            pred_arr = np.vstack(predicted_boxes)
            iou_mat = compute_iou_matrix(pred_arr, det_boxes)
            cost_mat = 1.0 - iou_mat
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            matched_det_set: set[int] = set()
            for r, c in zip(row_ind, col_ind, strict=True):
                if iou_mat[r, c] >= cfg.iou_threshold:
                    matched_pairs.append((int(r), int(c)))
                    matched_det_set.add(int(c))
            unmatched_dets = [i for i in range(len(det_boxes)) if i not in matched_det_set]

        displacements: list[float] = []
        for trk_idx, det_idx in matched_pairs:
            trk = self._tracks[trk_idx]
            trk.update(det_boxes[det_idx])
            self.track_lengths[trk.track_id] = trk.hits
            if trk.last_displacement_px is not None:
                displacements.append(trk.last_displacement_px)

        for det_idx in unmatched_dets:
            trk = _KalmanTrack(self._next_id, det_boxes[det_idx], cfg)
            self._tracks.append(trk)
            self.track_lengths[self._next_id] = 1
            self._next_id += 1
            self.total_tracks_created += 1

        self._tracks = [t for t in self._tracks if t.time_since_update <= cfg.max_age]

        outputs: list[dict[str, Any]] = []
        for trk in self._tracks:
            if trk.time_since_update == 0 and trk.hits >= cfg.min_hits:
                outputs.append(
                    {
                        "track_id": trk.track_id,
                        "box_xyxy": trk.last_box.copy(),
                        "hits": trk.hits,
                        "displacement_px": trk.last_displacement_px,
                    }
                )
        mean_motion = float(np.mean(displacements)) if displacements else None
        return outputs, mean_motion
