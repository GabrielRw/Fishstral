"""Per frame behavioral feature extraction for shallow trout raceways.

All spatial features operate strictly in pixel space pending intrinsic and
stereo camera calibration (not depth in metres or physical velocity in m/s).

Features extracted per frame:
  inlet_crowding_index: horizontal density skew across left, center, and right
      thirds computed as (left_share - right_share) / max(left, center, right).
      Positive values indicate concentration toward the left third (assumed
      inlet edge in an uncalibrated view); negative values favor the right.
  spatial_entropy: normalized 3x3 grid Shannon entropy in [0, 1].
  surface_zone_share: fraction of detected fish centers in the upper third
      of the frame (y < height / 3).
  school_dispersion_norm: mean nearest neighbor center distance normalized
      by frame diagonal sqrt(width^2 + height^2).
  optical_flow_mean_px: mean Farneback dense optical flow magnitude (in
      original frame pixels) inside detected fish bounding boxes across
      consecutive frames of the same recording session.
  optical_flow_p95_px: 95th percentile Farneback dense optical flow magnitude
      inside detected fish bounding boxes.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _box_centers(boxes_xyxy: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    cx = (arr[:, 0] + arr[:, 2]) * 0.5
    cy = (arr[:, 1] + arr[:, 3]) * 0.5
    return np.stack([cx, cy], axis=1)


def compute_inlet_crowding_index(
    boxes_xyxy: np.ndarray, frame_width: int
) -> tuple[float | None, tuple[float, float, float] | None]:
    """Compute horizontal third density skew (left - right) / max third share."""
    centers = _box_centers(boxes_xyxy)
    n = len(centers)
    if n == 0 or frame_width <= 0:
        return None, None
    xs = np.clip(centers[:, 0], 0.0, float(frame_width) - 1e-6)
    col = np.floor((xs / float(frame_width)) * 3.0).astype(int)
    col = np.clip(col, 0, 2)
    left = float(np.sum(col == 0)) / float(n)
    center = float(np.sum(col == 1)) / float(n)
    right = float(np.sum(col == 2)) / float(n)
    denom = max(left, center, right)
    if denom <= 0.0:
        return None, (left, center, right)
    index = (left - right) / denom
    return round(float(index), 4), (round(left, 4), round(center, 4), round(right, 4))


def compute_spatial_entropy(
    boxes_xyxy: np.ndarray, frame_width: int, frame_height: int
) -> float | None:
    """Compute normalized 3x3 grid Shannon entropy in [0, 1]."""
    centers = _box_centers(boxes_xyxy)
    n = len(centers)
    if n == 0 or frame_width <= 0 or frame_height <= 0:
        return None
    xs = np.clip(centers[:, 0], 0.0, float(frame_width) - 1e-6)
    ys = np.clip(centers[:, 1], 0.0, float(frame_height) - 1e-6)
    cols = np.clip(np.floor((xs / float(frame_width)) * 3.0).astype(int), 0, 2)
    rows = np.clip(np.floor((ys / float(frame_height)) * 3.0).astype(int), 0, 2)
    cell_ids = rows * 3 + cols
    counts = np.bincount(cell_ids, minlength=9).astype(np.float64)
    probs = counts[counts > 0] / float(n)
    entropy = -float(np.sum(probs * np.log(probs)))
    norm_entropy = entropy / float(np.log(9.0))
    return round(float(np.clip(norm_entropy, 0.0, 1.0)), 4)


def compute_surface_zone_share(
    boxes_xyxy: np.ndarray, frame_height: int
) -> float | None:
    """Compute fraction of detected fish centers in the upper third of frame."""
    centers = _box_centers(boxes_xyxy)
    n = len(centers)
    if n == 0 or frame_height <= 0:
        return None
    upper_cutoff = float(frame_height) / 3.0
    in_surface = np.sum(centers[:, 1] < upper_cutoff)
    return round(float(in_surface) / float(n), 4)


def compute_school_dispersion_norm(
    boxes_xyxy: np.ndarray, frame_width: int, frame_height: int
) -> float | None:
    """Compute mean nearest neighbor center distance normalized by diagonal."""
    centers = _box_centers(boxes_xyxy)
    n = len(centers)
    if n < 2 or frame_width <= 0 or frame_height <= 0:
        return None
    diag = float(np.hypot(float(frame_width), float(frame_height)))
    if diag <= 0.0:
        return None
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dists, np.inf)
    nn_dists = dists.min(axis=1)
    return round(float(np.mean(nn_dists)) / diag, 4)


def compute_box_optical_flow(
    prev_bgr: np.ndarray | None,
    curr_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    working_max_dim: int = 640,
) -> tuple[float | None, float | None]:
    """Compute Farneback dense optical flow magnitude inside detected fish boxes.

    Flow is computed on a downsampled grayscale pair (largest side capped at
    working_max_dim) and rescaled back to original frame pixel units.
    """
    arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    if prev_bgr is None or len(arr) == 0:
        return None, None
    if prev_bgr.shape[:2] != curr_bgr.shape[:2]:
        return None, None

    h0, w0 = curr_bgr.shape[:2]
    scale = min(1.0, float(working_max_dim) / float(max(h0, w0)))
    work_w = max(8, int(round(w0 * scale)))
    work_h = max(8, int(round(h0 * scale)))

    if scale < 1.0:
        prev_small = cv2.resize(prev_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        prev_small = prev_bgr
        curr_small = curr_bgr

    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    mag_work = np.hypot(flow[:, :, 0], flow[:, :, 1])
    inv_scale = 1.0 / scale
    mag_orig = mag_work * inv_scale

    mask = np.zeros((work_h, work_w), dtype=bool)
    for b in arr:
        x1 = int(np.clip(np.floor(b[0] * scale), 0, work_w - 1))
        y1 = int(np.clip(np.floor(b[1] * scale), 0, work_h - 1))
        x2 = int(np.clip(np.ceil(b[2] * scale), x1 + 1, work_w))
        y2 = int(np.clip(np.ceil(b[3] * scale), y1 + 1, work_h))
        mask[y1:y2, x1:x2] = True

    vals = mag_orig[mask]
    if vals.size == 0:
        return None, None
    return round(float(np.mean(vals)), 2), round(float(np.percentile(vals, 95)), 2)


def extract_raceway_features(
    boxes_xyxy: np.ndarray,
    curr_bgr: np.ndarray,
    prev_bgr: np.ndarray | None = None,
    optical_flow_max_dim: int = 640,
) -> dict[str, Any]:
    """Extract all pixel space raceway behavioral metrics for one frame."""
    h, w = curr_bgr.shape[:2]
    inlet_idx, thirds = compute_inlet_crowding_index(boxes_xyxy, w)
    entropy = compute_spatial_entropy(boxes_xyxy, w, h)
    surface_share = compute_surface_zone_share(boxes_xyxy, h)
    dispersion = compute_school_dispersion_norm(boxes_xyxy, w, h)
    flow_mean, flow_p95 = compute_box_optical_flow(
        prev_bgr, curr_bgr, boxes_xyxy, working_max_dim=optical_flow_max_dim
    )

    return {
        "coordinate_space": "pixel_space_uncalibrated",
        "inlet_crowding_index": inlet_idx,
        "horizontal_thirds_share": (
            {"left": thirds[0], "center": thirds[1], "right": thirds[2]}
            if thirds is not None
            else None
        ),
        "spatial_entropy": entropy,
        "surface_zone_share": surface_share,
        "school_dispersion_norm": dispersion,
        "optical_flow_mean_px": flow_mean,
        "optical_flow_p95_px": flow_p95,
    }


def summarize_raceway_features(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per frame raceway features for JSON summary reporting."""
    keys = [
        "inlet_crowding_index",
        "spatial_entropy",
        "surface_zone_share",
        "school_dispersion_norm",
        "optical_flow_mean_px",
        "optical_flow_p95_px",
    ]
    out: dict[str, Any] = {
        "coordinate_space": "pixel_space_uncalibrated",
        "depth_calibration_status": "pending_intrinsic_and_stereo_camera_calibration",
        "frame_count": len(rows),
    }
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and r.get(k) != ""]
        if vals:
            out[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "n_valid_frames": len(vals),
            }
        else:
            out[k] = {
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "n_valid_frames": 0,
            }
    return out
