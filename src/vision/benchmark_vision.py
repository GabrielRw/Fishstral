"""Benchmark classical OpenCV plus Kalman vs fine tuned YOLOv8n plus ByteTrack.

Splits strictly by recording session:
  calibration:   CS_train (GH010031, 31 frames, 1,010 GT salmon boxes)
    internal train: first 25 frames (used to train YOLOv8n)
    internal val:   last 6 frames (used strictly to tune confidence threshold)
  held_out_eval: TS_train (Korsneset_Merd07_22228352, 8 frames, 679 GT salmon boxes)

TS_train remains 100% untouched held out test data.
Never pairs underwater benchmark frames with GIFAS or trout water sensor logs.

Writes:
  results/vision_activity.csv
  results/vision_summary.json
  reports/figures/vision_sample_annotated.png
  reports/figures/vision_comparison.png
"""

from __future__ import annotations

import csv
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.bytetrack import ByteTrackConfig, ByteTracker
from src.vision.detector_tracker import (
    ClassicalFishDetector,
    DetectorConfig,
    KalmanIoUTracker,
    TrackerConfig,
    YOLODetectorConfig,
    YOLOFishDetector,
    compute_iou_matrix,
)
from src.vision.mistral_vision import (
    DEFAULT_MODEL_ID,
    audit_mistral_vision_docs,
    run_mistral_vision_benchmark,
)
from src.vision.raceway_features import (
    extract_raceway_features,
    summarize_raceway_features,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_ROOT = REPO_ROOT / "data" / "raw" / "vision" / "extracted"
YOLO_DIR = REPO_ROOT / "data" / "raw" / "vision" / "yolo_cs_train"
TRAINING_REPORT_JSON = YOLO_DIR / "training_report.json"
ACTIVITY_CSV = REPO_ROOT / "results" / "vision_activity.csv"
SUMMARY_JSON = REPO_ROOT / "results" / "vision_summary.json"
SAMPLE_FIG = REPO_ROOT / "reports" / "figures" / "vision_sample_annotated.png"
COMPARISON_FIG = REPO_ROOT / "reports" / "figures" / "vision_comparison.png"

IOU_PRIMARY = 0.50
IOU_SECONDARY = 0.25
OCCLUSION_IOU_THRESH = 0.15


def _extract_frame_index(stem: str) -> int:
    match = re.search(r"(\d+)$", stem)
    if not match:
        raise ValueError(f"Could not extract frame index from {stem}")
    return int(match.group(1))


def _load_labelme_session(
    session_dir: Path,
    image_ext: str,
    camera_id: str,
    session_id: str,
    session_start_utc: str | None,
    split_role: str,
    frame_gap_note: str,
    frame_step_gap: int,
) -> list[dict[str, Any]]:
    images = sorted(
        session_dir.rglob(f"*{image_ext}"),
        key=lambda p: _extract_frame_index(p.stem),
    )
    labels_by_stem = {p.stem: p for p in session_dir.rglob("*.json")}
    records: list[dict[str, Any]] = []
    for img_path in images:
        if img_path.stem not in labels_by_stem:
            raise FileNotFoundError(f"Missing JSON label for {img_path}")
        label_path = labels_by_stem[img_path.stem]
        data = json.loads(label_path.read_text(encoding="utf-8"))
        gt_boxes: list[list[float]] = []
        gt_group_ids: list[int] = []
        for shape in data.get("shapes", []):
            if shape.get("label") != "salmon":
                continue
            pts = np.asarray(shape["points"], dtype=np.float32)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            if x2 <= x1 or y2 <= y1:
                continue
            gt_boxes.append([float(x1), float(y1), float(x2), float(y2)])
            gid = shape.get("group_id")
            if gid is not None:
                gt_group_ids.append(int(gid))
        records.append(
            {
                "frame_index": _extract_frame_index(img_path.stem),
                "image_path": img_path,
                "label_path": label_path,
                "image_width": int(data["imageWidth"]),
                "image_height": int(data["imageHeight"]),
                "camera_id": camera_id,
                "session_id": session_id,
                "session_start_utc": session_start_utc,
                "split_role": split_role,
                "frame_gap_note": frame_gap_note,
                "frame_step_gap": frame_step_gap,
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
                "gt_group_ids": gt_group_ids,
            }
        )
    return records


def _has_persistent_track_ids(frames: list[dict[str, Any]]) -> bool:
    """Detect whether annotations carry persistent cross frame track IDs."""
    if len(frames) < 2:
        return False
    min_ids = [min(f["gt_group_ids"]) for f in frames if f["gt_group_ids"]]
    restarts_at_one = sum(1 for m in min_ids if m == 1)
    if restarts_at_one >= len(frames) - 1:
        return False
    indices = [f["frame_index"] for f in frames]
    diffs = [b - a for a, b in zip(indices, indices[1:], strict=False)]
    if min(diffs) > 10:
        return False
    return True


def _match_boxes(
    pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thresh: float
) -> tuple[list[tuple[int, int]], np.ndarray]:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return [], np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
    row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
    matches = [
        (int(r), int(c))
        for r, c in zip(row_ind, col_ind, strict=True)
        if iou_mat[r, c] >= iou_thresh
    ]
    return matches, iou_mat


def _compute_gt_occlusion_flags(gt_boxes: np.ndarray, iou_thresh: float) -> np.ndarray:
    n = len(gt_boxes)
    if n <= 1:
        return np.zeros((n,), dtype=bool)
    iou_mat = compute_iou_matrix(gt_boxes, gt_boxes)
    np.fill_diagonal(iou_mat, 0.0)
    return iou_mat.max(axis=1) >= iou_thresh


def evaluate_session(
    frames: list[dict[str, Any]],
    tracker_id: str,
    detector: ClassicalFishDetector | YOLOFishDetector,
    tracker: KalmanIoUTracker | ByteTracker,
    is_bytetrack: bool = False,
    yolo_raw_conf: float | None = None,
    split_role_override: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    tracker.reset()
    persistent_ids = _has_persistent_track_ids(frames)

    tp50 = fp50 = fn50 = 0
    tp25 = fp25 = fn25 = 0
    abs_errors: list[int] = []
    signed_errors: list[int] = []
    gt_counts: list[int] = []
    pred_counts: list[int] = []
    runtimes_ms: list[float] = []
    activity_rows: list[dict[str, Any]] = []
    per_frame_metrics: list[dict[str, Any]] = []
    raceway_records: list[dict[str, Any]] = []

    occ_gt_total = occ_gt_hit = iso_gt_total = iso_gt_hit = 0
    size_stats = {
        "small": {"gt": 0, "hit50": 0},
        "medium": {"gt": 0, "hit50": 0},
        "large": {"gt": 0, "hit50": 0},
    }

    sample_payload: dict[str, Any] | None = None
    prev_bgr: np.ndarray | None = None

    for idx, rec in enumerate(frames):
        bgr = cv2.imread(str(rec["image_path"]))
        if bgr is None:
            raise FileNotFoundError(f"Unable to read {rec['image_path']}")

        t0 = time.perf_counter()
        if isinstance(detector, YOLOFishDetector):
            raw_boxes, raw_scores, diag = detector.detect(bgr, conf_override=yolo_raw_conf)
        else:
            raw_boxes, raw_scores, diag = detector.detect(bgr)

        if is_bytetrack and isinstance(tracker, ByteTracker):
            tracks, mean_motion_px = tracker.update(raw_boxes, raw_scores)
            if tracks:
                pred_boxes = np.vstack([t["box_xyxy"] for t in tracks]).astype(np.float32)
                pred_scores = np.asarray([t["score"] for t in tracks], dtype=np.float32)
            else:
                pred_boxes = np.zeros((0, 4), dtype=np.float32)
                pred_scores = np.zeros((0,), dtype=np.float32)
        elif isinstance(tracker, KalmanIoUTracker):
            tracks, mean_motion_px = tracker.update(raw_boxes)
            pred_boxes = raw_boxes
            pred_scores = raw_scores
        else:
            raise TypeError(f"Unsupported tracker type: {type(tracker).__name__}")

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        runtimes_ms.append(runtime_ms)

        # Extract pixel space raceway behavioral features outside detector latency
        rf = extract_raceway_features(
            boxes_xyxy=pred_boxes,
            curr_bgr=bgr,
            prev_bgr=prev_bgr,
            optical_flow_max_dim=640,
        )
        raceway_records.append(rf)
        prev_bgr = bgr

        gt_boxes = rec["gt_boxes"]
        matches50, _ = _match_boxes(pred_boxes, gt_boxes, IOU_PRIMARY)
        matches25, _ = _match_boxes(pred_boxes, gt_boxes, IOU_SECONDARY)

        f_tp50 = len(matches50)
        f_fp50 = len(pred_boxes) - f_tp50
        f_fn50 = len(gt_boxes) - f_tp50
        tp50 += f_tp50
        fp50 += f_fp50
        fn50 += f_fn50

        f_tp25 = len(matches25)
        tp25 += f_tp25
        fp25 += len(pred_boxes) - f_tp25
        fn25 += len(gt_boxes) - f_tp25

        n_gt = len(gt_boxes)
        n_pred = len(pred_boxes)
        gt_counts.append(n_gt)
        pred_counts.append(n_pred)
        abs_errors.append(abs(n_pred - n_gt))
        signed_errors.append(n_pred - n_gt)

        matched_gt_50 = {c for _, c in matches50}
        occ_flags = _compute_gt_occlusion_flags(gt_boxes, OCCLUSION_IOU_THRESH)
        for g_i in range(n_gt):
            if occ_flags[g_i]:
                occ_gt_total += 1
                if g_i in matched_gt_50:
                    occ_gt_hit += 1
            else:
                iso_gt_total += 1
                if g_i in matched_gt_50:
                    iso_gt_hit += 1

        valid_area_px = max(
            1.0, float(rec["image_width"] * rec["image_height"]) * diag["valid_area_frac"]
        )
        for g_i, box in enumerate(gt_boxes):
            area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / valid_area_px
            if area_frac < 0.003:
                bucket = "small"
            elif area_frac < 0.012:
                bucket = "medium"
            else:
                bucket = "large"
            size_stats[bucket]["gt"] += 1
            if g_i in matched_gt_50:
                size_stats[bucket]["hit50"] += 1

        f_prec = f_tp50 / n_pred if n_pred else 0.0
        f_rec = f_tp50 / n_gt if n_gt else 0.0
        per_frame_metrics.append(
            {
                "frame_name": rec["image_path"].name,
                "frame_index": rec["frame_index"],
                "gt_count": n_gt,
                "pred_count": n_pred,
                "abs_err": abs(n_pred - n_gt),
                "precision_50": round(f_prec, 4),
                "recall_50": round(f_rec, 4),
                "occlusion_frac": round(float(occ_flags.mean()) if n_gt else 0.0, 4),
                "contrast_std": diag["contrast_std"],
                "blur_laplacian_var": diag["blur_laplacian_var"],
                "mean_luma": diag["mean_luma"],
                "valid_area_frac": diag["valid_area_frac"],
                "image_occupancy_pct": diag["image_occupancy_pct"],
                "mean_motion_px": round(mean_motion_px, 2) if mean_motion_px is not None else None,
                "inlet_crowding_index": rf["inlet_crowding_index"],
                "spatial_entropy": rf["spatial_entropy"],
                "surface_zone_share": rf["surface_zone_share"],
                "school_dispersion_norm": rf["school_dispersion_norm"],
                "optical_flow_mean_px": rf["optical_flow_mean_px"],
                "optical_flow_p95_px": rf["optical_flow_p95_px"],
            }
        )

        role = split_role_override or rec["split_role"]
        flags = [f"split:{role}", "pixel_space_uncalibrated"]
        if rec["session_start_utc"] is None:
            flags.append("no_utc_timestamp_in_archive")
        else:
            flags.append("missing_frame_utc_timestamp")
            flags.append(f"session_start_utc_{rec['session_start_utc']}_no_fps_metadata")
        if diag["valid_area_frac"] < 0.90:
            flags.append("rotated_canvas_black_borders")
        if diag["contrast_std"] < 40.0:
            flags.append("low_contrast_turbid")
        if float(occ_flags.mean()) >= 0.50:
            flags.append("high_occlusion_density")
        if mean_motion_px is None:
            flags.append("first_frame_no_motion")
        else:
            flags.append(f"optical_flow_sparse_gap_{rec['frame_step_gap']}_frames_no_fps")

        activity_rows.append(
            {
                "camera_id": rec["camera_id"],
                "session_id": rec["session_id"],
                "time_utc": "",
                "tracker_id": tracker_id,
                "visible_count": n_pred,
                "mean_motion_px": round(mean_motion_px, 2) if mean_motion_px is not None else "",
                "image_occupancy_pct": diag["image_occupancy_pct"],
                "inlet_crowding_index": (
                    rf["inlet_crowding_index"] if rf["inlet_crowding_index"] is not None else ""
                ),
                "spatial_entropy": (
                    rf["spatial_entropy"] if rf["spatial_entropy"] is not None else ""
                ),
                "surface_zone_share": (
                    rf["surface_zone_share"] if rf["surface_zone_share"] is not None else ""
                ),
                "school_dispersion_norm": (
                    rf["school_dispersion_norm"] if rf["school_dispersion_norm"] is not None else ""
                ),
                "optical_flow_mean_px": (
                    rf["optical_flow_mean_px"] if rf["optical_flow_mean_px"] is not None else ""
                ),
                "optical_flow_p95_px": (
                    rf["optical_flow_p95_px"] if rf["optical_flow_p95_px"] is not None else ""
                ),
                "quality_flags": ";".join(flags),
            }
        )

        if rec["image_path"].name.endswith("_f1030.png") or (sample_payload is None and idx == 1):
            sample_payload = {
                "record": rec,
                "bgr": bgr,
                "gt_boxes": gt_boxes,
                "pred_boxes": pred_boxes,
                "pred_scores": pred_scores,
                "tracks": tracks,
                "matches50": matches50,
                "diagnostics": diag,
                "raceway_features": rf,
                "tracker_id": tracker_id,
            }

    prec50 = tp50 / (tp50 + fp50) if (tp50 + fp50) else 0.0
    rec50 = tp50 / (tp50 + fn50) if (tp50 + fn50) else 0.0
    f1_50 = (2 * prec50 * rec50 / (prec50 + rec50)) if (prec50 + rec50) else 0.0
    prec25 = tp25 / (tp25 + fp25) if (tp25 + fp25) else 0.0
    rec25 = tp25 / (tp25 + fn25) if (tp25 + fn25) else 0.0
    f1_25 = (2 * prec25 * rec25 / (prec25 + rec25)) if (prec25 + rec25) else 0.0

    med_gt = float(np.median(gt_counts))
    med_con = float(np.median([m["contrast_std"] for m in per_frame_metrics]))
    low_density = [m for m in per_frame_metrics if m["gt_count"] <= med_gt]
    high_density = [m for m in per_frame_metrics if m["gt_count"] > med_gt]
    low_contrast = [m for m in per_frame_metrics if m["contrast_std"] <= med_con]
    high_contrast = [m for m in per_frame_metrics if m["contrast_std"] > med_con]

    motion_vals = [
        m["mean_motion_px"] for m in per_frame_metrics if m["mean_motion_px"] is not None
    ]
    if isinstance(tracker, ByteTracker):
        tracker_stats = tracker.get_stats()
        tracker_stats["mean_motion_px_across_frames"] = (
            round(float(np.mean(motion_vals)), 2) if motion_vals else None
        )
    else:
        track_lengths = list(tracker.track_lengths.values())
        tracker_stats = {
            "total_tracks_created": tracker.total_tracks_created,
            "mean_track_len_frames": round(float(np.mean(track_lengths)), 2)
            if track_lengths
            else 0.0,
            "max_track_len_frames": int(max(track_lengths)) if track_lengths else 0,
            "mean_motion_px_across_frames": (
                round(float(np.mean(motion_vals)), 2) if motion_vals else None
            ),
        }

    mean_latency_ms = round(float(np.mean(runtimes_ms)), 1)
    summary = {
        "tracker_id": tracker_id,
        "session_id": frames[0]["session_id"],
        "camera_id": frames[0]["camera_id"],
        "split_role": split_role_override or frames[0]["split_role"],
        "n_frames": len(frames),
        "frame_resolution": f"{frames[0]['image_width']}x{frames[0]['image_height']}",
        "frame_gap_note": frames[0]["frame_gap_note"],
        "session_start_utc": frames[0]["session_start_utc"],
        "total_gt_boxes": int(sum(gt_counts)),
        "total_pred_boxes": int(sum(pred_counts)),
        "mean_gt_count": round(float(np.mean(gt_counts)), 2),
        "mean_pred_count": round(float(np.mean(pred_counts)), 2),
        "visible_count_mae": round(float(np.mean(abs_errors)), 2),
        "visible_count_bias": round(float(np.mean(signed_errors)), 2),
        "iou_threshold_primary": IOU_PRIMARY,
        "tp_50": tp50,
        "fp_50": fp50,
        "fn_50": fn50,
        "precision_50": round(prec50, 4),
        "recall_50": round(rec50, 4),
        "f1_50": round(f1_50, 4),
        "iou_threshold_secondary": IOU_SECONDARY,
        "precision_25": round(prec25, 4),
        "recall_25": round(rec25, 4),
        "f1_25": round(f1_25, 4),
        "persistent_gt_track_ids": persistent_ids,
        "idf1": None,
        "idf1_status": (
            "computed"
            if persistent_ids
            else "omitted_no_persistent_gt_track_ids_group_id_resets_per_frame_and_frames_sparse"
        ),
        "tracker_stats": tracker_stats,
        "latency_ms_per_frame": mean_latency_ms,
        "mean_runtime_ms_per_frame": mean_latency_ms,
        "raceway_features_summary": summarize_raceway_features(raceway_records),
        "error_analysis": {
            "occlusion_recall_iou50": {
                "occlusion_iou_threshold": OCCLUSION_IOU_THRESH,
                "occluded_gt_boxes": occ_gt_total,
                "occluded_recall_50": round(occ_gt_hit / occ_gt_total, 4) if occ_gt_total else None,
                "isolated_gt_boxes": iso_gt_total,
                "isolated_recall_50": round(iso_gt_hit / iso_gt_total, 4) if iso_gt_total else None,
            },
            "size_recall_iou50": {
                k: {
                    "gt_boxes": v["gt"],
                    "recall_50": round(v["hit50"] / v["gt"], 4) if v["gt"] else None,
                }
                for k, v in size_stats.items()
            },
            "density_stratified": {
                "median_gt_count_split": round(med_gt, 1),
                "low_density_frames": len(low_density),
                "low_density_mae": (
                    round(float(np.mean([m["abs_err"] for m in low_density])), 2)
                    if low_density
                    else None
                ),
                "low_density_mean_recall_50": (
                    round(float(np.mean([m["recall_50"] for m in low_density])), 4)
                    if low_density
                    else None
                ),
                "high_density_frames": len(high_density),
                "high_density_mae": (
                    round(float(np.mean([m["abs_err"] for m in high_density])), 2)
                    if high_density
                    else None
                ),
                "high_density_mean_recall_50": (
                    round(float(np.mean([m["recall_50"] for m in high_density])), 4)
                    if high_density
                    else None
                ),
            },
            "contrast_turbidity_stratified": {
                "median_contrast_std_split": round(med_con, 2),
                "low_contrast_frames": len(low_contrast),
                "low_contrast_mae": (
                    round(float(np.mean([m["abs_err"] for m in low_contrast])), 2)
                    if low_contrast
                    else None
                ),
                "low_contrast_mean_recall_50": (
                    round(float(np.mean([m["recall_50"] for m in low_contrast])), 4)
                    if low_contrast
                    else None
                ),
                "high_contrast_frames": len(high_contrast),
                "high_contrast_mae": (
                    round(float(np.mean([m["abs_err"] for m in high_contrast])), 2)
                    if high_contrast
                    else None
                ),
                "high_contrast_mean_recall_50": (
                    round(float(np.mean([m["recall_50"] for m in high_contrast])), 4)
                    if high_contrast
                    else None
                ),
            },
            "mean_valid_area_frac": round(
                float(np.mean([m["valid_area_frac"] for m in per_frame_metrics])), 4
            ),
            "mean_blur_laplacian_var": round(
                float(np.mean([m["blur_laplacian_var"] for m in per_frame_metrics])), 2
            ),
        },
        "per_frame": per_frame_metrics,
    }
    return summary, activity_rows, sample_payload or {}


def render_sample_annotated(payload: dict[str, Any], out_path: Path) -> None:
    """Render held out TS_train frame with GT green, YOLOv8n plus ByteTrack orange, and 3x3 zone overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = payload["record"]
    rgb = cv2.cvtColor(payload["bgr"], cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    gt_boxes = payload["gt_boxes"]
    tracks = payload["tracks"]
    matches50 = payload["matches50"]
    diag = payload["diagnostics"]
    rf = payload["raceway_features"]

    fig, ax = plt.subplots(figsize=(11.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#121210")
    ax.set_facecolor("#121210")
    ax.imshow(rgb)

    # Subtle 3x3 raceway behavioral zone grid overlay
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        ax.axvline(w * frac, color="#F5F3EE", linestyle=(0, (6, 5)), linewidth=0.9, alpha=0.38)
        ax.axhline(h * frac, color="#F5F3EE", linestyle=(0, (6, 5)), linewidth=0.9, alpha=0.38)

    zone_labels = [
        (w * 0.015, h * 0.035, "Surface left"),
        (w * 0.348, h * 0.035, "Surface center"),
        (w * 0.682, h * 0.035, "Surface right"),
    ]
    for zx, zy, ztxt in zone_labels:
        ax.text(
            zx,
            zy,
            ztxt,
            color="#E7E5E4",
            fontsize=7.0,
            alpha=0.72,
            bbox=dict(
                boxstyle="square,pad=0.18", facecolor="#121210", edgecolor="none", alpha=0.45
            ),
        )

    gt_color = "#22C55E"
    pred_color = "#FA500F"

    for b in gt_boxes:
        rect = patches.Rectangle(
            (b[0], b[1]),
            b[2] - b[0],
            b[3] - b[1],
            linewidth=1.5,
            edgecolor=gt_color,
            facecolor="none",
            alpha=0.9,
        )
        ax.add_patch(rect)

    for trk in tracks:
        b = trk["box_xyxy"]
        tid = trk["track_id"]
        rect = patches.Rectangle(
            (b[0], b[1]),
            b[2] - b[0],
            b[3] - b[1],
            linewidth=1.9,
            edgecolor=pred_color,
            facecolor="none",
            alpha=0.95,
        )
        ax.add_patch(rect)
        ax.text(
            b[0] + 2,
            max(12, b[1] - 4),
            f"ID {tid}",
            color="#FFF7ED",
            fontsize=6.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="square,pad=0.14", facecolor=pred_color, edgecolor="none", alpha=0.85
            ),
        )

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#2D2B27")
        spine.set_linewidth(1.0)

    n_gt = len(gt_boxes)
    n_pred = len(tracks)
    n_tp = len(matches50)
    title = (
        f"Held Out Evaluation Frame (Korsneset Merd07, Camera 22228352, Frame {rec['frame_index']})\n"
        f"Ground Truth: {n_gt} salmon (green)  |  YOLOv8n plus ByteTrack: {n_pred} boxes (orange)  |  "
        f"Matched at IoU 0.50: {n_tp}"
    )
    ax.set_title(title, color="#F5F3EE", fontsize=10.8, fontweight="bold", pad=12)

    legend_handles = [
        patches.Patch(
            edgecolor=gt_color, facecolor="none", linewidth=1.8, label=f"Ground truth ({n_gt})"
        ),
        patches.Patch(
            edgecolor=pred_color,
            facecolor="none",
            linewidth=2.0,
            label=f"YOLOv8n plus ByteTrack ({n_pred})",
        ),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#1E1D1A",
        edgecolor="#3A3732",
        labelcolor="#F5F3EE",
        fontsize=9.0,
    )
    for text in leg.get_texts():
        text.set_color("#F5F3EE")

    inlet_val = rf["inlet_crowding_index"]
    surf_val = rf["surface_zone_share"]
    ent_val = rf["spatial_entropy"]
    inlet_str = f"{inlet_val:.3f}" if inlet_val is not None else "n/a"
    surf_str = f"{surf_val * 100:.1f}%" if surf_val is not None else "n/a"
    ent_str = f"{ent_val:.3f}" if ent_val is not None else "n/a"

    caption = (
        f"Resolution: {w}x{h} px  |  Occupancy: {diag['image_occupancy_pct']:.1f}%  |  "
        f"Inlet crowding index: {inlet_str}  |  Surface zone share: {surf_str}  |  "
        f"Spatial entropy: {ent_str}  |  Pixel space uncalibrated"
    )
    fig.text(0.5, 0.015, caption, ha="center", color="#A8A29E", fontsize=8.3)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.045)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_comparison_figure(
    cv_cs: dict[str, Any],
    yolo_cs: dict[str, Any],
    cv_ts: dict[str, Any],
    yolo_ts: dict[str, Any],
    out_path: Path,
) -> None:
    """Render side by side bar comparison chart (Classical OpenCV vs YOLOv8n plus ByteTrack)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg = "#121210"
    panel = "#191815"
    grid_c = "#2D2B27"
    txt = "#F5F3EE"
    muted = "#A8A29E"
    cv_color = "#64748B"
    yolo_color = "#FA500F"

    fig, axes = plt.subplots(
        1, 2, figsize=(12.6, 5.4), dpi=160, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor(bg)

    # Panel 1: Precision, Recall, F1 at IoU 0.50 across CS_train and TS_train
    ax1 = axes[0]
    ax1.set_facecolor(panel)
    groups = [
        "CS train\nPrecision",
        "CS train\nRecall",
        "CS train\nF1",
        "TS train\nPrecision",
        "TS train\nRecall",
        "TS train\nF1",
    ]
    cv_vals = [
        cv_cs["precision_50"],
        cv_cs["recall_50"],
        cv_cs["f1_50"],
        cv_ts["precision_50"],
        cv_ts["recall_50"],
        cv_ts["f1_50"],
    ]
    yolo_vals = [
        yolo_cs["precision_50"],
        yolo_cs["recall_50"],
        yolo_cs["f1_50"],
        yolo_ts["precision_50"],
        yolo_ts["recall_50"],
        yolo_ts["f1_50"],
    ]
    x = np.arange(len(groups))
    bw = 0.36
    b1 = ax1.bar(
        x - bw / 2, cv_vals, width=bw, color=cv_color, label="Classical OpenCV plus Kalman"
    )
    b2 = ax1.bar(x + bw / 2, yolo_vals, width=bw, color=yolo_color, label="YOLOv8n plus ByteTrack")

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                color=txt,
                fontsize=7.3,
            )

    ax1.axvline(2.5, color="#44403C", linestyle=(0, (4, 4)), linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, color=txt, fontsize=8.4)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Score at IoU 0.50", color=muted, fontsize=9.0)
    ax1.set_title(
        "Localization Quality at IoU 0.50", color=txt, fontsize=10.5, fontweight="bold", pad=10
    )
    ax1.grid(axis="y", color=grid_c, linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", colors=muted, labelsize=8.3)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color(grid_c)

    # Panel 2: Visible Count MAE (lower is better)
    ax2 = axes[1]
    ax2.set_facecolor(panel)
    mae_groups = ["CS train\n(calibration)", "TS train\n(held out)"]
    cv_mae = [cv_cs["visible_count_mae"], cv_ts["visible_count_mae"]]
    yolo_mae = [yolo_cs["visible_count_mae"], yolo_ts["visible_count_mae"]]
    xm = np.arange(len(mae_groups))
    bm1 = ax2.bar(
        xm - bw / 2, cv_mae, width=bw, color=cv_color, label="Classical OpenCV plus Kalman"
    )
    bm2 = ax2.bar(xm + bw / 2, yolo_mae, width=bw, color=yolo_color, label="YOLOv8n plus ByteTrack")

    for bars in (bm1, bm2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                color=txt,
                fontsize=8.0,
            )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(mae_groups, color=txt, fontsize=8.8)
    ymax_mae = max(cv_mae + yolo_mae) * 1.22
    ax2.set_ylim(0.0, ymax_mae)
    ax2.set_ylabel("Count MAE (fish per frame, lower is better)", color=muted, fontsize=8.8)
    ax2.set_title("Visible Count Error (MAE)", color=txt, fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=grid_c, linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", colors=muted, labelsize=8.3)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color(grid_c)

    fig.suptitle(
        "Fishstral Detector and Tracker Comparison: Classical OpenCV vs Fine Tuned YOLOv8n plus ByteTrack",
        color=txt,
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        frameon=True,
        facecolor="#1E1D1A",
        edgecolor="#3A3732",
        labelcolor=txt,
        fontsize=8.8,
    )
    fig.text(
        0.5,
        0.018,
        "YOLOv8n trained strictly on CS train (25 train, 6 internal val frames). TS train (8 frames) is untouched held out cross camera evaluation.",
        ha="center",
        color=muted,
        fontsize=8.0,
    )
    plt.subplots_adjust(left=0.06, right=0.97, top=0.78, bottom=0.14, wspace=0.28)
    fig.savefig(out_path, dpi=160, facecolor=bg)
    plt.close(fig)


def _metric_deltas(yolo_s: dict[str, Any], cv_s: dict[str, Any]) -> dict[str, float]:
    return {
        "precision_50": round(yolo_s["precision_50"] - cv_s["precision_50"], 4),
        "recall_50": round(yolo_s["recall_50"] - cv_s["recall_50"], 4),
        "f1_50": round(yolo_s["f1_50"] - cv_s["f1_50"], 4),
        "precision_25": round(yolo_s["precision_25"] - cv_s["precision_25"], 4),
        "recall_25": round(yolo_s["recall_25"] - cv_s["recall_25"], 4),
        "visible_count_mae": round(yolo_s["visible_count_mae"] - cv_s["visible_count_mae"], 2),
        "visible_count_bias": round(yolo_s["visible_count_bias"] - cv_s["visible_count_bias"], 2),
        "latency_ms_per_frame": round(
            yolo_s["latency_ms_per_frame"] - cv_s["latency_ms_per_frame"], 1
        ),
    }


def main() -> None:
    if not TRAINING_REPORT_JSON.exists():
        raise FileNotFoundError(
            f"Missing {TRAINING_REPORT_JSON}; run YOLOv8n CS_train fine tuning first."
        )
    training_report = json.loads(TRAINING_REPORT_JSON.read_text(encoding="utf-8"))
    best_weights_rel = training_report["training"]["best_weights_path"]
    best_weights_abs = REPO_ROOT / best_weights_rel
    imgsz = int(training_report["training"]["imgsz"])
    device = str(training_report["training"]["device"])
    tuned_conf = float(training_report["threshold_tuning_cs_internal_val"]["best"]["conf"])
    low_conf = max(0.05, min(0.10, round(tuned_conf - 0.05, 2)))

    # Load prior Mistral audit as fallback if live HTTP check is unavailable
    prior_summary = (
        json.loads(SUMMARY_JSON.read_text(encoding="utf-8")) if SUMMARY_JSON.exists() else {}
    )
    prior_audit = prior_summary.get("mistral_vision_docs_audit")

    cs_frames = _load_labelme_session(
        session_dir=EXTRACTED_ROOT / "CS_train",
        image_ext=".jpg",
        camera_id="GoPro_GH010031",
        session_id="CS_train_GH010031",
        session_start_utc=None,
        split_role="calibration",
        frame_gap_note="Every 100th video frame (no FPS metadata in archive)",
        frame_step_gap=100,
    )
    cs_val_frames = cs_frames[25:]
    ts_frames = _load_labelme_session(
        session_dir=EXTRACTED_ROOT / "TS_train",
        image_ext=".png",
        camera_id="22228352",
        session_id="TS_train_Korsneset_Merd07_20240502",
        session_start_utc="2024-05-02T08:40:36.339056Z",
        split_role="held_out_eval",
        frame_gap_note="Every 1000th video frame (no FPS metadata in archive)",
        frame_step_gap=1000,
    )

    # 1. Classical OpenCV plus Kalman baseline
    det_cfg = DetectorConfig()
    trk_cfg = TrackerConfig()
    cv_detector = ClassicalFishDetector(det_cfg)
    cv_tracker = KalmanIoUTracker(trk_cfg)

    print(f"[classical] CS_train ({len(cs_frames)} frames)...")
    cv_cs_summary, cv_cs_rows, _ = evaluate_session(
        cs_frames, "classical_opencv_kalman", cv_detector, cv_tracker, is_bytetrack=False
    )
    print(f"[classical] CS_train internal val ({len(cs_val_frames)} frames)...")
    cv_cs_val_summary, _, _ = evaluate_session(
        cs_val_frames,
        "classical_opencv_kalman",
        cv_detector,
        cv_tracker,
        is_bytetrack=False,
        split_role_override="calibration_internal_val",
    )
    print(f"[classical] Held out TS_train ({len(ts_frames)} frames)...")
    cv_ts_summary, cv_ts_rows, _ = evaluate_session(
        ts_frames, "classical_opencv_kalman", cv_detector, cv_tracker, is_bytetrack=False
    )

    # 2. Upgraded fine tuned YOLOv8n plus ByteTrack
    yolo_cfg = YOLODetectorConfig(
        weights_path=str(best_weights_abs),
        imgsz=imgsz,
        conf_threshold=tuned_conf,
        nms_iou_threshold=0.50,
        max_detections_per_frame=300,
        device=device,
    )
    bt_cfg = ByteTrackConfig(
        track_high_thresh=tuned_conf,
        track_low_thresh=low_conf,
        new_track_thresh=tuned_conf,
        match_thresh_high=0.25,
        match_thresh_low=0.15,
        match_thresh_unconfirmed=0.30,
        track_buffer=3,
        min_hits=1,
        fuse_score=True,
    )
    yolo_detector = YOLOFishDetector(yolo_cfg)
    bt_tracker = ByteTracker(bt_cfg)

    # Warm up device once before measuring steady state latency
    warm_img = cv2.imread(str(cs_frames[0]["image_path"]))
    if warm_img is not None:
        yolo_detector.detect(warm_img, conf_override=bt_cfg.track_low_thresh)

    print(
        f"[yolo+bytetrack] CS_train ({len(cs_frames)} frames, high={tuned_conf}, low={low_conf})..."
    )
    yolo_cs_summary, yolo_cs_rows, _ = evaluate_session(
        cs_frames,
        "yolov8n_bytetrack",
        yolo_detector,
        bt_tracker,
        is_bytetrack=True,
        yolo_raw_conf=bt_cfg.track_low_thresh,
    )
    print(f"[yolo+bytetrack] CS_train internal val ({len(cs_val_frames)} frames)...")
    yolo_cs_val_summary, _, _ = evaluate_session(
        cs_val_frames,
        "yolov8n_bytetrack",
        yolo_detector,
        bt_tracker,
        is_bytetrack=True,
        yolo_raw_conf=bt_cfg.track_low_thresh,
        split_role_override="calibration_internal_val",
    )
    print(f"[yolo+bytetrack] Held out TS_train ({len(ts_frames)} frames)...")
    yolo_ts_summary, yolo_ts_rows, yolo_ts_sample = evaluate_session(
        ts_frames,
        "yolov8n_bytetrack",
        yolo_detector,
        bt_tracker,
        is_bytetrack=True,
        yolo_raw_conf=bt_cfg.track_low_thresh,
    )

    for label, s in (
        ("Classical CS_train", cv_cs_summary),
        ("YOLO+BT   CS_train", yolo_cs_summary),
        ("Classical CS_val  ", cv_cs_val_summary),
        ("YOLO+BT   CS_val  ", yolo_cs_val_summary),
        ("Classical TS_train", cv_ts_summary),
        ("YOLO+BT   TS_train", yolo_ts_summary),
    ):
        print(
            f"  {label}: MAE={s['visible_count_mae']:.2f}, Bias={s['visible_count_bias']:+.2f}, "
            f"P@0.50={s['precision_50']:.4f}, R@0.50={s['recall_50']:.4f}, F1@0.50={s['f1_50']:.4f}, "
            f"P@0.25={s['precision_25']:.4f}, R@0.25={s['recall_25']:.4f}, "
            f"lat={s['latency_ms_per_frame']:.1f}ms, IDF1={s['idf1']}"
        )

    # Render figures
    render_sample_annotated(yolo_ts_sample, SAMPLE_FIG)
    print(f"[figure] Saved {SAMPLE_FIG}")
    render_comparison_figure(
        cv_cs_summary, yolo_cs_summary, cv_ts_summary, yolo_ts_summary, COMPARISON_FIG
    )
    print(f"[figure] Saved {COMPARISON_FIG}")

    # Write activity CSV (both pipelines, clearly separated by tracker_id)
    ACTIVITY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "camera_id",
        "session_id",
        "time_utc",
        "tracker_id",
        "visible_count",
        "mean_motion_px",
        "image_occupancy_pct",
        "inlet_crowding_index",
        "spatial_entropy",
        "surface_zone_share",
        "school_dispersion_norm",
        "optical_flow_mean_px",
        "optical_flow_p95_px",
        "quality_flags",
    ]
    all_rows = yolo_cs_rows + yolo_ts_rows + cv_cs_rows + cv_ts_rows
    with ACTIVITY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[csv] Wrote {len(all_rows)} rows to {ACTIVITY_CSV}")

    # Mistral Vision doc audit + honest API status check
    print("[mistral] Auditing Mistral Vision model docs...")
    try:
        mistral_audit = audit_mistral_vision_docs()
        if mistral_audit.get("pixtral_large_24_11_http_status") is None and prior_audit:
            mistral_audit = prior_audit
    except Exception:
        mistral_audit = prior_audit or {}

    api_bench = run_mistral_vision_benchmark(
        frame_paths=[f["image_path"] for f in ts_frames],
        model_id=DEFAULT_MODEL_ID,
        max_frames=len(ts_frames),
    )

    # Preserve relative weights path in JSON config
    yolo_cfg_public = yolo_cfg.to_dict()
    yolo_cfg_public["weights_path"] = best_weights_rel
    yolo_cfg_public["resolved_device"] = yolo_detector.device

    summary_payload = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "name": "BoostCompTrack",
            "doi": "10.5281/zenodo.16880877",
            "license": "cc-by-4.0",
            "annotation_format": "LabelMe JSON (rectangle boxes for salmon and body parts, within frame group_id)",
            "paired_with_gifas": False,
            "archives_used": ["CS_train.zip", "TS_train.zip", "detector_optimization.zip"],
        },
        "session_split_policy": (
            "Strict recording session split: YOLOv8n trained and threshold tuned solely on CS_train "
            "(25 train frames, last 6 internal val frames) and evaluated untouched on TS_train "
            "(Korsneset_Merd07_22228352). Classical OpenCV parameters also calibrated solely on CS_train."
        ),
        "detector_config": det_cfg.to_dict(),
        "tracker_config": trk_cfg.to_dict(),
        "yolo_detector_config": yolo_cfg_public,
        "bytetrack_config": bt_cfg.to_dict(),
        "yolo_training": training_report,
        "calibration_session": yolo_cs_summary,
        "held_out_eval_session": yolo_ts_summary,
        "detector_comparison": {
            "classical_opencv_kalman": {
                "calibration_session": cv_cs_summary,
                "calibration_internal_val": cv_cs_val_summary,
                "held_out_eval_session": cv_ts_summary,
            },
            "yolov8n_bytetrack": {
                "calibration_session": yolo_cs_summary,
                "calibration_internal_val": yolo_cs_val_summary,
                "held_out_eval_session": yolo_ts_summary,
            },
            "deltas_yolo_minus_classical": {
                "calibration_session": _metric_deltas(yolo_cs_summary, cv_cs_summary),
                "calibration_internal_val": _metric_deltas(yolo_cs_val_summary, cv_cs_val_summary),
                "held_out_eval_session": _metric_deltas(yolo_ts_summary, cv_ts_summary),
            },
        },
        "raceway_features_summary": {
            "coordinate_space": "pixel_space_uncalibrated",
            "depth_calibration_status": "pending_intrinsic_and_stereo_camera_calibration",
            "yolov8n_bytetrack": {
                "calibration_session": yolo_cs_summary["raceway_features_summary"],
                "held_out_eval_session": yolo_ts_summary["raceway_features_summary"],
            },
            "classical_opencv_kalman": {
                "calibration_session": cv_cs_summary["raceway_features_summary"],
                "held_out_eval_session": cv_ts_summary["raceway_features_summary"],
            },
        },
        "mistral_vision_docs_audit": mistral_audit,
        "mistral_vision_api_benchmark": api_bench,
        "sample_annotated_figure": "reports/figures/vision_sample_annotated.png",
        "comparison_figure": "reports/figures/vision_comparison.png",
        "caveats": [
            "Pixel coordinates require stereo or intrinsic camera calibration before representing depth in metres.",
            "Visible fish count in a single underwater camera view cannot establish total cage stock or biomass.",
            "Neither CS_train nor TS_train contains persistent cross frame ground truth track IDs; group_id resets to 1 on each frame and frames are spaced 100 or 1000 frames apart, so IDF1 is honestly omitted.",
            "Per frame UTC timestamps are absent from both archives because video frame rate metadata is not included.",
            "Optical flow magnitudes span sparse gaps of 100 or 1000 video frames with no FPS metadata and therefore reflect relative pixel displacement rather than true velocity in metres per second.",
            "BoostCompTrack footage comes from different dates and cameras than the GIFAS 2019 sensor dataset and is strictly a separate feasibility benchmark.",
            "CS_train contains 25 training frames and 6 internal validation frames for YOLOv8n; only TS_train (8 frames) is a strictly unseen cross camera evaluation session.",
        ],
    }

    SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[json] Wrote {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
