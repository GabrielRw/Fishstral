"""Benchmark classical OpenCV detector/tracker and Mistral Vision status on BoostCompTrack.

Splits strictly by recording session:
  calibration:   CS_train (GH010031, 31 frames, 1,010 GT salmon boxes)
  held_out_eval: TS_train (Korsneset_Merd07_22228352, 8 frames, 679 GT salmon boxes)

Never pairs underwater benchmark frames with GIFAS sensor readings.
Writes:
  results/vision_activity.csv
  results/vision_summary.json
  reports/figures/vision_sample_annotated.png
"""

from __future__ import annotations

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.detector_tracker import (
    ClassicalFishDetector,
    DetectorConfig,
    KalmanIoUTracker,
    TrackerConfig,
    compute_iou_matrix,
)
from src.vision.mistral_vision import (
    DEFAULT_MODEL_ID,
    audit_mistral_vision_docs,
    run_mistral_vision_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_ROOT = REPO_ROOT / "data" / "raw" / "vision" / "extracted"
ACTIVITY_CSV = REPO_ROOT / "results" / "vision_activity.csv"
SUMMARY_JSON = REPO_ROOT / "results" / "vision_summary.json"
SAMPLE_FIG = REPO_ROOT / "reports" / "figures" / "vision_sample_annotated.png"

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
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
                "gt_group_ids": gt_group_ids,
            }
        )
    return records


def _has_persistent_track_ids(frames: list[dict[str, Any]]) -> bool:
    """Detect whether annotations carry persistent cross frame track IDs.

    LabelMe exports reset group_id starting at 1 on every frame to group body
    parts belonging to the same fish within that frame. Sparse frame spacing
    (100 or 1000 frames apart) also precludes cross frame identity continuity.
    """
    if len(frames) < 2:
        return False
    min_ids = [min(f["gt_group_ids"]) for f in frames if f["gt_group_ids"]]
    restarts_at_one = sum(1 for m in min_ids if m == 1)
    if restarts_at_one >= len(frames) - 1:
        return False
    indices = [f["frame_index"] for f in frames]
    diffs = [b - a for a, b in zip(indices, indices[1:])]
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
        (int(r), int(c)) for r, c in zip(row_ind, col_ind) if iou_mat[r, c] >= iou_thresh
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
    detector: ClassicalFishDetector,
    tracker_cfg: TrackerConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    tracker = KalmanIoUTracker(tracker_cfg)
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

    # Stratified error accumulators
    occ_gt_total = occ_gt_hit = iso_gt_total = iso_gt_hit = 0
    size_stats = {
        "small": {"gt": 0, "hit50": 0},
        "medium": {"gt": 0, "hit50": 0},
        "large": {"gt": 0, "hit50": 0},
    }

    sample_payload: dict[str, Any] | None = None

    for idx, rec in enumerate(frames):
        bgr = cv2.imread(str(rec["image_path"]))
        if bgr is None:
            raise FileNotFoundError(f"Unable to read {rec['image_path']}")
        t0 = time.perf_counter()
        pred_boxes, pred_scores, diag = detector.detect(bgr)
        tracks, mean_motion_px = tracker.update(pred_boxes)
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        runtimes_ms.append(runtime_ms)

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

        # Occlusion recall stratification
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

        # Size recall stratification (fraction of valid image area)
        valid_area_px = max(1.0, float(rec["image_width"] * rec["image_height"]) * diag["valid_area_frac"])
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
            }
        )

        # Quality flags strictly documenting timestamp limitations and image traits
        flags = [f"split:{rec['split_role']}"]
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

        activity_rows.append(
            {
                "camera_id": rec["camera_id"],
                "session_id": rec["session_id"],
                "time_utc": "",
                "visible_count": n_pred,
                "mean_motion_px": round(mean_motion_px, 2) if mean_motion_px is not None else "",
                "image_occupancy_pct": diag["image_occupancy_pct"],
                "quality_flags": ";".join(flags),
            }
        )

        # Capture the second frame of TS_train (f1030, 73 salmon) for figure rendering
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
            }

    prec50 = tp50 / (tp50 + fp50) if (tp50 + fp50) else 0.0
    rec50 = tp50 / (tp50 + fn50) if (tp50 + fn50) else 0.0
    f1_50 = (2 * prec50 * rec50 / (prec50 + rec50)) if (prec50 + rec50) else 0.0
    prec25 = tp25 / (tp25 + fp25) if (tp25 + fp25) else 0.0
    rec25 = tp25 / (tp25 + fn25) if (tp25 + fn25) else 0.0
    f1_25 = (2 * prec25 * rec25 / (prec25 + rec25)) if (prec25 + rec25) else 0.0

    # Density and visibility splits inside this session
    med_gt = float(np.median(gt_counts))
    med_con = float(np.median([m["contrast_std"] for m in per_frame_metrics]))
    low_density = [m for m in per_frame_metrics if m["gt_count"] <= med_gt]
    high_density = [m for m in per_frame_metrics if m["gt_count"] > med_gt]
    low_contrast = [m for m in per_frame_metrics if m["contrast_std"] <= med_con]
    high_contrast = [m for m in per_frame_metrics if m["contrast_std"] > med_con]

    track_lengths = list(tracker.track_lengths.values())
    motion_vals = [m["mean_motion_px"] for m in per_frame_metrics if m["mean_motion_px"] is not None]

    summary = {
        "session_id": frames[0]["session_id"],
        "camera_id": frames[0]["camera_id"],
        "split_role": frames[0]["split_role"],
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
        "tracker_stats": {
            "total_tracks_created": tracker.total_tracks_created,
            "mean_track_len_frames": round(float(np.mean(track_lengths)), 2) if track_lengths else 0.0,
            "max_track_len_frames": int(max(track_lengths)) if track_lengths else 0,
            "mean_motion_px_across_frames": round(float(np.mean(motion_vals)), 2) if motion_vals else None,
        },
        "mean_runtime_ms_per_frame": round(float(np.mean(runtimes_ms)), 1),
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
                "low_density_mae": round(float(np.mean([m["abs_err"] for m in low_density])), 2) if low_density else None,
                "low_density_mean_recall_50": round(float(np.mean([m["recall_50"] for m in low_density])), 4) if low_density else None,
                "high_density_frames": len(high_density),
                "high_density_mae": round(float(np.mean([m["abs_err"] for m in high_density])), 2) if high_density else None,
                "high_density_mean_recall_50": round(float(np.mean([m["recall_50"] for m in high_density])), 4) if high_density else None,
            },
            "contrast_turbidity_stratified": {
                "median_contrast_std_split": round(med_con, 2),
                "low_contrast_frames": len(low_contrast),
                "low_contrast_mae": round(float(np.mean([m["abs_err"] for m in low_contrast])), 2) if low_contrast else None,
                "low_contrast_mean_recall_50": round(float(np.mean([m["recall_50"] for m in low_contrast])), 4) if low_contrast else None,
                "high_contrast_frames": len(high_contrast),
                "high_contrast_mae": round(float(np.mean([m["abs_err"] for m in high_contrast])), 2) if high_contrast else None,
                "high_contrast_mean_recall_50": round(float(np.mean([m["recall_50"] for m in high_contrast])), 4) if high_contrast else None,
            },
            "mean_valid_area_frac": round(float(np.mean([m["valid_area_frac"] for m in per_frame_metrics])), 4),
            "mean_blur_laplacian_var": round(float(np.mean([m["blur_laplacian_var"] for m in per_frame_metrics])), 2),
        },
        "per_frame": per_frame_metrics,
    }
    return summary, activity_rows, sample_payload or {}


def render_sample_annotated(payload: dict[str, Any], out_path: Path) -> None:
    """Render high quality annotated held out sample frame (GT green, pred orange)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = payload["record"]
    rgb = cv2.cvtColor(payload["bgr"], cv2.COLOR_BGR2RGB)
    gt_boxes = payload["gt_boxes"]
    tracks = payload["tracks"]
    matches50 = payload["matches50"]
    diag = payload["diagnostics"]

    fig, ax = plt.subplots(figsize=(11.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#121210")
    ax.set_facecolor("#121210")
    ax.imshow(rgb)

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
            bbox=dict(boxstyle="square,pad=0.14", facecolor=pred_color, edgecolor="none", alpha=0.85),
        )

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
        f"Ground Truth: {n_gt} salmon (green)  |  OpenCV Detector: {n_pred} boxes with track IDs (orange)  |  "
        f"Matched at IoU 0.50: {n_tp}"
    )
    ax.set_title(title, color="#F5F3EE", fontsize=11.0, fontweight="bold", pad=12)

    legend_handles = [
        patches.Patch(edgecolor=gt_color, facecolor="none", linewidth=1.8, label=f"Ground truth ({n_gt})"),
        patches.Patch(edgecolor=pred_color, facecolor="none", linewidth=2.0, label=f"Predicted plus track ID ({n_pred})"),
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

    caption = (
        f"Resolution: {rec['image_width']}x{rec['image_height']} px  |  "
        f"Occupancy: {diag['image_occupancy_pct']:.1f}%  |  "
        f"Pixel positions uncalibrated (not depth in metres)"
    )
    fig.text(0.5, 0.015, caption, ha="center", color="#A8A29E", fontsize=8.5)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.045)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    cs_frames = _load_labelme_session(
        session_dir=EXTRACTED_ROOT / "CS_train",
        image_ext=".jpg",
        camera_id="GoPro_GH010031",
        session_id="CS_train_GH010031",
        session_start_utc=None,
        split_role="calibration",
        frame_gap_note="Every 100th video frame (no FPS metadata in archive)",
    )
    ts_frames = _load_labelme_session(
        session_dir=EXTRACTED_ROOT / "TS_train",
        image_ext=".png",
        camera_id="22228352",
        session_id="TS_train_Korsneset_Merd07_20240502",
        session_start_utc="2024-05-02T08:40:36.339056Z",
        split_role="held_out_eval",
        frame_gap_note="Every 1000th video frame (no FPS metadata in archive)",
    )

    det_cfg = DetectorConfig()
    trk_cfg = TrackerConfig()
    detector = ClassicalFishDetector(det_cfg)

    print(f"[eval] Calibration session CS_train ({len(cs_frames)} frames)...")
    cs_summary, cs_rows, _ = evaluate_session(cs_frames, detector, trk_cfg)
    print(
        f"  CS_train: MAE={cs_summary['visible_count_mae']}, "
        f"P@0.50={cs_summary['precision_50']:.4f}, R@0.50={cs_summary['recall_50']:.4f}, "
        f"F1@0.50={cs_summary['f1_50']:.4f}, IDF1={cs_summary['idf1']}"
    )

    print(f"[eval] Held out session TS_train ({len(ts_frames)} frames)...")
    ts_summary, ts_rows, ts_sample = evaluate_session(ts_frames, detector, trk_cfg)
    print(
        f"  TS_train: MAE={ts_summary['visible_count_mae']}, "
        f"P@0.50={ts_summary['precision_50']:.4f}, R@0.50={ts_summary['recall_50']:.4f}, "
        f"F1@0.50={ts_summary['f1_50']:.4f}, IDF1={ts_summary['idf1']}"
    )

    # Render held out sample frame
    render_sample_annotated(ts_sample, SAMPLE_FIG)
    print(f"[figure] Saved {SAMPLE_FIG}")

    # Write activity CSV
    ACTIVITY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "camera_id",
        "session_id",
        "time_utc",
        "visible_count",
        "mean_motion_px",
        "image_occupancy_pct",
        "quality_flags",
    ]
    with ACTIVITY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cs_rows + ts_rows)
    print(f"[csv] Wrote {len(cs_rows) + len(ts_rows)} rows to {ACTIVITY_CSV}")

    # Mistral Vision doc audit + optional live benchmark (strictly honest)
    print("[mistral] Auditing live Mistral Vision model docs...")
    mistral_audit = audit_mistral_vision_docs()
    api_bench = run_mistral_vision_benchmark(
        frame_paths=[f["image_path"] for f in ts_frames],
        model_id=DEFAULT_MODEL_ID,
        max_frames=len(ts_frames),
    )
    print(f"  Pixtral Large 24.11: {mistral_audit['pixtral_large_24_11_status']} (HTTP {mistral_audit['pixtral_large_24_11_http_status']})")
    print(f"  Recommended GA model: {mistral_audit['recommended_supported_model_id']}")
    print(f"  API benchmark status: {api_bench['status']}")

    summary_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "name": "BoostCompTrack",
            "doi": "10.5281/zenodo.16880877",
            "license": "cc-by-4.0",
            "annotation_format": "LabelMe JSON (rectangle boxes for salmon and body parts, within frame group_id)",
            "paired_with_gifas": False,
            "archives_used": ["CS_train.zip", "TS_train.zip", "detector_optimization.zip"],
        },
        "session_split_policy": "Strict recording session split: all detector parameters tuned solely on CS_train (GH010031) and evaluated untouched on TS_train (Korsneset_Merd07_22228352).",
        "detector_config": det_cfg.to_dict(),
        "tracker_config": trk_cfg.to_dict(),
        "calibration_session": cs_summary,
        "held_out_eval_session": ts_summary,
        "mistral_vision_docs_audit": mistral_audit,
        "mistral_vision_api_benchmark": api_bench,
        "sample_annotated_figure": "reports/figures/vision_sample_annotated.png",
        "caveats": [
            "Pixel coordinates require stereo or intrinsic camera calibration before representing depth in metres.",
            "Visible fish count in a single underwater camera view cannot establish total cage stock or biomass.",
            "Neither CS_train nor TS_train contains persistent cross frame ground truth track IDs; group_id resets to 1 on each frame and frames are spaced 100 or 1000 frames apart, so IDF1 is honestly omitted.",
            "Per frame UTC timestamps are absent from both archives because video frame rate metadata is not included.",
            "BoostCompTrack footage comes from different dates and cameras than the GIFAS 2019 sensor dataset and is strictly a separate feasibility benchmark.",
            "Classical CPU OpenCV segmentation struggles under heavy occlusion, turbidity, and high fish density compared with trained deep detectors.",
        ],
    }

    SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[json] Wrote {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
