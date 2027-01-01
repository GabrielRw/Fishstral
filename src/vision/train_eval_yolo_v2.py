"""Fine tune YOLOv8n v2 on expanded multi source dataset and benchmark vs v0/v1.

Strictly preserves TS_train (Korsneset_Merd07_20240502, 8 frames, 679 GT boxes)
as 100% untouched held out cross camera evaluation. Confidence threshold tuning
happens strictly on internal val (never on TS_train).

Writes:
  results/yolo_v2_summary.json
  results/vision_summary.json (adds yolo_v2_upgrade section cleanly)
  reports/figures/yolo_v2_progression.png
  reports/figures/yolo_v2_ts_annotated.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

from src.vision.benchmark_vision import (
    EXTRACTED_ROOT,
    SUMMARY_JSON,
    _load_labelme_session,
    _match_boxes,
    evaluate_session,
)
from src.vision.bytetrack import ByteTrackConfig, ByteTracker
from src.vision.detector_tracker import YOLODetectorConfig, YOLOFishDetector

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "data" / "raw" / "vision" / "yolo_v2_dataset"
AUDIT_JSON = DATASET_DIR / "acquisition_audit.json"
DATA_YAML = DATASET_DIR / "data.yaml"
RUNS_DIR = DATASET_DIR / "runs"
RUN_NAME = "salmon_yolov8n_v2"
BEST_WEIGHTS_PATH = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
V1_WEIGHTS_FALLBACK = REPO_ROOT / "data" / "raw" / "vision" / "yolo_cs_train" / "yolov8n.pt"

V2_SUMMARY_JSON = REPO_ROOT / "results" / "yolo_v2_summary.json"
PROGRESSION_FIG = REPO_ROOT / "reports" / "figures" / "yolo_v2_progression.png"
TS_ANNOTATED_FIG = REPO_ROOT / "reports" / "figures" / "yolo_v2_ts_annotated.png"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_zero_ts_leakage(ts_frames: list[dict[str, Any]], dataset_dir: Path) -> int:
    ts_hashes = {_sha256(f["image_path"]) for f in ts_frames}
    checked = 0
    for split in ("train", "val"):
        split_dir = dataset_dir / "images" / split
        for img_path in sorted(split_dir.iterdir()):
            if not img_path.is_file():
                continue
            checked += 1
            if _sha256(img_path) in ts_hashes:
                raise RuntimeError(f"ZERO LEAKAGE VIOLATION: {img_path} matches TS_train SHA256!")
            low = img_path.name.lower()
            if any(tok in low for tok in ("korsneset", "merd07", "22228352")):
                raise RuntimeError(f"ZERO LEAKAGE VIOLATION: {img_path} matches TS_train prefix!")
    return checked


def _load_yolo_val_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    boxes: list[list[float]] = []
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _sweep_threshold(
    detector: YOLOFishDetector,
    val_items: list[dict[str, Any]],
    thresholds: list[float],
) -> dict[str, Any]:
    """Sweep confidence threshold on internal val frames (detector raw boxes)."""
    cached_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for item in val_items:
        bgr = cv2.imread(str(item["image_path"]))
        if bgr is None:
            continue
        raw_boxes, raw_scores, _ = detector.detect(bgr, conf_override=min(thresholds))
        cached_preds.append((raw_boxes, raw_scores, item["gt_boxes"]))

    sweep: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for thr in thresholds:
        tp = fp = fn = 0
        abs_errs: list[int] = []
        for raw_boxes, raw_scores, gt_boxes in cached_preds:
            keep = raw_scores >= thr
            pred = raw_boxes[keep] if len(raw_boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
            matches, _ = _match_boxes(pred, gt_boxes, 0.50)
            f_tp = len(matches)
            tp += f_tp
            fp += len(pred) - f_tp
            fn += len(gt_boxes) - f_tp
            abs_errs.append(abs(len(pred) - len(gt_boxes)))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        mae = float(np.mean(abs_errs)) if abs_errs else 0.0
        row = {
            "conf": round(float(thr), 2),
            "precision_50": round(p, 4),
            "recall_50": round(r, 4),
            "f1_50": round(f1, 4),
            "mae": round(mae, 2),
        }
        sweep.append(row)
        if best is None or (row["f1_50"], -row["mae"]) > (best["f1_50"], -best["mae"]):
            best = row
    return {"n_images": len(cached_preds), "best": best, "sweep": sweep}


def train_yolov8n_v2(
    epochs: int = 45,
    patience: int = 15,
    imgsz: int = 640,
    batch: int = 8,
    lr0: float = 0.001,
    lrf: float = 0.05,
    seed: int = 42,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_model = str(V1_WEIGHTS_FALLBACK) if V1_WEIGHTS_FALLBACK.exists() else "yolov8n.pt"

    if reuse_existing and BEST_WEIGHTS_PATH.exists():
        print(f"[train] Reusing existing weights at {BEST_WEIGHTS_PATH}")
        elapsed_s = 0.0
        val_model = YOLO(str(BEST_WEIGHTS_PATH))
        val_res = val_model.val(
            data=str(DATA_YAML),
            imgsz=imgsz,
            batch=batch,
            device=device,
            plots=False,
            verbose=False,
        )
    else:
        print(
            f"[train] Starting YOLOv8n v2 on device={device}, imgsz={imgsz}, batch={batch}, "
            f"epochs={epochs}, patience={patience}, amp=False, data={DATA_YAML}"
        )
        t0 = time.perf_counter()
        model = YOLO(base_model)
        train_res = model.train(
            data=str(DATA_YAML),
            epochs=epochs,
            patience=patience,
            imgsz=imgsz,
            batch=batch,
            device=device,
            amp=False,
            optimizer="AdamW",
            lr0=lr0,
            lrf=lrf,
            seed=seed,
            deterministic=False,
            mosaic=0.8,
            close_mosaic=10,
            fliplr=0.5,
            flipud=0.0,
            degrees=10.0,
            scale=0.5,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.3,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
            verbose=True,
            plots=True,
        )
        elapsed_s = round(time.perf_counter() - t0, 1)
        _ = train_res
        val_model = YOLO(str(BEST_WEIGHTS_PATH))
        val_res = val_model.val(
            data=str(DATA_YAML),
            imgsz=imgsz,
            batch=batch,
            device=device,
            plots=False,
            verbose=False,
        )

    box_metrics = val_res.box
    ultra_metrics = {
        "mAP50": round(float(box_metrics.map50), 4),
        "mAP50_95": round(float(box_metrics.map), 4),
        "precision": round(float(box_metrics.mp), 4),
        "recall": round(float(box_metrics.mr), 4),
    }

    epochs_completed = epochs
    results_csv = RUNS_DIR / RUN_NAME / "results.csv"
    if results_csv.exists():
        lines = [ln for ln in results_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        epochs_completed = max(0, len(lines) - 1)

    return {
        "base_model": "yolov8n.pt",
        "best_weights_path": str(BEST_WEIGHTS_PATH.relative_to(REPO_ROOT)),
        "device": device,
        "imgsz": imgsz,
        "epochs_max": epochs,
        "epochs_completed": epochs_completed,
        "patience": patience,
        "batch": batch,
        "seed": seed,
        "deterministic": False,
        "deterministic_note": "seed=42 fixed; deterministic=False avoids MPS missing index_put_with_accumulate_mps kernel warning",
        "optimizer": "AdamW",
        "lr0": lr0,
        "lrf": lrf,
        "amp": False,
        "augmentations": {
            "mosaic": 0.8,
            "close_mosaic": 10,
            "fliplr": 0.5,
            "flipud": 0.0,
            "degrees": 10.0,
            "scale": 0.5,
            "hsv_h": 0.015,
            "hsv_s": 0.4,
            "hsv_v": 0.3,
        },
        "elapsed_seconds": elapsed_s,
        "internal_val_ultralytics_metrics": ultra_metrics,
    }


def _compact_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    err = summary.get("error_analysis", {})
    occ = err.get("occlusion_recall_iou50", {})
    size = err.get("size_recall_iou50", {})
    trk = summary.get("tracker_stats", {})
    return {
        "tracker_id": summary["tracker_id"],
        "n_frames": summary["n_frames"],
        "total_gt_boxes": summary["total_gt_boxes"],
        "total_pred_boxes": summary["total_pred_boxes"],
        "precision_50": summary["precision_50"],
        "recall_50": summary["recall_50"],
        "f1_50": summary["f1_50"],
        "precision_25": summary["precision_25"],
        "recall_25": summary["recall_25"],
        "f1_25": summary["f1_25"],
        "visible_count_mae": summary["visible_count_mae"],
        "visible_count_bias": summary["visible_count_bias"],
        "large_salmon_recall_50": size.get("large", {}).get("recall_50"),
        "medium_salmon_recall_50": size.get("medium", {}).get("recall_50"),
        "small_salmon_recall_50": size.get("small", {}).get("recall_50"),
        "occluded_salmon_recall_50": occ.get("occluded_recall_50"),
        "isolated_salmon_recall_50": occ.get("isolated_recall_50"),
        "stage1_matches": trk.get("stage1_matches"),
        "stage2_recoveries": trk.get("stage2_recoveries"),
        "total_tracks_created": trk.get("total_tracks_created"),
        "mean_track_len_frames": trk.get("mean_track_len_frames"),
        "latency_ms_per_frame": summary["latency_ms_per_frame"],
        "idf1": None,
        "idf1_status": summary["idf1_status"],
    }


def render_progression_figure(
    v0_ts: dict[str, Any],
    v1_ts: dict[str, Any],
    v2_ts: dict[str, Any],
    out_path: Path,
) -> None:
    """Render side by side v0 vs v1 vs v2 bar comparison on untouched TS_train."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bg = "#121210"
    panel = "#191815"
    grid_c = "#2D2B27"
    txt = "#F5F3EE"
    muted = "#A8A29E"

    c_v0 = "#64748B"
    c_v1 = "#38BDF8"
    c_v2 = "#FA500F"

    fig, axes = plt.subplots(
        1, 2, figsize=(12.6, 5.4), dpi=160, gridspec_kw={"width_ratios": [1.5, 1.0]}
    )
    fig.patch.set_facecolor(bg)

    ax1 = axes[0]
    ax1.set_facecolor(panel)
    groups = ["Recall\n(IoU 0.50)", "Precision\n(IoU 0.50)", "F1 Score\n(IoU 0.50)"]
    v0_vals = [v0_ts["recall_50"], v0_ts["precision_50"], v0_ts["f1_50"]]
    v1_vals = [v1_ts["recall_50"], v1_ts["precision_50"], v1_ts["f1_50"]]
    v2_vals = [v2_ts["recall_50"], v2_ts["precision_50"], v2_ts["f1_50"]]

    x = np.arange(len(groups))
    bw = 0.25
    b0 = ax1.bar(x - bw, v0_vals, width=bw, color=c_v0, label="v0: Classical OpenCV plus Kalman")
    b1 = ax1.bar(x, v1_vals, width=bw, color=c_v1, label="v1: YOLOv8n CS train plus ByteTrack")
    b2 = ax1.bar(
        x + bw, v2_vals, width=bw, color=c_v2, label="v2: YOLOv8n Multi Source plus ByteTrack"
    )

    for bars in (b0, b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.016,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                color=txt,
                fontsize=7.6,
                fontweight="bold" if bars is b2 else "normal",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, color=txt, fontsize=9.2)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Score at IoU 0.50", color=muted, fontsize=9.2)
    ax1.set_title(
        "Held Out Cross Camera Detection Metrics (IoU 0.50)",
        color=txt,
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", color=grid_c, linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", colors=muted, labelsize=8.5)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color(grid_c)

    ax2 = axes[1]
    ax2.set_facecolor(panel)
    labels_mae = ["v0\nOpenCV", "v1\nCS train", "v2\nMulti Source"]
    mae_vals = [
        v0_ts["visible_count_mae"],
        v1_ts["visible_count_mae"],
        v2_ts["visible_count_mae"],
    ]
    xm = np.arange(len(labels_mae))
    mbars = ax2.bar(xm, mae_vals, width=0.52, color=[c_v0, c_v1, c_v2])
    for idx, bar in enumerate(mbars):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            color=txt,
            fontsize=8.6,
            fontweight="bold" if idx == 2 else "normal",
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(labels_mae, color=txt, fontsize=9.2)
    ax2.set_ylim(0.0, max(mae_vals) * 1.22)
    ax2.set_ylabel("Count MAE (fish per frame, lower is better)", color=muted, fontsize=9.0)
    ax2.set_title(
        "Visible Count Error on Untouched TS train",
        color=txt,
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", color=grid_c, linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", colors=muted, labelsize=8.5)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color(grid_c)

    fig.suptitle(
        "Fishstral Track 2 Progression on Untouched Held Out TS train (8 frames, 679 GT salmon boxes)",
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
        ncol=3,
        frameon=True,
        facecolor="#1E1D1A",
        edgecolor="#3A3732",
        labelcolor=txt,
        fontsize=8.5,
    )
    fig.text(
        0.5,
        0.018,
        "TS train (Korsneset Merd07 20240502, camera 22228352) never entered training or confidence threshold tuning.",
        ha="center",
        color=muted,
        fontsize=8.1,
    )
    plt.subplots_adjust(left=0.06, right=0.97, top=0.78, bottom=0.14, wspace=0.28)
    fig.savefig(out_path, dpi=160, facecolor=bg)
    plt.close(fig)


def render_ts_side_by_side(
    v1_sample: dict[str, Any],
    v2_sample: dict[str, Any],
    out_path: Path,
) -> None:
    """Render untouched TS_train frame comparing v1 vs v2 predictions against GT green."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = v2_sample["record"]
    rgb = cv2.cvtColor(v2_sample["bgr"], cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    gt_boxes = v2_sample["gt_boxes"]

    bg = "#121210"
    txt = "#F5F3EE"
    muted = "#A8A29E"
    gt_color = "#22C55E"
    v1_color = "#38BDF8"
    v2_color = "#FA500F"

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.6), dpi=150)
    fig.patch.set_facecolor(bg)

    panels = [
        (
            axes[0],
            v1_sample,
            v1_color,
            "v1: YOLOv8n CS train (25 frames) plus ByteTrack",
        ),
        (
            axes[1],
            v2_sample,
            v2_color,
            "v2: YOLOv8n Multi Source plus ByteTrack",
        ),
    ]
    for ax, payload, pred_color, subtitle in panels:
        ax.set_facecolor(bg)
        ax.imshow(rgb)
        for b in gt_boxes:
            ax.add_patch(
                patches.Rectangle(
                    (b[0], b[1]),
                    b[2] - b[0],
                    b[3] - b[1],
                    linewidth=1.35,
                    edgecolor=gt_color,
                    facecolor="none",
                    alpha=0.88,
                )
            )
        tracks = payload["tracks"]
        for trk in tracks:
            b = trk["box_xyxy"]
            ax.add_patch(
                patches.Rectangle(
                    (b[0], b[1]),
                    b[2] - b[0],
                    b[3] - b[1],
                    linewidth=1.65,
                    edgecolor=pred_color,
                    facecolor="none",
                    alpha=0.95,
                )
            )
        n_gt = len(gt_boxes)
        n_pred = len(tracks)
        n_tp = len(payload["matches50"])
        f_rec = n_tp / n_gt if n_gt else 0.0
        f_prec = n_tp / n_pred if n_pred else 0.0
        ax.set_title(
            f"{subtitle}\nPred: {n_pred}  |  TP at IoU 0.50: {n_tp}/{n_gt}  |  "
            f"P: {f_prec:.3f}  R: {f_rec:.3f}",
            color=txt,
            fontsize=10.2,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2D2B27")
            sp.set_linewidth(1.0)

    legend_handles = [
        patches.Patch(
            edgecolor=gt_color,
            facecolor="none",
            linewidth=1.8,
            label=f"Ground truth ({len(gt_boxes)} salmon)",
        ),
        patches.Patch(
            edgecolor=v1_color,
            facecolor="none",
            linewidth=2.0,
            label=f"v1 predictions ({len(v1_sample['tracks'])})",
        ),
        patches.Patch(
            edgecolor=v2_color,
            facecolor="none",
            linewidth=2.0,
            label=f"v2 predictions ({len(v2_sample['tracks'])})",
        ),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=True,
        facecolor="#1E1D1A",
        edgecolor="#3A3732",
        labelcolor=txt,
        fontsize=8.8,
    )
    for t in leg.get_texts():
        t.set_color(txt)

    fig.suptitle(
        f"Untouched Held Out TS train Comparison (Korsneset Merd07, Camera 22228352, Frame {rec['frame_index']})",
        color=txt,
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.018,
        f"Resolution: {w}x{h} px  |  Green boxes show manual salmon ground truth  |  Strict zero leakage held out test session.",
        ha="center",
        color=muted,
        fontsize=8.3,
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.80, bottom=0.05, wspace=0.04)
    fig.savefig(out_path, dpi=150, facecolor=bg)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate YOLOv8n v2 multi source model."
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--lrf", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing best.pt weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not AUDIT_JSON.exists() or not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Missing {AUDIT_JSON} or {DATA_YAML}; run src.vision.acquire_expanded_yolo first."
        )
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    # Load TS_train strictly for final untouched held out evaluation and leakage check.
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
    checked_imgs = _verify_zero_ts_leakage(ts_frames, DATASET_DIR)
    print(f"[leakage] Verified {checked_imgs} train+val images have zero overlap with TS_train.")

    # Load CS_train internal val (last 6 frames) for apples to apples comparison with v1.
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

    # 1. Train YOLOv8n v2
    train_info = train_yolov8n_v2(
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        lrf=args.lrf,
        seed=args.seed,
        reuse_existing=args.skip_train,
    )
    print(
        f"[train] Finished in {train_info['elapsed_seconds']}s, "
        f"epochs={train_info['epochs_completed']}, "
        f"ultralytics_val={train_info['internal_val_ultralytics_metrics']}"
    )

    # 2. Tune confidence threshold strictly on internal val (multi source val, NEVER TS_train).
    val_items_all: list[dict[str, Any]] = []
    for rec in audit["val_manifest_records"]:
        img_p = DATASET_DIR / rec["dataset_image"]
        lbl_p = DATASET_DIR / rec["dataset_label"]
        gt = _load_yolo_val_boxes(lbl_p, int(rec["width"]), int(rec["height"]))
        val_items_all.append(
            {
                "source_id": rec["source_id"],
                "image_path": img_p,
                "gt_boxes": gt,
            }
        )
    val_items_cs = [
        {"source_id": "CS_train", "image_path": f["image_path"], "gt_boxes": f["gt_boxes"]}
        for f in cs_val_frames
    ]

    tune_cfg = YOLODetectorConfig(
        weights_path=str(BEST_WEIGHTS_PATH),
        imgsz=args.imgsz,
        conf_threshold=0.25,
        nms_iou_threshold=0.50,
        max_detections_per_frame=300,
        device=train_info["device"],
    )
    v2_detector = YOLOFishDetector(tune_cfg)
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    print(f"[tune] Sweeping conf thresholds on {len(val_items_all)} internal val images...")
    sweep_all = _sweep_threshold(v2_detector, val_items_all, thresholds)
    print(f"[tune] Sweeping conf thresholds on {len(val_items_cs)} CS_train internal val images...")
    sweep_cs = _sweep_threshold(v2_detector, val_items_cs, thresholds)

    tuned_conf = float(sweep_all["best"]["conf"])
    low_conf = max(0.05, min(0.10, round(tuned_conf - 0.05, 2)))
    print(
        f"[tune] Selected high={tuned_conf:.2f} (low={low_conf:.2f}) from multi source internal val: "
        f"{sweep_all['best']}"
    )

    v2_detector.config.conf_threshold = tuned_conf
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
    bt_tracker = ByteTracker(bt_cfg)

    # Warm up MPS before latency timing.
    warm_bgr = cv2.imread(str(cs_val_frames[0]["image_path"]))
    if warm_bgr is not None:
        v2_detector.detect(warm_bgr, conf_override=bt_cfg.track_low_thresh)

    # 3. Evaluate v2 identically on CS_train internal val and untouched TS_train.
    print("[eval] Evaluating v2 on CS_train internal val (6 frames)...")
    v2_cs_val_summary, _, _ = evaluate_session(
        cs_val_frames,
        "yolov8n_v2_bytetrack",
        v2_detector,
        bt_tracker,
        is_bytetrack=True,
        yolo_raw_conf=bt_cfg.track_low_thresh,
        split_role_override="calibration_internal_val",
    )
    print("[eval] Evaluating v2 on untouched held out TS_train (8 frames)...")
    v2_ts_summary, _, v2_ts_sample = evaluate_session(
        ts_frames,
        "yolov8n_v2_bytetrack",
        v2_detector,
        bt_tracker,
        is_bytetrack=True,
        yolo_raw_conf=bt_cfg.track_low_thresh,
    )

    # 4. Load v0 and v1 metrics from results/vision_summary.json and capture v1 sample frame.
    vision_summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    v0_cs_val = vision_summary["detector_comparison"]["classical_opencv_kalman"][
        "calibration_internal_val"
    ]
    v0_ts = vision_summary["detector_comparison"]["classical_opencv_kalman"][
        "held_out_eval_session"
    ]
    v1_cs_val = vision_summary["detector_comparison"]["yolov8n_bytetrack"][
        "calibration_internal_val"
    ]
    v1_ts = vision_summary["detector_comparison"]["yolov8n_bytetrack"]["held_out_eval_session"]

    v1_cfg_dict = vision_summary["yolo_detector_config"]
    v1_bt_dict = vision_summary["bytetrack_config"]
    v1_det = YOLOFishDetector(
        YOLODetectorConfig(
            weights_path=str(REPO_ROOT / v1_cfg_dict["weights_path"]),
            imgsz=int(v1_cfg_dict["imgsz"]),
            conf_threshold=float(v1_cfg_dict["conf_threshold"]),
            nms_iou_threshold=float(v1_cfg_dict["nms_iou_threshold"]),
            max_detections_per_frame=int(v1_cfg_dict["max_detections_per_frame"]),
            device=str(v1_cfg_dict["device"]),
        )
    )
    v1_bt = ByteTracker(
        ByteTrackConfig(
            track_high_thresh=float(v1_bt_dict["track_high_thresh"]),
            track_low_thresh=float(v1_bt_dict["track_low_thresh"]),
            new_track_thresh=float(v1_bt_dict["new_track_thresh"]),
            match_thresh_high=float(v1_bt_dict["match_thresh_high"]),
            match_thresh_low=float(v1_bt_dict["match_thresh_low"]),
            match_thresh_unconfirmed=float(v1_bt_dict["match_thresh_unconfirmed"]),
            track_buffer=int(v1_bt_dict["track_buffer"]),
            min_hits=int(v1_bt_dict["min_hits"]),
            fuse_score=bool(v1_bt_dict["fuse_score"]),
        )
    )
    _, _, v1_ts_sample = evaluate_session(
        ts_frames,
        "yolov8n_bytetrack",
        v1_det,
        v1_bt,
        is_bytetrack=True,
        yolo_raw_conf=float(v1_bt_dict["track_low_thresh"]),
    )

    # 5. Render figures.
    render_progression_figure(v0_ts, v1_ts, v2_ts_summary, PROGRESSION_FIG)
    print(f"[figure] Saved {PROGRESSION_FIG}")
    render_ts_side_by_side(v1_ts_sample, v2_ts_sample, TS_ANNOTATED_FIG)
    print(f"[figure] Saved {TS_ANNOTATED_FIG}")

    # 6. Build 3 generation comparison tables and deltas.
    deltas_v2_vs_v1_ts = {
        "precision_50": round(v2_ts_summary["precision_50"] - v1_ts["precision_50"], 4),
        "recall_50": round(v2_ts_summary["recall_50"] - v1_ts["recall_50"], 4),
        "f1_50": round(v2_ts_summary["f1_50"] - v1_ts["f1_50"], 4),
        "precision_25": round(v2_ts_summary["precision_25"] - v1_ts["precision_25"], 4),
        "recall_25": round(v2_ts_summary["recall_25"] - v1_ts["recall_25"], 4),
        "visible_count_mae": round(
            v2_ts_summary["visible_count_mae"] - v1_ts["visible_count_mae"], 2
        ),
        "visible_count_bias": round(
            v2_ts_summary["visible_count_bias"] - v1_ts["visible_count_bias"], 2
        ),
        "latency_ms_per_frame": round(
            v2_ts_summary["latency_ms_per_frame"] - v1_ts["latency_ms_per_frame"], 1
        ),
    }
    deltas_v2_vs_v0_ts = {
        "precision_50": round(v2_ts_summary["precision_50"] - v0_ts["precision_50"], 4),
        "recall_50": round(v2_ts_summary["recall_50"] - v0_ts["recall_50"], 4),
        "f1_50": round(v2_ts_summary["f1_50"] - v0_ts["f1_50"], 4),
        "precision_25": round(v2_ts_summary["precision_25"] - v0_ts["precision_25"], 4),
        "recall_25": round(v2_ts_summary["recall_25"] - v0_ts["recall_25"], 4),
        "visible_count_mae": round(
            v2_ts_summary["visible_count_mae"] - v0_ts["visible_count_mae"], 2
        ),
        "visible_count_bias": round(
            v2_ts_summary["visible_count_bias"] - v0_ts["visible_count_bias"], 2
        ),
        "latency_ms_per_frame": round(
            v2_ts_summary["latency_ms_per_frame"] - v0_ts["latency_ms_per_frame"], 1
        ),
    }

    # Drop verbose val_manifest_records from summary JSON to keep it crisp.
    audit_compact = {k: v for k, v in audit.items() if k != "val_manifest_records"}

    download_meta_path = DATASET_DIR / "download_metadata.json"
    download_meta = (
        json.loads(download_meta_path.read_text(encoding="utf-8"))
        if download_meta_path.exists()
        else {}
    )

    v2_payload: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_audit": audit_compact,
        "download_metadata": download_meta,
        "zero_leakage_verified_images_checked": checked_imgs,
        "ts_train_touched_for_training_or_tuning": False,
        "training": train_info,
        "yolo_v2_detector_config": {
            "weights_path": train_info["best_weights_path"],
            "imgsz": args.imgsz,
            "conf_threshold": tuned_conf,
            "nms_iou_threshold": 0.50,
            "max_detections_per_frame": 300,
            "device": train_info["device"],
        },
        "bytetrack_v2_config": bt_cfg.to_dict(),
        "threshold_tuning_internal_val_multi_source": sweep_all,
        "threshold_tuning_cs_internal_val_only": sweep_cs,
        "cs_internal_val_comparison": {
            "v0_classical_opencv_kalman": _compact_metrics(v0_cs_val),
            "v1_yolov8n_cs_train_bytetrack": _compact_metrics(v1_cs_val),
            "v2_yolov8n_multisource_bytetrack": _compact_metrics(v2_cs_val_summary),
        },
        "held_out_ts_train_comparison": {
            "v0_classical_opencv_kalman": _compact_metrics(v0_ts),
            "v1_yolov8n_cs_train_bytetrack": _compact_metrics(v1_ts),
            "v2_yolov8n_multisource_bytetrack": _compact_metrics(v2_ts_summary),
        },
        "deltas_ts_train_v2_minus_v1": deltas_v2_vs_v1_ts,
        "deltas_ts_train_v2_minus_v0": deltas_v2_vs_v0_ts,
        "v2_cs_internal_val_full": v2_cs_val_summary,
        "v2_ts_train_full": v2_ts_summary,
        "figures": {
            "progression": "reports/figures/yolo_v2_progression.png",
            "ts_annotated": "reports/figures/yolo_v2_ts_annotated.png",
        },
    }

    V2_SUMMARY_JSON.write_text(json.dumps(v2_payload, indent=2), encoding="utf-8")
    print(f"[json] Wrote {V2_SUMMARY_JSON}")

    # Cleanly add yolo_v2_upgrade to results/vision_summary.json without modifying existing keys.
    vision_summary["yolo_v2_upgrade"] = {
        "generated_utc": v2_payload["generated_utc"],
        "summary_file": "results/yolo_v2_summary.json",
        "manifest_file": "data/vision_expanded_manifest.csv",
        "ts_train_touched_for_training_or_tuning": False,
        "zero_leakage_verified_images_checked": checked_imgs,
        "dataset_split": audit["dataset_split"],
        "training_elapsed_seconds": train_info["elapsed_seconds"],
        "internal_val_ultralytics_metrics": train_info["internal_val_ultralytics_metrics"],
        "tuned_conf_high_internal_val": tuned_conf,
        "cs_internal_val_metrics_v2": _compact_metrics(v2_cs_val_summary),
        "held_out_ts_train_metrics_v2": _compact_metrics(v2_ts_summary),
        "deltas_ts_train_v2_minus_v1": deltas_v2_vs_v1_ts,
        "deltas_ts_train_v2_minus_v0": deltas_v2_vs_v0_ts,
        "figures": v2_payload["figures"],
    }
    SUMMARY_JSON.write_text(json.dumps(vision_summary, indent=2), encoding="utf-8")
    print(f"[json] Added yolo_v2_upgrade to {SUMMARY_JSON}")

    # Print crisp scoreboard
    print("\n=== HELD OUT TS_TRAIN SCOREBOARD ===")
    for name, m in (
        ("v0 Classical+Kalman", _compact_metrics(v0_ts)),
        ("v1 YOLOv8n CS_train", _compact_metrics(v1_ts)),
        ("v2 YOLOv8n MultiSrc", _compact_metrics(v2_ts_summary)),
    ):
        print(
            f"  {name}: P@0.50={m['precision_50']:.4f} R@0.50={m['recall_50']:.4f} "
            f"F1@0.50={m['f1_50']:.4f} P@0.25={m['precision_25']:.4f} R@0.25={m['recall_25']:.4f} "
            f"MAE={m['visible_count_mae']:.2f} bias={m['visible_count_bias']:+.2f} "
            f"largeR={m['large_salmon_recall_50']} occR={m['occluded_salmon_recall_50']} "
            f"lat={m['latency_ms_per_frame']}ms IDF1={m['idf1']}"
        )


if __name__ == "__main__":
    main()
