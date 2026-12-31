"""School level fish feeding appetite and cessation benchmark on UFFIA demo clips.

Extracts lightweight CPU optical flow, pixel difference, spatial distribution,
and Laplacian splash energy features over non overlapping 1 second windows
sampled at 5 fps inside each clip. Enforces a strict chronological split with
a 5 second embargo buffer inside each clip, derives the optical flow burst
threshold strictly from the train split, trains LogisticRegression and
RandomForestClassifier plus a single feature threshold baseline, evaluates on
untouched chronological test windows, and writes CSV, JSON, and PNG outputs.

Scientific caveat: single clip chronological splits measure same tank temporal
generalization (an upper bound). Cross tank and cross farm validation is
required before farm deployment. Never pair these clips with GIFAS or Preore
water logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "feeding" / "FFIA"
MANIFEST_PATH = PROJECT_ROOT / "data" / "feeding_manifest.csv"
WINDOWS_CSV = PROJECT_ROOT / "results" / "feeding_windows.csv"
SUMMARY_JSON = PROJECT_ROOT / "results" / "feeding_summary.json"
CONFUSION_PNG = PROJECT_ROOT / "reports" / "figures" / "feeding_confusion.png"
TIMELINE_PNG = PROJECT_ROOT / "reports" / "figures" / "feeding_activity_timeline.png"

CLASSES = ["None", "Weak", "Medium", "Strong"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
CLIP_SPECS = [
    ("none_clip", "None", "None.mp4"),
    ("weak_clip", "Weak", "Weak.mp4"),
    ("medium_clip", "Medium", "Medium.mp4"),
    ("strong_clip", "Strong", "Strong.mp4"),
]

SAMPLE_FPS = 5
WORKING_WIDTH = 320
TRAIN_FRAC = 0.60
EMBARGO_SECONDS = 5
BURST_PERCENTILE = 90.0
RANDOM_SEED = 42
INTRO_LUMA_THRESHOLD = 60.0

FEATURE_COLUMNS = [
    "flow_mean",
    "flow_std",
    "flow_p95",
    "flow_burst_frac",
    "diff_mean",
    "diff_p95",
    "top_third_motion_share",
    "grid_motion_entropy",
    "splash_energy",
    "splash_energy_var",
]


def load_manifest_meta(manifest_path: Path) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    if not manifest_path.exists():
        return meta
    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            meta[row["file_name"]] = row
    return meta


def compute_grid_entropy(flow_mag_sum: np.ndarray, grid_h: int = 3, grid_w: int = 3) -> float:
    """Normalized spatial Shannon entropy of flow magnitude over a grid_h x grid_w grid."""
    h, w = flow_mag_sum.shape
    row_edges = np.linspace(0, h, grid_h + 1, dtype=int)
    col_edges = np.linspace(0, w, grid_w + 1, dtype=int)
    cells: list[float] = []
    for r in range(grid_h):
        for c in range(grid_w):
            patch = flow_mag_sum[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            cells.append(float(patch.sum()))
    arr = np.asarray(cells, dtype=np.float64)
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    probs = arr / total
    nonzero = probs[probs > 1e-12]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    return float(entropy / math.log(grid_h * grid_w))


def extract_clip_windows(
    clip_id: str,
    label: str,
    video_path: Path,
    sample_fps: int = SAMPLE_FPS,
    working_width: int = WORKING_WIDTH,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, Any]]:
    """Extract non overlapping 1 second window features and store float16 flow magnitudes."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file missing: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = working_width / float(orig_w)
    work_w = working_width
    work_h = int(round(orig_h * scale))
    if work_h % 2 == 1:
        work_h += 1

    # Read and keep only the required sampled grayscale frames sequentially.
    # For each full 1 second window, sample offsets 0.0, 0.2, ..., (sample_fps-1)/sample_fps.
    full_seconds = int(math.floor(reported_frames / fps))
    offsets = [k / float(sample_fps) for k in range(sample_fps)]
    needed_indices: dict[int, list[tuple[int, int]]] = {}
    for sec in range(full_seconds):
        for k, off in enumerate(offsets):
            fidx = int(round((sec + off) * fps))
            needed_indices.setdefault(fidx, []).append((sec, k))

    max_needed = max(needed_indices.keys()) if needed_indices else 0
    window_frames: dict[int, dict[int, np.ndarray]] = {s: {} for s in range(full_seconds)}

    t_decode_start = time.perf_counter()
    decode_elapsed = 0.0
    frame_idx = 0
    decoded_total = 0
    while True:
        t0 = time.perf_counter()
        ok = cap.grab()
        if not ok:
            decode_elapsed += time.perf_counter() - t0
            break
        decoded_total += 1
        if frame_idx in needed_indices:
            ok_ret, bgr = cap.retrieve()
            if ok_ret and bgr is not None:
                resized = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                for sec, k in needed_indices[frame_idx]:
                    window_frames[sec][k] = gray
        decode_elapsed += time.perf_counter() - t0
        frame_idx += 1
        if frame_idx > max_needed and decoded_total >= reported_frames:
            break

    # Finish grabbing if we exited early so actual decoded_total is exact.
    if frame_idx > max_needed and decoded_total < reported_frames:
        while cap.grab():
            decoded_total += 1
    cap.release()
    t_decode_wall = time.perf_counter() - t_decode_start

    # Compute exact features per completed 1 second window, and track mean luminance
    # to detect leading black title card / fade in frames automatically (label free).
    rows: list[dict[str, Any]] = []
    flow_mag_buffers: list[np.ndarray] = []
    compute_elapsed = 0.0
    top_cut = work_h // 3

    for sec in range(full_seconds):
        frames_map = window_frames[sec]
        if len(frames_map) < sample_fps:
            continue
        frames = [frames_map[k] for k in range(sample_fps)]
        min_luma = float(min(np.mean(g) for g in frames))
        mean_luma = float(np.mean([np.mean(g) for g in frames]))

        t_feat0 = time.perf_counter()
        mags: list[np.ndarray] = []
        diffs: list[np.ndarray] = []
        lap_energies: list[float] = []

        for gray in frames:
            lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
            lap_energies.append(float(np.mean(lap * lap)))

        for i in range(sample_fps - 1):
            g0 = frames[i]
            g1 = frames[i + 1]
            diff = cv2.absdiff(g1, g0)
            diffs.append(diff)
            flow = cv2.calcOpticalFlowFarneback(
                g0,
                g1,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).astype(np.float32)
            mags.append(mag)

        mag_stack = np.stack(mags, axis=0)  # (sample_fps-1, H, W)
        diff_stack = np.stack(diffs, axis=0)
        mag_sum_spatial = np.sum(mag_stack, axis=0, dtype=np.float64)

        total_flow_energy = float(mag_sum_spatial.sum())
        top_third_energy = float(mag_sum_spatial[:top_cut, :].sum())
        top_third_share = (
            float(top_third_energy / total_flow_energy) if total_flow_energy > 1e-12 else 0.0
        )
        grid_entropy = compute_grid_entropy(mag_sum_spatial, grid_h=3, grid_w=3)

        lap_arr = np.asarray(lap_energies, dtype=np.float64)
        lap_deltas = np.diff(lap_arr)
        splash_energy = float(np.mean(np.maximum(0.0, lap_deltas)))
        splash_energy_var = float(np.var(lap_arr))

        row = {
            "clip_id": clip_id,
            "file_name": video_path.name,
            "label": label,
            "label_idx": CLASS_TO_IDX[label],
            "second_idx": sec,
            "window_start_s": float(sec),
            "window_end_s": float(sec + 1),
            "n_sampled_frames": sample_fps,
            "frame_luma_min": min_luma,
            "frame_luma_mean": mean_luma,
            "is_valid_footage": bool(min_luma >= INTRO_LUMA_THRESHOLD),
            "lap_energy_min": float(np.min(lap_arr)),
            "flow_mean": float(np.mean(mag_stack)),
            "flow_std": float(np.std(mag_stack)),
            "flow_p95": float(np.percentile(mag_stack, 95)),
            "flow_burst_frac": 0.0,  # populated strictly after train percentile computation
            "diff_mean": float(np.mean(diff_stack)),
            "diff_p95": float(np.percentile(diff_stack, 95)),
            "top_third_motion_share": top_third_share,
            "grid_motion_entropy": grid_entropy,
            "splash_energy": splash_energy,
            "splash_energy_var": splash_energy_var,
        }
        compute_elapsed += time.perf_counter() - t_feat0
        rows.append(row)
        flow_mag_buffers.append(mag_stack.astype(np.float16).ravel())

    # Identify leading intro title card / blur fade in windows automatically
    # using both luminance (>= 60.0) and sharpness (>= 50% of steady state
    # Laplacian energy among bright frames). Zero labels touched.
    window_luma_ok = [bool(r["frame_luma_min"] >= INTRO_LUMA_THRESHOLD) for r in rows]
    bright_laps = [r["lap_energy_min"] for r, ok in zip(rows, window_luma_ok, strict=True) if ok]
    sharpness_thresh = 0.5 * float(np.median(bright_laps)) if bright_laps else 0.0
    first_valid_sec = None
    for r in rows:
        is_clean = bool(
            r["frame_luma_min"] >= INTRO_LUMA_THRESHOLD and r["lap_energy_min"] >= sharpness_thresh
        )
        r["is_valid_footage"] = is_clean
        if first_valid_sec is None and is_clean:
            first_valid_sec = int(r["second_idx"])
    if first_valid_sec is None:
        raise RuntimeError(f"No valid tank footage windows detected in {video_path}")
    for r in rows:
        r["is_excluded_intro"] = bool(int(r["second_idx"]) < first_valid_sec)

    clip_stats = {
        "clip_id": clip_id,
        "file_name": video_path.name,
        "label": label,
        "width": orig_w,
        "height": orig_h,
        "working_width": work_w,
        "working_height": work_h,
        "fps": round(fps, 6),
        "reported_frame_count": reported_frames,
        "decoded_frame_count": decoded_total,
        "duration_s": round(decoded_total / fps, 4),
        "full_1s_windows": len(rows),
        "excluded_intro_windows": first_valid_sec,
        "valid_footage_windows": len(rows) - first_valid_sec,
        "first_valid_second_idx": first_valid_sec,
        "sampled_frames_used": len(rows) * sample_fps,
        "decode_resize_s": round(decode_elapsed, 4),
        "decode_wall_s": round(t_decode_wall, 4),
        "feature_compute_s": round(compute_elapsed, 4),
    }
    return rows, flow_mag_buffers, clip_stats


def assign_chronological_splits(
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    embargo_seconds: int = EMBARGO_SECONDS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply strict chronological train / embargo / test split on valid footage inside each clip."""
    df = df.copy()
    df["split"] = ""
    per_clip: dict[str, Any] = {}

    for clip_id, _, _ in CLIP_SPECS:
        clip_mask = df["clip_id"] == clip_id
        intro_mask = clip_mask & df["is_excluded_intro"].astype(bool)
        valid_mask = clip_mask & (~df["is_excluded_intro"].astype(bool))
        df.loc[intro_mask, "split"] = "excluded_intro"

        secs = sorted(df.loc[valid_mask, "second_idx"].astype(int).tolist())
        n_total = len(secs)
        if not secs or secs != list(range(secs[0], secs[0] + n_total)):
            raise AssertionError(f"Non contiguous valid second_idx for {clip_id}: {secs[:10]}...")

        first_sec = secs[0]
        n_train = int(math.floor(train_frac * n_total))
        embargo_start = first_sec + n_train
        embargo_end = embargo_start + embargo_seconds
        if embargo_end >= first_sec + n_total:
            raise RuntimeError(
                f"Clip {clip_id} ({n_total}s valid) is too short for {train_frac:.0%} train + {embargo_seconds}s embargo"
            )

        train_mask = valid_mask & (df["second_idx"] < embargo_start)
        embargo_mask = (
            valid_mask & (df["second_idx"] >= embargo_start) & (df["second_idx"] < embargo_end)
        )
        test_mask = valid_mask & (df["second_idx"] >= embargo_end)

        df.loc[train_mask, "split"] = "train"
        df.loc[embargo_mask, "split"] = "embargo"
        df.loc[test_mask, "split"] = "test"

        # Strict assertions on zero overlap and >= 5.0s gap.
        train_df = df.loc[train_mask]
        embargo_df = df.loc[embargo_mask]
        test_df = df.loc[test_mask]

        train_set = set(train_df["second_idx"].tolist())
        embargo_set = set(embargo_df["second_idx"].tolist())
        test_set = set(test_df["second_idx"].tolist())
        assert train_set.isdisjoint(test_set), f"Train/test overlap in {clip_id}"
        assert train_set.isdisjoint(embargo_set), f"Train/embargo overlap in {clip_id}"
        assert embargo_set.isdisjoint(test_set), f"Embargo/test overlap in {clip_id}"

        max_train_start = float(train_df["window_start_s"].max())
        max_train_end = float(train_df["window_end_s"].max())
        min_test_start = float(test_df["window_start_s"].min())
        gap_end_to_start = min_test_start - max_train_end
        gap_start_to_start = min_test_start - max_train_start
        assert len(embargo_df) == embargo_seconds, (
            f"Expected {embargo_seconds}s embargo in {clip_id}"
        )
        assert gap_end_to_start >= 5.0, f"Gap < 5.0s in {clip_id}: {gap_end_to_start}"

        per_clip[clip_id] = {
            "label": str(train_df["label"].iloc[0]),
            "raw_windows": int(clip_mask.sum()),
            "excluded_intro_windows": int(intro_mask.sum()),
            "total_windows": n_total,
            "train_windows": int(len(train_df)),
            "embargo_windows": int(len(embargo_df)),
            "test_windows": int(len(test_df)),
            "intro_range_s": [0.0, float(first_sec)] if first_sec > 0 else [],
            "train_range_s": [float(train_df["window_start_s"].min()), max_train_end],
            "embargo_range_s": [
                float(embargo_df["window_start_s"].min()),
                float(embargo_df["window_end_s"].max()),
            ],
            "test_range_s": [min_test_start, float(test_df["window_end_s"].max())],
            "max_train_end_s": max_train_end,
            "min_test_start_s": min_test_start,
            "gap_end_to_start_s": gap_end_to_start,
            "gap_start_to_start_s": gap_start_to_start,
        }

    assert (df["split"] != "").all(), "Unassigned split rows detected"
    split_info = {
        "scheme": "per_clip_chronological_with_embargo_on_valid_footage",
        "intro_luma_threshold": INTRO_LUMA_THRESHOLD,
        "train_fraction": train_frac,
        "embargo_seconds": embargo_seconds,
        "zero_overlap_verified": True,
        "min_gap_end_to_start_s": float(min(v["gap_end_to_start_s"] for v in per_clip.values())),
        "raw_total_windows": int(len(df)),
        "excluded_intro_windows": int((df["split"] == "excluded_intro").sum()),
        "total_windows": int((df["split"] != "excluded_intro").sum()),
        "train_windows": int((df["split"] == "train").sum()),
        "embargo_windows": int((df["split"] == "embargo").sum()),
        "test_windows": int((df["split"] == "test").sum()),
        "per_clip": per_clip,
    }
    return df, split_info


def fit_single_feature_thresholds(
    values_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """Fit simple threshold classifier strictly on train split medians."""
    medians = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        medians[cls_name] = float(np.median(values_train[y_train == cls_idx]))

    # Sort classes by train median ascending for deterministic threshold cuts.
    ordered = sorted(CLASSES, key=lambda name: medians[name])
    cutpoints = [
        0.5 * (medians[ordered[i]] + medians[ordered[i + 1]]) for i in range(len(ordered) - 1)
    ]

    # Binary Feeding vs Cessation threshold: midpoint of train None median and train Feeding median.
    none_vals = values_train[y_train == CLASS_TO_IDX["None"]]
    feed_vals = values_train[y_train != CLASS_TO_IDX["None"]]
    feeding_thresh = 0.5 * (float(np.median(none_vals)) + float(np.median(feed_vals)))

    # Binary Strong vs Reduced (None/Weak) threshold: midpoint of train Strong median and Reduced median.
    strong_vals = values_train[y_train == CLASS_TO_IDX["Strong"]]
    reduced_vals = values_train[np.isin(y_train, [CLASS_TO_IDX["None"], CLASS_TO_IDX["Weak"]])]
    strong_thresh = 0.5 * (float(np.median(reduced_vals)) + float(np.median(strong_vals)))

    return {
        "train_class_medians": medians,
        "median_order_ascending": ordered,
        "four_class_cutpoints": cutpoints,
        "feeding_vs_cessation_threshold": feeding_thresh,
        "strong_vs_reduced_threshold": strong_thresh,
    }


def predict_four_class_from_thresholds(values: np.ndarray, info: dict[str, Any]) -> np.ndarray:
    ordered = info["median_order_ascending"]
    cuts = info["four_class_cutpoints"]
    preds = np.empty(len(values), dtype=int)
    for i, val in enumerate(values):
        bin_idx = int(np.searchsorted(cuts, val, side="right"))
        preds[i] = CLASS_TO_IDX[ordered[bin_idx]]
    return preds


def evaluate_multiclass(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(CLASSES):
        per_class[name] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": CLASSES,
    }


def evaluate_binary(
    y_true_pos: np.ndarray,
    scores_pos: np.ndarray,
    preds_pos: np.ndarray,
) -> dict[str, Any]:
    auroc = float(roc_auc_score(y_true_pos, scores_pos))
    return {
        "auroc": round(auroc, 4),
        "f1": round(float(f1_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "support_positive": int(np.sum(y_true_pos == 1)),
        "support_negative": int(np.sum(y_true_pos == 0)),
    }


def plot_confusion_and_binary(
    eval_results: dict[str, Any],
    binary_results: dict[str, Any],
    n_test: int,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]}
    )
    fig.patch.set_facecolor("white")

    model_panels = [
        ("logistic_regression", f"Logistic Regression\n(Chronological Test, n={n_test})"),
        ("random_forest", f"Random Forest\n(Chronological Test, n={n_test})"),
    ]
    cmap = plt.cm.Blues

    for ax, (key, title) in zip(axes[:2], model_panels, strict=True):
        cm = np.asarray(eval_results[key]["confusion_matrix"], dtype=int)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums
        ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASSES)
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        acc = eval_results[key]["accuracy"]
        mf1 = eval_results[key]["macro_f1"]
        ax.set_title(f"{title}\nAcc {acc:.3f} | Macro F1 {mf1:.3f}", pad=10, fontweight="bold")
        for r in range(4):
            for c in range(4):
                val = cm[r, c]
                frac = cm_norm[r, c]
                color = "white" if frac >= 0.55 else "#1a202c"
                ax.text(
                    c,
                    r,
                    f"{val}\n({frac:.0%})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.2,
                    fontweight="bold" if val > 0 else "normal",
                )

    # Right panel: Binary AUROC and F1 comparison bar chart.
    ax_bar = axes[2]
    model_keys = ["flow_mean_baseline", "logistic_regression", "random_forest"]
    model_labels = ["Flow Mean\nThreshold", "Logistic\nRegression", "Random\nForest"]
    x = np.arange(len(model_keys))
    w = 0.20

    cess_auroc = [
        binary_results["feeding_vs_cessation"][m]["feeding_positive"]["auroc"] for m in model_keys
    ]
    cess_f1 = [
        binary_results["feeding_vs_cessation"][m]["cessation_positive"]["f1"] for m in model_keys
    ]
    str_auroc = [binary_results["strong_vs_reduced"][m]["auroc"] for m in model_keys]
    str_f1 = [binary_results["strong_vs_reduced"][m]["f1"] for m in model_keys]

    b1 = ax_bar.bar(x - 1.5 * w, cess_auroc, width=w, label="Feed vs Cess AUROC", color="#1d4e89")
    b2 = ax_bar.bar(x - 0.5 * w, cess_f1, width=w, label="Cessation (None) F1", color="#4d9de0")
    b3 = ax_bar.bar(x + 0.5 * w, str_auroc, width=w, label="Strong vs Red AUROC", color="#2a9d8f")
    b4 = ax_bar.bar(
        x + 1.5 * w,
        str_f1,
        width=w,
        label="Strong Frenzy F1",
        color="#e9c46a",
        edgecolor="#6b5c22",
        linewidth=0.5,
    )

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )

    ax_bar.set_ylim(0.0, 1.24)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(model_labels)
    ax_bar.set_ylabel("Score")
    ax_bar.set_title("Binary Operational Tasks\n(Same Tank Upper Bound)", pad=10, fontweight="bold")
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
    )

    fig.suptitle(
        "UFFIA Feeding Intensity Classification: Chronological Test With 5 s Embargo",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_activity_timeline(
    df: pd.DataFrame,
    split_info: dict[str, Any],
    burst_threshold: float,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.5,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.0), sharex=False)
    fig.patch.set_facecolor("white")

    colors = {
        "None": "#4a5568",
        "Weak": "#2b6cb0",
        "Medium": "#d97706",
        "Strong": "#c53030",
    }

    flow_valid = df[df["split"] != "excluded_intro"]["flow_mean"]
    splash_valid = df[df["split"] != "excluded_intro"]["splash_energy"]
    flow_ymax = float(flow_valid.max()) * 1.28
    splash_ymax = float(splash_valid.max()) * 1.28

    for ax, (clip_id, label, _) in zip(axes.ravel(), CLIP_SPECS, strict=False):
        sub_all = df[df["clip_id"] == clip_id].sort_values("second_idx")
        sub = sub_all[sub_all["split"] != "excluded_intro"]
        t = sub["window_start_s"].to_numpy() + 0.5
        flow = sub["flow_mean"].to_numpy()
        splash = sub["splash_energy"].to_numpy()
        info = split_info["per_clip"][clip_id]

        intro_range = info["intro_range_s"]
        tr_start, tr_end = info["train_range_s"]
        em_start, em_end = info["embargo_range_s"]
        te_start, te_end = info["test_range_s"]

        if intro_range:
            ax.axvspan(
                intro_range[0],
                intro_range[1],
                facecolor="#e2e8f0",
                alpha=0.85,
                hatch="xxx",
                edgecolor="#64748b",
                linewidth=0.4,
                zorder=0,
            )
        ax.axvspan(tr_start, tr_end, facecolor="#dbeafe", alpha=0.55, zorder=0)
        ax.axvspan(
            em_start,
            em_end,
            facecolor="#fed7aa",
            alpha=0.65,
            hatch="///",
            edgecolor="#c2410c",
            linewidth=0.4,
            zorder=0,
        )
        ax.axvspan(te_start, te_end, facecolor="#dcfce7", alpha=0.55, zorder=0)

        ax.plot(
            t,
            flow,
            color=colors[label],
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Flow mean (px/step)",
            zorder=3,
        )
        ax.set_ylim(0.0, flow_ymax)
        ax.set_xlim(0.0, te_end)
        ax.set_ylabel("Flow mean (px/step)", color=colors[label])
        ax.tick_params(axis="y", labelcolor=colors[label])
        ax.set_xlabel("Clip time (s)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

        ax2 = ax.twinx()
        ax2.plot(
            t,
            splash,
            color="#0d9488",
            linewidth=1.6,
            linestyle="-.",
            marker="s",
            markersize=2.8,
            alpha=0.9,
            label="Splash energy (Lap delta)",
            zorder=2,
        )
        ax2.set_ylim(0.0, splash_ymax)
        ax2.set_ylabel("Splash energy", color="#0f766e")
        ax2.tick_params(axis="y", labelcolor="#0f766e")

        ax.set_title(
            f"{label} Clip ({info['excluded_intro_windows']} s intro, {info['train_windows']} train, {info['embargo_windows']} embargo, {info['test_windows']} test)",
            fontweight="bold",
            pad=8,
        )
        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)

        if intro_range:
            ax.text(
                (intro_range[0] + intro_range[1]) / 2,
                flow_ymax * 0.96,
                "Intro",
                ha="center",
                va="top",
                fontsize=6.6,
                color="#334155",
                fontweight="bold",
            )
        ax.text(
            (tr_start + tr_end) / 2,
            flow_ymax * 0.96,
            "Train",
            ha="center",
            va="top",
            fontsize=8.0,
            color="#1e3a8a",
            fontweight="bold",
        )
        ax.text(
            (em_start + em_end) / 2,
            flow_ymax * 0.96,
            "5 s\nEmb.",
            ha="center",
            va="top",
            fontsize=7.0,
            color="#9a3412",
            fontweight="bold",
        )
        te_label = "Test" if (te_end - te_start) >= 4 else "T"
        ax.text(
            (te_start + te_end) / 2,
            flow_ymax * 0.96,
            te_label,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#14532d",
            fontweight="bold",
        )

    legend_handles = [
        mpatches.Patch(
            facecolor="#e2e8f0",
            edgecolor="#64748b",
            hatch="xxx",
            alpha=0.85,
            label="Excluded intro card / fade",
        ),
        mpatches.Patch(
            facecolor="#dbeafe", edgecolor="#93c5fd", alpha=0.75, label="Train (first 60% valid)"
        ),
        mpatches.Patch(
            facecolor="#fed7aa",
            edgecolor="#c2410c",
            hatch="///",
            alpha=0.75,
            label="Embargo (5 s dropped)",
        ),
        mpatches.Patch(
            facecolor="#dcfce7", edgecolor="#86efac", alpha=0.75, label="Test (chronological tail)"
        ),
        plt.Line2D(
            [0], [0], color="#1f2937", lw=2.0, marker="o", ms=4, label="Flow mean (left axis)"
        ),
        plt.Line2D(
            [0],
            [0],
            color="#0d9488",
            lw=1.6,
            ls="-.",
            marker="s",
            ms=3.5,
            label="Splash energy (right axis)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"UFFIA 1 s School Level Optical Flow and Splash Energy Timelines (Train p90 Pixel Burst = {burst_threshold:.2f} px)",
        fontsize=12.8,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout(rect=(0.0, 0.06, 1.0, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_benchmark(
    raw_dir: Path = RAW_VIDEO_DIR,
    windows_csv: Path = WINDOWS_CSV,
    summary_json: Path = SUMMARY_JSON,
    confusion_png: Path = CONFUSION_PNG,
    timeline_png: Path = TIMELINE_PNG,
) -> dict[str, Any]:
    t_total_start = time.perf_counter()
    manifest_meta = load_manifest_meta(MANIFEST_PATH)

    all_rows: list[dict[str, Any]] = []
    all_flow_buffers: list[np.ndarray] = []
    video_stats: list[dict[str, Any]] = []

    for clip_id, label, filename in CLIP_SPECS:
        vpath = raw_dir / filename
        rows, bufs, cstats = extract_clip_windows(clip_id, label, vpath)
        all_rows.extend(rows)
        all_flow_buffers.extend(bufs)
        video_stats.append(cstats)
        print(
            f"Extracted {clip_id} ({label}): {len(rows)} windows, "
            f"decode={cstats['decode_resize_s']:.2f}s, feat={cstats['feature_compute_s']:.2f}s"
        )

    df = pd.DataFrame(all_rows)
    df, split_info = assign_chronological_splits(
        df, train_frac=TRAIN_FRAC, embargo_seconds=EMBARGO_SECONDS
    )

    # Derive optical flow burst threshold strictly from train split pixels.
    train_indices = df.index[df["split"] == "train"].tolist()
    train_mag_concat = np.concatenate([all_flow_buffers[i] for i in train_indices])
    burst_threshold = float(np.percentile(train_mag_concat.astype(np.float32), BURST_PERCENTILE))
    del train_mag_concat

    t_burst0 = time.perf_counter()
    burst_fracs = [float(np.mean(buf > burst_threshold)) for buf in all_flow_buffers]
    burst_elapsed = time.perf_counter() - t_burst0
    df["flow_burst_frac"] = burst_fracs
    del all_flow_buffers

    # Order columns cleanly and persist windows CSV.
    ordered_cols = [
        "clip_id",
        "file_name",
        "label",
        "label_idx",
        "second_idx",
        "window_start_s",
        "window_end_s",
        "split",
        "n_sampled_frames",
        "frame_luma_min",
        "frame_luma_mean",
        "is_valid_footage",
        "is_excluded_intro",
        *FEATURE_COLUMNS,
    ]
    df = df[ordered_cols]
    windows_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(windows_csv, index=False)

    # Partition strictly into train and untouched test (embargo dropped).
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df["label_idx"].to_numpy(dtype=int)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["label_idx"].to_numpy(dtype=int)

    # Confirm zero NaN or inf values.
    assert np.isfinite(X_train).all(), "Non finite feature values in train"
    assert np.isfinite(X_test).all(), "Non finite feature values in test"

    # 1. Single feature threshold baseline (flow_mean), fit strictly on train.
    flow_thresh_info = fit_single_feature_thresholds(
        train_df["flow_mean"].to_numpy(dtype=np.float64), y_train
    )
    diff_thresh_info = fit_single_feature_thresholds(
        train_df["diff_mean"].to_numpy(dtype=np.float64), y_train
    )

    flow_test_vals = test_df["flow_mean"].to_numpy(dtype=np.float64)
    y_pred_flow = predict_four_class_from_thresholds(flow_test_vals, flow_thresh_info)
    diff_test_vals = test_df["diff_mean"].to_numpy(dtype=np.float64)
    y_pred_diff = predict_four_class_from_thresholds(diff_test_vals, diff_thresh_info)

    # 2. LogisticRegression with StandardScaler fit strictly on train.
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    max_iter=2000,
                ),
            ),
        ]
    )
    t_lr0 = time.perf_counter()
    lr_pipe.fit(X_train, y_train)
    lr_fit_ms = (time.perf_counter() - t_lr0) * 1000.0
    t_lrp0 = time.perf_counter()
    lr_proba = lr_pipe.predict_proba(X_test)
    lr_pred = np.argmax(lr_proba, axis=1)
    lr_pred_ms = (time.perf_counter() - t_lrp0) * 1000.0

    # 3. RandomForestClassifier fit strictly on train.
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    t_rf0 = time.perf_counter()
    rf_clf.fit(X_train, y_train)
    rf_fit_ms = (time.perf_counter() - t_rf0) * 1000.0
    t_rfp0 = time.perf_counter()
    rf_proba = rf_clf.predict_proba(X_test)
    rf_pred = np.argmax(rf_proba, axis=1)
    rf_pred_ms = (time.perf_counter() - t_rfp0) * 1000.0

    # 4 class multiclass evaluations on untouched chronological test set.
    classifiers_eval = {
        "flow_mean_baseline": {
            **evaluate_multiclass(y_test, y_pred_flow),
            "thresholds": flow_thresh_info,
        },
        "diff_mean_baseline": {
            **evaluate_multiclass(y_test, y_pred_diff),
            "thresholds": diff_thresh_info,
        },
        "logistic_regression": {
            **evaluate_multiclass(y_test, lr_pred),
            "fit_ms": round(lr_fit_ms, 3),
            "test_predict_ms_total": round(lr_pred_ms, 3),
            "test_predict_ms_per_window": round(lr_pred_ms / len(X_test), 4),
            "hyperparameters": {
                "scaler": "StandardScaler",
                "class_weight": "balanced",
                "C": 1.0,
                "max_iter": 2000,
                "random_state": RANDOM_SEED,
            },
        },
        "random_forest": {
            **evaluate_multiclass(y_test, rf_pred),
            "fit_ms": round(rf_fit_ms, 3),
            "test_predict_ms_total": round(rf_pred_ms, 3),
            "test_predict_ms_per_window": round(rf_pred_ms / len(X_test), 4),
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 6,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": RANDOM_SEED,
            },
        },
    }

    # Binary Task 1: Feeding vs Cessation (None vs Weak/Medium/Strong).
    y_feed_true = (y_test != CLASS_TO_IDX["None"]).astype(int)
    y_cess_true = (y_test == CLASS_TO_IDX["None"]).astype(int)

    feed_cess_results = {
        "flow_mean_baseline": {
            "feeding_positive": evaluate_binary(
                y_feed_true,
                flow_test_vals,
                (flow_test_vals >= flow_thresh_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
            "cessation_positive": evaluate_binary(
                y_cess_true,
                -flow_test_vals,
                (flow_test_vals < flow_thresh_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
        },
        "diff_mean_baseline": {
            "feeding_positive": evaluate_binary(
                y_feed_true,
                diff_test_vals,
                (diff_test_vals >= diff_thresh_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
            "cessation_positive": evaluate_binary(
                y_cess_true,
                -diff_test_vals,
                (diff_test_vals < diff_thresh_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
        },
        "logistic_regression": {
            "feeding_positive": evaluate_binary(
                y_feed_true,
                1.0 - lr_proba[:, CLASS_TO_IDX["None"]],
                (lr_pred != CLASS_TO_IDX["None"]).astype(int),
            ),
            "cessation_positive": evaluate_binary(
                y_cess_true,
                lr_proba[:, CLASS_TO_IDX["None"]],
                (lr_pred == CLASS_TO_IDX["None"]).astype(int),
            ),
        },
        "random_forest": {
            "feeding_positive": evaluate_binary(
                y_feed_true,
                1.0 - rf_proba[:, CLASS_TO_IDX["None"]],
                (rf_pred != CLASS_TO_IDX["None"]).astype(int),
            ),
            "cessation_positive": evaluate_binary(
                y_cess_true,
                rf_proba[:, CLASS_TO_IDX["None"]],
                (rf_pred == CLASS_TO_IDX["None"]).astype(int),
            ),
        },
    }

    # Binary Task 2: Strong Frenzy vs Reduced Appetite (Strong vs None/Weak).
    sub_mask = np.isin(y_test, [CLASS_TO_IDX["None"], CLASS_TO_IDX["Weak"], CLASS_TO_IDX["Strong"]])
    y_sub = y_test[sub_mask]
    y_strong_true = (y_sub == CLASS_TO_IDX["Strong"]).astype(int)

    lr_sub_proba = lr_proba[sub_mask]
    lr_sub_denom = np.maximum(
        lr_sub_proba[:, CLASS_TO_IDX["None"]]
        + lr_sub_proba[:, CLASS_TO_IDX["Weak"]]
        + lr_sub_proba[:, CLASS_TO_IDX["Strong"]],
        1e-12,
    )
    lr_strong_score = lr_sub_proba[:, CLASS_TO_IDX["Strong"]] / lr_sub_denom
    lr_strong_pred = (lr_pred[sub_mask] == CLASS_TO_IDX["Strong"]).astype(int)

    rf_sub_proba = rf_proba[sub_mask]
    rf_sub_denom = np.maximum(
        rf_sub_proba[:, CLASS_TO_IDX["None"]]
        + rf_sub_proba[:, CLASS_TO_IDX["Weak"]]
        + rf_sub_proba[:, CLASS_TO_IDX["Strong"]],
        1e-12,
    )
    rf_strong_score = rf_sub_proba[:, CLASS_TO_IDX["Strong"]] / rf_sub_denom
    rf_strong_pred = (rf_pred[sub_mask] == CLASS_TO_IDX["Strong"]).astype(int)

    strong_vs_reduced_results = {
        "flow_mean_baseline": evaluate_binary(
            y_strong_true,
            flow_test_vals[sub_mask],
            (flow_test_vals[sub_mask] >= flow_thresh_info["strong_vs_reduced_threshold"]).astype(
                int
            ),
        ),
        "diff_mean_baseline": evaluate_binary(
            y_strong_true,
            diff_test_vals[sub_mask],
            (diff_test_vals[sub_mask] >= diff_thresh_info["strong_vs_reduced_threshold"]).astype(
                int
            ),
        ),
        "logistic_regression": evaluate_binary(y_strong_true, lr_strong_score, lr_strong_pred),
        "random_forest": evaluate_binary(y_strong_true, rf_strong_score, rf_strong_pred),
    }

    binary_tasks = {
        "feeding_vs_cessation": feed_cess_results,
        "strong_vs_reduced": strong_vs_reduced_results,
        "notes": (
            "Feeding vs Cessation treats None as Cessation and Weak/Medium/Strong as Feeding; "
            "both feeding_positive and cessation_positive metrics are reported (AUROC is identical under flip). "
            "Strong vs Reduced subsets test windows to {Strong, None, Weak} excluding Medium."
        ),
    }

    # Feature importance strictly from train split (never using test labels).
    rf_perm = permutation_importance(
        rf_clf, X_train, y_train, scoring="f1_macro", n_repeats=30, random_state=RANDOM_SEED
    )
    lr_perm = permutation_importance(
        lr_pipe, X_train, y_train, scoring="f1_macro", n_repeats=30, random_state=RANDOM_SEED
    )
    lr_coefs = lr_pipe.named_steps["clf"].coef_
    lr_mean_abs_coef = np.mean(np.abs(lr_coefs), axis=0)

    feature_importance_rows = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        feature_importance_rows.append(
            {
                "feature": feat,
                "rf_gini_importance": round(float(rf_clf.feature_importances_[idx]), 4),
                "rf_train_perm_importance_mean": round(float(rf_perm.importances_mean[idx]), 4),
                "rf_train_perm_importance_std": round(float(rf_perm.importances_std[idx]), 4),
                "lr_mean_abs_std_coef": round(float(lr_mean_abs_coef[idx]), 4),
                "lr_train_perm_importance_mean": round(float(lr_perm.importances_mean[idx]), 4),
                "lr_train_perm_importance_std": round(float(lr_perm.importances_std[idx]), 4),
            }
        )
    feature_importance_ranked_rf = sorted(
        feature_importance_rows, key=lambda r: float(str(r["rf_gini_importance"])), reverse=True
    )
    feature_importance_ranked_lr = sorted(
        feature_importance_rows, key=lambda r: float(str(r["lr_mean_abs_std_coef"])), reverse=True
    )

    # Feature summary statistics by label (descriptive across full clips, plus train only).
    per_class_feature_means = {}
    for split_name, subset in [("train", train_df), ("test", test_df)]:
        stats_map = {}
        for cls_name in CLASSES:
            sub = subset[subset["label"] == cls_name]
            stats_map[cls_name] = {
                feat: {
                    "mean": round(float(sub[feat].mean()), 5),
                    "std": round(float(sub[feat].std(ddof=0)), 5),
                }
                for feat in FEATURE_COLUMNS
            }
        per_class_feature_means[split_name] = stats_map

    # Exact CPU latency statistics.
    total_windows = int(len(df))
    total_sampled_frames = int(total_windows * SAMPLE_FPS)
    total_decode_s = sum(v["decode_resize_s"] for v in video_stats)
    total_feat_s = sum(v["feature_compute_s"] for v in video_stats) + burst_elapsed
    total_extract_s = total_decode_s + total_feat_s
    latency = {
        "device": "CPU (OpenCV Farneback plus Laplacian)",
        "working_resolution": f"{WORKING_WIDTH}x{video_stats[0]['working_height']}",
        "sample_fps": SAMPLE_FPS,
        "total_windows": total_windows,
        "total_sampled_frames": total_sampled_frames,
        "decode_resize_total_s": round(total_decode_s, 4),
        "feature_compute_total_s": round(total_feat_s, 4),
        "extraction_total_s": round(total_extract_s, 4),
        "decode_resize_ms_per_window": round(1000.0 * total_decode_s / total_windows, 2),
        "feature_compute_ms_per_window": round(1000.0 * total_feat_s / total_windows, 2),
        "end_to_end_ms_per_window": round(1000.0 * total_extract_s / total_windows, 2),
        "decode_resize_ms_per_frame": round(1000.0 * total_decode_s / total_sampled_frames, 2),
        "feature_compute_ms_per_frame": round(1000.0 * total_feat_s / total_sampled_frames, 2),
        "end_to_end_ms_per_frame": round(1000.0 * total_extract_s / total_sampled_frames, 2),
        "realtime_factor_vs_1s_window": round(1.0 / (total_extract_s / total_windows), 2),
    }

    # Generate figures.
    plot_confusion_and_binary(classifiers_eval, binary_tasks, len(test_df), confusion_png)
    plot_activity_timeline(df, split_info, burst_threshold, timeline_png)

    commit_sha = next(iter(manifest_meta.values()), {}).get("version", "unknown")
    summary = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_repo": "FishMaster93/UFFIA_demopage",
        "source_commit_sha": commit_sha,
        "paper_citation": "Cui et al., Multimodal Fish Feeding Intensity Assessment in Aquaculture (arXiv:2309.05058, Zenodo 11059975)",
        "random_seed": RANDOM_SEED,
        "burst_threshold": {
            "definition": f"pixel level {BURST_PERCENTILE:.0f}th percentile of Farneback flow magnitude across train split windows only",
            "percentile": BURST_PERCENTILE,
            "value_px_per_step": round(burst_threshold, 6),
        },
        "video_stats": video_stats,
        "split_info": split_info,
        "features": FEATURE_COLUMNS,
        "per_class_feature_means": per_class_feature_means,
        "classifiers": classifiers_eval,
        "binary_tasks": binary_tasks,
        "feature_importance": {
            "source_split": "train_only",
            "ranked_by_rf_gini": feature_importance_ranked_rf,
            "ranked_by_lr_abs_std_coef": feature_importance_ranked_lr,
        },
        "latency": latency,
        "pipeline_wall_s": round(time.perf_counter() - t_total_start, 3),
        "caveats": [
            "Single clip chronological splits measure same tank temporal generalization, which is an upper bound on real world performance.",
            "Visual inspection revealed on screen timestamps showing all four demo clips were recorded in the same circular tank on June 24, 2022 within a 7 minute span (Strong 14:38, Medium 14:40, Weak 14:42, None 14:45).",
            "Each demo MP4 begins with a black title card and Gaussian blur fade in transition lasting 2.1 s to 2.8 s; label free luminance and sharpness filtering (min mean gray >= 60.0 and min Laplacian energy >= 50% of bright frame median) marks all 12 leading intro windows (3 s per clip) as excluded_intro in results/feeding_windows.csv before chronological splitting. Untrimmed baseline LogisticRegression collapsed to accuracy 0.3929 and cessation AUROC 0.6491 due to title card Laplacian variance spikes (~94M vs ~2K).",
            "Cross tank, cross lighting, cross stocking density, and cross farm validation using multi session datasets (such as full AV FFIA on Zenodo 11059975) is required before farm deployment.",
            "Medium.mp4 is only 17.03 s long (14 valid footage seconds after 3 s intro trim), so after the 60% train allocation (8 s) and 5 s embargo it yields only 1 chronological test window, making per class Medium test precision, recall, and macro F1 high variance.",
            "These fixed overhead tank camera feeding videos are standalone behavioral benchmarks and are never paired with GIFAS dissolved oxygen/sonar logs or Preore freshwater trout water logs.",
            "Public repository FishMaster93/UFFIA_demopage has no explicit SPDX license file; verify reuse terms before external redistribution.",
        ],
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSummary written to", summary_json)
    print(f"Burst threshold (train p90): {burst_threshold:.4f} px/step")
    print(
        f"Splits: train={split_info['train_windows']}, embargo={split_info['embargo_windows']}, test={split_info['test_windows']}"
    )
    for m in ("flow_mean_baseline", "diff_mean_baseline", "logistic_regression", "random_forest"):
        c = classifiers_eval[m]
        fc = feed_cess_results[m]["feeding_positive"]
        sr = strong_vs_reduced_results[m]
        print(
            f"  {m:20s} | acc={c['accuracy']:.4f} | macro_f1={c['macro_f1']:.4f} | "
            f"cess_auroc={fc['auroc']:.4f} | strong_auroc={sr['auroc']:.4f}"
        )
    print(
        f"Latency: {latency['end_to_end_ms_per_window']:.2f} ms/window "
        f"({latency['end_to_end_ms_per_frame']:.2f} ms/frame, "
        f"{latency['realtime_factor_vs_1s_window']:.2f}x realtime)"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run UFFIA school level feeding intensity benchmark."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_VIDEO_DIR)
    parser.add_argument("--windows-csv", type=Path, default=WINDOWS_CSV)
    parser.add_argument("--summary-json", type=Path, default=SUMMARY_JSON)
    parser.add_argument("--confusion-png", type=Path, default=CONFUSION_PNG)
    parser.add_argument("--timeline-png", type=Path, default=TIMELINE_PNG)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        raw_dir=args.raw_dir,
        windows_csv=args.windows_csv,
        summary_json=args.summary_json,
        confusion_png=args.confusion_png,
        timeline_png=args.timeline_png,
    )
