"""Temporal multivariate fish feeding intensity benchmark using TimestralClassifier.

Matches the exact 1 second window boundaries, clip IDs, labels, and chronological
splits (12 excluded_intro, 61 train, 20 embargo with exact 5.0 s gap, 24 test) from
results/feeding_windows.csv and results/feeding_summary.json.

CRITICAL DATA HYGIENE FINDING:
Inspection of native 30 fps frame differences in the four UFFIA demo MP4s revealed
exact period 6 frame duplication (25 fps source converted to 30 fps telecine, with
one near duplicate frame every 6 frames at diff_mean <= 0.115 versus >= 0.325 for real
motion). Crucially, the duplicate offset mod 6 differs by clip (None: 1, Weak: 3,
Medium: 4, Strong: 4). When sampled naively at 15 fps (stride 2 native frames), every
1 second window exhibits a frozen period 3 trough whose phase uniquely identifies None
(mod 3 == 0), Weak (mod 3 == 1), and Medium/Strong (mod 3 == 2). Sequence classifiers
like TimestralClassifier achieve a spurious 1.0000 accuracy on raw 15 fps by reading
that encoding phase shortcut even under per window instance normalization.

Therefore this script runs BOTH:
1. Artifact free deduplicated true 25 fps (T = 24 uniform 40 ms transitions strictly
   inside [second_idx, second_idx + 1.0), dropping duplicate frames where
   mean(absdiff) < 0.15; every one of the 105 valid windows has exactly 25 unique
   frames and zero telecine or resampling beat).
2. Raw naive 15 fps (T = 15 transitions, stride 2 native 30 fps) recorded strictly
   as a telecine phase shortcut audit alongside the per clip period 6 diagnostic.

Scientific caveat: single clip chronological splits measure same tank temporal
generalization (an upper bound). All four demo clips come from the same circular tank
on June 24, 2022 within a seven minute span. Never pair these videos with GIFAS or
Preore water logs.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from timestral_ops.classifier import TimestralClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "feeding" / "FFIA"
WINDOWS_CSV = PROJECT_ROOT / "results" / "feeding_windows.csv"
BASELINE_JSON = PROJECT_ROOT / "results" / "feeding_summary.json"
OUT_JSON = PROJECT_ROOT / "results" / "feeding_timestral_summary.json"
OUT_PNG = PROJECT_ROOT / "reports" / "figures" / "feeding_timestral_comparison.png"

CLASSES = ["None", "Weak", "Medium", "Strong"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
CLIP_FILES = {
    "none_clip": "None.mp4",
    "weak_clip": "Weak.mp4",
    "medium_clip": "Medium.mp4",
    "strong_clip": "Strong.mp4",
}

CHANNELS = [
    "flow_mean",
    "flow_p95",
    "diff_mean",
    "diff_p95",
    "top_third_motion_share",
    "splash_energy",
]

NAIVE_FPS = 15
NAIVE_STEPS = 15
DEDUP_STEPS = 24
DUP_DIFF_THRESHOLD = 0.15
WORKING_WIDTH = 320
MODEL_REPO = "mistralai/Timestral-5M"
EXPECTED_MODEL_SHA = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
RANDOM_SEED = 42


def get_cached_model_sha(repo_id: str = MODEL_REPO) -> str:
    """Read cached HuggingFace revision SHA if present."""
    slug = f"models--{repo_id.replace('/', '--')}"
    ref_path = Path.home() / ".cache" / "huggingface" / "hub" / slug / "refs" / "main"
    if ref_path.exists():
        return ref_path.read_text(encoding="utf-8").strip()
    return "unknown"


def verify_splits(df: pd.DataFrame) -> dict[str, Any]:
    """Verify exact window counts, zero overlap, and >= 5.0 s chronological embargo gap."""
    assert len(df) == 117, f"Expected 117 rows in feeding_windows.csv, got {len(df)}"
    counts = df["split"].value_counts().to_dict()
    assert counts.get("excluded_intro") == 12, f"Unexpected excluded_intro count: {counts}"
    assert counts.get("train") == 61, f"Unexpected train count: {counts}"
    assert counts.get("embargo") == 20, f"Unexpected embargo count: {counts}"
    assert counts.get("test") == 24, f"Unexpected test count: {counts}"

    per_clip: dict[str, Any] = {}
    min_gap = float("inf")
    for clip_id in CLIP_FILES:
        sub = df[df["clip_id"] == clip_id].sort_values("second_idx")
        tr = sub[sub["split"] == "train"]
        em = sub[sub["split"] == "embargo"]
        te = sub[sub["split"] == "test"]
        ex = sub[sub["split"] == "excluded_intro"]

        tr_set = set(tr["second_idx"].astype(int).tolist())
        em_set = set(em["second_idx"].astype(int).tolist())
        te_set = set(te["second_idx"].astype(int).tolist())
        ex_set = set(ex["second_idx"].astype(int).tolist())
        assert tr_set.isdisjoint(te_set), f"Train and test overlap in {clip_id}"
        assert tr_set.isdisjoint(em_set), f"Train and embargo overlap in {clip_id}"
        assert em_set.isdisjoint(te_set), f"Embargo and test overlap in {clip_id}"
        assert ex_set.isdisjoint(tr_set | em_set | te_set), f"Intro overlap in {clip_id}"

        max_train_end = float(tr["window_end_s"].max())
        min_test_start = float(te["window_start_s"].min())
        gap_s = min_test_start - max_train_end
        assert gap_s >= 5.0, f"Embargo gap < 5.0 s in {clip_id}: {gap_s}"
        min_gap = min(min_gap, gap_s)

        per_clip[clip_id] = {
            "label": str(sub["label"].iloc[0]),
            "excluded_intro": int(len(ex)),
            "train": int(len(tr)),
            "embargo": int(len(em)),
            "test": int(len(te)),
            "max_train_end_s": max_train_end,
            "min_test_start_s": min_test_start,
            "gap_end_to_start_s": gap_s,
        }

    return {
        "raw_total_windows": int(len(df)),
        "excluded_intro_windows": int(counts["excluded_intro"]),
        "train_windows": int(counts["train"]),
        "embargo_windows": int(counts["embargo"]),
        "test_windows": int(counts["test"]),
        "zero_overlap_verified": True,
        "min_gap_end_to_start_s": float(min_gap),
        "per_clip": per_clip,
    }


def compute_pair_features(
    g0: np.ndarray,
    g1: np.ndarray,
    lap_var_0: float,
    lap_var_1: float,
    top_cut: int,
) -> tuple[float, float, float, float, float, float]:
    """Compute the 6 school level signals for one adjacent frame pair."""
    diff = cv2.absdiff(g1, g0)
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
    total_energy = float(mag.sum(dtype=np.float64))
    top_energy = float(mag[:top_cut, :].sum(dtype=np.float64))
    top_share = (top_energy / total_energy) if total_energy > 1e-12 else 0.0
    splash_delta = abs(lap_var_1 - lap_var_0)
    return (
        float(np.mean(mag)),
        float(np.percentile(mag, 95)),
        float(np.mean(diff)),
        float(np.percentile(diff, 95)),
        float(top_share),
        float(splash_delta),
    )


def mean_within_window_autocorr(
    sequences: np.ndarray, channel_idx: int, lags: tuple[int, ...] = (1, 2, 3, 4, 5)
) -> dict[str, float]:
    """Compute mean within window lag autocorrelation for a given channel."""
    out: dict[str, float] = {}
    for lag in lags:
        vals: list[float] = []
        for i in range(sequences.shape[0]):
            s = sequences[i, channel_idx, :].astype(np.float64)
            std = float(np.std(s))
            if std < 1e-8:
                continue
            z = (s - np.mean(s)) / std
            vals.append(float(np.mean(z[:-lag] * z[lag:])))
        out[f"lag_{lag}"] = round(float(np.mean(vals)), 4) if vals else 0.0
    return out


def extract_all_sequences(
    df: pd.DataFrame,
    raw_dir: Path = RAW_VIDEO_DIR,
    working_width: int = WORKING_WIDTH,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Decode each clip ONCE sequentially and build both:

    1. dedup_seqs: (117, 6, 24) clean deduplicated true 25 fps sequences for all valid
       windows (excluded_intro windows left zeros as they are never used in train/embargo/test).
    2. naive_seqs: (117, 6, 15) raw 30 fps stride 2 sequences across all 117 windows.
    Also records exact per clip period 6 telecine duplicate diagnostics.
    """
    n_win = len(df)
    dedup_seqs = np.zeros((n_win, len(CHANNELS), DEDUP_STEPS), dtype=np.float32)
    naive_seqs = np.zeros((n_win, len(CHANNELS), NAIVE_STEPS), dtype=np.float32)

    decode_total_s = 0.0
    dedup_feat_s = 0.0
    naive_feat_s = 0.0
    total_native_frames = 0
    total_dedup_unique_frames = 0
    telecine_diag: dict[str, Any] = {}
    clip_stats_dedup: list[dict[str, Any]] = []
    clip_stats_naive: list[dict[str, Any]] = []

    for clip_id, filename in CLIP_FILES.items():
        video_path = raw_dir / filename
        if not video_path.exists():
            raise FileNotFoundError(f"Missing video file: {video_path}")

        clip_rows = df[df["clip_id"] == clip_id].sort_values("second_idx")
        max_sec = int(clip_rows["second_idx"].max())
        max_frame_needed = (max_sec + 1) * 30

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scale = working_width / float(orig_w)
        work_w = working_width
        work_h = int(round(orig_h * scale))
        if work_h % 2 == 1:
            work_h += 1
        top_cut = work_h // 3

        assert abs(fps - 30.0) < 1e-3, f"Expected 30 fps clip {filename}, got {fps}"

        t_dec0 = time.perf_counter()
        frames_gray: list[np.ndarray] = []
        while len(frames_gray) <= max_frame_needed:
            ok, bgr = cap.read()
            if not ok:
                break
            resized = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            frames_gray.append(gray)
        cap.release()
        clip_dec_s = time.perf_counter() - t_dec0
        decode_total_s += clip_dec_s
        total_native_frames += len(frames_gray)
        assert len(frames_gray) > max_frame_needed, (
            f"Decoded {len(frames_gray)} frames in {filename}, need > {max_frame_needed}"
        )

        # Native 30 fps adjacent frame diff diagnostic for valid footage (frames >= 90).
        native_diffs = [
            float(np.mean(cv2.absdiff(frames_gray[k], frames_gray[k - 1])))
            for k in range(1, max_frame_needed + 1)
        ]
        valid_diffs = np.asarray(native_diffs[90:], dtype=np.float64)
        med_by_mod6 = [round(float(np.median(valid_diffs[p::6])), 4) for p in range(6)]
        dup_offset = int(np.argmin(med_by_mod6))
        dup_frac = float(np.mean(valid_diffs < DUP_DIFF_THRESHOLD))
        true_fps_est = 30.0 * (1.0 - dup_frac)

        # Precompute Laplacian variance only for frames we actually touch.
        lap_cache: dict[int, float] = {}

        def get_lap_var(
            fidx: int,
            _frames_gray: list[np.ndarray] = frames_gray,
            _lap_cache: dict[int, float] = lap_cache,
        ) -> float:
            if fidx not in _lap_cache:
                lap = cv2.Laplacian(_frames_gray[fidx], cv2.CV_32F, ksize=3)
                _lap_cache[fidx] = float(np.var(lap))
            return _lap_cache[fidx]

        # 1. Deduplicated true 25 fps extraction strictly inside [sec, sec + 1.0) for valid windows.
        t_df0 = time.perf_counter()
        valid_kept_count = 0
        dedup_max_dup = 0.0
        dedup_min_real = float("inf")
        pair_cache_dedup: dict[
            tuple[int, int], tuple[float, float, float, float, float, float]
        ] = {}

        for row in clip_rows.itertuples():
            if row.split == "excluded_intro":
                continue
            sec = int(row.second_idx)
            start_f = sec * 30
            end_f = (sec + 1) * 30
            kept_indices = [start_f]
            for k in range(start_f + 1, end_f):
                d = native_diffs[k - 1]
                if d < DUP_DIFF_THRESHOLD:
                    dedup_max_dup = max(dedup_max_dup, d)
                else:
                    dedup_min_real = min(dedup_min_real, d)
                    kept_indices.append(k)
            assert len(kept_indices) == DEDUP_STEPS + 1, (
                f"{filename} sec={sec} expected {DEDUP_STEPS + 1} unique frames, got {len(kept_indices)}"
            )
            valid_kept_count += len(kept_indices)
            for t in range(DEDUP_STEPS):
                a, b = kept_indices[t], kept_indices[t + 1]
                key = (a, b)
                if key not in pair_cache_dedup:
                    pair_cache_dedup[key] = compute_pair_features(
                        frames_gray[a], frames_gray[b], get_lap_var(a), get_lap_var(b), top_cut
                    )
                vals = pair_cache_dedup[key]
                for c_idx in range(len(CHANNELS)):
                    dedup_seqs[int(row.Index), c_idx, t] = vals[c_idx]
        clip_dedup_feat_s = time.perf_counter() - t_df0
        dedup_feat_s += clip_dedup_feat_s
        total_dedup_unique_frames += valid_kept_count

        # 2. Naive raw 15 fps extraction (stride 2 native 30 fps) across valid windows.
        t_nf0 = time.perf_counter()
        pair_cache_naive: dict[
            tuple[int, int], tuple[float, float, float, float, float, float]
        ] = {}
        for row in clip_rows.itertuples():
            if row.split == "excluded_intro":
                continue
            sec = int(row.second_idx)
            idxs = [sec * 30 + 2 * k for k in range(NAIVE_STEPS + 1)]
            for t in range(NAIVE_STEPS):
                a, b = idxs[t], idxs[t + 1]
                key = (a, b)
                if key not in pair_cache_naive:
                    pair_cache_naive[key] = compute_pair_features(
                        frames_gray[a], frames_gray[b], get_lap_var(a), get_lap_var(b), top_cut
                    )
                vals = pair_cache_naive[key]
                for c_idx in range(len(CHANNELS)):
                    naive_seqs[int(row.Index), c_idx, t] = vals[c_idx]
        clip_naive_feat_s = time.perf_counter() - t_nf0
        naive_feat_s += clip_naive_feat_s

        # Record naive 15 fps mod 3 trough phase strictly on valid windows.
        valid_idxs = clip_rows.index[clip_rows["split"] != "excluded_intro"].to_numpy()
        diff_idx = CHANNELS.index("diff_mean")
        valid_naive_dm = naive_seqs[valid_idxs, diff_idx, :]
        mod3_means = [round(float(np.mean(valid_naive_dm[:, p::3])), 4) for p in range(3)]
        trough_mod3 = int(np.argmin(mod3_means))

        telecine_diag[clip_id] = {
            "file_name": filename,
            "label": str(clip_rows["label"].iloc[0]),
            "reported_frames": reported_frames,
            "native_med_diff_by_mod6": med_by_mod6,
            "dup_offset_mod6": dup_offset,
            "dup_frac_below_threshold": round(dup_frac, 4),
            "estimated_true_fps": round(true_fps_est, 2),
            "dedup_max_dropped_diff": round(dedup_max_dup, 4),
            "dedup_min_kept_diff": round(dedup_min_real, 4),
            "dedup_unique_frames_per_valid_window": DEDUP_STEPS + 1,
            "naive_15fps_diff_mean_by_mod3": mod3_means,
            "naive_15fps_trough_mod3": trough_mod3,
            "naive_15fps_diff_autocorr": mean_within_window_autocorr(valid_naive_dm[:, None, :], 0),
            "dedup_25fps_diff_autocorr": mean_within_window_autocorr(
                dedup_seqs[valid_idxs, diff_idx : diff_idx + 1, :], 0
            ),
        }

        clip_stats_dedup.append(
            {
                "clip_id": clip_id,
                "valid_windows": int(len(valid_idxs)),
                "unique_frames": int(valid_kept_count),
                "unique_flow_pairs": int(len(pair_cache_dedup)),
                "feature_compute_s": round(clip_dedup_feat_s, 4),
            }
        )
        clip_stats_naive.append(
            {
                "clip_id": clip_id,
                "all_windows": int(len(clip_rows)),
                "unique_flow_pairs": int(len(pair_cache_naive)),
                "feature_compute_s": round(clip_naive_feat_s, 4),
            }
        )
        print(
            f"{clip_id:11s} | dup_offset={dup_offset} (frac={dup_frac:.4f}, true_fps~{true_fps_est:.2f}) | "
            f"naive_trough_mod3={trough_mod3} | lag3 naive={telecine_diag[clip_id]['naive_15fps_diff_autocorr']['lag_3']:+.3f} "
            f"vs dedup={telecine_diag[clip_id]['dedup_25fps_diff_autocorr']['lag_3']:+.3f} | "
            f"dec={clip_dec_s:.2f}s feat_dedup={clip_dedup_feat_s:.2f}s feat_naive={clip_naive_feat_s:.2f}s",
            flush=True,
        )

    assert np.isfinite(dedup_seqs).all(), "Non finite values in dedup sequences"
    assert np.isfinite(naive_seqs).all(), "Non finite values in naive sequences"

    n_valid = int((df["split"] != "excluded_intro").sum())
    dedup_dec_est_s = decode_total_s * (n_valid / float(n_win))
    dedup_ext_s = dedup_dec_est_s + dedup_feat_s
    naive_ext_s = decode_total_s + naive_feat_s

    dedup_latency = {
        "device": "CPU (OpenCV Farneback plus Laplacian)",
        "working_resolution": f"{WORKING_WIDTH}x180",
        "effective_fps": 25,
        "sequence_steps": DEDUP_STEPS,
        "channels": CHANNELS,
        "valid_windows": n_valid,
        "total_unique_frames": total_dedup_unique_frames,
        "decode_resize_full_clip_s": round(decode_total_s, 4),
        "decode_resize_est_valid_s": round(dedup_dec_est_s, 4),
        "feature_compute_total_s": round(dedup_feat_s, 4),
        "decode_resize_ms_per_window": round(1000.0 * dedup_dec_est_s / n_valid, 2),
        "feature_compute_ms_per_window": round(1000.0 * dedup_feat_s / n_valid, 2),
        "end_to_end_ms_per_window": round(1000.0 * dedup_ext_s / n_valid, 2),
        "realtime_factor_vs_1s_window": round(1.0 / (dedup_ext_s / n_valid), 2),
        "per_clip": clip_stats_dedup,
    }
    naive_latency = {
        "device": "CPU (OpenCV Farneback plus Laplacian)",
        "working_resolution": f"{WORKING_WIDTH}x180",
        "sample_fps": NAIVE_FPS,
        "sequence_steps": NAIVE_STEPS,
        "channels": CHANNELS,
        "total_windows": n_win,
        "total_native_decoded_frames": total_native_frames,
        "decode_resize_full_clip_s": round(decode_total_s, 4),
        "feature_compute_total_s": round(naive_feat_s, 4),
        "decode_resize_ms_per_window": round(1000.0 * decode_total_s / n_win, 2),
        "feature_compute_ms_per_window": round(1000.0 * naive_feat_s / n_win, 2),
        "end_to_end_ms_per_window": round(1000.0 * naive_ext_s / n_win, 2),
        "realtime_factor_vs_1s_window": round(1.0 / (naive_ext_s / n_win), 2),
        "per_clip": clip_stats_naive,
    }
    return dedup_seqs, naive_seqs, dedup_latency, naive_latency, telecine_diag


def summarize_sequences(seq: np.ndarray) -> np.ndarray:
    """Compute tabular summary features (mean, std, min, p95, max) per channel."""
    means = np.mean(seq, axis=2)
    stds = np.std(seq, axis=2)
    mins = np.min(seq, axis=2)
    p95s = np.percentile(seq, 95, axis=2)
    maxs = np.max(seq, axis=2)
    return np.concatenate([means, stds, mins, p95s, maxs], axis=1).astype(np.float64)


def fit_single_feature_thresholds(values_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    """Fit median midpoint thresholds strictly on train split."""
    medians = {name: float(np.median(values_train[y_train == i])) for i, name in enumerate(CLASSES)}
    ordered = sorted(CLASSES, key=lambda name: medians[name])
    cutpoints = [
        0.5 * (medians[ordered[i]] + medians[ordered[i + 1]]) for i in range(len(ordered) - 1)
    ]
    none_vals = values_train[y_train == CLASS_TO_IDX["None"]]
    feed_vals = values_train[y_train != CLASS_TO_IDX["None"]]
    strong_vals = values_train[y_train == CLASS_TO_IDX["Strong"]]
    reduced_vals = values_train[np.isin(y_train, [CLASS_TO_IDX["None"], CLASS_TO_IDX["Weak"]])]
    return {
        "train_class_medians": medians,
        "median_order_ascending": ordered,
        "four_class_cutpoints": cutpoints,
        "feeding_vs_cessation_threshold": 0.5
        * (float(np.median(none_vals)) + float(np.median(feed_vals))),
        "strong_vs_reduced_threshold": 0.5
        * (float(np.median(reduced_vals)) + float(np.median(strong_vals))),
    }


def predict_from_thresholds(values: np.ndarray, info: dict[str, Any]) -> np.ndarray:
    ordered = info["median_order_ascending"]
    cuts = info["four_class_cutpoints"]
    return np.array(
        [CLASS_TO_IDX[ordered[int(np.searchsorted(cuts, v, side="right"))]] for v in values],
        dtype=int,
    )


def evaluate_multiclass(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    per_class = {
        name: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, name in enumerate(CLASSES)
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
    y_true_pos: np.ndarray, scores_pos: np.ndarray, preds_pos: np.ndarray
) -> dict[str, Any]:
    return {
        "auroc": round(float(roc_auc_score(y_true_pos, scores_pos)), 4),
        "f1": round(float(f1_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_pos, preds_pos, zero_division=0)), 4),
        "support_positive": int(np.sum(y_true_pos == 1)),
        "support_negative": int(np.sum(y_true_pos == 0)),
    }


def evaluate_binary_from_probs(
    y_test: np.ndarray, probs: np.ndarray, preds: np.ndarray
) -> dict[str, Any]:
    """Compute Feeding vs Cessation and Strong vs Reduced metrics matching feeding_benchmark.py."""
    y_feed_true = (y_test != CLASS_TO_IDX["None"]).astype(int)
    y_cess_true = (y_test == CLASS_TO_IDX["None"]).astype(int)
    feed_cess = {
        "feeding_positive": evaluate_binary(
            y_feed_true,
            1.0 - probs[:, CLASS_TO_IDX["None"]],
            (preds != CLASS_TO_IDX["None"]).astype(int),
        ),
        "cessation_positive": evaluate_binary(
            y_cess_true,
            probs[:, CLASS_TO_IDX["None"]],
            (preds == CLASS_TO_IDX["None"]).astype(int),
        ),
    }

    sub_mask = np.isin(y_test, [CLASS_TO_IDX["None"], CLASS_TO_IDX["Weak"], CLASS_TO_IDX["Strong"]])
    y_sub = y_test[sub_mask]
    y_strong_true = (y_sub == CLASS_TO_IDX["Strong"]).astype(int)
    sub_proba = probs[sub_mask]
    denom = np.maximum(
        sub_proba[:, CLASS_TO_IDX["None"]]
        + sub_proba[:, CLASS_TO_IDX["Weak"]]
        + sub_proba[:, CLASS_TO_IDX["Strong"]],
        1e-12,
    )
    strong_score = sub_proba[:, CLASS_TO_IDX["Strong"]] / denom
    strong_pred = (preds[sub_mask] == CLASS_TO_IDX["Strong"]).astype(int)
    strong_red = evaluate_binary(y_strong_true, strong_score, strong_pred)
    return {
        "feeding_vs_cessation": feed_cess,
        "strong_vs_reduced": strong_red,
    }


def compute_channel_stats(sequences: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        sub = sequences[y == cls_idx]
        out[cls_name] = {
            ch: {
                "mean_level": round(float(np.mean(sub[:, ci, :])), 5),
                "std_across_windows": round(float(np.std(np.mean(sub[:, ci, :], axis=1))), 5),
                "mean_within_window_std": round(float(np.mean(np.std(sub[:, ci, :], axis=1))), 5),
            }
            for ci, ch in enumerate(CHANNELS)
        }
    return out


def round_loo_scores(loo_scores: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in loo_scores.items():
        out[k] = {mk: (round(mv, 6) if isinstance(mv, float) else mv) for mk, mv in v.items()}
    return out


def align_probs(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    out = np.zeros((probs.shape[0], len(CLASSES)), dtype=np.float64)
    for col, cls_val in enumerate(classes):
        out[:, int(cls_val)] = probs[:, col]
    return out


def run_timestral_variant(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    shifts: tuple[int, ...],
    min_series_len: int,
    feature_preset: str,
    extract_ms_per_window: float,
) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    clf = TimestralClassifier.from_pretrained(
        MODEL_REPO,
        device="cpu",
        local_files_only=True,
        encoding_mode="dual_causal",
        shifts=shifts,
        min_series_len=min_series_len,
        feature_preset=feature_preset,
        head="auto",
        seed=RANDOM_SEED,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    t_fit0 = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    t_pred0 = time.perf_counter()
    probs_raw = clf.predict_proba(X_test)
    pred_ms_total = (time.perf_counter() - t_pred0) * 1000.0
    assert clf.classes_ is not None and clf.selected_mode_ is not None
    probs = align_probs(probs_raw, clf.classes_)
    preds = np.argmax(probs, axis=1)

    mc = evaluate_multiclass(y_test, preds)
    bn = evaluate_binary_from_probs(y_test, probs, preds)
    pred_ms_per_win = pred_ms_total / float(len(X_test))

    print(
        f"  {name:34s} | mode={clf.selected_mode_:22s} | "
        f"acc={mc['accuracy']:.4f} | mf1={mc['macro_f1']:.4f} | "
        f"cess_auc={bn['feeding_vs_cessation']['feeding_positive']['auroc']:.4f} | "
        f"frenzy_auc={bn['strong_vs_reduced']['auroc']:.4f} | "
        f"fit={fit_ms:.0f}ms | pred={pred_ms_per_win:.1f}ms/w"
    )
    return {
        "name": name,
        "config": {
            "model_repo": MODEL_REPO,
            "device": "cpu",
            "encoding_mode": "dual_causal",
            "shifts": list(shifts),
            "min_series_len": int(min_series_len),
            "raw_input_shape_per_window": [int(X_train.shape[1]), int(X_train.shape[2])],
            "upsampled_internally_to": int(max(min_series_len, X_train.shape[2])),
            "feature_preset": feature_preset,
            "head": "auto",
            "patch_size": int(clf.encoder.patch_size),
            "d_model": int(clf.encoder.d_model),
            "num_layers": int(clf.encoder.num_layers),
            "seed": RANDOM_SEED,
        },
        "selected_mode": clf.selected_mode_,
        "loo_scores": round_loo_scores(clf.loo_scores_),
        "multiclass": mc,
        "binary_tasks": bn,
        "latency": {
            "model_load_ms": round(load_ms, 2),
            "fit_ms_total": round(fit_ms, 2),
            "fit_ms_per_train_window": round(fit_ms / float(len(X_train)), 2),
            "test_predict_ms_total": round(pred_ms_total, 2),
            "test_predict_ms_per_window": round(pred_ms_per_win, 2),
            "extraction_plus_predict_ms_per_window": round(
                extract_ms_per_window + pred_ms_per_win, 2
            ),
        },
        "test_predictions": [int(p) for p in preds],
        "test_probabilities": [[round(float(x), 5) for x in row] for row in probs],
    }


def run_suite(
    suite_label: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ext_ms_per_win: float,
    no_upsample_shifts: tuple[int, ...],
    include_no_upsample: bool = True,
) -> dict[str, Any]:
    """Run diff_mean threshold, sequence summary RF, and TimestralClassifier variants."""
    print(
        f"\n=== Suite: {suite_label} | shape X_train={X_train.shape}, X_test={X_test.shape} ===",
        flush=True,
    )
    results: dict[str, Any] = {}

    diff_idx = CHANNELS.index("diff_mean")
    dm_train = np.mean(X_train[:, diff_idx, :], axis=1)
    dm_test = np.mean(X_test[:, diff_idx, :], axis=1)
    dm_info = fit_single_feature_thresholds(dm_train, y_train)
    dm_pred = predict_from_thresholds(dm_test, dm_info)
    y_feed_true = (y_test != CLASS_TO_IDX["None"]).astype(int)
    y_cess_true = (y_test == CLASS_TO_IDX["None"]).astype(int)
    sub_mask = np.isin(y_test, [CLASS_TO_IDX["None"], CLASS_TO_IDX["Weak"], CLASS_TO_IDX["Strong"]])
    y_strong_true = (y_test[sub_mask] == CLASS_TO_IDX["Strong"]).astype(int)

    dm_mc = evaluate_multiclass(y_test, dm_pred)
    dm_bn = {
        "feeding_vs_cessation": {
            "feeding_positive": evaluate_binary(
                y_feed_true,
                dm_test,
                (dm_test >= dm_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
            "cessation_positive": evaluate_binary(
                y_cess_true,
                -dm_test,
                (dm_test < dm_info["feeding_vs_cessation_threshold"]).astype(int),
            ),
        },
        "strong_vs_reduced": evaluate_binary(
            y_strong_true,
            dm_test[sub_mask],
            (dm_test[sub_mask] >= dm_info["strong_vs_reduced_threshold"]).astype(int),
        ),
    }
    print(
        f"  {'diff_mean_baseline':34s} | acc={dm_mc['accuracy']:.4f} | mf1={dm_mc['macro_f1']:.4f} | "
        f"cess_auc={dm_bn['feeding_vs_cessation']['feeding_positive']['auroc']:.4f} | "
        f"frenzy_auc={dm_bn['strong_vs_reduced']['auroc']:.4f}"
    )
    results["diff_mean_baseline"] = {
        "name": f"diff_mean_{suite_label}",
        "multiclass": dm_mc,
        "binary_tasks": dm_bn,
        "thresholds": dm_info,
        "latency": {
            "fit_ms_total": 0.0,
            "test_predict_ms_per_window": 0.0,
            "extraction_plus_predict_ms_per_window": round(ext_ms_per_win, 2),
        },
    }

    X_train_tab = summarize_sequences(X_train)
    X_test_tab = summarize_sequences(X_test)
    rf_seq = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    t_rf0 = time.perf_counter()
    rf_seq.fit(X_train_tab, y_train)
    rf_fit_ms = (time.perf_counter() - t_rf0) * 1000.0
    t_rfp0 = time.perf_counter()
    rf_probs = rf_seq.predict_proba(X_test_tab)
    rf_pred_ms = (time.perf_counter() - t_rfp0) * 1000.0
    rf_preds = np.argmax(rf_probs, axis=1)
    rf_mc = evaluate_multiclass(y_test, rf_preds)
    rf_bn = evaluate_binary_from_probs(y_test, rf_probs, rf_preds)
    print(
        f"  {'RF_seq_stats':34s} | acc={rf_mc['accuracy']:.4f} | mf1={rf_mc['macro_f1']:.4f} | "
        f"cess_auc={rf_bn['feeding_vs_cessation']['feeding_positive']['auroc']:.4f} | "
        f"frenzy_auc={rf_bn['strong_vs_reduced']['auroc']:.4f} | "
        f"fit={rf_fit_ms:.0f}ms | pred={rf_pred_ms / len(X_test):.3f}ms/w"
    )
    results["RF_seq_stats"] = {
        "name": f"RF_seq_stats_{suite_label}",
        "feature_summary": f"mean, std, min, p95, max across {X_train.shape[2]} steps for each of 6 channels (30 features)",
        "multiclass": rf_mc,
        "binary_tasks": rf_bn,
        "latency": {
            "fit_ms_total": round(rf_fit_ms, 2),
            "test_predict_ms_total": round(rf_pred_ms, 2),
            "test_predict_ms_per_window": round(rf_pred_ms / float(len(X_test)), 4),
            "extraction_plus_predict_ms_per_window": round(
                ext_ms_per_win + rf_pred_ms / float(len(X_test)), 2
            ),
        },
        "test_predictions": [int(p) for p in rf_preds],
    }

    t_len = int(X_train.shape[2])
    results["TimestralOps_5M_pure"] = run_timestral_variant(
        name=f"TimestralOps_5M_pure_{suite_label}",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        shifts=(0, 8, 16, 24),
        min_series_len=128,
        feature_preset="pure",
        extract_ms_per_window=ext_ms_per_win,
    )
    results["TimestralOps_5M_hybrid"] = run_timestral_variant(
        name=f"TimestralOps_5M_hybrid_{suite_label}",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        shifts=(0, 8, 16, 24),
        min_series_len=128,
        feature_preset="hybrid",
        extract_ms_per_window=ext_ms_per_win,
    )
    if include_no_upsample:
        results["TimestralOps_5M_pure_no_upsample"] = run_timestral_variant(
            name=f"TimestralOps_5M_pure_noup_{suite_label}",
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            shifts=no_upsample_shifts,
            min_series_len=t_len,
            feature_preset="pure",
            extract_ms_per_window=ext_ms_per_win,
        )
        results["TimestralOps_5M_hybrid_no_upsample"] = run_timestral_variant(
            name=f"TimestralOps_5M_hybrid_noup_{suite_label}",
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            shifts=no_upsample_shifts,
            min_series_len=t_len,
            feature_preset="hybrid",
            extract_ms_per_window=ext_ms_per_win,
        )
    return results


def load_5fps_baselines(baseline_json: Path) -> dict[str, Any]:
    raw = json.loads(baseline_json.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for key in ("flow_mean_baseline", "diff_mean_baseline", "logistic_regression", "random_forest"):
        clf = raw["classifiers"][key]
        out[key] = {
            "multiclass": {
                "accuracy": clf["accuracy"],
                "macro_f1": clf["macro_f1"],
                "per_class": clf["per_class"],
                "confusion_matrix": clf["confusion_matrix"],
                "labels": clf["labels"],
            },
            "binary_tasks": {
                "feeding_vs_cessation": raw["binary_tasks"]["feeding_vs_cessation"][key],
                "strong_vs_reduced": raw["binary_tasks"]["strong_vs_reduced"][key],
            },
            "latency": {
                "fit_ms_total": clf.get("fit_ms", None),
                "test_predict_ms_per_window": clf.get("test_predict_ms_per_window", None),
                "extraction_ms_per_window": raw["latency"]["end_to_end_ms_per_window"],
            },
        }
    return out


def plot_comparison(
    baselines_5fps: dict[str, Any],
    dedup_results: dict[str, Any],
    naive_results: dict[str, Any],
    best_dedup_key: str,
    out_path: Path,
) -> None:
    """Render honest side by side comparison including the telecine artifact audit."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.6,
        }
    )
    fig, (ax_bar, ax_cm) = plt.subplots(
        1, 2, figsize=(15.8, 5.6), gridspec_kw={"width_ratios": [1.72, 1.0]}
    )
    fig.patch.set_facecolor("white")

    entries = [
        ("Flow\n5 fps", baselines_5fps["flow_mean_baseline"]),
        ("Diff\n5 fps", baselines_5fps["diff_mean_baseline"]),
        ("LogReg\n5 fps", baselines_5fps["logistic_regression"]),
        ("RF\n5 fps", baselines_5fps["random_forest"]),
        ("Diff\n25 dedup", dedup_results["diff_mean_baseline"]),
        ("RF seq\n25 dedup", dedup_results["RF_seq_stats"]),
        ("TOps pure\n25 dedup", dedup_results["TimestralOps_5M_pure"]),
        ("TOps hybrid\n25 dedup", dedup_results["TimestralOps_5M_hybrid"]),
        ("TOps pure\n15 raw*", naive_results["TimestralOps_5M_pure"]),
    ]
    labels = [e[0] for e in entries]
    accs = [e[1]["multiclass"]["accuracy"] for e in entries]
    mf1s = [e[1]["multiclass"]["macro_f1"] for e in entries]
    c_aurocs = [
        e[1]["binary_tasks"]["feeding_vs_cessation"]["feeding_positive"]["auroc"] for e in entries
    ]

    x = np.arange(len(entries))
    w = 0.25
    b1 = ax_bar.bar(x - w, accs, width=w, label="4 class accuracy", color="#1d4e89")
    b2 = ax_bar.bar(x, mf1s, width=w, label="Macro F1", color="#2a9d8f")
    b3 = ax_bar.bar(x + w, c_aurocs, width=w, label="Cessation AUROC", color="#e07a5f")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                rotation=90,
            )

    ax_bar.axvline(3.5, color="#64748b", linestyle=":", linewidth=1.1)
    ax_bar.axvline(7.5, color="#b91c1c", linestyle="--", linewidth=1.1)
    ax_bar.text(
        1.5,
        1.155,
        "Original 5 fps baselines",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
    )
    ax_bar.text(
        5.5,
        1.155,
        "Artifact free 25 fps dedup",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#0f766e",
        fontweight="bold",
    )
    ax_bar.text(
        8.0,
        1.155,
        "Telecine\nphase*",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#b91c1c",
        fontweight="bold",
    )

    ax_bar.set_ylim(0.0, 1.24)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=8.2)
    ax_bar.set_ylabel("Score on chronological test set (n=24)")
    ax_bar.set_title(
        "5 fps Baselines vs Clean 25 fps Dedup vs Raw 15 fps*", pad=10, fontweight="bold"
    )
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)
    ax_bar.text(
        0.01,
        -0.19,
        "*Raw 15 fps exhibits a frozen period 3 telecine phase per clip (25 to 30 fps frame duplication).",
        transform=ax_bar.transAxes,
        fontsize=7.8,
        color="#7f1d1d",
    )

    best_entry = dedup_results[best_dedup_key]
    cm = np.asarray(best_entry["multiclass"]["confusion_matrix"], dtype=int)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums
    ax_cm.imshow(cm_norm, cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    ax_cm.set_xticks(range(4))
    ax_cm.set_yticks(range(4))
    ax_cm.set_xticklabels(CLASSES)
    ax_cm.set_yticklabels(CLASSES)
    ax_cm.set_xlabel("Predicted class")
    ax_cm.set_ylabel("True class")
    nice_name = best_dedup_key.replace("_", " ")
    b_acc = best_entry["multiclass"]["accuracy"]
    b_mf1 = best_entry["multiclass"]["macro_f1"]
    b_ca = best_entry["binary_tasks"]["feeding_vs_cessation"]["feeding_positive"]["auroc"]
    ax_cm.set_title(
        f"Best Clean TimestralOps (25 fps dedup)\n{nice_name}\nAcc {b_acc:.3f} | Macro F1 {b_mf1:.3f} | Cess AUROC {b_ca:.3f}",
        pad=10,
        fontweight="bold",
    )
    for r in range(4):
        for c in range(4):
            val = cm[r, c]
            frac = cm_norm[r, c]
            color = "white" if frac >= 0.55 else "#1a202c"
            ax_cm.text(
                c,
                r,
                f"{val}\n({frac:.0%})",
                ha="center",
                va="center",
                color=color,
                fontsize=9.2,
                fontweight="bold" if val > 0 else "normal",
            )

    fig.suptitle(
        "Fishstral Track 2A: Temporal Feeding Classification (Same Tank June 24, 2022 Upper Bound)",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    # keep_default_na=False ensures string label "None" is never parsed as NaN.
    df = pd.read_csv(WINDOWS_CSV, keep_default_na=False)
    split_info = verify_splits(df)
    print(
        f"Verified splits: intro={split_info['excluded_intro_windows']}, "
        f"train={split_info['train_windows']}, embargo={split_info['embargo_windows']}, "
        f"test={split_info['test_windows']}, min_gap={split_info['min_gap_end_to_start_s']:.1f} s"
    )

    model_sha = get_cached_model_sha(MODEL_REPO)
    print(f"Cached {MODEL_REPO} SHA: {model_sha}")

    dedup_seqs, naive_seqs, dedup_lat, naive_lat, telecine_diag = extract_all_sequences(
        df, raw_dir=RAW_VIDEO_DIR
    )

    train_mask = (df["split"] == "train").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()
    y_train = df.loc[train_mask, "label_idx"].to_numpy(dtype=int)
    y_test = df.loc[test_mask, "label_idx"].to_numpy(dtype=int)

    baselines_5fps = load_5fps_baselines(BASELINE_JSON)

    # Primary scientifically valid suite: artifact free deduplicated true 25 fps (T = 24).
    dedup_results = run_suite(
        suite_label="dedup_25fps",
        X_train=dedup_seqs[train_mask],
        y_train=y_train,
        X_test=dedup_seqs[test_mask],
        y_test=y_test,
        ext_ms_per_win=float(dedup_lat["end_to_end_ms_per_window"]),
        no_upsample_shifts=(0, 4, 8, 12),
    )

    # Secondary audit suite: raw naive 15 fps (T = 15, stride 2 native 30 fps) with telecine phase shortcut.
    naive_results = run_suite(
        suite_label="raw_15fps_telecine",
        X_train=naive_seqs[train_mask],
        y_train=y_train,
        X_test=naive_seqs[test_mask],
        y_test=y_test,
        ext_ms_per_win=float(naive_lat["end_to_end_ms_per_window"]),
        no_upsample_shifts=(0, 4, 8, 12),
        include_no_upsample=False,
    )

    primary_ops_keys = ["TimestralOps_5M_pure", "TimestralOps_5M_hybrid"]
    best_dedup_key = max(
        primary_ops_keys,
        key=lambda k: (
            dedup_results[k]["multiclass"]["macro_f1"],
            dedup_results[k]["multiclass"]["accuracy"],
            dedup_results[k]["binary_tasks"]["feeding_vs_cessation"]["feeding_positive"]["auroc"],
        ),
    )

    plot_comparison(baselines_5fps, dedup_results, naive_results, best_dedup_key, OUT_PNG)

    summary = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "Fishstral Track 2A Experiment 2: temporal school feeding classification with TimestralClassifier",
        "model_repo": MODEL_REPO,
        "model_sha": model_sha,
        "model_sha_matches_expected": bool(model_sha == EXPECTED_MODEL_SHA),
        "device": "cpu",
        "random_seed": RANDOM_SEED,
        "source_windows_csv": "results/feeding_windows.csv",
        "source_baseline_json": "results/feeding_summary.json",
        "split_info": split_info,
        "telecine_audit": {
            "finding": "All four UFFIA demo MP4s contain exact period 6 frame duplication (25 fps source converted to 30 fps telecine). Every valid second contains 25 unique frames and 5 near duplicate frames (diff_mean <= 0.115 versus >= 0.325 for real motion). Because the duplicate offset mod 6 differs by clip (None: 1, Weak: 3, Medium: 4, Strong: 4), naive 15 fps sampling aligned to 1 second windows yields a frozen period 3 phase per clip that leaks clip identity into sequence classifiers.",
            "dup_diff_threshold": DUP_DIFF_THRESHOLD,
            "per_clip": telecine_diag,
        },
        "sequence_spec": {
            "channels": CHANNELS,
            "splash_energy_definition": "absolute delta of per frame Laplacian variance between adjacent frames",
            "primary_clean_suite": {
                "name": "dedup_25fps",
                "steps_per_window": DEDUP_STEPS,
                "unique_frames_per_window": DEDUP_STEPS + 1,
                "effective_fps": 25,
                "deduplication_rule": f"Keep frame inside [second_idx, second_idx + 1.0) when grayscale mean absdiff from previous native frame >= {DUP_DIFF_THRESHOLD}. Every one of the 105 valid windows contains exactly 25 unique frames (24 uniform 40 ms transitions, zero duplicates, zero resampling beat).",
                "timestral_shifts_default": [0, 8, 16, 24],
                "timestral_min_series_len_default": 128,
                "timestral_no_upsample_ablation": {
                    "min_series_len": DEDUP_STEPS,
                    "shifts": [0, 4, 8, 12],
                },
            },
            "raw_15fps_audit_suite": {
                "name": "raw_15fps_telecine",
                "sample_fps": NAIVE_FPS,
                "steps_per_window": NAIVE_STEPS,
                "frames_per_window": NAIVE_STEPS + 1,
                "sampling_note": "16 frames spanning [second_idx, second_idx + 1.0] at stride 2 native 30 fps frames produce 15 transitions (shape (6, 15)) with frozen clip specific period 3 telecine phase. Reported strictly as a shortcut audit, not as valid behavioral accuracy.",
                "timestral_shifts_default": [0, 8, 16, 24],
                "timestral_min_series_len_default": 128,
                "timestral_no_upsample_ablation": {
                    "min_series_len": NAIVE_STEPS,
                    "shifts": [0, 4, 8, 12],
                },
            },
            "instance_norm_note": "In dual_causal mode (global_norm=False), TimestralEncoder applies per window per channel instance normalization, removing absolute level offset while preserving within window temporal shape. RawMultiScaleConvExtractor also standardizes each channel inside each 1 s window.",
        },
        "channel_stats_dedup_25fps": {
            "train": compute_channel_stats(dedup_seqs[train_mask], y_train),
            "test": compute_channel_stats(dedup_seqs[test_mask], y_test),
        },
        "channel_stats_raw_15fps": {
            "train": compute_channel_stats(naive_seqs[train_mask], y_train),
            "test": compute_channel_stats(naive_seqs[test_mask], y_test),
        },
        "extraction_latency_dedup_25fps": dedup_lat,
        "extraction_latency_raw_15fps": naive_lat,
        "baselines_5fps": baselines_5fps,
        "models_dedup_25fps": dedup_results,
        "models_raw_15fps_telecine": naive_results,
        "best_clean_timestral_ops": best_dedup_key,
        "pipeline_wall_s": round(time.perf_counter() - t_start, 3),
        "caveats": [
            "Single clip chronological splits measure same tank temporal generalization, which is an upper bound on real world performance.",
            "All four demo clips come from the same circular tank recorded on June 24, 2022 within a seven minute span (Strong 14:38, Medium 14:40, Weak 14:42, None 14:45).",
            "Raw 15 fps sampling on these 25 to 30 fps telecined MP4 files introduces a frozen period 3 duplicate phase shortcut unique to None (mod 3 == 0), Weak (mod 3 == 1), and Medium/Strong (mod 3 == 2); naive 1.0000 accuracy must not be interpreted as fish feeding performance.",
            "Medium.mp4 yields only 1 chronological test window after automatic 3 s intro filtering and the 5 s embargo, so per class Medium metrics and macro F1 carry high variance.",
            "These fixed overhead tank camera feeding videos are standalone behavioral benchmarks and are never paired with GIFAS dissolved oxygen/sonar logs or Preore freshwater trout water logs.",
            "Cross tank, cross lighting, cross stocking density, and cross farm validation (such as full AV FFIA on Zenodo 11059975) is required before farm deployment.",
            "Per window per channel instance normalization inside TimestralEncoder (dual_causal, global_norm=False) and RawMultiScaleConvExtractor removes absolute inter class amplitude differences such as diff_mean level shifts.",
            "Public repository FishMaster93/UFFIA_demopage has no explicit SPDX license file; verify reuse terms before external redistribution.",
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBest clean (dedup 25 fps) TimestralOps: {best_dedup_key}")
    print(f"Saved JSON summary to {OUT_JSON}")
    print(f"Saved comparison figure to {OUT_PNG}")
    print(f"Total pipeline wall time: {summary['pipeline_wall_s']:.2f} s")


if __name__ == "__main__":
    main()
