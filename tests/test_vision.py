"""Unit and schema tests for vision evaluation metrics and activity exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
VISION_ACTIVITY_PATH = ROOT / "results" / "vision_activity.csv"

REQUIRED_ACTIVITY_COLUMNS = (
    "camera_id",
    "session_id",
    "time_utc",
    "visible_count",
    "mean_motion_px",
    "image_occupancy_pct",
    "quality_flags",
)


def compute_iou_xyxy(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute intersection over union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_boxes_greedy(
    gt_boxes: list[tuple[float, float, float, float]],
    pred_boxes: list[tuple[float, float, float, float]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Return (tp, fp, fn) matching predicted boxes to ground truth at IoU threshold."""
    pairs: list[tuple[float, int, int]] = []
    for gi, gb in enumerate(gt_boxes):
        for pi, pb in enumerate(pred_boxes):
            iou = compute_iou_xyxy(gb, pb)
            if iou >= iou_threshold:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for _, gi, pi in pairs:
        if gi not in matched_gt and pi not in matched_pred:
            matched_gt.add(gi)
            matched_pred.add(pi)
    tp = len(matched_gt)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def compute_idf1(idtp: int, idfp: int, idfn: int) -> float:
    """Compute IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN)."""
    denom = 2 * idtp + idfp + idfn
    return (2.0 * idtp) / denom if denom > 0 else 0.0


def session_grouped_split(df: pd.DataFrame, val_sessions: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition frames strictly by recording session identifier."""
    mask = df["session_id"].isin(val_sessions)
    return df.loc[~mask].copy(), df.loc[mask].copy()


def test_session_grouped_split_zero_overlap() -> None:
    frames = pd.DataFrame(
        {
            "session_id": ["s1", "s1", "s1", "s2", "s2", "s3", "s3"],
            "frame_idx": [0, 1, 2, 0, 1, 0, 1],
        }
    )
    calib, eval_df = session_grouped_split(frames, val_sessions={"s3"})
    overlap = set(calib["session_id"]).intersection(set(eval_df["session_id"]))
    assert overlap == set()
    assert len(calib) + len(eval_df) == len(frames)


def test_iou_matching_and_count_mae() -> None:
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    pred_exact = [(0, 0, 10, 10), (21, 20, 31, 30)]
    assert compute_iou_xyxy(gt[0], pred_exact[0]) == pytest.approx(1.0)
    assert compute_iou_xyxy((0, 0, 10, 10), (50, 50, 60, 60)) == pytest.approx(0.0)

    tp, fp, fn = match_boxes_greedy(gt, pred_exact, iou_threshold=0.5)
    assert (tp, fp, fn) == (2, 0, 0)

    pred_noisy = [(0, 0, 10, 10), (100, 100, 110, 110), (120, 120, 130, 130)]
    tp2, fp2, fn2 = match_boxes_greedy(gt, pred_noisy, iou_threshold=0.5)
    assert (tp2, fp2, fn2) == (1, 2, 1)

    gt_counts = np.array([2, 4, 3, 5], dtype=float)
    pred_counts = np.array([3, 3, 3, 2], dtype=float)
    count_mae = float(np.mean(np.abs(pred_counts - gt_counts)))
    assert count_mae == pytest.approx(1.25)


def test_idf1_formula_verification() -> None:
    assert compute_idf1(idtp=8, idfp=2, idfn=2) == pytest.approx(16.0 / 20.0)
    assert compute_idf1(idtp=10, idfp=0, idfn=0) == pytest.approx(1.0)
    assert compute_idf1(idtp=0, idfp=5, idfn=5) == pytest.approx(0.0)
    assert compute_idf1(idtp=0, idfp=0, idfn=0) == pytest.approx(0.0)


def test_vision_activity_csv_schema_helper() -> None:
    sample = pd.DataFrame(
        {
            "camera_id": ["cam_1", "cam_1"],
            "session_id": ["sess_a", "sess_a"],
            "time_utc": ["2020-01-01T00:00:00Z", "2020-01-01T00:01:00Z"],
            "visible_count": [3, 4],
            "mean_motion_px": [1.2, 1.5],
            "image_occupancy_pct": [4.5, 5.1],
            "quality_flags": ["synthetic_time_missing_in_archive", "synthetic_time_missing_in_archive"],
        }
    )
    missing = [c for c in REQUIRED_ACTIVITY_COLUMNS if c not in sample.columns]
    assert not missing
    assert (sample["visible_count"] >= 0).all()
    assert ((sample["image_occupancy_pct"] >= 0.0) & (sample["image_occupancy_pct"] <= 100.0)).all()


def test_real_vision_activity_csv_if_present() -> None:
    if not VISION_ACTIVITY_PATH.exists():
        pytest.skip("results/vision_activity.csv not generated yet")
    df = pd.read_csv(VISION_ACTIVITY_PATH)
    missing = [c for c in REQUIRED_ACTIVITY_COLUMNS if c not in df.columns]
    assert not missing, f"Missing columns in vision_activity.csv: {missing}"
    assert len(df) > 0
    assert (pd.to_numeric(df["visible_count"], errors="coerce") >= 0).all()
