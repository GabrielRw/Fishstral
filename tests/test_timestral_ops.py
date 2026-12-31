"""Tests for Timestral Ops benchmark artifacts, exports, causality, and FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.server import app
from src.forecast.event_classifier import extract_causal_window

ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_imputation_summary_retrospective_and_assertions() -> None:
    summary = _load_json(ROOT / "results" / "imputation_summary.json")
    assert summary.get("strictly_retrospective_offline_only") is True
    assert summary.get("all_assertions_passed") is True

    assertions = summary.get("assertions", {})
    assert set(assertions.keys()) == {
        "linear_interpolation",
        "timestral_5m_forward",
        "timestral_ops_5m_bidir",
        "timestral_ops_28m_bidir",
    }
    for method, entry in assertions.items():
        assert entry["n_blocks_checked"] == 48, f"{method} expected 48 blocks checked"
        assert entry["bit_identical_passed"] == 48, f"{method} failed bit identical check"
        assert entry["finite_passed"] == 48, f"{method} failed finite check"
        assert entry["all_passed"] is True, f"{method} assertions did not all pass"

    metrics = summary.get("metrics", [])
    assert len(metrics) == 24
    # Confirm 6 of 6 site x gap length wins for bidirectional Timestral Ops.
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in metrics:
        key = (row["site_id"], int(row["gap_len_steps"]))
        groups.setdefault(key, []).append(row)
    assert len(groups) == 6
    for key, rows in groups.items():
        best = min(rows, key=lambda r: float(r["mae"]))
        assert best["method"] in {"timestral_ops_5m_bidir", "timestral_ops_28m_bidir"}, (
            f"Expected bidirectional Timestral Ops win for {key}, got {best['method']}"
        )


def test_event_classifier_predictions_embargo_nans_and_mutation_invariance() -> None:
    summary = _load_json(ROOT / "results" / "event_classifier_summary.json")
    preds = pd.read_parquet(ROOT / "results" / "event_classifier_predictions.parquet")

    assert len(preds) == 9880
    test_start = pd.Timestamp(summary["splits"]["test_start_utc"]).tz_convert("UTC")
    origins = pd.to_datetime(preds["origin_utc"], utc=True)

    # Zero embargo violations: every test origin lies on or after test_start_utc.
    assert (preds["split"].astype(str) == "test").all()
    assert (origins < test_start).sum() == 0

    # Zero NaNs in required columns across all rows.
    required_all = [
        "origin_utc",
        "threshold_name",
        "model_id",
        "y_pre_onset",
        "y_any_next3",
        "score",
        "alert_matched_budget",
        "split",
    ]
    for col in required_all:
        assert col in preds.columns
        assert preds[col].isna().sum() == 0, f"Unexpected NaNs in {col}"

    # Classifier models must have zero NaNs in prob and alert_val_f1.
    clf_mask = preds["model_id"].isin(
        {"SummaryStats_LogReg", "TimestralOps_5M_pure", "TimestralOps_5M_hybrid"}
    )
    assert preds.loc[clf_mask, "prob"].isna().sum() == 0
    assert preds.loc[clf_mask, "alert_val_f1"].isna().sum() == 0
    assert np.isfinite(preds["score"].to_numpy(dtype=float)).all()
    assert np.isfinite(preds.loc[clf_mask, "prob"].to_numpy(dtype=float)).all()

    # Exact extract_causal_window future mutation invariance check.
    df = pd.read_parquet(ROOT / "data" / "preore_20min.parquet")
    channels = list(summary["channels"])
    origin_utc = summary["mutation_invariance"]["origin_utc"]
    fallback_medians = {k: float(v) for k, v in summary["dev_channel_medians"].items()}
    window_len = int(summary["window_len"])

    orig_window = extract_causal_window(
        df=df,
        origin_utc=origin_utc,
        channels=channels,
        length=window_len,
        fallback_medians=fallback_medians,
    )

    origin_ts = pd.Timestamp(origin_utc).tz_convert("UTC")
    times = pd.to_datetime(df["time_utc"], utc=True)
    future_mask = times > origin_ts
    assert int(future_mask.sum()) > 0

    for extreme in (9999.0, -9999.0):
        mutated = df.copy()
        for ch in channels:
            mutated.loc[future_mask, ch] = extreme
        mut_window = extract_causal_window(
            df=mutated,
            origin_utc=origin_utc,
            channels=channels,
            length=window_len,
            fallback_medians=fallback_medians,
        )
        max_abs_diff = float(np.max(np.abs(orig_window - mut_window)))
        assert max_abs_diff <= 1e-6, (
            f"Causal window leaked future mutation {extreme}: max_abs_diff={max_abs_diff}"
        )


def test_feeding_timestral_embargo_telecine_and_test_window_count() -> None:
    summary = _load_json(ROOT / "results" / "feeding_timestral_summary.json")
    split_info = summary["split_info"]

    assert split_info["zero_overlap_verified"] is True
    assert float(split_info["min_gap_end_to_start_s"]) >= 5.0
    assert split_info["test_windows"] == 24
    assert split_info["train_windows"] == 61
    assert split_info["embargo_windows"] == 20
    assert split_info["excluded_intro_windows"] == 12

    for clip_id, clip_split in split_info["per_clip"].items():
        assert float(clip_split["gap_end_to_start_s"]) >= 5.0, (
            f"Clip {clip_id} violates 5.0 s chronological embargo"
        )

    telecine = summary.get("telecine_audit", {})
    finding = str(telecine.get("finding", "")).lower()
    assert "telecine" in finding
    assert "period 6" in finding
    assert len(telecine.get("per_clip", {})) == 4
    for clip_id, clip_audit in telecine["per_clip"].items():
        assert clip_audit["dedup_unique_frames_per_valid_window"] == 25, (
            f"Expected 25 unique frames per valid second in {clip_id}"
        )

    pure_25 = summary["models_dedup_25fps"]["TimestralOps_5M_pure"]
    assert pure_25["multiclass"]["accuracy"] == pytest.approx(0.9167, abs=1e-4)
    assert pure_25["multiclass"]["macro_f1"] == pytest.approx(0.8662, abs=1e-4)
    assert (
        pure_25["binary_tasks"]["feeding_vs_cessation"]["cessation_positive"]["auroc"]
        == pytest.approx(0.9922, abs=1e-4)
    )


def test_fastapi_timestral_ops_health_and_all_22_figures() -> None:
    client = TestClient(app)

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "ok"
    assert health["resources"]["timestral_ops"] is True

    ops_res = client.get("/api/timestral-ops")
    assert ops_res.status_code == 200
    ops = ops_res.json()
    assert ops["package"]["name"] == "timestral-ops"
    assert ops["package"]["version"] == "0.2.1"
    assert ops["package"]["commit"] == "ea3727b1d693e161ba740e7473d1f3f25bc2f7ae"
    assert ops["package"]["license"] == "Apache 2.0"

    for key in ("event_classifier", "feeding_timestral", "imputation"):
        assert key in ops and isinstance(ops[key], dict) and len(ops[key]) > 0
    assert ops["imputation"]["strictly_retrospective_offline_only"] is True

    fig_dir = ROOT / "web" / "public" / "figures"
    png_files = sorted(p.name for p in fig_dir.glob("*.png"))
    assert len(png_files) == 22
    for name in png_files:
        fig_res = client.get(f"/api/figures/{name}")
        assert fig_res.status_code == 200, f"Figure route failed for {name}"
        assert fig_res.headers.get("content-type") == "image/png"
