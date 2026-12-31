"""Unit tests for scoring rules, block bootstrap, early warning, and diagnostics."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import (
    SUBSET_PAIRED,
    SUBSET_SENSOR_ALL,
    compute_missing_sonar_diagnostic,
    compute_paired_delta_mae,
    compute_point_metrics,
    derive_low_oxygen_threshold,
    detect_low_oxygen_episodes,
    estimate_block_length,
    evaluate_early_warning,
    evaluate_predictions,
    moving_block_bootstrap_ci,
)
from src.eval.report import _render_benchmark_markdown, _render_decision_memo


def _build_preds_fixture(n_hours: int = 120) -> pd.DataFrame:
    origins = pd.date_range("2020-09-01T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    rows: list[dict[str, object]] = []
    for i, origin in enumerate(origins):
        target = origin + pd.Timedelta(hours=6)
        obs = 8.0 + 0.5 * np.sin(i / 6.0)
        has_sonar = (i % 5) != 0
        # T1 has error 0.40, T2 has error 0.15 => delta_mae(T1 - T2) = +0.25.
        model_preds = {
            "P": obs + 0.55,
            "T1": obs + 0.40,
            "T2": obs + 0.15,
        }
        for mid, pred in model_preds.items():
            # Introduce one missing prediction on P so intersection excludes it.
            if mid == "P" and i == 2:
                pred = np.nan
            rows.append(
                {
                    "site_id": "site_a",
                    "cage_id": "cage_1",
                    "probe_id": "probe_1",
                    "origin_utc": origin,
                    "target_utc": target,
                    "horizon_h": 6,
                    "model_id": mid,
                    "observed_oxygen": obs,
                    "oxygen_unit": "mg/L",
                    "point_estimate": pred,
                    "q05": pred - 0.6 if np.isfinite(pred) else np.nan,
                    "q10": pred - 0.45 if np.isfinite(pred) else np.nan,
                    "q25": pred - 0.2 if np.isfinite(pred) else np.nan,
                    "q50": pred,
                    "q75": pred + 0.2 if np.isfinite(pred) else np.nan,
                    "q90": pred + 0.45 if np.isfinite(pred) else np.nan,
                    "q95": pred + 0.6 if np.isfinite(pred) else np.nan,
                    "has_paired_sonar": has_sonar,
                    "split": "test",
                }
            )
    return pd.DataFrame(rows)


def test_delta_mae_sign_convention_positive_favors_behavior() -> None:
    preds = _build_preds_fixture(n_hours=120)
    comp = compute_paired_delta_mae(
        preds,
        model_a="T1",
        model_b="T2",
        split="test",
        subset_name=SUBSET_PAIRED,
        horizon_h=6,
        n_resamples=500,
        seed=42,
    )
    assert comp["mae_a"] == pytest.approx(0.40, abs=1e-9)
    assert comp["mae_b"] == pytest.approx(0.15, abs=1e-9)
    assert comp["delta_mae"] == pytest.approx(0.25, abs=1e-9)
    assert comp["ci_low"] > 0.0
    assert comp["verdict"] == "positive"

    rev = compute_paired_delta_mae(
        preds,
        model_a="T2",
        model_b="T1",
        split="test",
        subset_name=SUBSET_PAIRED,
        horizon_h=6,
        n_resamples=500,
        seed=42,
    )
    assert rev["delta_mae"] == pytest.approx(-0.25, abs=1e-9)
    assert rev["verdict"] == "negative"


def test_identical_eligible_origin_intersection_and_subsets() -> None:
    preds = _build_preds_fixture(n_hours=100)
    res = evaluate_predictions(
        preds,
        split="test",
        horizons=[6],
        subsets=(SUBSET_PAIRED, SUBSET_SENSOR_ALL),
    )

    paired = res.loc[res["subset_name"] == SUBSET_PAIRED]
    assert set(paired["model_id"]) == {"P", "T1", "T2"}
    # 100 hours minus 20 non sonar hours minus 1 missing P prediction = 79.
    assert paired["n_origins"].nunique() == 1
    assert int(paired["n_origins"].iloc[0]) == 79
    p_missing = int(paired.loc[paired["model_id"] == "P", "n_missing_preds"].iloc[0])
    assert p_missing == 1

    sensor = res.loc[res["subset_name"] == SUBSET_SENSOR_ALL]
    assert set(sensor["model_id"]) == {"P", "T1"}
    assert sensor["n_origins"].nunique() == 1
    assert int(sensor["n_origins"].iloc[0]) == 99


def test_point_metrics_and_interval_coverage() -> None:
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.5, 1.5, 3.5, 3.5])
    q05 = pred - 1.0
    q10 = pred - 0.6
    q90 = pred + 0.6
    q95 = pred + 1.0
    out = compute_point_metrics(obs, pred, q05=q05, q10=q10, q90=q90, q95=q95)
    assert out["n_origins"] == 4
    assert out["mae"] == pytest.approx(0.5)
    assert out["rmse"] == pytest.approx(0.5)
    assert out["bias"] == pytest.approx(0.0)
    assert out["coverage_80"] == pytest.approx(1.0)
    assert out["coverage_90"] == pytest.approx(1.0)


def test_block_bootstrap_autocorrelation_and_verdict_rules() -> None:
    rng = np.random.default_rng(123)
    n = 300

    # IID positive signal should give positive verdict and small block length.
    iid_pos = 0.25 + rng.normal(0.0, 0.2, size=n)
    res_pos = moving_block_bootstrap_ci(iid_pos, n_resamples=1000, seed=7)
    assert res_pos["verdict"] == "positive"
    assert res_pos["ci_low"] > 0.0
    assert res_pos["n_independent_blocks"] >= 8

    # IID null signal should span zero and be inconclusive.
    iid_null = rng.normal(0.0, 0.5, size=n)
    res_null = moving_block_bootstrap_ci(iid_null, n_resamples=1000, seed=7)
    assert res_null["verdict"] == "inconclusive"
    assert res_null["ci_low"] < 0.0 < res_null["ci_high"]

    # Strongly autocorrelated AR(1) series must yield larger block length than iid.
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.85 * ar1[t - 1] + rng.normal(0.0, 0.2)
    b_iid = estimate_block_length(iid_null)
    b_ar1 = estimate_block_length(ar1)
    assert b_ar1["lag1_autocorr"] > 0.65
    assert b_ar1["block_length"] > b_iid["block_length"]

    # Fewer than 8 independent blocks must force inconclusive verdict even if > 0.
    short_pos = np.full(20, 0.5)
    res_short = moving_block_bootstrap_ci(
        short_pos, block_length=5, n_resamples=500, seed=7, min_independent_blocks=8
    )
    assert res_short["n_independent_blocks"] == 4
    assert res_short["verdict"] == "inconclusive"
    assert res_short["verdict_reason"] == "fewer_than_8_independent_blocks"


def test_missing_sonar_diagnostic_detects_night_and_oxygen_shift() -> None:
    times = pd.date_range("2020-08-01T00:00:00Z", periods=240, freq="h", tz="UTC")
    hours = times.hour.to_numpy()
    is_night = np.isin(hours, [20, 21, 22, 23, 0, 1, 2, 3, 4, 5])
    # Missing sonar predominantly at night and during lower oxygen.
    school_depth = np.where(is_night, np.nan, 7.5)
    oxygen = np.where(is_night, 6.2, 8.8)

    df = pd.DataFrame(
        {
            "time_utc": times,
            "oxygen_value": oxygen,
            "oxygen_observed": True,
            "oxygen_reconstructed": False,
            "school_depth_m": school_depth,
        }
    )
    diag = compute_missing_sonar_diagnostic(df, low_oxygen_threshold=7.0)
    assert diag["day_missing_rate"] == pytest.approx(0.0)
    assert diag["night_missing_rate"] == pytest.approx(1.0)
    assert diag["fisher_exact_day_night"]["p_value"] < 1e-6
    assert diag["oxygen_mean_missing"] < diag["oxygen_mean_present"]
    assert diag["mann_whitney_u_oxygen"]["p_value"] < 1e-6
    assert diag["fisher_exact_low_oxygen"]["low_oxygen_missing_rate"] == pytest.approx(1.0)


def test_early_warning_episodes_lead_time_and_threshold_guard() -> None:
    times = pd.date_range("2020-09-01T00:00:00Z", periods=72, freq="h", tz="UTC")
    obs = np.full(72, 8.5)
    # Episode 1: hours 20 to 23 (inclusive).
    obs[20:24] = 5.5
    # Episode 2: hours 50 to 52 (inclusive).
    obs[50:53] = 5.2

    truth_df = pd.DataFrame({"time_utc": times, "oxygen_value": obs})
    episodes = detect_low_oxygen_episodes(truth_df, threshold=6.0, max_gap_hours=2.0)
    assert len(episodes) == 2
    assert episodes[0]["duration_hours"] == pytest.approx(4.0)
    assert episodes[1]["duration_hours"] == pytest.approx(3.0)

    # Build 6h horizon predictions: T2 flags episode 1 starting 6h early and misses episode 2.
    rows: list[dict[str, object]] = []
    for i in range(6, 72):
        origin = times[i - 6]
        target = times[i]
        t2_pred = 5.6 if (20 <= i <= 23) else 8.4
        # Add 1 deliberate false alert at target hour 35.
        if i == 35:
            t2_pred = 5.4
        rows.append(
            {
                "site_id": "site_a",
                "cage_id": "cage_1",
                "probe_id": "probe_1",
                "origin_utc": origin,
                "target_utc": target,
                "horizon_h": 6,
                "model_id": "T2",
                "observed_oxygen": obs[i],
                "oxygen_unit": "mg/L",
                "point_estimate": t2_pred,
                "has_paired_sonar": True,
                "split": "test",
            }
        )
    preds_df = pd.DataFrame(rows)
    ew = evaluate_early_warning(
        preds_df, threshold=6.0, split="test", horizon_h=6, false_alert_budget_per_day=1.0
    )
    assert ew["episode_count"] == 2
    assert ew["episode_scarcity"] is True

    raw = ew["models"]["T2"]["raw_threshold"]
    assert raw["episodes_detected"] == 1
    assert raw["episodes_detected_pre_onset"] == 1
    assert raw["event_recall"] == pytest.approx(0.5)
    assert raw["mean_lead_time_h"] == pytest.approx(6.0)
    assert raw["n_false_alerts"] == 1
    assert raw["false_alerts_per_day"] == pytest.approx(1.0 / ew["total_evaluated_days"])

    # Threshold guard must reject deriving threshold from test split.
    splits = pd.Series(["dev"] * 40 + ["val"] * 16 + ["test"] * 16)
    with pytest.raises(ValueError, match="never be derived from test"):
        derive_low_oxygen_threshold(truth_df, splits, source_splits=("dev", "test"))


def test_generated_markdown_has_no_prose_dashes() -> None:
    summary = {
        "oxygen_unit": "mg/L",
        "primary_horizon_h": 6,
        "primary_decision": {
            "horizon_h": 6,
            "delta_mae": 0.1234,
            "mae_a": 0.5000,
            "mae_b": 0.3766,
            "ci_low": 0.02,
            "ci_high": 0.22,
            "lag1_autocorr": 0.35,
            "block_length": 8,
            "n_independent_blocks": 20,
            "n_obs": 160,
            "verdict": "positive",
            "verdict_reason": "ci_strictly_above_zero",
        },
        "split_boundaries": {
            "dev_start_utc": "2020-08-01T00:00:00Z",
            "dev_end_utc": "2020-08-20T00:00:00Z",
            "val_start_utc": "2020-08-20T01:00:00Z",
            "val_end_utc": "2020-08-27T00:00:00Z",
            "test_start_utc": "2020-08-27T01:00:00Z",
            "test_end_utc": "2020-09-03T00:00:00Z",
            "n_dev_timestamps": 457,
            "n_val_timestamps": 168,
            "n_test_timestamps": 168,
        },
        "embargo_check": {"passed": True, "n_total_violations": 0},
        "early_warning": {
            "threshold": 6.2,
            "episode_count": 2,
            "episode_scarcity": True,
            "models": {},
        },
        "missing_sonar_diagnostic": {"n_observed_oxygen": 500, "missing_rate_overall": 0.15},
    }
    metrics_df = pd.DataFrame(columns=["subset_name", "horizon_h", "model_id"])
    for text in (
        _render_benchmark_markdown(metrics_df, [], summary),
        _render_decision_memo(summary),
    ):
        assert "\u2014" not in text
        assert "\u2013" not in text
        # Strip inline code, markdown table separators, and list bullets before checking hyphens.
        cleaned = re.sub(r"`[^`]*`", "", text)
        for line in cleaned.splitlines():
            if line.strip().startswith("|") and "---" in line:
                continue
            assert "-" not in line, f"Unexpected hyphen in prose line: {line}"
