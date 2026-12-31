"""Split embargo and future mutation causal invariance tests."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.splits import (
    apply_split_embargo,
    assign_split,
    check_split_embargo,
    compute_split_boundaries,
    split_boundaries_to_dict,
)


def _make_hourly_panel(n_hours: int = 240, n_probes: int = 2) -> pd.DataFrame:
    times = pd.date_range("2020-08-01T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    rows: list[pd.DataFrame] = []
    rng = np.random.default_rng(7)
    for p in range(n_probes):
        t_hours = np.arange(n_hours, dtype=float)
        o2 = 8.5 + 0.6 * np.sin(2.0 * np.pi * t_hours / 24.0) + rng.normal(0.0, 0.08, n_hours)
        depth = 6.0 + 1.5 * np.cos(2.0 * np.pi * t_hours / 24.0) + rng.normal(0.0, 0.2, n_hours)
        rows.append(
            pd.DataFrame(
                {
                    "site_id": ["site_a"] * n_hours,
                    "cage_id": [f"cage_{p + 1}"] * n_hours,
                    "probe_id": [f"probe_{p + 1}"] * n_hours,
                    "probe_depth_m": [5.0] * n_hours,
                    "time_utc": times,
                    "available_at_utc": times + pd.Timedelta(minutes=5),
                    "oxygen_value": o2,
                    "oxygen_unit": ["mg/L"] * n_hours,
                    "oxygen_observed": [True] * n_hours,
                    "temperature_c": 11.0 + 0.4 * np.sin(2.0 * np.pi * t_hours / 48.0),
                    "salinity": 33.2 + 0.05 * np.cos(2.0 * np.pi * t_hours / 72.0),
                    "school_depth_m": depth,
                    "depth_spread_m": 1.4 + 0.2 * np.abs(np.sin(t_hours / 12.0)),
                    "upper_share": np.clip(0.5 + 0.1 * np.sin(t_hours / 12.0), 0.05, 0.95),
                    "sonar_coverage": [0.9] * n_hours,
                    "quality_flags": ["ok"] * n_hours,
                    "n_oxygen_samples": [12] * n_hours,
                    "n_sonar_samples": [12] * n_hours,
                    "oxygen_reconstructed": [False] * n_hours,
                    "is_synthetic": [True] * n_hours,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_common_chronological_split_boundaries_across_probes() -> None:
    df = _make_hourly_panel(n_hours=100, n_probes=2)
    bounds = compute_split_boundaries(df, dev_frac=0.6, val_frac=0.2, test_frac=0.2)

    assert bounds.n_unique_timestamps == 100
    assert bounds.n_dev_timestamps == 60
    assert bounds.n_val_timestamps == 20
    assert bounds.n_test_timestamps == 20
    assert bounds.dev_end_utc < bounds.val_start_utc
    assert bounds.val_end_utc < bounds.test_start_utc

    labels = assign_split(df, bounds)
    for probe_id, g in df.assign(split=labels).groupby("probe_id"):
        assert (g["split"] == "dev").sum() == 60, f"Unexpected dev count for {probe_id}"
        assert (g["split"] == "val").sum() == 20, f"Unexpected val count for {probe_id}"
        assert (g["split"] == "test").sum() == 20, f"Unexpected test count for {probe_id}"

    as_dict = split_boundaries_to_dict(bounds)
    assert as_dict["dev_start_utc"].endswith("Z")
    assert as_dict["test_end_utc"].endswith("Z")


def test_split_embargo_removes_crossing_targets() -> None:
    df = _make_hourly_panel(n_hours=100, n_probes=1)
    bounds = compute_split_boundaries(df, dev_frac=0.6, val_frac=0.2, test_frac=0.2)
    unique_ts = sorted(df["time_utc"].unique())

    rows = []
    for h in (1, 6, 12, 24):
        for i in range(len(unique_ts) - h):
            origin = unique_ts[i]
            target = unique_ts[i + h]
            split = "dev" if origin < bounds.val_start_utc else (
                "val" if origin < bounds.test_start_utc else "test"
            )
            rows.append(
                {
                    "origin_utc": origin,
                    "target_utc": target,
                    "horizon_h": h,
                    "split": split,
                }
            )
    preds = pd.DataFrame(rows)

    before = check_split_embargo(preds, bounds)
    assert not before["passed"]
    assert before["n_dev_crossing_into_val"] > 0
    assert before["n_val_crossing_into_test"] > 0

    clean = apply_split_embargo(preds, bounds)
    after = check_split_embargo(clean, bounds)
    assert after["passed"]
    assert after["n_total_violations"] == 0
    assert (
        clean.loc[clean["split"] == "dev", "target_utc"] < bounds.val_start_utc
    ).all()
    assert (
        clean.loc[clean["split"] == "val", "target_utc"] < bounds.test_start_utc
    ).all()


def test_invalid_split_fractions_raise() -> None:
    df = _make_hourly_panel(n_hours=20, n_probes=1)
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_split_boundaries(df, dev_frac=0.5, val_frac=0.2, test_frac=0.2)


def _mutate_future(df: pd.DataFrame, origin_utc: pd.Timestamp) -> pd.DataFrame:
    mutated = df.copy()
    future_mask = pd.to_datetime(mutated["time_utc"], utc=True) > origin_utc
    mutated.loc[future_mask, "oxygen_value"] = 9999.0
    mutated.loc[future_mask, "temperature_c"] = -500.0
    mutated.loc[future_mask, "salinity"] = 500.0
    mutated.loc[future_mask, "school_depth_m"] = 999.0
    mutated.loc[future_mask, "depth_spread_m"] = 999.0
    mutated.loc[future_mask, "upper_share"] = 1.0
    mutated.loc[future_mask, "sonar_coverage"] = 1.0
    return mutated


@pytest.fixture(scope="module")
def cached_timestral_forecaster() -> object:
    """Load cached Timestral checkpoint locally for deterministic CPU tests."""
    try:
        ts_mod = importlib.import_module("src.forecast.timestral_models")
    except ModuleNotFoundError:
        pytest.skip("src.forecast.timestral_models not available yet")
    settings_cls = getattr(ts_mod, "TimestralSettings", None)
    loader = getattr(ts_mod, "load_timestral_forecaster", None)
    if settings_cls is None or not callable(loader):
        pytest.skip("Timestral loader helpers not exposed")
    settings = settings_cls(device="cpu", context_window=128, local_files_only=True, seed=42)
    try:
        return loader(settings), settings, ts_mod
    except Exception as exc:
        pytest.skip(f"Cached Timestral checkpoint unavailable locally: {exc}")


def _extract_point_estimates(out: object, horizons: list[int]) -> np.ndarray:
    if isinstance(out, pd.DataFrame):
        if "horizon_h" in out.columns:
            out = out.sort_values("horizon_h")
        return out["point_estimate"].to_numpy(dtype=float)
    if isinstance(out, dict):
        return np.asarray(out["point_estimate"], dtype=float)
    if isinstance(out, (list, tuple)) and len(out) == len(horizons):
        return np.asarray([float(r["point_estimate"]) for r in out], dtype=float)
    return np.asarray(out, dtype=float)


@pytest.mark.parametrize("model_id", ["P", "S", "X", "X+", "T0", "T1", "T2"])
def test_causal_invariance_against_extreme_future_mutations(
    model_id: str,
    request: pytest.FixtureRequest,
) -> None:
    """Verify predictions at origin_utc are invariant to rows after origin_utc."""
    df = _make_hourly_panel(n_hours=240, n_probes=1)
    bounds = compute_split_boundaries(df, dev_frac=0.6, val_frac=0.2, test_frac=0.2)
    origin = bounds.test_start_utc + pd.Timedelta(hours=12)
    horizons = [1, 3, 6]
    future_ts = [origin + pd.Timedelta(hours=h) for h in horizons]
    mutated = _mutate_future(df, origin)

    if model_id in {"P", "S", "X", "X+"}:
        try:
            baselines_mod = importlib.import_module("src.forecast.baselines")
        except ModuleNotFoundError:
            pytest.skip("src.forecast.baselines not available yet")
        builder = getattr(baselines_mod, "build_baseline_model", None)
        if not callable(builder):
            pytest.skip("build_baseline_model not exposed in src.forecast.baselines")
        xgb_cfg = {
            "n_estimators": 16,
            "max_depth": 2,
            "learning_rate": 0.1,
            "random_state": 42,
        }
        model = builder(model_id, xgb_config=xgb_cfg)
        if hasattr(model, "fit"):
            dev_df = df.loc[df["time_utc"] < bounds.val_start_utc].copy()
            val_df = df.loc[
                (df["time_utc"] >= bounds.val_start_utc)
                & (df["time_utc"] < bounds.test_start_utc)
            ].copy()
            model.fit(dev_df, val_df, horizons, cadence_h=1.0)
    else:
        forecaster, settings, ts_mod = request.getfixturevalue("cached_timestral_forecaster")
        builder = getattr(ts_mod, "build_timestral_model", None)
        if not callable(builder):
            pytest.skip("build_timestral_model not exposed in src.forecast.timestral_models")
        model = builder(model_id, forecaster=forecaster, settings=settings, cadence_h=1.0)

    predict_fn = getattr(model, "predict_at_origin", None)
    if not callable(predict_fn):
        pytest.skip(f"Model {model_id} does not expose predict_at_origin")

    base_out = predict_fn(df, origin, horizons, future_ts)
    mut_out = predict_fn(mutated, origin, horizons, future_ts)

    base_vals = _extract_point_estimates(base_out, horizons)
    mut_vals = _extract_point_estimates(mut_out, horizons)
    np.testing.assert_allclose(base_vals, mut_vals, rtol=0.0, atol=1e-6, equal_nan=True)
