"""Causal future mutation invariance, parameter count, and SHA checks for new models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forecast.aquapatch_model import AquaPatchConfig, AquaPatchModel
from src.forecast.baselines import DirectOLSModel, XGBoostConfig, XGBoostDirectModel
from src.forecast.interface import BEHAVIOR_COVARIATES, SENSOR_COVARIATES, compute_split_boundaries
from src.forecast.timestral_models import (
    TIMESTRAL_5M_REVISION,
    TIMESTRAL_28M_REPO,
    TIMESTRAL_28M_REVISION,
    TIMESTRAL_MODEL_SPECS,
    build_timestral_model,
    load_timestral_forecaster,
    resolve_timestral_settings,
)

EXPECTED_28M_SHA = "49b26409ac87b5935539a5d8ffe7f397b720db47"
EXPECTED_5M_SHA = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"


def _make_panel(n_hours: int = 200) -> pd.DataFrame:
    times = pd.date_range("2020-08-01T00:00:00Z", periods=n_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(123)
    t = np.arange(n_hours, dtype=float)
    o2 = 9.0 + 0.7 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.08, n_hours)
    return pd.DataFrame(
        {
            "site_id": ["site_x"] * n_hours,
            "cage_id": ["cage_1"] * n_hours,
            "probe_id": ["probe_1"] * n_hours,
            "probe_depth_m": [4.0] * n_hours,
            "time_utc": times,
            "available_at_utc": times,
            "oxygen_value": o2,
            "oxygen_unit": ["mg/L"] * n_hours,
            "oxygen_observed": [True] * n_hours,
            "temperature_c": 14.0 + 0.5 * np.sin(2.0 * np.pi * t / 24.0),
            "salinity": 32.0 + 0.05 * np.cos(2.0 * np.pi * t / 48.0),
            "school_depth_m": 6.0 + 1.2 * np.cos(2.0 * np.pi * t / 24.0),
            "depth_spread_m": 1.3 + 0.2 * np.abs(np.sin(t / 12.0)),
            "upper_share": np.clip(0.5 + 0.1 * np.sin(t / 12.0), 0.1, 0.9),
            "sonar_coverage": [0.95] * n_hours,
            "quality_flags": ["ok"] * n_hours,
            "n_oxygen_samples": [6] * n_hours,
            "n_sonar_samples": [6] * n_hours,
            "oxygen_reconstructed": [False] * n_hours,
            "is_synthetic": [True] * n_hours,
        }
    )


def _mutate_future(df: pd.DataFrame, origin_utc: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    mask = pd.to_datetime(out["time_utc"], utc=True) > origin_utc
    out.loc[mask, "oxygen_value"] = 8888.0
    out.loc[mask, "temperature_c"] = -300.0
    out.loc[mask, "salinity"] = 400.0
    out.loc[mask, "school_depth_m"] = 777.0
    out.loc[mask, "depth_spread_m"] = 555.0
    out.loc[mask, "upper_share"] = 1.0
    out.loc[mask, "sonar_coverage"] = 1.0
    return out


def _assert_causal_equal(pred_a: pd.DataFrame, pred_b: pd.DataFrame, tol: float = 1e-6) -> None:
    for col in ("point_estimate", "q05", "q10", "q25", "q50", "q75", "q90", "q95"):
        if col in pred_a.columns and col in pred_b.columns:
            va = pd.to_numeric(pred_a[col], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(pred_b[col], errors="coerce").to_numpy(dtype=float)
            assert np.allclose(va, vb, atol=tol, rtol=0.0, equal_nan=True), (
                f"Future mutation changed {col}: max diff {np.nanmax(np.abs(va - vb))}"
            )


def test_timestral_28m_and_5m_pinned_revisions() -> None:
    assert TIMESTRAL_28M_REVISION == EXPECTED_28M_SHA
    assert TIMESTRAL_5M_REVISION == EXPECTED_5M_SHA
    for mid in ("T0_28M", "T1_28M", "T2_28M"):
        assert TIMESTRAL_MODEL_SPECS[mid]["model_repo"] == TIMESTRAL_28M_REPO
        assert TIMESTRAL_MODEL_SPECS[mid]["revision"] == EXPECTED_28M_SHA
        settings = resolve_timestral_settings(mid, {})
        assert settings.model_repo == TIMESTRAL_28M_REPO
        assert settings.revision == EXPECTED_28M_SHA


def test_causal_invariance_ols_and_residual_xgboost() -> None:
    df = _make_panel(200)
    bounds = compute_split_boundaries(df["time_utc"], split_fractions=(0.6, 0.2, 0.2))
    df_dev = df.loc[df["time_utc"] < bounds.val_start_utc].copy()
    df_val = df.loc[
        (df["time_utc"] >= bounds.val_start_utc) & (df["time_utc"] < bounds.test_start_utc)
    ].copy()
    origin = pd.Timestamp(df["time_utc"].iloc[170])
    mutated = _mutate_future(df, origin)
    horizons = [1, 3, 6]

    ols = DirectOLSModel()
    ols.fit(df_dev, df_val, horizons=horizons, cadence_h=1.0, boundaries=bounds)
    _assert_causal_equal(
        ols.predict_at_origin(df, origin, horizons),
        ols.predict_at_origin(mutated, origin, horizons),
    )

    xgb_cfg = XGBoostConfig(n_estimators=20, max_depth=3, early_stopping_rounds=5, random_state=42)
    x_res = XGBoostDirectModel(
        model_id="X_res",
        sensor_covariates=SENSOR_COVARIATES,
        behavior_covariates=(),
        config=xgb_cfg,
        residual_target=True,
    )
    x_res.fit(df_dev, df_val, horizons=horizons, cadence_h=1.0, boundaries=bounds)
    _assert_causal_equal(
        x_res.predict_at_origin(df, origin, horizons),
        x_res.predict_at_origin(mutated, origin, horizons),
    )

    xp_res = XGBoostDirectModel(
        model_id="X+_res",
        sensor_covariates=SENSOR_COVARIATES,
        behavior_covariates=BEHAVIOR_COVARIATES,
        config=xgb_cfg,
        residual_target=True,
    )
    xp_res.fit(df_dev, df_val, horizons=horizons, cadence_h=1.0, boundaries=bounds)
    _assert_causal_equal(
        xp_res.predict_at_origin(df, origin, horizons),
        xp_res.predict_at_origin(mutated, origin, horizons),
    )


def test_aquapatch_parameter_count_and_causal_invariance() -> None:
    df = _make_panel(200)
    bounds = compute_split_boundaries(df["time_utc"], split_fractions=(0.6, 0.2, 0.2))
    df_dev = df.loc[df["time_utc"] < bounds.val_start_utc].copy()
    df_val = df.loc[
        (df["time_utc"] >= bounds.val_start_utc) & (df["time_utc"] < bounds.test_start_utc)
    ].copy()
    origin = pd.Timestamp(df["time_utc"].iloc[170])
    mutated = _mutate_future(df, origin)
    horizons = [1, 3, 6]

    cfg = AquaPatchConfig(
        context_len=48,
        patch_size=6,
        d_model=32,
        max_epochs=2,
        patience=2,
        batch_size=32,
        device="cpu",
        seed=42,
    )
    model = AquaPatchModel(sensor_covariates=SENSOR_COVARIATES, config=cfg)
    model.fit(df_dev, df_val, horizons=horizons, cadence_h=1.0, boundaries=bounds)

    assert model._net is not None
    n_params = sum(p.numel() for p in model._net.parameters())
    assert 10_000 <= n_params <= 100_000, f"Unexpected AquaPatch parameter count: {n_params}"

    _assert_causal_equal(
        model.predict_at_origin(df, origin, horizons),
        model.predict_at_origin(mutated, origin, horizons),
    )


@pytest.mark.parametrize("model_id", ["T0_28M", "T1_28M", "T2_28M"])
def test_timestral_28m_causal_invariance(model_id: str) -> None:
    settings = resolve_timestral_settings(
        model_id,
        {
            "timestral": {
                "device": "cpu",
                "context_window": 128,
                "local_files_only": True,
                "seed": 42,
            }
        },
    )
    try:
        forecaster = load_timestral_forecaster(settings)
    except Exception as exc:
        pytest.skip(f"Cached Timestral-28M checkpoint unavailable locally: {exc}")
    model = build_timestral_model(
        model_id=model_id,
        forecaster=forecaster,
        settings=settings,
        sensor_covariates=SENSOR_COVARIATES,
        behavior_covariates=BEHAVIOR_COVARIATES,
        cadence_h=1.0,
    )
    df = _make_panel(160)
    origin = pd.Timestamp(df["time_utc"].iloc[130])
    mutated = _mutate_future(df, origin)
    horizons = [1, 3, 6]

    p1 = model.predict_at_origin(df, origin, horizons)
    p2 = model.predict_at_origin(mutated, origin, horizons)
    _assert_causal_equal(p1, p2, tol=1e-6)
