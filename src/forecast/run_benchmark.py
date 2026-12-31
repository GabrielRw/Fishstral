"""Rolling origin benchmark runner for Fishstral forecasting models.

Loads paired oxygen and sonar records, applies common chronological splits with
strict boundary embargoes, fits XGBoost baselines on dev with val early
stopping, runs zero shot Timestral models, and writes predictions.parquet.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.forecast.baselines import XGBoostConfig, build_baseline_model
from src.forecast.interface import (
    BEHAVIOR_COVARIATES,
    DEFAULT_HORIZONS,
    MODEL_IDS,
    PREDICTION_COLUMNS,
    SENSOR_COVARIATES,
    SERIES_KEY_COLUMNS,
    SplitBoundaries,
    compute_split_boundaries,
    ensure_utc_series,
    infer_cadence_hours,
    mask_unobserved_oxygen,
    validate_input_frame,
)
from src.forecast.timestral_models import (
    TimestralSettings,
    build_timestral_model,
    load_timestral_forecaster,
)

BASELINE_IDS = {"P", "S", "X", "X+", "X+_lag1"}
TIMESTRAL_IDS = {"T0", "T1", "T2", "T2_lag1"}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML benchmark configuration."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dictionary configuration in {config_path}")
    return data


def _select_split_origins(
    df_series: pd.DataFrame,
    boundaries: SplitBoundaries,
    split_mode: str,
    max_origins: int | None,
    only_evaluable_origins: bool = False,
    horizons: Sequence[float] = DEFAULT_HORIZONS,
    obs_lookup: dict[pd.Timestamp, float] | None = None,
) -> list[tuple[pd.Timestamp, str]]:
    """Select ordered (origin_utc, split) tuples for one probe series."""
    times = ensure_utc_series(df_series["time_utc"]).unique().sort_values()
    selected: list[tuple[pd.Timestamp, str]] = []
    for ts in times:
        ts_val = pd.Timestamp(ts)
        split_name = boundaries.assign_split(ts_val)
        if split_mode != "all" and split_name != split_mode:
            continue
        if only_evaluable_origins and obs_lookup is not None:
            has_any_target = any(
                np.isfinite(obs_lookup.get(ts_val + pd.Timedelta(hours=float(h)), np.nan))
                for h in horizons
            )
            if not has_any_target:
                continue
        selected.append((ts_val, split_name))
    if max_origins is not None and max_origins > 0:
        selected = selected[:max_origins]
    return selected


def _build_ground_truth_lookup(
    df_series: pd.DataFrame,
    behavior_cols: Sequence[str],
) -> tuple[dict[pd.Timestamp, float], dict[pd.Timestamp, bool]]:
    """Build observed oxygen and paired sonar availability maps for scoring."""
    masked = mask_unobserved_oxygen(df_series)
    times = ensure_utc_series(masked["time_utc"])
    obs_map: dict[pd.Timestamp, float] = {}
    sonar_map: dict[pd.Timestamp, bool] = {}

    has_behavior_cols = [c for c in behavior_cols if c in masked.columns]
    if has_behavior_cols:
        sonar_present = masked[has_behavior_cols].notna().all(axis=1)
        # Treat origin as paired when primary depth metric is observed.
        if "school_depth_m" in masked.columns:
            sonar_present = masked["school_depth_m"].notna()
    else:
        sonar_present = pd.Series(False, index=masked.index)

    for ts, o2_val, sp in zip(times, masked["oxygen_value"], sonar_present):
        ts_val = pd.Timestamp(ts)
        obs_map[ts_val] = float(o2_val) if pd.notna(o2_val) else np.nan
        sonar_map[ts_val] = bool(sp)

    return obs_map, sonar_map


def _split_dev_val_frames(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice dev and val subsets strictly before test_start_utc."""
    times = ensure_utc_series(df["time_utc"])
    df_dev = df.loc[times < boundaries.val_start_utc].copy()
    df_val = df.loc[(times >= boundaries.val_start_utc) & (times < boundaries.test_start_utc)].copy()
    return df_dev, df_val


def run_benchmark(
    config: dict[str, Any],
    df_input: pd.DataFrame,
    split_mode: str = "test",
    model_ids: Sequence[str] | None = None,
    max_origins: int | None = None,
    cadence_h_override: float | None = None,
    only_evaluable_origins: bool = False,
) -> pd.DataFrame:
    """Execute rolling origin benchmark across selected models and return predictions."""
    validate_input_frame(df_input)
    if split_mode not in {"val", "test", "all"}:
        raise ValueError(f"Unsupported split mode: {split_mode}")

    bench_cfg = config.get("benchmark", {})
    cov_cfg = config.get("covariates", {})
    horizons = [float(h) for h in bench_cfg.get("horizons_h", list(DEFAULT_HORIZONS))]
    split_fractions = tuple(float(x) for x in bench_cfg.get("split_fractions", [0.6, 0.2, 0.2]))
    sensor_covs = tuple(cov_cfg.get("sensor", list(SENSOR_COVARIATES)))
    behavior_covs = tuple(cov_cfg.get("behavior", list(BEHAVIOR_COVARIATES)))

    requested_models = list(model_ids) if model_ids is not None else list(bench_cfg.get("models", list(MODEL_IDS)))
    for m_id in requested_models:
        if m_id not in BASELINE_IDS and m_id not in TIMESTRAL_IDS:
            raise ValueError(f"Unknown model id: {m_id}")

    df = df_input.copy()
    df["time_utc"] = ensure_utc_series(df["time_utc"])
    df = df.sort_values([*SERIES_KEY_COLUMNS, "time_utc"], kind="mergesort").reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("Input dataframe must contain at least 3 rows")

    cadence_h = float(cadence_h_override) if cadence_h_override is not None else infer_cadence_hours(df)
    boundaries = compute_split_boundaries(df["time_utc"], split_fractions=split_fractions)
    df_dev, df_val = _split_dev_val_frames(df, boundaries)

    xgb_cfg = XGBoostConfig.from_dict(config.get("xgboost", {}))
    ts_settings = TimestralSettings.from_dict(config.get("timestral", {}))

    need_timestral = any(m in TIMESTRAL_IDS for m in requested_models)
    shared_forecaster = load_timestral_forecaster(ts_settings) if need_timestral else None

    models = []
    for m_id in requested_models:
        if m_id in BASELINE_IDS:
            model = build_baseline_model(
                model_id=m_id,
                xgb_config=xgb_cfg,
                sensor_covariates=sensor_covs,
                behavior_covariates=behavior_covs,
            )
            t0 = time.perf_counter()
            model.fit(
                df_dev=df_dev,
                df_val=df_val,
                horizons=horizons,
                cadence_h=cadence_h,
                boundaries=boundaries,
            )
            elapsed = time.perf_counter() - t0
            if m_id.startswith("X"):
                print(f"[fit] {m_id} completed in {elapsed:.2f}s (cadence_h={cadence_h})")
            models.append(model)
        else:
            assert shared_forecaster is not None
            model = build_timestral_model(
                model_id=m_id,
                forecaster=shared_forecaster,
                settings=ts_settings,
                sensor_covariates=sensor_covs,
                behavior_covariates=behavior_covs,
                cadence_h=cadence_h,
            )
            models.append(model)

    output_parts: list[pd.DataFrame] = []
    for key_vals, grp in df.groupby(list(SERIES_KEY_COLUMNS), sort=True, dropna=False):
        site_id, cage_id, probe_id = key_vals
        grp_sorted = grp.sort_values("time_utc", kind="mergesort").reset_index(drop=True)
        unit_values = grp_sorted["oxygen_unit"].dropna().unique()
        oxygen_unit = str(unit_values[0]) if len(unit_values) > 0 else "unknown"

        obs_lookup, sonar_lookup = _build_ground_truth_lookup(grp_sorted, behavior_covs)
        origin_pairs = _select_split_origins(
            grp_sorted,
            boundaries,
            split_mode,
            max_origins,
            only_evaluable_origins=only_evaluable_origins,
            horizons=horizons,
            obs_lookup=obs_lookup,
        )
        if not origin_pairs:
            continue
        origins = [ts for ts, _ in origin_pairs]
        split_lookup = {ts: sp for ts, sp in origin_pairs}

        for model in models:
            t0 = time.perf_counter()
            raw = model.predict_origins(grp_sorted, origins=origins, horizons=horizons)
            elapsed = time.perf_counter() - t0
            print(
                f"[predict] {model.model_id} probe={probe_id} origins={len(origins)} "
                f"rows={len(raw)} elapsed={elapsed:.2f}s"
            )
            if len(raw) == 0:
                continue

            origin_ts_col = ensure_utc_series(raw["origin_utc"])
            target_ts_col = ensure_utc_series(raw["target_utc"])
            part = pd.DataFrame(
                {
                    "site_id": str(site_id),
                    "cage_id": str(cage_id),
                    "probe_id": str(probe_id),
                    "origin_utc": origin_ts_col,
                    "target_utc": target_ts_col,
                    "horizon_h": raw["horizon_h"].astype(float),
                    "model_id": model.model_id,
                    "observed_oxygen": [obs_lookup.get(pd.Timestamp(t), np.nan) for t in target_ts_col],
                    "oxygen_unit": oxygen_unit,
                    "point_estimate": raw["point_estimate"].astype(float),
                    "q05": raw["q05"].astype(float),
                    "q10": raw["q10"].astype(float),
                    "q25": raw["q25"].astype(float),
                    "q50": raw["q50"].astype(float),
                    "q75": raw["q75"].astype(float),
                    "q90": raw["q90"].astype(float),
                    "q95": raw["q95"].astype(float),
                    "has_paired_sonar": [bool(sonar_lookup.get(pd.Timestamp(o), False)) for o in origin_ts_col],
                    "split": [split_lookup.get(pd.Timestamp(o), split_mode) for o in origin_ts_col],
                },
                columns=list(PREDICTION_COLUMNS),
            )
            output_parts.append(part)

    if not output_parts:
        return pd.DataFrame(columns=list(PREDICTION_COLUMNS))

    result = pd.concat(output_parts, ignore_index=True)
    result = result.sort_values(
        ["site_id", "cage_id", "probe_id", "model_id", "origin_utc", "horizon_h"],
        kind="mergesort",
    ).reset_index(drop=True)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run rolling origin forecasting benchmark for Fishstral."
    )
    parser.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    parser.add_argument("--data", required=True, help="Path to canonical paired parquet file.")
    parser.add_argument("--out", required=True, help="Destination path for predictions parquet.")
    parser.add_argument(
        "--split",
        default="test",
        choices=["val", "test", "all"],
        help="Target origin split to forecast (default test).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma separated list of model IDs to run.",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=None,
        help="Optional maximum number of origins per probe for smoke checks.",
    )
    parser.add_argument(
        "--cadence-h",
        type=float,
        default=None,
        help="Optional override for sampling cadence in hours.",
    )
    parser.add_argument(
        "--only-evaluable-origins",
        action="store_true",
        help="Skip origins where zero requested horizons have observed oxygen targets.",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicitly allow synthetic input fixtures for non benchmark checks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    config = load_config(args.config)
    data_path = Path(args.data)
    out_path = Path(args.out)

    df = pd.read_parquet(data_path)
    is_synth = False
    if "is_synthetic" in df.columns:
        is_synth = bool(df["is_synthetic"].fillna(False).astype(bool).any())
    if is_synth and not args.allow_synthetic:
        raise ValueError(
            "Refusing to run benchmark on synthetic data without explicit --allow-synthetic flag."
        )
    if is_synth and "results" in out_path.parts:
        raise ValueError("Refusing to write synthetic predictions into results/.")

    model_ids = (
        [item.strip() for item in args.models.split(",") if item.strip()]
        if args.models
        else None
    )

    preds = run_benchmark(
        config=config,
        df_input=df,
        split_mode=args.split,
        model_ids=model_ids,
        max_origins=args.max_origins,
        cadence_h_override=args.cadence_h,
        only_evaluable_origins=args.only_evaluable_origins,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_path, index=False)
    print(f"[done] Wrote {len(preds)} predictions to {out_path}")


if __name__ == "__main__":
    main()
