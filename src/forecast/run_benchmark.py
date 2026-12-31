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

from src.forecast.aquapatch_model import AquaPatchConfig, AquaPatchModel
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
    ensure_utc_timestamp,
    hours_to_timedelta,
    infer_cadence_hours,
    mask_unobserved_oxygen,
    validate_input_frame,
)
from src.forecast.timestral_models import (
    build_timestral_model,
    load_timestral_forecaster,
    resolve_timestral_settings,
)

BASELINE_IDS = {"P", "S", "OLS", "X", "X_res", "X+", "X+_lag1", "X+_res"}
AQUAPATCH_IDS = {"AquaPatch"}
TIMESTRAL_IDS = {"T0", "T1", "T2", "T2_lag1", "T0_28M", "T1_28M", "T2_28M"}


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
                np.isfinite(obs_lookup.get(ts_val + hours_to_timedelta(float(h)), np.nan))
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

    for ts, o2_val, sp in zip(times, masked["oxygen_value"], sonar_present, strict=True):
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
    df_val = df.loc[
        (times >= boundaries.val_start_utc) & (times < boundaries.test_start_utc)
    ].copy()
    return df_dev, df_val


def _filter_dev_available_covariates(
    df_dev: pd.DataFrame,
    candidates: Sequence[str],
) -> tuple[str, ...]:
    """Keep only covariates that exist and have at least one finite value in df_dev."""
    if len(df_dev) == 0:
        return ()
    kept: list[str] = []
    for col in candidates:
        if col in df_dev.columns:
            vals = pd.to_numeric(df_dev[col], errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(vals).any():
                kept.append(col)
    return tuple(kept)


def _resolve_split_boundaries(
    timestamps: pd.Series | pd.DatetimeIndex,
    split_fractions: Sequence[float],
    val_start_override: str | pd.Timestamp | None = None,
    test_start_override: str | pd.Timestamp | None = None,
) -> SplitBoundaries:
    """Compute chronological split boundaries honoring optional UTC overrides."""
    unique_times = ensure_utc_series(timestamps).unique().sort_values()
    if len(unique_times) < 3:
        raise ValueError(f"Need at least 3 unique timestamps to split, got {len(unique_times)}")

    start_ts = pd.Timestamp(unique_times[0])
    end_ts = pd.Timestamp(unique_times[-1])

    if val_start_override is None and test_start_override is None:
        return compute_split_boundaries(unique_times, split_fractions=split_fractions)

    test_ts = (
        ensure_utc_timestamp(test_start_override)
        if test_start_override is not None
        else compute_split_boundaries(unique_times, split_fractions=split_fractions).test_start_utc
    )

    if val_start_override is not None:
        val_ts = ensure_utc_timestamp(val_start_override)
    else:
        pre_test = unique_times[unique_times < test_ts]
        if len(pre_test) < 2:
            raise ValueError(
                f"Need at least 2 timestamps before test_start_utc={test_ts.isoformat()}"
            )
        dev_f, val_f, _ = (float(x) for x in split_fractions)
        frac = dev_f / (dev_f + val_f) if (dev_f + val_f) > 0 else 0.75
        val_idx = max(1, min(len(pre_test) - 1, int(np.floor(len(pre_test) * frac))))
        val_ts = pd.Timestamp(pre_test[val_idx])

    if not (start_ts < val_ts < test_ts <= end_ts):
        raise ValueError(
            "Invalid split boundaries: require start < val_start < test_start <= end, "
            f"got start={start_ts.isoformat()}, val_start={val_ts.isoformat()}, "
            f"test_start={test_ts.isoformat()}, end={end_ts.isoformat()}"
        )

    return SplitBoundaries(
        start_utc=start_ts,
        val_start_utc=val_ts,
        test_start_utc=test_ts,
        end_utc=end_ts,
    )


def _merge_predictions(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge new model predictions onto existing parquet after verifying exact origin alignment."""
    if len(new_df) == 0:
        raise ValueError("Refusing to merge empty new predictions frame.")
    if len(existing_df) == 0:
        return new_df.copy()

    existing_work = existing_df.copy()
    new_work = new_df.copy()
    for frame in (existing_work, new_work):
        frame["origin_utc"] = ensure_utc_series(frame["origin_utc"])
        frame["target_utc"] = ensure_utc_series(frame["target_utc"])
        frame["horizon_h"] = frame["horizon_h"].astype(float)

    def _key_set(frame: pd.DataFrame) -> set[tuple[Any, ...]]:
        return set(
            zip(
                frame["site_id"].astype(str),
                frame["cage_id"].astype(str),
                frame["probe_id"].astype(str),
                frame["origin_utc"],
                frame["horizon_h"],
                strict=True,
            )
        )

    new_models = set(new_work["model_id"].astype(str).unique())
    ref_df = existing_work.loc[~existing_work["model_id"].astype(str).isin(new_models)]
    if len(ref_df) == 0:
        ref_df = existing_work

    ref_keys = _key_set(ref_df)
    for model_id, m_grp in new_work.groupby("model_id", sort=True):
        m_keys = _key_set(m_grp)
        if m_keys != ref_keys:
            missing = len(ref_keys - m_keys)
            extra = len(m_keys - ref_keys)
            raise ValueError(
                f"Origin alignment mismatch when merging model {model_id}: "
                f"existing has {len(ref_keys)} keys, new has {len(m_keys)} keys "
                f"(missing={missing}, extra={extra})."
            )

    kept = existing_work.loc[~existing_work["model_id"].astype(str).isin(new_models)]
    merged = pd.concat([kept, new_work], ignore_index=True)
    merged = merged.sort_values(
        ["site_id", "cage_id", "probe_id", "model_id", "origin_utc", "horizon_h"],
        kind="mergesort",
    ).reset_index(drop=True)
    return merged[list(PREDICTION_COLUMNS)]


def run_benchmark(
    config: dict[str, Any],
    df_input: pd.DataFrame,
    split_mode: str = "test",
    model_ids: Sequence[str] | None = None,
    max_origins: int | None = None,
    cadence_h_override: float | None = None,
    only_evaluable_origins: bool = False,
    val_start_utc_override: str | pd.Timestamp | None = None,
    test_start_utc_override: str | pd.Timestamp | None = None,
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

    requested_models = (
        list(model_ids) if model_ids is not None else list(bench_cfg.get("models", list(MODEL_IDS)))
    )
    valid_ids = BASELINE_IDS | AQUAPATCH_IDS | TIMESTRAL_IDS
    for m_id in requested_models:
        if m_id not in valid_ids:
            raise ValueError(f"Unknown model id: {m_id}")

    df = df_input.copy()
    df["time_utc"] = ensure_utc_series(df["time_utc"])
    df = df.sort_values([*SERIES_KEY_COLUMNS, "time_utc"], kind="mergesort").reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("Input dataframe must contain at least 3 rows")

    val_override = val_start_utc_override or bench_cfg.get("val_start_utc")
    test_override = test_start_utc_override or bench_cfg.get("test_start_utc")
    cadence_h = (
        float(cadence_h_override) if cadence_h_override is not None else infer_cadence_hours(df)
    )
    boundaries = _resolve_split_boundaries(
        df["time_utc"],
        split_fractions=split_fractions,
        val_start_override=val_override,
        test_start_override=test_override,
    )
    df_dev, df_val = _split_dev_val_frames(df, boundaries)

    # Filter covariates strictly on dev so zero future leakage occurs and trout datasets skip missing columns.
    active_sensor_covs = _filter_dev_available_covariates(df_dev, sensor_covs)
    active_behavior_covs = _filter_dev_available_covariates(df_dev, behavior_covs)

    xgb_cfg = XGBoostConfig.from_dict(config.get("xgboost", {}))
    ols_lags_raw = (config.get("ols") or {}).get("oxygen_lags_hours")
    ols_lags = tuple(float(x) for x in ols_lags_raw) if ols_lags_raw else None
    aquapatch_cfg = AquaPatchConfig.from_dict(config.get("aquapatch", {}))

    forecaster_cache: dict[tuple[str, str | None, str, int], Any] = {}

    models = []
    for m_id in requested_models:
        if m_id in BASELINE_IDS:
            model = build_baseline_model(
                model_id=m_id,
                xgb_config=xgb_cfg,
                sensor_covariates=active_sensor_covs,
                behavior_covariates=active_behavior_covs,
                ols_lags_hours=ols_lags,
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
            if m_id.startswith("X") or m_id == "OLS":
                print(f"[fit] {m_id} completed in {elapsed:.2f}s (cadence_h={cadence_h})")
            models.append(model)
        elif m_id in AQUAPATCH_IDS:
            model = AquaPatchModel(
                sensor_covariates=active_sensor_covs,
                config=aquapatch_cfg,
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
            print(
                f"[fit] {m_id} completed in {elapsed:.2f}s "
                f"(params={model.n_parameters}, best_epoch={model.best_epoch}, "
                f"best_val_loss={model.best_val_loss:.4f}, covariates={list(active_sensor_covs)})"
            )
            models.append(model)
        else:
            ts_settings = resolve_timestral_settings(m_id, config)
            cache_key = (
                ts_settings.model_repo,
                ts_settings.revision,
                ts_settings.device,
                ts_settings.context_window,
            )
            if cache_key not in forecaster_cache:
                t0 = time.perf_counter()
                forecaster_cache[cache_key] = load_timestral_forecaster(ts_settings)
                print(
                    f"[load] {ts_settings.model_repo}@{ts_settings.revision} "
                    f"in {time.perf_counter() - t0:.2f}s"
                )
            model = build_timestral_model(
                model_id=m_id,
                forecaster=forecaster_cache[cache_key],
                settings=ts_settings,
                sensor_covariates=active_sensor_covs,
                behavior_covariates=active_behavior_covs,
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
                    "observed_oxygen": [
                        obs_lookup.get(pd.Timestamp(t), np.nan) for t in target_ts_col
                    ],
                    "oxygen_unit": oxygen_unit,
                    "point_estimate": raw["point_estimate"].astype(float),
                    "q05": raw["q05"].astype(float),
                    "q10": raw["q10"].astype(float),
                    "q25": raw["q25"].astype(float),
                    "q50": raw["q50"].astype(float),
                    "q75": raw["q75"].astype(float),
                    "q90": raw["q90"].astype(float),
                    "q95": raw["q95"].astype(float),
                    "has_paired_sonar": [
                        bool(sonar_lookup.get(pd.Timestamp(o), False)) for o in origin_ts_col
                    ],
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
        "--val-start-utc",
        default=None,
        help="Optional ISO 8601 UTC override for validation split start.",
    )
    parser.add_argument(
        "--test-start-utc",
        default=None,
        help="Optional ISO 8601 UTC override for test split start.",
    )
    parser.add_argument(
        "--merge-into",
        default=None,
        help="Optional existing predictions parquet to merge newly run models into after origin check.",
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
        [item.strip() for item in args.models.split(",") if item.strip()] if args.models else None
    )

    preds = run_benchmark(
        config=config,
        df_input=df,
        split_mode=args.split,
        model_ids=model_ids,
        max_origins=args.max_origins,
        cadence_h_override=args.cadence_h,
        only_evaluable_origins=args.only_evaluable_origins,
        val_start_utc_override=args.val_start_utc,
        test_start_utc_override=args.test_start_utc,
    )

    if args.merge_into:
        merge_path = Path(args.merge_into)
        existing = pd.read_parquet(merge_path)
        preds = _merge_predictions(existing, preds)
        print(
            f"[merge] Verified origin alignment against {merge_path}; "
            f"merged total rows={len(preds)}, models={sorted(preds['model_id'].unique())}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out_path, index=False)
    print(f"[done] Wrote {len(preds)} predictions to {out_path}")


if __name__ == "__main__":
    main()
