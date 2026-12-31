"""Audit Preore (Zenodo 5907365) and Royer and Pastres (Zenodo 7309038) trout datasets.

Produces:
  data/preore.parquet
  data/royer.parquet
  reports/figures/preore_coverage.png
  reports/figures/royer_series.png
  reports/trout_audit.md
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.schema import coerce_paired_dtypes, validate_paired_dataframe  # noqa: E402

PREORE_RAW_DIR = REPO_ROOT / "data" / "raw" / "preore"
PREORE_EXTRACTED = PREORE_RAW_DIR / "extracted"
PREORE_META_PATH = PREORE_RAW_DIR / "zenodo_5907365_metadata.json"

ROYER_RAW_DIR = REPO_ROOT / "data" / "raw" / "royer"
ROYER_EXTRACTED = ROYER_RAW_DIR / "extracted"
ROYER_META_PATH = ROYER_RAW_DIR / "zenodo_7309038_metadata.json"

MANIFEST_PATH = REPO_ROOT / "data" / "trout_manifest.csv"

PREORE_OUT = REPO_ROOT / "data" / "preore.parquet"
ROYER_OUT = REPO_ROOT / "data" / "royer.parquet"
REPORT_OUT = REPO_ROOT / "reports" / "trout_audit.md"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_PREORE_COVERAGE = FIG_DIR / "preore_coverage.png"
FIG_ROYER_SERIES = FIG_DIR / "royer_series.png"

TROUT_LOW_OXYGEN_MG_L = 7.0
ROYER_TRAIN_HOURS = 417
ROYER_TEST_HOURS = 279

PREORE_SITE_ID = "PREORE"
PREORE_CAGE_ID = "raceway_fem"
PREORE_PROBE_ID = "preore_fem_exit_odo"

ROYER_SITE_ID = "ROYER"
ROYER_CAGE_ID = "raceway_out"
ROYER_PROBE_ID = "royer_out_odo"


def load_preore_sensor(filename: str) -> pd.Series:
    """Load a single-variable Preore CSV as a UTC-indexed Series."""
    df = pd.read_csv(PREORE_EXTRACTED / filename)
    ts = pd.to_datetime(df["observed_timestamp"], utc=True)
    val = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    return pd.Series(val.to_numpy(dtype=np.float64), index=ts, name=df.columns[1]).sort_index()


def to_completed_hour_mean(series: pd.Series) -> pd.DataFrame:
    """Aggregate raw UTC samples in [t - 1h, t) to completed hour ending at t."""
    hour_end = series.index.floor("h") + pd.Timedelta(hours=1)
    grouped = series.groupby(hour_end).agg(["mean", "count"])
    grouped.index.name = "time_utc"
    return grouped


def count_episodes_below(series: pd.Series, threshold: float) -> dict[str, Any]:
    """Count hours and contiguous observed-hour episodes strictly below threshold.

    A missing hour breaks an episode so gaps never falsely merge separate events.
    """
    is_below = series.lt(threshold) & series.notna()
    n_hours = int(is_below.sum())
    if n_hours == 0:
        return {
            "threshold_mg_l": float(threshold),
            "n_hours": 0,
            "n_episodes": 0,
            "max_episode_h": 0,
        }

    # Shift on regular hourly index: True starting an episode where previous hour was not True
    prev_below = is_below.shift(1, fill_value=False)
    starts = is_below & (~prev_below)
    ep_id = starts.cumsum().where(is_below)
    ep_lengths = ep_id.dropna().value_counts()
    return {
        "threshold_mg_l": float(threshold),
        "n_hours": n_hours,
        "n_episodes": int(len(ep_lengths)),
        "max_episode_h": int(ep_lengths.max()),
    }


def gap_statistics(observed_mask: pd.Series) -> dict[str, Any]:
    """Compute missing gap counts and longest contiguous gap in hours."""
    is_missing = ~observed_mask.astype(bool)
    n_missing = int(is_missing.sum())
    if n_missing == 0:
        return {"n_missing_hours": 0, "n_gaps": 0, "longest_gap_h": 0, "gaps_top5": []}
    prev_missing = is_missing.shift(1, fill_value=False)
    starts = is_missing & (~prev_missing)
    gap_id = starts.cumsum().where(is_missing)
    records: list[dict[str, Any]] = []
    for gid, grp in observed_mask.groupby(gap_id.dropna()):
        del gid
        records.append(
            {
                "start_utc": str(grp.index.min()),
                "end_utc": str(grp.index.max()),
                "hours": int(len(grp)),
            }
        )
    records.sort(key=lambda r: r["hours"], reverse=True)
    return {
        "n_missing_hours": n_missing,
        "n_gaps": len(records),
        "longest_gap_h": records[0]["hours"],
        "gaps_top5": records[:5],
    }


def build_preore() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build canonical hourly Parquet table and diagnostics for Preore Zenodo 5907365."""
    exit_files = {
        "oxygen_value": "PREORE_FEM_EXIT-ODO.csv",
        "temperature_c": "PREORE_FEM_EXIT-Temp.csv",
        "salinity": "PREORE_FEM_EXIT-Sal.csv",
        "conductivity_us_cm": "PREORE_FEM_EXIT-Cond.csv",
        "sensor_depth_m": "PREORE_FEM_EXIT-Depth.csv",
        "nh3_mg_l": "PREORE_FEM_EXIT-NH3.csv",
        "nh4_mg_l": "PREORE_FEM_EXIT-NH4+.csv",
        "nitrates_mg_l": "PREORE_FEM_EXIT-NO3.csv",
        "ph": "PREORE_FEM_EXIT-pH.csv",
    }
    entrance_files = {
        "inlet_oxygen_value": "PREORE_FEM_ENTRANCE-ODO.csv",
        "inlet_temperature_c": "PREORE_FEM_ENTRANCE-Temp.csv",
        "inlet_salinity": "PREORE_FEM_ENTRANCE-Sal.csv",
        "inlet_conductivity_us_cm": "PREORE_FEM_ENTRANCE-Cond.csv",
        "inlet_sensor_depth_m": "PREORE_FEM_ENTRANCE-Depth.csv",
        "inlet_nh3_mg_l": "PREORE_FEM_ENTRANCE-NH3.csv",
        "inlet_nh4_mg_l": "PREORE_FEM_ENTRANCE-NH4+.csv",
        "inlet_nitrates_mg_l": "PREORE_FEM_ENTRANCE-NO3.csv",
        "inlet_ph": "PREORE_FEM_ENTRANCE-pH.csv",
    }

    raw_exit_odo = load_preore_sensor(exit_files["oxygen_value"])
    raw_inlet_odo = load_preore_sensor(entrance_files["inlet_oxygen_value"])

    exit_odo_h = to_completed_hour_mean(raw_exit_odo)
    inlet_odo_h = to_completed_hour_mean(raw_inlet_odo)

    all_starts = [exit_odo_h.index.min(), inlet_odo_h.index.min()]
    all_ends = [exit_odo_h.index.max(), inlet_odo_h.index.max()]
    grid = pd.date_range(min(all_starts), max(all_ends), freq="1h", tz="UTC", name="time_utc")

    df = pd.DataFrame(index=grid)
    df["oxygen_value"] = exit_odo_h["mean"].reindex(grid)
    df["n_oxygen_samples"] = exit_odo_h["count"].reindex(grid).fillna(0).astype(np.int64)
    df["oxygen_observed"] = df["oxygen_value"].notna() & (df["n_oxygen_samples"] > 0)

    for col, fname in exit_files.items():
        if col == "oxygen_value":
            continue
        df[col] = to_completed_hour_mean(load_preore_sensor(fname))["mean"].reindex(grid)

    df["inlet_oxygen_value"] = inlet_odo_h["mean"].reindex(grid)
    for col, fname in entrance_files.items():
        if col == "inlet_oxygen_value":
            continue
        df[col] = to_completed_hour_mean(load_preore_sensor(fname))["mean"].reindex(grid)

    # Aggregate individual VAKI optical frame detections to completed hours (no imputation)
    vaki_w = load_preore_sensor("PREORE_VAKI-Weight.csv")
    vaki_l = load_preore_sensor("PREORE_VAKI-Length.csv")
    vaki_c = load_preore_sensor("PREORE_VAKI-CF.csv")
    vaki_w_h = to_completed_hour_mean(vaki_w)
    vaki_l_h = to_completed_hour_mean(vaki_l)
    vaki_c_h = to_completed_hour_mean(vaki_c)
    df["vaki_weight_g"] = vaki_w_h["mean"].reindex(grid)
    df["vaki_length_mm"] = vaki_l_h["mean"].reindex(grid)
    df["vaki_cf"] = vaki_c_h["mean"].reindex(grid)
    df["vaki_n_fish"] = vaki_w_h["count"].reindex(grid).fillna(0).astype(np.int64)

    # Build quality flags per hour
    oxy_diff = df["oxygen_value"].diff().abs()
    flags_list: list[str] = []
    for ts, row in df.iterrows():
        tokens: list[str] = []
        if not bool(row["oxygen_observed"]):
            tokens.append("missing_oxygen")
        else:
            if float(row["oxygen_value"]) < TROUT_LOW_OXYGEN_MG_L:
                tokens.append("low_oxygen_lt_7")
            if pd.notna(oxy_diff.loc[ts]) and float(oxy_diff.loc[ts]) > 3.0:
                tokens.append("oxygen_step_gt_3")
        if pd.notna(row["nitrates_mg_l"]) and float(row["nitrates_mg_l"]) > 20.0:
            tokens.append("exit_no3_drift_gt_20")
        if pd.notna(row["inlet_nitrates_mg_l"]) and float(row["inlet_nitrates_mg_l"]) > 20.0:
            tokens.append("inlet_no3_spike_gt_20")
        if pd.notna(row["inlet_nh4_mg_l"]) and float(row["inlet_nh4_mg_l"]) > 5.0:
            tokens.append("inlet_nh4_spike_gt_5")
        if bool(row["oxygen_observed"]) and pd.isna(row["sensor_depth_m"]):
            tokens.append("exit_depth_absent")
        flags_list.append(";".join(tokens))

    df = df.reset_index()
    df["site_id"] = PREORE_SITE_ID
    df["cage_id"] = PREORE_CAGE_ID
    df["probe_id"] = PREORE_PROBE_ID
    df["probe_depth_m"] = np.nan
    df["available_at_utc"] = df["time_utc"]
    df["oxygen_available_at_utc"] = pd.Series(
        np.where(df["oxygen_observed"], df["time_utc"], pd.NaT)
    )
    df["oxygen_available_at_utc"] = pd.to_datetime(df["oxygen_available_at_utc"], utc=True)
    df["sonar_available_at_utc"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    df["oxygen_unit"] = "mg/L"
    df["school_depth_m"] = np.nan
    df["depth_spread_m"] = np.nan
    df["upper_share"] = np.nan
    df["sonar_coverage"] = np.nan
    df["n_sonar_samples"] = 0
    df["quality_flags"] = flags_list
    df["oxygen_reconstructed"] = False
    df["is_synthetic"] = False

    df = coerce_paired_dtypes(df)
    validate_paired_dataframe(
        df,
        allow_synthetic=False,
        allow_extra_columns=True,
        require_monotonic_time=True,
        require_non_empty=True,
    )

    # Diagnostics: campaigns, UNIVE_MOD1 comparison (never used as target), low oxygen stats
    mod_odo = load_preore_sensor("UNIVE_MOD1.DISSOLVED_OXYGEN_CON.concentration.4::59.csv")
    mod_odo_h = to_completed_hour_mean(mod_odo)["mean"]
    obs_series = df.set_index("time_utc")["oxygen_value"]
    mod_cmp = pd.concat(
        [obs_series.rename("obs"), mod_odo_h.rename("mod")], axis=1, sort=False
    ).dropna()

    # Chronological campaign detection on observed EXIT hours
    obs_only = df.loc[
        df["oxygen_observed"], ["time_utc", "oxygen_value", "n_oxygen_samples"]
    ].reset_index(drop=True)
    breaks = obs_only.index[obs_only["time_utc"].diff() > pd.Timedelta(hours=1)].tolist()
    c_starts = [0] + breaks
    c_ends = [b - 1 for b in breaks] + [len(obs_only) - 1]
    campaigns: list[dict[str, Any]] = []
    for idx, (s, e) in enumerate(zip(c_starts, c_ends, strict=True), 1):
        sub = obs_only.iloc[s : e + 1]
        campaigns.append(
            {
                "campaign": idx,
                "start_utc": str(sub["time_utc"].iloc[0]),
                "end_utc": str(sub["time_utc"].iloc[-1]),
                "observed_hours": int(len(sub)),
                "raw_samples": int(sub["n_oxygen_samples"].sum()),
                "samples_per_hour": sorted(int(v) for v in sub["n_oxygen_samples"].unique()),
                "min_mg_l": float(sub["oxygen_value"].min()),
                "median_mg_l": float(sub["oxygen_value"].median()),
                "max_mg_l": float(sub["oxygen_value"].max()),
            }
        )

    # Chronological dev/val (first 60% of observed hours) thresholds for low oxygen episodes
    n_obs = len(obs_only)
    split_idx = int(np.floor(0.6 * n_obs))
    dev_vals = obs_only.iloc[:split_idx]["oxygen_value"]
    split_ts = obs_only.iloc[split_idx]["time_utc"]
    p05_dev = float(dev_vals.quantile(0.05))
    p10_dev = float(dev_vals.quantile(0.10))
    p05_full = float(obs_only["oxygen_value"].quantile(0.05))
    p10_full = float(obs_only["oxygen_value"].quantile(0.10))

    obs_mask_idx = df.set_index("time_utc")["oxygen_observed"]
    diag: dict[str, Any] = {
        "total_hours": int(len(df)),
        "observed_hours": int(n_obs),
        "coverage_pct": float(100.0 * n_obs / len(df)),
        "raw_exit_samples": int(len(raw_exit_odo)),
        "raw_inlet_samples": int(len(raw_inlet_odo)),
        "raw_vaki_detections": int(len(vaki_w)),
        "vaki_observed_hours": int((df["vaki_n_fish"] > 0).sum()),
        "start_utc": str(df["time_utc"].min()),
        "end_utc": str(df["time_utc"].max()),
        "raw_exit_start_utc": str(raw_exit_odo.index.min()),
        "raw_exit_end_utc": str(raw_exit_odo.index.max()),
        "inlet_observed_hours": int(df["inlet_oxygen_value"].notna().sum()),
        "exit_depth_observed_hours": int(df["sensor_depth_m"].notna().sum()),
        "oxygen_min": float(obs_only["oxygen_value"].min()),
        "oxygen_p01": float(obs_only["oxygen_value"].quantile(0.01)),
        "oxygen_p05_full": p05_full,
        "oxygen_p10_full": p10_full,
        "oxygen_median": float(obs_only["oxygen_value"].median()),
        "oxygen_mean": float(obs_only["oxygen_value"].mean()),
        "oxygen_p95": float(obs_only["oxygen_value"].quantile(0.95)),
        "oxygen_p99": float(obs_only["oxygen_value"].quantile(0.99)),
        "oxygen_max": float(obs_only["oxygen_value"].max()),
        "dev60_hours": int(split_idx),
        "dev60_split_utc": str(split_ts),
        "dev60_p05": p05_dev,
        "dev60_p10": p10_dev,
        "episodes_lt_7_full": count_episodes_below(obs_series, TROUT_LOW_OXYGEN_MG_L),
        "episodes_lt_p05_dev_full": count_episodes_below(obs_series, p05_dev),
        "episodes_lt_p10_dev_full": count_episodes_below(obs_series, p10_dev),
        "episodes_lt_p05_full": count_episodes_below(obs_series, p05_full),
        "episodes_lt_p10_full": count_episodes_below(obs_series, p10_full),
        "gaps": gap_statistics(obs_mask_idx),
        "campaigns": campaigns,
        "unive_mod1_rows": int(len(mod_odo)),
        "unive_mod1_overlap_hours": int(len(mod_cmp)),
        "unive_mod1_corr": float(mod_cmp.corr().iloc[0, 1]),
        "unive_mod1_mae_mg_l": float((mod_cmp["obs"] - mod_cmp["mod"]).abs().mean()),
        "n_exit_no3_drift_hours": int((df["nitrates_mg_l"] > 20.0).sum()),
        "n_inlet_no3_spike_hours": int((df["inlet_nitrates_mg_l"] > 20.0).sum()),
        "n_inlet_nh4_spike_hours": int((df["inlet_nh4_mg_l"] > 5.0).sum()),
        "n_oxygen_step_gt_3_hours": int((oxy_diff > 3.0).sum()),
        "exit_no3_max": float(df["nitrates_mg_l"].max()),
        "exit_temp_min": float(df["temperature_c"].min()),
        "exit_temp_max": float(df["temperature_c"].max()),
        "exit_sal_min": float(df["salinity"].min()),
        "exit_sal_max": float(df["salinity"].max()),
    }
    return df, diag


def build_royer(preore_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build canonical hourly Parquet table and diagnostics for Royer Zenodo 7309038."""
    raw_in = pd.read_csv(ROYER_EXTRACTED / "IN.csv")
    raw_out = pd.read_csv(ROYER_EXTRACTED / "OUT.csv")

    # Verified 696/696 exact match against Preore UTC at -2h offset (Europe/Rome CEST, UTC+2)
    raw_in["ts_utc"] = (
        pd.to_datetime(raw_in["TIME"]).dt.tz_localize("Europe/Rome").dt.tz_convert("UTC")
    )
    raw_out["ts_utc"] = (
        pd.to_datetime(raw_out["TIME"]).dt.tz_localize("Europe/Rome").dt.tz_convert("UTC")
    )

    # Verify biomass and weight columns are identical across IN.csv and OUT.csv
    assert np.allclose(raw_in["VAKI_WEIGHT_g"], raw_out["VAKI_WEIGHT_g"], atol=1e-12)
    assert np.allclose(raw_in["LEO_BIOMASS_kg"], raw_out["LEO_BIOMASS_kg"], atol=1e-12)

    out_odo_s = pd.Series(raw_out["ODO.mg.L"].to_numpy(dtype=np.float64), index=raw_out["ts_utc"])
    in_odo_s = pd.Series(raw_in["ODO.mg.L"].to_numpy(dtype=np.float64), index=raw_in["ts_utc"])
    out_temp_s = pd.Series(raw_out["Temp.C"].to_numpy(dtype=np.float64), index=raw_out["ts_utc"])
    in_temp_s = pd.Series(raw_in["Temp.C"].to_numpy(dtype=np.float64), index=raw_in["ts_utc"])
    vaki_w_s = pd.Series(
        raw_out["VAKI_WEIGHT_g"].to_numpy(dtype=np.float64), index=raw_out["ts_utc"]
    )
    biomass_s = pd.Series(
        raw_out["LEO_BIOMASS_kg"].to_numpy(dtype=np.float64), index=raw_out["ts_utc"]
    )

    out_odo_h = to_completed_hour_mean(out_odo_s)
    in_odo_h = to_completed_hour_mean(in_odo_s)

    grid = pd.date_range(
        out_odo_h.index.min(), out_odo_h.index.max(), freq="1h", tz="UTC", name="time_utc"
    )
    df = pd.DataFrame(index=grid)
    df["oxygen_value"] = out_odo_h["mean"].reindex(grid)
    df["n_oxygen_samples"] = out_odo_h["count"].reindex(grid).fillna(0).astype(np.int64)
    df["oxygen_observed"] = df["oxygen_value"].notna() & (df["n_oxygen_samples"] > 0)
    df["temperature_c"] = to_completed_hour_mean(out_temp_s)["mean"].reindex(grid)
    df["salinity"] = np.nan
    df["inlet_oxygen_value"] = in_odo_h["mean"].reindex(grid)
    df["inlet_temperature_c"] = to_completed_hour_mean(in_temp_s)["mean"].reindex(grid)
    df["vaki_weight_g"] = to_completed_hour_mean(vaki_w_s)["mean"].reindex(grid)
    df["leo_biomass_kg"] = to_completed_hour_mean(biomass_s)["mean"].reindex(grid)

    oxy_diff = df["oxygen_value"].diff().abs()
    flags_list: list[str] = []
    for ts, row in df.iterrows():
        tokens: list[str] = []
        if not bool(row["oxygen_observed"]):
            tokens.append("missing_oxygen")
        else:
            if float(row["oxygen_value"]) < TROUT_LOW_OXYGEN_MG_L:
                tokens.append("low_oxygen_lt_7")
            if pd.notna(oxy_diff.loc[ts]) and float(oxy_diff.loc[ts]) > 3.0:
                tokens.append("oxygen_step_gt_3")
        flags_list.append(";".join(tokens))

    df = df.reset_index()
    df["site_id"] = ROYER_SITE_ID
    df["cage_id"] = ROYER_CAGE_ID
    df["probe_id"] = ROYER_PROBE_ID
    df["probe_depth_m"] = np.nan
    df["available_at_utc"] = df["time_utc"]
    df["oxygen_available_at_utc"] = pd.to_datetime(
        np.where(df["oxygen_observed"], df["time_utc"], pd.NaT), utc=True
    )
    df["sonar_available_at_utc"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    df["oxygen_unit"] = "mg/L"
    df["school_depth_m"] = np.nan
    df["depth_spread_m"] = np.nan
    df["upper_share"] = np.nan
    df["sonar_coverage"] = np.nan
    df["n_sonar_samples"] = 0
    df["quality_flags"] = flags_list
    df["oxygen_reconstructed"] = False
    df["is_synthetic"] = False

    df = coerce_paired_dtypes(df)
    validate_paired_dataframe(
        df,
        allow_synthetic=False,
        allow_extra_columns=True,
        require_monotonic_time=True,
        require_non_empty=True,
    )

    # Cross check exact overlap with Preore
    overlap = pd.merge(
        df[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]],
        preore_df[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]],
        on="time_utc",
        suffixes=("_royer", "_preore"),
        how="inner",
    )
    max_odo_diff = float(
        (overlap["oxygen_value_royer"] - overlap["oxygen_value_preore"]).abs().max()
    )
    max_inlet_diff = float(
        (overlap["inlet_oxygen_value_royer"] - overlap["inlet_oxygen_value_preore"]).abs().max()
    )
    max_temp_diff = float(
        (overlap["temperature_c_royer"] - overlap["temperature_c_preore"]).abs().max()
    )
    assert len(overlap) == len(df) == 696
    assert max_odo_diff == 0.0
    assert max_inlet_diff == 0.0
    assert max_temp_diff < 1e-12

    # Chronological 417h train / 279h test split
    assert len(df) == ROYER_TRAIN_HOURS + ROYER_TEST_HOURS
    train_df = df.iloc[:ROYER_TRAIN_HOURS]
    test_df = df.iloc[ROYER_TRAIN_HOURS:]

    p05_train = float(train_df["oxygen_value"].quantile(0.05))
    p10_train = float(train_df["oxygen_value"].quantile(0.10))
    p05_full = float(df["oxygen_value"].quantile(0.05))
    p10_full = float(df["oxygen_value"].quantile(0.10))

    obs_series = df.set_index("time_utc")["oxygen_value"]
    train_series = train_df.set_index("time_utc")["oxygen_value"]
    test_series = test_df.set_index("time_utc")["oxygen_value"]

    diag: dict[str, Any] = {
        "total_hours": int(len(df)),
        "observed_hours": int(df["oxygen_observed"].sum()),
        "coverage_pct": float(100.0 * df["oxygen_observed"].sum() / len(df)),
        "start_utc": str(df["time_utc"].min()),
        "end_utc": str(df["time_utc"].max()),
        "raw_out_start_cest": str(raw_out["TIME"].iloc[0]),
        "raw_out_end_cest": str(raw_out["TIME"].iloc[-1]),
        "raw_out_start_utc": str(raw_out["ts_utc"].iloc[0]),
        "raw_out_end_utc": str(raw_out["ts_utc"].iloc[-1]),
        "raw_in_start_cest": str(raw_in["TIME"].iloc[0]),
        "raw_in_end_cest": str(raw_in["TIME"].iloc[-1]),
        "train_hours": ROYER_TRAIN_HOURS,
        "test_hours": ROYER_TEST_HOURS,
        "train_start_utc": str(train_df["time_utc"].iloc[0]),
        "train_end_utc": str(train_df["time_utc"].iloc[-1]),
        "test_start_utc": str(test_df["time_utc"].iloc[0]),
        "test_end_utc": str(test_df["time_utc"].iloc[-1]),
        "split_raw_out_cest": str(raw_out["TIME"].iloc[ROYER_TRAIN_HOURS]),
        "split_raw_out_utc": str(raw_out["ts_utc"].iloc[ROYER_TRAIN_HOURS]),
        "oxygen_min": float(df["oxygen_value"].min()),
        "oxygen_p01": float(df["oxygen_value"].quantile(0.01)),
        "oxygen_p05_full": p05_full,
        "oxygen_p10_full": p10_full,
        "oxygen_p05_train": p05_train,
        "oxygen_p10_train": p10_train,
        "oxygen_median": float(df["oxygen_value"].median()),
        "oxygen_mean": float(df["oxygen_value"].mean()),
        "oxygen_p95": float(df["oxygen_value"].quantile(0.95)),
        "oxygen_p99": float(df["oxygen_value"].quantile(0.99)),
        "oxygen_max": float(df["oxygen_value"].max()),
        "inlet_min": float(df["inlet_oxygen_value"].min()),
        "inlet_max": float(df["inlet_oxygen_value"].max()),
        "temp_min": float(df["temperature_c"].min()),
        "temp_max": float(df["temperature_c"].max()),
        "vaki_weight_min": float(df["vaki_weight_g"].min()),
        "vaki_weight_max": float(df["vaki_weight_g"].max()),
        "leo_biomass_min": float(df["leo_biomass_kg"].min()),
        "leo_biomass_max": float(df["leo_biomass_kg"].max()),
        "episodes_lt_7_full": count_episodes_below(obs_series, TROUT_LOW_OXYGEN_MG_L),
        "episodes_lt_7_train": count_episodes_below(train_series, TROUT_LOW_OXYGEN_MG_L),
        "episodes_lt_7_test": count_episodes_below(test_series, TROUT_LOW_OXYGEN_MG_L),
        "episodes_lt_p05_train_full": count_episodes_below(obs_series, p05_train),
        "episodes_lt_p05_train_train": count_episodes_below(train_series, p05_train),
        "episodes_lt_p05_train_test": count_episodes_below(test_series, p05_train),
        "episodes_lt_p10_train_full": count_episodes_below(obs_series, p10_train),
        "episodes_lt_p10_train_train": count_episodes_below(train_series, p10_train),
        "episodes_lt_p10_train_test": count_episodes_below(test_series, p10_train),
        "gaps": gap_statistics(df.set_index("time_utc")["oxygen_observed"]),
        "preore_overlap_rows": int(len(overlap)),
        "preore_max_odo_diff": max_odo_diff,
        "preore_max_inlet_diff": max_inlet_diff,
        "preore_max_temp_diff": max_temp_diff,
        "n_oxygen_step_gt_3_hours": int((oxy_diff > 3.0).sum()),
    }
    return df, diag


def plot_preore_coverage(df: pd.DataFrame, diag: dict[str, Any]) -> None:
    """Save coverage matrix and hourly dissolved oxygen overview for Preore."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    idx_df = df.set_index("time_utc")

    daily_streams = {
        "Exit dissolved oxygen": idx_df["oxygen_observed"].resample("1D").mean(),
        "Entrance dissolved oxygen": idx_df["inlet_oxygen_value"].notna().resample("1D").mean(),
        "Exit temperature": idx_df["temperature_c"].notna().resample("1D").mean(),
        "Exit nitrate": idx_df["nitrates_mg_l"].notna().resample("1D").mean(),
        "Exit depth sensor": idx_df["sensor_depth_m"].notna().resample("1D").mean(),
        "VAKI fish frame": (idx_df["vaki_n_fish"] > 0).resample("1D").mean(),
    }
    cov_mat = pd.DataFrame(daily_streams).T
    dates = cov_mat.columns
    x_nums = mdates.date2num(dates.to_pydatetime())

    fig = plt.figure(figsize=(12.5, 6.8))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 1.45], width_ratios=[50, 1.1], wspace=0.03, hspace=0.14
    )
    ax1 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    plt.setp(ax1.get_xticklabels(), visible=False)

    im = ax1.imshow(
        cov_mat.to_numpy(dtype=float),
        aspect="auto",
        interpolation="nearest",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        extent=(float(x_nums[0]), float(x_nums[-1]) + 1.0, len(cov_mat) - 0.5, -0.5),
    )
    ax1.set_yticks(range(len(cov_mat)))
    ax1.set_yticklabels(list(cov_mat.index), fontsize=9.5)
    ax1.set_title(
        "Preore trout farm (Zenodo 5907365): daily sensor coverage and hourly dissolved oxygen",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Fraction of hours observed", fontsize=9)

    ax2.plot(
        idx_df.index,
        idx_df["inlet_oxygen_value"],
        color="#4e79a7",
        linewidth=0.8,
        alpha=0.72,
        label="Entrance probe (inlet ODO)",
    )
    ax2.plot(
        idx_df.index,
        idx_df["oxygen_value"],
        color="#e15759",
        linewidth=0.9,
        alpha=0.92,
        label="Exit probe (primary target)",
    )
    ax2.axhline(
        TROUT_LOW_OXYGEN_MG_L,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label="7.0 mg/L trout reference",
    )
    for camp in diag["campaigns"]:
        c_s = pd.Timestamp(camp["start_utc"])
        c_e = pd.Timestamp(camp["end_utc"])
        ax2.axvspan(c_s, c_e, color="#f2f4f7", alpha=0.8, zorder=0)
        mid = c_s + (c_e - c_s) / 2
        ax2.text(
            mid,
            15.6,
            f"C{camp['campaign']} ({camp['observed_hours']} h)",
            ha="center",
            va="top",
            fontsize=8.5,
            color="#333333",
        )

    ax2.set_ylabel("Dissolved oxygen (mg/L)", fontsize=10)
    ax2.set_xlabel("Completed hour timestamp (UTC)", fontsize=10)
    ax2.set_ylim(4.6, 16.0)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower center", ncol=3, frameon=True, fontsize=8.8)

    ax2.set_xlim(x_nums[0], x_nums[-1] + 1.0)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y %b"))
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.savefig(FIG_PREORE_COVERAGE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_royer_series(df: pd.DataFrame, diag: dict[str, Any]) -> None:
    """Save hourly inlet and outlet oxygen plot with thresholds and 417h/279h split marker."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    split_ts = pd.Timestamp(diag["test_start_utc"])
    p05_train = diag["oxygen_p05_train"]
    p10_train = diag["oxygen_p10_train"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor("white")

    ax1.plot(
        df["time_utc"],
        df["inlet_oxygen_value"],
        color="#4e79a7",
        linewidth=1.1,
        alpha=0.82,
        label="Inlet probe (IN.csv)",
    )
    ax1.plot(
        df["time_utc"],
        df["oxygen_value"],
        color="#d94e4e",
        linewidth=1.25,
        label="Outlet probe (OUT.csv, target)",
    )
    ax1.axhline(
        TROUT_LOW_OXYGEN_MG_L,
        color="#222222",
        linestyle="--",
        linewidth=1.15,
        label="7.0 mg/L trout reference",
    )
    ax1.axhline(
        p05_train,
        color="#8e44ad",
        linestyle=":",
        linewidth=1.15,
        label=f"5th percentile train ({p05_train:.2f} mg/L)",
    )
    ax1.axhline(
        p10_train,
        color="#e67e22",
        linestyle="-.",
        linewidth=1.05,
        label=f"10th percentile train ({p10_train:.2f} mg/L)",
    )
    ax1.axvline(split_ts, color="#1f2937", linestyle="--", linewidth=1.4)
    ax1.axvspan(split_ts, df["time_utc"].max(), color="#eef2f6", alpha=0.75, zorder=0)

    ax1.text(
        split_ts - pd.Timedelta(hours=10),
        11.15,
        "Train (417 h)",
        ha="right",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#1f2937",
    )
    ax1.text(
        split_ts + pd.Timedelta(hours=10),
        11.15,
        "Test (279 h)",
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#1f2937",
    )
    ax1.set_title(
        "Royer and Pastres trout raceway (Zenodo 7309038): hourly oxygen, thresholds, and chronological split",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Dissolved oxygen (mg/L)", fontsize=10)
    ax1.set_ylim(5.6, 11.4)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", ncol=3, frameon=True, fontsize=8.5)

    ax2.plot(
        df["time_utc"],
        df["inlet_temperature_c"],
        color="#59a14f",
        linewidth=1.0,
        alpha=0.82,
        label="Inlet temperature (C)",
    )
    ax2.plot(
        df["time_utc"],
        df["temperature_c"],
        color="#f28e2b",
        linewidth=1.1,
        label="Outlet temperature (C)",
    )
    ax2.axvline(split_ts, color="#1f2937", linestyle="--", linewidth=1.4)
    ax2.axvspan(split_ts, df["time_utc"].max(), color="#eef2f6", alpha=0.75, zorder=0)
    ax2.set_ylabel("Temperature (C)", fontsize=10)
    ax2.set_xlabel("Completed hour timestamp (UTC)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        df["time_utc"],
        df["leo_biomass_kg"],
        color="#3b528b",
        linewidth=1.15,
        linestyle="--",
        alpha=0.85,
        label="LEO biomass (kg)",
    )
    ax2_r.set_ylabel("Biomass (kg)", fontsize=10, color="#3b528b")
    ax2_r.tick_params(axis="y", colors="#3b528b")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2, labels1 + labels2, loc="upper left", ncol=3, frameon=True, fontsize=8.5
    )

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(FIG_ROYER_SERIES, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_audit_report(pre_diag: dict[str, Any], roy_diag: dict[str, Any]) -> None:
    """Write reports/trout_audit.md with zero em dashes, en dashes, or prose hyphens."""
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    pre_meta = json.loads(PREORE_META_PATH.read_text(encoding="utf-8"))
    roy_meta = json.loads(ROYER_META_PATH.read_text(encoding="utf-8"))

    pre_file_info = pre_meta["files"][0]
    roy_file_info = roy_meta["files"][0]

    camp_rows = "\n".join(
        f"| Campaign {c['campaign']} | `{c['start_utc']}` | `{c['end_utc']}` | {c['observed_hours']} | {c['raw_samples']} | {c['samples_per_hour']} | {c['min_mg_l']:.2f} | {c['median_mg_l']:.2f} | {c['max_mg_l']:.2f} |"
        for c in pre_diag["campaigns"]
    )
    gap_rows = "\n".join(
        f"| `{g['start_utc']}` | `{g['end_utc']}` | {g['hours']} |"
        for g in pre_diag["gaps"]["gaps_top5"]
    )

    report = f"""# Freshwater Trout Dataset Audit Report

## Provenance and Archive Verification

Two open access freshwater rainbow trout archives from the EU H2020 GAIN project (grant 773330) were acquired from Zenodo, checksum verified, safely extracted, and inventoried into `data/trout_manifest.csv` ({len(manifest_rows)} rows: 2 archives plus 27 extracted files). Both archives carry license `cc-by-4.0` with attribution required.

| Dataset | Zenodo DOI | Archive | Bytes | MD5 Verified | Extracted Files |
| --- | --- | --- | ---: | --- | ---: |
| Preore trout farm (Italy) | `10.5281/zenodo.5907365` | `preore_open_data_archive.zip` | {pre_file_info["size"]} | `{pre_file_info["checksum"]}` | 25 |
| Royer and Pastres raceway | `10.5281/zenodo.7309038` | `royer_pastres.zip` | {roy_file_info["size"]} | `{roy_file_info["checksum"]}` | 2 |

Raw downloads remain immutable under `data/raw/preore/` and `data/raw/royer/`. No sonar or hydroacoustic data exists in either archive, so all sonar columns remain `NaN` with `n_sonar_samples = 0`. No BoostCompTrack vision data is paired with these sensor logs.

## Critical Cross Dataset Overlap Finding

Royer and Pastres (`IN.csv` and `OUT.csv`, 696 hourly rows each) contains naive timestamps formatted as `YYYY-MM-DD HH:MM:SS` with `:00:18` seconds on `IN.csv` and `:00:00` seconds on `OUT.csv`. Comparing against Preore UTC timestamps proves an exact match at an offset of minus 2 hours (`Europe/Rome` summer time, CEST, UTC+2):

1. Matched rows between Royer and Preore: {roy_diag["preore_overlap_rows"]} of 696 (100 percent).
2. Maximum absolute dissolved oxygen difference: {roy_diag["preore_max_odo_diff"]:.1f} mg/L on outlet (`OUT.csv` vs `PREORE_FEM_EXIT-ODO.csv`) and {roy_diag["preore_max_inlet_diff"]:.1f} mg/L on inlet (`IN.csv` vs `PREORE_FEM_ENTRANCE-ODO.csv`).
3. Maximum absolute temperature difference: {roy_diag["preore_max_temp_diff"]:.2e} C on outlet.

Therefore, Royer and Pastres is a **strict 696 hour subset of Preore Campaign 1** augmented with daily biomass (`LEO_BIOMASS_kg`) and mean fish weight (`VAKI_WEIGHT_g`). Models evaluated across both files must **never** treat Royer as an independent out of sample site relative to Preore Campaign 1.

## Preore Archive Inventory and Modeled File Exclusion

The 25 CSV files extracted from Zenodo 5907365 fall into four groups:

1. Real entrance water quality sensors (`PREORE_FEM_ENTRANCE-*.csv`, 9 files, 6,141 rows each, exact shared timestamps): `ODO [mg/L]`, `Temp [C]`, `Sal [psu]`, `Cond [uS/cm]`, `Depth [m]`, `NH3 [mg/L]`, `NH4+ [mg/L]`, `NO3 -N [mg/L]`, and `pH`.
2. Real exit water quality sensors (`PREORE_FEM_EXIT-*.csv`, 9 files, 6,577 rows each except `Depth [m]` with 3,698 rows ending `2020-07-30 10:20:21+00:00`): same nine variables.
3. Real VAKI optical fish frame detections (`PREORE_VAKI-CF.csv`, `PREORE_VAKI-Length.csv`, `PREORE_VAKI-Weight.csv`, 223,051 individual fish events from `2019-07-03 12:39:40+00:00` to `2020-11-05 14:48:50+00:00`; plus `PREORE_VAKI-Weight_dailymean.csv`, 245 daily rows).
4. Modeled numerical outputs (`UNIVE_MOD1.DISSOLVED_OXYGEN_CON.concentration.4::59.csv`, 2,986 rows; `fish_consumption.5::60.csv`, 2,766 rows; `UNIVE_MOD1.FISH_WEIGHT.unive_trout.3::56.csv`, 4,547 rows). These modeled files are **strictly excluded** from observed oxygen targets and covariates. For reference only, the modeled oxygen concentration agrees with observed exit hourly oxygen across {pre_diag["unive_mod1_overlap_hours"]} overlapping hours at Pearson `r = {pre_diag["unive_mod1_corr"]:.4f}` and MAE `{pre_diag["unive_mod1_mae_mg_l"]:.4f}` mg/L.

Minor character encoding mojibake exists in raw Preore header unit strings (`ÂµS/cm`, `Â°C`), representing microsiemens per centimeter and degrees Celsius.

## Target Probe Selection and Canonical Hourly Alignment

Target probes are frozen before any modeling:

| Dataset | `site_id` | `cage_id` | `probe_id` | `oxygen_unit` | Selection Rationale |
| --- | --- | --- | --- | --- | --- |
| Preore | `PREORE` | `raceway_fem` | `preore_fem_exit_odo` | `mg/L` | Higher coverage than entrance (6,577 vs 6,141 raw rows; 3,275 vs 3,129 observed hours) and directly measures raceway outflow oxygen after fish respiration |
| Royer | `ROYER` | `raceway_out` | `royer_out_odo` | `mg/L` | Measured outlet probe (`OUT.csv`); inlet probe (`IN.csv`) retained as covariate `inlet_oxygen_value` |

Dynamic probe depth readings vary continuously with water level (`PREORE_FEM_EXIT-Depth` ranges from `-0.044` to `0.750` m; `PREORE_FEM_ENTRANCE-Depth` ranges from `-0.681` to `-0.032` m indicating negative pressure offset drift), and Royer provides no sensor depth. Therefore canonical `probe_depth_m` is set to `NaN` while measured dynamic depths are retained as `sensor_depth_m` and `inlet_sensor_depth_m` in `data/preore.parquet`.

### Completed Hour Binning and Timezone Rules

1. Preore raw timestamps carry explicit `+00:00` UTC offsets. Campaign 1 and Campaign 2 record simultaneous hourly ticks at `HH:00:00` (exit) and `HH:00:18` (entrance). Campaign 3 records every 20 minutes (exit at `:00:21`, `:20:21`, `:40:21`; entrance at `:05:04`, `:25:04`, `:45:04`).
2. Royer raw timestamps are naive local time in `Europe/Rome` (CEST, UTC+2 during July 2019, zero DST transitions inside the window). Localizing to `Europe/Rome` and converting to UTC matches Preore exactly.
3. All raw samples falling in `[t minus 1 h, t)` are aggregated to the completed hour ending at `time_utc = t` (`floor('h') + 1 h`), with `available_at_utc = time_utc` and `oxygen_available_at_utc = time_utc` when observed. This guarantees zero forward looking timestamp leakage across both 1 hour and 20 minute sampling regimes and keeps simultaneous entrance and exit readings paired in the exact same hour.
4. Missing oxygen hours remain `NaN` with `oxygen_observed = False` and `n_oxygen_samples = 0`. Zero interpolation, reconstruction, or synthetic filling is applied (`oxygen_reconstructed = False`, `is_synthetic = False` everywhere).

## Preore Coverage, Campaigns, Gaps, and Oxygen Statistics

![Preore daily coverage and hourly dissolved oxygen](figures/preore_coverage.png)

| Metric | Value |
| --- | ---: |
| Canonical table (`data/preore.parquet`) span (`time_utc`) | `{pre_diag["start_utc"]}` to `{pre_diag["end_utc"]}` |
| Raw exit sensor span | `{pre_diag["raw_exit_start_utc"]}` to `{pre_diag["raw_exit_end_utc"]}` |
| Total regular hourly rows | {pre_diag["total_hours"]} |
| Observed exit oxygen hours | {pre_diag["observed_hours"]} ({pre_diag["coverage_pct"]:.2f} percent) |
| Missing exit oxygen hours | {pre_diag["gaps"]["n_missing_hours"]} across {pre_diag["gaps"]["n_gaps"]} gap(s) |
| Longest contiguous gap | {pre_diag["gaps"]["longest_gap_h"]} hours |
| Observed inlet oxygen hours | {pre_diag["inlet_observed_hours"]} |
| Observed exit depth sensor hours | {pre_diag["exit_depth_observed_hours"]} |
| Observed VAKI fish frame hours | {pre_diag["vaki_observed_hours"]} ({pre_diag["raw_vaki_detections"]} fish detections) |
| Oxygen min / 1st / median / mean / 99th / max (mg/L) | {pre_diag["oxygen_min"]:.2f} / {pre_diag["oxygen_p01"]:.2f} / {pre_diag["oxygen_median"]:.2f} / {pre_diag["oxygen_mean"]:.2f} / {pre_diag["oxygen_p99"]:.2f} / {pre_diag["oxygen_max"]:.2f} |
| Exit temperature range (C) | {pre_diag["exit_temp_min"]:.2f} to {pre_diag["exit_temp_max"]:.2f} |
| Exit salinity range (psu, freshwater) | {pre_diag["exit_sal_min"]:.2f} to {pre_diag["exit_sal_max"]:.2f} |

### Preore Monitoring Campaigns

| Campaign | Start (UTC) | End (UTC) | Observed Hours | Raw Samples | Samples per Hour | Min (mg/L) | Median (mg/L) | Max (mg/L) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
{camp_rows}

### Preore Contiguous Gaps

| Gap Start (UTC) | Gap End (UTC) | Duration (hours) |
| --- | --- | ---: |
{gap_rows}

### Preore Low Oxygen Episode Counts

Threshold sensitivity is computed on observed hourly exit dissolved oxygen, using both the 7.0 mg/L trout welfare reference and the 5th and 10th percentiles of the first 60 percent chronological observed hours ({pre_diag["dev60_hours"]} hours ending before `{pre_diag["dev60_split_utc"]}`). Missing hours break contiguous episodes.

| Threshold Definition | Threshold (mg/L) | Hours Below | Contiguous Episodes | Longest Episode (h) |
| --- | ---: | ---: | ---: | ---: |
| Trout reference | {pre_diag["episodes_lt_7_full"]["threshold_mg_l"]:.2f} | {pre_diag["episodes_lt_7_full"]["n_hours"]} | {pre_diag["episodes_lt_7_full"]["n_episodes"]} | {pre_diag["episodes_lt_7_full"]["max_episode_h"]} |
| 5th percentile of dev 60 percent | {pre_diag["episodes_lt_p05_dev_full"]["threshold_mg_l"]:.2f} | {pre_diag["episodes_lt_p05_dev_full"]["n_hours"]} | {pre_diag["episodes_lt_p05_dev_full"]["n_episodes"]} | {pre_diag["episodes_lt_p05_dev_full"]["max_episode_h"]} |
| 10th percentile of dev 60 percent | {pre_diag["episodes_lt_p10_dev_full"]["threshold_mg_l"]:.2f} | {pre_diag["episodes_lt_p10_dev_full"]["n_hours"]} | {pre_diag["episodes_lt_p10_dev_full"]["n_episodes"]} | {pre_diag["episodes_lt_p10_dev_full"]["max_episode_h"]} |
| 5th percentile full observed | {pre_diag["episodes_lt_p05_full"]["threshold_mg_l"]:.2f} | {pre_diag["episodes_lt_p05_full"]["n_hours"]} | {pre_diag["episodes_lt_p05_full"]["n_episodes"]} | {pre_diag["episodes_lt_p05_full"]["max_episode_h"]} |
| 10th percentile full observed | {pre_diag["episodes_lt_p10_full"]["threshold_mg_l"]:.2f} | {pre_diag["episodes_lt_p10_full"]["n_hours"]} | {pre_diag["episodes_lt_p10_full"]["n_episodes"]} | {pre_diag["episodes_lt_p10_full"]["max_episode_h"]} |

## Royer and Pastres Coverage, Split, and Oxygen Statistics

![Royer and Pastres hourly inlet and outlet dissolved oxygen series](figures/royer_series.png)

| Metric | Value |
| --- | ---: |
| Canonical table (`data/royer.parquet`) span (`time_utc`) | `{roy_diag["start_utc"]}` to `{roy_diag["end_utc"]}` |
| Raw `OUT.csv` span (CEST, UTC+2) | `{roy_diag["raw_out_start_cest"]}` to `{roy_diag["raw_out_end_cest"]}` |
| Raw `OUT.csv` span (UTC) | `{roy_diag["raw_out_start_utc"]}` to `{roy_diag["raw_out_end_utc"]}` |
| Total regular hourly rows | {roy_diag["total_hours"]} |
| Observed outlet oxygen hours | {roy_diag["observed_hours"]} ({roy_diag["coverage_pct"]:.2f} percent) |
| Missing hours / longest gap | {roy_diag["gaps"]["n_missing_hours"]} / {roy_diag["gaps"]["longest_gap_h"]} hours |
| Outlet oxygen min / 1st / median / mean / 99th / max (mg/L) | {roy_diag["oxygen_min"]:.2f} / {roy_diag["oxygen_p01"]:.2f} / {roy_diag["oxygen_median"]:.2f} / {roy_diag["oxygen_mean"]:.2f} / {roy_diag["oxygen_p99"]:.2f} / {roy_diag["oxygen_max"]:.2f} |
| Inlet oxygen range (mg/L) | {roy_diag["inlet_min"]:.2f} to {roy_diag["inlet_max"]:.2f} |
| Outlet temperature range (C) | {roy_diag["temp_min"]:.2f} to {roy_diag["temp_max"]:.2f} |
| `VAKI_WEIGHT_g` range (g) | {roy_diag["vaki_weight_min"]:.2f} to {roy_diag["vaki_weight_max"]:.2f} |
| `LEO_BIOMASS_kg` range (kg) | {roy_diag["leo_biomass_min"]:.0f} to {roy_diag["leo_biomass_max"]:.0f} |

### Chronological 417 h Train / 279 h Test Split

| Split | Hours | Completed Hour Start (`time_utc`) | Completed Hour End (`time_utc`) |
| --- | ---: | --- | --- |
| Train | {roy_diag["train_hours"]} | `{roy_diag["train_start_utc"]}` | `{roy_diag["train_end_utc"]}` |
| Test | {roy_diag["test_hours"]} | `{roy_diag["test_start_utc"]}` | `{roy_diag["test_end_utc"]}` |

At the raw timestamp level, the test split begins at `{roy_diag["split_raw_out_cest"]}` CEST (`{roy_diag["split_raw_out_utc"]}` UTC).

### Royer Low Oxygen Episode Counts

Thresholds are computed strictly on the 417 hour train split (`5th percentile = {roy_diag["oxygen_p05_train"]:.2f}` mg/L; `10th percentile = {roy_diag["oxygen_p10_train"]:.2f}` mg/L) alongside the 7.0 mg/L trout reference.

| Threshold Definition | Threshold (mg/L) | Full (696 h): Hours / Episodes | Train (417 h): Hours / Episodes | Test (279 h): Hours / Episodes |
| --- | ---: | ---: | ---: | ---: |
| Trout reference | 7.00 | {roy_diag["episodes_lt_7_full"]["n_hours"]} / {roy_diag["episodes_lt_7_full"]["n_episodes"]} | {roy_diag["episodes_lt_7_train"]["n_hours"]} / {roy_diag["episodes_lt_7_train"]["n_episodes"]} | {roy_diag["episodes_lt_7_test"]["n_hours"]} / {roy_diag["episodes_lt_7_test"]["n_episodes"]} |
| 5th percentile train | {roy_diag["oxygen_p05_train"]:.2f} | {roy_diag["episodes_lt_p05_train_full"]["n_hours"]} / {roy_diag["episodes_lt_p05_train_full"]["n_episodes"]} | {roy_diag["episodes_lt_p05_train_train"]["n_hours"]} / {roy_diag["episodes_lt_p05_train_train"]["n_episodes"]} | {roy_diag["episodes_lt_p05_train_test"]["n_hours"]} / {roy_diag["episodes_lt_p05_train_test"]["n_episodes"]} |
| 10th percentile train | {roy_diag["oxygen_p10_train"]:.2f} | {roy_diag["episodes_lt_p10_train_full"]["n_hours"]} / {roy_diag["episodes_lt_p10_train_full"]["n_episodes"]} | {roy_diag["episodes_lt_p10_train_train"]["n_hours"]} / {roy_diag["episodes_lt_p10_train_train"]["n_episodes"]} | {roy_diag["episodes_lt_p10_train_test"]["n_hours"]} / {roy_diag["episodes_lt_p10_train_test"]["n_episodes"]} |

## Data Quality Caveats and Anomalies

1. **Severe exit nitrate probe drift in Preore Campaign 3**: While `PREORE_FEM_ENTRANCE-NO3` remains stable between 0.90 and 4.59 mg/L across 2020 July to September, `PREORE_FEM_EXIT-NO3` drifts sharply upward to medians of 35.98, 200.52, and 173.83 mg/L with extreme spikes up to {pre_diag["exit_no3_max"]:.2f} mg/L ({pre_diag["n_exit_no3_drift_hours"]} hours flagged `exit_no3_drift_gt_20`). Downstream models should inspect or exclude exit nitrate in Campaign 3 rather than trusting raw levels blindly.
2. **Short entrance nutrient spikes in November 2019**: `PREORE_FEM_ENTRANCE-NO3` reaches 391.68 mg/L ({pre_diag["n_inlet_no3_spike_hours"]} hours flagged `inlet_no3_spike_gt_20`) and `PREORE_FEM_ENTRANCE-NH4+` reaches 40.65 mg/L ({pre_diag["n_inlet_nh4_spike_hours"]} hours flagged `inlet_nh4_spike_gt_5`), consistent with brief calibration or servicing transients.
3. **Abrupt single hour oxygen dips**: Both Preore ({pre_diag["n_oxygen_step_gt_3_hours"]} hours flagged `oxygen_step_gt_3`) and Royer ({roy_diag["n_oxygen_step_gt_3_hours"]} hours flagged `oxygen_step_gt_3`) contain sharp 1 hour drops exceeding 3.0 mg/L that rebound within the next hour (for example `2019-11-15 08:00` UTC at 5.26 mg/L returning to 9.26 mg/L, and `2019-07-20 09:00` UTC at 6.16 mg/L returning to 9.65 mg/L). All raw measured dips are preserved unaltered because they may reflect real feeding, crowding, or aeration interruptions.
4. **Exit depth sensor stops early**: `PREORE_FEM_EXIT-Depth.csv` ends at `2020-07-30 10:20:21+00:00`, coinciding with a 3.27 mg/L jump in exit oxygen between `10:40:21` and `11:00:21` UTC, suggesting probe handling or maintenance.
5. **Very few severe hypoxia events below 7.0 mg/L**: Across all 3,275 observed hours in Preore only {pre_diag["episodes_lt_7_full"]["n_hours"]} hours fall below 7.0 mg/L (none below 5.0 mg/L), and in Royer only {roy_diag["episodes_lt_7_full"]["n_hours"]} hours fall below 7.0 mg/L (all inside the 279 hour test split). Relative percentile thresholds provide denser evaluation support, while 7.0 mg/L remains scarce and high variance.
6. **Non overlapping campaigns and cross dataset identity**: Preore spans three discontinuous seasonal blocks separated by gaps of 2,471 hours and 4,707 hours, so rolling window models must respect campaign boundaries rather than spanning multi month gaps. Royer is an exact subset of Preore Campaign 1 and must not be counted as an independent second farm.
7. **Salinity and freshwater context**: Preore salinity ranges from 0.00 to 0.16 psu (freshwater), and Royer provides no salinity column. Oxygen values in both archives are concentration (`mg/L`), distinct from GIFAS percent saturation (`pct_sat`).
"""
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report, encoding="utf-8")


def main() -> int:
    print("Building Preore canonical dataset ...")
    preore_df, preore_diag = build_preore()
    preore_df.to_parquet(PREORE_OUT, index=False)
    print(
        f"Saved {PREORE_OUT.relative_to(REPO_ROOT)} ({len(preore_df)} rows, {preore_df.shape[1]} cols)"
    )

    print("Building Royer canonical dataset ...")
    royer_df, royer_diag = build_royer(preore_df)
    royer_df.to_parquet(ROYER_OUT, index=False)
    print(
        f"Saved {ROYER_OUT.relative_to(REPO_ROOT)} ({len(royer_df)} rows, {royer_df.shape[1]} cols)"
    )

    print("Generating figures ...")
    plot_preore_coverage(preore_df, preore_diag)
    plot_royer_series(royer_df, royer_diag)
    print(
        f"Saved {FIG_PREORE_COVERAGE.relative_to(REPO_ROOT)} and {FIG_ROYER_SERIES.relative_to(REPO_ROOT)}"
    )

    print("Writing audit report ...")
    write_audit_report(preore_diag, royer_diag)
    print(f"Saved {REPORT_OUT.relative_to(REPO_ROOT)}")

    summary = {"preore": preore_diag, "royer": royer_diag}
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
