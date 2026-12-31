"""Acquire, align, validate, and plot high frequency Track 1 DO datasets.

Datasets:
1. Preore Campaign 3 raw 20 minute trout raceway data (existing Zenodo 5907365 raw CSVs).
2. Oman low cost IoT 5 minute Nile tilapia DO data (GitHub AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset,
   DOI 10.3390/s26134242, CC BY 4.0).

Outputs (strictly inside owned paths):
  data/highfreq_manifest.csv
  data/preore_20min.parquet
  data/iot_5min.parquet
  reports/figures/preore_20min_series.png
  reports/figures/iot_5min_series.png
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from datetime import UTC, datetime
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

PREORE_RAW_DIR = REPO_ROOT / "data" / "raw" / "preore" / "extracted"
IOT_RAW_DIR = REPO_ROOT / "data" / "raw" / "iot_tilapia"
MANIFEST_PATH = REPO_ROOT / "data" / "highfreq_manifest.csv"
PREORE_OUT_PATH = REPO_ROOT / "data" / "preore_20min.parquet"
IOT_OUT_PATH = REPO_ROOT / "data" / "iot_5min.parquet"
FIG_DIR = REPO_ROOT / "reports" / "figures"

IOT_REPO = "AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset"
IOT_COMMIT_SHA = "d95207b6f129c3de1f426ec90eed5a38f46832b8"
IOT_DOI = "10.3390/s26134242"
IOT_LICENSE = "cc-by-4.0"
IOT_RETRIEVED_UTC_DEFAULT = "2026-12-31T09:43:14Z"

IOT_FILES: tuple[tuple[str, str, str], ...] = (
    (
        "data/processed/aggregated_data.csv",
        "data",
        "5 minute aggregated IoT sensor table from Oman tilapia study",
    ),
    (
        "data/validation/validation_log_new.csv",
        "data",
        "Live deployment forecast validation log with actual DO values",
    ),
    (
        "data/events/event_logs_new.csv",
        "data",
        "Manual operational event log (feeding, water change, maintenance)",
    ),
    (
        "docs/data_dictionary.md",
        "documentation",
        "Dataset schema, calibration formulas, and timezone note (GMT+4)",
    ),
    (
        "LICENSE",
        "documentation",
        "CC BY 4.0 license text for Oman tilapia IoT dataset",
    ),
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "file_name",
    "local_path",
    "source_name",
    "source_url",
    "doi",
    "version",
    "retrieved_utc",
    "license",
    "size_bytes",
    "md5",
    "sha256",
    "kind",
    "restrictions",
    "notes",
)


def _hashes(path: Path) -> tuple[int, str, str]:
    md5_h = hashlib.md5()
    sha256_h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            size += len(chunk)
            md5_h.update(chunk)
            sha256_h.update(chunk)
    return size, md5_h.hexdigest(), sha256_h.hexdigest()


def ensure_iot_downloads_and_manifest(refresh: bool = False) -> tuple[str, list[dict[str, Any]]]:
    retrieved_utc = (
        datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if refresh else IOT_RETRIEVED_UTC_DEFAULT
    )
    rows: list[dict[str, Any]] = []
    for rel_path, kind, notes in IOT_FILES:
        local_path = IOT_RAW_DIR / rel_path
        url = f"https://raw.githubusercontent.com/{IOT_REPO}/{IOT_COMMIT_SHA}/{rel_path}"
        if refresh or not local_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, local_path)
            retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        size_bytes, md5_hex, sha256_hex = _hashes(local_path)
        rows.append(
            {
                "file_name": local_path.name,
                "local_path": str(local_path.relative_to(REPO_ROOT)),
                "source_name": f"Oman IoT tilapia DO dataset ({rel_path})",
                "source_url": url,
                "doi": IOT_DOI,
                "version": IOT_COMMIT_SHA,
                "retrieved_utc": retrieved_utc,
                "license": IOT_LICENSE,
                "size_bytes": size_bytes,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": kind,
                "restrictions": "open access, cc-by-4.0 license, attribution required",
                "notes": notes,
            }
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return retrieved_utc, rows


def _read_preore_c3_series(filename: str, value_name: str, bin_freq: str = "20min") -> pd.DataFrame:
    df = pd.read_csv(PREORE_RAW_DIR / filename)
    ts = pd.to_datetime(df["observed_timestamp"], utc=True)
    val = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    sub = pd.DataFrame({"raw_ts": ts, "val": val})
    sub = sub[sub["raw_ts"] >= pd.Timestamp("2020-07-01T00:00:00Z")].copy()
    sub["time_utc"] = sub["raw_ts"].dt.floor(bin_freq) + pd.Timedelta(bin_freq)
    grouped = (
        sub.groupby("time_utc", as_index=False)
        .agg(
            **{
                value_name: ("val", "mean"),
                f"n_{value_name}": ("val", lambda s: int(s.notna().sum())),
            }
        )
        .sort_values("time_utc")
        .reset_index(drop=True)
    )
    return grouped


def _count_episodes(mask: pd.Series) -> dict[str, Any]:
    flags = mask.fillna(False).astype(bool).to_numpy()
    total = int(flags.sum())
    episodes = 0
    longest = 0
    cur = 0
    for v in flags:
        if v:
            cur += 1
            if cur == 1:
                episodes += 1
            if cur > longest:
                longest = cur
        else:
            cur = 0
    return {"steps_below": total, "episodes": episodes, "longest_steps": longest}


def _chronological_splits(time_utc: pd.Series, observed: pd.Series) -> dict[str, Any]:
    obs_times = time_utc[observed.astype(bool)].sort_values().reset_index(drop=True)
    n = len(obs_times)
    dev_end_idx = int(round(0.60 * n)) - 1
    val_end_idx = int(round(0.80 * n)) - 1
    dev_times = obs_times.iloc[: dev_end_idx + 1]
    val_times = obs_times.iloc[dev_end_idx + 1 : val_end_idx + 1]
    test_times = obs_times.iloc[val_end_idx + 1 :]
    return {
        "n_obs": int(n),
        "dev": {
            "n": int(len(dev_times)),
            "start_utc": dev_times.iloc[0].isoformat(),
            "end_utc": dev_times.iloc[-1].isoformat(),
        },
        "val": {
            "n": int(len(val_times)),
            "start_utc": val_times.iloc[0].isoformat(),
            "end_utc": val_times.iloc[-1].isoformat(),
        },
        "test": {
            "n": int(len(test_times)),
            "start_utc": test_times.iloc[0].isoformat(),
            "end_utc": test_times.iloc[-1].isoformat(),
        },
    }


def _robust_noise_stats(values: pd.Series, step_minutes: int) -> dict[str, float]:
    y = values.dropna().astype(float)
    d = y.diff().dropna()
    mad_d = float((d - d.median()).abs().median() * 1.4826)
    steps_per_hour = int(round(60 / step_minutes))
    return {
        "min": float(y.min()),
        "p01": float(y.quantile(0.01)),
        "p05": float(y.quantile(0.05)),
        "p10": float(y.quantile(0.10)),
        "median": float(y.median()),
        "mean": float(y.mean()),
        "std": float(y.std()),
        "p99": float(y.quantile(0.99)),
        "max": float(y.max()),
        "diff_mean": float(d.mean()),
        "diff_std": float(d.std()),
        "diff_mad_sigma": mad_d,
        "diff_mean_abs": float(d.abs().mean()),
        "diff_min": float(d.min()),
        "diff_max": float(d.max()),
        "ac1": float(y.autocorr(1)),
        "ac_1h": float(y.autocorr(steps_per_hour)),
        "ac_6h": float(y.autocorr(steps_per_hour * 6))
        if len(y) > steps_per_hour * 6
        else float("nan"),
    }


def build_preore_20min() -> tuple[pd.DataFrame, dict[str, Any]]:
    ex_odo = _read_preore_c3_series("PREORE_FEM_EXIT-ODO.csv", "oxygen_value")
    ex_temp = _read_preore_c3_series("PREORE_FEM_EXIT-Temp.csv", "temperature_c")
    ex_sal = _read_preore_c3_series("PREORE_FEM_EXIT-Sal.csv", "salinity")
    ex_ph = _read_preore_c3_series("PREORE_FEM_EXIT-pH.csv", "ph")
    ex_nh4 = _read_preore_c3_series("PREORE_FEM_EXIT-NH4+.csv", "nh4_mg_l")
    ex_depth = _read_preore_c3_series("PREORE_FEM_EXIT-Depth.csv", "sensor_depth_m")

    en_odo = _read_preore_c3_series("PREORE_FEM_ENTRANCE-ODO.csv", "inlet_oxygen_value")
    en_temp = _read_preore_c3_series("PREORE_FEM_ENTRANCE-Temp.csv", "inlet_temperature_c")
    en_ph = _read_preore_c3_series("PREORE_FEM_ENTRANCE-pH.csv", "inlet_ph")
    en_nh4 = _read_preore_c3_series("PREORE_FEM_ENTRANCE-NH4+.csv", "inlet_nh4_mg_l")

    # Inspect raw NO3 solely to document drift exclusion.
    no3_raw = pd.read_csv(PREORE_RAW_DIR / "PREORE_FEM_EXIT-NO3.csv")
    no3_ts = pd.to_datetime(no3_raw["observed_timestamp"], utc=True)
    no3_c3 = pd.to_numeric(
        no3_raw.loc[no3_ts >= "2020-07-01T00:00:00Z"].iloc[:, 1], errors="coerce"
    )

    # Build strict regular 20 minute UTC grid covering Campaign 3 exit window.
    grid = pd.date_range(
        start=ex_odo["time_utc"].min(),
        end=ex_odo["time_utc"].max(),
        freq="20min",
        tz="UTC",
    )
    df = pd.DataFrame({"time_utc": grid})
    for part in (ex_odo, ex_temp, ex_sal, ex_ph, ex_nh4, ex_depth, en_odo, en_temp, en_ph, en_nh4):
        df = df.merge(part, on="time_utc", how="left")

    obs_mask = df["oxygen_value"].notna() & (df["n_oxygen_value"].fillna(0) > 0)
    n_samples = df["n_oxygen_value"].fillna(0).astype(np.int64)

    flags: list[str] = []
    for i in range(len(df)):
        f: list[str] = []
        if not bool(obs_mask.iloc[i]):
            f.append("missing_oxygen")
        if pd.isna(df["inlet_oxygen_value"].iloc[i]):
            f.append("missing_inlet")
        if pd.isna(df["sensor_depth_m"].iloc[i]):
            f.append("missing_depth_sensor")
        flags.append(";".join(f) if f else "ok")

    out = pd.DataFrame(
        {
            "site_id": "PREORE_20M",
            "cage_id": "raceway_fem",
            "probe_id": "preore_fem_exit_odo_20m",
            "probe_depth_m": np.nan,
            "time_utc": df["time_utc"],
            "available_at_utc": df["time_utc"],
            "oxygen_value": df["oxygen_value"],
            "oxygen_unit": "mg/L",
            "oxygen_observed": obs_mask,
            "temperature_c": df["temperature_c"],
            "salinity": df["salinity"],
            "school_depth_m": np.nan,
            "depth_spread_m": np.nan,
            "upper_share": np.nan,
            "sonar_coverage": np.nan,
            "quality_flags": flags,
            "n_oxygen_samples": n_samples,
            "n_sonar_samples": 0,
            "oxygen_available_at_utc": df["time_utc"].where(obs_mask, pd.NaT),
            "sonar_available_at_utc": pd.Series(
                pd.NaT, index=df.index, dtype="datetime64[ns, UTC]"
            ),
            "oxygen_reconstructed": False,
            "is_synthetic": False,
            "inlet_oxygen_value": df["inlet_oxygen_value"],
            "inlet_temperature_c": df["inlet_temperature_c"],
            "ph": df["ph"],
            "nh4_mg_l": df["nh4_mg_l"],
            "inlet_ph": df["inlet_ph"],
            "inlet_nh4_mg_l": df["inlet_nh4_mg_l"],
            "sensor_depth_m": df["sensor_depth_m"],
        }
    )
    out = coerce_paired_dtypes(out)
    validate_paired_dataframe(out, allow_synthetic=False, require_monotonic_time=True)

    # Check exact regular grid
    diffs = out["time_utc"].diff().dropna()
    assert (diffs == pd.Timedelta(minutes=20)).all(), "Preore 20m grid is not strictly regular."
    assert set(out["oxygen_unit"].unique()) == {"mg/L"}
    assert not out["is_synthetic"].any()
    assert not out["oxygen_reconstructed"].any()

    out.to_parquet(PREORE_OUT_PATH, index=False)

    # Compute audit statistics
    splits = _chronological_splits(out["time_utc"], out["oxygen_observed"])
    y = out["oxygen_value"]
    d = y.diff()
    dev_end = pd.Timestamp(splits["dev"]["end_utc"])
    val_end = pd.Timestamp(splits["val"]["end_utc"])
    dev_y = out.loc[(out["time_utc"] <= dev_end) & out["oxygen_observed"], "oxygen_value"]
    devval_y = out.loc[(out["time_utc"] <= val_end) & out["oxygen_observed"], "oxygen_value"]
    p10_dev = float(dev_y.quantile(0.10))
    p10_devval = float(devval_y.quantile(0.10))
    p05_dev = float(dev_y.quantile(0.05))

    # Rapid drop buildup inspection (20m step drops > 1.5 mg/L)
    shock_idx = d[d < -1.5].index.tolist()
    shock_events: list[dict[str, Any]] = []
    for i in shock_idx:
        prev_3 = [round(float(y.iloc[j]), 2) if j >= 0 else None for j in (i - 3, i - 2, i - 1, i)]
        pre_drop_1 = round(float(y.iloc[i - 1] - y.iloc[i - 2]), 2) if i >= 2 else None
        pre_drop_2 = round(float(y.iloc[i - 1] - y.iloc[i - 3]), 2) if i >= 3 else None
        pre_drop_3 = round(float(y.iloc[i - 1] - y.iloc[i - 4]), 2) if i >= 4 else None
        inlet_v = (
            None
            if pd.isna(out["inlet_oxygen_value"].iloc[i])
            else round(float(out["inlet_oxygen_value"].iloc[i]), 2)
        )
        inlet_prev = (
            None
            if (i == 0 or pd.isna(out["inlet_oxygen_value"].iloc[i - 1]))
            else round(float(out["inlet_oxygen_value"].iloc[i - 1]), 2)
        )
        shock_events.append(
            {
                "time_utc": out["time_utc"].iloc[i].isoformat(),
                "do_prev": round(float(y.iloc[i - 1]), 2),
                "do_curr": round(float(y.iloc[i]), 2),
                "drop_20m": round(float(d.iloc[i]), 2),
                "pre_20m_delta": pre_drop_1,
                "pre_40m_delta": pre_drop_2,
                "pre_60m_delta": pre_drop_3,
                "inlet_prev": inlet_prev,
                "inlet_curr": inlet_v,
                "seq_t3_to_t0": prev_3,
            }
        )
    shock_events.sort(key=lambda r: r["drop_20m"])

    # Compare 20 min vs hourly aggregated extremes over the exact same window
    hourly = (
        out.set_index("time_utc")["oxygen_value"]
        .resample("1h", closed="right", label="right")
        .mean()
        .dropna()
    )
    hourly_diff = hourly.diff().dropna()

    # Check raw timestamp offsets
    raw_ex_odo = pd.read_csv(PREORE_RAW_DIR / "PREORE_FEM_EXIT-ODO.csv")
    raw_ex_ts = pd.to_datetime(raw_ex_odo["observed_timestamp"], utc=True)
    raw_ex_c3 = raw_ex_ts[raw_ex_ts >= "2020-07-01T00:00:00Z"].sort_values()
    raw_en_odo = pd.read_csv(PREORE_RAW_DIR / "PREORE_FEM_ENTRANCE-ODO.csv")
    raw_en_ts = pd.to_datetime(raw_en_odo["observed_timestamp"], utc=True)
    raw_en_c3 = raw_en_ts[raw_en_ts >= "2020-07-01T00:00:00Z"].sort_values()

    # Rapid drop counts by split
    split_drops: dict[str, dict[str, int]] = {}
    for name, s_mask in (
        ("dev", out["time_utc"] <= dev_end),
        ("val", (out["time_utc"] > dev_end) & (out["time_utc"] <= val_end)),
        ("test", out["time_utc"] > val_end),
    ):
        sd = d[s_mask]
        split_drops[name] = {
            "drop_gt_1_0": int((sd < -1.0).sum()),
            "drop_gt_1_5": int((sd < -1.5).sum()),
            "drop_gt_2_0": int((sd < -2.0).sum()),
        }

    stats: dict[str, Any] = {
        "rows": int(len(out)),
        "observed_rows": int(out["oxygen_observed"].sum()),
        "missing_rows": int((~out["oxygen_observed"]).sum()),
        "inlet_observed_rows": int(out["inlet_oxygen_value"].notna().sum()),
        "depth_observed_rows": int(out["sensor_depth_m"].notna().sum()),
        "raw_exit_start_utc": raw_ex_c3.iloc[0].isoformat(),
        "raw_exit_end_utc": raw_ex_c3.iloc[-1].isoformat(),
        "raw_exit_median_diff_min": float(
            raw_ex_c3.diff().dropna().median().total_seconds() / 60.0
        ),
        "raw_entrance_start_utc": raw_en_c3.iloc[0].isoformat(),
        "raw_entrance_end_utc": raw_en_c3.iloc[-1].isoformat(),
        "raw_entrance_n": int(len(raw_en_c3)),
        "raw_entrance_clock_reset_diff_s": float(raw_en_c3.diff().dropna().max().total_seconds()),
        "grid_start_utc": out["time_utc"].iloc[0].isoformat(),
        "grid_end_utc": out["time_utc"].iloc[-1].isoformat(),
        "cadence_h": 1.0 / 3.0,
        "noise": _robust_noise_stats(y, 20),
        "inlet_oxygen_range": [
            float(out["inlet_oxygen_value"].min()),
            float(out["inlet_oxygen_value"].max()),
        ],
        "temp_range_c": [float(out["temperature_c"].min()), float(out["temperature_c"].max())],
        "salinity_range_psu": [float(out["salinity"].min()), float(out["salinity"].max())],
        "ph_range": [float(out["ph"].min()), float(out["ph"].max())],
        "nh4_range_mg_l": [float(out["nh4_mg_l"].min()), float(out["nh4_mg_l"].max())],
        "excluded_exit_no3_range_mg_l": [
            float(no3_c3.min()),
            float(no3_c3.median()),
            float(no3_c3.max()),
        ],
        "splits": splits,
        "rapid_drops_20m": {
            "gt_0_5": int((d < -0.5).sum()),
            "gt_1_0": int((d < -1.0).sum()),
            "gt_1_5": int((d < -1.5).sum()),
            "gt_2_0": int((d < -2.0).sum()),
        },
        "rapid_drops_by_split": split_drops,
        "rapid_drops_hourly_comparison": {
            "hourly_min_mg_l": float(hourly.min()),
            "hourly_max_drop_1h": float(hourly_diff.min()),
            "hourly_gt_1_0": int((hourly_diff < -1.0).sum()),
            "hourly_gt_1_5": int((hourly_diff < -1.5).sum()),
            "hourly_gt_2_0": int((hourly_diff < -2.0).sum()),
        },
        "episodes": {
            "lt_7_0": _count_episodes(y < 7.0),
            "lt_8_5": _count_episodes(y < 8.5),
            "lt_dev_p05": {"threshold": p05_dev, **_count_episodes(y < p05_dev)},
            "lt_dev_p10": {"threshold": p10_dev, **_count_episodes(y < p10_dev)},
            "lt_devval_p10": {"threshold": p10_devval, **_count_episodes(y < p10_devval)},
        },
        "shock_events_gt_1_5": shock_events,
    }
    return out, stats


def build_iot_5min() -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    agg_raw = pd.read_csv(IOT_RAW_DIR / "data" / "processed" / "aggregated_data.csv")
    agg_raw["ts_local"] = pd.to_datetime(agg_raw["timestamp"])
    n_raw_rows = int(len(agg_raw))
    n_dup_ts = int(agg_raw["ts_local"].duplicated().sum())

    # Keep row with highest reading_count when duplicate timestamps appear.
    agg = (
        agg_raw.sort_values(["ts_local", "reading_count"], ascending=[True, False])
        .drop_duplicates("ts_local", keep="first")
        .sort_values("ts_local")
        .reset_index(drop=True)
    )
    agg["seg_id"] = (agg["ts_local"].diff() != pd.Timedelta(minutes=5)).cumsum()

    seg_records: list[dict[str, Any]] = []
    for sid, g in agg.groupby("seg_id"):
        d = g["do_mean"].diff().dropna()
        seg_records.append(
            {
                "seg_id": int(sid),
                "start_local": g["ts_local"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
                "end_local": g["ts_local"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
                "n_rows": int(len(g)),
                "duration_h": round(len(g) * 5.0 / 60.0, 2),
                "do_min": round(float(g["do_mean"].min()), 3),
                "do_median": round(float(g["do_mean"].median()), 3),
                "do_max": round(float(g["do_mean"].max()), 3),
                "do_std_median": round(float(g["do_std"].median()), 3),
                "diff_std": round(float(d.std()), 3) if len(d) > 1 else None,
                "ac1": round(float(g["do_mean"].autocorr(1)), 3) if len(g) > 2 else None,
                "temp_min": round(float(g["temp_mean"].min()), 2),
                "temp_max": round(float(g["temp_mean"].max()), 2),
                "ph_min": round(float(g["ph_mean"].min()), 3),
                "ph_max": round(float(g["ph_mean"].max()), 3),
                "reading_count_min": int(g["reading_count"].min()),
            }
        )
    seg_df = pd.DataFrame(seg_records).sort_values("n_rows", ascending=False).reset_index(drop=True)
    best_seg_id = int(seg_df.iloc[0]["seg_id"])
    sel = agg[agg["seg_id"] == best_seg_id].copy().sort_values("ts_local").reset_index(drop=True)

    # Oman local time is GMT+4 (Asia/Muscat, UTC+04:00, no DST).
    # Data dictionary states timestamp is the start of the 5 minute aggregation window,
    # so completed interval ending time_utc = start_utc + 5 minutes.
    start_utc = sel["ts_local"].dt.tz_localize("Asia/Muscat").dt.tz_convert("UTC")
    sel["time_utc"] = start_utc + pd.Timedelta(minutes=5)

    grid = pd.date_range(
        start=sel["time_utc"].min(),
        end=sel["time_utc"].max(),
        freq="5min",
        tz="UTC",
    )
    df = pd.DataFrame({"time_utc": grid}).merge(sel, on="time_utc", how="left")
    obs_mask = df["do_mean"].notna() & (df["reading_count"].fillna(0) > 0)

    flags: list[str] = []
    for i in range(len(df)):
        f: list[str] = []
        if not bool(obs_mask.iloc[i]):
            f.append("missing_oxygen")
        else:
            if float(df["reading_count"].iloc[i]) < 40:
                f.append("low_reading_count")
            if float(df["do_std"].iloc[i]) > 1.0:
                f.append("high_within_window_std")
        flags.append(";".join(f) if f else "ok")

    out = pd.DataFrame(
        {
            "site_id": "OMAN_IOT_5M",
            "cage_id": "pond_node_001",
            "probe_id": "gravity_analog_do_node_001",
            "probe_depth_m": np.nan,
            "time_utc": df["time_utc"],
            "available_at_utc": df["time_utc"],
            "oxygen_value": df["do_mean"],
            "oxygen_unit": "mg/L",
            "oxygen_observed": obs_mask,
            "temperature_c": df["temp_mean"],
            "salinity": np.nan,
            "school_depth_m": np.nan,
            "depth_spread_m": np.nan,
            "upper_share": np.nan,
            "sonar_coverage": np.nan,
            "quality_flags": flags,
            "n_oxygen_samples": df["reading_count"].fillna(0).astype(np.int64),
            "n_sonar_samples": 0,
            "oxygen_available_at_utc": df["time_utc"].where(obs_mask, pd.NaT),
            "sonar_available_at_utc": pd.Series(
                pd.NaT, index=df.index, dtype="datetime64[ns, UTC]"
            ),
            "oxygen_reconstructed": False,
            "is_synthetic": False,
            "ph": df["ph_mean"],
            "do_std": df["do_std"],
            "do_min": df["do_min"],
            "do_max": df["do_max"],
            "do_last": df["do_last"],
            "do_slope": df["do_slope"],
            "temp_min": df["temp_min"],
            "temp_max": df["temp_max"],
            "ph_min": df["ph_min"],
            "ph_max": df["ph_max"],
            "is_daylight": df["is_daylight"].fillna(0).astype(np.int64),
        }
    )
    out = coerce_paired_dtypes(out)
    validate_paired_dataframe(out, allow_synthetic=False, require_monotonic_time=True)

    diffs = out["time_utc"].diff().dropna()
    assert (diffs == pd.Timedelta(minutes=5)).all(), "IoT 5m grid is not strictly regular."
    assert set(out["oxygen_unit"].unique()) == {"mg/L"}
    assert not out["is_synthetic"].any()
    assert not out["oxygen_reconstructed"].any()

    out.to_parquet(IOT_OUT_PATH, index=False)

    # Cross check validation_log_new.csv summary & overlap
    val_raw = pd.read_csv(IOT_RAW_DIR / "data" / "validation" / "validation_log_new.csv")
    val_raw["target_ts"] = pd.to_datetime(val_raw["target_timestamp"], format="ISO8601")
    v05 = val_raw[val_raw["horizon_hours"] == 0.5].copy()
    v05["ts5"] = v05["target_ts"].dt.round("5min")
    v05_u = v05.drop_duplicates("ts5", keep="first").sort_values("ts5").reset_index(drop=True)
    v05_u["seg_id"] = (v05_u["ts5"].diff() != pd.Timedelta(minutes=5)).cumsum()
    val_segs: list[dict[str, Any]] = []
    for sid, g in v05_u.groupby("seg_id"):
        if len(g) >= 50:
            d_v = g["actual_do"].diff().dropna()
            val_segs.append(
                {
                    "seg_id": int(sid),
                    "start_local": g["ts5"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
                    "end_local": g["ts5"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
                    "n_rows": int(len(g)),
                    "duration_h": round(len(g) * 5.0 / 60.0, 2),
                    "do_min": round(float(g["actual_do"].min()), 3),
                    "do_max": round(float(g["actual_do"].max()), 3),
                    "diff_std": round(float(d_v.std()), 3),
                    "ac1": round(float(g["actual_do"].autocorr(1)), 3),
                }
            )
    val_segs.sort(key=lambda r: r["n_rows"], reverse=True)

    # Overlap check on selected segment
    m_all = agg.merge(v05_u[["ts5", "actual_do"]], left_on="ts_local", right_on="ts5", how="inner")
    m_sel = sel.merge(v05_u[["ts5", "actual_do"]], left_on="ts_local", right_on="ts5", how="inner")

    splits = _chronological_splits(out["time_utc"], out["oxygen_observed"])
    y = out["oxygen_value"]
    d = y.diff()
    dev_end = pd.Timestamp(splits["dev"]["end_utc"])
    val_end = pd.Timestamp(splits["val"]["end_utc"])
    p10_dev = float(
        out.loc[(out["time_utc"] <= dev_end) & out["oxygen_observed"], "oxygen_value"].quantile(
            0.10
        )
    )
    p10_devval = float(
        out.loc[(out["time_utc"] <= val_end) & out["oxygen_observed"], "oxygen_value"].quantile(
            0.10
        )
    )

    stats: dict[str, Any] = {
        "commit_sha": IOT_COMMIT_SHA,
        "raw_aggregated_rows": n_raw_rows,
        "raw_duplicate_timestamps": n_dup_ts,
        "raw_unique_timestamps": int(len(agg)),
        "selected_seg_id": best_seg_id,
        "selected_start_local_gmt4": sel["ts_local"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "selected_end_local_gmt4": sel["ts_local"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(len(out)),
        "observed_rows": int(out["oxygen_observed"].sum()),
        "missing_rows": int((~out["oxygen_observed"]).sum()),
        "duration_h": round(len(out) * 5.0 / 60.0, 2),
        "grid_start_utc": out["time_utc"].iloc[0].isoformat(),
        "grid_end_utc": out["time_utc"].iloc[-1].isoformat(),
        "cadence_h": 1.0 / 12.0,
        "noise": _robust_noise_stats(y, 5),
        "within_window_do_std": {
            "min": float(out["do_std"].min()),
            "median": float(out["do_std"].median()),
            "mean": float(out["do_std"].mean()),
            "max": float(out["do_std"].max()),
        },
        "reading_count_summary": {
            "min": int(out["n_oxygen_samples"].min()),
            "median": float(out["n_oxygen_samples"].median()),
            "max": int(out["n_oxygen_samples"].max()),
            "n_lt_40": int((out["n_oxygen_samples"] < 40).sum()),
        },
        "n_high_std_gt_1_0": int((out["do_std"] > 1.0).sum()),
        "temp_range_c": [float(out["temperature_c"].min()), float(out["temperature_c"].max())],
        "ph_range": [float(out["ph"].min()), float(out["ph"].max())],
        "splits": splits,
        "rapid_drops_5m": {
            "gt_0_5": int((d < -0.5).sum()),
            "gt_1_0": int((d < -1.0).sum()),
            "gt_1_5": int((d < -1.5).sum()),
            "gt_2_0": int((d < -2.0).sum()),
        },
        "episodes": {
            "lt_7_0": _count_episodes(y < 7.0),
            "lt_7_5": _count_episodes(y < 7.5),
            "lt_dev_p10": {"threshold": p10_dev, **_count_episodes(y < p10_dev)},
            "lt_devval_p10": {"threshold": p10_devval, **_count_episodes(y < p10_devval)},
        },
        "agg_vs_val_overlap_all": {
            "matched": int(len(m_all)),
            "exact_match": int(((m_all["do_mean"] - m_all["actual_do"]).abs() < 1e-6).sum()),
            "mismatches": int(((m_all["do_mean"] - m_all["actual_do"]).abs() >= 1e-6).sum()),
            "max_abs_diff": float((m_all["do_mean"] - m_all["actual_do"]).abs().max()),
        },
        "agg_vs_val_overlap_selected": {
            "matched": int(len(m_sel)),
            "exact_match": int(((m_sel["do_mean"] - m_sel["actual_do"]).abs() < 1e-6).sum()),
            "mismatches": int(((m_sel["do_mean"] - m_sel["actual_do"]).abs() >= 1e-6).sum()),
            "max_abs_diff": float((m_sel["do_mean"] - m_sel["actual_do"]).abs().max()),
        },
        "aggregated_segments": seg_df.to_dict(orient="records"),
        "validation_log_segments_ge_50": val_segs,
    }
    return out, stats, seg_df


def plot_preore_20min(df: pd.DataFrame, stats: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig = plt.figure(figsize=(13.5, 9.2), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.25)

    dev_end = pd.Timestamp(stats["splits"]["dev"]["end_utc"])
    val_end = pd.Timestamp(stats["splits"]["val"]["end_utc"])
    t_start = df["time_utc"].iloc[0]
    t_end = df["time_utc"].iloc[-1]

    # Panel A: Full Campaign 3 series
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axvspan(t_start, dev_end, color="#2b6cb0", alpha=0.07, label="Dev 60 percent")
    ax0.axvspan(dev_end, val_end, color="#d69e2e", alpha=0.10, label="Val 20 percent")
    ax0.axvspan(val_end, t_end, color="#c53030", alpha=0.08, label="Test 20 percent")
    ax0.plot(
        df["time_utc"],
        df["inlet_oxygen_value"],
        color="#718096",
        lw=0.75,
        alpha=0.7,
        label="Inlet DO (mg/L)",
    )
    ax0.plot(df["time_utc"], df["oxygen_value"], color="#1a365d", lw=0.95, label="Exit DO (mg/L)")

    d = df["oxygen_value"].diff()
    shock_mask = d < -1.5
    ax0.scatter(
        df.loc[shock_mask, "time_utc"],
        df.loc[shock_mask, "oxygen_value"],
        color="#c53030",
        s=28,
        zorder=5,
        label="20 min drop > 1.5 mg/L (n=10)",
    )
    ax0.axhline(7.0, color="#c53030", ls="--", lw=0.9, alpha=0.75, label="Welfare line 7.0 mg/L")
    ax0.axhline(8.5, color="#dd6b20", ls=":", lw=0.9, alpha=0.8, label="Watch line 8.5 mg/L")
    ax0.set_title(
        "Preore Campaign 3 raceway dissolved oxygen at 20 minute cadence (4,954 consecutive ticks)",
        fontweight="bold",
        pad=10,
    )
    ax0.set_ylabel("Dissolved oxygen (mg/L)")
    ax0.set_ylim(5.2, 16.0)
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax0.legend(loc="upper left", ncol=4, frameon=False, fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Zoom on the steepest shock (2020 07 30) vs 1 hour mean
    ax1 = fig.add_subplot(gs[1, 0])
    shock_time = pd.Timestamp(stats["shock_events_gt_1_5"][0]["time_utc"])
    w0 = shock_time - pd.Timedelta(hours=10)
    w1 = shock_time + pd.Timedelta(hours=10)
    sub = df[(df["time_utc"] >= w0) & (df["time_utc"] <= w1)].copy()
    sub_h = (
        sub.set_index("time_utc")["oxygen_value"]
        .resample("1h", closed="right", label="right")
        .mean()
    )
    ax1.plot(
        sub["time_utc"],
        sub["oxygen_value"],
        color="#1a365d",
        lw=1.6,
        marker="o",
        ms=3.2,
        label="20 min exit DO",
    )
    ax1.plot(
        sub_h.index,
        sub_h.values,
        color="#dd6b20",
        lw=1.8,
        ls="--",
        marker="s",
        ms=4.0,
        label="1 h mean DO",
    )
    ax1.axvline(shock_time, color="#c53030", ls=":", lw=1.2, alpha=0.85)
    ax1.annotate(
        f"Drop {stats['shock_events_gt_1_5'][0]['drop_20m']:.2f} mg/L\nin 20 min",
        xy=(shock_time, stats["shock_events_gt_1_5"][0]["do_curr"]),
        xytext=(shock_time - pd.Timedelta(hours=8.5), 8.6),
        arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.1},
        fontsize=8.5,
        color="#c53030",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "#c53030",
            "alpha": 0.92,
        },
    )
    ax1.set_title("Steepest shock zoom (Jul 30, 2020 UTC)", fontweight="bold", pad=8)
    ax1.set_ylabel("Dissolved oxygen (mg/L)")
    ax1.set_xlabel("UTC time (hours)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Panel C: Distribution of 20 minute DO step changes
    ax2 = fig.add_subplot(gs[1, 1])
    d_valid = d.dropna().to_numpy()
    bins = np.linspace(-3.5, 3.5, 71).tolist()
    ax2.hist(d_valid, bins=bins, color="#2b6cb0", alpha=0.82, edgecolor="white", lw=0.3)
    ax2.set_yscale("log")
    ax2.axvline(-1.0, color="#dd6b20", ls="--", lw=1.0, label="1.0 mg/L drop (n=41)")
    ax2.axvline(-1.5, color="#c53030", ls="--", lw=1.0, label="1.5 mg/L drop (n=10)")
    ax2.axvline(-2.0, color="#742a2a", ls=":", lw=1.2, label="2.0 mg/L drop (n=6)")
    ax2.set_title(
        "Distribution of 20 minute exit DO step changes (log count)", fontweight="bold", pad=8
    )
    ax2.set_xlabel("Delta DO over 20 minutes (mg/L)")
    ax2.set_ylabel("Tick count (log scale)")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(FIG_DIR / "preore_20min_series.png", bbox_inches="tight")
    plt.close(fig)


def plot_iot_5min(df: pd.DataFrame, stats: dict[str, Any], seg_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig = plt.figure(figsize=(13.5, 9.2), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.26)

    dev_end = pd.Timestamp(stats["splits"]["dev"]["end_utc"])
    val_end = pd.Timestamp(stats["splits"]["val"]["end_utc"])
    t_start = df["time_utc"].iloc[0]
    t_end = df["time_utc"].iloc[-1]

    # Panel A: Selected continuous 5 minute DO stream with raw within window spread
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axvspan(t_start, dev_end, color="#2b6cb0", alpha=0.07, label="Dev 60 percent")
    ax0.axvspan(dev_end, val_end, color="#d69e2e", alpha=0.10, label="Val 20 percent")
    ax0.axvspan(val_end, t_end, color="#c53030", alpha=0.08, label="Test 20 percent")
    ax0.fill_between(
        df["time_utc"],
        df["do_min"],
        df["do_max"],
        color="#63b3ed",
        alpha=0.28,
        label="Raw 5 to 7 s window min to max",
    )
    ax0.fill_between(
        df["time_utc"],
        df["oxygen_value"] - df["do_std"],
        df["oxygen_value"] + df["do_std"],
        color="#2b6cb0",
        alpha=0.22,
        label="Mean plus or minus 1 window std",
    )
    ax0.plot(
        df["time_utc"], df["oxygen_value"], color="#1a365d", lw=1.05, label="5 min mean DO (mg/L)"
    )
    ax0.axhline(7.0, color="#c53030", ls="--", lw=0.9, alpha=0.75, label="Reference line 7.0 mg/L")
    ax0.set_title(
        "Oman low cost IoT Nile tilapia DO at 5 minute cadence (Segment 3: 515 consecutive windows, 42.9 h)",
        fontweight="bold",
        pad=10,
    )
    ax0.set_ylabel("Dissolved oxygen (mg/L)")
    ax0.set_ylim(5.0, 12.2)
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    ax0.legend(loc="upper right", ncol=4, frameon=False, fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Temperature and pH covariates across Segment 3
    ax1 = fig.add_subplot(gs[1, 0])
    l1 = ax1.plot(
        df["time_utc"], df["temperature_c"], color="#c53030", lw=1.2, label="Temperature (C)"
    )
    ax1.set_ylabel("Temperature (C)", color="#c53030")
    ax1.tick_params(axis="y", labelcolor="#c53030")
    ax1.set_xlabel("UTC time")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    ax1.tick_params(axis="x", rotation=18)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(df["time_utc"], df["ph"], color="#2f855a", lw=1.2, ls="--", label="pH")
    ax1_r.set_ylabel("pH", color="#2f855a")
    ax1_r.tick_params(axis="y", labelcolor="#2f855a")
    lines = l1 + l2
    labels = [str(ln.get_label()) for ln in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=False, fontsize=8.5)
    ax1.set_title("Aligned temperature and pH covariates (Segment 3)", fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.2)

    # Panel C: All contiguous segments in aggregated_data.csv
    ax2 = fig.add_subplot(gs[1, 1])
    s_plot = seg_df.sort_values("seg_id").copy()
    colors = [
        "#1a365d" if sid == stats["selected_seg_id"] else "#a0aec0" for sid in s_plot["seg_id"]
    ]
    x_labels = [
        f"S{sid}\n{str(dt)[5:10]}"
        for sid, dt in zip(s_plot["seg_id"], s_plot["start_local"], strict=True)
    ]
    bars = ax2.bar(x_labels, s_plot["n_rows"], color=colors, edgecolor="white", lw=0.5)
    ax2.axhline(150, color="#c53030", ls="--", lw=0.9, label="Minimum 150 row gate")
    for b, n_val in zip(bars, s_plot["n_rows"], strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            n_val + 10,
            str(int(n_val)),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_title(
        "All contiguous 5 minute segments in aggregated_data.csv", fontweight="bold", pad=8
    )
    ax2.set_ylabel("Contiguous 5 minute windows")
    ax2.set_xlabel("Segment ID and start date (MM/DD)")
    ax2.set_ylim(0, 585)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(FIG_DIR / "iot_5min_series.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire and build Track 1 high frequency DO datasets."
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Re download Oman IoT files from GitHub."
    )
    parser.add_argument("--print-json", action="store_true", help="Print JSON summary to stdout.")
    args = parser.parse_args()

    retrieved_utc, manifest_rows = ensure_iot_downloads_and_manifest(refresh=args.refresh)
    preore_df, preore_stats = build_preore_20min()
    iot_df, iot_stats, iot_segs = build_iot_5min()

    plot_preore_20min(preore_df, preore_stats)
    plot_iot_5min(iot_df, iot_stats, iot_segs)

    summary = {
        "retrieved_utc": retrieved_utc,
        "manifest_rows": len(manifest_rows),
        "preore_20min": preore_stats,
        "iot_5min": iot_stats,
    }
    if args.print_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Manifest written: {MANIFEST_PATH} ({len(manifest_rows)} rows)")
        print(
            f"Preore 20m: {PREORE_OUT_PATH} ({preore_stats['rows']} rows, {preore_stats['observed_rows']} observed)"
        )
        print(
            f"IoT 5m: {IOT_OUT_PATH} ({iot_stats['rows']} rows, {iot_stats['observed_rows']} observed)"
        )
        print(f"Figures saved under {FIG_DIR}")


if __name__ == "__main__":
    main()
