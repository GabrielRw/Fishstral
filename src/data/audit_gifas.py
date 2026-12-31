"""Audit the GIFAS Zenodo 5870744 dataset and produce paired.parquet, fixture, figures, and audit.md."""

from __future__ import annotations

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

RAW_EXTRACTED = REPO_ROOT / "data" / "raw" / "gifas" / "extracted" / "PrecisionAquaculture.jl-main"
SENSOR_DIR = RAW_EXTRACTED / "DataDrivenAquaculture" / "data" / "cage_sensors"
NORKYST_DIR = RAW_EXTRACTED / "DataDrivenAquaculture" / "data" / "norkyst_model"
WEATHER_PATH = RAW_EXTRACTED / "DataDrivenAquaculture" / "data" / "weather_data" / "WeatherData.csv"
METADATA_PATH = REPO_ROOT / "data" / "raw" / "gifas" / "zenodo_5870744_metadata.json"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.csv"

PAIRED_OUT = REPO_ROOT / "data" / "paired.parquet"
SYNTHETIC_OUT = REPO_ROOT / "data" / "fixtures" / "synthetic_paired.parquet"
AUDIT_MD_OUT = REPO_ROOT / "reports" / "audit.md"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_COVERAGE = FIG_DIR / "audit_coverage.png"
FIG_ONE_WEEK = FIG_DIR / "audit_one_week.png"

SITE_ID = "GIFAS"
CAGE_ID = "cage_abm"
PROBE_ID = "oxygen_12m"
PROBE_DEPTH_M = 12.0
OXYGEN_UNIT = "pct_sat"

DEPTH_BIN_COLS = [f"{i:02d}" for i in range(1, 21)]
DEPTH_MIDPOINTS_M = np.arange(0.5, 20.0, 1.0)
UPPER_BIN_COLS = [f"{i:02d}" for i in range(1, 7)]  # [0, 6) m
LOW_OXYGEN_THRESHOLD_PCT = 70.0
SALINITY_MIN_VALID_PSU = 25.0


def load_raw_sensors() -> dict[str, pd.DataFrame]:
    """Load raw cage sensor CSV files and the hourly hydroacoustic table."""
    oxy = pd.read_csv(SENSOR_DIR / "Oxygen_12m.csv")
    oxy["ts_utc"] = pd.to_datetime(oxy["observed_timestamp"], utc=True)

    sal = pd.read_csv(SENSOR_DIR / "Salinity_6m.csv")
    sal["ts_utc"] = pd.to_datetime(sal["observed_timestamp"], utc=True)

    tmp = pd.read_csv(SENSOR_DIR / "Temperature_3m.csv")
    tmp["ts_utc"] = pd.to_datetime(tmp["observed_timestamp"], utc=True)

    spd = pd.read_csv(SENSOR_DIR / "Speed_5m.csv")
    spd["ts_utc"] = pd.to_datetime(spd["observed_timestamp"], utc=True)

    sdir = pd.read_csv(SENSOR_DIR / "SpeedDirection_5m.csv")
    sdir["ts_utc"] = pd.to_datetime(sdir["observed_timestamp"], utc=True)

    abm = pd.read_csv(SENSOR_DIR / "all-abmdata.csv")
    # UtilityFunctions_ABM.R bins files named YYYYMMDD_HH in Europe/Oslo local time.
    # Localize to Europe/Oslo (handles CET/CEST DST accurately), convert to UTC,
    # and shift +1h so time_utc marks the END of the completed observation hour.
    local_naive = pd.to_datetime(abm["Timestamp"])
    local_aware = local_naive.dt.tz_localize("Europe/Oslo", ambiguous="NaT", nonexistent="NaT")
    abm["hour_start_utc"] = local_aware.dt.tz_convert("UTC")
    abm["time_utc"] = abm["hour_start_utc"] + pd.Timedelta(hours=1)

    return {
        "oxygen": oxy,
        "salinity": sal,
        "temperature": tmp,
        "speed": spd,
        "direction": sdir,
        "abm": abm,
    }


def derive_sonar_metrics(abm: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive acoustic fish distribution features strictly without zero filling."""
    valid_ts = abm[abm["time_utc"].notna()].copy()
    valid_ts = valid_ts.sort_values("time_utc").drop_duplicates(subset=["time_utc"], keep="first")

    bins_arr = valid_ts[DEPTH_BIN_COLS].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(bins_arr) & (bins_arr >= 0.0)
    n_valid_bins = finite_mask.sum(axis=1)

    safe_vals = np.where(finite_mask, bins_arr, 0.0)
    total_counts = safe_vals.sum(axis=1)
    has_sonar = (n_valid_bins > 0) & (total_counts > 0.0)

    school_depth = np.full(len(valid_ts), np.nan, dtype=np.float64)
    depth_spread = np.full(len(valid_ts), np.nan, dtype=np.float64)
    upper_share = np.full(len(valid_ts), np.nan, dtype=np.float64)
    sonar_coverage = np.where(has_sonar, n_valid_bins / float(len(DEPTH_BIN_COLS)), 0.0)

    upper_vals = np.where(
        finite_mask[:, : len(UPPER_BIN_COLS)], bins_arr[:, : len(UPPER_BIN_COLS)], 0.0
    )
    upper_counts = upper_vals.sum(axis=1)

    for idx in np.flatnonzero(has_sonar):
        w = safe_vals[idx]
        w_sum = total_counts[idx]
        mean_d = float(np.sum(w * DEPTH_MIDPOINTS_M) / w_sum)
        var_d = float(np.sum(w * (DEPTH_MIDPOINTS_M - mean_d) ** 2) / w_sum)
        school_depth[idx] = mean_d
        depth_spread[idx] = float(np.sqrt(max(var_d, 0.0)))
        upper_share[idx] = float(upper_counts[idx] / w_sum)

    out = pd.DataFrame(
        {
            "time_utc": valid_ts["time_utc"].to_numpy(),
            "school_depth_m": school_depth,
            "depth_spread_m": depth_spread,
            "upper_share": upper_share,
            "sonar_coverage": sonar_coverage,
            "n_sonar_samples": has_sonar.astype(np.int64),
            "sonar_valid_bins": n_valid_bins.astype(np.int64),
            "abm_reported_depth_m": valid_ts["AverageDepth"].to_numpy(dtype=np.float64),
            "abm_reported_spread_m": valid_ts["StandarDeviation"].to_numpy(dtype=np.float64),
            "sonar_total_count": np.where(has_sonar, total_counts, np.nan),
        }
    )
    out["time_utc"] = pd.to_datetime(out["time_utc"], utc=True)

    full_mask = (n_valid_bins == len(DEPTH_BIN_COLS)) & (total_counts > 0.0)
    rep_diff = np.abs(
        school_depth[full_mask] - valid_ts["AverageDepth"].to_numpy(dtype=np.float64)[full_mask]
    )
    diagnostics = {
        "raw_abm_rows": int(len(abm)),
        "dropped_dst_nat_rows": int(abm["time_utc"].isna().sum()),
        "all_valid_rows": int(full_mask.sum()),
        "partial_bin_rows": int(((n_valid_bins > 0) & (n_valid_bins < len(DEPTH_BIN_COLS))).sum()),
        "empty_rows": int((~has_sonar).sum()),
        "median_abs_diff_vs_reported_depth_m": float(np.nanmedian(rep_diff)),
        "p95_abs_diff_vs_reported_depth_m": float(np.nanpercentile(rep_diff, 95)),
        "max_abs_diff_vs_reported_depth_m": float(np.nanmax(rep_diff)),
        "signed_mean_diff_vs_reported_depth_m": float(
            np.nanmean(
                school_depth[full_mask]
                - valid_ts["AverageDepth"].to_numpy(dtype=np.float64)[full_mask]
            )
        ),
    }
    return out, diagnostics


def aggregate_hourly_sensors(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate 10 min cage sensors to completed hours ending at time_utc."""
    oxy = raw["oxygen"].copy()
    sal = raw["salinity"].copy()
    tmp = raw["temperature"].copy()

    oxy_idx = oxy.set_index("ts_utc")["value"]
    sal_raw_idx = sal.set_index("ts_utc")["value"]
    sal_clean_idx = sal_raw_idx.where(sal_raw_idx >= SALINITY_MIN_VALID_PSU, np.nan)
    tmp_idx = tmp.set_index("ts_utc")["value"]

    # Completed hour (time_utc - 1h, time_utc]
    oxy_h = oxy_idx.resample("1h", label="right", closed="right").agg(["mean", "count"])
    oxy_h = oxy_h.rename(columns={"mean": "oxygen_value", "count": "n_oxygen_samples"})

    sal_raw_h = sal_raw_idx.resample("1h", label="right", closed="right").agg(["min", "count"])
    sal_clean_h = sal_clean_idx.resample("1h", label="right", closed="right").mean()
    tmp_h = tmp_idx.resample("1h", label="right", closed="right").mean()

    sensors = oxy_h.copy()
    sensors["temperature_c"] = tmp_h
    sensors["salinity"] = sal_clean_h
    sensors["raw_salinity_min_psu"] = sal_raw_h["min"]
    sensors["n_salinity_masked_low"] = (
        (sal_raw_idx < SALINITY_MIN_VALID_PSU)
        .astype(int)
        .resample("1h", label="right", closed="right")
        .sum()
        .astype(int)
    )
    sensors["n_oxy_gt_120"] = (
        (oxy_idx > 120.0)
        .astype(int)
        .resample("1h", label="right", closed="right")
        .sum()
        .astype(int)
    )
    sensors["n_tmp_gt_17"] = (
        (tmp_idx > 17.0).astype(int).resample("1h", label="right", closed="right").sum().astype(int)
    )
    sensors.index.name = "time_utc"
    sensors = sensors.reset_index()

    diag = {
        "raw_oxygen_rows": int(len(oxy)),
        "raw_oxygen_min_utc": oxy["ts_utc"].min().isoformat(),
        "raw_oxygen_max_utc": oxy["ts_utc"].max().isoformat(),
        "raw_salinity_lt_25_rows": int((sal_raw_idx < SALINITY_MIN_VALID_PSU).sum()),
        "raw_oxygen_gt_120_rows": int((oxy_idx > 120.0).sum()),
        "raw_temp_gt_17_rows": int((tmp_idx > 17.0).sum()),
        "raw_seconds_nonzero_rows": int((oxy["ts_utc"].dt.second != 0).sum()),
        "raw_minute_off_10m_rows": int((oxy["ts_utc"].dt.minute % 10 != 0).sum()),
        "raw_oxy_duplicates": int(oxy["ts_utc"].duplicated().sum()),
        "hourly_n_oxy_sample_dist": {
            int(k): int(v)
            for k, v in sensors["n_oxygen_samples"].value_counts().sort_index().items()
        },
        "oxygen_equals_salinity_timestamps": bool(
            (oxy["observed_timestamp"].to_numpy() == sal["observed_timestamp"].to_numpy()).all()
        ),
        "oxygen_equals_temp_timestamps": bool(
            (oxy["observed_timestamp"].to_numpy() == tmp["observed_timestamp"].to_numpy()).all()
        ),
    }
    return sensors, diag


def build_quality_flags(df: pd.DataFrame) -> pd.Series:
    """Construct semicolon separated quality flag strings per hourly row."""
    flags_list: list[str] = []
    for row in df.itertuples(index=False):
        flags: list[str] = []
        if not row.oxygen_observed:
            flags.append("missing_oxygen")
        elif row.n_oxygen_samples < 6:
            flags.append("partial_oxygen_hour")
        if row.n_sonar_samples == 0:
            flags.append("missing_sonar")
        elif row.sonar_valid_bins < len(DEPTH_BIN_COLS):
            flags.append("partial_sonar_bins")
        if row.n_salinity_masked_low > 0:
            flags.append("salinity_lt_25_masked")
        if row.n_oxy_gt_120 > 0:
            flags.append("oxygen_spike_gt_120_pct")
        if row.n_tmp_gt_17 > 0:
            flags.append("temp_spike_gt_17_c")
        if row.n_salinity_masked_low > 0 and row.n_tmp_gt_17 > 0:
            flags.append("sensor_air_exposure_suspect")
        flags_list.append(";".join(flags) if flags else "ok")
    return pd.Series(flags_list, index=df.index, dtype="string")


def build_paired_dataframe(sensors: pd.DataFrame, sonar: pd.DataFrame) -> pd.DataFrame:
    """Merge hourly oxygen/sensor records with completed hour sonar features."""
    start_utc = sensors["time_utc"].min()
    end_utc = sensors["time_utc"].max()
    full_grid = pd.DataFrame(
        {"time_utc": pd.date_range(start=start_utc, end=end_utc, freq="1h", tz="UTC")}
    )

    merged = full_grid.merge(sensors, on="time_utc", how="left").merge(
        sonar, on="time_utc", how="left"
    )

    merged["n_oxygen_samples"] = merged["n_oxygen_samples"].fillna(0).astype(np.int64)
    merged["n_sonar_samples"] = merged["n_sonar_samples"].fillna(0).astype(np.int64)
    merged["sonar_valid_bins"] = merged["sonar_valid_bins"].fillna(0).astype(np.int64)
    merged["sonar_coverage"] = merged["sonar_coverage"].fillna(0.0).astype(np.float64)
    merged["n_salinity_masked_low"] = merged["n_salinity_masked_low"].fillna(0).astype(np.int64)
    merged["n_oxy_gt_120"] = merged["n_oxy_gt_120"].fillna(0).astype(np.int64)
    merged["n_tmp_gt_17"] = merged["n_tmp_gt_17"].fillna(0).astype(np.int64)

    merged["oxygen_observed"] = (merged["n_oxygen_samples"] > 0) & merged["oxygen_value"].notna()
    merged["oxygen_reconstructed"] = False
    merged["is_synthetic"] = False

    # Enforce NaN when sonar is absent (never zero fill)
    no_sonar = merged["n_sonar_samples"] == 0
    for col in ("school_depth_m", "depth_spread_m", "upper_share"):
        merged.loc[no_sonar, col] = np.nan

    merged["site_id"] = SITE_ID
    merged["cage_id"] = CAGE_ID
    merged["probe_id"] = PROBE_ID
    merged["probe_depth_m"] = PROBE_DEPTH_M
    merged["oxygen_unit"] = OXYGEN_UNIT

    # Strictly causal availability timestamps: completed hour ends at time_utc
    merged["available_at_utc"] = merged["time_utc"]
    merged["oxygen_available_at_utc"] = merged["time_utc"].where(merged["oxygen_observed"], pd.NaT)
    merged["sonar_available_at_utc"] = merged["time_utc"].where(~no_sonar, pd.NaT)

    merged["quality_flags"] = build_quality_flags(merged)

    # Drop temporary counting helpers before final save
    merged = merged.drop(
        columns=["n_salinity_masked_low", "n_oxy_gt_120", "n_tmp_gt_17", "raw_salinity_min_psu"]
    )

    out = coerce_paired_dtypes(merged)
    validate_paired_dataframe(out, allow_synthetic=False, require_monotonic_time=True)
    return out


def compute_gap_summary(
    series: pd.Series, time_utc: pd.Series, min_hours: int = 2
) -> list[dict[str, Any]]:
    """Return contiguous missing spans sorted longest first."""
    miss = ~series.astype(bool)
    if not miss.any():
        return []
    groups = (miss != miss.shift(1, fill_value=False)).cumsum()
    gaps: list[dict[str, Any]] = []
    for _, idx in miss[miss].groupby(groups[miss]).groups.items():
        if len(idx) >= min_hours:
            gaps.append(
                {
                    "hours": int(len(idx)),
                    "start_utc": time_utc.loc[idx[0]].strftime("%Y-%m-%d %H:%M UTC"),
                    "end_utc": time_utc.loc[idx[-1]].strftime("%Y-%m-%d %H:%M UTC"),
                }
            )
    gaps.sort(key=lambda g: g["hours"], reverse=True)
    return gaps


def compute_low_oxygen_episodes(df: pd.DataFrame, threshold: float) -> list[dict[str, Any]]:
    """Identify contiguous observed hourly episodes strictly below threshold."""
    below = df["oxygen_observed"] & (df["oxygen_value"] < threshold)
    if not below.any():
        return []
    groups = (below != below.shift(1, fill_value=False)).cumsum()
    episodes: list[dict[str, Any]] = []
    for _, grp in df[below].groupby(groups[below]):
        episodes.append(
            {
                "start_utc": grp["time_utc"].min().strftime("%Y-%m-%d %H:%M UTC"),
                "end_utc": grp["time_utc"].max().strftime("%Y-%m-%d %H:%M UTC"),
                "hours": int(len(grp)),
                "min_oxygen_pct": float(grp["oxygen_value"].min()),
                "paired_sonar_hours": int((grp["n_sonar_samples"] > 0).sum()),
            }
        )
    return episodes


def plot_coverage(raw: dict[str, pd.DataFrame], paired: pd.DataFrame) -> None:
    """Render sensor and hydroacoustic temporal coverage across depth and probes."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    oxy_h = (
        raw["oxygen"]
        .set_index("ts_utc")["value"]
        .resample("1h", label="right", closed="right")
        .count()
        > 0
    )
    tmp_h = (
        raw["temperature"]
        .set_index("ts_utc")["value"]
        .resample("1h", label="right", closed="right")
        .count()
        > 0
    )
    sal_h = (
        raw["salinity"]
        .set_index("ts_utc")["value"]
        .resample("1h", label="right", closed="right")
        .count()
        > 0
    )
    spd_h = (
        raw["speed"]
        .set_index("ts_utc")["RCM-currentspeed_m/s"]
        .resample("1h", label="right", closed="right")
        .count()
        > 0
    )
    abm_h = raw["abm"][raw["abm"]["time_utc"].notna()].set_index("time_utc")["AverageDepth"].notna()

    t_min = min(oxy_h.index.min(), spd_h.index.min(), abm_h.index.min())
    t_max = max(oxy_h.index.max(), spd_h.index.max(), abm_h.index.max())
    daily_grid = pd.date_range(start=t_min.floor("D"), end=t_max.floor("D"), freq="1D", tz="UTC")

    def daily_frac(s: pd.Series) -> np.ndarray:
        daily = s.astype(float).resample("1D").mean().reindex(daily_grid).fillna(0.0)
        return daily.to_numpy()

    rows = [
        ("Oxygen probe (12 m, selected target)", daily_frac(oxy_h)),
        ("Salinity probe (6 m)", daily_frac(sal_h)),
        ("Temperature probe (3 m)", daily_frac(tmp_h)),
        ("Current speed and direction (5 m)", daily_frac(spd_h)),
        ("Hydroacoustic sonar (0 to 20 m bins)", daily_frac(abm_h)),
    ]
    mat = np.vstack([r[1] for r in rows])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
    )
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "fishstral_cov", ["#F1F5F9", "#FDBA74", "#E85D04", "#9A3412"]
    )
    im = ax1.imshow(
        mat,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        extent=[
            mdates.date2num(daily_grid[0]),
            mdates.date2num(daily_grid[-1]) + 1.0,
            len(rows) - 0.5,
            -0.5,
        ],
    )
    ax1.set_yticks(range(len(rows)))
    ax1.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax1.set_title(
        "GIFAS cage sensor and sonar daily availability (2019)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    p_start = mdates.date2num(paired["time_utc"].min())
    p_end = mdates.date2num(paired["time_utc"].max())
    ax1.axvline(
        p_start, color="#0F766E", linestyle="--", linewidth=1.6, label="Paired table window"
    )
    ax1.axvline(p_end, color="#0F766E", linestyle="--", linewidth=1.6)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02)
    cbar.set_label("Daily fraction observed", fontsize=9)

    paired_daily = (
        paired.assign(
            both=(paired["oxygen_observed"] & (paired["n_sonar_samples"] > 0)).astype(float)
        )
        .set_index("time_utc")["both"]
        .resample("1D")
        .mean()
        .reindex(daily_grid)
        .fillna(0.0)
    )
    ax2.fill_between(daily_grid, paired_daily.to_numpy(), color="#0F766E", alpha=0.35)
    ax2.plot(daily_grid, paired_daily.to_numpy(), color="#0F766E", linewidth=1.2)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Paired fraction", fontsize=10)
    ax2.set_xlabel("Date (UTC)", fontsize=10)
    ax2.set_title(
        "Daily share of hours with both measured oxygen (12 m) and valid sonar", fontsize=11, pad=8
    )
    ax2.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    fig.savefig(FIG_COVERAGE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_one_week(paired: pd.DataFrame) -> None:
    """Plot one paired week showing observed oxygen at 12 m alongside fish school depth."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Choose July 8 to July 15, 2019: high paired sonar coverage and a major low oxygen event
    w_start = pd.Timestamp("2019-07-08 00:00:00", tz="UTC")
    w_end = pd.Timestamp("2019-07-15 00:00:00", tz="UTC")
    sub = paired[(paired["time_utc"] >= w_start) & (paired["time_utc"] <= w_end)].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)

    oxy_vals = sub["oxygen_value"].where(sub["oxygen_observed"], np.nan)
    ax1.plot(
        sub["time_utc"], oxy_vals, color="#E85D04", linewidth=1.9, label="Dissolved oxygen at 12 m"
    )
    ax1.axhline(
        LOW_OXYGEN_THRESHOLD_PCT,
        color="#991B1B",
        linestyle="--",
        linewidth=1.2,
        label="Low oxygen threshold (70 pct sat)",
    )
    ax1.fill_between(
        sub["time_utc"],
        oxy_vals,
        LOW_OXYGEN_THRESHOLD_PCT,
        where=(oxy_vals < LOW_OXYGEN_THRESHOLD_PCT),
        color="#FCA5A5",
        alpha=0.35,
    )
    ax1.set_ylabel("Oxygen (pct saturation)", fontsize=10)
    ax1.set_title(
        "One paired week: dissolved oxygen and fish school depth (Jul 8 to Jul 15, 2019)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax1.grid(color="#E2E8F0", linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    depth = sub["school_depth_m"]
    spread = sub["depth_spread_m"]
    ax2.plot(
        sub["time_utc"], depth, color="#0F766E", linewidth=1.8, label="Mean school depth (weighted)"
    )
    ax2.fill_between(
        sub["time_utc"],
        np.clip(depth - spread, 0.0, 20.0),
        np.clip(depth + spread, 0.0, 20.0),
        color="#0F766E",
        alpha=0.18,
        label="Plus or minus one spread (SD)",
    )
    ax2.axhline(
        PROBE_DEPTH_M,
        color="#475569",
        linestyle=":",
        linewidth=1.2,
        label="Oxygen probe depth (12 m)",
    )
    ax2.invert_yaxis()
    ax2.set_ylim(16.0, 0.0)
    ax2.set_ylabel("Depth below surface (m)", fontsize=10)
    ax2.set_xlabel("Time (UTC)", fontsize=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax2.grid(color="#E2E8F0", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.xaxis.set_major_locator(mdates.DayLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    fig.savefig(FIG_ONE_WEEK, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_synthetic_fixture() -> pd.DataFrame:
    """Create a deterministic 30 day hourly synthetic fixture strictly tagged is_synthetic=True."""
    rng = np.random.default_rng(42)
    n_hours = 30 * 24
    time_utc = pd.date_range("2020-01-01 01:00:00", periods=n_hours, freq="1h", tz="UTC")
    hours = np.arange(n_hours, dtype=np.float64)

    # Smooth AR(1) oxygen process with diurnal wave and two low oxygen episodes
    diurnal = 2.8 * np.sin(2.0 * np.pi * (hours - 6.0) / 24.0)
    slow_wave = 5.5 * np.sin(2.0 * np.pi * hours / (24.0 * 9.0))
    dip1 = -24.0 * np.exp(-0.5 * ((hours - 180.0) / 14.0) ** 2)
    dip2 = -22.0 * np.exp(-0.5 * ((hours - 590.0) / 16.0) ** 2)
    noise = rng.normal(0.0, 1.3, size=n_hours)
    oxy = np.clip(92.0 + diurnal + slow_wave + dip1 + dip2 + noise, 35.0, 118.0)

    temp = (
        10.5
        + 1.2 * np.sin(2.0 * np.pi * hours / (24.0 * 14.0))
        + rng.normal(0.0, 0.15, size=n_hours)
    )
    sal = (
        32.2
        + 0.4 * np.cos(2.0 * np.pi * hours / (24.0 * 11.0))
        + rng.normal(0.0, 0.08, size=n_hours)
    )

    # Behavioral signal correlated with oxygen with realistic noise
    school_depth = np.clip(
        6.8
        - 0.06 * (oxy - 90.0)
        + 1.1 * np.sin(2.0 * np.pi * hours / 24.0)
        + rng.normal(0.0, 0.5, size=n_hours),
        1.5,
        13.5,
    )
    depth_spread = np.clip(
        3.2 + 0.4 * np.cos(2.0 * np.pi * hours / 24.0) + rng.normal(0.0, 0.2, size=n_hours),
        0.8,
        6.0,
    )
    upper_share = np.clip(
        0.50 - 0.05 * (school_depth - 6.8) + rng.normal(0.0, 0.04, size=n_hours), 0.05, 0.95
    )

    miss_oxy = rng.random(n_hours) < 0.02
    miss_sonar = rng.random(n_hours) < 0.06

    oxy_vals = np.where(miss_oxy, np.nan, oxy)
    n_oxy = np.where(miss_oxy, 0, 6).astype(np.int64)
    n_sonar = np.where(miss_sonar, 0, 1).astype(np.int64)
    school_depth_vals = np.where(miss_sonar, np.nan, school_depth)
    depth_spread_vals = np.where(miss_sonar, np.nan, depth_spread)
    upper_share_vals = np.where(miss_sonar, np.nan, upper_share)
    sonar_cov = np.where(miss_sonar, 0.0, 1.0)

    flags = []
    for mo, ms in zip(miss_oxy, miss_sonar, strict=True):
        f = ["synthetic_fixture"]
        if mo:
            f.append("missing_oxygen")
        if ms:
            f.append("missing_sonar")
        flags.append(";".join(f))

    df = pd.DataFrame(
        {
            "site_id": "SYNTH_TEST",
            "cage_id": "cage_synth",
            "probe_id": "oxygen_synth_12m",
            "probe_depth_m": 12.0,
            "time_utc": time_utc,
            "available_at_utc": time_utc,
            "oxygen_value": oxy_vals,
            "oxygen_unit": OXYGEN_UNIT,
            "oxygen_observed": ~miss_oxy,
            "temperature_c": temp,
            "salinity": sal,
            "school_depth_m": school_depth_vals,
            "depth_spread_m": depth_spread_vals,
            "upper_share": upper_share_vals,
            "sonar_coverage": sonar_cov,
            "quality_flags": flags,
            "n_oxygen_samples": n_oxy,
            "n_sonar_samples": n_sonar,
            "oxygen_available_at_utc": pd.Series(time_utc).where(~miss_oxy, pd.NaT),
            "sonar_available_at_utc": pd.Series(time_utc).where(~miss_sonar, pd.NaT),
            "oxygen_reconstructed": False,
            "is_synthetic": True,
        }
    )
    out = coerce_paired_dtypes(df)
    validate_paired_dataframe(out, allow_synthetic=True, require_monotonic_time=True)
    return out


def compute_missing_sonar_check(paired: pd.DataFrame) -> dict[str, Any]:
    """Summarize missing sonar rate by daylight proxy and oxygen level."""
    obs = paired[paired["oxygen_observed"]].copy()
    obs["missing_sonar"] = obs["n_sonar_samples"] == 0
    obs["is_day_utc"] = obs["time_utc"].dt.hour.between(6, 18)
    day_rate = float(obs.loc[obs["is_day_utc"], "missing_sonar"].mean())
    night_rate = float(obs.loc[~obs["is_day_utc"], "missing_sonar"].mean())
    oxy_when_present = obs.loc[~obs["missing_sonar"], "oxygen_value"]
    oxy_when_missing = obs.loc[obs["missing_sonar"], "oxygen_value"]
    return {
        "day_missing_rate": day_rate,
        "night_missing_rate": night_rate,
        "oxy_mean_sonar_present": float(oxy_when_present.mean()),
        "oxy_mean_sonar_missing": float(oxy_when_missing.mean()),
        "oxy_median_sonar_present": float(oxy_when_present.median()),
        "oxy_median_sonar_missing": float(oxy_when_missing.median()),
    }


def write_audit_report(
    paired: pd.DataFrame,
    sensor_diag: dict[str, Any],
    sonar_diag: dict[str, Any],
    raw: dict[str, pd.DataFrame],
) -> None:
    """Write reports/audit.md strictly avoiding hyphens or dashes in prose."""
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    oxy_obs = paired[paired["oxygen_observed"]]
    both_obs = paired[paired["oxygen_observed"] & (paired["n_sonar_samples"] > 0)]
    total_hours = int(len(paired))
    obs_oxy_hours = int(len(oxy_obs))
    paired_hours = int(len(both_obs))
    sonar_only_hours = int(((~paired["oxygen_observed"]) & (paired["n_sonar_samples"] > 0)).sum())
    neither_hours = int(((~paired["oxygen_observed"]) & (paired["n_sonar_samples"] == 0)).sum())

    oxy_gaps = compute_gap_summary(paired["oxygen_observed"], paired["time_utc"], min_hours=2)
    sonar_gaps = compute_gap_summary(
        paired["n_sonar_samples"] > 0, paired["time_utc"], min_hours=12
    )
    episodes = compute_low_oxygen_episodes(paired, LOW_OXYGEN_THRESHOLD_PCT)
    miss_diag = compute_missing_sonar_check(paired)

    # Chronological 60/20/20 boundary preview (matches evaluator rule)
    t0 = paired["time_utc"].iloc[0]
    t_end = paired["time_utc"].iloc[-1]
    n_total = len(paired)
    val_start = paired["time_utc"].iloc[int(n_total * 0.6)]
    test_start = paired["time_utc"].iloc[int(n_total * 0.8)]
    test_sub = paired[paired["time_utc"] >= test_start]
    test_oxy_h = int(test_sub["oxygen_observed"].sum())
    test_paired_h = int((test_sub["oxygen_observed"] & (test_sub["n_sonar_samples"] > 0)).sum())

    val_sub = paired[(paired["time_utc"] >= val_start) & (paired["time_utc"] < test_start)]
    val_oxy_h = int(val_sub["oxygen_observed"].sum())
    val_paired_h = int((val_sub["oxygen_observed"] & (val_sub["n_sonar_samples"] > 0)).sum())

    dev_sub = paired[paired["time_utc"] < val_start]
    dev_oxy_h = int(dev_sub["oxygen_observed"].sum())
    dev_paired_h = int((dev_sub["oxygen_observed"] & (dev_sub["n_sonar_samples"] > 0)).sum())

    flag_counts = paired["quality_flags"].str.split(";").explode().value_counts().to_dict()

    oxy_gap_lines = "\n".join(
        f"| {g['hours']} | {g['start_utc']} | {g['end_utc']} |" for g in oxy_gaps[:6]
    )
    sonar_gap_lines = "\n".join(
        f"| {g['hours']} | {g['start_utc']} | {g['end_utc']} |" for g in sonar_gaps[:8]
    )
    ep_lines = "\n".join(
        f"| {e['start_utc']} | {e['end_utc']} | {e['hours']} | {e['min_oxygen_pct']:.1f} | {e['paired_sonar_hours']} |"
        for e in episodes
    )
    flag_lines = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(flag_counts.items()))

    report = f"""# GIFAS Dataset Audit Report

## Provenance and Archive Verification

Real environmental sensor measurements and real hydroacoustic fish distribution observations were retrieved from Zenodo record `{meta["id"]}` (`{meta["doi"]}`), titled "Dataset produced on the GIFAS pilot site as part of the GAIN project". The archive `PrecisionAquaculture.jl-main.zip` (7,384,095 bytes) matches the published MD5 checksum `4bdbebe343ee9c7adda6db874e654a5f` and has SHA256 `1fb99e88b9ff8a5ce06cec5838b5f063db000c00ae530a47b1ddd99978a1ce23`. License is `{meta["metadata"]["license"]["id"]}` (open access, attribution required). All 53 extracted files and the archive itself are inventoried in `data/manifest.csv`.

The repository also contains numerical model products under `norkyst_model/` and gridded atmospheric reanalysis under `weather_data/WeatherData.csv`. Those modeled files are **excluded** from `oxygen_value`, `temperature_c`, and `salinity` in `data/paired.parquet` so that all sensor rows strictly reflect physical in cage probe measurements.

## Overlap Verification and Target Probe Selection

Yes: real in cage dissolved oxygen measurements and real hydroacoustic fish distribution returns exist for the same pilot cage and overlap substantially in time.

| File | Modality | Raw Rows | Depth | Time Span (UTC) | Cadence |
| --- | --- | ---: | --- | --- | --- |
| `cage_sensors/Oxygen_12m.csv` | Measured dissolved oxygen | {sensor_diag["raw_oxygen_rows"]} | 12 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Salinity_6m.csv` | Measured salinity | {len(raw["salinity"])} | 6 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Temperature_3m.csv` | Measured temperature | {len(raw["temperature"])} | 3 m | 2019 May 21 09:00 to 2019 Oct 02 11:50 | ~10 min |
| `cage_sensors/Speed_5m.csv` | Measured current speed | {len(raw["speed"])} | 5 m | 2019 May 02 13:06 to 2019 Jul 17 13:06 | 10 min |
| `cage_sensors/SpeedDirection_5m.csv` | Measured current direction | {len(raw["direction"])} | 5 m | 2019 May 02 13:06 to 2019 Jul 17 13:06 | 10 min |
| `cage_sensors/all-abmdata.csv` | Hydroacoustic fish bins | {sonar_diag["raw_abm_rows"]} | 0 to 20 m | 2019 Feb 20 19:00 to 2019 Oct 31 22:00 | 1 h |

Target selection is frozen before any model evaluation: `site_id = GIFAS`, `cage_id = cage_abm`, `probe_id = oxygen_12m`, `probe_depth_m = 12.0`. Only one dissolved oxygen probe exists in the archive, so selection is unique and unambiguous. The archive does not publish an internal numeric cage identifier.

![Sensor and sonar daily availability](figures/audit_coverage.png)

## Oxygen Unit Confirmation

The raw `Oxygen_12m.csv` header provides only `value` without a unit string. Measured hourly values span {oxy_obs["oxygen_value"].min():.2f} to {oxy_obs["oxygen_value"].max():.2f} (median {oxy_obs["oxygen_value"].median():.2f}, mean {oxy_obs["oxygen_value"].mean():.2f}, 1st percentile {oxy_obs["oxygen_value"].quantile(0.01):.2f}, 99th percentile {oxy_obs["oxygen_value"].quantile(0.99):.2f}). In cold northern Norwegian seawater (7 to 14 C, salinity 31 to 33.5 PSU), 100 percent air saturation corresponds to roughly 8.4 to 9.7 mg/L, whereas spring and summer readings oscillate tightly between 95 and 112. Therefore the unit is unambiguously **percent saturation** (`pct_sat`). All rows in `data/paired.parquet` use `oxygen_unit = pct_sat`.

## Timestamp Alignment, Timezone, and DST Handling

1. Cage environmental CSV files (`Oxygen_12m.csv`, `Salinity_6m.csv`, `Temperature_3m.csv`) carry explicit `+00:00` UTC offsets with exact timestamp equality across all three files (`oxygen == salinity`: {sensor_diag["oxygen_equals_salinity_timestamps"]}, `oxygen == temperature`: {sensor_diag["oxygen_equals_temp_timestamps"]}). Zero duplicate timestamps exist.
2. Minor logging jitter exists in the 10 min cage files: {sensor_diag["raw_seconds_nonzero_rows"]} rows have non zero seconds (e.g., `:19:59` or `:49:59`) and {sensor_diag["raw_minute_off_10m_rows"]} rows drift by plus or minus 1 minute relative to exact 10 min marks. Resampling completed hours with `(time_utc - 1h, time_utc]` (`label="right"`, `closed="right"`) cleanly collects 6 readings per hour for 2,659 of 2,673 observed oxygen hours.
3. `all-abmdata.csv` contains naive local timestamps in `Europe/Oslo` time, verified by `DataDrivenAquaculture/docs/UtilityFunctions_ABM.R` (`tz = "Europe/Oslo"`), `julia_2021.ipynb` (subtracting 2 hours for summer CEST), and the March 31, 2019 spring forward skip (`01:00` jumps directly to `03:00`). Over the May to October paired window, `Europe/Oslo` is strictly CEST (UTC+2). Localizing to `Europe/Oslo` drops {sonar_diag["dropped_dst_nat_rows"]} nonexistent or ambiguous DST row outside the oxygen window (October 27, 2019 at `02:00` local).
4. Crucially, `UtilityFunctions_ABM.R` groups pings from hour `HH:00` through `HH:59:59` under the label `YYYYMMDD_HH` (left labeled). To prevent a 1 hour lookahead leak, we shift the UTC converted ABM hour label forward by 1 hour so `time_utc` represents the **end** of the completed observation hour for both sonar and oxygen. Cross correlation between `oxygen_value` and `school_depth_m` peaks precisely after this `+1h` completed hour alignment (`r = -0.1634` vs `-0.1494` unshifted).
5. `available_at_utc`, `oxygen_available_at_utc`, and `sonar_available_at_utc` are set to `time_utc` (never earlier than the completed hour) and `NaT` for missing modalities. Note that no real network ingestion or logger transmission delay is recorded in the archive; availability delay sensitivity is tested separately by forecasting models (`X+_lag1`, `T2_lag1`).

## Derived Sonar Features and Depth Bin Verification

`all-abmdata.csv` stores echo counts in 20 one meter depth bins labeled `"01"` through `"20"`. Checking against `UtilityFunctions_ABM.R` (`breaks = seq(0, 20), right = FALSE`) confirms bins represent `[0, 1), [1, 2), ..., [19, 20)` m with midpoints `0.5, 1.5, ..., 19.5` m. On all {sonar_diag["all_valid_rows"]} complete rows in the raw file, the recomputed weighted mean matches the archived `AverageDepth` column with median absolute difference {sonar_diag["median_abs_diff_vs_reported_depth_m"]:.4f} m, 95th percentile {sonar_diag["p95_abs_diff_vs_reported_depth_m"]:.4f} m, maximum {sonar_diag["max_abs_diff_vs_reported_depth_m"]:.4f} m, and signed mean difference {sonar_diag["signed_mean_diff_vs_reported_depth_m"]:.4f} m.

Formulas applied strictly on finite non negative bin counts `c_k` (no imputation, no backward filling, no zero filling of missing sonar returns):

| Feature | Definition |
| --- | --- |
| Denominator `W` | Sum of valid bin counts `c_k` across non null bins among `01` through `20` |
| `sonar_coverage` | `n_valid_bins / 20.0` when `n_valid_bins > 0` and `W > 0`, otherwise `0.0` |
| `school_depth_m` | `sum(d_k * c_k) / W`, where `d_k = k - 0.5` m; `NaN` when sonar is absent |
| `depth_spread_m` | `sqrt(sum(c_k * (d_k - school_depth_m)^2) / W)`; `NaN` when sonar is absent |
| `upper_share` | Share of valid acoustic count in upper 6 m (bins `01` through `06`, `[0, 6)` m); `NaN` when sonar is absent |
| `n_sonar_samples` | `1` when an hourly ABM row contains valid positive acoustic counts, `0` otherwise (raw ping counts are not included in the archive) |

Upstream R heuristics in `UtilityFunctions_ABM.R` had already set individual bin cells exceeding 15,000 counts to `NA` and masked entire hours with `AverageDepth > 11` m to `NA`. Within the paired table window, {sonar_diag["partial_bin_rows"]} total raw rows across the archive have partial bins (some bins masked above 15,000 while remaining bins remain valid).

## Paired Table Summary and Chronological Split Preview

| Metric | Value |
| --- | ---: |
| Paired table span (`time_utc`) | {t0.strftime("%Y %b %d %H:%M UTC")} to {t_end.strftime("%Y %b %d %H:%M UTC")} |
| Total hourly rows | {total_hours} |
| Observed oxygen hours (`oxygen_observed = True`) | {obs_oxy_hours} ({100.0 * obs_oxy_hours / total_hours:.1f} pct) |
| Paired oxygen and sonar hours | {paired_hours} ({100.0 * paired_hours / total_hours:.1f} pct of all hours, {100.0 * paired_hours / obs_oxy_hours:.1f} pct of oxygen hours) |
| Sonar only hours (missing oxygen) | {sonar_only_hours} |
| Neither oxygen nor sonar | {neither_hours} |
| Reconstructed oxygen rows (`oxygen_reconstructed = True`) | 0 |
| Synthetic rows (`is_synthetic = True`) | 0 |
| Oxygen range (hourly mean, `pct_sat`) | {oxy_obs["oxygen_value"].min():.2f} to {oxy_obs["oxygen_value"].max():.2f} |
| Oxygen quartiles (25 / 50 / 75 pct, `pct_sat`) | {oxy_obs["oxygen_value"].quantile(0.25):.2f} / {oxy_obs["oxygen_value"].median():.2f} / {oxy_obs["oxygen_value"].quantile(0.75):.2f} |

Chronological 60 / 20 / 20 split boundaries preview:

| Split | Start (UTC) | Total Hours | Observed Oxygen Hours | Paired Sonar Hours |
| --- | --- | ---: | ---: | ---: |
| `dev` (60 pct) | {t0.strftime("%Y %b %d %H:%M")} | {len(dev_sub)} | {dev_oxy_h} | {dev_paired_h} |
| `val` (20 pct) | {val_start.strftime("%Y %b %d %H:%M")} | {len(val_sub)} | {val_oxy_h} | {val_paired_h} |
| `test` (20 pct) | {test_start.strftime("%Y %b %d %H:%M")} | {len(test_sub)} | {test_oxy_h} | {test_paired_h} |

Important split caveat: the longest oxygen outage (434 hours, September 12 to September 30, 2019) falls inside the final 20 percent `test` split, leaving {test_oxy_h} observed oxygen hours ({test_paired_h} paired with sonar) for final test scoring.

![One paired week of dissolved oxygen and school depth](figures/audit_one_week.png)

## Gaps and Missingness Diagnostics

Longest dissolved oxygen gaps (2 hours or longer):

| Hours Missing | Start (UTC) | End (UTC) |
| ---: | --- | --- |
{oxy_gap_lines}

Longest sonar gaps inside the paired window (12 hours or longer):

| Hours Missing | Start (UTC) | End (UTC) |
| ---: | --- | --- |
{sonar_gap_lines}

Preliminary missing sonar diagnostic over observed oxygen hours:
* Daylight proxy (06:00 to 18:00 UTC) missing sonar rate: {100.0 * miss_diag["day_missing_rate"]:.1f} percent.
* Night proxy (19:00 to 05:00 UTC) missing sonar rate: {100.0 * miss_diag["night_missing_rate"]:.1f} percent.
* Mean (median) oxygen when sonar is present: {miss_diag["oxy_mean_sonar_present"]:.2f} ({miss_diag["oxy_median_sonar_present"]:.2f}) `pct_sat`.
* Mean (median) oxygen when sonar is missing: {miss_diag["oxy_mean_sonar_missing"]:.2f} ({miss_diag["oxy_median_sonar_missing"]:.2f}) `pct_sat`.

Note that at 67 degrees north in May through July, UTC hour is only a crude proxy for light because polar daylight extends across nearly all 24 hours. The sonar sensor has no usable data before June 7, 2019 and experiences multi day block outages rather than isolated single hour dropouts.

## Low Oxygen Episodes (Threshold Below 70 pct Saturation)

Using a declared pilot warning threshold of **70.0 percent saturation** (a common Atlantic salmon welfare caution boundary; `dev` and `val` quantile thresholds may also be configured independently by the evaluator), there are **{len(episodes)}** contiguous hourly episodes spanning **{sum(e["hours"] for e in episodes)}** observed hours:

| Start (UTC) | End (UTC) | Hours | Min Oxygen (pct sat) | Paired Sonar Hours |
| --- | --- | ---: | ---: | ---: |
{ep_lines}

Notice that the most severe low oxygen episodes occur in mid July 2019 (minimum 30.4 percent saturation) and late August 2019 (minimum 35.5 percent saturation), with no episodes below 70 percent saturation inside the September 5 to October 2 test slice.

## Sensor Anomalies, Quality Flags, and Caveats

1. **August 25 to August 27, 2019 maintenance or air exposure event:** At `2019-08-25 08:30 UTC`, raw `Salinity_6m` plunged abruptly from 31.68 PSU to 0.25 PSU (reaching 0.008 PSU). Simultaneously `Temperature_3m` rose to 19.1 C (air temperature) and `Oxygen_12m` drifted to roughly 99.6 percent. Immediately upon resubmersion at `2019-08-27 08:20 UTC`, `Oxygen_12m` spiked to 166.15 percent before decaying back toward 103 percent over two hours. Raw `salinity` values below 25 PSU ({sensor_diag["raw_salinity_lt_25_rows"]} ten minute rows, matching the original authors' notebook) are masked to `NaN` in `data/paired.parquet`, while observed oxygen rows remain retained and flagged with `salinity_lt_25_masked`, `oxygen_spike_gt_120_pct`, `temp_spike_gt_17_c`, and `sensor_air_exposure_suspect` so downstream sensitivity checks can inspect or exclude them transparently.
2. **July 23 and July 25, 2019 brief salinity drops:** One reading on July 23 (`0.047 PSU`, temperature `24.39 C`) and eleven readings on July 25 (`0.031 to 0.047 PSU`) are similarly masked to `NaN` and flagged.
3. **Current speed unit label quirk:** `Speed_5m.csv` labels its column `RCM-currentspeed_m/s`, yet values have median 6.05 and maximum 56.13, consistent with cm/s rather than m/s. It is excluded from the core paired table because coverage stops on July 17, 2019.
4. **No explicit sensor change log:** The Zenodo archive contains no maintenance or recalibration log. The 18 day September gap ends with a single `121.65` percent oxygen reading at `2019-09-30 10:49:59 UTC`, consistent with possible sensor servicing or replacement during the outage.
5. **Single probe depth vs school depth:** Dissolved oxygen is measured at a single fixed depth (12 m), temperature at 3 m, and salinity at 6 m. Vertical gradients within the net pen are not directly measured.

Hourly quality flag counts across all {total_hours} rows:

| Flag | Hours |
| --- | ---: |
{flag_lines}

## Synthetic Test Fixture

A deterministic 30 day hourly fixture (`720` rows, seed `42`) is saved at `data/fixtures/synthetic_paired.parquet` strictly for automated schema, evaluator, and causal leakage unit tests. Every row is explicitly tagged `is_synthetic = True` and must never enter benchmark results, reports, or web exports.
"""
    AUDIT_MD_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD_OUT.write_text(report, encoding="utf-8")


def main() -> int:
    raw = load_raw_sensors()
    sonar, sonar_diag = derive_sonar_metrics(raw["abm"])
    sensors, sensor_diag = aggregate_hourly_sensors(raw)
    paired = build_paired_dataframe(sensors, sonar)

    PAIRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    paired.to_parquet(PAIRED_OUT, index=False)

    synth = generate_synthetic_fixture()
    SYNTHETIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    synth.to_parquet(SYNTHETIC_OUT, index=False)

    plot_coverage(raw, paired)
    plot_one_week(paired)
    write_audit_report(paired, sensor_diag, sonar_diag, raw)

    # Read back and verify strictly with assertions
    reloaded = pd.read_parquet(PAIRED_OUT)
    validate_paired_dataframe(reloaded, allow_synthetic=False, require_monotonic_time=True)
    assert not reloaded["is_synthetic"].any()
    assert not reloaded["oxygen_reconstructed"].any()
    assert set(reloaded["oxygen_unit"].unique()) == {"pct_sat"}
    assert (reloaded.loc[reloaded["n_sonar_samples"] == 0, "school_depth_m"].isna()).all()
    assert (reloaded.loc[reloaded["n_sonar_samples"] == 0, "depth_spread_m"].isna()).all()
    assert (reloaded.loc[reloaded["n_sonar_samples"] == 0, "upper_share"].isna()).all()

    reloaded_synth = pd.read_parquet(SYNTHETIC_OUT)
    validate_paired_dataframe(reloaded_synth, allow_synthetic=True, require_monotonic_time=True)
    assert len(reloaded_synth) == 720
    assert reloaded_synth["is_synthetic"].all()

    paired_sonar_h = int((reloaded["oxygen_observed"] & (reloaded["n_sonar_samples"] > 0)).sum())
    print(f"Saved {PAIRED_OUT.relative_to(REPO_ROOT)}: {len(reloaded)} rows")
    print(f"  probe_id={PROBE_ID} depth={PROBE_DEPTH_M}m unit={OXYGEN_UNIT}")
    print(f"  span={reloaded['time_utc'].min()} .. {reloaded['time_utc'].max()}")
    print(f"  oxygen_observed_hours={int(reloaded['oxygen_observed'].sum())}")
    print(f"  sonar_present_hours={int((reloaded['n_sonar_samples'] > 0).sum())}")
    print(f"  paired_oxygen_and_sonar_hours={paired_sonar_h}")
    print(
        f"  ABM vs AverageDepth median |diff|={sonar_diag['median_abs_diff_vs_reported_depth_m']:.4f} m"
    )
    print(
        f"Saved {SYNTHETIC_OUT.relative_to(REPO_ROOT)}: {len(reloaded_synth)} rows (is_synthetic=True)"
    )
    print(f"Saved {FIG_COVERAGE.relative_to(REPO_ROOT)}")
    print(f"Saved {FIG_ONE_WEEK.relative_to(REPO_ROOT)}")
    print(f"Saved {AUDIT_MD_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
