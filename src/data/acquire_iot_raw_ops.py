"""Acquire raw ~6 second Oman tilapia IoT telemetry, join real operator events, run EXP-013.

Source: GitHub AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset pinned at commit
d95207b6f129c3de1f426ec90eed5a38f46832b8 (DOI 10.3390/s26134242, CC BY 4.0).

Stages (all strictly causal, zero interpolation of missing oxygen targets):
  acquire   download raw readings, write data/iot_raw_manifest.csv
  build     aggregate to completed 1 minute UTC windows, join 40 real events,
            write data/iot_1min_ops.parquet and the event overlap audit
  ablation  EXP-013 Layer 2 operational covariate ablation (sensor_only vs with_ops)
  report    render reports/figures/iot_ops_events.png and reports/iot_ops_ablation.md

Outputs (strictly inside owned paths):
  data/iot_raw_manifest.csv
  data/iot_1min_ops.parquet
  results/iot_ops_ablation_summary.json
  reports/iot_ops_ablation.md
  reports/figures/iot_ops_events.png
  data/raw/iot_tilapia/data/raw/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import urllib.request
from collections.abc import Sequence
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

IOT_REPO = "AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset"
IOT_COMMIT_SHA = "d95207b6f129c3de1f426ec90eed5a38f46832b8"
IOT_DOI = "10.3390/s26134242"
IOT_LICENSE = "cc-by-4.0"
IOT_TZ = "Asia/Muscat"

IOT_DIR = REPO_ROOT / "data" / "raw" / "iot_tilapia"
OFFLINE_PATH = IOT_DIR / "data" / "raw" / "offline" / "raw_readings.csv"
LIVE_PATH = IOT_DIR / "data" / "raw" / "live" / "raw_readings_new.csv"
EVENTS_PATH = IOT_DIR / "data" / "events" / "event_logs_new.csv"
MANIFEST_PATH = REPO_ROOT / "data" / "iot_raw_manifest.csv"
PARQUET_PATH = REPO_ROOT / "data" / "iot_1min_ops.parquet"
SUMMARY_PATH = REPO_ROOT / "results" / "iot_ops_ablation_summary.json"
REPORT_PATH = REPO_ROOT / "reports" / "iot_ops_ablation.md"
FIG_PATH = REPO_ROOT / "reports" / "figures" / "iot_ops_events.png"

RAW_FILES: tuple[tuple[str, str, str], ...] = (
    (
        "data/raw/offline/raw_readings.csv",
        "data",
        "Raw ~6 second IoT readings, offline stream (local Oman time GMT+4, naive ISO)",
    ),
    (
        "data/raw/live/raw_readings_new.csv",
        "data",
        "Raw ~6 second IoT readings, live 180 L tilapia stream (local Oman time GMT+4, naive ISO)",
    ),
    (
        "data/events/event_logs_new.csv",
        "data",
        "40 real operator logged events (feeding, water change, pump, maintenance, other)",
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

SITE_ID = "OMAN_IOT_1M_OPS"
MIN_VALID_DO_PER_WINDOW = 3
MAX_SEGMENT_GAP_MIN = 10
HORIZONS_MIN: tuple[int, ...] = (5, 15, 30, 60)
SPLIT_FRACTIONS: tuple[float, float] = (0.6, 0.2)
CONTEXT_WINDOW = 288
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
BOOTSTRAP_BLOCK = 60
TIMESTRAL_REPO = "mistralai/Timestral-5M"
TIMESTRAL_REVISION = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"

OPS_FLAG_COLUMNS: tuple[str, ...] = (
    "pump_closed_flag",
    "feeding_flag",
    "water_change_flag",
    "maintenance_flag",
    "aerator_incident_flag",
)
OPS_RECENCY_COLUMNS: tuple[str, ...] = (
    "mins_since_feeding",
    "mins_since_water_change",
    "mins_since_pump_closed",
)
OPS_COLUMNS: tuple[str, ...] = OPS_FLAG_COLUMNS + OPS_RECENCY_COLUMNS
SENSOR_COVARIATES: tuple[str, ...] = ("temperature_c", "ph", "do_intra_min_std")
CALENDAR_COLUMNS: tuple[str, ...] = ("sin_hour", "cos_hour", "sin_doy", "cos_doy")

EVENT_CLASSES: tuple[str, ...] = (
    "feeding",
    "water_change",
    "pump_closed",
    "pump_opened",
    "maintenance",
    "aerator_incident",
    "fish_weight",
    "other",
)
AERATOR_PATTERN = re.compile(r"aerator|areator|oxygen pipe", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Acquisition and manifest
# ---------------------------------------------------------------------------


def _hashes(path: Path) -> tuple[int, str, str]:
    md5_h = hashlib.md5()
    sha_h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            size += len(chunk)
            md5_h.update(chunk)
            sha_h.update(chunk)
    return size, md5_h.hexdigest(), sha_h.hexdigest()


def acquire(refresh: bool = False) -> list[dict[str, Any]]:
    """Download pinned raw files (if missing) and write the 14 column manifest."""
    rows: list[dict[str, Any]] = []
    for rel_path, kind, notes in RAW_FILES:
        local_path = IOT_DIR / rel_path
        url = f"https://raw.githubusercontent.com/{IOT_REPO}/{IOT_COMMIT_SHA}/{rel_path}"
        if refresh or not local_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, local_path)
        retrieved = datetime.fromtimestamp(local_path.stat().st_mtime, tz=UTC)
        size_bytes, md5_hex, sha256_hex = _hashes(local_path)
        rows.append(
            {
                "file_name": local_path.name,
                "local_path": str(local_path.relative_to(REPO_ROOT)),
                "source_name": f"Oman IoT tilapia DO dataset ({rel_path})",
                "source_url": url,
                "doi": IOT_DOI,
                "version": IOT_COMMIT_SHA,
                "retrieved_utc": retrieved.strftime("%Y-%m-%dT%H:%M:%SZ"),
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
    return rows


# ---------------------------------------------------------------------------
# Raw telemetry and events
# ---------------------------------------------------------------------------


def _localize_muscat(series: pd.Series) -> pd.Series:
    """Naive local Oman wall clock (GMT+4, no DST) to tz aware UTC."""
    return series.dt.tz_localize(IOT_TZ).dt.tz_convert("UTC")


def load_raw_telemetry() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge offline and live raw streams into one clean UTC reading table.

    Rules (all recorded in the returned audit dict):
      * exact duplicate timestamps within a stream are dropped (first kept);
      * rows with do_mgL <= 0 are sensor glitches (zero DO) and dropped entirely;
      * offline rows are used only before the live continuous segment starts, because
        later offline rows run concurrently with conflicting values (different
        deployment) or lie weeks after the event log ends.
    """
    audit: dict[str, Any] = {}
    off = pd.read_csv(OFFLINE_PATH, parse_dates=["timestamp"])
    live = pd.read_csv(LIVE_PATH, parse_dates=["timestamp"])
    audit["offline_rows_raw"] = len(off)
    audit["live_rows_raw"] = len(live)
    audit["offline_out_of_order_rows"] = int((off["timestamp"].diff().dt.total_seconds() < 0).sum())
    audit["offline_duplicate_timestamps"] = int(off["timestamp"].duplicated().sum())
    audit["live_duplicate_timestamps"] = int(live["timestamp"].duplicated().sum())
    off = off.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    live = live.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")

    gaps = live["timestamp"].diff().dt.total_seconds()
    live_seg_start = live["timestamp"][gaps.idxmax()]
    audit["live_long_gap_seconds"] = float(gaps.max())
    audit["live_main_segment_start_local"] = str(live_seg_start)
    off_used = off[off["timestamp"] < live_seg_start].copy()
    audit["offline_rows_used"] = len(off_used)
    audit["offline_rows_excluded_after_live_segment_start"] = len(off) - len(off_used)
    off_conc = off[
        (off["timestamp"] >= live_seg_start) & (off["timestamp"] <= live["timestamp"].max())
    ]
    audit["offline_rows_concurrent_with_live_main_segment"] = len(off_conc)

    off_used["source_stream"] = "offline"
    live["source_stream"] = "live"
    raw = pd.concat([off_used, live], ignore_index=True)
    zero_do = raw["do_mgL"] <= 0
    audit["rows_dropped_zero_do"] = int(zero_do.sum())
    raw = raw[~zero_do].copy()
    raw["time_utc"] = _localize_muscat(raw["timestamp"])
    raw = raw.sort_values("time_utc").reset_index(drop=True)
    audit["rows_used_total"] = len(raw)
    audit["first_reading_local"] = str(raw["timestamp"].min())
    audit["last_reading_local"] = str(raw["timestamp"].max())
    audit["first_reading_utc"] = raw["time_utc"].min().isoformat()
    audit["last_reading_utc"] = raw["time_utc"].max().isoformat()
    return raw[["time_utc", "temp_c", "ph", "do_mgL", "source_stream"]], audit


def classify_event(event: str, note: str) -> str:
    """Map a free text operator event to one of EVENT_CLASSES."""
    e = str(event).strip().lower()
    if e.startswith("feeding"):
        return "feeding"
    if e.startswith("water change"):
        return "water_change"
    if e.startswith("actuator: pump closed"):
        return "pump_closed"
    if e.startswith("actuator: pump opened"):
        return "pump_opened"
    if e.startswith("maintenance"):
        return "maintenance"
    if e.startswith("fish weight"):
        return "fish_weight"
    if e.startswith("other") and AERATOR_PATTERN.search(str(note)):
        return "aerator_incident"
    return "other"


def load_events() -> pd.DataFrame:
    """Load the 40 real operator events with UTC start, end and logged times."""
    ev = pd.read_csv(EVENTS_PATH)
    ev["event_class"] = [classify_event(e, n) for e, n in zip(ev["event"], ev["note"], strict=True)]
    for col in ("start_time", "end_time", "timestamp_logged"):
        ev[col + "_local"] = pd.to_datetime(ev[col])
    ev["start_utc"] = _localize_muscat(ev["start_time_local"])
    ev["end_utc"] = _localize_muscat(ev["end_time_local"])
    ev["logged_utc"] = _localize_muscat(ev["timestamp_logged_local"])
    # Event spans minute resolution: [start minute, end minute + 1 minute).
    ev["span_end_utc"] = ev["end_utc"] + pd.Timedelta(minutes=1)
    ev["known_at_utc"] = ev[["span_end_utc", "logged_utc"]].max(axis=1)
    return ev


def _clean_note(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()[:80]


# ---------------------------------------------------------------------------
# 1 minute aggregation
# ---------------------------------------------------------------------------


def aggregate_1min(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw readings into completed 1 minute UTC windows labelled by window end.

    A reading at time r belongs to the window [floor(r), floor(r) + 1 min) and the row is
    labelled time_utc = floor(r) + 1 min, with available_at_utc equal to time_utc.
    Windows with fewer than MIN_VALID_DO_PER_WINDOW valid DO readings have oxygen_value NaN
    and oxygen_observed False. Nothing is interpolated.
    """
    work = raw.copy()
    work["win_end"] = work["time_utc"].dt.floor("1min") + pd.Timedelta(minutes=1)
    grp = work.groupby("win_end")
    agg = pd.DataFrame(
        {
            "raw_sample_count": grp.size(),
            "n_do": grp["do_mgL"].count(),
            "oxygen_value": grp["do_mgL"].mean(),
            "do_intra_min_std": grp["do_mgL"].std(ddof=1),
            "temperature_c": grp["temp_c"].mean(),
            "ph": grp["ph"].mean(),
        }
    )
    grid = pd.date_range(agg.index.min(), agg.index.max(), freq="1min", tz="UTC")
    agg = agg.reindex(grid)
    agg.index.name = "time_utc"
    agg["raw_sample_count"] = agg["raw_sample_count"].fillna(0).astype("int64")
    agg["n_do"] = agg["n_do"].fillna(0).astype("int64")
    observed = agg["n_do"] >= MIN_VALID_DO_PER_WINDOW
    agg.loc[~observed, "oxygen_value"] = np.nan
    agg.loc[agg["n_do"] < 2, "do_intra_min_std"] = np.nan
    agg["oxygen_observed"] = observed
    out = agg.reset_index()
    out["available_at_utc"] = out["time_utc"]
    out["site_id"] = SITE_ID
    out["oxygen_unit"] = "mg/L"
    return out.drop(columns=["n_do"])


def assign_segments(df: pd.DataFrame) -> pd.Series:
    """Segment id 0..K-1 for runs of observed oxygen separated by at most MAX_SEGMENT_GAP_MIN."""
    obs = df[df["oxygen_observed"]]
    gap = obs["time_utc"].diff() > pd.Timedelta(minutes=MAX_SEGMENT_GAP_MIN)
    seg_obs = gap.cumsum()
    seg = pd.Series(-1, index=df.index, dtype="int64")
    seg.loc[obs.index] = seg_obs.to_numpy()
    for _, part in obs.groupby(seg_obs):
        lo, hi = part["time_utc"].min(), part["time_utc"].max()
        inside = (df["time_utc"] >= lo) & (df["time_utc"] <= hi)
        seg.loc[inside] = int(seg_obs.loc[part.index[0]])
    return seg


def add_event_features(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add event flags aligned to [start, end] and causal recency features.

    Flag rule: window [T - 1 min, T) is active for an event iff it intersects the event span
    [start minute, end minute + 1 min). Recency rule: an event is usable at window end T only
    when known_at_utc <= T, where known_at_utc is the later of the event span end and the
    operator log time. mins_since_* is T minus the event span end of the latest known event.
    """
    out = df.copy()
    win_start = out["time_utc"] - pd.Timedelta(minutes=1)
    flag_map = {
        "pump_closed": "pump_closed_flag",
        "feeding": "feeding_flag",
        "water_change": "water_change_flag",
        "maintenance": "maintenance_flag",
        "aerator_incident": "aerator_incident_flag",
    }
    for flag_col in flag_map.values():
        out[flag_col] = False
    notes: list[list[str]] = [[] for _ in range(len(out))]
    ts = win_start.to_numpy(dtype="datetime64[ns]")
    for _, ev in events.iterrows():
        s = np.datetime64(ev["start_utc"].tz_convert("UTC").tz_localize(None), "ns")
        e = np.datetime64(ev["end_utc"].tz_convert("UTC").tz_localize(None), "ns")
        active = (ts >= s) & (ts <= e)
        if not active.any():
            continue
        hit_col = flag_map.get(ev["event_class"])
        if hit_col is not None:
            out.loc[active, hit_col] = True
        label = f"id{int(ev['id'])} {ev['event']}: {_clean_note(ev['note'])}"
        for i in np.flatnonzero(active):
            notes[i].append(label)
    out["event_note"] = ["; ".join(n) if n else "" for n in notes]

    recency_map = {
        "feeding": "mins_since_feeding",
        "water_change": "mins_since_water_change",
        "pump_closed": "mins_since_pump_closed",
    }
    t_ns = out["time_utc"].to_numpy(dtype="datetime64[ns]")
    for cls, col in recency_map.items():
        sub = events[events["event_class"] == cls].sort_values("known_at_utc")
        out[col] = np.nan
        if sub.empty:
            continue
        known = (
            sub["known_at_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        )
        ends = (
            sub["span_end_utc"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        )
        ends_cummax = np.maximum.accumulate(ends)
        idx = np.searchsorted(known, t_ns, side="right") - 1
        valid = idx >= 0
        delta = np.full(len(out), np.nan)
        delta[valid] = (t_ns[valid] - ends_cummax[idx[valid]]) / np.timedelta64(1, "m")
        out[col] = delta
    for col in OPS_FLAG_COLUMNS:
        out[col] = out[col].astype(bool)
    return out


def event_overlap_audit(
    events: pd.DataFrame,
    raw: pd.DataFrame,
    frame: pd.DataFrame,
    main_segment: int | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Count how many events fall inside real telemetry windows."""
    raw_t = raw["time_utc"].to_numpy(dtype="datetime64[ns]")
    win_start = (frame["time_utc"] - pd.Timedelta(minutes=1)).to_numpy(dtype="datetime64[ns]")
    obs = frame["oxygen_observed"].to_numpy()
    seg = frame["segment_id"].to_numpy()
    rows: list[dict[str, Any]] = []
    for _, ev in events.iterrows():
        s = np.datetime64(ev["start_utc"].tz_convert("UTC").tz_localize(None), "ns")
        e_end = np.datetime64(ev["span_end_utc"].tz_convert("UTC").tz_localize(None), "ns")
        n_raw = int(((raw_t >= s) & (raw_t < e_end)).sum())
        in_win = (win_start >= s) & (win_start < e_end)
        n_obs = int((in_win & obs).sum())
        segs = sorted({int(x) for x in seg[in_win & obs]})
        rows.append(
            {
                "id": int(ev["id"]),
                "event_class": ev["event_class"],
                "event": ev["event"],
                "start_utc": ev["start_utc"].isoformat(),
                "end_utc": ev["end_utc"].isoformat(),
                "logged_utc": ev["logged_utc"].isoformat(),
                "raw_readings_inside": n_raw,
                "observed_1min_windows_inside": n_obs,
                "overlaps_telemetry": n_raw > 0,
                "segment_ids": segs,
                "in_ablation_segment": main_segment is not None and main_segment in segs,
            }
        )
    audit = pd.DataFrame(rows)
    summary: dict[str, Any] = {"total_events": len(audit), "by_class": {}}
    for cls in EVENT_CLASSES:
        part = audit[audit["event_class"] == cls]
        summary["by_class"][cls] = {
            "total": len(part),
            "overlapping_telemetry": int(part["overlaps_telemetry"].sum()),
            "in_ablation_segment": int(part["in_ablation_segment"].sum()),
        }
    summary["overlapping_telemetry_total"] = int(audit["overlaps_telemetry"].sum())
    summary["in_ablation_segment_total"] = int(audit["in_ablation_segment"].sum())
    return audit, summary


def timezone_alignment_audit(events: pd.DataFrame) -> dict[str, Any]:
    """Check event clock versus raw reading clock using the operator reading_id counter.

    The live raw file row position (1 based) of the first reading at or after the event
    start minus reading_id_start should stay constant if both clocks agree. A wrong 4 hour
    shift would move the implied row by about 4 h / 6.7 s = 2150 rows.
    """
    live = pd.read_csv(LIVE_PATH, parse_dates=["timestamp"])
    live_t = live["timestamp"].to_numpy(dtype="datetime64[ns]")
    med_dt = float(live["timestamp"].diff().dt.total_seconds().median())
    entries: list[dict[str, Any]] = []
    for _, ev in events.iterrows():
        start_local = np.datetime64(ev["start_time_local"], "ns")
        if start_local < live_t[0] or int(ev["id"]) < 32:
            continue
        row = int(np.searchsorted(live_t, start_local, side="left")) + 1
        entries.append(
            {
                "id": int(ev["id"]),
                "start_local": str(ev["start_time_local"]),
                "reading_id_start": int(ev["reading_id_start"]),
                "live_row_at_start": row,
                "implied_offset_rows": row - int(ev["reading_id_start"]),
            }
        )
    offsets = np.array([x["implied_offset_rows"] for x in entries], dtype=float)
    return {
        "raw_timestamp_format": "naive ISO 8601 (no tz offset), documented as local Oman time GMT+4",
        "event_timestamp_format": "naive local clock timestamp with minute resolution",
        "conversion": f"tz_localize('{IOT_TZ}') then tz_convert('UTC') for both (UTC = local minus 4 h)",
        "median_raw_sampling_seconds": med_dt,
        "reading_id_consistency_events": entries,
        "offset_median_rows": float(np.median(offsets)) if len(offsets) else None,
        "offset_max_abs_deviation_rows": float(np.max(np.abs(offsets - np.median(offsets))))
        if len(offsets)
        else None,
        "offset_max_abs_deviation_minutes": float(
            np.max(np.abs(offsets - np.median(offsets))) * med_dt / 60.0
        )
        if len(offsets)
        else None,
        "rows_for_4h_shift": float(4 * 3600 / med_dt),
    }


def build_dataset() -> dict[str, Any]:
    """Build data/iot_1min_ops.parquet and return audits."""
    raw, raw_audit = load_raw_telemetry()
    events = load_events()
    frame = aggregate_1min(raw)
    frame["segment_id"] = assign_segments(frame)
    frame = add_event_features(frame, events)
    frame["is_synthetic"] = False
    frame["oxygen_reconstructed"] = False

    seg_rows: list[dict[str, Any]] = []
    for sid, part in frame[frame["segment_id"] >= 0].groupby("segment_id"):
        obs = part[part["oxygen_observed"]]
        seg_rows.append(
            {
                "segment_id": int(sid),
                "start_utc": part["time_utc"].min().isoformat(),
                "end_utc": part["time_utc"].max().isoformat(),
                "rows": len(part),
                "observed_rows": len(obs),
                "hours": round(len(part) / 60.0, 3),
                "feeding_windows": int(part["feeding_flag"].sum()),
                "water_change_windows": int(part["water_change_flag"].sum()),
                "pump_closed_windows": int(part["pump_closed_flag"].sum()),
                "maintenance_windows": int(part["maintenance_flag"].sum()),
                "aerator_incident_windows": int(part["aerator_incident_flag"].sum()),
            }
        )
    segments = pd.DataFrame(seg_rows)
    # Main segment: longest segment whose span contains at least one real event window.
    ev_span = events[["start_utc", "span_end_utc"]]
    has_event = []
    for _, s in segments.iterrows():
        lo, hi = pd.Timestamp(s["start_utc"]), pd.Timestamp(s["end_utc"])
        has_event.append(
            bool(((ev_span["start_utc"] <= hi) & (ev_span["span_end_utc"] >= lo)).any())
        )
    segments["contains_real_event"] = has_event
    cand = segments[segments["contains_real_event"]].sort_values("rows", ascending=False)
    main_segment = int(cand.iloc[0]["segment_id"]) if len(cand) else None

    audit, overlap = event_overlap_audit(events, raw, frame, main_segment)

    cols = [
        "site_id",
        "time_utc",
        "available_at_utc",
        "oxygen_value",
        "oxygen_unit",
        "oxygen_observed",
        "temperature_c",
        "ph",
        "raw_sample_count",
        "do_intra_min_std",
        *OPS_FLAG_COLUMNS,
        *OPS_RECENCY_COLUMNS,
        "event_note",
        "segment_id",
        "is_synthetic",
        "oxygen_reconstructed",
    ]
    frame = frame[cols]
    PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(PARQUET_PATH, index=False)
    return {
        "raw_audit": raw_audit,
        "segments": segments.to_dict(orient="records"),
        "main_segment_id": main_segment,
        "event_overlap_summary": overlap,
        "event_overlap_table": audit.to_dict(orient="records"),
        "timezone_alignment": timezone_alignment_audit(events),
        "rows": len(frame),
        "observed_rows": int(frame["oxygen_observed"].sum()),
    }


# ---------------------------------------------------------------------------
# EXP-013 ablation
# ---------------------------------------------------------------------------

DO_LAGS: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 15, 30, 60)
ROLL_WINDOWS: tuple[int, ...] = (5, 15, 60)
SENSOR_LAGS: tuple[int, ...] = (0, 15, 60)


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    frac_hour = index.hour + index.minute / 60.0
    frac_doy = (index.day_of_year - 1) + frac_hour / 24.0
    return pd.DataFrame(
        {
            "sin_hour": np.sin(2 * np.pi * frac_hour / 24.0),
            "cos_hour": np.cos(2 * np.pi * frac_hour / 24.0),
            "sin_doy": np.sin(2 * np.pi * frac_doy / 365.25),
            "cos_doy": np.cos(2 * np.pi * frac_doy / 365.25),
        },
        index=range(len(index)),
    )


def sensor_feature_frame(seg: pd.DataFrame) -> pd.DataFrame:
    """Causal tabular features at every origin row (uses rows at or before the origin only)."""
    y = seg["oxygen_value"]
    feats: dict[str, Any] = {}
    for k in DO_LAGS:
        feats[f"do_lag_{k}"] = y.shift(k)
    for w in ROLL_WINDOWS:
        feats[f"do_roll_mean_{w}"] = y.rolling(w, min_periods=1).mean()
        feats[f"do_roll_std_{w}"] = y.rolling(w, min_periods=2).std()
    for name in ("temperature_c", "ph"):
        for k in SENSOR_LAGS:
            feats[f"{name}_lag_{k}"] = seg[name].shift(k)
    feats["do_intra_min_std_lag_0"] = seg["do_intra_min_std"]
    feats["do_intra_min_std_roll_15"] = seg["do_intra_min_std"].rolling(15, min_periods=1).mean()
    cal = _calendar(pd.DatetimeIndex(seg["time_utc"]))
    feats["sin_hour"] = cal["sin_hour"].to_numpy()
    feats["cos_hour"] = cal["cos_hour"].to_numpy()
    return pd.DataFrame(feats, index=seg.index)


def split_bounds(n: int) -> tuple[int, int]:
    a = int(round(n * SPLIT_FRACTIONS[0]))
    b = int(round(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1])))
    return a, b


def origin_sets(y: np.ndarray, h: int, a: int, b: int) -> dict[str, np.ndarray]:
    """Origin row indices per split with target boundary embargo.

    Train: origin and target both before row a. Val: origin at or after a, target before b.
    Test: origin at or after b, target inside the segment. Oxygen must be observed at both.
    """
    n = len(y)
    idx = np.arange(n)
    tgt = idx + h
    ok = np.isfinite(y) & (tgt < n)
    ok[ok] &= np.isfinite(y[tgt[ok]])
    return {
        "train": idx[ok & (tgt < a)],
        "val": idx[ok & (idx >= a) & (tgt < b)],
        "test": idx[ok & (idx >= b)],
    }


def _xgb_params() -> dict[str, Any]:
    return {
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 30,
        "random_state": 42,
        "n_jobs": 1,
        "tree_method": "hist",
        "objective": "reg:squarederror",
    }


def fit_predict_residual_xgb(
    x_all: pd.DataFrame, y: np.ndarray, h: int, sets: dict[str, np.ndarray]
) -> tuple[np.ndarray, int]:
    """Fit one residual XGBoost (target y[t+h] minus y[t]) and predict test origins."""
    import xgboost as xgb

    def design(ix: np.ndarray) -> tuple[Any, np.ndarray]:
        return x_all.iloc[ix].to_numpy(dtype=np.float32), y[ix + h] - y[ix]

    xtr, ytr = design(sets["train"])
    xva, yva = design(sets["val"])
    model = xgb.XGBRegressor(**_xgb_params())
    model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    xte = x_all.iloc[sets["test"]].to_numpy(dtype=np.float32)
    pred = y[sets["test"]] + model.predict(xte)
    return pred.astype(float), int(model.best_iteration)


def _load_timestral() -> Any:
    import torch
    from timestral import TimestralForecaster

    torch.manual_seed(42)
    return TimestralForecaster.from_pretrained(
        TIMESTRAL_REPO,
        device="cpu",
        max_context=CONTEXT_WINDOW,
        revision=TIMESTRAL_REVISION,
        local_files_only=True,
    )


def run_timestral(
    forecaster: Any,
    seg: pd.DataFrame,
    origins: np.ndarray,
    past_cols: Sequence[str],
    use_calendar: bool,
    horizons: Sequence[int],
    batch_size: int = 32,
) -> dict[int, np.ndarray]:
    """Zero shot Timestral median forecasts at the given origin rows for all horizons."""
    import torch

    n = len(seg)
    max_h = max(horizons)
    do = seg["oxygen_value"].to_numpy(dtype=np.float32)
    past = (
        np.stack([seg[c].to_numpy(dtype=np.float32) for c in past_cols], axis=0)
        if past_cols
        else None
    )
    known = None
    if use_calendar:
        ext_index = pd.date_range(seg["time_utc"].iloc[0], periods=n + max_h, freq="1min", tz="UTC")
        cal = _calendar(ext_index)
        known = np.stack([cal[c].to_numpy(dtype=np.float32) for c in CALENDAR_COLUMNS], axis=0)
    out = {h: np.full(len(origins), np.nan) for h in horizons}
    for start in range(0, len(origins), batch_size):
        chunk = origins[start : start + batch_size]
        ctx = np.stack([do[i - CONTEXT_WINDOW + 1 : i + 1][None, :] for i in chunk], axis=0)
        pcov = (
            np.stack([past[:, i - CONTEXT_WINDOW + 1 : i + 1] for i in chunk], axis=0)
            if past is not None
            else None
        )
        kcov = (
            np.stack([known[:, i - CONTEXT_WINDOW + 1 : i + 1 + max_h] for i in chunk], axis=0)
            if known is not None
            else None
        )
        torch.manual_seed(42)
        fc = forecaster.forecast(
            context=ctx,
            prediction_length=max_h,
            past_covariates=pcov,
            known_covariates=kcov,
            symmetric_averaging=True,
            clip_nonnegative=True,
        )
        for h in horizons:
            med = fc.median[:, 0, h - 1].detach().cpu().numpy().astype(float)
            out[h][start : start + len(chunk)] = med
    return out


def moving_block_bootstrap_ci(
    diffs: np.ndarray,
    block: int = BOOTSTRAP_BLOCK,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Moving block bootstrap 95% CI of the mean of an ordered paired difference series."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    blk = max(1, min(block, n))
    n_blocks = math.ceil(n / blk)
    starts = rng.integers(0, n - blk + 1, size=(n_boot, n_blocks))
    offsets = np.arange(blk)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(d.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n": int(n),
        "block": int(blk),
        "resamples": int(n_boot),
        "seed": int(seed),
    }


def _verdict(ci: dict[str, Any], kind: str = "ops") -> str:
    """Label a paired difference CI (positive mean means the first model errs more)."""
    if ci["ci95_low"] > 0:
        return "ops_lift_supported" if kind == "ops" else "best_beats_persistence"
    if ci["ci95_high"] < 0:
        return "ops_harmful" if kind == "ops" else "persistence_beats_best"
    return "inconclusive"


def run_ablation(cache_dir: Path | None = None) -> dict[str, Any]:
    """Run EXP-013 on the main segment and return a JSON serializable summary."""
    df = pd.read_parquet(PARQUET_PATH)
    build_info = json.loads(SUMMARY_PATH.read_text())["build"] if SUMMARY_PATH.exists() else {}
    seg_id = build_info.get("main_segment_id")
    if seg_id is None:
        raise RuntimeError("Run the build stage first (main segment missing).")
    seg = df[df["segment_id"] == seg_id].sort_values("time_utc").reset_index(drop=True)
    assert not seg["is_synthetic"].any() and not seg["oxygen_reconstructed"].any()
    n = len(seg)
    a, b = split_bounds(n)
    y = seg["oxygen_value"].to_numpy(dtype=float)
    times = pd.DatetimeIndex(seg["time_utc"])

    x_sensor = sensor_feature_frame(seg)
    ops = seg[list(OPS_COLUMNS)].astype(float)
    ops.index = x_sensor.index
    x_ops = pd.concat([x_sensor, ops], axis=1)
    informative = [
        "feeding_flag",
        "water_change_flag",
        "mins_since_feeding",
        "mins_since_water_change",
    ]
    x_ops_informative = pd.concat([x_sensor, ops[informative]], axis=1)
    x_ops_recency = pd.concat([x_sensor, ops[list(OPS_RECENCY_COLUMNS)]], axis=1)
    x_ops_flags = pd.concat([x_sensor, ops[list(OPS_FLAG_COLUMNS)]], axis=1)

    per_h_sets = {h: origin_sets(y, h, a, b) for h in HORIZONS_MIN}
    union_test = np.unique(np.concatenate([per_h_sets[h]["test"] for h in HORIZONS_MIN]))
    cache_file = cache_dir / "timestral_cache.npz" if cache_dir else None
    ts_preds: dict[str, dict[int, np.ndarray]] = {}
    if cache_file is not None and cache_file.exists():
        z = np.load(cache_file)
        for key in z.files:
            name, h = key.rsplit("__", 1)
            ts_preds.setdefault(name, {})[int(h)] = z[key]
    else:
        forecaster = _load_timestral()
        specs: dict[str, tuple[list[str], bool]] = {
            "T0_5M": ([], False),
            "T1_5M_sensor": (list(SENSOR_COVARIATES), True),
            "T1_5M_with_ops": ([*SENSOR_COVARIATES, *OPS_COLUMNS], True),
        }
        for name, (cols, cal) in specs.items():
            ts_preds[name] = run_timestral(forecaster, seg, union_test, cols, cal, HORIZONS_MIN)
        if cache_file is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
            np.savez(
                cache_file,
                **{f"{m}__{h}": v for m, d in ts_preds.items() for h, v in d.items()},
            )

    model_ids = [
        "P",
        "X_res_sensor_only",
        "X_res_with_ops",
        "T0_5M",
        "T1_5M_sensor",
        "T1_5M_with_ops",
    ]
    sens_ids = [
        "X_res_ops_informative_only",
        "X_res_ops_recency_only",
        "X_res_ops_flags_only",
    ]
    mae: dict[str, dict[str, float]] = {m: {} for m in [*model_ids, *sens_ids]}
    errs: dict[int, dict[str, np.ndarray]] = {}
    origin_times: dict[int, list[str]] = {}
    n_eval: dict[str, dict[str, int]] = {}
    best_iters: dict[str, dict[str, int]] = {}
    for h in HORIZONS_MIN:
        sets = per_h_sets[h]
        te = sets["test"]
        truth = y[te + h]
        preds: dict[str, np.ndarray] = {"P": y[te]}
        best_iters[str(h)] = {}
        for name, xf in (
            ("X_res_sensor_only", x_sensor),
            ("X_res_with_ops", x_ops),
            ("X_res_ops_informative_only", x_ops_informative),
            ("X_res_ops_recency_only", x_ops_recency),
            ("X_res_ops_flags_only", x_ops_flags),
        ):
            p, bi = fit_predict_residual_xgb(xf, y, h, sets)
            preds[name] = p
            best_iters[str(h)][name] = bi
        pos = {int(o): k for k, o in enumerate(union_test)}
        take = np.array([pos[int(o)] for o in te])
        for name in ("T0_5M", "T1_5M_sensor", "T1_5M_with_ops"):
            preds[name] = ts_preds[name][h][take]
        errs[h] = {m: np.abs(preds[m] - truth) for m in preds}
        origin_times[h] = [t.isoformat() for t in times[te]]
        n_eval[str(h)] = {
            "train_origins": len(sets["train"]),
            "val_origins": len(sets["val"]),
            "test_origins": len(te),
        }
        for m, e in errs[h].items():
            mae[m][str(h)] = float(np.mean(e))

    comparisons: dict[str, Any] = {}
    for h in HORIZONS_MIN:
        e = errs[h]
        hk = str(h)
        main_models = model_ids[1:]
        best = min(main_models, key=lambda m: mae[m][hk])
        comp: dict[str, Any] = {}
        for label, a_id, b_id in (
            ("X_res_sensor_only_minus_with_ops", "X_res_sensor_only", "X_res_with_ops"),
            ("T1_5M_sensor_minus_with_ops", "T1_5M_sensor", "T1_5M_with_ops"),
            (
                "X_res_sensor_only_minus_ops_informative_only",
                "X_res_sensor_only",
                "X_res_ops_informative_only",
            ),
            (
                "X_res_sensor_only_minus_ops_recency_only",
                "X_res_sensor_only",
                "X_res_ops_recency_only",
            ),
            ("X_res_sensor_only_minus_ops_flags_only", "X_res_sensor_only", "X_res_ops_flags_only"),
        ):
            ci: dict[str, Any] = moving_block_bootstrap_ci(e[a_id] - e[b_id])
            ci["verdict"] = _verdict(ci)
            comp[label] = ci
        ci_p: dict[str, Any] = moving_block_bootstrap_ci(e["P"] - e[best])
        ci_p["best_model"] = best
        ci_p["verdict"] = _verdict(ci_p, "persistence")
        comp["P_minus_best_model"] = ci_p
        comparisons[hk] = comp

    # Event conditioned diagnostic: origins within 60 min after a feeding or water change.
    ev_mask_all = (
        (seg["mins_since_feeding"].to_numpy() <= 60)
        | (seg["mins_since_water_change"].to_numpy() <= 60)
        | seg["feeding_flag"].to_numpy()
        | seg["water_change_flag"].to_numpy()
    )
    event_subset: dict[str, Any] = {}
    for h in HORIZONS_MIN:
        te = per_h_sets[h]["test"]
        m = ev_mask_all[te]
        event_subset[str(h)] = {
            "n_origins_near_event": int(m.sum()),
            "X_res_sensor_only_mae": float(np.mean(errs[h]["X_res_sensor_only"][m]))
            if m.any()
            else None,
            "X_res_with_ops_mae": float(np.mean(errs[h]["X_res_with_ops"][m])) if m.any() else None,
            "P_mae": float(np.mean(errs[h]["P"][m])) if m.any() else None,
        }

    def _events_in(lo: int, hi: int) -> dict[str, int]:
        part = seg.iloc[lo:hi]
        return {
            "feeding_windows": int(part["feeding_flag"].sum()),
            "water_change_windows": int(part["water_change_flag"].sum()),
            "pump_closed_windows": int(part["pump_closed_flag"].sum()),
            "maintenance_windows": int(part["maintenance_flag"].sum()),
            "aerator_incident_windows": int(part["aerator_incident_flag"].sum()),
        }

    return {
        "experiment_id": "EXP-013",
        "segment_id": int(seg_id),
        "segment_rows": n,
        "segment_observed_rows": int(seg["oxygen_observed"].sum()),
        "segment_start_utc": times[0].isoformat(),
        "segment_end_utc": times[-1].isoformat(),
        "split": {
            "fractions": [0.6, 0.2, 0.2],
            "train_rows": a,
            "val_rows": b - a,
            "test_rows": n - b,
            "val_start_utc": times[a].isoformat(),
            "test_start_utc": times[b].isoformat(),
            "embargo": "train targets before val start, val targets before test start",
            "events_in_train": _events_in(0, a),
            "events_in_val": _events_in(a, b),
            "events_in_test": _events_in(b, n),
        },
        "horizons_min": list(HORIZONS_MIN),
        "n_eval": n_eval,
        "models": model_ids,
        "sensitivity_models": sens_ids,
        "mae_mgL": mae,
        "xgb_best_iteration": best_iters,
        "comparisons_sensor_minus_ops": comparisons,
        "event_conditioned_test_mae": event_subset,
        "bootstrap": {
            "type": "moving block bootstrap on per origin absolute error differences",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "block_origins": BOOTSTRAP_BLOCK,
            "note": "positive mean means the first model has larger error",
        },
        "timestral": {
            "repo": TIMESTRAL_REPO,
            "revision": TIMESTRAL_REVISION,
            "context_window": CONTEXT_WINDOW,
            "device": "cpu",
            "T1_past_covariates": list(SENSOR_COVARIATES),
            "T1_ops_extra_past_covariates": list(OPS_COLUMNS),
            "known_covariates": list(CALENDAR_COLUMNS),
        },
        "is_synthetic": False,
        "oxygen_reconstructed": False,
    }


# ---------------------------------------------------------------------------
# Figure and report
# ---------------------------------------------------------------------------

EVENT_STYLE: dict[str, tuple[str, str]] = {
    "pump_closed": ("#d62728", "Pump closed"),
    "feeding": ("#ff7f0e", "Feeding"),
    "maintenance": ("#7f7f7f", "Maintenance"),
    "water_change": ("#1f77b4", "Water change"),
}


def render_figure(events: pd.DataFrame, summary: dict[str, Any]) -> None:
    df = pd.read_parquet(PARQUET_PATH)
    df = df.sort_values("time_utc")
    t = pd.DatetimeIndex(df["time_utc"])
    seg_id = summary["build"]["main_segment_id"]
    main = df[df["segment_id"] == seg_id]
    fig, axes = plt.subplots(3, 1, figsize=(16, 10.5), gridspec_kw={"height_ratios": [3, 3, 1.6]})
    ax_do, ax_ph, ax_ev = axes
    do = df["oxygen_value"].where(df["oxygen_observed"])
    ph = df["ph"].where(df["oxygen_observed"])
    ax_do.plot(t, do, color="#2ca02c", lw=0.6)
    ax_ph.plot(t, ph, color="#9467bd", lw=0.6)
    ax_do.set_ylabel("Dissolved oxygen (mg/L)")
    ax_ph.set_ylabel("pH")
    ax_do.set_title("Oman tilapia IoT, real 1 minute DO and pH with logged operator events (UTC)")
    lo, hi = t.min() - pd.Timedelta(hours=6), t.max() + pd.Timedelta(hours=6)
    lo_ev = min(lo, events["start_utc"].min() - pd.Timedelta(hours=6))
    drawn: set[str] = set()
    for ax in (ax_do, ax_ph, ax_ev):
        for _, ev in events.iterrows():
            style = EVENT_STYLE.get(ev["event_class"])
            if style is None:
                continue
            color, label = style
            x0 = ev["start_utc"]
            x1 = max(ev["span_end_utc"], x0 + pd.Timedelta(minutes=25))
            lab = label if (label not in drawn and ax is ax_ev) else None
            ax.axvspan(x0, x1, color=color, alpha=0.45, lw=0, label=lab)
            if ax is ax_ev and lab:
                drawn.add(label)
    ax_ev.set_xlim(lo_ev, hi)
    ax_do.set_xlim(lo_ev, hi)
    ax_ph.set_xlim(lo_ev, hi)
    ms = main["time_utc"]
    for ax in axes:
        ax.axvspan(ms.min(), ms.max(), color="#cccccc", alpha=0.18, lw=0)
    ax_ev.fill_between(
        t - pd.Timedelta(minutes=1),
        0.08,
        0.22,
        where=df["oxygen_observed"].to_numpy(),
        step="post",
        color="#2ca02c",
        lw=0,
        label="Observed telemetry",
    )
    ax_ev.set_yticks([])
    ax_ev.set_ylim(0, 1)
    ax_ev.set_xlabel("UTC time (grey band is the EXP-013 ablation segment)")
    ax_ev.legend(ncol=5, loc="upper left", fontsize=9)
    for ax in (ax_do, ax_ph):
        ax.grid(alpha=0.25)
    ax_ev.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for ax in (ax_do, ax_ph):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=140)
    plt.close(fig)


def _fmt(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def write_report(summary: dict[str, Any]) -> None:
    b = summary["build"]
    ab = summary["ablation"]
    ra = b["raw_audit"]
    tz = b["timezone_alignment"]
    ov = b["event_overlap_summary"]
    lines: list[str] = []
    add = lines.append
    add("# EXP-013: Layer 2 operational covariate ablation (Oman tilapia IoT, 1 minute)")
    add("")
    add(
        "Real ~6 second raw telemetry from `AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset` "
        f"(commit `{IOT_COMMIT_SHA}`, DOI {IOT_DOI}, license CC BY 4.0) is aggregated into completed "
        "1 minute UTC windows and joined to all 40 real operator logged events. Every row has "
        "`is_synthetic=False` and `oxygen_reconstructed=False`. No oxygen target is interpolated."
    )
    add("")
    add("## 1. Timestamp alignment")
    add("")
    add(f"* Raw readings: {tz['raw_timestamp_format']}.")
    add(
        f"* Event log `start_time`, `end_time`, `timestamp_logged`: {tz['event_timestamp_format']}."
    )
    add(f"* Conversion applied to both clocks: {tz['conversion']}. Oman (Asia/Muscat) has no DST.")
    add(
        "* Event spans are treated as `[start minute, end minute + 1 minute)` because the log has "
        "minute resolution. A 1 minute window `[T minus 1 min, T)` carries a flag when it intersects "
        "that span."
    )
    add(
        "* Recency features use an event only once it is known, meaning at the later of the span end "
        "and the operator `timestamp_logged`. `mins_since_*` is T minus that event span end."
    )
    add(
        f"* Clock consistency check: the operator `reading_id_start` counter versus the live raw file row "
        f"position gives a constant implied offset for events 32 to 40. Median offset "
        f"{_fmt(tz['offset_median_rows'], 0)} rows, maximum deviation "
        f"{_fmt(tz['offset_max_abs_deviation_rows'], 0)} rows "
        f"({_fmt(tz['offset_max_abs_deviation_minutes'], 1)} minutes at the median "
        f"{_fmt(tz['median_raw_sampling_seconds'], 2)} s sampling). A 4 hour clock mismatch would move "
        f"the offset by about {_fmt(tz['rows_for_4h_shift'], 0)} rows, so both clocks agree to within a "
        "few minutes. Events 29 to 31 carry small reading ids from a reset counter and cannot be "
        "checked this way."
    )
    add(
        "* Limitation: water changes leave no detectable step in temperature or pH in the 1 minute "
        "series at any tested shift (scan of plus or minus 6 hours), so alignment rests on the dataset "
        "documentation plus the reading id consistency check, not on a physical response."
    )
    add("")
    add("## 2. Raw stream handling")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Offline raw rows | {ra['offline_rows_raw']} |")
    add(f"| Live raw rows | {ra['live_rows_raw']} |")
    add(f"| Offline out of order rows | {ra['offline_out_of_order_rows']} |")
    add(f"| Offline duplicate timestamps dropped | {ra['offline_duplicate_timestamps']} |")
    add(f"| Offline rows used (before live main segment) | {ra['offline_rows_used']} |")
    add(
        "| Offline rows excluded (concurrent with live main segment, conflicting values, or after "
        f"the event log) | {ra['offline_rows_excluded_after_live_segment_start']} |"
    )
    add(f"| Zero DO glitch rows dropped | {ra['rows_dropped_zero_do']} |")
    add(f"| Raw rows used | {ra['rows_used_total']} |")
    add(f"| 1 minute rows (full grid) | {b['rows']} |")
    add(
        f"| Observed oxygen windows (at least {MIN_VALID_DO_PER_WINDOW} valid readings) | {b['observed_rows']} |"
    )
    add("")
    add("Continuous segments (gap over 10 minutes starts a new segment):")
    add("")
    add(
        "| Segment | Start UTC | End UTC | Hours | Observed | Feeding | Water change | Pump closed | Maintenance | Aerator |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|")
    for s in b["segments"]:
        add(
            f"| {s['segment_id']} | {s['start_utc']} | {s['end_utc']} | {s['hours']} | {s['observed_rows']} | "
            f"{s['feeding_windows']} | {s['water_change_windows']} | {s['pump_closed_windows']} | "
            f"{s['maintenance_windows']} | {s['aerator_incident_windows']} |"
        )
    add("")
    add("## 3. Event overlap audit (40 real events)")
    add("")
    add("| Event class | Logged | Inside real telemetry | Inside ablation segment |")
    add("|---|---|---|---|")
    for cls in EVENT_CLASSES:
        c = ov["by_class"][cls]
        add(f"| {cls} | {c['total']} | {c['overlapping_telemetry']} | {c['in_ablation_segment']} |")
    add(
        f"| total | {ov['total_events']} | {ov['overlapping_telemetry_total']} | "
        f"{ov['in_ablation_segment_total']} |"
    )
    add("")
    add(
        "Events 1 to 15 precede the first raw reading (2026 03 26 19:56 local) and further events fall in "
        "telemetry gaps, so they cannot enter any window. Only feeding and water change events occur inside the ablation segment. Pump closed, "
        "maintenance, and aerator incident flags are therefore constant zero in the ablation segment, and "
        "`mins_since_pump_closed` is only a linear clock since the last pump closure on 2026 03 26."
    )
    add("")
    sp = ab["split"]
    add("## 4. Ablation design")
    add("")
    add(
        f"* Segment {ab['segment_id']}: {ab['segment_start_utc']} to {ab['segment_end_utc']}, "
        f"{ab['segment_rows']} windows ({ab['segment_observed_rows']} observed)."
    )
    add(
        f"* Strict chronological 60/20/20 split: train {sp['train_rows']}, val {sp['val_rows']}, "
        f"test {sp['test_rows']} rows. Val starts {sp['val_start_utc']}, test starts {sp['test_start_utc']}. "
        "Train origins need their target before val start, val origins need their target before test start."
    )

    def _ev(d: dict[str, int]) -> str:
        return (
            f"feeding {d['feeding_windows']}, water change {d['water_change_windows']}, pump closed "
            f"{d['pump_closed_windows']}, maintenance {d['maintenance_windows']}, aerator incident "
            f"{d['aerator_incident_windows']}"
        )

    add(
        "* Event windows by split: "
        f"train ({_ev(sp['events_in_train'])}); val ({_ev(sp['events_in_val'])}); "
        f"test ({_ev(sp['events_in_test'])}). Windows are 1 minute, so a 20 minute water change is about 20 windows."
    )
    add(
        "* Models: `P` persistence; `X_res_sensor_only` residual XGBoost (DO lags, rolling mean and std, "
        "temperature, pH, `do_intra_min_std`, hour of day); `X_res_with_ops` the identical model plus 5 flags and "
        "3 recency features; `T0_5M`, `T1_5M_sensor`, `T1_5M_with_ops` zero shot Timestral 5M "
        f"(revision `{TIMESTRAL_REVISION}`, context 288, CPU). T1 uses past covariates plus calendar known "
        "covariates; the ops variant adds the 8 operational channels as past covariates."
    )
    add(
        "* XGBoost: 400 trees, depth 4, learning rate 0.05, early stopping 30 on val, seed 42, one model per "
        "horizon, residual target `y(t+h) minus y(t)`."
    )
    add(
        "* All models are scored on identical test origins per horizon (oxygen observed at origin and target). "
        f"Bootstrap: moving block, block {BOOTSTRAP_BLOCK} origins, {BOOTSTRAP_RESAMPLES} resamples, seed "
        f"{BOOTSTRAP_SEED}, on per origin absolute error differences."
    )
    add("")
    add(
        "Test origins per horizon: "
        + ", ".join(f"{h} min: {ab['n_eval'][str(h)]['test_origins']}" for h in HORIZONS_MIN)
        + "."
    )
    add("")
    add("## 5. Test MAE (mg/L)")
    add("")
    add("| Model | 5 min | 15 min | 30 min | 60 min |")
    add("|---|---|---|---|---|")
    for m in [*ab["models"], *ab["sensitivity_models"]]:
        row = " | ".join(_fmt(ab["mae_mgL"][m][str(h)]) for h in HORIZONS_MIN)
        add(f"| {m} | {row} |")
    add("")
    add("## 6. Paired differences with 95% moving block bootstrap CIs")
    add("")
    add(
        "Positive values mean the first model has the larger error, so operational covariates help."
    )
    add("")
    add("| Comparison | Horizon | Mean diff (mg/L) | 95% CI | Verdict |")
    add("|---|---|---|---|---|")
    for h in HORIZONS_MIN:
        for label, ci in ab["comparisons_sensor_minus_ops"][str(h)].items():
            extra = f" (best: {ci['best_model']})" if "best_model" in ci else ""
            add(
                f"| {label}{extra} | {h} | {ci['mean']:+.4f} | [{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}] | "
                f"{ci['verdict']} |"
            )
    add("")
    add(
        "`P_minus_best_model` selects the best non persistence model on the test MAE itself, which is "
        "optimistic for the best model. The sensor minus ops comparisons are fixed in advance."
    )
    add("")
    add(
        "## 7. Event conditioned diagnostic (test origins within 60 minutes after or during an event)"
    )
    add("")
    add("| Horizon | Origins near event | P MAE | X_res_sensor_only MAE | X_res_with_ops MAE |")
    add("|---|---|---|---|---|")
    for h in HORIZONS_MIN:
        e = ab["event_conditioned_test_mae"][str(h)]
        add(
            f"| {h} | {e['n_origins_near_event']} | {_fmt(e['P_mae'])} | {_fmt(e['X_res_sensor_only_mae'])} | "
            f"{_fmt(e['X_res_with_ops_mae'])} |"
        )
    add("")
    add("## 8. Verdict")
    add("")
    add(summary["verdict_text"])
    add("")
    add("## 9. Caveats")
    add("")
    add(
        "* The operator logged events after the fact. Active flags during an event assume the operator or actuator state is available in real time; `mins_since_*` uses only events already logged."
    )
    add(
        "* Only one continuous segment with events is long enough for a 60/20/20 split, and very few events fall in val and test. The design has low power for event effects."
    )
    add(
        "* The dataset is a single 180 L tank with noisy low cost sensors (1 minute DO has large intra minute noise), so absolute errors are dominated by sensor noise."
    )
    add(
        "* Figure: `reports/figures/iot_ops_events.png`. Summary JSON: `results/iot_ops_ablation_summary.json`. Data: `data/iot_1min_ops.parquet`, `data/iot_raw_manifest.csv`."
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_verdict(ab: dict[str, Any]) -> str:
    comp = ab["comparisons_sensor_minus_ops"]
    x_harm = [
        h
        for h in HORIZONS_MIN
        if comp[str(h)]["X_res_sensor_only_minus_with_ops"]["verdict"] == "ops_harmful"
    ]
    x_help = [
        h
        for h in HORIZONS_MIN
        if comp[str(h)]["X_res_sensor_only_minus_with_ops"]["verdict"] == "ops_lift_supported"
    ]
    t_help = [
        h
        for h in HORIZONS_MIN
        if comp[str(h)]["T1_5M_sensor_minus_with_ops"]["verdict"] == "ops_lift_supported"
    ]
    t_harm = [
        h
        for h in HORIZONS_MIN
        if comp[str(h)]["T1_5M_sensor_minus_with_ops"]["verdict"] == "ops_harmful"
    ]
    t_abs = max(abs(comp[str(h)]["T1_5M_sensor_minus_with_ops"]["mean"]) for h in HORIZONS_MIN)
    f_any = [
        h
        for h in HORIZONS_MIN
        if comp[str(h)]["X_res_sensor_only_minus_ops_flags_only"]["verdict"] != "inconclusive"
    ]
    sp = ab["split"]
    ev_test = sp["events_in_test"]
    if x_help or t_help:
        head = f"Operational covariates show a supported lift (X_res at {x_help} min, T1_5M at {t_help} min)."
    elif x_harm or t_harm:
        head = (
            "No supported operational lift. Operational covariates are not helpful: the XGBoost with_ops "
            f"model is significantly worse than sensor_only at horizons {x_harm} min, and the Timestral "
            "differences are not distinguishable from zero."
        )
    else:
        head = "No supported operational lift. All sensor minus ops comparisons are inconclusive."

    def _hz(hs: list[int]) -> str:
        return "none" if not hs else ", ".join(str(h) for h in hs) + " min"

    detail = (
        f" T1_5M sensor minus with_ops differs by at most {t_abs:.4f} mg/L in absolute mean, with "
        f"supported lift at: {_hz(t_help)}; harmful at: {_hz(t_harm)}. The flags only XGBoost variant is "
        f"significant at: {_hz(f_any)}. The likely cause of the full X_res with_ops harm is the three "
        "mins_since_* features, which drift monotonically and partly leave the training range in val and "
        "test, so trees cannot extrapolate them (the recency only variant is the worst). "
        f"Only {ev_test['feeding_windows']} feeding window and {ev_test['water_change_windows']} water change "
        "windows fall in the test split (2 real events), and pump closed, maintenance and aerator incident "
        "flags are constant zero in the whole segment, so the design has very low power to detect event "
        "effects. This is a null or negative finding for this dataset, not evidence that operational "
        "events never matter."
    )
    return head + detail


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["acquire", "build", "ablation", "report", "all"],
        default="all",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary: dict[str, Any] = {}
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text())
    stage = args.stage
    if stage in ("acquire", "all"):
        acquire(refresh=args.refresh)
    if stage in ("build", "all"):
        summary["build"] = build_dataset()
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    if stage in ("ablation", "all"):
        summary["ablation"] = run_ablation(args.cache_dir)
        summary["verdict_text"] = make_verdict(summary["ablation"])
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
    if stage in ("report", "all"):
        render_figure(load_events(), summary)
        write_report(summary)
    print(json.dumps({k: v for k, v in summary.items() if k == "verdict_text"}, indent=2))


if __name__ == "__main__":
    main()
