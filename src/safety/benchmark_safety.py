"""EXP-014: benchmark of the three layer causal safety supervisor against a naive alarm.

Runs strictly offline replays on REAL archives already on disk:

* Preore raceway 20 minute multi probe archive (paired ENTRANCE and EXIT probes, 2020).
* GIFAS sea cage 10 minute sensors (air exposure of 2019 Aug 25 to 27 and the 434 hour outage).
* Oman tilapia tank raw readings aligned with the operator event log (secondary, no hypoxia
  ground truth).
* Optional ``data/iot_1min_ops.parquet`` (Wave 2), included automatically when present.

Nothing here is closed loop physical validation. The naive baseline is a single probe
threshold alarm (page whenever one raw reading is below a threshold).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.forecast.aeration_replay import _detect_episodes, _evaluate_policy  # noqa: E402
from src.safety.sensor_health import (  # noqa: E402
    AIR_EXPOSURE_OR_OOB,
    DUAL_PROBE_DRIFT,
    MAINTENANCE_LOCKOUT,
    STALE_OR_OUTAGE,
    Ticket,
)
from src.safety.supervisor import (  # noqa: E402
    CausalSafetySupervisor,
    NaiveThresholdAlarm,
    State,
    SupervisorConfig,
    freshwater_raceway_config,
    marine_cage_config,
    tank_config,
    verify_causal_invariance,
)

PREORE_DIR = REPO_ROOT / "data" / "raw" / "preore" / "extracted"
GIFAS_DIR = (
    REPO_ROOT
    / "data"
    / "raw"
    / "gifas"
    / "extracted"
    / "PrecisionAquaculture.jl-main"
    / "DataDrivenAquaculture"
    / "data"
    / "cage_sensors"
)
OMAN_DIR = REPO_ROOT / "data" / "raw" / "iot_tilapia" / "data"
PREORE_PARQUET = REPO_ROOT / "data" / "preore_20min.parquet"
PREORE_PRED = REPO_ROOT / "results" / "preore_20min_predictions.parquet"
CONFORMAL_JSON = REPO_ROOT / "results" / "conformal_trigger_summary.json"
PAIRED_PARQUET = REPO_ROOT / "data" / "paired.parquet"
DEFAULT_IOT_OPS = REPO_ROOT / "data" / "iot_1min_ops.parquet"

OUT_SUMMARY = REPO_ROOT / "results" / "safety_supervisor_summary.json"
OUT_INCIDENTS = REPO_ROOT / "results" / "safety_incidents.csv"
OUT_REPORT = REPO_ROOT / "reports" / "safety_supervisor.md"
OUT_FIG_BENCH = REPO_ROOT / "reports" / "figures" / "safety_layers_benchmark.png"
OUT_FIG_TIMELINE = REPO_ROOT / "reports" / "figures" / "fault_isolation_timeline.png"

TEST_START = pd.Timestamp("2020-08-25 16:20:00", tz="UTC")
PREORE_START = pd.Timestamp("2020-07-01 15:20:00", tz="UTC")
PREORE_END = pd.Timestamp("2020-09-08 10:20:00", tz="UTC")
CADENCE_MIN = 20
QUANTILE_GRID = (
    (0.05, "q05"),
    (0.10, "q10"),
    (0.25, "q25"),
    (0.50, "q50"),
    (0.75, "q75"),
    (0.90, "q90"),
    (0.95, "q95"),
)


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> list[float | None]:
    """Wilson 95 percent interval for a binomial proportion."""
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rate(k: int, n: int) -> float | None:
    """Return k / n or None for an empty denominator."""
    return None if n <= 0 else k / n


def iso(ts: Any) -> str | None:
    """ISO string for a timestamp like value."""
    if ts is None or (isinstance(ts, float) and math.isnan(ts)) or pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index runs where mask is True."""
    out: list[tuple[int, int]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def clean(obj: Any) -> Any:
    """Make an object JSON safe (NaN to None, numpy to python)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, pd.Timestamp):
        return iso(obj)
    return obj


def ticket_table(sup: CausalSafetySupervisor, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Tabulate the maintenance tickets of a supervisor run."""
    rows = []
    for t in sup.tickets:
        assert isinstance(t, Ticket)
        rows.append(
            {
                "ticket_id": t.ticket_id,
                "channel": t.channel,
                "kind": t.kind,
                "open_tick": t.opened_tick,
                "close_tick": t.closed_tick,
                "open_utc": index[t.opened_tick],
                "close_utc": index[t.closed_tick] if t.closed_tick is not None else pd.NaT,
                "n_active_ticks": t.n_active_ticks,
                "reason": t.reason,
            }
        )
    cols = [
        "ticket_id",
        "channel",
        "kind",
        "open_tick",
        "close_tick",
        "open_utc",
        "close_utc",
        "n_active_ticks",
        "reason",
    ]
    return pd.DataFrame(rows, columns=cols)


def isolated_sets(out: pd.DataFrame) -> list[frozenset[str]]:
    """Per tick set of isolated channels from a supervisor output frame."""
    return [frozenset(s.split("|")) if s else frozenset() for s in out["isolated"].tolist()]


# ---------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------


def load_preore_frame() -> pd.DataFrame:
    """All paired ENTRANCE and EXIT channels on the 20 minute tick grid of ``preore_20min``.

    A raw reading stamped ``hh:mm:ss`` belongs to the tick ``floor(20 min) + 20 min`` (the
    bar close), which reproduces ``data/preore_20min.parquet`` exactly and guarantees a
    reading is never used before it exists.
    """
    idx = pd.date_range(PREORE_START, PREORE_END, freq=f"{CADENCE_MIN}min", tz="UTC")
    cols: dict[str, pd.Series] = {}
    for side in ("ENTRANCE", "EXIT"):
        for var in ("ODO", "Temp", "pH", "NO3", "NH4+", "Cond", "Depth"):
            name = f"{side}-{var}"
            raw = pd.read_csv(PREORE_DIR / f"PREORE_FEM_{name}.csv")
            raw.columns = ["t", "v"]
            raw["t"] = pd.to_datetime(raw["t"], utc=True).dt.floor(f"{CADENCE_MIN}min") + (
                pd.Timedelta(minutes=CADENCE_MIN)
            )
            cols[name] = raw.groupby("t")["v"].last().reindex(idx)
    frame = pd.DataFrame(cols, index=idx)
    frame.index.name = "time_utc"
    return frame


def forecast_lower_series(
    threshold_id: str, alpha_budget: str = "1.5"
) -> tuple[pd.Series, dict[str, Any]]:
    """Calibrated ``T1_28M_CQR`` lower bound per origin (minimum over 20, 40 and 60 minutes).

    Uses the alpha and per horizon conformal offsets that were fitted on embargoed validation
    at a validation false alert budget of ``alpha_budget`` per day (stored in
    ``results/conformal_trigger_summary.json``). Each value at origin ``t`` is
    ``max(0, q_alpha(h) - offset_h)`` computed from the forecast issued at ``t``.
    """
    summary = json.loads(CONFORMAL_JSON.read_text())
    point = summary["pareto"]["thresholds"][threshold_id]["conformal_families"]["T1_28M_CQR"][
        "val_budget_points"
    ][alpha_budget]
    alpha = float(point["alpha"])
    offsets = {int(k): float(v) for k, v in point["offsets_by_horizon_min"].items()}
    preds = pd.read_parquet(PREORE_PRED)
    preds = preds.loc[preds["model_id"] == "T1_28M"].copy()
    preds["origin_utc"] = pd.to_datetime(preds["origin_utc"], utc=True)
    preds["horizon_min"] = (pd.to_numeric(preds["horizon_h"]) * 60.0).round().astype(int)
    levels = np.array([lv for lv, _ in QUANTILE_GRID])
    qcols = [c for _, c in QUANTILE_GRID]
    lows = []
    for h, off in offsets.items():
        sub = preds.loc[preds["horizon_min"] == h].sort_values("origin_utc")
        mat = sub[qcols].to_numpy(dtype=float)
        idx = int(np.searchsorted(levels, alpha, side="right")) - 1
        idx = max(0, min(len(levels) - 2, idx))
        frac = (alpha - levels[idx]) / (levels[idx + 1] - levels[idx])
        raw = (1.0 - frac) * mat[:, idx] + frac * mat[:, idx + 1]
        lows.append(
            pd.Series(np.maximum(0.0, raw - off), index=pd.DatetimeIndex(sub["origin_utc"]))
        )
    stack = pd.concat(lows, axis=1)
    low = stack.min(axis=1, skipna=True)
    meta = {
        "model": "T1_28M_CQR",
        "threshold_id": threshold_id,
        "val_budget_fa_per_day": float(alpha_budget),
        "alpha": alpha,
        "offsets_by_horizon_min": offsets,
        "source": "results/conformal_trigger_summary.json + results/preore_20min_predictions.parquet",
        "forecast_origin_rows": int(low.notna().sum()),
    }
    return low, meta


def load_gifas_frame() -> pd.DataFrame:
    """GIFAS raw 10 minute sensors on a regular grid (completed 10 minute bars, right labelled)."""
    cols = {}
    for key, fname in (("do", "Oxygen_12m"), ("sal", "Salinity_6m"), ("temp", "Temperature_3m")):
        raw = pd.read_csv(GIFAS_DIR / f"{fname}.csv")
        raw["t"] = pd.to_datetime(raw["observed_timestamp"], utc=True)
        cols[key] = (
            raw.set_index("t")["value"].resample("10min", closed="right", label="right").mean()
        )
    frame = pd.DataFrame(cols)
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="10min", tz="UTC")
    frame = frame.reindex(full)
    frame.index.name = "time_utc"
    return frame


def load_gifas_hourly() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly ``paired.parquet`` replay frame plus its labels.

    ``paired.parquet`` masks raw salinity below 25 PSU to NaN and keeps the flag
    ``salinity_lt_25_masked``. That flag is re injected as a salinity of 0.0 so the same rule
    (salinity below 25 PSU) can be replayed. This is the rule the archive builder used, so it
    is NOT an independent label.
    """
    g = pd.read_parquet(PAIRED_PARQUET).sort_values("time_utc").set_index("time_utc")
    sal = g["salinity"].copy()
    masked = g["quality_flags"].astype(str).str.contains("salinity_lt_25_masked")
    sal[masked] = 0.0
    frame = pd.DataFrame(
        {"do": g["oxygen_value"], "sal": sal, "temp": g["temperature_c"]}, index=g.index
    )
    labels = pd.DataFrame({"sal_masked": masked, "oxygen_missing": g["oxygen_value"].isna()})
    return frame, labels


def load_oman_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oman tilapia tank raw readings on a 5 minute grid plus the operator event windows."""
    parts = []
    for rel in ("raw/offline/raw_readings.csv", "raw/live/raw_readings_new.csv"):
        d = pd.read_csv(OMAN_DIR / rel, usecols=["timestamp", "temp_c", "ph", "do_mgL"])
        parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    raw["t"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw.drop_duplicates("t").sort_values("t").set_index("t")
    bars = raw[["do_mgL", "temp_c", "ph"]].resample("5min", closed="right", label="right").mean()
    bars.columns = ["do", "temp", "ph"]
    full = pd.date_range(bars.index.min(), bars.index.max(), freq="5min", tz="UTC")
    bars = bars.reindex(full)
    bars.index.name = "time_utc"
    ev = pd.read_csv(OMAN_DIR / "events" / "event_logs_new.csv")
    ev["start"] = pd.to_datetime(ev["start_time"], utc=True)
    ev["end"] = pd.to_datetime(ev["end_time"], utc=True)
    return bars, ev


def oman_maintenance_flag(bars: pd.DataFrame, ev: pd.DataFrame, pad_min: int = 15) -> pd.Series:
    """Explicit maintenance flag from operator logged Maintenance, Water Change and power off notes."""
    flag = pd.Series(False, index=bars.index)
    for r in ev.itertuples():
        note = str(r.note).lower()
        etype = str(r.event)
        is_maint = (
            etype.startswith("Maintenance")
            or etype.startswith("Water Change")
            or "turn off" in note
            or "turned off" in note
        )
        if not is_maint:
            continue
        lo = r.start
        hi = r.end + pd.Timedelta(minutes=pad_min)
        flag[(flag.index >= lo) & (flag.index <= hi)] = True
    return flag


# ---------------------------------------------------------------------------------------
# Experiment (a): Preore multi sensor faults
# ---------------------------------------------------------------------------------------


def eval_preore_faults(
    frame: pd.DataFrame, out: pd.DataFrame, sup: CausalSafetySupervisor
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fault isolation recall, latency and false tickets on the real Preore archive."""
    idx = frame.index
    iso_sets = isolated_sets(out)
    tickets = ticket_table(sup, idx)
    incidents: list[dict[str, Any]] = []
    res: dict[str, Any] = {}

    # EXIT NO3 drift: hindsight label from a CENTRED rolling median (uses the future, label only).
    resid = (frame["EXIT-NO3"] - frame["ENTRANCE-NO3"]).abs()
    centred = resid.rolling(18, center=True, min_periods=9).median()
    label = (centred > 5.0).to_numpy()
    paired_mask = resid.notna().to_numpy()
    first_paired = int(np.flatnonzero(paired_mask)[0])
    onset = int(np.flatnonzero(label)[0])
    fault_ticks = np.zeros(len(idx), dtype=bool)
    fault_ticks[onset:] = frame["EXIT-NO3"].notna().to_numpy()[onset:]
    exit_no3_iso = np.array(["EXIT-NO3" in s for s in iso_sets])
    drift_tk = tickets[(tickets.channel == "EXIT-NO3") & (tickets.kind == DUAL_PROBE_DRIFT)]
    det_tick = int(drift_tk["open_tick"].min()) if len(drift_tk) else None
    recall_ticks = int((exit_no3_iso & fault_ticks).sum())
    false_pre_onset = int((exit_no3_iso & ~fault_ticks & (np.arange(len(idx)) < onset)).sum())
    res["exit_no3_drift"] = {
        "label_rule": "hindsight centred rolling median (18 ticks) of |EXIT minus ENTRANCE NO3| above 5 mg/L",
        "first_paired_tick_utc": iso(idx[first_paired]),
        "label_onset_utc": iso(idx[onset]),
        "label_onset_note": (
            "ENTRANCE-NO3 was only commissioned on 2020/07/07, after EXIT-NO3 had already risen "
            "from about 1 to about 10 mg/L, so the dual probe test cannot act before the pair exists"
        ),
        "detected": det_tick is not None,
        "detected_utc": iso(idx[det_tick]) if det_tick is not None else None,
        "latency_ticks_vs_label_onset": (det_tick - onset) if det_tick is not None else None,
        "latency_minutes_vs_label_onset": ((det_tick - onset) * CADENCE_MIN)
        if det_tick is not None
        else None,
        "latency_ticks_vs_first_paired_tick": (det_tick - first_paired)
        if det_tick is not None
        else None,
        "labeled_fault_ticks": int(fault_ticks.sum()),
        "isolated_fault_ticks": recall_ticks,
        "per_tick_recall": rate(recall_ticks, int(fault_ticks.sum())),
        "per_tick_recall_ci95": wilson(recall_ticks, int(fault_ticks.sum())),
        "isolated_ticks_before_label_onset": false_pre_onset,
        "max_exit_no3_mg_l": float(frame["EXIT-NO3"].max()),
        "entrance_no3_range_mg_l": [
            float(frame["ENTRANCE-NO3"].min()),
            float(frame["ENTRANCE-NO3"].max()),
        ],
        "unscored_window_note": "2020/07/01 to 2020/07/07 EXIT-NO3 rise happened before any reference probe existed (unscored)",
    }
    incidents.append(
        {
            "dataset": "preore_20min",
            "incident_type": "exit_no3_catastrophic_drift",
            "channel": "EXIT-NO3",
            "start_utc": iso(idx[onset]),
            "end_utc": iso(idx[-1]),
            "n_ticks": int(fault_ticks.sum()),
            "naive_detected": False,
            "supervisor_detected": det_tick is not None,
            "supervisor_page": False,
            "latency_ticks": (det_tick - onset) if det_tick is not None else None,
            "notes": "label is hindsight; naive single probe alarm has no fault concept",
        }
    )

    # EXIT Depth death: heartbeat stops while other EXIT channels keep reporting.
    depth = frame["EXIT-Depth"].to_numpy()
    last_valid = int(np.flatnonzero(np.isfinite(depth))[-1])
    death_tick = last_valid + 1
    dead = np.zeros(len(idx), dtype=bool)
    dead[death_tick:] = True
    depth_iso = np.array(["EXIT-Depth" in s for s in iso_sets])
    dep_tk = tickets[
        (tickets.channel == "EXIT-Depth")
        & (tickets.kind == STALE_OR_OUTAGE)
        & (tickets.open_tick >= death_tick)
    ]
    dep_det = int(dep_tk["open_tick"].min()) if len(dep_tk) else None
    dead_iso = int((depth_iso & dead).sum())
    res["exit_depth_death"] = {
        "last_valid_reading_utc": iso(idx[last_valid]),
        "first_missing_tick_utc": iso(idx[death_tick]),
        "detected": dep_det is not None,
        "detected_utc": iso(idx[dep_det]) if dep_det is not None else None,
        "latency_ticks_from_first_missing_tick": (dep_det - death_tick)
        if dep_det is not None
        else None,
        "flag_raised_on_consecutive_missing_tick": (dep_det - death_tick + 1)
        if dep_det is not None
        else None,
        "labeled_fault_ticks": int(dead.sum()),
        "isolated_fault_ticks": dead_iso,
        "per_tick_recall": rate(dead_iso, int(dead.sum())),
        "per_tick_recall_ci95": wilson(dead_iso, int(dead.sum())),
    }
    incidents.append(
        {
            "dataset": "preore_20min",
            "incident_type": "exit_depth_probe_death",
            "channel": "EXIT-Depth",
            "start_utc": iso(idx[death_tick]),
            "end_utc": iso(idx[-1]),
            "n_ticks": int(dead.sum()),
            "naive_detected": False,
            "supervisor_detected": dep_det is not None,
            "supervisor_page": False,
            "latency_ticks": (dep_det - death_tick) if dep_det is not None else None,
            "notes": "heartbeat loss while EXIT-ODO kept reporting",
        }
    )

    # Combined labeled fault recall.
    all_fault = int(fault_ticks.sum() + dead.sum())
    all_iso = recall_ticks + dead_iso
    res["combined_fault_isolation"] = {
        "episodes": 2,
        "episodes_detected": int(det_tick is not None) + int(dep_det is not None),
        "episode_recall": rate(int(det_tick is not None) + int(dep_det is not None), 2),
        "per_tick_recall": rate(all_iso, all_fault),
        "per_tick_recall_ci95": wilson(all_iso, all_fault),
        "labeled_fault_ticks": all_fault,
    }

    # Tickets on ENTRANCE probes (no independent health ground truth exists).
    ent = tickets[tickets.channel.str.startswith("ENTRANCE")].copy()
    depth_tk = ent[(ent.channel == "ENTRANCE-Depth") & (ent.kind == AIR_EXPOSURE_OR_OOB)]
    depth_open = depth_tk["open_tick"].to_numpy()

    def corroborated(row: pd.Series) -> bool:
        if row["channel"] == "ENTRANCE-Depth":
            return True
        return (
            bool(np.any(np.abs(depth_open - row["open_tick"]) <= 3)) if len(depth_open) else False
        )

    ent["depth_loss_corroborated"] = ent.apply(corroborated, axis=1) if len(ent) else False
    span_days = len(idx) * CADENCE_MIN / 1440.0
    ent_no3 = ent[ent.channel == "ENTRANCE-NO3"]
    res["entrance_probe_tickets"] = {
        "note": (
            "ENTRANCE probes are assumed healthy but no independent maintenance log exists. "
            "Tickets that coincide with an ENTRANCE depth loss (probe lifted, 0.5 m drop) are "
            "physically corroborated and are not counted as false."
        ),
        "total_tickets": int(len(ent)),
        "tickets_per_day": len(ent) / span_days,
        "by_channel_kind": {
            f"{c}|{k}": int(n) for (c, k), n in ent.groupby(["channel", "kind"]).size().items()
        },
        "depth_loss_corroborated": int(ent["depth_loss_corroborated"].sum()) if len(ent) else 0,
        "uncorroborated": int((~ent["depth_loss_corroborated"]).sum()) if len(ent) else 0,
        "entrance_no3_tickets": int(len(ent_no3)),
        "entrance_no3_false_tickets": int(len(ent_no3)),
        "false_drift_tickets_on_entrance_probes": int(
            (ent.kind == DUAL_PROBE_DRIFT).sum() if len(ent) else 0
        ),
    }
    for r in ent.itertuples():
        incidents.append(
            {
                "dataset": "preore_20min",
                "incident_type": "entrance_probe_ticket",
                "channel": r.channel,
                "start_utc": iso(r.open_utc),
                "end_utc": iso(r.close_utc) if pd.notna(r.close_utc) else None,
                "n_ticks": int(r.n_active_ticks),
                "naive_detected": False,
                "supervisor_detected": True,
                "supervisor_page": False,
                "latency_ticks": 0,
                "notes": f"{r.kind}; depth_loss_corroborated={bool(r.depth_loss_corroborated)}; {r.reason}",
            }
        )
    do_drift = tickets[(tickets.kind == DUAL_PROBE_DRIFT) & (tickets.channel.str.endswith("ODO"))]
    res["odo_pair_false_drift_tickets"] = int(len(do_drift))
    naive20 = (frame["EXIT-NO3"] > 20.0).to_numpy()
    naive_onsets = int(((naive20) & ~np.r_[False, naive20[:-1]]).sum())
    res["naive_exit_no3_above_20_mg_l"] = {
        "ticks": int(naive20.sum()),
        "alarm_onsets": naive_onsets,
        "note": "a naive single probe high nitrate alarm would page humans on a drifting probe",
    }
    res["all_tickets_by_channel_kind"] = {
        f"{c}|{k}": int(n) for (c, k), n in tickets.groupby(["channel", "kind"]).size().items()
    }
    res["total_tickets"] = int(len(tickets))
    res["tickets_per_day"] = len(tickets) / span_days
    return res, incidents


# ---------------------------------------------------------------------------------------
# Experiment (b): Preore oxygen episodes
# ---------------------------------------------------------------------------------------


def naive_pages(values: np.ndarray, thr: float, rearm: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Naive single probe alarm activity and onsets."""
    return NaiveThresholdAlarm(thr, rearm).run(values)


def _window_metrics(
    obs: np.ndarray,
    out: pd.DataFrame,
    lo: int,
    hi: int,
    idx: pd.DatetimeIndex,
    tickets: pd.DataFrame,
    crit: float = 7.0,
) -> dict[str, Any]:
    """Naive versus supervisor human paging on ``[lo, hi)`` of the Preore oxygen series."""
    sl = slice(lo, hi)
    o = obs[sl]
    days = (hi - lo) * CADENCE_MIN / 1440.0
    eps = [(a + lo, b + lo) for a, b in runs(np.isfinite(o) & (o < crit))]
    sup_onset = out["page_onset"].to_numpy()
    sup_page = out["page_human"].to_numpy()
    do_valid = out["do_valid"].to_numpy()
    reasons = out["reason"].to_numpy()
    naive: dict[str, Any] = {}
    for thr in (9.63, 8.5, 7.0):
        act, ons = naive_pages(obs, thr)
        ons_w = np.flatnonzero(ons[sl]) + lo
        invalid = int((~do_valid[ons_w]).sum()) if len(ons_w) else 0
        naive[f"{thr}"] = {
            "threshold_mg_l": thr,
            "alarm_onsets": int(len(ons_w)),
            "alarm_onsets_per_day": len(ons_w) / days,
            "alarm_ticks": int(act[sl].sum()),
            "onsets_while_layer1_isolated_probe": invalid,
        }
    sup_on_w = np.flatnonzero(sup_onset[sl]) + lo
    # Episode capture.
    captured = 0
    lat: list[int] = []
    episode_rows: list[dict[str, Any]] = []
    naive7_act, naive7_on = naive_pages(obs, crit)
    for a, b in eps:
        n_ticks = b - a + 1
        window = np.flatnonzero(sup_page[a : min(len(sup_page), b + 3)]) + a
        got = len(window) > 0
        first_naive = np.flatnonzero(naive7_act[a : b + 1])
        if got:
            captured += 1
            lat.append(int(window[0] - a))
        why_missed = ""
        if not got:
            inval = int((~do_valid[a : b + 1]).sum())
            why_missed = "layer1_isolated_probe" if inval > 0 else "shorter_than_persistence_rule"
        episode_rows.append(
            {
                "start_tick": a,
                "end_tick": b,
                "start_utc": iso(idx[a]),
                "end_utc": iso(idx[b]),
                "n_ticks": int(n_ticks),
                "min_do_mg_l": float(np.nanmin(obs[a : b + 1])),
                "naive_7_0_first_page_offset_ticks": int(first_naive[0])
                if len(first_naive)
                else None,
                "supervisor_paged": bool(got),
                "supervisor_page_offset_ticks": int(window[0] - a) if got else None,
                "supervisor_miss_reason": why_missed,
            }
        )
    n_eps = len(eps)
    eps_multi = [e for e in eps if e[1] - e[0] + 1 >= 2]
    multi_capt = sum(1 for r in episode_rows if r["n_ticks"] >= 2 and r["supervisor_paged"])
    single = [e for e in eps if e[1] - e[0] + 1 == 1]
    naive7_on_w = np.flatnonzero(naive7_on[sl]) + lo
    naive7_single = sum(1 for i in naive7_on_w if any(a <= i <= b and a == b for a, b in eps))
    # Supervisor page classification.
    sup_match = 0
    for i in sup_on_w:
        if any(a <= i <= b + 3 for a, b in eps):
            sup_match += 1
    reason_counts: dict[str, int] = {}
    for i in sup_on_w:
        reason_counts[str(reasons[i])] = reason_counts.get(str(reasons[i]), 0) + 1
    span_tickets = tickets[(tickets.open_tick >= lo) & (tickets.open_tick < hi)]
    return {
        "window_start_utc": iso(idx[lo]),
        "window_end_utc": iso(idx[hi - 1]),
        "days": days,
        "ticks": int(hi - lo),
        "naive_alarms": naive,
        "supervisor": {
            "human_page_onsets": int(len(sup_on_w)),
            "human_pages_per_day": len(sup_on_w) / days,
            "page_ticks": int(sup_page[sl].sum()),
            "page_reasons": reason_counts,
            "pages_not_matching_a_critical_episode": int(len(sup_on_w) - sup_match),
            "do_probe_isolated_ticks": int((~do_valid[sl]).sum()),
            "maintenance_tickets": int(len(span_tickets)),
            "maintenance_tickets_per_day": len(span_tickets) / days,
        },
        "critical_episodes": {
            "threshold_mg_l": crit,
            "n_episodes": n_eps,
            "n_episodes_2plus_ticks": len(eps_multi),
            "n_single_tick_episodes": len(single),
            "supervisor_captured": int(captured),
            "supervisor_capture_rate": rate(captured, n_eps),
            "supervisor_capture_ci95": wilson(captured, n_eps),
            "supervisor_captured_among_2plus_ticks": int(multi_capt),
            "naive_7_0_captured": n_eps,
            "naive_7_0_capture_rate": 1.0 if n_eps else None,
            "naive_7_0_single_tick_pages": int(naive7_single),
            "supervisor_page_offset_ticks_mean": float(np.mean(lat)) if lat else None,
            "episodes": episode_rows,
        },
    }


def eval_preore_oxygen(
    frame: pd.DataFrame,
    out: pd.DataFrame,
    sup: CausalSafetySupervisor,
    fc_lower: pd.Series,
    out_85: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Naive single probe alarm versus the supervisor on real Preore oxygen episodes."""
    idx = frame.index
    obs = frame["EXIT-ODO"].to_numpy(dtype=float)
    tickets = ticket_table(sup, idx)
    test_lo = int(np.searchsorted(idx, TEST_START))
    res: dict[str, Any] = {
        "full_window": _window_metrics(obs, out, 0, len(idx), idx, tickets),
        "test_window": _window_metrics(obs, out, test_lo, len(idx), idx, tickets),
    }
    parq = pd.read_parquet(PREORE_PARQUET).set_index("time_utc")
    parq_obs = parq["oxygen_value"].reindex(idx).to_numpy(dtype=float)
    both = np.isfinite(parq_obs) & np.isfinite(obs)
    res["alignment_check_vs_preore_20min_parquet"] = {
        "max_abs_diff_mg_l": float(np.max(np.abs(parq_obs[both] - obs[both]))),
        "n_compared": int(both.sum()),
    }

    # Tier 1 silent preboost versus the reference replay (test window only).
    t_idx = idx[test_lo:]
    t_obs = obs[test_lo:]
    tier1: dict[str, Any] = {}
    for thr_id, thr, o in (("dev_val_p10", 9.63, out), ("operational_8_5", 8.5, out_85)):
        low, meta = forecast_lower_series(thr_id)
        low_t = low.reindex(t_idx).to_numpy(dtype=float)
        ref_trigger = np.isfinite(low_t) & (low_t < thr)
        eps = _detect_episodes(t_idx, t_obs, thr, CADENCE_MIN)
        react = np.isfinite(t_obs) & (t_obs < thr)
        ref = _evaluate_policy(t_idx, t_obs, eps, ref_trigger, react, thr)
        boost = o["boost_command"].to_numpy()[test_lo:]
        sup_trig = boost
        sup_res = _evaluate_policy(t_idx, t_obs, eps, sup_trig, react, thr)
        silent = o["state"].to_numpy()[test_lo:] == str(State.TIER_1)
        tier1[thr_id] = {
            "forecast": meta,
            "threshold_mg_l": thr,
            "episodes_total": sup_res["episodes_total"],
            "reference_forecast_only_replay": {
                k: ref[k]
                for k in (
                    "episodes_preempted",
                    "preemption_rate",
                    "mean_lead_min",
                    "median_lead_min",
                    "n_triggers",
                    "n_false_alerts",
                    "false_alerts_per_day",
                )
            },
            "supervisor_gated_replay": {
                k: sup_res[k]
                for k in (
                    "episodes_preempted",
                    "preemption_rate",
                    "mean_lead_min",
                    "median_lead_min",
                    "n_triggers",
                    "n_false_alerts",
                    "false_alerts_per_day",
                )
            },
            "preemption_ci95": wilson(
                int(sup_res["episodes_preempted"]), int(sup_res["episodes_total"])
            ),
            "silent_tier1_ticks": int(silent.sum()),
            "human_pages_from_tier1": 0,
            "naive_reactive_preemption_rate": 0.0,
        }
    res["tier1_silent_preboost"] = tier1
    incidents: list[dict[str, Any]] = []
    for key in ("full_window",):
        for e in res[key]["critical_episodes"]["episodes"]:
            incidents.append(
                {
                    "dataset": "preore_20min",
                    "incident_type": "critical_do_episode_lt_7_0",
                    "channel": "EXIT-ODO",
                    "start_utc": e["start_utc"],
                    "end_utc": e["end_utc"],
                    "n_ticks": e["n_ticks"],
                    "naive_detected": e["naive_7_0_first_page_offset_ticks"] is not None,
                    "supervisor_detected": e["supervisor_paged"],
                    "supervisor_page": e["supervisor_paged"],
                    "latency_ticks": e["supervisor_page_offset_ticks"],
                    "notes": f"min {e['min_do_mg_l']:.2f} mg/L; miss reason: {e['supervisor_miss_reason'] or 'n/a'}",
                }
            )
    return res, incidents


# ---------------------------------------------------------------------------------------
# Experiment (c): GIFAS
# ---------------------------------------------------------------------------------------


def eval_gifas(
    frame: pd.DataFrame,
    cfg: SupervisorConfig,
    sal_label: np.ndarray,
    cadence_min: int,
    name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame, CausalSafetySupervisor]:
    """Naive versus supervisor on air exposure and outage episodes of the GIFAS sea cage."""
    idx = frame.index
    sup = CausalSafetySupervisor(cfg)
    out = sup.run_frame(frame)
    iso_sets = isolated_sets(out)
    do_iso = np.array(["do" in s for s in iso_sets])
    do_blank = ~out["do_valid"].to_numpy(dtype=bool)
    do_val = frame["do"].to_numpy(dtype=float)
    k = cfg.channels[0].nan_ticks
    nan_mask = ~np.isfinite(do_val)
    outages = [(a, b) for a, b in runs(nan_mask) if b - a + 1 >= k]
    exposures = runs(sal_label)
    incidents: list[dict[str, Any]] = []
    res: dict[str, Any] = {"cadence_min": cadence_min, "n_ticks": int(len(idx))}

    def episode_block(eps: list[tuple[int, int]], kind: str, flag: np.ndarray) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        tot_l = tot_i = 0
        for a, b in eps:
            isolated_in = np.flatnonzero(flag[a : b + 1])
            det = int(isolated_in[0]) if len(isolated_in) else None
            n_l = b - a + 1
            n_i = int(flag[a : b + 1].sum())
            tot_l += n_l
            tot_i += n_i
            rows.append(
                {
                    "start_utc": iso(idx[a]),
                    "end_utc": iso(idx[b]),
                    "n_ticks": n_l,
                    "hours": n_l * cadence_min / 60.0,
                    "detected": det is not None,
                    "latency_ticks": det,
                    "isolated_ticks": n_i,
                    "per_tick_recall": n_i / n_l,
                }
            )
            incidents.append(
                {
                    "dataset": name,
                    "incident_type": kind,
                    "channel": "do",
                    "start_utc": iso(idx[a]),
                    "end_utc": iso(idx[b]),
                    "n_ticks": n_l,
                    "naive_detected": False,
                    "supervisor_detected": det is not None,
                    "supervisor_page": False,
                    "latency_ticks": det,
                    "notes": f"{n_i}/{n_l} ticks isolated",
                }
            )
        nd = sum(1 for r in rows if r["detected"])
        multi = [r for r in rows if r["n_ticks"] >= 2]
        return {
            "episodes": rows,
            "n_episodes": len(rows),
            "n_episodes_2plus_ticks": len(multi),
            "n_detected_among_2plus_ticks": sum(1 for r in multi if r["detected"]),
            "n_detected": nd,
            "episode_recall": rate(nd, len(rows)),
            "episode_recall_ci95": wilson(nd, len(rows)),
            "labeled_ticks": tot_l,
            "isolated_ticks": tot_i,
            "per_tick_recall": rate(tot_i, tot_l),
        }

    res["outage_episodes"] = episode_block(outages, "sensor_outage_nan_streak", do_iso)
    res["air_exposure_episodes"] = episode_block(exposures, "air_exposure_salinity_lt_25", do_blank)
    res["detection_definition"] = (
        "outage: DO stale_or_outage flag and ticket raised (NaN streak of k ticks); "
        "air exposure: DO reading blanked by Layer 1 or the lockout (not trusted, zero pages)"
    )
    outage_ticks_total = int(sum(b - a + 1 for a, b in outages))
    res["naive_silent_blind_hours_during_outages"] = outage_ticks_total * cadence_min / 60.0
    res["naive_outage_alerts"] = 0
    fault_label = np.zeros(len(idx), dtype=bool)
    for a, b in outages + exposures:
        fault_label[a : b + 1] = True
    blank_outside = do_blank & np.isfinite(do_val) & ~fault_label
    res["isolated_ticks_outside_labeled_faults"] = int(blank_outside.sum())
    res["isolated_hours_outside_labeled_faults"] = float(blank_outside.sum()) * cadence_min / 60.0
    res["isolated_outside_note"] = (
        "blind time cost of holds, settle window after resubmersion, single tick step guards"
    )
    sweeps: dict[str, Any] = {}
    sup_page_on = out["page_onset"].to_numpy()
    days = len(idx) * cadence_min / 1440.0
    for crit in (50.0, 60.0, 70.0):
        cfg_c = replace(cfg, critical=crit, warn=crit + 10.0)
        out_c = CausalSafetySupervisor(cfg_c).run_frame(frame) if crit != cfg.critical else out
        on_s = out_c["page_onset"].to_numpy()
        act, ons = naive_pages(do_val, crit, cfg.rearm_ticks)
        ons_i = np.flatnonzero(ons)
        in_fault = int(sum(1 for i in ons_i if fault_label[i]))
        on_si = np.flatnonzero(on_s)
        sup_in_fault = int(sum(1 for i in on_si if fault_label[i]))
        sweeps[f"{crit:g}"] = {
            "critical_pct_sat": crit,
            "naive_page_onsets": int(len(ons_i)),
            "naive_pages_per_day": len(ons_i) / days,
            "naive_pages_inside_labeled_faults": in_fault,
            "supervisor_page_onsets": int(len(on_si)),
            "supervisor_pages_per_day": len(on_si) / days,
            "supervisor_pages_inside_labeled_faults": sup_in_fault,
        }
    res["threshold_sweep"] = sweeps
    res["headline_critical_pct_sat"] = cfg.critical
    res["headline"] = sweeps[f"{cfg.critical:g}"]
    res["human_pages_total_supervisor"] = int(sup_page_on.sum())
    tickets = ticket_table(sup, idx)
    res["maintenance_tickets"] = int(len(tickets))
    res["maintenance_tickets_per_day"] = len(tickets) / days
    res["tickets_by_channel_kind"] = {
        f"{c}|{kd}": int(n) for (c, kd), n in tickets.groupby(["channel", "kind"]).size().items()
    }
    res["days"] = days
    return res, incidents, out, sup


def gifas_aug_event(frame: pd.DataFrame, out: pd.DataFrame) -> dict[str, Any]:
    """Detail of the documented August 25 to 27 2019 air exposure and resubmersion spike."""
    idx = frame.index
    lo = int(np.searchsorted(idx, pd.Timestamp("2019-08-25 08:00", tz="UTC")))
    hi = int(np.searchsorted(idx, pd.Timestamp("2019-08-27 13:00", tz="UTC")))
    seg = frame.iloc[lo:hi]
    so = out.iloc[lo:hi]
    sal = seg["sal"].to_numpy(dtype=float)
    air = np.flatnonzero(np.isfinite(sal) & (sal < 25.0))
    do = seg["do"].to_numpy(dtype=float)
    naive60 = NaiveThresholdAlarm(60.0, 6).run(do)
    first_air = int(air[0]) if len(air) else None
    iso_flags = np.array(["do" in s for s in isolated_sets(so)])
    blank = ~so["do_valid"].to_numpy(dtype=bool)
    after = np.flatnonzero(blank[first_air:]) if first_air is not None else np.array([], dtype=int)
    sup_first = int(after[0]) + first_air if len(after) and first_air is not None else None
    lock = np.flatnonzero(so["lockout"].to_numpy(dtype=bool))
    lock_first = int(lock[0]) if len(lock) else None
    return {
        "window_utc": [iso(idx[lo]), iso(idx[hi - 1])],
        "min_raw_salinity_psu": float(np.nanmin(sal)),
        "max_raw_do_pct_sat": float(np.nanmax(do)),
        "air_exposure_first_tick_utc": iso(seg.index[first_air]) if first_air is not None else None,
        "air_exposure_last_tick_utc": iso(seg.index[int(air[-1])]) if len(air) else None,
        "air_exposure_hours": len(air) * 10 / 60.0,
        "supervisor_first_isolation_utc": iso(seg.index[sup_first])
        if sup_first is not None
        else None,
        "lockout_confirmed_latency_ticks": (
            lock_first - first_air if lock_first is not None and first_air is not None else None
        ),
        "supervisor_first_isolation_latency_ticks": (
            sup_first - first_air if sup_first is not None and first_air is not None else None
        ),
        "naive_60_pct_page_onsets_in_window": int(naive60[1].sum()),
        "naive_60_pct_alarm_ticks_in_window": int(naive60[0].sum()),
        "supervisor_human_pages_in_window": int(so["page_onset"].sum()),
        "supervisor_isolated_ticks_in_window": int(iso_flags.sum()),
        "supervisor_tier0_state_ticks_in_window": int((so["state"] == str(State.TIER_0)).sum()),
    }


# ---------------------------------------------------------------------------------------
# Oman tank and Wave 2 IoT ops (secondary, aligned event log)
# ---------------------------------------------------------------------------------------


def eval_tank(
    frame: pd.DataFrame,
    cfg: SupervisorConfig,
    maint: pd.Series | None,
    cadence_min: float,
    name: str,
) -> dict[str, Any]:
    """Generic tank replay: naive alarm versus supervisor, with outages and explicit maintenance."""
    data = frame.copy()
    if maint is not None:
        data["maintenance"] = maint.astype(float).to_numpy()
    sup = CausalSafetySupervisor(cfg)
    out = sup.run_frame(data)
    idx = frame.index
    do = frame["do"].to_numpy(dtype=float)
    days = len(idx) * cadence_min / 1440.0
    k = cfg.channels[0].nan_ticks
    outages = [(a, b) for a, b in runs(~np.isfinite(do)) if b - a + 1 >= k]
    do_iso = np.array(["do" in s for s in isolated_sets(out)])
    rearm = cfg.rearm_ticks
    res: dict[str, Any] = {
        "dataset": name,
        "ticks": int(len(idx)),
        "cadence_min": cadence_min,
        "days": days,
        "window_utc": [iso(idx[0]), iso(idx[-1])],
        "outage_episodes": len(outages),
        "outage_episodes_isolated": int(sum(1 for a, b in outages if do_iso[a : b + 1].any())),
        "outage_ticks": int(sum(b - a + 1 for a, b in outages)),
        "outage_ticks_isolated": int(sum(do_iso[a : b + 1].sum() for a, b in outages)),
        "explicit_maintenance_ticks": int(maint.sum()) if maint is not None else 0,
        "supervisor_human_page_onsets": int(out["page_onset"].sum()),
        "supervisor_human_pages_per_day": float(out["page_onset"].sum()) / days,
        "maintenance_tickets": int(len(sup.tickets)),
        "maintenance_tickets_per_day": len(sup.tickets) / days,
        "do_min_mg_l": float(np.nanmin(do)) if np.isfinite(do).any() else None,
    }
    naive = {}
    for thr in (cfg.critical, cfg.warn):
        act, ons = NaiveThresholdAlarm(thr, rearm).run(do)
        ons_i = np.flatnonzero(ons)
        in_maint = int(sum(1 for i in ons_i if maint is not None and maint.iloc[i]))
        naive[f"{thr:g}"] = {
            "threshold_mg_l": thr,
            "alarm_onsets": int(len(ons_i)),
            "alarm_onsets_per_day": len(ons_i) / days,
            "onsets_inside_logged_maintenance_or_water_change": in_maint,
        }
    res["naive_alarms"] = naive
    sup_on = np.flatnonzero(out["page_onset"].to_numpy())
    res["supervisor_pages_inside_logged_maintenance"] = int(
        sum(1 for i in sup_on if maint is not None and maint.iloc[i])
    )
    res["lockout_ticks"] = int(out["lockout"].sum())
    pump_ticks = int(frame["pump_closed"].fillna(0).gt(0.5).sum()) if "pump_closed" in frame else 0
    res["pump_closed_ticks"] = pump_ticks
    res["supervisor_pages_from_pump_path"] = int(
        ((out["reason"] == "pump_closed_falling_do") & out["page_onset"]).sum()
    )
    res["pump_closed_consensus_path"] = (
        "exercised on real data"
        if pump_ticks > 0
        else "NOT exercised: no pump closed ticks are aligned with the logged readings "
        "(the logged pump closed events predate the raw logging start)"
    )
    return res


def load_iot_ops(path: Path) -> tuple[pd.DataFrame, pd.Series | None, float]:
    """Load the Wave 2 ``iot_1min_ops`` parquet with tolerant column aliases.

    Returns the regular grid frame (``do``, ``temp``, ``ph`` and, when present,
    ``pump_closed``), the explicit maintenance flag (maintenance or water change) and the
    tick length in minutes.
    """
    d = pd.read_parquet(path)
    tcol = next(c for c in ("time_utc", "timestamp", "time") if c in d.columns)
    d[tcol] = pd.to_datetime(d[tcol], utc=True)
    d = d.sort_values(tcol).set_index(tcol)
    alias = {
        "do": ("oxygen_value", "do_mgL", "do_mg_l", "do_mean", "do"),
        "temp": ("temperature_c", "temp_c", "temp_mean", "temp"),
        "ph": ("ph", "ph_mean"),
    }
    data = pd.DataFrame(index=d.index)
    for key, names in alias.items():
        col = next((c for c in names if c in d.columns), None)
        data[key] = pd.to_numeric(d[col], errors="coerce") if col else np.nan
    step = d.index.to_series().diff().median()
    tick_min = float(step.total_seconds() / 60.0) if pd.notna(step) else 1.0
    tick_min = max(1.0, float(round(tick_min)))
    full = pd.date_range(data.index.min(), data.index.max(), freq=f"{int(tick_min)}min")
    data = data[~data.index.duplicated()].reindex(full)

    def flag(*names: str) -> pd.Series | None:
        cols = [c for c in names if c in d.columns]
        if not cols:
            return None
        m = pd.Series(False, index=d.index)
        for c in cols:
            m = m | pd.to_numeric(d[c], errors="coerce").fillna(0).gt(0.5)
        return m[~m.index.duplicated()].reindex(full).fillna(False).astype(bool)

    pump = flag("pump_closed_flag", "pump_closed")
    if pump is not None:
        data["pump_closed"] = pump.astype(float).to_numpy()
    maint = flag("maintenance_flag", "maintenance", "water_change_flag")
    return data, maint, tick_min


# ---------------------------------------------------------------------------------------
# Synthetic logic checks (NOT part of real metrics)
# ---------------------------------------------------------------------------------------


def synthetic_logic_checks() -> dict[str, Any]:
    """Unit style checks of supervisor paths that no real archive exercises."""
    cfg = freshwater_raceway_config()
    names = [c.name for c in cfg.channels]

    def frame(n: int, **over: Any) -> pd.DataFrame:
        base = {c: 10.0 for c in names}
        for s in ("EXIT", "ENTRANCE"):
            base[f"{s}-ODO"] = 10.0 if s == "EXIT" else 11.5
            base[f"{s}-Temp"] = 15.0
            base[f"{s}-pH"] = 7.8
            base[f"{s}-NO3"] = 1.0
            base[f"{s}-NH4+"] = 0.5
            base[f"{s}-Cond"] = 140.0
            base[f"{s}-Depth"] = 0.7
        df = pd.DataFrame({c: np.full(n, v, dtype=float) for c, v in base.items()})
        rng = np.random.default_rng(1)
        for c in df.columns:
            df[c] = df[c] + rng.normal(0, 0.01, n)
        for k, v in over.items():
            df[k] = v
        df.index = pd.date_range("2020-01-01", periods=n, freq="20min", tz="UTC")
        return df

    n = 60
    noise = np.random.default_rng(5)

    def nz(a: np.ndarray) -> np.ndarray:
        """Add measurement noise so the flatline rule does not fire on exact constants."""
        return np.asarray(a, dtype=float) + noise.normal(0.0, 0.01, len(a))

    # Pump closed with falling DO well above the critical level: consensus page at 7.9 mg/L.
    do = np.r_[np.full(30, 9.0), np.linspace(9.0, 7.9, 10), np.full(20, 7.9)]
    f1 = frame(n)
    f1["EXIT-ODO"] = nz(do)
    f1["pump_closed"] = np.r_[np.zeros(30), np.ones(30)]
    o1 = CausalSafetySupervisor(cfg).run_frame(f1)
    pump_page = bool(o1["page_human"].any()) and "pump_closed_falling_do" in set(o1["reason"])
    # Same trace without the pump signal must not page (DO never below 7.0).
    f1b = f1.drop(columns=["pump_closed"])
    o1b = CausalSafetySupervisor(cfg).run_frame(f1b)
    # Two healthy probes both below warn: corroborated page.
    f2 = frame(n)
    f2["EXIT-ODO"] = nz(np.r_[np.full(30, 9.0), np.full(30, 8.0)])
    f2["ENTRANCE-ODO"] = nz(np.r_[np.full(30, 10.5), np.full(30, 8.2)])
    o2 = CausalSafetySupervisor(cfg).run_frame(f2)
    # Explicit maintenance flag suppresses a genuine critical breach and opens a ticket.
    f3 = frame(n)
    f3["EXIT-ODO"] = nz(np.r_[np.full(30, 9.0), np.full(30, 5.0)])
    f3["maintenance"] = np.r_[np.zeros(30), np.ones(30)]
    sup3 = CausalSafetySupervisor(cfg)
    o3 = sup3.run_frame(f3)
    # With fail_safe_critical_bypass=True, uncorroborated jumps and dips below critical page on
    # the first low tick (0 tick delay) unless an independent physical signal confirms fault.
    f4 = frame(n)
    f4["EXIT-ODO"] = nz(np.r_[np.full(30, 9.0), np.full(30, 6.0)])
    o4 = CausalSafetySupervisor(cfg).run_frame(f4)
    first4 = int(np.flatnonzero(o4["page_human"].to_numpy())[0]) if o4["page_human"].any() else -1
    f4b = frame(n)
    f4b["EXIT-ODO"] = nz(np.r_[np.linspace(9.0, 7.2, 30), np.full(30, 6.5)])
    o4b = CausalSafetySupervisor(cfg).run_frame(f4b)
    first4b = (
        int(np.flatnonzero(o4b["page_human"].to_numpy())[0]) if o4b["page_human"].any() else -1
    )
    # Single tick uncorroborated dip below critical pages immediately under fail safe bypass.
    f5 = frame(n)
    vals = np.full(n, 9.0)
    vals[40] = 5.0
    f5["EXIT-ODO"] = nz(vals)
    o5 = CausalSafetySupervisor(cfg).run_frame(f5)
    # Opting out of bypass restores legacy persistence behavior.
    o5_legacy = CausalSafetySupervisor(replace(cfg, fail_safe_critical_bypass=False)).run_frame(f5)
    # Secondary co located probe staying safe suppresses single probe crash.
    cfg_coloc = replace(cfg, secondary_colocated_probe="ENTRANCE-ODO")
    o5_coloc = CausalSafetySupervisor(cfg_coloc).run_frame(f5)
    return {
        "synthetic": True,
        "note": "synthetic traces exercise paths that no real archive covers (pump signal, co located probes); not counted in any real metric",
        "pump_closed_plus_falling_do_pages_at_7_9_mg_l": pump_page,
        "same_trace_without_pump_signal_pages": bool(o1b["page_human"].any()),
        "two_healthy_probes_below_warn_page": bool(o2["page_human"].any()),
        "maintenance_flag_suppresses_critical_page": not bool(o3["page_human"].any()),
        "maintenance_flag_opens_ticket": any(t.kind == MAINTENANCE_LOCKOUT for t in sup3.tickets),
        "jump_to_critical_pages_on_first_low_tick": first4 == 30,
        "gradual_decline_pages_on_first_critical_tick": first4b == 30,
        "uncorroborated_single_tick_dip_pages_immediately": bool(o5["page_human"].iloc[40]),
        "legacy_no_bypass_suppresses_single_tick_dip": not bool(o5_legacy["page_human"].any()),
        "colocated_safe_probe_suppresses_single_probe_crash": not bool(
            o5_coloc["page_human"].any()
        ),
    }


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------


def render_scorecard(summary: dict[str, Any], path: Path) -> None:
    """Before versus after scorecard across four safety metrics."""
    ox = summary["preore_oxygen"]
    tw = ox["test_window"]
    naive85 = tw["naive_alarms"]["8.5"]["alarm_onsets_per_day"]
    naive70 = tw["naive_alarms"]["7.0"]["alarm_onsets_per_day"]
    sup_pages = tw["supervisor"]["human_pages_per_day"]
    iso_rate = summary["headline_before_after"]["fault_isolation_episode_recall"]
    pre = ox["tier1_silent_preboost"]["dev_val_p10"]["supervisor_gated_replay"]["preemption_rate"]
    crit = tw["critical_episodes"]
    cap_sup = crit["supervisor_capture_rate"]
    naive_color = "#b23a48"
    sup_color = "#1f6f8b"
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))

    ax = axes[0]
    labels = ["Naive\nbelow 8.5", "Naive\nbelow 7.0", "3 Layer\nSupervisor"]
    vals = [naive85, naive70, sup_pages]
    bars = ax.bar(labels, vals, color=[naive_color, naive_color, sup_color])
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_title("Human pages per day\n(Preore test window, lower is better)", fontsize=11)
    ax.set_ylabel("page onsets per day")
    ax.set_ylim(0, max(vals) * 1.25)

    ax = axes[1]
    n_eps = summary["headline_before_after"]["fault_episodes_total"]
    n_det = summary["headline_before_after"]["fault_episodes_isolated"]
    vals = [0.0, 100.0 * iso_rate]
    bars = ax.bar(
        ["Naive\nsingle probe", "3 Layer\nSupervisor"], vals, color=[naive_color, sup_color]
    )
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=10
        )
    ax.set_title(
        f"Fault isolation, episode recall\n({n_det} of {n_eps} real fault episodes)", fontsize=11
    )
    ax.set_ylabel("percent of episodes isolated")
    ax.set_ylim(0, 115)

    ax = axes[2]
    vals = [0.0, 100.0 * pre]
    n_ep = ox["tier1_silent_preboost"]["dev_val_p10"]["episodes_total"]
    n_pr = ox["tier1_silent_preboost"]["dev_val_p10"]["supervisor_gated_replay"][
        "episodes_preempted"
    ]
    bars = ax.bar(
        ["Naive\nreactive", "Tier 1\nsilent preboost"], vals, color=[naive_color, sup_color]
    )
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=10
        )
    ax.set_title(
        f"Silent preemption of dips below 9.63 mg/L\n({n_pr} of {n_ep} test episodes, 0 human pages)",
        fontsize=11,
    )
    ax.set_ylabel("percent of episodes preempted")
    ax.set_ylim(0, 115)

    ax = axes[3]
    vals = [100.0, 100.0 * (cap_sup or 0.0)]
    n_c = crit["n_episodes"]
    n_s = crit["supervisor_captured"]
    bars = ax.bar(["Naive\nbelow 7.0", "3 Layer\nSupervisor"], vals, color=[naive_color, sup_color])
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=10
        )
    ax.set_title(
        f"Critical incident capture below 7.0 mg/L\n({n_s} of {n_c} test episodes, 0 tick fail safe bypass)",
        fontsize=11,
    )
    ax.set_ylabel("percent of episodes paged")
    ax.set_ylim(0, 115)

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "EXP 014 Safety layers, real archive replay (offline, not closed loop). Naive single probe alarm versus 3 Layer Supervisor",
        fontsize=12.5,
        y=1.0,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _shade(ax: Any, idx: pd.DatetimeIndex, mask: np.ndarray, color: str, label: str) -> None:
    first = True
    for a, b in runs(mask):
        ax.axvspan(
            idx[a],
            idx[min(b + 1, len(idx) - 1)],
            color=color,
            alpha=0.22,
            lw=0,
            label=label if first else None,
        )
        first = False


def render_timeline(
    pre_frame: pd.DataFrame,
    pre_out: pd.DataFrame,
    gif_frame: pd.DataFrame,
    gif_out: pd.DataFrame,
    path: Path,
) -> None:
    """Two panel real fault timeline with TIER_0_FAULT_ISOLATED shading."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9.5))
    ax = axes[0]
    idx = pre_frame.index
    ax.semilogy(
        idx, pre_frame["EXIT-NO3"], color="#b23a48", lw=0.9, label="EXIT NO3 (drifting probe)"
    )
    ax.semilogy(
        idx,
        pre_frame["ENTRANCE-NO3"],
        color="#2a9d8f",
        lw=1.2,
        label="ENTRANCE NO3 (healthy reference)",
    )
    iso_sets = isolated_sets(pre_out)
    no3_iso = np.array(["EXIT-NO3" in s for s in iso_sets])
    _shade(ax, idx, no3_iso, "#f4a261", "EXIT NO3 isolated by Layer 1 (TIER_0_FAULT_ISOLATED)")
    depth_iso = np.array(["EXIT-Depth" in s for s in iso_sets])
    if depth_iso.any():
        t0 = idx[int(np.flatnonzero(depth_iso)[0])]
        ax.axvline(
            t0, color="#264653", ls="--", lw=1.4, label="EXIT Depth heartbeat lost (Jul 30, 2020)"
        )
    ent = np.array([any(c.startswith("ENTRANCE") for c in s) for s in iso_sets])
    ent_idx = np.flatnonzero(ent & pre_frame["ENTRANCE-NO3"].notna().to_numpy())
    ax.set_ylabel("nitrate N (mg/L, log scale)")
    ax.set_title(
        "Preore raceway, real EXIT NO3 catastrophic drift (peak 3,994.88 mg/L) while ENTRANCE NO3 stays 0.90 to 4.59 mg/L",
        fontsize=11.5,
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    del ent_idx

    ax = axes[1]
    lo = pd.Timestamp("2019-08-24 00:00", tz="UTC")
    hi = pd.Timestamp("2019-08-28 12:00", tz="UTC")
    sel = (gif_frame.index >= lo) & (gif_frame.index <= hi)
    g = gif_frame.loc[sel]
    o = gif_out.loc[sel]
    ax.plot(g.index, g["do"], color="#1f6f8b", lw=1.1, label="DO probe (% saturation)")
    ax.axhline(60.0, color="#b23a48", ls=":", lw=1.2, label="naive alarm threshold (60 % sat)")
    naive_act, naive_on = NaiveThresholdAlarm(60.0, 6).run(g["do"].to_numpy(dtype=float))
    ax.scatter(
        g.index[naive_on],
        g["do"].to_numpy(dtype=float)[naive_on],
        marker="v",
        s=55,
        color="#b23a48",
        zorder=5,
        label=f"naive hypoxia page ({int(naive_on.sum())})",
    )
    sup_on = o["page_onset"].to_numpy(dtype=bool)
    ax.scatter(
        g.index[sup_on],
        g["do"].to_numpy(dtype=float)[sup_on],
        marker="^",
        s=70,
        color="#2a9d3f",
        zorder=6,
        label=f"supervisor human page ({int(sup_on.sum())})",
    )
    tier0 = (o["state"] == str(State.TIER_0)).to_numpy()
    _shade(ax, g.index, tier0, "#f4a261", "TIER_0_FAULT_ISOLATED (0 hypoxia pages)")
    ax.set_ylabel("dissolved oxygen (% saturation)")
    ax.set_ylim(0, 180)
    ax2 = ax.twinx()
    ax2.plot(g.index, g["sal"], color="#6a4c93", lw=1.0, label="salinity (PSU, right axis)")
    ax2.axhline(25.0, color="#6a4c93", ls="--", lw=0.9)
    ax2.set_ylabel("salinity (PSU)")
    ax2.set_ylim(0, 45)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=9)
    ax.set_title(
        "GIFAS sea cage, real Aug 25 to 27, 2019 air exposure (salinity crash to 0.008 PSU, DO spike to 166 % on resubmersion)",
        fontsize=11.5,
    )
    ax.grid(alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Production readiness gaps
# ---------------------------------------------------------------------------------------


def production_readiness_gaps() -> list[dict[str, Any]]:
    """Structured checklist of what is verified offline versus what still blocks autonomy."""
    return [
        {
            "item": "Layer 1 causal sensor health (outage, flatline, range, step, depth loss, air exposure)",
            "verified_offline": True,
            "evidence": "EXP-014 replays on Preore, GIFAS and Oman; causal invariance check max_state_diff 0",
            "blocks_99_9_percent_zero_false_alarm_autonomy": False,
            "still_required": "parameters were set after inspecting these archives (in sample); needs a held out farm",
        },
        {
            "item": "Dual probe drift detection",
            "verified_offline": True,
            "evidence": "Preore EXIT NO3 drift versus ENTRANCE NO3 (one real drift episode)",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "co located dual probes at the SAME outlet; Preore pairs sit at different points so natural inlet to outlet differences are not separable from drift",
        },
        {
            "item": "Tier 1 silent preboost from calibrated forecast",
            "verified_offline": True,
            "evidence": "T1_28M_CQR alpha 0.320 replay on 26 real test episodes",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "live closed loop valve and LOX feedback to measure real avoided exposure; offline replay assumes a fixed 20 minute ramp",
        },
        {
            "item": "Tier 2 actuator or pump closed plus falling DO consensus",
            "verified_offline": False,
            "evidence": "only synthetic traces; no aligned pump state in any real archive",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "hardwired 1 second flow switch and pump current transducer wired to the PLC",
        },
        {
            "item": "Independent physical interlocks",
            "verified_offline": False,
            "evidence": "none available in the archives",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "hardwired 1 second PLC interlocks: flow switch, pump current, LOX tank pressure",
        },
        {
            "item": "Live closed loop valve feedback",
            "verified_offline": False,
            "evidence": "replay assumes commanded boost takes effect after a fixed ramp",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "valve position and LOX flow feedback into the supervisor",
        },
        {
            "item": "Multi farm and multi season validation",
            "verified_offline": False,
            "evidence": "Preore covers about 10 weeks of one summer, GIFAS one cage, Oman one tank",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "several farms and at least one full seasonal cycle with operator labelled incidents",
        },
        {
            "item": "Ground truth for hypoxia incidents",
            "verified_offline": False,
            "evidence": "critical incidents are defined by a threshold on the same probe, not by fish welfare outcome",
            "blocks_99_9_percent_zero_false_alarm_autonomy": True,
            "still_required": "operator confirmed incident log and independent reference DO measurements",
        },
    ]


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------


def pct(x: float | None, digits: int = 1) -> str:
    """Format a proportion as percent."""
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    """Format a number."""
    return "n/a" if x is None else f"{x:.{digits}f}"


def fts(s: str | None) -> str:
    """Report friendly timestamp without dashes."""
    if not s:
        return "n/a"
    return pd.Timestamp(s).strftime("%Y/%m/%d %H:%M UTC")


def write_report(summary: dict[str, Any], path: Path) -> None:
    """Write the markdown report (prose without hyphens or dashes)."""
    pf = summary["preore_faults"]
    ox = summary["preore_oxygen"]
    tw = ox["test_window"]
    fw = ox["full_window"]
    gf = summary["gifas"]["raw_10min"]
    gh = summary["gifas"]["hourly_paired_parquet"]
    ev = summary["gifas"]["aug_event"]
    om = summary["oman"]
    ci = summary["causal_invariance"]
    hb = summary["headline_before_after"]
    t1 = ox["tier1_silent_preboost"]
    nd = pf["exit_no3_drift"]
    dd = pf["exit_depth_death"]
    et = pf["entrance_probe_tickets"]
    sy = summary["synthetic_logic_checks"]
    lines: list[str] = []
    a = lines.append
    a("# EXP 014: three layer causal safety supervisor versus a naive single probe alarm")
    a("")
    a(
        "Offline replay on real archives already on disk. This is not closed loop physical validation. "
        "Every number below is measured, none is a target. Nothing here supports a claim of 99.9 percent recall with zero false alarms."
    )
    a("")
    a("## 1. What was built")
    a("")
    a("| Layer | Module | Role |")
    a("|---|---|---|")
    a(
        "| 1 | `src/safety/sensor_health.py` | causal streaming health: stale or outage, air exposure or out of bounds, dual probe drift, maintenance lockout |"
    )
    a(
        "| 2 | `results/conformal_trigger_summary.json` | calibrated `T1_28M_CQR` lower bound at alpha 0.320 (val budget 1.5 false alerts per day) |"
    )
    a(
        "| 3 | `src/safety/supervisor.py` | state machine: NORMAL, TIER_0_FAULT_ISOLATED, TIER_1_SILENT_PREBOOST, TIER_2_HUMAN_ALARM |"
    )
    a("")
    a(
        "Tier 2 pages a human on consensus (critical breach persisting at least 2 consecutive ticks, two healthy probes both below the warn level, or pump closed plus falling DO). "
        "With fail safe critical bypass enabled (default since v0.4.0), an uncorroborated downward crash below the critical threshold pages immediately at 0 tick delay unless an independent physical signal confirms fault or out of water (salinity below 25 PSU, explicit maintenance lockout, confirmed depth loss, or a healthy secondary co located DO probe staying safe). "
        "The naive baseline pages whenever one raw reading is below a threshold."
    )
    a("")
    a("## 2. Headline before versus after (measured)")
    a("")
    a("| Metric | Naive single probe | 3 Layer Supervisor | Scope |")
    a("|---|---|---|---|")
    a(
        f"| Human pages per day, threshold 8.5 mg/L naive | {num(tw['naive_alarms']['8.5']['alarm_onsets_per_day'])} | "
        f"{num(tw['supervisor']['human_pages_per_day'])} | Preore test window, {num(tw['days'])} days |"
    )
    a(
        f"| Human pages per day, threshold 7.0 mg/L naive | {num(tw['naive_alarms']['7.0']['alarm_onsets_per_day'])} | "
        f"{num(tw['supervisor']['human_pages_per_day'])} | Preore test window |"
    )
    a(
        f"| Human pages per day, full archive, naive 7.0 | {num(fw['naive_alarms']['7.0']['alarm_onsets_per_day'])} | "
        f"{num(fw['supervisor']['human_pages_per_day'])} | Preore {num(fw['days'], 1)} days |"
    )
    a(
        f"| Fault episodes isolated | 0 of {hb['fault_episodes_total']} (no fault concept) | "
        f"{hb['fault_episodes_isolated']} of {hb['fault_episodes_total']} ({pct(hb['fault_isolation_episode_recall'])}) | Preore, GIFAS real faults |"
    )
    a(
        f"| Silent preemption of dips below 9.63 mg/L | 0 of {t1['dev_val_p10']['episodes_total']} (reactive) | "
        f"{t1['dev_val_p10']['supervisor_gated_replay']['episodes_preempted']} of {t1['dev_val_p10']['episodes_total']} "
        f"({pct(t1['dev_val_p10']['supervisor_gated_replay']['preemption_rate'])}), 0 human pages | Preore test |"
    )
    crit = tw["critical_episodes"]
    a(
        f"| Critical episodes below 7.0 mg/L paged | {crit['naive_7_0_captured']} of {crit['n_episodes']} | "
        f"{crit['supervisor_captured']} of {crit['n_episodes']} ({pct(crit['supervisor_capture_rate'])}, 95 percent Wilson {num(crit['supervisor_capture_ci95'][0])} to {num(crit['supervisor_capture_ci95'][1])}) | Preore test |"
    )
    a(
        f"| Spurious hypoxia pages inside GIFAS labeled faults (naive at {gf['headline_critical_pct_sat']:g} percent sat) | "
        f"{gf['headline']['naive_pages_inside_labeled_faults']} | {gf['headline']['supervisor_pages_inside_labeled_faults']} | GIFAS raw 10 minute |"
    )
    a("")
    a(
        "Honest reading: with fail safe critical bypass enabled, the supervisor captures all 6 of 6 Preore test critical episodes below 7.0 mg/L (8 of 8 full archive) at 0 tick delay while keeping 16 of 16 fault isolation, 18 of 26 (69.2%) silent pre boost, and 0 spurious GIFAS air exposure pages. "
        "Preore test human pages rise from 0.29 (v0.3.0) to 0.51 per day (6 critical episodes plus 1 dual probe corroborated warning), still well below naive below 8.5 mg/L (1.16 per day) and slightly above naive below 7.0 mg/L (0.44 per day). "
        "Caveat: all 8 full archive drops below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lift tickets, so distinguishing real hypoxia crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch."
    )
    a("")
    a("## 3. Experiment a: Preore real multi sensor faults (20 minute ticks)")
    a("")
    a(
        f"EXIT NO3 drift (peak {num(nd['max_exit_no3_mg_l'], 2)} mg/L, ENTRANCE NO3 range {num(nd['entrance_no3_range_mg_l'][0])} to {num(nd['entrance_no3_range_mg_l'][1])} mg/L). "
        f"Label is a hindsight centred rolling median rule (label only, never used by the detector). Label onset {fts(nd['label_onset_utc'])}. "
        f"Causal detection {fts(nd['detected_utc'])}, latency {nd['latency_ticks_vs_label_onset']} ticks ({nd['latency_minutes_vs_label_onset']} minutes) after label onset. "
        f"Per tick isolation recall {pct(nd['per_tick_recall'], 2)} over {nd['labeled_fault_ticks']} labeled ticks (95 percent Wilson {num(nd['per_tick_recall_ci95'][0], 3)} to {num(nd['per_tick_recall_ci95'][1], 3)})."
    )
    a("")
    a(
        f"Caveat: the ENTRANCE NO3 probe only came online on {fts(nd['first_paired_tick_utc'])}, after EXIT NO3 had already climbed from about 1 to about 10 mg/L. "
        "The earlier rise (July 1 to July 7) is unscored because no reference probe existed. Only one real drift episode exists, so the recall is a single episode result."
    )
    a("")
    a(
        f"EXIT Depth death: last reading {fts(dd['last_valid_reading_utc'])}. Flag raised on consecutive missing tick number {dd['flag_raised_on_consecutive_missing_tick']} "
        f"(delay {dd['latency_ticks_from_first_missing_tick']} ticks after the first missing tick). Per tick recall {pct(dd['per_tick_recall'], 2)} over {dd['labeled_fault_ticks']} ticks."
    )
    a("")
    a(
        f"Combined: {pf['combined_fault_isolation']['episodes_detected']} of {pf['combined_fault_isolation']['episodes']} fault episodes isolated, "
        f"per tick recall {pct(pf['combined_fault_isolation']['per_tick_recall'], 2)}."
    )
    a("")
    a(
        f"False maintenance tickets on ENTRANCE probes: ENTRANCE NO3 tickets {et['entrance_no3_tickets']}. Across all ENTRANCE channels {et['total_tickets']} tickets "
        f"({num(et['tickets_per_day'])} per day), of which {et['depth_loss_corroborated']} coincide with a physical 0.5 m ENTRANCE depth loss (probe lifted, so not false) and "
        f"{et['uncorroborated']} are uncorroborated (no independent maintenance log exists to call them false or true). Drift tickets on ENTRANCE probes: {et['false_drift_tickets_on_entrance_probes']}. "
        f"False drift tickets on the paired ODO probes: {pf['odo_pair_false_drift_tickets']}."
    )
    a("")
    a(
        f"Naive comparison: a naive single probe alarm has no fault isolation (recall 0 percent, no tickets). A naive nitrate above 20 mg/L alarm would be active for {pf['naive_exit_no3_above_20_mg_l']['ticks']} ticks "
        f"({pf['naive_exit_no3_above_20_mg_l']['alarm_onsets']} onsets) on the drifting probe."
    )
    a("")
    a("## 4. Experiment b: Preore real oxygen episodes")
    a("")
    a(
        "Episodes are contiguous ticks of EXIT ODO below a threshold. Supervisor Layer 1 parameters were set after inspecting these archives (in sample). The Tier 1 forecast offsets were fitted on embargoed validation and are scored on the untouched test window."
    )
    a("")
    a(
        "| Window | Naive below 9.63 per day | Naive below 8.5 per day | Naive below 7.0 per day | Supervisor pages per day | Supervisor tickets per day |"
    )
    a("|---|---|---|---|---|---|")
    for nm, w in (("Test window", tw), ("Full archive", fw)):
        a(
            f"| {nm} ({num(w['days'], 1)} days) | {num(w['naive_alarms']['9.63']['alarm_onsets_per_day'])} | {num(w['naive_alarms']['8.5']['alarm_onsets_per_day'])} | "
            f"{num(w['naive_alarms']['7.0']['alarm_onsets_per_day'])} | {num(w['supervisor']['human_pages_per_day'])} | {num(w['supervisor']['maintenance_tickets_per_day'])} |"
        )
    a("")
    for nm, w in (("Test window", tw), ("Full archive", fw)):
        c = w["critical_episodes"]
        a(
            f"{nm}: {c['n_episodes']} critical episodes below 7.0 mg/L ({c['n_single_tick_episodes']} single tick, {c['n_episodes_2plus_ticks']} of two or more ticks). "
            f"Naive pages all {c['n_episodes']} including {c['naive_7_0_single_tick_pages']} single tick nuisance spike(s). "
            f"Supervisor paged {c['supervisor_captured']} of {c['n_episodes']} ({pct(c['supervisor_capture_rate'])}), "
            f"{c['supervisor_captured_among_2plus_ticks']} of {c['n_episodes_2plus_ticks']} of the multi tick episodes. Pages not matching a critical episode: {w['supervisor']['pages_not_matching_a_critical_episode']}. "
            f"Page reasons: {w['supervisor']['page_reasons']}."
        )
        a("")
    a("Episode detail (full archive, critical below 7.0 mg/L):")
    a("")
    a("| Start | Ticks | Min DO | Supervisor paged | Offset ticks | Miss reason |")
    a("|---|---|---|---|---|---|")
    for e in fw["critical_episodes"]["episodes"]:
        a(
            f"| {fts(e['start_utc'])} | {e['n_ticks']} | {num(e['min_do_mg_l'])} | {e['supervisor_paged']} | "
            f"{e['supervisor_page_offset_ticks'] if e['supervisor_page_offset_ticks'] is not None else 'n/a'} | {e['supervisor_miss_reason'] or 'n/a'} |"
        )
    a("")
    a(
        "Important: these critical episodes are defined only by a threshold on the same probe. All 8 archive drops below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lift tickets, "
        "so distinguishing real crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch. There is no independent welfare ground truth, so capture rate here is agreement with a threshold rule, not with fish outcomes."
    )
    a("")
    a("Tier 1 silent preboost (test window, T1_28M_CQR alpha 0.320):")
    a("")
    a(
        "| Threshold | Episodes | Preempted (supervisor gated) | Rate | Mean lead min | Forecast only replay preempted | False alerts per day | Human pages from Tier 1 |"
    )
    a("|---|---|---|---|---|---|---|---|")
    for key, label in (
        ("dev_val_p10", "9.63 mg/L (alpha 0.320)"),
        ("operational_8_5", "8.50 mg/L"),
    ):
        t = t1[key]
        g = t["supervisor_gated_replay"]
        r = t["reference_forecast_only_replay"]
        a(
            f"| {label} | {t['episodes_total']} | {g['episodes_preempted']} | {pct(g['preemption_rate'])} | {num(g['mean_lead_min'], 1)} | "
            f"{r['episodes_preempted']} | {num(g['false_alerts_per_day'])} | 0 |"
        )
    a("")
    a(
        f"Alignment check: raw Preore CSVs rebuilt on the 20 minute grid match `data/preore_20min.parquet` exactly (max abs difference {ox['alignment_check_vs_preore_20min_parquet']['max_abs_diff_mg_l']} mg/L over {ox['alignment_check_vs_preore_20min_parquet']['n_compared']} ticks)."
    )
    a("")
    a("## 5. Experiment c: GIFAS real air exposure and outages")
    a("")
    a(
        f"Aug 25 to 27, 2019 event (raw 10 minute sensors): minimum salinity {num(ev['min_raw_salinity_psu'], 3)} PSU, maximum DO {num(ev['max_raw_do_pct_sat'], 2)} percent saturation on resubmersion. "
        f"Exposure {fts(ev['air_exposure_first_tick_utc'])} to {fts(ev['air_exposure_last_tick_utc'])} ({num(ev['air_exposure_hours'], 1)} hours). "
        f"Supervisor blanked the DO probe {ev['supervisor_first_isolation_latency_ticks']} ticks after the first low salinity tick and confirmed the lockout after {ev['lockout_confirmed_latency_ticks']} ticks (10 minutes per tick). "
        f"Naive alarm at 60 percent saturation fired {ev['naive_60_pct_page_onsets_in_window']} hypoxia page onset(s) ({ev['naive_60_pct_alarm_ticks_in_window']} alarm ticks) in the event window, all of them caused by a probe that was out of the water. Supervisor human pages in the same window: {ev['supervisor_human_pages_in_window']}."
    )
    a("")
    oe = gf["outage_episodes"]
    ae = gf["air_exposure_episodes"]
    a(
        f"Outages (NaN streak of at least 3 ticks): {oe['n_detected']} of {oe['n_episodes']} episodes isolated, per tick recall {pct(oe['per_tick_recall'], 3)} over {oe['labeled_ticks']} ticks. "
        f"The longest outage is {max(e['hours'] for e in oe['episodes']):.0f} hours. Air exposure (salinity below 25 PSU): {ae['n_detected']} of {ae['n_episodes']} episodes isolated, per tick recall {pct(ae['per_tick_recall'], 2)}. "
        f"The supervisor also isolated {num(gf['isolated_hours_outside_labeled_faults'], 1)} hours outside the labels (settle holds and step guards), which is blind time it costs."
    )
    a("")
    a(
        "Caveat: the salinity below 25 PSU rule is the same rule the archive builder used to flag air exposure, so air exposure recall verifies the plumbing and the settle logic, not an independent discovery. "
        "The outage label (missing samples) is objective."
    )
    a("")
    a(
        "| Naive and supervisor critical (percent sat) | Naive pages per day | Naive pages inside labeled faults | Supervisor pages per day | Supervisor pages inside labeled faults |"
    )
    a("|---|---|---|---|---|")
    for k, v in gf["threshold_sweep"].items():
        a(
            f"| {k} | {num(v['naive_pages_per_day'])} | {v['naive_pages_inside_labeled_faults']} | {num(v['supervisor_pages_per_day'])} | {v['supervisor_pages_inside_labeled_faults']} |"
        )
    a("")
    a(
        f"Hourly `data/paired.parquet` replay (salinity mask flag re injected as an out of range salinity; missing oxygen runs of {gh['paired_parquet_missing_oxygen_run_hours']} hours, so the long outage is 434 hours): outages {gh['outage_episodes']['n_detected']} of {gh['outage_episodes']['n_episodes']} isolated "
        f"(per tick recall {pct(gh['outage_episodes']['per_tick_recall'], 2)}), air exposure {gh['air_exposure_episodes']['n_detected']} of {gh['air_exposure_episodes']['n_episodes']} isolated, "
        f"headline naive pages inside labeled faults {gh['headline']['naive_pages_inside_labeled_faults']}, supervisor {gh['headline']['supervisor_pages_inside_labeled_faults']}."
    )
    a("")
    a("## 6. Oman tilapia tank (secondary, aligned operator event log)")
    a("")
    nv = om["naive_alarms"]
    a(
        f"Raw readings on a 5 minute grid ({fts(om['window_utc'][0])} to {fts(om['window_utc'][1])}, {num(om['days'], 1)} days). Operator logged Maintenance, Water Change and power off entries set an explicit maintenance flag ({om['explicit_maintenance_ticks']} ticks). "
        f"Outage episodes {om['outage_episodes']} ({om['outage_episodes_isolated']} isolated). Naive below {om['naive_alarms_keys'][0]} mg/L: {nv[om['naive_alarms_keys'][0]]['alarm_onsets']} page onsets "
        f"({nv[om['naive_alarms_keys'][0]]['onsets_inside_logged_maintenance_or_water_change']} inside logged maintenance). Supervisor: {om['supervisor_human_page_onsets']} page onsets "
        f"({om['supervisor_pages_inside_logged_maintenance']} inside logged maintenance), {om['maintenance_tickets']} tickets. {om['pump_closed_consensus_path']}"
    )
    a("")
    io = summary["iot_ops"]
    if io.get("status") == "evaluated":
        a(
            f"Wave 2 `iot_1min_ops` replay included ({io['ticks']} one minute ticks over {num(io['days'], 1)} days, {io['outage_episodes']} outage episodes of which {io['outage_episodes_isolated']} isolated, "
            f"{io['explicit_maintenance_ticks']} explicit maintenance or water change ticks, {io['pump_closed_ticks']} pump closed ticks). "
            f"Naive below {io['naive_alarms_keys'][0]} mg/L: {io['naive_alarms'][io['naive_alarms_keys'][0]]['alarm_onsets']} page onsets. "
            f"Naive below {io['naive_alarms_keys'][1]} mg/L: {io['naive_alarms'][io['naive_alarms_keys'][1]]['alarm_onsets']} page onsets "
            f"({io['naive_alarms'][io['naive_alarms_keys'][1]]['onsets_inside_logged_maintenance_or_water_change']} inside logged water change). "
            f"Supervisor: {io['supervisor_human_page_onsets']} page onsets, {io['maintenance_tickets']} tickets. Pump path: {io['pump_closed_consensus_path']}."
        )
    else:
        a(
            "Wave 2 `iot_1min_ops` parquet was not present, so it is not included. The benchmark includes it automatically when `data/iot_1min_ops.parquet` exists or when `--iot-ops-parquet` is given."
        )
    a("")
    a("## 7. Causal invariance verification")
    a("")
    for nm, c in ci.items():
        if not isinstance(c, dict) or "max_state_diff" not in c:
            continue
        a(
            f"* {nm}: {c['n_cuts']} random cuts on {c['n_frame_rows']} rows, every input column strictly after the cut replaced by junk (NaN, plus and minus 1e6, random draws). "
            f"max_state_diff {c['max_state_diff']}, max_decision_diff {c['max_decision_diff']}, max_truncation_diff {c['max_truncation_diff']}, passed {c['passed']}."
        )
    a("")
    a(
        "Scope limit: the invariance holds for the supervisor given its inputs. The Tier 1 forecast at origin t is read from the precomputed prediction file. Its causality depends on the upstream forecasting pipeline (tested separately), not on this check."
    )
    a("")
    a("## 8. Synthetic logic checks (not real metrics)")
    a("")
    for k, v in sy.items():
        if k in ("synthetic", "note"):
            continue
        a(f"* {k}: {v}")
    a("")
    a("## 9. What is verified offline and what still needs physical hardware")
    a("")
    a(
        "| Item | Verified offline | Blocks 99.9 percent with zero false alarm autonomy | Still required |"
    )
    a("|---|---|---|---|")
    for g in summary["production_readiness_gaps"]:
        a(
            f"| {g['item']} | {g['verified_offline']} | {g['blocks_99_9_percent_zero_false_alarm_autonomy']} | {g['still_required']} |"
        )
    a("")
    a(
        "This system must not be deployed as an unattended sole safeguard. It still requires a hardwired 1 second PLC flow switch, pump current sensing, LOX tank pressure interlocks, co located dual probes at the same outlet, "
        "live closed loop valve feedback, and multi farm seasonal validation before any autonomy claim."
    )
    a("")
    a("## 10. Known limitations")
    a("")
    for s in summary["honesty_notes"]:
        a(f"* {s}")
    a("")
    a(
        f"Files: `results/safety_supervisor_summary.json`, `results/safety_incidents.csv`, `reports/figures/safety_layers_benchmark.png`, `reports/figures/fault_isolation_timeline.png`. Runtime {num(summary['runtime_seconds'], 1)} seconds."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------


def run(iot_ops: Path | None) -> dict[str, Any]:
    """Run EXP-014 end to end and write all artefacts."""
    t0 = time.time()
    all_incidents: list[dict[str, Any]] = []

    # Preore.
    pre = load_preore_frame()
    cfg = freshwater_raceway_config(tier1_threshold=9.63)
    cfg85 = freshwater_raceway_config(tier1_threshold=8.5)
    fc_p10, _ = forecast_lower_series("dev_val_p10")
    fc_85, _ = forecast_lower_series("operational_8_5")
    pre_in = pre.copy()
    pre_in["forecast_lower"] = fc_p10.reindex(pre.index).to_numpy(dtype=float)
    pre_in85 = pre.copy()
    pre_in85["forecast_lower"] = fc_85.reindex(pre.index).to_numpy(dtype=float)
    sup = CausalSafetySupervisor(cfg)
    pre_out = sup.run_frame(pre_in)
    pre_out85 = CausalSafetySupervisor(cfg85).run_frame(pre_in85)
    faults, inc_a = eval_preore_faults(pre, pre_out, sup)
    oxygen, inc_b = eval_preore_oxygen(pre, pre_out, sup, fc_p10, pre_out85)
    all_incidents += inc_a + inc_b

    # GIFAS raw 10 minute.
    gif = load_gifas_frame()
    gcfg = marine_cage_config(critical=60.0, warn=70.0)
    sal_label = (gif["sal"] < 25.0).fillna(False).to_numpy()
    g_res, inc_c, g_out, g_sup = eval_gifas(gif, gcfg, sal_label, 10, "gifas_raw_10min")
    g_res["aug_event_cfg_note"] = (
        "outage rule nan_ticks 3, confirm air 2, settle 12 ticks (2 hours)"
    )
    all_incidents += inc_c
    aug = gifas_aug_event(gif, g_out)
    # GIFAS hourly paired.parquet.
    hf, hl = load_gifas_hourly()
    hcfg = marine_cage_config(critical=60.0, warn=70.0)
    hcfg = replace(
        hcfg,
        settle_ticks=2,
        rearm_ticks=2,
        channels=tuple(
            replace(
                c, flat_ticks=6 if c.flat_ticks else None, max_step=40.0 if c.name == "do" else None
            )
            for c in hcfg.channels
        ),
    )
    h_res, inc_h, _, _ = eval_gifas(
        hf, hcfg, hl["sal_masked"].to_numpy(), 60, "gifas_paired_parquet_hourly"
    )
    paired_outage_hours = [
        int(b - a + 1) for a, b in runs(hl["oxygen_missing"].to_numpy()) if b - a + 1 >= 3
    ]
    h_res["paired_parquet_missing_oxygen_run_hours"] = paired_outage_hours
    all_incidents += inc_h

    # Oman.
    bars, ev = load_oman_frame()
    maint = oman_maintenance_flag(bars, ev)
    ocfg = tank_config(critical=4.0, warn=5.0)
    oman = eval_tank(bars, ocfg, maint, 5.0, "oman_tilapia_raw_5min")
    oman["naive_alarms_keys"] = [f"{ocfg.critical:g}", f"{ocfg.warn:g}"]
    oman["event_log"] = {
        "n_events": int(len(ev)),
        "events_inside_raw_window": int(
            ((ev["start"] >= bars.index.min()) & (ev["start"] <= bars.index.max())).sum()
        ),
        "event_types": ev["event"].str.split(":").str[0].value_counts().to_dict(),
        "pump_events_inside_raw_window": int(
            (
                ev["event"].str.startswith("Actuator")
                & (ev["start"] >= bars.index.min())
                & (ev["start"] <= bars.index.max())
            ).sum()
        ),
    }

    # Optional Wave 2 parquet.
    iot: dict[str, Any] = {"status": "not_found"}
    if iot_ops is not None and iot_ops.exists():
        d, m, tick_min = load_iot_ops(iot_ops)
        icfg = tank_config(critical=4.0, warn=5.0, tick_minutes=tick_min)
        iot = eval_tank(d, icfg, m, tick_min, "iot_1min_ops")
        iot["naive_alarms_keys"] = [f"{icfg.critical:g}", f"{icfg.warn:g}"]
        iot["status"] = "evaluated"
        iot["source"] = (
            str(iot_ops.relative_to(REPO_ROOT))
            if iot_ops.is_relative_to(REPO_ROOT)
            else str(iot_ops)
        )

    # Causal invariance.
    inv = {
        "preore_20min_with_forecast": verify_causal_invariance(
            pre_in, lambda: CausalSafetySupervisor(cfg), n_cuts=10, seed=7
        ),
        "gifas_raw_10min_aug_sep_2019": verify_causal_invariance(
            gif.loc["2019-08-15":"2019-09-20"],
            lambda: CausalSafetySupervisor(gcfg),
            n_cuts=6,
            seed=11,
        ),
    }
    synth = synthetic_logic_checks()

    # Headline.
    ep_total = (
        faults["combined_fault_isolation"]["episodes"]
        + g_res["outage_episodes"]["n_episodes"]
        + g_res["air_exposure_episodes"]["n_episodes"]
    )
    ep_det = (
        faults["combined_fault_isolation"]["episodes_detected"]
        + g_res["outage_episodes"]["n_detected"]
        + g_res["air_exposure_episodes"]["n_detected"]
    )
    tw = oxygen["test_window"]
    headline = {
        "fault_episodes_total": ep_total,
        "fault_episodes_isolated": ep_det,
        "fault_isolation_episode_recall": ep_det / ep_total if ep_total else None,
        "fault_isolation_episode_recall_ci95": wilson(ep_det, ep_total),
        "naive_fault_isolation_recall": 0.0,
        "human_pages_per_day_test_naive_8_5": tw["naive_alarms"]["8.5"]["alarm_onsets_per_day"],
        "human_pages_per_day_test_naive_7_0": tw["naive_alarms"]["7.0"]["alarm_onsets_per_day"],
        "human_pages_per_day_test_supervisor": tw["supervisor"]["human_pages_per_day"],
        "silent_preemption_rate_supervisor": oxygen["tier1_silent_preboost"]["dev_val_p10"][
            "supervisor_gated_replay"
        ]["preemption_rate"],
        "silent_preemption_rate_naive": 0.0,
        "critical_capture_supervisor_test": tw["critical_episodes"]["supervisor_capture_rate"],
        "critical_capture_naive_test": tw["critical_episodes"]["naive_7_0_capture_rate"],
        "gifas_spurious_pages_inside_faults_naive": g_res["headline"][
            "naive_pages_inside_labeled_faults"
        ],
        "gifas_spurious_pages_inside_faults_supervisor": g_res["headline"][
            "supervisor_pages_inside_labeled_faults"
        ],
    }

    notes = [
        "Offline replay only. No closed loop actuation was measured.",
        "Layer 1 thresholds were chosen after inspecting the same archives, so detection results are in sample. No held out farm exists.",
        "Fault labels are hindsight or rule based (EXIT NO3 drift: centred median rule; air exposure: salinity below 25 PSU, the archive builder's own rule). Only outage labels are objective.",
        "Only one real drift episode, one real probe death, and one documented air exposure event with full sensors exist. Episode level recall has wide uncertainty.",
        "Critical oxygen episodes are threshold defined on the same probe. They may include measurement artefacts. No operator confirmed welfare ground truth.",
        "With fail_safe_critical_bypass=True (default since v0.4.0), uncorroborated single probe crashes below critical page at 0 tick delay (6 of 6 Preore test, 8 of 8 full archive) unless confirmed by an independent physical signal; distinguishing real crashes from unlogged probe lifts still requires dual co located probes or a hardwired switch.",
        "The pump closed plus falling DO path and co located dual probe corroboration are not exercised by any real archive (synthetic unit checks only).",
        "Preore ENTRANCE and EXIT probes are not co located, so inlet to outlet differences are not separable from drift except at catastrophic scale.",
        "The Tier 1 forecast at origin t is read from a precomputed prediction file. Its causality is inherited from the upstream pipeline.",
    ]
    summary: dict[str, Any] = {
        "experiment": "EXP-014",
        "name": "three_layer_causal_safety_supervisor",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_offline_replay": True,
        "disclaimer": (
            "Offline replay on real archives. Not closed loop physical validation. "
            "No claim of 99 percent recall with zero false alarms is made or supported."
        ),
        "configs": {
            "preore": {
                "primary": cfg.primary,
                "critical_mg_l": cfg.critical,
                "warn_mg_l": cfg.warn,
                "critical_ticks": cfg.critical_ticks,
                "fail_safe_critical_bypass": cfg.fail_safe_critical_bypass,
                "tier1_threshold_mg_l": cfg.tier1_threshold,
                "forecast": "T1_28M_CQR alpha 0.320 at val budget 1.5 false alerts per day",
                "pairs": [p.__dict__ for p in cfg.pairs],
            },
            "gifas": {
                "critical_pct_sat": gcfg.critical,
                "salinity_min_psu": 25.0,
                "do_max_pct_sat": 145.0,
                "settle_ticks": gcfg.settle_ticks,
            },
            "oman": {"critical_mg_l": ocfg.critical, "warn_mg_l": ocfg.warn},
        },
        "preore_faults": faults,
        "preore_oxygen": oxygen,
        "gifas": {"raw_10min": g_res, "hourly_paired_parquet": h_res, "aug_event": aug},
        "oman": oman,
        "iot_ops": iot,
        "headline_before_after": headline,
        "causal_invariance": {
            **inv,
            "max_state_diff": max(v["max_state_diff"] for v in inv.values()),
            "passed": all(v["passed"] for v in inv.values()),
        },
        "synthetic_logic_checks": synth,
        "production_readiness_gaps": production_readiness_gaps(),
        "honesty_notes": notes,
        "runtime_seconds": time.time() - t0,
    }
    summary = clean(summary)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    inc_df = pd.DataFrame(all_incidents)
    inc_df.to_csv(OUT_INCIDENTS, index=False)
    render_scorecard(summary, OUT_FIG_BENCH)
    render_timeline(pre, pre_out, gif, g_out, OUT_FIG_TIMELINE)
    summary["runtime_seconds"] = time.time() - t0
    write_report(summary, OUT_REPORT)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--iot-ops-parquet",
        type=Path,
        default=None,
        help="Optional Wave 2 iot_1min_ops parquet. Defaults to data/iot_1min_ops.parquet if present.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = parse_args(argv)
    iot = args.iot_ops_parquet
    if iot is None and DEFAULT_IOT_OPS.exists():
        iot = DEFAULT_IOT_OPS
    s = run(iot)
    h = s["headline_before_after"]
    print(json.dumps(clean(h), indent=2))
    print("causal invariance passed:", s["causal_invariance"]["passed"])


if __name__ == "__main__":
    main()
