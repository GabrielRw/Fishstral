"""Offline historical proactive aeration trigger replay on real Preore 20 minute data.

This module is strictly an OFFLINE HISTORICAL REPLAY (`is_offline_replay: true`) on
recorded Preore Campaign 3 raceway exit dissolved oxygen measurements. It does NOT
constitute closed loop physical farm validation, does not model water flow or gas
transfer dynamics, and assumes a fixed 20 minute valve ramp delay without feedback
effects on subsequent dissolved oxygen measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CADENCE_MIN = 20
CADENCE_H = CADENCE_MIN / 60.0
VALVE_RAMP_MIN = 20
LOOKAHEAD_STEPS = (1, 2, 3)
LOOKAHEAD_MINUTES = (20, 40, 60)
PREEMPTION_WINDOW_MIN = 180


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        ts = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return obj


def _derive_threshold_strict_dev_val(
    df: pd.DataFrame,
    val_start_utc: pd.Timestamp,
    test_start_utc: pd.Timestamp,
    quantile: float = 0.10,
) -> float:
    """Compute empirical quantile strictly from dev and val observations."""
    times = pd.to_datetime(df["time_utc"], utc=True)
    mask = times < test_start_utc
    if "oxygen_observed" in df.columns:
        mask &= df["oxygen_observed"].fillna(False).astype(bool)
    vals = (
        pd.to_numeric(df.loc[mask, "oxygen_value"], errors="coerce").dropna().to_numpy(dtype=float)
    )
    if len(vals) == 0:
        raise ValueError("No valid dev and val observations available to derive threshold")
    return float(np.quantile(vals, quantile))


def _detect_episodes(
    times: pd.DatetimeIndex,
    values: np.ndarray,
    threshold: float,
    cadence_min: int = CADENCE_MIN,
) -> list[dict[str, Any]]:
    """Detect contiguous episodes strictly below threshold on a regular timeline."""
    episodes: list[dict[str, Any]] = []
    cur_indices: list[int] = []

    def _flush() -> None:
        if not cur_indices:
            return
        i0, i1 = cur_indices[0], cur_indices[-1]
        ep_vals = values[cur_indices]
        episodes.append(
            {
                "episode_id": len(episodes) + 1,
                "start_idx": int(i0),
                "end_idx": int(i1),
                "start_utc": times[i0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": times[i1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_ticks": int(len(cur_indices)),
                "duration_min": int(len(cur_indices) * cadence_min),
                "min_oxygen_mg_l": float(np.min(ep_vals)),
                "mean_oxygen_mg_l": float(np.mean(ep_vals)),
            }
        )

    for idx, val in enumerate(values):
        if np.isfinite(val) and val < threshold:
            if cur_indices:
                gap_min = (times[idx] - times[cur_indices[-1]]).total_seconds() / 60.0
                if gap_min > cadence_min * 1.5:
                    _flush()
                    cur_indices = []
            cur_indices.append(idx)
        else:
            if cur_indices:
                _flush()
                cur_indices = []
    _flush()
    return episodes


def _build_policy_triggers(
    timeline_times: pd.DatetimeIndex,
    obs_values: np.ndarray,
    preds_df: pd.DataFrame,
    threshold: float,
    policy_spec: dict[str, Any],
    lookahead_hours: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean (trigger_mask, eligible_mask) aligned to timeline_times."""
    if policy_spec["kind"] == "reactive":
        eligible = np.isfinite(obs_values)
        trigger = eligible & (obs_values < threshold)
        return trigger, eligible

    model_id = str(policy_spec["model_id"])
    col = str(policy_spec["field"])
    sub = preds_df.loc[preds_df["model_id"] == model_id].copy()
    sub["origin_utc"] = pd.to_datetime(sub["origin_utc"], utc=True)
    sub["horizon_min"] = (
        (pd.to_numeric(sub["horizon_h"], errors="coerce") * 60.0).round().astype(int)
    )
    target_mins = {int(round(h * 60.0)) for h in lookahead_hours}
    sub = sub.loc[sub["horizon_min"].isin(target_mins)].copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")

    grouped = sub.groupby("origin_utc")[col].agg(
        count_finite=lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum()),
        min_val=lambda s: (
            float(np.nanmin(s.to_numpy(dtype=float)))
            if np.isfinite(s.to_numpy(dtype=float)).any()
            else np.nan
        ),
    )
    min_series = grouped["min_val"].reindex(timeline_times).to_numpy(dtype=float)
    eligible = np.isfinite(min_series)
    trigger = eligible & (min_series < threshold)
    return trigger, eligible


def _evaluate_policy(
    timeline_times: pd.DatetimeIndex,
    obs_values: np.ndarray,
    episodes: list[dict[str, Any]],
    trigger: np.ndarray,
    reactive_trigger: np.ndarray,
    threshold: float,
    cadence_min: int = CADENCE_MIN,
    valve_ramp_min: int = VALVE_RAMP_MIN,
    preemption_window_min: int = PREEMPTION_WINDOW_MIN,
    lookahead_steps: Sequence[int] = LOOKAHEAD_STEPS,
) -> dict[str, Any]:
    """Compute operational replay metrics for a single trigger policy."""
    n = len(timeline_times)
    total_days = max(cadence_min / 1440.0, float((n * cadence_min) / 1440.0))
    ramp_steps = max(1, int(round(valve_ramp_min / cadence_min)))
    pre_window_steps = max(ramp_steps, int(round(preemption_window_min / cadence_min)))
    max_lookahead_step = max(lookahead_steps)

    # A trigger fired at tick i activates aeration starting at tick i + ramp_steps
    # (fixed 20 minute valve ramp delay).
    active = np.zeros(n, dtype=bool)
    reactive_active = np.zeros(n, dtype=bool)
    for i in range(n):
        if trigger[i] and i + ramp_steps < n:
            active[i + ramp_steps] = True
        if reactive_trigger[i] and i + ramp_steps < n:
            reactive_active[i + ramp_steps] = True

    episodes_total = len(episodes)
    episodes_preempted = 0
    lead_times_min: list[float] = []
    reactive_exposure_min = 0
    policy_exposure_min = 0
    total_episode_exposure_min = 0

    is_below = np.isfinite(obs_values) & (obs_values < threshold)

    for ep_idx, ep in enumerate(episodes):
        i0, i1 = ep["start_idx"], ep["end_idx"]
        ep_ticks = list(range(i0, i1 + 1))
        total_episode_exposure_min += len(ep_ticks) * cadence_min

        # Under reactive probing, exposure occurs on any episode tick where the
        # valve has not yet completed its ramp from an earlier observed breach.
        for t_idx in ep_ticks:
            if not reactive_active[t_idx]:
                reactive_exposure_min += cadence_min
            if not active[t_idx]:
                policy_exposure_min += cadence_min

        # Preemption requires a trigger strictly BEFORE episode onset (at least
        # one 20 minute ramp interval earlier), strictly AFTER any prior episode
        # ended, and strictly WHILE observed oxygen is still at or above threshold
        # (so reactive probing always scores 0 percent preemption honestly).
        prev_end = episodes[ep_idx - 1]["end_idx"] if ep_idx > 0 else -1
        lo = max(0, i0 - pre_window_steps, prev_end + 1)
        hi = i0 - ramp_steps
        if hi >= lo:
            cand_slice = trigger[lo : hi + 1] & (~is_below[lo : hi + 1])
            pre_hits = np.flatnonzero(cand_slice) + lo
            if len(pre_hits) > 0:
                episodes_preempted += 1
                earliest = int(pre_hits[0])
                lead_times_min.append(float((i0 - earliest) * cadence_min))

    avoided_exposure_min = reactive_exposure_min - policy_exposure_min

    # False alert: proactive trigger fired while observed DO is at or above
    # threshold, yet zero observed ticks inside the next 20 to 60 minutes fall
    # below threshold.
    n_triggers = int(trigger.sum())
    n_false_alerts = 0
    for i_np in np.flatnonzero(trigger):
        i = int(i_np)
        if is_below[i]:
            continue
        fut_hi = min(n, i + max_lookahead_step + 1)
        if i + 1 >= fut_hi:
            # Cannot confirm at very end of series; do not penalize edge.
            continue
        if not is_below[i + 1 : fut_hi].any():
            n_false_alerts += 1

    trigger_hours_per_day = float((n_triggers * cadence_min / 60.0) / total_days)
    reactive_hours_per_day = float((int(reactive_trigger.sum()) * cadence_min / 60.0) / total_days)
    duty_overhead_hours_per_day = float(trigger_hours_per_day - reactive_hours_per_day)
    false_alerts_per_day = float(n_false_alerts / total_days)

    return {
        "episodes_total": int(episodes_total),
        "episodes_preempted": int(episodes_preempted),
        "preemption_rate": float(episodes_preempted / episodes_total)
        if episodes_total > 0
        else None,
        "mean_lead_min": float(np.mean(lead_times_min)) if lead_times_min else None,
        "median_lead_min": float(np.median(lead_times_min)) if lead_times_min else None,
        "total_episode_exposure_min": int(total_episode_exposure_min),
        "reactive_exposure_min": int(reactive_exposure_min),
        "policy_exposure_min": int(policy_exposure_min),
        "avoided_exposure_min": int(avoided_exposure_min),
        "avoided_exposure_pct_of_reactive": (
            float(100.0 * avoided_exposure_min / reactive_exposure_min)
            if reactive_exposure_min > 0
            else None
        ),
        "n_triggers": int(n_triggers),
        "n_false_alerts": int(n_false_alerts),
        "trigger_hours_per_day": trigger_hours_per_day,
        "duty_overhead_hours_per_day": duty_overhead_hours_per_day,
        "false_alerts_per_day": false_alerts_per_day,
    }


POLICY_SPECS: tuple[dict[str, Any], ...] = (
    {"policy_id": "reactive_probe", "label": "Reactive probe (DO < thr)", "kind": "reactive"},
    {
        "policy_id": "T1_28M_median",
        "label": "Timestral 28M T1 median",
        "kind": "proactive",
        "model_id": "T1_28M",
        "field": "point_estimate",
    },
    {
        "policy_id": "T1_28M_q10",
        "label": "Timestral 28M T1 q10",
        "kind": "proactive",
        "model_id": "T1_28M",
        "field": "q10",
    },
    {
        "policy_id": "T1_median",
        "label": "Timestral 5M T1 median",
        "kind": "proactive",
        "model_id": "T1",
        "field": "point_estimate",
    },
    {
        "policy_id": "AquaPatch_point",
        "label": "AquaPatch point",
        "kind": "proactive",
        "model_id": "AquaPatch",
        "field": "point_estimate",
    },
    {
        "policy_id": "X_res_point",
        "label": "XGBoost residual point",
        "kind": "proactive",
        "model_id": "X_res",
        "field": "point_estimate",
    },
)


def run_aeration_replay(
    data_path: Path,
    preds_path: Path,
    out_json: Path,
    out_fig: Path,
    val_start_utc: str = "2020-08-11T22:00:00Z",
    test_start_utc: str = "2020-08-25T16:20:00Z",
) -> dict[str, Any]:
    """Run offline historical proactive aeration trigger replay and render figure."""
    df = pd.read_parquet(data_path)
    if "is_synthetic" in df.columns and df["is_synthetic"].fillna(False).astype(bool).any():
        raise ValueError("Refusing to run aeration replay on synthetic data")
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df = df.sort_values("time_utc").reset_index(drop=True)

    val_ts = pd.Timestamp(val_start_utc)
    test_ts = pd.Timestamp(test_start_utc)
    p10_thr = _derive_threshold_strict_dev_val(df, val_ts, test_ts, quantile=0.10)

    preds = pd.read_parquet(preds_path)
    preds = preds.loc[preds["split"].astype(str) == "test"].copy()
    preds["origin_utc"] = pd.to_datetime(preds["origin_utc"], utc=True)

    test_df = (
        df.loc[df["time_utc"] >= test_ts].copy().sort_values("time_utc").reset_index(drop=True)
    )
    timeline = pd.DatetimeIndex(test_df["time_utc"])
    obs = pd.to_numeric(test_df["oxygen_value"], errors="coerce").to_numpy(dtype=float)

    lookahead_hours = [s * CADENCE_H for s in LOOKAHEAD_STEPS]
    welfare_7_episodes = _detect_episodes(timeline, obs, threshold=7.0, cadence_min=CADENCE_MIN)

    threshold_configs = [
        {
            "threshold_id": "dev_val_p10",
            "label": "Dev plus val p10",
            "threshold_mg_l": p10_thr,
            "derivation": "Empirical 10th percentile computed strictly on Preore 20 minute dev plus val splits",
        },
        {
            "threshold_id": "operational_8_5",
            "label": "Operational trout buffer 8.5 mg/L",
            "threshold_mg_l": 8.5,
            "derivation": "Fixed trout operational watch level below 9.63 mg/L baseline",
        },
    ]

    thresholds_out: dict[str, Any] = {}
    trigger_cache: dict[tuple[str, str], np.ndarray] = {}

    for tcfg in threshold_configs:
        thr_id = str(tcfg["threshold_id"])
        thr_val = float(str(tcfg["threshold_mg_l"]))
        episodes = _detect_episodes(timeline, obs, threshold=thr_val, cadence_min=CADENCE_MIN)
        reactive_trig, _ = _build_policy_triggers(
            timeline, obs, preds, thr_val, POLICY_SPECS[0], lookahead_hours
        )

        policies_out: dict[str, Any] = {}
        for spec in POLICY_SPECS:
            pid = str(spec["policy_id"])
            trig, elig = _build_policy_triggers(
                timeline, obs, preds, thr_val, spec, lookahead_hours
            )
            trigger_cache[(thr_id, pid)] = trig
            res = _evaluate_policy(
                timeline_times=timeline,
                obs_values=obs,
                episodes=episodes,
                trigger=trig,
                reactive_trigger=reactive_trig,
                threshold=thr_val,
                cadence_min=CADENCE_MIN,
                valve_ramp_min=VALVE_RAMP_MIN,
                preemption_window_min=PREEMPTION_WINDOW_MIN,
                lookahead_steps=LOOKAHEAD_STEPS,
            )
            res["label"] = spec["label"]
            res["kind"] = spec["kind"]
            res["eligible_origins"] = int(elig.sum())
            policies_out[pid] = res

        thresholds_out[thr_id] = {
            "label": tcfg["label"],
            "threshold_mg_l": thr_val,
            "derivation": tcfg["derivation"],
            "n_ticks_below": int((np.isfinite(obs) & (obs < thr_val)).sum()),
            "episodes_total": int(len(episodes)),
            "episodes": episodes,
            "policies": policies_out,
        }

    total_days = float((len(timeline) * CADENCE_MIN) / 1440.0)
    payload: dict[str, Any] = {
        "is_offline_replay": True,
        "dataset_id": "preore_20min",
        "site_id": "PREORE_20M",
        "oxygen_unit": "mg/L",
        "split": "test",
        "test_start_utc": timeline[0],
        "test_end_utc": timeline[-1],
        "n_test_ticks": int(len(timeline)),
        "total_test_days": total_days,
        "cadence_min": CADENCE_MIN,
        "valve_ramp_min": VALVE_RAMP_MIN,
        "lookahead_minutes": list(LOOKAHEAD_MINUTES),
        "preemption_window_min": PREEMPTION_WINDOW_MIN,
        "disclaimer": (
            "Offline historical replay on real Preore 20 minute raceway exit dissolved oxygen data. "
            "NOT closed loop physical farm validation. Assumes a fixed 20 minute valve ramp lead time "
            "with no simulated flow dynamics, liquid oxygen injection feedback, or fish behavior response."
        ),
        "welfare_reference_7_0": {
            "threshold_mg_l": 7.0,
            "n_ticks_below": int((np.isfinite(obs) & (obs < 7.0)).sum()),
            "episodes_total": int(len(welfare_7_episodes)),
            "episodes": welfare_7_episodes,
            "note": "Reported strictly for context on acute trout stress frequency in test split.",
        },
        "thresholds": thresholds_out,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(_clean_json(payload), fh, indent=2)

    _render_replay_figure(
        timeline=timeline,
        obs=obs,
        preds=preds,
        payload=payload,
        trigger_cache=trigger_cache,
        out_fig=out_fig,
    )
    return payload


def _render_replay_figure(
    timeline: pd.DatetimeIndex,
    obs: np.ndarray,
    preds: pd.DataFrame,
    payload: dict[str, Any],
    trigger_cache: dict[tuple[str, str], np.ndarray],
    out_fig: Path,
) -> None:
    """Render clean 2 panel offline historical aeration replay figure."""
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: zoom around the deepest late August and early September drops.
    ax0 = axes[0]
    thr_85 = float(payload["thresholds"]["operational_8_5"]["threshold_mg_l"])
    thr_p10 = float(payload["thresholds"]["dev_val_p10"]["threshold_mg_l"])

    zoom_start = pd.Timestamp("2020-09-02T18:00:00Z")
    zoom_end = pd.Timestamp("2020-09-07T06:00:00Z")
    zmask = (timeline >= zoom_start) & (timeline <= zoom_end)
    if zmask.sum() < 20:
        zmask = np.ones(len(timeline), dtype=bool)

    zt = timeline[zmask]
    zo = obs[zmask]
    ax0.plot(zt, zo, color="#1f2937", linewidth=1.3, label="Observed exit DO")
    ax0.axhline(
        thr_p10,
        color="#d97706",
        linestyle="--",
        linewidth=1.0,
        label=f"Dev plus val p10 ({thr_p10:.2f} mg/L)",
    )
    ax0.axhline(
        thr_85,
        color="#dc2626",
        linestyle=":",
        linewidth=1.2,
        label="Operational buffer (8.50 mg/L)",
    )

    # Overlay Timestral 28M T1 q10 triggers and reactive triggers on 8.5 mg/L.
    t_q10 = trigger_cache[("operational_8_5", "T1_28M_q10")][zmask]
    t_react = trigger_cache[("operational_8_5", "reactive_probe")][zmask]
    if t_q10.any():
        ax0.scatter(
            zt[t_q10],
            np.full(int(t_q10.sum()), 8.58),
            marker="^",
            s=36,
            color="#2563eb",
            alpha=0.85,
            zorder=5,
            label="Proactive trigger (T1 28M q10)",
        )
    if t_react.any():
        ax0.scatter(
            zt[t_react],
            np.full(int(t_react.sum()), 8.32),
            marker="v",
            s=32,
            color="#dc2626",
            alpha=0.85,
            zorder=5,
            label="Reactive trigger (observed DO)",
        )

    ax0.set_title(
        "Preore 20 minute test drops and triggers (offline replay)", fontsize=11, fontweight="bold"
    )
    ax0.set_ylabel("Dissolved oxygen (mg/L)")
    ax0.set_xlabel("UTC timestamp")
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower left", fontsize=8, frameon=True)

    # Right panel: preemption rate vs false alerts per day across both thresholds.
    ax1 = axes[1]
    policy_ids = [spec["policy_id"] for spec in POLICY_SPECS if spec["kind"] == "proactive"]
    short_labels = ["T1 28M\nmedian", "T1 28M\nq10", "T1 5M\nmedian", "AquaPatch", "X res"]
    x = np.arange(len(policy_ids))
    width = 0.36

    p10_rates = [
        100.0 * (payload["thresholds"]["dev_val_p10"]["policies"][pid]["preemption_rate"] or 0.0)
        for pid in policy_ids
    ]
    b85_rates = [
        100.0
        * (payload["thresholds"]["operational_8_5"]["policies"][pid]["preemption_rate"] or 0.0)
        for pid in policy_ids
    ]
    bars1 = ax1.bar(
        x - width / 2,
        p10_rates,
        width,
        color="#d97706",
        alpha=0.88,
        label=f"Dev plus val p10 ({thr_p10:.2f} mg/L)",
    )
    bars2 = ax1.bar(
        x + width / 2,
        b85_rates,
        width,
        color="#2563eb",
        alpha=0.88,
        label="Operational buffer (8.50 mg/L)",
    )

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Preempted episodes (%)")
    ax1.set_title("Episode preemption rate (20 min valve ramp)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        "Offline historical aeration trigger replay (real Preore 20 min data, not closed loop validation)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline historical proactive aeration replay."
    )
    parser.add_argument("--data", default="data/preore_20min.parquet")
    parser.add_argument("--preds", default="results/preore_20min_predictions.parquet")
    parser.add_argument("--out-json", default="results/aeration_replay.json")
    parser.add_argument("--out-fig", default="reports/figures/aeration_replay.png")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_aeration_replay(
        data_path=Path(args.data),
        preds_path=Path(args.preds),
        out_json=Path(args.out_json),
        out_fig=Path(args.out_fig),
    )
    print(
        f"[replay] is_offline_replay={payload['is_offline_replay']} saved {args.out_json} and {args.out_fig}"
    )
    for thr_id, tinfo in payload["thresholds"].items():
        print(
            f"  Threshold {thr_id} ({tinfo['threshold_mg_l']:.2f} mg/L): {tinfo['episodes_total']} episodes"
        )
        for pid, pinfo in tinfo["policies"].items():
            rate = pinfo["preemption_rate"]
            rate_str = f"{100.0 * rate:.1f}%" if rate is not None else "n/a"
            lead = pinfo["mean_lead_min"]
            lead_str = f"{lead:.1f}m" if lead is not None else "n/a"
            print(
                f"    {pid:16s} preempted={pinfo['episodes_preempted']}/{pinfo['episodes_total']} ({rate_str}) "
                f"lead={lead_str} avoided={pinfo['avoided_exposure_min']}m "
                f"overhead={pinfo['duty_overhead_hours_per_day']:.2f}h/d "
                f"fa/d={pinfo['false_alerts_per_day']:.2f}"
            )


if __name__ == "__main__":
    main()
