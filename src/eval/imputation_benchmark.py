"""Zero shot retrospective bidirectional sensor gap imputation benchmark.

Strictly retrospective offline only (`strictly_retrospective_offline_only: true`).
Bidirectional imputation reads genuine observed measurements AFTER a missing block,
so it is valid strictly for offline historical gap recovery, compliance logs, and
post hoc data cleaning. NEVER run bidirectional imputation before forward forecasting.

Evaluates 4 zero shot methods on identical deterministic non overlapping masked gap
blocks across:
  1. Preore 20 minute trout raceway exit dissolved oxygen (`data/preore_20min.parquet`, mg/L)
  2. GIFAS sea cage 1 hour dissolved oxygen (`data/paired.parquet`, pct_sat)

Gap lengths: 16, 32, and 64 ticks with 128 ticks of clean observed context on both sides.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from timestral_ops import TimestralImputer

TIMESTRAL_5M_REPO = "mistralai/Timestral-5M"
TIMESTRAL_5M_REVISION = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
TIMESTRAL_28M_REPO = "mistralai/Timestral-28M"
TIMESTRAL_28M_REVISION = "49b26409ac87b5935539a5d8ffe7f397b720db47"

LEFT_CTX = 128
RIGHT_CTX = 128
GAP_LENGTHS: tuple[int, ...] = (16, 32, 64)
METHODS: tuple[str, ...] = (
    "linear_interpolation",
    "timestral_5m_forward",
    "timestral_ops_5m_bidir",
    "timestral_ops_28m_bidir",
)

STRICT_RETROSPECTIVE_NOTE = (
    "Strictly retrospective offline only. Bidirectional imputation reads observed "
    "sensor readings AFTER each gap. It is intended solely for offline historical "
    "gap recovery and compliance logs. Never run bidirectional imputation before "
    "forward forecasting."
)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        ts = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return obj


def _evenly_spaced_non_overlapping_starts(
    seg_start: int,
    seg_end_inclusive: int,
    gap_len: int,
    n_blocks: int,
    left_ctx: int = LEFT_CTX,
    right_ctx: int = RIGHT_CTX,
) -> list[int]:
    """Place n_blocks evenly spaced non overlapping gaps inside one clean segment."""
    interior_start = seg_start + left_ctx
    interior_end_excl = seg_end_inclusive + 1 - right_ctx
    usable = interior_end_excl - interior_start
    needed = n_blocks * gap_len
    if usable < needed:
        raise ValueError(
            f"Segment [{seg_start}, {seg_end_inclusive}] usable interior {usable} "
            f"too short for {n_blocks} blocks of length {gap_len}"
        )
    if n_blocks == 1:
        offset = (usable - gap_len) // 2
        return [interior_start + offset]

    slack = usable - needed
    # Spread slack evenly across (n_blocks + 1) margins including outer padding
    starts: list[int] = []
    for k in range(n_blocks):
        pad_before = int(round((k + 1) * slack / (n_blocks + 1)))
        starts.append(interior_start + k * gap_len + pad_before)

    # Verify strict non overlap and context bounds
    for k, s in enumerate(starts):
        e = s + gap_len
        assert s - left_ctx >= seg_start, f"Left context breach at block {k}"
        assert e + right_ctx <= seg_end_inclusive + 1, f"Right context breach at block {k}"
        if k > 0:
            prev_e = starts[k - 1] + gap_len
            assert s >= prev_e, f"Overlap between block {k - 1} ({prev_e}) and block {k} ({s})"
    return starts


def _build_site_blocks(
    df: pd.DataFrame,
    site_id: str,
    oxygen_unit: str,
    cadence_min: int,
    segments: list[dict[str, Any]],
    gap_lengths: Sequence[int] = GAP_LENGTHS,
    left_ctx: int = LEFT_CTX,
    right_ctx: int = RIGHT_CTX,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract clean deterministic gap blocks with strict validity checks."""
    work = df.sort_values("time_utc").reset_index(drop=True).copy()
    work["time_utc"] = pd.to_datetime(work["time_utc"], utc=True)

    # Verify regular cadence across the full sorted table
    diffs = work["time_utc"].diff().dropna()
    expected_td = pd.Timedelta(minutes=cadence_min)
    if not bool((diffs == expected_td).all()):
        raise ValueError(f"{site_id} is not on a strict {cadence_min} minute regular grid")

    segment_summaries: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []

    for seg_spec in segments:
        s_idx = int(seg_spec["start_idx"])
        e_idx = int(seg_spec["end_idx"])
        sub = work.iloc[s_idx : e_idx + 1]
        if not bool(sub["oxygen_observed"].fillna(False).all()):
            raise ValueError(f"{site_id} segment [{s_idx}, {e_idx}] has unobserved oxygen")
        if bool(sub["oxygen_reconstructed"].fillna(False).any()):
            raise ValueError(f"{site_id} segment [{s_idx}, {e_idx}] has reconstructed oxygen")
        if bool(sub["is_synthetic"].fillna(False).any()):
            raise ValueError(f"{site_id} segment [{s_idx}, {e_idx}] has synthetic oxygen")
        if not bool(np.all(np.isfinite(sub["oxygen_value"].to_numpy(dtype=np.float64)))):
            raise ValueError(f"{site_id} segment [{s_idx}, {e_idx}] has non finite oxygen")
        bad_flag_mask = (
            sub["quality_flags"].astype(str).str.contains("air_exposure|oxygen_spike", na=False)
        )
        if bool(bad_flag_mask.any()):
            raise ValueError(
                f"{site_id} segment [{s_idx}, {e_idx}] contains flagged spike/air rows"
            )

        segment_summaries.append(
            {
                "segment_name": seg_spec["name"],
                "start_idx": s_idx,
                "end_idx": e_idx,
                "n_ticks": int(len(sub)),
                "start_utc": sub["time_utc"].iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": sub["time_utc"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "oxygen_min": float(sub["oxygen_value"].min()),
                "oxygen_max": float(sub["oxygen_value"].max()),
                "oxygen_mean": float(sub["oxygen_value"].mean()),
                "oxygen_std": float(sub["oxygen_value"].std(ddof=1)),
                "n_blocks_per_length": int(seg_spec["n_blocks"]),
                "split_note": seg_spec["split_note"],
                "quality_flag_counts": {
                    str(k): int(v) for k, v in sub["quality_flags"].value_counts().items()
                },
            }
        )

    for gap_len in gap_lengths:
        block_num = 0
        for seg_spec in segments:
            s_idx = int(seg_spec["start_idx"])
            e_idx = int(seg_spec["end_idx"])
            n_seg_blocks = int(seg_spec["n_blocks"])
            starts = _evenly_spaced_non_overlapping_starts(
                seg_start=s_idx,
                seg_end_inclusive=e_idx,
                gap_len=gap_len,
                n_blocks=n_seg_blocks,
                left_ctx=left_ctx,
                right_ctx=right_ctx,
            )
            for gap_start in starts:
                gap_end = gap_start + gap_len
                win_start = gap_start - left_ctx
                win_end = gap_end + right_ctx
                win = work.iloc[win_start:win_end]
                values_f32 = win["oxygen_value"].to_numpy(dtype=np.float32)
                assert np.all(np.isfinite(values_f32))
                obs_mask = np.ones(len(values_f32), dtype=bool)
                obs_mask[left_ctx : left_ctx + gap_len] = False
                masked_f32 = values_f32.copy()
                masked_f32[~obs_mask] = np.nan

                truth_gap = values_f32[left_ctx : left_ctx + gap_len].astype(np.float64)
                timestamps = [ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in win["time_utc"].tolist()]
                blocks.append(
                    {
                        "site_id": site_id,
                        "oxygen_unit": oxygen_unit,
                        "cadence_min": int(cadence_min),
                        "segment_name": seg_spec["name"],
                        "gap_len": int(gap_len),
                        "block_idx": int(block_num),
                        "left_ctx": int(left_ctx),
                        "right_ctx": int(right_ctx),
                        "global_win_start": int(win_start),
                        "global_gap_start": int(gap_start),
                        "global_gap_end": int(gap_end),
                        "global_win_end": int(win_end),
                        "gap_start_utc": timestamps[left_ctx],
                        "gap_end_utc": timestamps[left_ctx + gap_len - 1],
                        "timestamps_utc": timestamps,
                        "values_f32": values_f32,
                        "masked_f32": masked_f32,
                        "obs_mask": obs_mask,
                        "truth_gap": truth_gap,
                        "gap_range": float(np.ptp(truth_gap)),
                        "gap_std": float(np.std(truth_gap)),
                    }
                )
                block_num += 1

    return blocks, segment_summaries


def _linear_impute(masked_f32: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate masked gaps while keeping observed float32 entries bit identical."""
    out = masked_f32.copy()
    obs_idx = np.flatnonzero(obs_mask)
    miss_idx = np.flatnonzero(~obs_mask)
    interp_vals = np.interp(
        miss_idx.astype(np.float64),
        obs_idx.astype(np.float64),
        masked_f32[obs_idx].astype(np.float64),
    )
    out[miss_idx] = interp_vals.astype(np.float32)
    return out


def _nearest_quantile_index(levels: tuple[float, ...], target: float) -> int:
    return int(np.argmin([abs(lv - target) for lv in levels]))


def _compute_pinball_loss(
    truth: np.ndarray,
    quantiles: np.ndarray,
    levels: tuple[float, ...],
) -> float:
    """Mean pinball (quantile) loss across all gap steps and all quantile levels."""
    tau = np.asarray(levels, dtype=np.float64)[None, :]
    diff = truth[:, None] - quantiles.astype(np.float64)
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return float(np.mean(loss))


def _run_method_on_blocks(
    method: str,
    blocks: list[dict[str, Any]],
    imputer_5m: TimestralImputer,
    imputer_28m: TimestralImputer,
) -> tuple[dict[tuple[str, int, int], dict[str, Any]], dict[str, Any]]:
    """Run one zero shot method across all blocks with strict per block assertions."""
    per_block: dict[tuple[str, int, int], dict[str, Any]] = {}
    bit_identical_ok = 0
    finite_ok = 0
    monotone_ok = 0
    strategy_ok = 0
    total_blocks = len(blocks)

    for blk in blocks:
        key = (blk["site_id"], blk["gap_len"], blk["block_idx"])
        left_ctx = blk["left_ctx"]
        gap_len = blk["gap_len"]
        obs_mask = blk["obs_mask"]
        values_f32 = blk["values_f32"]
        masked_f32 = blk["masked_f32"]
        sl = slice(left_ctx, left_ctx + gap_len)

        t0 = time.perf_counter()
        if method == "linear_interpolation":
            filled = _linear_impute(masked_f32, obs_mask)
            elapsed_s = time.perf_counter() - t0
            quantiles_full = None
            q_levels = None
            strategy = "linear"
        elif method in (
            "timestral_5m_forward",
            "timestral_ops_5m_bidir",
            "timestral_ops_28m_bidir",
        ):
            if method == "timestral_5m_forward":
                imputer = imputer_5m
                direction = "forward"
            elif method == "timestral_ops_5m_bidir":
                imputer = imputer_5m
                direction = "bidirectional"
            else:
                imputer = imputer_28m
                direction = "bidirectional"
            res = imputer.impute(
                series=masked_f32,
                observation_mask=obs_mask,
                min_context_steps=8,
                symmetric_averaging=True,
                clip_nonnegative=True,
                direction=direction,
            )
            elapsed_s = time.perf_counter() - t0
            filled = np.asarray(res.filled_median, dtype=np.float32)
            quantiles_full = np.asarray(res.quantiles, dtype=np.float32)
            q_levels = tuple(float(lv) for lv in res.quantile_levels)
            assert len(res.blocks) == 1, f"Expected 1 block descriptor, got {len(res.blocks)}"
            strategy = str(res.blocks[0].strategy)
            assert strategy == direction, f"Expected strategy {direction}, got {strategy}"
            strategy_ok += 1
        else:
            raise ValueError(f"Unknown method: {method}")

        # Assertion 1: bit identical preservation of ALL observed entries outside gap
        assert np.array_equal(filled[obs_mask], values_f32[obs_mask]), (
            f"Observed entries modified for {method} on {key}"
        )
        if quantiles_full is not None:
            for qi in range(quantiles_full.shape[-1]):
                assert np.array_equal(quantiles_full[obs_mask, qi], values_f32[obs_mask]), (
                    f"Observed quantile {qi} modified for {method} on {key}"
                )
        bit_identical_ok += 1

        # Assertion 2: finite predictions across all gap steps
        pred_gap = filled[sl].astype(np.float64)
        assert np.all(np.isfinite(pred_gap)), f"Non finite median for {method} on {key}"
        idx_10: int | None
        idx_50: int | None
        idx_90: int | None
        if quantiles_full is not None:
            assert q_levels is not None
            q_gap = quantiles_full[sl, :].astype(np.float64)
            assert np.all(np.isfinite(q_gap)), f"Non finite quantiles for {method} on {key}"
            # Assertion 3: monotone quantile ordering across ALL levels (implies q10 <= q50 <= q90)
            assert np.all(np.diff(q_gap, axis=-1) >= 0.0), (
                f"Non monotone quantiles for {method} on {key}"
            )
            idx_10 = _nearest_quantile_index(q_levels, 0.10)
            idx_50 = _nearest_quantile_index(q_levels, 0.50)
            idx_90 = _nearest_quantile_index(q_levels, 0.90)
            assert np.all(q_gap[:, idx_10] <= q_gap[:, idx_50])
            assert np.all(q_gap[:, idx_50] <= q_gap[:, idx_90])
            monotone_ok += 1
        else:
            q_gap = None
            idx_10 = idx_50 = idx_90 = None
        finite_ok += 1

        per_block[key] = {
            "filled_median": filled,
            "quantiles_full": quantiles_full,
            "q_levels": q_levels,
            "pred_gap": pred_gap,
            "q_gap": q_gap,
            "idx_10": idx_10,
            "idx_50": idx_50,
            "idx_90": idx_90,
            "latency_s": float(elapsed_s),
            "strategy": strategy,
        }

    checks = {
        "n_blocks_checked": int(total_blocks),
        "bit_identical_passed": int(bit_identical_ok),
        "finite_passed": int(finite_ok),
        "monotone_quantiles_passed": int(monotone_ok) if method != "linear_interpolation" else None,
        "strategy_match_passed": int(strategy_ok) if method != "linear_interpolation" else None,
        "all_passed": (
            bit_identical_ok == total_blocks
            and finite_ok == total_blocks
            and (
                method == "linear_interpolation"
                or (monotone_ok == total_blocks and strategy_ok == total_blocks)
            )
        ),
    }
    return per_block, checks


def _render_figure(
    metrics_rows: list[dict[str, Any]],
    sample_trace: dict[str, Any],
    out_fig: Path,
) -> None:
    """Render 2 panel imputation comparison figure with zero prose hyphens or dashes."""
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5), gridspec_kw={"width_ratios": [1.05, 1.3]})

    method_meta = [
        ("linear_interpolation", "Linear interp", "#6b7280"),
        ("timestral_5m_forward", "5M forward only", "#d97706"),
        ("timestral_ops_5m_bidir", "5M bidirectional", "#0d9488"),
        ("timestral_ops_28m_bidir", "28M bidirectional", "#2563eb"),
    ]

    # Panel A: Grouped bar chart of MAE across 16, 32, and 64 step gaps for both sites.
    # Normalize each bar label with its native unit and split cleanly into two sub axes via inset?
    # Better: split Panel A vertically into two stacked subplots sharing x gap labels so mg/L
    # and pct_sat each keep their true physical unit axis without distorting scales!
    spec_left = axes[0].get_subplotspec()
    axes[0].remove()
    gs_left = spec_left.subgridspec(2, 1, hspace=0.36)
    ax_p = fig.add_subplot(gs_left[0])
    ax_g = fig.add_subplot(gs_left[1])
    ax_trace = axes[1]

    gap_x = np.arange(len(GAP_LENGTHS))
    bar_w = 0.19
    lookup = {(r["site_id"], r["gap_len_steps"], r["method"]): r for r in metrics_rows}

    for ax_sub, site_id, title_txt, ylabel_txt, xlabels in [
        (
            ax_p,
            "PREORE_20M",
            "A1. Preore 20 minute trout raceway (MAE, mg/L)",
            "MAE (mg/L)",
            ["16 ticks (5.3 h)", "32 ticks (10.7 h)", "64 ticks (21.3 h)"],
        ),
        (
            ax_g,
            "GIFAS",
            "A2. GIFAS sea cage hourly oxygen (MAE, pct sat)",
            "MAE (pct sat)",
            ["16 h", "32 h", "64 h"],
        ),
    ]:
        max_val = 0.0
        for mi, (m_id, m_label, m_color) in enumerate(method_meta):
            vals = [lookup[(site_id, g_len, m_id)]["mae"] for g_len in GAP_LENGTHS]
            max_val = max(max_val, max(vals))
            pos = gap_x + (mi - 1.5) * bar_w
            bars = ax_sub.bar(pos, vals, width=bar_w, color=m_color, alpha=0.9, label=m_label)
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.2f}" if site_id == "PREORE_20M" else f"{h:.1f}"
                ax_sub.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max_val * 0.02,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
        ax_sub.set_ylim(0, max_val * 1.24)
        ax_sub.set_xticks(gap_x)
        ax_sub.set_xticklabels(xlabels, fontsize=8.5)
        ax_sub.set_ylabel(ylabel_txt, fontsize=8.5)
        ax_sub.set_title(title_txt, fontsize=10, fontweight="bold", loc="left")
        ax_sub.grid(True, axis="y", alpha=0.25)
        if site_id == "PREORE_20M":
            ax_sub.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True)

    # Panel B: Sample reconstructed 32 step Preore 20 minute dropout trace.
    times = pd.to_datetime(sample_trace["timestamps_utc"], utc=True)
    obs_all = np.asarray(sample_trace["observed_all"], dtype=float)
    is_gap = np.asarray(sample_trace["is_gap"], dtype=bool)
    lin_med = np.asarray(sample_trace["linear_median"], dtype=float)
    fwd_med = np.asarray(sample_trace["forward_5m_median"], dtype=float)
    b28_med = np.asarray(sample_trace["bidir_28m_median"], dtype=float)
    b28_q10 = np.asarray(sample_trace["bidir_28m_q10"], dtype=float)
    b28_q90 = np.asarray(sample_trace["bidir_28m_q90"], dtype=float)

    gap_idx = np.flatnonzero(is_gap)
    g0, g1 = int(gap_idx[0]), int(gap_idx[-1])
    # Extend line plots 1 step onto observed boundaries for continuous visual join
    s0 = max(0, g0 - 1)
    s1 = min(len(times), g1 + 2)

    ax_trace.axvspan(
        times[g0],
        times[g1],
        color="#fef3c7",
        alpha=0.55,
        zorder=0,
        label="Masked dropout (32 ticks, 10.7 h)",
    )
    ax_trace.fill_between(
        times[g0 : g1 + 1],
        b28_q10[g0 : g1 + 1],
        b28_q90[g0 : g1 + 1],
        color="#2563eb",
        alpha=0.18,
        zorder=1,
        label="28M bidirectional 80% interval",
    )
    ax_trace.plot(
        times,
        obs_all,
        color="#111827",
        linewidth=1.5,
        zorder=4,
        label="Ground truth exit DO",
    )
    ax_trace.plot(
        times[s0:s1],
        lin_med[s0:s1],
        color="#6b7280",
        linestyle="--",
        linewidth=1.3,
        zorder=3,
        label="Linear interpolation",
    )
    ax_trace.plot(
        times[s0:s1],
        fwd_med[s0:s1],
        color="#d97706",
        linestyle=":",
        linewidth=1.6,
        zorder=3,
        label="5M forward only",
    )
    ax_trace.plot(
        times[s0:s1],
        b28_med[s0:s1],
        color="#2563eb",
        linewidth=1.9,
        zorder=5,
        label="28M bidirectional median",
    )

    ax_trace.set_title(
        "B. Sample 32 tick Preore 20 minute dropout reconstruction (offline only)",
        fontsize=10,
        fontweight="bold",
        loc="left",
    )
    ax_trace.set_ylabel("Dissolved oxygen (mg/L)", fontsize=9)
    ax_trace.set_xlabel("UTC timestamp", fontsize=9)
    ax_trace.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    ax_trace.grid(True, alpha=0.25)
    ax_trace.legend(loc="best", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Zero shot retrospective sensor gap imputation benchmark (offline historical recovery only)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.12, wspace=0.20)
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)


def run_benchmark(
    preore_path: Path,
    gifas_path: Path,
    out_csv: Path,
    out_json: Path,
    out_fig: Path,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Execute full Experiment 3 zero shot imputation benchmark."""
    torch.manual_seed(42)
    np.random.seed(42)

    preore_df = pd.read_parquet(preore_path)
    gifas_df = pd.read_parquet(gifas_path)

    preore_segments = [
        {
            "name": "preore_20m_test_split",
            "start_idx": 3963,
            "end_idx": 4953,
            "n_blocks": 8,
            "split_note": "Full Preore 20 minute test split (2020-08-25T16:20:00Z to 2020-09-08T10:20:00Z).",
        }
    ]
    gifas_segments = [
        {
            "name": "gifas_clean_late_summer_a",
            "start_idx": 1516,
            "end_idx": 2337,
            "n_blocks": 7,
            "split_note": (
                "Clean contiguous segment excluding air exposure and spike flags; "
                "prior to forecasting test start (2019-09-05T17:00:00Z). All methods are zero shot."
            ),
        },
        {
            "name": "gifas_clean_late_summer_b",
            "start_idx": 2353,
            "end_idx": 2735,
            "n_blocks": 1,
            "split_note": (
                "Clean contiguous segment after August 26 maintenance haul out and August 27 spike; "
                "spans forecasting val to test boundary (2019-09-05T17:00:00Z)."
            ),
        },
    ]

    preore_blocks, preore_seg_info = _build_site_blocks(
        preore_df,
        site_id="PREORE_20M",
        oxygen_unit="mg/L",
        cadence_min=20,
        segments=preore_segments,
    )
    gifas_blocks, gifas_seg_info = _build_site_blocks(
        gifas_df,
        site_id="GIFAS",
        oxygen_unit="pct_sat",
        cadence_min=60,
        segments=gifas_segments,
    )
    all_blocks = preore_blocks + gifas_blocks
    print(f"Prepared {len(preore_blocks)} Preore blocks and {len(gifas_blocks)} GIFAS blocks.")

    # Load pinned Timestral checkpoints on CPU
    t_load0 = time.perf_counter()
    imputer_5m = TimestralImputer.from_pretrained(
        TIMESTRAL_5M_REPO,
        revision=TIMESTRAL_5M_REVISION,
        device="cpu",
        local_files_only=local_files_only,
    )
    load_5m_s = time.perf_counter() - t_load0

    t_load1 = time.perf_counter()
    imputer_28m = TimestralImputer.from_pretrained(
        TIMESTRAL_28M_REPO,
        revision=TIMESTRAL_28M_REVISION,
        device="cpu",
        local_files_only=local_files_only,
    )
    load_28m_s = time.perf_counter() - t_load1
    print(f"Loaded Timestral 5M in {load_5m_s:.2f}s and Timestral 28M in {load_28m_s:.2f}s.")

    q_levels = tuple(float(lv) for lv in imputer_5m.quantile_levels)
    assert q_levels == tuple(float(lv) for lv in imputer_28m.quantile_levels)

    outputs: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
    assertion_summary: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        t_m0 = time.perf_counter()
        res_map, checks = _run_method_on_blocks(method, all_blocks, imputer_5m, imputer_28m)
        m_wall = time.perf_counter() - t_m0
        outputs[method] = res_map
        checks["total_wall_s"] = float(m_wall)
        assertion_summary[method] = checks
        print(
            f"Finished {method}: {checks['n_blocks_checked']} blocks in {m_wall:.2f}s "
            f"(all_passed={checks['all_passed']})"
        )
        assert checks["all_passed"], f"Assertion check failed for {method}: {checks}"

    # Aggregate metrics per site, gap length, and method
    metrics_rows: list[dict[str, Any]] = []
    block_records: list[dict[str, Any]] = []

    for site_id, site_blocks in [("PREORE_20M", preore_blocks), ("GIFAS", gifas_blocks)]:
        cadence_min = int(site_blocks[0]["cadence_min"])
        oxygen_unit = str(site_blocks[0]["oxygen_unit"])
        for gap_len in GAP_LENGTHS:
            sub_blocks = [b for b in site_blocks if b["gap_len"] == gap_len]
            truth_all = np.concatenate([b["truth_gap"] for b in sub_blocks])
            n_blocks = len(sub_blocks)
            n_masked_points = int(len(truth_all))

            raw_mae: dict[str, float] = {}
            temp_rows: list[dict[str, Any]] = []

            for method in METHODS:
                preds_list = []
                q_list = []
                q10_list = []
                q90_list = []
                latencies = []
                for b in sub_blocks:
                    key = (site_id, gap_len, b["block_idx"])
                    r = outputs[method][key]
                    preds_list.append(r["pred_gap"])
                    latencies.append(r["latency_s"])
                    if r["q_gap"] is not None:
                        q_list.append(r["q_gap"])
                        q10_list.append(r["q_gap"][:, r["idx_10"]])
                        q90_list.append(r["q_gap"][:, r["idx_90"]])
                    block_mae = float(np.mean(np.abs(r["pred_gap"] - b["truth_gap"])))
                    block_records.append(
                        {
                            "site_id": site_id,
                            "gap_len_steps": gap_len,
                            "block_idx": b["block_idx"],
                            "segment_name": b["segment_name"],
                            "gap_start_utc": b["gap_start_utc"],
                            "gap_end_utc": b["gap_end_utc"],
                            "method": method,
                            "mae": block_mae,
                            "latency_s": r["latency_s"],
                        }
                    )

                pred_all = np.concatenate(preds_list)
                err = pred_all - truth_all
                mae = float(np.mean(np.abs(err)))
                rmse = float(np.sqrt(np.mean(err**2)))
                raw_mae[method] = mae

                if q_list:
                    q_all = np.concatenate(q_list, axis=0)
                    q10_all = np.concatenate(q10_list)
                    q90_all = np.concatenate(q90_list)
                    pinball = _compute_pinball_loss(truth_all, q_all, q_levels)
                    cov_80 = float(np.mean((truth_all >= q10_all) & (truth_all <= q90_all)))
                    width_80 = float(np.mean(q90_all - q10_all))
                else:
                    pinball = None
                    cov_80 = None
                    width_80 = None

                temp_rows.append(
                    {
                        "site_id": site_id,
                        "oxygen_unit": oxygen_unit,
                        "cadence_min": cadence_min,
                        "gap_len_steps": int(gap_len),
                        "gap_len_hours": round(gap_len * cadence_min / 60.0, 2),
                        "method": method,
                        "strictly_retrospective_offline_only": True,
                        "n_blocks": n_blocks,
                        "n_masked_points": n_masked_points,
                        "mae": mae,
                        "rmse": rmse,
                        "pinball_loss": pinball,
                        "coverage_80": cov_80,
                        "mean_width_80": width_80,
                        "mean_latency_s_per_block": float(np.mean(latencies)),
                    }
                )

            lin_mae = raw_mae["linear_interpolation"]
            fwd_mae = raw_mae["timestral_5m_forward"]
            for row in temp_rows:
                row["mae_reduction_vs_linear_pct"] = float(100.0 * (lin_mae - row["mae"]) / lin_mae)
                row["mae_reduction_vs_forward_pct"] = float(
                    100.0 * (fwd_mae - row["mae"]) / fwd_mae
                )
                metrics_rows.append(row)

    # Save CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "site_id",
        "oxygen_unit",
        "cadence_min",
        "gap_len_steps",
        "gap_len_hours",
        "method",
        "strictly_retrospective_offline_only",
        "n_blocks",
        "n_masked_points",
        "mae",
        "rmse",
        "pinball_loss",
        "coverage_80",
        "mean_width_80",
        "mae_reduction_vs_linear_pct",
        "mae_reduction_vs_forward_pct",
        "mean_latency_s_per_block",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow(row)

    # Select representative dynamic 32 tick Preore block deterministically (max ground truth range)
    p32_blocks = [b for b in preore_blocks if b["gap_len"] == 32]
    chosen_blk = max(p32_blocks, key=lambda b: b["gap_range"])
    ckey = (chosen_blk["site_id"], chosen_blk["gap_len"], chosen_blk["block_idx"])
    pad = 48
    c0 = chosen_blk["left_ctx"] - pad
    c1 = chosen_blk["left_ctx"] + chosen_blk["gap_len"] + pad
    is_gap_crop = ~chosen_blk["obs_mask"][c0:c1]

    r_lin = outputs["linear_interpolation"][ckey]
    r_fwd = outputs["timestral_5m_forward"][ckey]
    r_b5 = outputs["timestral_ops_5m_bidir"][ckey]
    r_b28 = outputs["timestral_ops_28m_bidir"][ckey]

    sample_trace = {
        "site_id": chosen_blk["site_id"],
        "oxygen_unit": chosen_blk["oxygen_unit"],
        "gap_len_steps": chosen_blk["gap_len"],
        "gap_len_hours": round(chosen_blk["gap_len"] * chosen_blk["cadence_min"] / 60.0, 2),
        "block_idx": chosen_blk["block_idx"],
        "selection_criterion": "deterministic maximum ground truth peak to peak range among 8 Preore 32 tick blocks",
        "gap_start_utc": chosen_blk["gap_start_utc"],
        "gap_end_utc": chosen_blk["gap_end_utc"],
        "gap_range_mg_l": chosen_blk["gap_range"],
        "gap_std_mg_l": chosen_blk["gap_std"],
        "context_pad_ticks_each_side": pad,
        "timestamps_utc": chosen_blk["timestamps_utc"][c0:c1],
        "observed_all": [float(v) for v in chosen_blk["values_f32"][c0:c1]],
        "is_gap": [bool(v) for v in is_gap_crop],
        "linear_median": [float(v) for v in r_lin["filled_median"][c0:c1]],
        "forward_5m_median": [float(v) for v in r_fwd["filled_median"][c0:c1]],
        "forward_5m_q10": [float(v) for v in r_fwd["quantiles_full"][c0:c1, r_fwd["idx_10"]]],
        "forward_5m_q90": [float(v) for v in r_fwd["quantiles_full"][c0:c1, r_fwd["idx_90"]]],
        "bidir_5m_median": [float(v) for v in r_b5["filled_median"][c0:c1]],
        "bidir_5m_q10": [float(v) for v in r_b5["quantiles_full"][c0:c1, r_b5["idx_10"]]],
        "bidir_5m_q90": [float(v) for v in r_b5["quantiles_full"][c0:c1, r_b5["idx_90"]]],
        "bidir_28m_median": [float(v) for v in r_b28["filled_median"][c0:c1]],
        "bidir_28m_q10": [float(v) for v in r_b28["quantiles_full"][c0:c1, r_b28["idx_10"]]],
        "bidir_28m_q90": [float(v) for v in r_b28["quantiles_full"][c0:c1, r_b28["idx_90"]]],
    }

    # Compute sample block MAEs for exact reporting
    sl_g = slice(chosen_blk["left_ctx"], chosen_blk["left_ctx"] + chosen_blk["gap_len"])
    truth_sample = chosen_blk["truth_gap"]
    sample_trace["block_mae"] = {
        m: float(
            np.mean(
                np.abs(outputs[m][ckey]["filled_median"][sl_g].astype(np.float64) - truth_sample)
            )
        )
        for m in METHODS
    }

    # Build structured summary JSON
    summary: dict[str, Any] = {
        "experiment": "timestral_ops_experiment_3_imputation",
        "strictly_retrospective_offline_only": True,
        "causality_notice": STRICT_RETROSPECTIVE_NOTE,
        "device": "cpu",
        "left_context_ticks": LEFT_CTX,
        "right_context_ticks": RIGHT_CTX,
        "gap_lengths_ticks": list(GAP_LENGTHS),
        "symmetric_averaging": True,
        "clip_nonnegative": True,
        "models": {
            "timestral_5m": {
                "repo": TIMESTRAL_5M_REPO,
                "revision": TIMESTRAL_5M_REVISION,
                "load_time_s": float(load_5m_s),
            },
            "timestral_28m": {
                "repo": TIMESTRAL_28M_REPO,
                "revision": TIMESTRAL_28M_REVISION,
                "load_time_s": float(load_28m_s),
            },
        },
        "quantile_levels": list(q_levels),
        "pinball_loss_definition": (
            f"Mean pinball loss across all masked gap points and all {len(q_levels)} quantile levels."
        ),
        "segments": {
            "PREORE_20M": preore_seg_info,
            "GIFAS": gifas_seg_info,
        },
        "assertions": assertion_summary,
        "all_assertions_passed": all(v["all_passed"] for v in assertion_summary.values()),
        "metrics": metrics_rows,
        "block_diagnostics": block_records,
        "sample_preore_32_block": sample_trace,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(_clean_json(summary), fh, indent=2)

    _render_figure(metrics_rows=metrics_rows, sample_trace=sample_trace, out_fig=out_fig)
    print(f"Saved {out_csv}, {out_json}, and {out_fig}.")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 3 zero shot imputation benchmark.")
    parser.add_argument("--preore", default="data/preore_20min.parquet")
    parser.add_argument("--gifas", default="data/paired.parquet")
    parser.add_argument("--out-csv", default="results/imputation_metrics.csv")
    parser.add_argument("--out-json", default="results/imputation_summary.json")
    parser.add_argument("--out-fig", default="reports/figures/imputation_comparison.png")
    parser.add_argument("--allow-network", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_benchmark(
        preore_path=Path(args.preore),
        gifas_path=Path(args.gifas),
        out_csv=Path(args.out_csv),
        out_json=Path(args.out_json),
        out_fig=Path(args.out_fig),
        local_files_only=not args.allow_network,
    )


if __name__ == "__main__":
    main()
