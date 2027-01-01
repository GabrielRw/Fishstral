"""Three layer causal aquaculture safety supervisor (state machine).

Layer 1: deterministic sensor health (``sensor_health.py``).
Layer 2: calibrated forecast lower bound (``T1_28M_CQR``) supplied per tick by the caller.
Layer 3: this module, a consensus state machine with four states:

* ``NORMAL``
* ``TIER_0_FAULT_ISOLATED``: a probe fault, outage, drift, air exposure or maintenance makes
  the primary DO probe untrustworthy. A maintenance ticket is logged, the bad probe is
  isolated, zero hypoxia phone alarms are fired. Faults on auxiliary probes (for example a
  drifting nitrate probe) are isolated and ticketed too, but do not take the DO path out of
  service, so they are reported through ``tier0_any`` and ``isolated`` instead of the state.
* ``TIER_1_SILENT_PREBOOST``: the calibrated forecast predicts a dip 20 to 60 minutes ahead.
  A mild aeration or LOX boost is commanded silently. Zero human phone alarms.
* ``TIER_2_HUMAN_ALARM``: multi signal consensus on a healthy DO probe: critical breach
  persisting for at least ``critical_ticks`` consecutive ticks, OR two healthy probes both
  below the warn level, OR actuator or pump closed plus a falling DO.

Strict causality: ``CausalSafetySupervisor.update`` at tick ``t`` only reads the arguments of
tick ``t`` and internal state built from ticks ``<= t``. ``verify_causal_invariance`` proves
this empirically by mutating every row strictly after a cut and checking that no decision at
or before the cut changes.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from src.safety.sensor_health import (
    AIR_EXPOSURE_OR_OOB,
    DUAL_PROBE_DRIFT,
    MAINTENANCE_LOCKOUT,
    ChannelHealth,
    ChannelHealthMonitor,
    ChannelSpec,
    DriftStatus,
    DualProbeDriftMonitor,
    MaintenanceLockout,
    PairSpec,
    TicketLedger,
    is_finite,
)


class State(StrEnum):
    """Supervisor states."""

    NORMAL = "NORMAL"
    TIER_0 = "TIER_0_FAULT_ISOLATED"
    TIER_1 = "TIER_1_SILENT_PREBOOST"
    TIER_2 = "TIER_2_HUMAN_ALARM"


@dataclass(frozen=True)
class SupervisorConfig:
    """Site configuration of the supervisor."""

    primary: str
    channels: tuple[ChannelSpec, ...]
    critical: float
    warn: float
    pairs: tuple[PairSpec, ...] = ()
    critical_ticks: int = 2
    clear_margin: float = 0.3
    clear_ticks: int = 2
    rearm_ticks: int = 3
    corroborating_probe: str | None = None
    corroborating_warn: float | None = None
    pump_fall_ticks: int = 3
    pump_fall_delta: float = 0.3
    tier1_threshold: float | None = None
    confirm_air_ticks: int = 2
    settle_ticks: int = 12
    ticket_cooldown: int = 36
    fail_safe_critical_bypass: bool = True
    secondary_colocated_probe: str | None = None


@dataclass(frozen=True)
class Decision:
    """Supervisor output for one tick."""

    tick: int
    state: State
    page_human: bool
    page_onset: bool
    boost_command: bool
    do_valid: bool
    lockout: bool
    tier0_any: bool
    isolated: tuple[str, ...]
    new_tickets: tuple[str, ...]
    reason: str


class CausalSafetySupervisor:
    """Streaming three layer safety supervisor."""

    def __init__(self, cfg: SupervisorConfig) -> None:
        self.cfg = cfg
        self._specs = {c.name: c for c in cfg.channels}
        if cfg.primary not in self._specs:
            raise ValueError(f"primary channel {cfg.primary!r} is not configured")
        self._monitors = {c.name: ChannelHealthMonitor(c) for c in cfg.channels}
        self._drifts = [(p, DualProbeDriftMonitor(p)) for p in cfg.pairs]
        self._lockout = MaintenanceLockout(cfg.confirm_air_ticks, cfg.settle_ticks)
        self._ledger = TicketLedger(cfg.ticket_cooldown)
        self._tick = -1
        self._crit_count = 0
        self._latched = False
        self._clear_count = 0
        self._since_tier2 = 10**9
        self._do_hist: deque[float] = deque(maxlen=cfg.pump_fall_ticks + 1)

    @property
    def tickets(self) -> list[Any]:
        """All maintenance tickets logged so far."""
        return self._ledger.tickets

    def update(
        self,
        readings: Mapping[str, float],
        *,
        maintenance: bool = False,
        pump_closed: bool | None = None,
        forecast_lower: float | None = None,
    ) -> Decision:
        """Consume the data of the current tick and emit a decision."""
        cfg = self.cfg
        self._tick += 1
        tick = self._tick

        health: dict[str, ChannelHealth] = {
            name: mon.update(readings.get(name)) for name, mon in self._monitors.items()
        }
        drift: dict[str, DriftStatus] = {}
        for pair, dmon in self._drifts:
            drift[pair.name] = dmon.update(
                readings.get(pair.a),
                readings.get(pair.b),
                health[pair.a].ok,
                health[pair.b].ok,
            )
        culprits = {d.culprit for d in drift.values() if d.active and d.culprit is not None}

        group = self._specs[cfg.primary].group
        air_group = any(
            health[n].air_indicator for n, sp in self._specs.items() if sp.group == group
        )
        locked, air_suspect = self._lockout.update(
            maintenance_flag=maintenance, air_indicator=air_group
        )

        isolated: set[str] = {n for n, h in health.items() if h.flags}
        isolated |= {c for c in culprits if c in self._specs}
        if locked:
            if maintenance:
                isolated.add(cfg.primary)
            else:
                isolated |= {n for n, sp in self._specs.items() if sp.group == group}

        active: dict[tuple[str, str], str] = {}
        for name, h in health.items():
            for kind in h.flags:
                active[(name, kind)] = ";".join(h.reasons)
        for pair, _ in self._drifts:
            st = drift[pair.name]
            if st.active and st.culprit is not None:
                active[(st.culprit, DUAL_PROBE_DRIFT)] = f"{pair.name} div={st.divergence:.2f}"
        if locked:
            active[(cfg.primary, MAINTENANCE_LOCKOUT)] = (
                "maintenance_flag" if maintenance else "air_exposure_or_settle"
            )
        new = self._ledger.update(tick, active)

        primary_health = health[cfg.primary]
        do_valid = (
            primary_health.ok
            and not locked
            and not air_suspect
            and cfg.primary not in culprits
            and cfg.primary not in isolated
        )
        do_value = readings.get(cfg.primary)

        step_only_flag = (
            not primary_health.ok
            and primary_health.has_value
            and primary_health.flags == frozenset({AIR_EXPOSURE_OR_OOB})
            and len(primary_health.reasons) > 0
            and all(r.startswith("step>") for r in primary_health.reasons)
        )
        colocated_safe = False
        if cfg.secondary_colocated_probe is not None:
            sec_name = cfg.secondary_colocated_probe
            sec_val = readings.get(sec_name)
            colocated_safe = bool(
                sec_name in health
                and health[sec_name].ok
                and sec_name not in culprits
                and is_finite(sec_val)
                and sec_val is not None
                and sec_val >= cfg.critical
            )
        independent_fault_confirmed = bool(
            locked or air_suspect or cfg.primary in culprits or colocated_safe
        )
        critical_bypass = bool(
            cfg.fail_safe_critical_bypass
            and is_finite(do_value)
            and do_value is not None
            and do_value < cfg.critical
            and not independent_fault_confirmed
            and (do_valid or step_only_flag)
        )

        tier2 = False
        reason = ""
        if do_valid and do_value is not None:
            below = do_value < cfg.critical
            self._crit_count = self._crit_count + 1 if below else 0
            persist = self._crit_count >= cfg.critical_ticks
            corroborated = False
            if cfg.corroborating_probe is not None and cfg.corroborating_warn is not None:
                other = readings.get(cfg.corroborating_probe)
                corroborated = bool(
                    cfg.corroborating_probe in health
                    and health[cfg.corroborating_probe].ok
                    and cfg.corroborating_probe not in culprits
                    and is_finite(other)
                    and other is not None
                    and other < cfg.corroborating_warn
                    and do_value < cfg.warn
                )
            falling = False
            if len(self._do_hist) == self._do_hist.maxlen:
                falling = (do_value - self._do_hist[0]) <= -cfg.pump_fall_delta
            pump = bool(pump_closed) and do_value < cfg.warn and falling
            self._do_hist.append(do_value)
            if persist or corroborated or pump or critical_bypass:
                tier2 = True
                self._latched = True
                self._clear_count = 0
                reason = (
                    "persist_critical"
                    if persist
                    else "fail_safe_critical_bypass"
                    if critical_bypass
                    else "dual_probe_corroborated"
                    if corroborated
                    else "pump_closed_falling_do"
                )
            elif self._latched:
                if do_value >= cfg.critical + cfg.clear_margin:
                    self._clear_count += 1
                else:
                    self._clear_count = 0
                if self._clear_count >= cfg.clear_ticks:
                    self._latched = False
                else:
                    tier2 = True
                    reason = "latched_until_recovery"
        elif critical_bypass and do_value is not None:
            self._crit_count += 1
            self._do_hist.append(do_value)
            self._latched = True
            self._clear_count = 0
            tier2 = True
            reason = "fail_safe_critical_bypass"
        else:
            self._crit_count = 0
            self._latched = False
            self._clear_count = 0
            self._do_hist.clear()

        tier1 = bool(
            do_valid
            and not tier2
            and cfg.tier1_threshold is not None
            and is_finite(forecast_lower)
            and forecast_lower is not None
            and forecast_lower < cfg.tier1_threshold
        )

        if critical_bypass:
            state = State.TIER_2
        elif not do_valid:
            state = State.TIER_0
            reason = "do_probe_isolated:" + ",".join(sorted(isolated & {cfg.primary} or isolated))
            if locked:
                reason += "|lockout"
        elif tier2:
            state = State.TIER_2
        elif tier1:
            state = State.TIER_1
            reason = "forecast_lower_below_threshold"
        elif isolated:
            state = State.NORMAL
            reason = "other_probe_isolated:" + ",".join(sorted(isolated))
        else:
            state = State.NORMAL
            reason = ""

        onset = state == State.TIER_2 and self._since_tier2 > cfg.rearm_ticks
        self._since_tier2 = 0 if state == State.TIER_2 else self._since_tier2 + 1

        return Decision(
            tick=tick,
            state=state,
            page_human=state == State.TIER_2,
            page_onset=onset,
            boost_command=state in (State.TIER_1, State.TIER_2),
            do_valid=do_valid,
            lockout=locked,
            tier0_any=bool(isolated),
            isolated=tuple(sorted(isolated)),
            new_tickets=tuple(f"{t.ticket_id}:{t.channel}:{t.kind}" for t in new),
            reason=reason,
        )

    def run_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Stream a frame row by row. Optional columns: maintenance, pump_closed, forecast_lower."""
        names = list(self._monitors)
        cols = {n: _col(frame, n) for n in names}
        maint = _col(frame, "maintenance", default=0.0)
        pump = _col(frame, "pump_closed", default=float("nan"))
        fcst = _col(frame, "forecast_lower", default=float("nan"))
        rows: list[dict[str, Any]] = []
        for i in range(len(frame)):
            d = self.update(
                {n: float(cols[n][i]) for n in names},
                maintenance=bool(maint[i] > 0.5),
                pump_closed=None if math.isnan(pump[i]) else bool(pump[i] > 0.5),
                forecast_lower=None if math.isnan(fcst[i]) else float(fcst[i]),
            )
            rows.append(
                {
                    "state": str(d.state),
                    "page_human": d.page_human,
                    "page_onset": d.page_onset,
                    "boost_command": d.boost_command,
                    "do_valid": d.do_valid,
                    "lockout": d.lockout,
                    "tier0_any": d.tier0_any,
                    "isolated": "|".join(d.isolated),
                    "new_tickets": "|".join(d.new_tickets),
                    "reason": d.reason,
                }
            )
        return pd.DataFrame(rows, index=frame.index)


def _col(frame: pd.DataFrame, name: str, default: float = float("nan")) -> np.ndarray:
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    return np.full(len(frame), default, dtype=float)


class NaiveThresholdAlarm:
    """Naive single probe threshold alarm: page when the raw reading is below a threshold."""

    def __init__(self, threshold: float, rearm_ticks: int = 3) -> None:
        self.threshold = threshold
        self.rearm_ticks = rearm_ticks
        self._since = 10**9

    def update(self, value: float | None) -> tuple[bool, bool]:
        """Return ``(alarm_active, alarm_onset)`` for the current reading."""
        active = bool(is_finite(value) and value is not None and value < self.threshold)
        onset = active and self._since > self.rearm_ticks
        self._since = 0 if active else self._since + 1
        return active, onset

    def run(self, values: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised convenience wrapper over a whole series."""
        act = np.zeros(len(values), dtype=bool)
        ons = np.zeros(len(values), dtype=bool)
        for i, v in enumerate(values):
            act[i], ons[i] = self.update(float(v))
        return act, ons


# Site presets -------------------------------------------------------------------------


def freshwater_raceway_config(
    prefix: str = "EXIT",
    pair_prefix: str = "ENTRANCE",
    *,
    critical: float = 7.0,
    warn: float = 8.5,
    tier1_threshold: float | None = 9.63,
) -> SupervisorConfig:
    """Preore style freshwater raceway (20 minute ticks, mg/L, paired ENTRANCE and EXIT probes)."""
    chans: list[ChannelSpec] = []
    for side in (pair_prefix, prefix):
        g = side
        chans += [
            ChannelSpec(f"{side}-ODO", g, lo=0.0, hi=20.0, max_step=2.5, flat_ticks=12),
            ChannelSpec(f"{side}-Temp", g, lo=0.0, hi=35.0, max_step=4.0, flat_ticks=12),
            ChannelSpec(f"{side}-pH", g, lo=4.0, hi=11.0, max_step=0.8, flat_ticks=12),
            ChannelSpec(f"{side}-NO3", g, lo=0.0, hi=1000.0, max_step=None, flat_ticks=12),
            ChannelSpec(f"{side}-NH4+", g, lo=0.0, hi=50.0, max_step=None),
            ChannelSpec(f"{side}-Cond", g, lo=0.0, hi=1000.0, max_step=None),
            ChannelSpec(f"{side}-Depth", g, lo=-1.0, hi=5.0, max_step=None, flat_ticks=12),
        ]
    chans = [replace(c, depth_drop_m=0.25) if c.name.endswith("Depth") else c for c in chans]
    pairs = (
        PairSpec(
            "NO3",
            f"{pair_prefix}-NO3",
            f"{prefix}-NO3",
            expected_offset=0.0,
            trip=5.0,
            clear=2.0,
        ),
        PairSpec(
            "ODO",
            f"{pair_prefix}-ODO",
            f"{prefix}-ODO",
            expected_offset=-1.55,
            trip=4.0,
            clear=2.5,
        ),
    )
    return SupervisorConfig(
        primary=f"{prefix}-ODO",
        channels=tuple(chans),
        pairs=pairs,
        critical=critical,
        warn=warn,
        corroborating_probe=f"{pair_prefix}-ODO",
        corroborating_warn=warn,
        tier1_threshold=tier1_threshold,
        settle_ticks=3,
    )


def marine_cage_config(*, critical: float = 60.0, warn: float = 70.0) -> SupervisorConfig:
    """GIFAS style marine sea cage (10 minute ticks, DO percent saturation, salinity in PSU)."""
    chans = (
        ChannelSpec("do", "cage", lo=0.0, hi=145.0, max_step=15.0, nan_ticks=3, flat_ticks=12),
        ChannelSpec(
            "sal", "cage", lo=25.0, hi=40.0, max_step=None, nan_ticks=3, air_indicator=True
        ),
        ChannelSpec("temp", "cage", lo=-2.0, hi=30.0, max_step=None, nan_ticks=3, flat_ticks=12),
    )
    return SupervisorConfig(
        primary="do",
        channels=chans,
        critical=critical,
        warn=warn,
        settle_ticks=12,
        confirm_air_ticks=2,
        rearm_ticks=6,
    )


def tank_config(
    *, critical: float = 4.0, warn: float = 5.0, tick_minutes: float = 5.0
) -> SupervisorConfig:
    """Oman style recirculating tank (mg/L, single DO probe). Tick counts scale with cadence.

    Time based parameters are defined in minutes at 5 minute ticks and converted to ticks, so
    the same physical persistence (10 minutes critical breach, 15 minute outage, 1 hour
    re arm) applies to the 5 minute and the 1 minute archives.
    """

    def ticks(minutes: float, floor: int = 1) -> int:
        return max(floor, round(minutes / tick_minutes))

    chans = (
        ChannelSpec(
            "do",
            "tank",
            lo=0.0,
            hi=20.0,
            max_step=3.0,
            nan_ticks=ticks(15, 3),
            flat_ticks=ticks(60, 6),
            hold_ticks=ticks(10, 2),
        ),
        ChannelSpec(
            "temp",
            "tank",
            lo=5.0,
            hi=40.0,
            max_step=3.0,
            nan_ticks=ticks(15, 3),
            flat_ticks=ticks(120, 12),
            hold_ticks=ticks(10, 2),
        ),
        ChannelSpec(
            "ph",
            "tank",
            lo=4.0,
            hi=11.0,
            max_step=1.0,
            nan_ticks=ticks(15, 3),
            flat_ticks=ticks(120, 12),
            hold_ticks=ticks(10, 2),
        ),
    )
    return SupervisorConfig(
        primary="do",
        channels=chans,
        critical=critical,
        warn=warn,
        critical_ticks=ticks(10, 2),
        settle_ticks=ticks(15, 3),
        rearm_ticks=ticks(60, 3),
        pump_fall_ticks=ticks(15, 3),
        confirm_air_ticks=ticks(10, 2),
        ticket_cooldown=ticks(180, 36),
    )


# Causal invariance ---------------------------------------------------------------------

_COMPARE_COLS = (
    "state",
    "page_human",
    "page_onset",
    "boost_command",
    "do_valid",
    "lockout",
    "tier0_any",
    "isolated",
    "new_tickets",
)


def _mutate_future(frame: pd.DataFrame, cut: int, rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    n_future = len(out) - (cut + 1)
    if n_future <= 0:
        return out
    for col in out.columns:
        s = pd.to_numeric(out[col], errors="coerce")
        if s.notna().sum() == 0:
            continue
        lo = float(np.nanmin(s.to_numpy(dtype=float)))
        hi = float(np.nanmax(s.to_numpy(dtype=float)))
        span = max(hi - lo, 1.0)
        junk = rng.uniform(lo - 5 * span, hi + 5 * span, size=n_future)
        junk[rng.random(n_future) < 0.2] = np.nan
        junk[rng.random(n_future) < 0.05] = 1e6
        junk[rng.random(n_future) < 0.05] = -1e6
        vals = out[col].to_numpy(dtype=float, copy=True)
        vals[cut + 1 :] = junk
        out[col] = vals
    return out


def verify_causal_invariance(
    frame: pd.DataFrame,
    make_supervisor: Any,
    cut_indices: Sequence[int] | None = None,
    n_cuts: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    """Prove that decisions at ticks ``<= t`` do not depend on rows strictly after ``t``.

    For every cut index ``t`` the rows ``> t`` of every input column are replaced by random
    junk (NaN, huge values, random draws), the full frame is replayed through a fresh
    supervisor and every decision column at ticks ``<= t`` is compared against the replay of
    the untouched frame. A second check replays only the prefix ``frame.iloc[:t + 1]``.

    Args:
        frame: Input frame (channel columns plus optional ``maintenance``, ``pump_closed``,
            ``forecast_lower``).
        make_supervisor: Zero argument factory returning a fresh ``CausalSafetySupervisor``.
        cut_indices: Explicit cut positions. Random cuts are drawn when omitted.
        n_cuts: Number of random cuts.
        seed: RNG seed.

    Returns:
        Dict with ``max_state_diff`` (count of differing states at ticks ``<= t``, maximised
        over cuts), ``max_decision_diff`` (same for every decision column),
        ``max_truncation_diff`` and ``passed``.
    """
    rng = np.random.default_rng(seed)
    base = make_supervisor().run_frame(frame)
    n = len(frame)
    if cut_indices is None:
        cut_indices = sorted(int(x) for x in rng.integers(10, max(11, n - 2), size=n_cuts))
    max_state = 0
    max_dec = 0
    max_trunc = 0
    compared = 0
    for cut in cut_indices:
        mutated = _mutate_future(frame, cut, rng)
        alt = make_supervisor().run_frame(mutated)
        head_b = base.iloc[: cut + 1]
        head_a = alt.iloc[: cut + 1]
        max_state = max(max_state, int((head_b["state"] != head_a["state"]).sum()))
        dec = 0
        for col in _COMPARE_COLS:
            dec += int((head_b[col] != head_a[col]).sum())
        max_dec = max(max_dec, dec)
        trunc = make_supervisor().run_frame(frame.iloc[: cut + 1])
        tdiff = 0
        for col in _COMPARE_COLS:
            tdiff += int((head_b[col] != trunc[col]).sum())
        max_trunc = max(max_trunc, tdiff)
        compared += (cut + 1) * len(_COMPARE_COLS)
    return {
        "n_cuts": len(cut_indices),
        "cut_indices": [int(c) for c in cut_indices],
        "n_frame_rows": int(n),
        "n_compared_decision_cells": int(compared),
        "max_state_diff": int(max_state),
        "max_decision_diff": int(max_dec),
        "max_truncation_diff": int(max_trunc),
        "passed": bool(max_state == 0 and max_dec == 0 and max_trunc == 0),
    }
