"""Layer 1 hardware ready PLC interlock module (offline emulation, stdlib only).

Deterministic, dependency free, zero AI gating safety interlock designed to sit directly
on an edge PLC or industrial gateway reading two co located outlet dissolved oxygen probes
plus hardwired digital and analog telemetry at 1 second cadence.

Voting and fail safe semantics (2oo2 / 1oo2):

* **Hardwired PLC trip override (highest priority, never suppressed)**:
  Any loss of pump current, open flow switch, low LOX tank pressure, or loss of aerator
  power immediately triggers ``TIER_2_EMERGENCY_INTERLOCK`` with 0 tick delay, even if
  ``maintenance_switch_on`` is active.
* **``maintenance_switch_on`` semantics**:
  Represents a physical key switch on the local PLC cabinet used while technicians lift,
  rinse, or calibrate probes. When ON and all hardwired PLC utilities remain healthy,
  probe alarms are suppressed (``MAINTENANCE_OVERRIDE``, maintenance ticket logged) so
  probe cleaning never causes nuisance emergency alarms. Hardwired PLC trips STILL
  override maintenance mode immediately. Production cabinets should enforce an automatic
  timeout or spring return switch so a raceway cannot be left unmonitored.
* **Dual healthy probes (2oo2 available; 2oo3 hybrid when virtual probe is healthy)**:
  * Both probes below ``critical_do_mg_l`` -> instant ``TIER_2_EMERGENCY_INTERLOCK``
    (``2oo2_dual_drop``). Even a healthy virtual probe never overrides two agreeing
    physical probes below critical.
  * When ``virtual_do_ok`` is True and ``virtual_do_mg_l`` is finite within range, and
    the two physical probes diverge by at least ``divergence_mg_l``: run 2oo3 median
    voting (``2oo3_hybrid``). Identify the physical outlier farthest from
    ``virtual_do_mg_l`` as ``suspect_probe`` (``probe_a`` or ``probe_b``). If the 2oo3
    median is below ``critical_do_mg_l``, emit instant ``TIER_2_EMERGENCY_INTERLOCK``;
    otherwise emit ``TIER_0_PROBE_DIVERGENCE`` with a maintenance ticket.
  * When ``virtual_do_ok`` is False, preserve the exact 2oo2 behavior: one probe below
    ``critical_do_mg_l`` with divergence >= ``divergence_mg_l`` isolates
    ``TIER_0_PROBE_DIVERGENCE`` (``2oo2_divergence_isolated``); both safe with
    divergence emits ``TIER_0_PROBE_DIVERGENCE`` (``2oo2_drift_warning``).
  * One probe below ``critical_do_mg_l`` and partner safe but readings close (diff below
    ``divergence_mg_l``, borderline near threshold) -> fail safe
    ``TIER_2_EMERGENCY_INTERLOCK``.
* **Single surviving probe (1oo2 degraded fail safe; 1oo2 virtual audit when available)**:
  * Surviving probe below ``critical_do_mg_l`` -> instant ``TIER_2_EMERGENCY_INTERLOCK``.
  * Surviving probe at or above ``critical_do_mg_l`` while ``virtual_do_ok`` is True and
    either ``virtual_cusum_drift`` is True or
    ``abs(surviving - virtual_do_mg_l) >= virtual_divergence_mg_l`` ->
    ``TIER_0_PROBE_DIVERGENCE`` (``1oo2_virtual_audit``) with maintenance ticket.
  * Otherwise surviving probe at or above ``critical_do_mg_l`` ->
    ``TIER_0_PROBE_DIVERGENCE`` (``1oo2_degraded_safe``) with maintenance ticket for
    the faulted partner.
* **Dual probe loss (0oo2 blind)**:
  * Neither probe healthy -> instant ``TIER_2_EMERGENCY_INTERLOCK`` (fail safe energize
    emergency aeration and alert operator because oxygen visibility is lost).

Offline hardware emulation notice: this module is pure Python stdlib and verified strictly
against deterministic synthetic scenarios (``is_offline_hardware_emulation: true``). It has
NOT been wired to a physical PLC or tested on a live farm.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class InterlockState(StrEnum):
    """Discrete deterministic states emitted by the PLC interlock."""

    NORMAL = "NORMAL"
    TIER_0_PROBE_DIVERGENCE = "TIER_0_PROBE_DIVERGENCE"
    TIER_2_EMERGENCY_INTERLOCK = "TIER_2_EMERGENCY_INTERLOCK"
    MAINTENANCE_OVERRIDE = "MAINTENANCE_OVERRIDE"


@dataclass(frozen=True)
class PlcInterlockConfig:
    """Explicit physical thresholds for one raceway outlet PLC interlock."""

    critical_do_mg_l: float = 7.0
    divergence_mg_l: float = 2.0
    virtual_divergence_mg_l: float = 1.5
    min_pump_current_amps: float = 2.0
    min_lox_pressure_bar: float = 1.5
    probe_min_mg_l: float = 0.0
    probe_max_mg_l: float = 25.0


@dataclass(frozen=True)
class PlcTickInput:
    """Single 1 second edge scan of dual co located outlet probes and hardwired PLC inputs."""

    do_probe_a_mg_l: float | None
    do_probe_b_mg_l: float | None
    probe_a_ok: bool = True
    probe_b_ok: bool = True
    pump_current_amps: float | None = None
    flow_switch_ok: bool = True
    lox_pressure_bar: float | None = None
    aerator_power_ok: bool = True
    maintenance_switch_on: bool = False
    virtual_do_mg_l: float | None = None
    virtual_do_ok: bool = False
    virtual_cusum_drift: bool = False


@dataclass(frozen=True)
class PlcInterlockDecision:
    """Deterministic output emitted within a single PLC scan tick (0 tick delay)."""

    state: InterlockState
    emergency_interlock: bool
    aeration_relay_energize: bool
    maintenance_ticket: bool
    ai_gated: bool
    delay_ticks: int
    voting_mode: str
    active_trips: tuple[str, ...]
    suspect_probe: str | None
    reason: str


def _is_valid_probe(value: float | None, ok_flag: bool, lo: float, hi: float) -> bool:
    return bool(ok_flag and value is not None and math.isfinite(value) and lo <= value <= hi)


def evaluate_plc_interlock(
    scan: PlcTickInput,
    cfg: PlcInterlockConfig | None = None,
) -> PlcInterlockDecision:
    """Evaluate one deterministic PLC scan tick without any AI model or external dependency."""
    c = cfg or PlcInterlockConfig()

    trips: list[str] = []
    if not scan.flow_switch_ok:
        trips.append("flow_switch_open")
    if not scan.aerator_power_ok:
        trips.append("aerator_power_loss")
    if scan.pump_current_amps is not None and (
        not math.isfinite(scan.pump_current_amps)
        or scan.pump_current_amps < c.min_pump_current_amps
    ):
        trips.append("pump_current_drop")
    if scan.lox_pressure_bar is not None and (
        not math.isfinite(scan.lox_pressure_bar) or scan.lox_pressure_bar < c.min_lox_pressure_bar
    ):
        trips.append("lox_pressure_drop")

    if trips:
        return PlcInterlockDecision(
            state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            emergency_interlock=True,
            aeration_relay_energize=True,
            maintenance_ticket=False,
            ai_gated=False,
            delay_ticks=0,
            voting_mode="hardwired_trip",
            active_trips=tuple(trips),
            suspect_probe=None,
            reason="hardwired_plc_trip:" + ",".join(trips),
        )

    if scan.maintenance_switch_on:
        return PlcInterlockDecision(
            state=InterlockState.MAINTENANCE_OVERRIDE,
            emergency_interlock=False,
            aeration_relay_energize=False,
            maintenance_ticket=True,
            ai_gated=False,
            delay_ticks=0,
            voting_mode="maintenance_switch",
            active_trips=(),
            suspect_probe=None,
            reason="maintenance_switch_on_hardwired_utilities_healthy",
        )

    a_ok = _is_valid_probe(
        scan.do_probe_a_mg_l, scan.probe_a_ok, c.probe_min_mg_l, c.probe_max_mg_l
    )
    b_ok = _is_valid_probe(
        scan.do_probe_b_mg_l, scan.probe_b_ok, c.probe_min_mg_l, c.probe_max_mg_l
    )
    v_ok = _is_valid_probe(
        scan.virtual_do_mg_l, scan.virtual_do_ok, c.probe_min_mg_l, c.probe_max_mg_l
    )

    if a_ok and b_ok:
        assert scan.do_probe_a_mg_l is not None and scan.do_probe_b_mg_l is not None
        a_val = scan.do_probe_a_mg_l
        b_val = scan.do_probe_b_mg_l
        a_crit = a_val < c.critical_do_mg_l
        b_crit = b_val < c.critical_do_mg_l
        diff = abs(a_val - b_val)

        if a_crit and b_crit:
            return PlcInterlockDecision(
                state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
                emergency_interlock=True,
                aeration_relay_energize=True,
                maintenance_ticket=False,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="2oo2_dual_drop",
                active_trips=("dual_probe_critical",),
                suspect_probe=None,
                reason=f"dual_probe_below_critical:a={a_val:.2f},b={b_val:.2f}",
            )

        if v_ok and diff >= c.divergence_mg_l:
            assert scan.virtual_do_mg_l is not None
            v_val = scan.virtual_do_mg_l
            median_val = sorted((a_val, b_val, v_val))[1]
            suspect = "probe_a" if abs(a_val - v_val) >= abs(b_val - v_val) else "probe_b"
            if median_val < c.critical_do_mg_l:
                return PlcInterlockDecision(
                    state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
                    emergency_interlock=True,
                    aeration_relay_energize=True,
                    maintenance_ticket=True,
                    ai_gated=False,
                    delay_ticks=0,
                    voting_mode="2oo3_hybrid",
                    active_trips=("hybrid_2oo3_median_critical",),
                    suspect_probe=suspect,
                    reason=(
                        f"hybrid_2oo3_median_below_critical:median={median_val:.2f},"
                        f"suspect={suspect},virtual={v_val:.2f},diff={diff:.2f}"
                    ),
                )
            return PlcInterlockDecision(
                state=InterlockState.TIER_0_PROBE_DIVERGENCE,
                emergency_interlock=False,
                aeration_relay_energize=False,
                maintenance_ticket=True,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="2oo3_hybrid",
                active_trips=(),
                suspect_probe=suspect,
                reason=(
                    f"hybrid_2oo3_divergence_isolated:median={median_val:.2f},"
                    f"suspect={suspect},virtual={v_val:.2f},diff={diff:.2f}"
                ),
            )

        if (a_crit or b_crit) and diff >= c.divergence_mg_l:
            suspect = "probe_a" if a_crit else "probe_b"
            return PlcInterlockDecision(
                state=InterlockState.TIER_0_PROBE_DIVERGENCE,
                emergency_interlock=False,
                aeration_relay_energize=False,
                maintenance_ticket=True,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="2oo2_divergence_isolated",
                active_trips=(),
                suspect_probe=suspect,
                reason=f"single_probe_drop_divergent:suspect={suspect},diff={diff:.2f}",
            )

        if a_crit or b_crit:
            return PlcInterlockDecision(
                state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
                emergency_interlock=True,
                aeration_relay_energize=True,
                maintenance_ticket=False,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="1oo2_borderline_critical",
                active_trips=("borderline_critical_agreement",),
                suspect_probe=None,
                reason=f"borderline_critical_fail_safe:a={a_val:.2f},b={b_val:.2f}",
            )

        if diff >= c.divergence_mg_l:
            return PlcInterlockDecision(
                state=InterlockState.TIER_0_PROBE_DIVERGENCE,
                emergency_interlock=False,
                aeration_relay_energize=False,
                maintenance_ticket=True,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="2oo2_drift_warning",
                active_trips=(),
                suspect_probe="unknown_drift",
                reason=f"dual_probe_divergence:diff={diff:.2f}",
            )

        return PlcInterlockDecision(
            state=InterlockState.NORMAL,
            emergency_interlock=False,
            aeration_relay_energize=False,
            maintenance_ticket=False,
            ai_gated=False,
            delay_ticks=0,
            voting_mode="2oo2_healthy",
            active_trips=(),
            suspect_probe=None,
            reason="dual_probes_and_utilities_healthy",
        )

    if a_ok or b_ok:
        surviving = scan.do_probe_a_mg_l if a_ok else scan.do_probe_b_mg_l
        assert surviving is not None
        surviving_name = "probe_a" if a_ok else "probe_b"
        faulted = "probe_b" if a_ok else "probe_a"
        if surviving < c.critical_do_mg_l:
            return PlcInterlockDecision(
                state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
                emergency_interlock=True,
                aeration_relay_energize=True,
                maintenance_ticket=True,
                ai_gated=False,
                delay_ticks=0,
                voting_mode="1oo2_surviving_probe_drop",
                active_trips=("single_surviving_probe_critical",),
                suspect_probe=faulted,
                reason=f"single_surviving_probe_below_critical:val={surviving:.2f},faulted={faulted}",
            )
        if v_ok:
            assert scan.virtual_do_mg_l is not None
            v_val = scan.virtual_do_mg_l
            v_diff = abs(surviving - v_val)
            if scan.virtual_cusum_drift or v_diff >= c.virtual_divergence_mg_l:
                return PlcInterlockDecision(
                    state=InterlockState.TIER_0_PROBE_DIVERGENCE,
                    emergency_interlock=False,
                    aeration_relay_energize=False,
                    maintenance_ticket=True,
                    ai_gated=False,
                    delay_ticks=0,
                    voting_mode="1oo2_virtual_audit",
                    active_trips=(),
                    suspect_probe=surviving_name,
                    reason=(
                        f"single_surviving_probe_virtual_audit:surviving={surviving_name},"
                        f"faulted={faulted},vdiff={v_diff:.2f},cusum={scan.virtual_cusum_drift}"
                    ),
                )
        return PlcInterlockDecision(
            state=InterlockState.TIER_0_PROBE_DIVERGENCE,
            emergency_interlock=False,
            aeration_relay_energize=False,
            maintenance_ticket=True,
            ai_gated=False,
            delay_ticks=0,
            voting_mode="1oo2_degraded_safe",
            active_trips=(),
            suspect_probe=faulted,
            reason=f"partner_probe_offline_surviving_safe:faulted={faulted}",
        )

    return PlcInterlockDecision(
        state=InterlockState.TIER_2_EMERGENCY_INTERLOCK,
        emergency_interlock=True,
        aeration_relay_energize=True,
        maintenance_ticket=True,
        ai_gated=False,
        delay_ticks=0,
        voting_mode="0oo2_dual_probe_loss",
        active_trips=("dual_probe_offline",),
        suspect_probe="both_probes",
        reason="both_outlet_probes_faulted_fail_safe_interlock",
    )


def _scenario_suite() -> list[dict[str, Any]]:
    """Deterministic offline hardware emulation scenarios."""
    cases: list[tuple[str, PlcTickInput, InterlockState, bool, bool]] = [
        (
            "normal_dual_healthy",
            PlcTickInput(9.2, 9.4, True, True, 8.5, True, 6.0, True, False),
            InterlockState.NORMAL,
            False,
            False,
        ),
        (
            "dual_probe_critical_drop",
            PlcTickInput(6.4, 6.5, True, True, 8.5, True, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "single_probe_crash_divergent_partner_healthy",
            PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "dual_probe_safe_drift_detected",
            PlcTickInput(8.2, 10.9, True, True, 8.5, True, 6.0, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "borderline_critical_agreement_fail_safe",
            PlcTickInput(6.8, 7.2, True, True, 8.5, True, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "single_surviving_probe_safe_partner_offline",
            PlcTickInput(9.1, None, True, False, 8.5, True, 6.0, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "single_surviving_probe_critical_drop",
            PlcTickInput(6.6, None, True, False, 8.5, True, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            True,
        ),
        (
            "dual_probe_total_loss_fail_safe",
            PlcTickInput(None, float("nan"), False, False, 8.5, True, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            True,
        ),
        (
            "pump_current_drop_hardwired_trip",
            PlcTickInput(9.5, 9.4, True, True, 0.4, True, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "flow_switch_open_hardwired_trip",
            PlcTickInput(9.5, 9.4, True, True, 8.5, False, 6.0, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "lox_pressure_drop_hardwired_trip",
            PlcTickInput(9.5, 9.4, True, True, 8.5, True, 0.8, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "aerator_power_loss_hardwired_trip",
            PlcTickInput(9.5, 9.4, True, True, 8.5, True, 6.0, False, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "maintenance_switch_suppresses_probe_lift",
            PlcTickInput(1.0, 1.2, True, True, 8.5, True, 6.0, True, True),
            InterlockState.MAINTENANCE_OVERRIDE,
            False,
            True,
        ),
        (
            "hardwired_trip_overrides_maintenance_switch",
            PlcTickInput(9.5, 9.4, True, True, 8.5, False, 6.0, True, True),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            False,
        ),
        (
            "hybrid_2oo3_single_probe_crash_isolated",
            PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False, 9.3, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "hybrid_2oo3_probe_b_high_drift_isolated",
            PlcTickInput(9.3, 12.1, True, True, 8.5, True, 6.0, True, False, 9.4, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "hybrid_2oo3_median_critical_interlock",
            PlcTickInput(6.2, 9.1, True, True, 8.5, True, 6.0, True, False, 6.4, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            True,
        ),
        (
            "hybrid_1oo2_virtual_audit_cusum_drift",
            PlcTickInput(9.5, None, True, False, 8.5, True, 6.0, True, False, 9.3, True, True),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "hybrid_1oo2_virtual_audit_divergence",
            PlcTickInput(11.4, None, True, False, 8.5, True, 6.0, True, False, 9.3, True, False),
            InterlockState.TIER_0_PROBE_DIVERGENCE,
            False,
            True,
        ),
        (
            "hybrid_1oo2_surviving_critical_ignores_high_virtual",
            PlcTickInput(6.5, None, True, False, 8.5, True, 6.0, True, False, 9.4, True, False),
            InterlockState.TIER_2_EMERGENCY_INTERLOCK,
            True,
            True,
        ),
    ]
    cfg = PlcInterlockConfig()
    rows: list[dict[str, Any]] = []
    for name, scan, exp_state, exp_alarm, exp_ticket in cases:
        d = evaluate_plc_interlock(scan, cfg)
        passed = (
            d.state == exp_state
            and d.emergency_interlock == exp_alarm
            and d.maintenance_ticket == exp_ticket
            and d.delay_ticks == 0
            and d.ai_gated is False
        )
        rows.append(
            {
                "scenario": name,
                "expected_state": str(exp_state),
                "actual_state": str(d.state),
                "emergency_interlock": d.emergency_interlock,
                "maintenance_ticket": d.maintenance_ticket,
                "voting_mode": d.voting_mode,
                "active_trips": list(d.active_trips),
                "suspect_probe": d.suspect_probe,
                "delay_ticks": d.delay_ticks,
                "ai_gated": d.ai_gated,
                "passed": passed,
            }
        )
    return rows


def benchmark_latency(n_ticks: int = 50_000) -> dict[str, Any]:
    """Measure deterministic per tick CPU latency using stdlib monotonic clock."""
    cfg = PlcInterlockConfig()
    inputs = [
        PlcTickInput(9.2, 9.4, True, True, 8.5, True, 6.0, True, False),
        PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False),
        PlcTickInput(6.5, 6.6, True, True, 8.5, True, 6.0, True, False),
        PlcTickInput(9.3, 9.3, True, True, 0.3, True, 6.0, True, False),
    ]
    # Warmup
    for i in range(1_000):
        evaluate_plc_interlock(inputs[i & 3], cfg)

    samples_ns: list[int] = []
    t_all_start = time.perf_counter_ns()
    for i in range(n_ticks):
        t0 = time.perf_counter_ns()
        evaluate_plc_interlock(inputs[i & 3], cfg)
        samples_ns.append(time.perf_counter_ns() - t0)
    total_ms = (time.perf_counter_ns() - t_all_start) / 1e6

    samples_ns.sort()

    def pct_ms(q: float) -> float:
        idx = min(len(samples_ns) - 1, int(q * len(samples_ns)))
        return samples_ns[idx] / 1e6

    mean_ms = sum(samples_ns) / len(samples_ns) / 1e6
    p99_ms = pct_ms(0.99)
    return {
        "n_ticks": n_ticks,
        "total_elapsed_ms": round(total_ms, 3),
        "mean_ms_per_tick": round(mean_ms, 6),
        "p50_ms_per_tick": round(pct_ms(0.50), 6),
        "p95_ms_per_tick": round(pct_ms(0.95), 6),
        "p99_ms_per_tick": round(p99_ms, 6),
        "max_ms_per_tick": round(samples_ns[-1] / 1e6, 6),
        "target_ms_per_tick": 1.0,
        "passed_under_1ms_p99": bool(p99_ms < 1.0),
    }


def run_verification(out_path: Path) -> dict[str, Any]:
    """Run all offline hardware emulation scenarios plus latency benchmark and write JSON."""
    scenarios = _scenario_suite()
    n_passed = sum(1 for s in scenarios if s["passed"])
    latency = benchmark_latency(n_ticks=50_000)
    cfg = PlcInterlockConfig()
    summary: dict[str, Any] = {
        "experiment": "EXP-015",
        "name": "plc_interlock_offline_hardware_emulation",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_offline_hardware_emulation": True,
        "stdlib_only": True,
        "ai_gated": False,
        "disclaimer": (
            "Offline deterministic hardware emulation only. Verified in software with Python stdlib. "
            "Not yet wired to physical 1 s PLC switches, pump current transducers, LOX pressure gauges, "
            "or co located dual DO probes on a live trout farm."
        ),
        "config": {
            "critical_do_mg_l": cfg.critical_do_mg_l,
            "divergence_mg_l": cfg.divergence_mg_l,
            "virtual_divergence_mg_l": cfg.virtual_divergence_mg_l,
            "min_pump_current_amps": cfg.min_pump_current_amps,
            "min_lox_pressure_bar": cfg.min_lox_pressure_bar,
            "probe_min_mg_l": cfg.probe_min_mg_l,
            "probe_max_mg_l": cfg.probe_max_mg_l,
        },
        "maintenance_switch_semantics": (
            "When maintenance_switch_on is True and all hardwired PLC utilities remain healthy, "
            "probe alarms are suppressed (MAINTENANCE_OVERRIDE) with a maintenance ticket so probe "
            "cleaning causes zero emergency alarms. Hardwired PLC trips (pump current drop, flow "
            "switch open, LOX pressure drop, aerator power loss) ALWAYS override maintenance mode "
            "with 0 tick delay."
        ),
        "scenarios_total": len(scenarios),
        "scenarios_passed": n_passed,
        "all_scenarios_passed": n_passed == len(scenarios),
        "scenarios": scenarios,
        "latency_benchmark": latency,
        "overall_passed": bool(n_passed == len(scenarios) and latency["passed_under_1ms_p99"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint writing results/plc_interlock_verification.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/plc_interlock_verification.json"),
        help="Output JSON path for offline hardware emulation verification.",
    )
    args = parser.parse_args(argv)
    summary = run_verification(args.out)
    lat = summary["latency_benchmark"]
    print(
        json.dumps(
            {
                "experiment": summary["experiment"],
                "is_offline_hardware_emulation": summary["is_offline_hardware_emulation"],
                "scenarios_passed": f"{summary['scenarios_passed']}/{summary['scenarios_total']}",
                "mean_ms_per_tick": lat["mean_ms_per_tick"],
                "p99_ms_per_tick": lat["p99_ms_per_tick"],
                "passed_under_1ms_p99": lat["passed_under_1ms_p99"],
                "overall_passed": summary["overall_passed"],
            },
            indent=2,
        )
    )
    if not summary["overall_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
