"""Read only shadow gateway for passive aquaculture telemetry auditing (stdlib only).

Polls or simulates 1 second raceway PLC scans, encodes and decodes every scan through
``src.safety.modbus_map``, evaluates deterministic 2oo3 hybrid voting through
``src.safety.plc_interlock``, writes an NDJSON audit trail (``shadow_audit.jsonl``),
and enforces strict read only operation so actuator coil writes are always refused.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.safety.modbus_map import (
    decision_to_registers,
    registers_to_scan,
    scan_to_registers,
)
from src.safety.plc_interlock import (
    InterlockState,
    PlcInterlockConfig,
    PlcTickInput,
    evaluate_plc_interlock,
)

ACTUATOR_COIL_ADDRESSES: frozenset[int] = frozenset({1, 2, 3})


class ReadOnlyWriteBlockedError(PermissionError):
    """Raised when code attempts to write a physical actuator coil in read only shadow mode."""


@dataclass(frozen=True)
class ShadowGatewayConfig:
    """Runtime settings for the read only shadow gateway."""

    output_dir: Path = Path("shadow_logs")
    audit_filename: str = "shadow_audit.jsonl"
    read_only: bool = True
    smoke_ticks: int = 60
    tick_interval_s: float = 0.0
    simulate: bool = True
    raceway_id: str = "RW-01"

    def __post_init__(self) -> None:
        if not self.read_only:
            raise ValueError(
                "Shadow gateway requires read_only=True. Actuator control is disabled in shadow mode."
            )
        if self.smoke_ticks < 1:
            raise ValueError("smoke_ticks must be at least 1.")


def generate_simulated_scan(tick: int, total_ticks: int = 60) -> tuple[PlcTickInput, str]:
    """Generate a realistic 1 s raceway scan covering nominal, drift, and brief flow trip.

    The phase layout scales smoothly with ``total_ticks`` while keeping all three regimes
    present for any run of at least 12 ticks:
    * nominal healthy dual optical probes plus aligned physics virtual probe
    * gradual single probe drift exceeding divergence threshold (2oo3 isolation)
    * brief hardwired flow switch trip (immediate Layer 1 emergency recommendation)
    """
    n = max(12, total_ticks)
    drift_start = max(4, n // 3)
    drift_end = max(drift_start + 3, (2 * n) // 3)
    trip_start = max(drift_end + 1, n - max(4, n // 8))
    trip_end = min(n, trip_start + max(2, n // 15))

    wave = 0.12 * math.sin(tick * 0.25)
    base_do = round(9.30 + wave, 2)
    virtual_do = round(base_do + 0.04, 2)
    pump_amps = round(8.45 + 0.10 * math.cos(tick * 0.18), 2)
    lox_bar = round(5.85 + 0.08 * math.sin(tick * 0.12), 2)

    if trip_start <= tick < trip_end:
        scan = PlcTickInput(
            do_probe_a_mg_l=base_do,
            do_probe_b_mg_l=round(base_do - 0.08, 2),
            probe_a_ok=True,
            probe_b_ok=True,
            pump_current_amps=0.40,
            flow_switch_ok=False,
            lox_pressure_bar=lox_bar,
            aerator_power_ok=True,
            maintenance_switch_on=False,
            virtual_do_mg_l=virtual_do,
            virtual_do_ok=True,
            virtual_cusum_drift=False,
        )
        return scan, "flow_trip"

    if drift_start <= tick < drift_end:
        progress = (tick - drift_start + 1) / max(1, drift_end - drift_start)
        drift_offset = 1.6 + 1.8 * progress
        scan = PlcTickInput(
            do_probe_a_mg_l=round(base_do + drift_offset, 2),
            do_probe_b_mg_l=round(base_do - 0.03, 2),
            probe_a_ok=True,
            probe_b_ok=True,
            pump_current_amps=pump_amps,
            flow_switch_ok=True,
            lox_pressure_bar=lox_bar,
            aerator_power_ok=True,
            maintenance_switch_on=False,
            virtual_do_mg_l=virtual_do,
            virtual_do_ok=True,
            virtual_cusum_drift=True,
        )
        return scan, "probe_drift"

    scan = PlcTickInput(
        do_probe_a_mg_l=base_do,
        do_probe_b_mg_l=round(base_do + 0.07, 2),
        probe_a_ok=True,
        probe_b_ok=True,
        pump_current_amps=pump_amps,
        flow_switch_ok=True,
        lox_pressure_bar=lox_bar,
        aerator_power_ok=True,
        maintenance_switch_on=False,
        virtual_do_mg_l=virtual_do,
        virtual_do_ok=True,
        virtual_cusum_drift=False,
    )
    return scan, "nominal"


class ShadowGatewayRunner:
    """Executes passive Modbus scan decoding, interlock evaluation, and NDJSON auditing."""

    def __init__(
        self,
        config: ShadowGatewayConfig,
        interlock_config: PlcInterlockConfig | None = None,
    ) -> None:
        self.config = config
        self.interlock_config = interlock_config or PlcInterlockConfig()
        self.output_path = self.config.output_dir / self.config.audit_filename
        self.blocked_write_attempts = 0
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def _append_audit_record(self, record: dict[str, Any]) -> None:
        with self.output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=False) + "\n")

    def attempt_coil_write(self, coil_address: int, value: bool, tick: int = -1) -> None:
        """Refuse any Modbus coil write attempt and persist a blocked violation entry."""
        self.blocked_write_attempts += 1
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        violation = {
            "event": "blocked_write_violation",
            "timestamp_utc": now_utc,
            "raceway_id": self.config.raceway_id,
            "tick": tick,
            "read_only": self.config.read_only,
            "coil_address": int(coil_address),
            "requested_value": bool(value),
            "is_actuator_coil": int(coil_address) in ACTUATOR_COIL_ADDRESSES,
            "action": "blocked",
            "reason": "Shadow gateway enforces read_only=True; no live PLC writes are permitted.",
        }
        self._append_audit_record(violation)
        raise ReadOnlyWriteBlockedError(
            f"Blocked Modbus coil write to address {coil_address} (value={bool(value)}) "
            "because shadow gateway is strictly read_only=True."
        )

    def evaluate_tick(
        self,
        tick: int,
        scan: PlcTickInput,
        scenario: str,
        timestamp_utc: str,
    ) -> dict[str, Any]:
        """Round trip one scan through Modbus registers, evaluate PLC logic, and log it."""
        encoded_in = scan_to_registers(scan)
        decoded_scan = registers_to_scan(encoded_in)
        decision = evaluate_plc_interlock(decoded_scan, self.interlock_config)
        encoded_out = decision_to_registers(decision)

        record: dict[str, Any] = {
            "event": "shadow_tick",
            "timestamp_utc": timestamp_utc,
            "raceway_id": self.config.raceway_id,
            "tick": tick,
            "scenario": scenario,
            "read_only": self.config.read_only,
            "is_simulation": self.config.simulate,
            "input_registers": {str(k): v for k, v in encoded_in["input_registers"].items()},
            "input_coils": {str(k): v for k, v in encoded_in["coils"].items()},
            "shadow_recommendation": {
                "state": str(decision.state),
                "voting_mode": decision.voting_mode,
                "emergency_interlock": decision.emergency_interlock,
                "aeration_relay_energize": decision.aeration_relay_energize,
                "maintenance_ticket": decision.maintenance_ticket,
                "ai_gated": decision.ai_gated,
                "delay_ticks": decision.delay_ticks,
                "suspect_probe": decision.suspect_probe,
                "active_trips": list(decision.active_trips),
                "reason": decision.reason,
            },
            "shadow_holding_registers": {
                str(k): v for k, v in encoded_out["holding_registers"].items()
            },
            "shadow_output_coils_not_written": {str(k): v for k, v in encoded_out["coils"].items()},
        }
        self._append_audit_record(record)
        return record

    def run_simulation(self) -> dict[str, Any]:
        """Run loopback simulation for ``smoke_ticks`` 1 s scans and return summary JSON."""
        if not self.config.simulate:
            raise ValueError(
                "Live field polling requires site specific Modbus TCP/RTU client binding. "
                "Use --simulate for offline loopback verification."
            )

        if self.output_path.exists():
            self.output_path.unlink()

        start_ts = datetime.now(UTC)
        state_counts: Counter[str] = Counter()
        voting_counts: Counter[str] = Counter()
        scenario_counts: Counter[str] = Counter()
        drift_ticks = 0
        emergency_ticks = 0
        first_drift_tick: int | None = None
        first_trip_tick: int | None = None

        for tick in range(self.config.smoke_ticks):
            tick_ts = (start_ts + timedelta(seconds=tick)).strftime("%Y-%m-%dT%H:%M:%SZ")
            scan, scenario = generate_simulated_scan(tick, total_ticks=self.config.smoke_ticks)
            record = self.evaluate_tick(tick, scan, scenario, tick_ts)

            rec = record["shadow_recommendation"]
            state = str(rec["state"])
            state_counts[state] += 1
            voting_counts[str(rec["voting_mode"])] += 1
            scenario_counts[scenario] += 1

            if state == str(InterlockState.TIER_0_PROBE_DIVERGENCE):
                drift_ticks += 1
                if first_drift_tick is None:
                    first_drift_tick = tick
            if state == str(InterlockState.TIER_2_EMERGENCY_INTERLOCK):
                emergency_ticks += 1
                if first_trip_tick is None:
                    first_trip_tick = tick

            if self.config.tick_interval_s > 0.0:
                time.sleep(self.config.tick_interval_s)

        summary: dict[str, Any] = {
            "service": "fishstral_shadow_gateway",
            "mode": "read_only_shadow_simulation",
            "read_only": self.config.read_only,
            "is_offline_hardware_emulation": True,
            "stdlib_only": True,
            "raceway_id": self.config.raceway_id,
            "ticks_processed": self.config.smoke_ticks,
            "audit_path": str(self.output_path),
            "blocked_write_attempts": self.blocked_write_attempts,
            "drift_detection_ticks": drift_ticks,
            "emergency_interlock_ticks": emergency_ticks,
            "first_drift_tick": first_drift_tick,
            "first_trip_tick": first_trip_tick,
            "state_counts": dict(state_counts),
            "voting_mode_counts": dict(voting_counts),
            "scenario_counts": dict(scenario_counts),
        }
        return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the read only shadow gateway."""
    parser = argparse.ArgumentParser(
        description="Fishstral read only shadow gateway (pure Python stdlib)."
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run built in 1 s loopback generator across nominal, drift, and flow trip phases.",
    )
    parser.add_argument(
        "--smoke-ticks",
        type=int,
        default=60,
        help="Number of 1 s scans to process in simulation mode (default: 60).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("shadow_logs"),
        help="Directory where shadow_audit.jsonl is written.",
    )
    parser.add_argument(
        "--tick-interval-s",
        type=float,
        default=0.0,
        help="Optional sleep between simulated ticks in seconds (default: 0.0).",
    )
    parser.add_argument(
        "--raceway-id",
        type=str,
        default="RW-01",
        help="Logical raceway label recorded in audit logs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for read only shadow gateway execution."""
    args = build_parser().parse_args(argv)
    if not args.simulate:
        raise SystemExit(
            "Pass --simulate for offline loopback verification. Live Modbus adapters require "
            "site specific hardware binding after safety review."
        )
    cfg = ShadowGatewayConfig(
        output_dir=args.output_dir,
        read_only=True,
        smoke_ticks=args.smoke_ticks,
        tick_interval_s=args.tick_interval_s,
        simulate=True,
        raceway_id=args.raceway_id,
    )
    runner = ShadowGatewayRunner(cfg)
    summary = runner.run_simulation()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
