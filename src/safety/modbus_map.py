"""OpenPLC and Modbus RTU (IEC 61131-3) register map specification (pure stdlib).

Defines a deterministic, zero dependency register contract bridging RS485 optical
dissolved oxygen probes (for example Yosemitech Y504-A or generic Modbus RTU sensors),
hardwired edge PLC inputs, the optional physics virtual probe channel, and Fishstral
interlock valve outputs.

Offline specification notice: this module is pure Python stdlib and does NOT open a
serial port, TCP socket, or physical PLC connection. Scaled 16 bit signed integer
registers (``int16`` with explicit scale factors and ``-32768`` invalid sentinel) are
used for IEC 61131-3 OpenPLC ``%IW`` / ``%QW`` / ``%MW`` compatibility without float
endianness ambiguity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from src.safety.plc_interlock import InterlockState, PlcInterlockDecision, PlcTickInput

INVALID_INT16_SENTINEL: int = -32768
SCALE_CENTI: float = 100.0


@dataclass(frozen=True)
class RegisterSpec:
    """Metadata for one Modbus RTU register or coil mapped to IEC 61131-3."""

    address: int
    name: str
    iec_address: str
    data_type: str
    scale: float
    unit: str
    access: str
    description: str


RS485_PROBE_PROFILE: dict[str, Any] = {
    "reference_sensor": "Yosemitech Y504-A or generic RS485 optical DO probe",
    "protocol": "Modbus RTU over RS485",
    "default_serial": "9600 baud, 8 data bits, no parity, 1 stop bit (8N1)",
    "native_probe_a_slave_id": 1,
    "native_probe_b_slave_id": 2,
    "native_float_pair_note": (
        "Many optical DO probes expose native IEEE 754 float32 pairs in holding registers; "
        "the edge PLC polls those probes and stores scaled int16 values into %IW registers below."
    ),
    "invalid_int16_sentinel": INVALID_INT16_SENTINEL,
}


INPUT_REGISTERS: tuple[RegisterSpec, ...] = (
    RegisterSpec(
        address=30001,
        name="do_probe_a_mg_l",
        iec_address="%IW0",
        data_type="int16",
        scale=0.01,
        unit="mg/L",
        access="ro",
        description="Co located outlet optical probe A dissolved oxygen scaled by 100.",
    ),
    RegisterSpec(
        address=30002,
        name="do_probe_b_mg_l",
        iec_address="%IW1",
        data_type="int16",
        scale=0.01,
        unit="mg/L",
        access="ro",
        description="Co located outlet optical probe B dissolved oxygen scaled by 100.",
    ),
    RegisterSpec(
        address=30003,
        name="pump_current_amps",
        iec_address="%IW2",
        data_type="int16",
        scale=0.01,
        unit="A",
        access="ro",
        description="Hardwired pump motor current transducer reading scaled by 100.",
    ),
    RegisterSpec(
        address=30004,
        name="lox_pressure_bar",
        iec_address="%IW3",
        data_type="int16",
        scale=0.01,
        unit="bar",
        access="ro",
        description="Hardwired liquid oxygen manifold pressure scaled by 100.",
    ),
    RegisterSpec(
        address=30005,
        name="virtual_do_mg_l",
        iec_address="%IW4",
        data_type="int16",
        scale=0.01,
        unit="mg/L",
        access="ro",
        description="Physics mass balance EKF virtual third probe estimate scaled by 100.",
    ),
    RegisterSpec(
        address=30006,
        name="scan_status_word",
        iec_address="%IW5",
        data_type="uint16",
        scale=1.0,
        unit="bitmask",
        access="ro",
        description=(
            "Packed boolean input flags: bit0 probe_a_ok, bit1 probe_b_ok, "
            "bit2 flow_switch_ok, bit3 aerator_power_ok, bit4 maintenance_switch_on, "
            "bit5 virtual_do_ok, bit6 virtual_cusum_drift."
        ),
    ),
)


HOLDING_REGISTERS: tuple[RegisterSpec, ...] = (
    RegisterSpec(
        address=40001,
        name="interlock_state_code",
        iec_address="%QW0",
        data_type="uint16",
        scale=1.0,
        unit="enum",
        access="rw",
        description=(
            "0 NORMAL, 1 TIER_0_PROBE_DIVERGENCE, 2 TIER_2_EMERGENCY_INTERLOCK, "
            "3 MAINTENANCE_OVERRIDE."
        ),
    ),
    RegisterSpec(
        address=40002,
        name="voting_mode_code",
        iec_address="%QW1",
        data_type="uint16",
        scale=1.0,
        unit="enum",
        access="rw",
        description="Encoded PLC voting mode emitted by evaluate_plc_interlock.",
    ),
    RegisterSpec(
        address=40003,
        name="suspect_probe_code",
        iec_address="%QW2",
        data_type="uint16",
        scale=1.0,
        unit="enum",
        access="rw",
        description="0 none, 1 probe_a, 2 probe_b, 3 both_probes, 4 unknown_drift.",
    ),
    RegisterSpec(
        address=40004,
        name="active_trip_bitmask",
        iec_address="%QW3",
        data_type="uint16",
        scale=1.0,
        unit="bitmask",
        access="rw",
        description="Bitmask of active hardwired and probe trips for SCADA logging.",
    ),
    RegisterSpec(
        address=40005,
        name="delay_ticks",
        iec_address="%QW4",
        data_type="uint16",
        scale=1.0,
        unit="ticks",
        access="rw",
        description="Decision latency in PLC scan ticks (0 for deterministic interlock).",
    ),
)


COILS: tuple[RegisterSpec, ...] = (
    RegisterSpec(
        address=1,
        name="emergency_interlock",
        iec_address="%QX0.0",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="rw",
        description="True when emergency interlock is active.",
    ),
    RegisterSpec(
        address=2,
        name="aeration_relay_energize",
        iec_address="%QX0.1",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="rw",
        description="Solenoid valve or emergency aeration contactor energize coil.",
    ),
    RegisterSpec(
        address=3,
        name="maintenance_ticket",
        iec_address="%QX0.2",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="rw",
        description="True when operator maintenance inspection ticket is raised.",
    ),
    RegisterSpec(
        address=4,
        name="ai_gated",
        iec_address="%QX0.3",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="ro",
        description="Always False for Layer 1 PLC interlock safety decisions.",
    ),
    RegisterSpec(
        address=5,
        name="flow_switch_ok",
        iec_address="%IX0.0",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="ro",
        description="Mirror of hardwired raceway flow switch contact.",
    ),
    RegisterSpec(
        address=6,
        name="aerator_power_ok",
        iec_address="%IX0.1",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="ro",
        description="Mirror of hardwired aerator auxiliary power contact.",
    ),
    RegisterSpec(
        address=7,
        name="maintenance_switch_on",
        iec_address="%IX0.2",
        data_type="bool",
        scale=1.0,
        unit="bool",
        access="ro",
        description="Mirror of local cabinet maintenance key switch.",
    ),
)


STATE_TO_CODE: dict[InterlockState, int] = {
    InterlockState.NORMAL: 0,
    InterlockState.TIER_0_PROBE_DIVERGENCE: 1,
    InterlockState.TIER_2_EMERGENCY_INTERLOCK: 2,
    InterlockState.MAINTENANCE_OVERRIDE: 3,
}

VOTING_MODE_TO_CODE: dict[str, int] = {
    "2oo2_healthy": 0,
    "2oo2_dual_drop": 1,
    "2oo2_divergence_isolated": 2,
    "2oo2_drift_warning": 3,
    "1oo2_borderline_critical": 4,
    "1oo2_degraded_safe": 5,
    "1oo2_surviving_probe_drop": 6,
    "0oo2_dual_probe_loss": 7,
    "hardwired_trip": 8,
    "maintenance_switch": 9,
    "2oo3_hybrid": 10,
    "1oo2_virtual_audit": 11,
}

SUSPECT_PROBE_TO_CODE: dict[str | None, int] = {
    None: 0,
    "probe_a": 1,
    "probe_b": 2,
    "both_probes": 3,
    "unknown_drift": 4,
}

TRIP_NAME_TO_BIT: dict[str, int] = {
    "flow_switch_open": 1 << 0,
    "aerator_power_loss": 1 << 1,
    "pump_current_drop": 1 << 2,
    "lox_pressure_drop": 1 << 3,
    "dual_probe_critical": 1 << 4,
    "borderline_critical_agreement": 1 << 5,
    "single_surviving_probe_critical": 1 << 6,
    "dual_probe_offline": 1 << 7,
    "hybrid_2oo3_median_critical": 1 << 8,
}


def _encode_centi(value: float | None) -> int:
    if value is None or not math.isfinite(value):
        return INVALID_INT16_SENTINEL
    scaled = int(round(value * SCALE_CENTI))
    if scaled <= INVALID_INT16_SENTINEL or scaled > 32767:
        return INVALID_INT16_SENTINEL
    return scaled


def _decode_centi(raw: int) -> float | None:
    if raw == INVALID_INT16_SENTINEL:
        return None
    return float(raw) / SCALE_CENTI


def scan_to_registers(scan: PlcTickInput) -> dict[str, dict[int, int] | dict[int, bool]]:
    """Encode a PlcTickInput into deterministic Modbus RTU input registers and coils."""
    status = 0
    if scan.probe_a_ok:
        status |= 1 << 0
    if scan.probe_b_ok:
        status |= 1 << 1
    if scan.flow_switch_ok:
        status |= 1 << 2
    if scan.aerator_power_ok:
        status |= 1 << 3
    if scan.maintenance_switch_on:
        status |= 1 << 4
    if scan.virtual_do_ok:
        status |= 1 << 5
    if scan.virtual_cusum_drift:
        status |= 1 << 6

    input_regs: dict[int, int] = {
        30001: _encode_centi(scan.do_probe_a_mg_l),
        30002: _encode_centi(scan.do_probe_b_mg_l),
        30003: _encode_centi(scan.pump_current_amps),
        30004: _encode_centi(scan.lox_pressure_bar),
        30005: _encode_centi(scan.virtual_do_mg_l),
        30006: status,
    }
    coils: dict[int, bool] = {
        5: bool(scan.flow_switch_ok),
        6: bool(scan.aerator_power_ok),
        7: bool(scan.maintenance_switch_on),
    }
    return {
        "input_registers": input_regs,
        "coils": coils,
    }


def registers_to_scan(registers: Mapping[str, Any]) -> PlcTickInput:
    """Decode Modbus RTU input registers (and optional coils) back to PlcTickInput."""
    in_regs: Mapping[int, int] = registers["input_registers"]
    coils: Mapping[int, bool] = registers.get("coils", {})
    status = int(in_regs[30006])

    flow_ok = bool(coils[5]) if 5 in coils else bool(status & (1 << 2))
    aerator_ok = bool(coils[6]) if 6 in coils else bool(status & (1 << 3))
    maint_on = bool(coils[7]) if 7 in coils else bool(status & (1 << 4))

    return PlcTickInput(
        do_probe_a_mg_l=_decode_centi(int(in_regs[30001])),
        do_probe_b_mg_l=_decode_centi(int(in_regs[30002])),
        probe_a_ok=bool(status & (1 << 0)),
        probe_b_ok=bool(status & (1 << 1)),
        pump_current_amps=_decode_centi(int(in_regs[30003])),
        flow_switch_ok=flow_ok,
        lox_pressure_bar=_decode_centi(int(in_regs[30004])),
        aerator_power_ok=aerator_ok,
        maintenance_switch_on=maint_on,
        virtual_do_mg_l=_decode_centi(int(in_regs[30005])),
        virtual_do_ok=bool(status & (1 << 5)),
        virtual_cusum_drift=bool(status & (1 << 6)),
    )


def decision_to_registers(
    decision: PlcInterlockDecision,
) -> dict[str, dict[int, int] | dict[int, bool]]:
    """Encode a PlcInterlockDecision into Modbus RTU holding registers and output coils."""
    trip_mask = 0
    for trip in decision.active_trips:
        trip_mask |= TRIP_NAME_TO_BIT.get(trip, 0)

    holding_regs: dict[int, int] = {
        40001: STATE_TO_CODE[decision.state],
        40002: VOTING_MODE_TO_CODE.get(decision.voting_mode, 255),
        40003: SUSPECT_PROBE_TO_CODE.get(decision.suspect_probe, 0),
        40004: trip_mask,
        40005: int(decision.delay_ticks),
    }
    coils: dict[int, bool] = {
        1: bool(decision.emergency_interlock),
        2: bool(decision.aeration_relay_energize),
        3: bool(decision.maintenance_ticket),
        4: bool(decision.ai_gated),
    }
    return {
        "holding_registers": holding_regs,
        "coils": coils,
    }


def export_register_map_dict() -> dict[str, Any]:
    """Export the full OpenPLC / Modbus RTU register map as a JSON serializable dict."""
    return {
        "standard": "IEC 61131-3 OpenPLC / Modbus RTU",
        "stdlib_only": True,
        "is_offline_hardware_emulation": True,
        "rs485_probe_profile": RS485_PROBE_PROFILE,
        "input_registers": [asdict(r) for r in INPUT_REGISTERS],
        "holding_registers": [asdict(r) for r in HOLDING_REGISTERS],
        "coils": [asdict(r) for r in COILS],
        "state_codes": {str(k): v for k, v in STATE_TO_CODE.items()},
        "voting_mode_codes": dict(VOTING_MODE_TO_CODE),
        "suspect_probe_codes": {
            ("none" if k is None else k): v for k, v in SUSPECT_PROBE_TO_CODE.items()
        },
        "trip_bits": dict(TRIP_NAME_TO_BIT),
    }
