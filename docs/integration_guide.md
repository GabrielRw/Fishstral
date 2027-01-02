# Fishstral PLC and Shadow Gateway Integration Guide

This guide describes how to deploy Fishstral in **Read Only Shadow Mode** beside existing aquaculture oxygen instrumentation, PLC cabinets, and emergency liquid oxygen (LOX) solenoids. During a 60 day shadow pilot, Fishstral never writes to any physical valve, relay, or alarm coil.

## Architecture: Physical Isolation in Read Only Shadow Mode

```mermaid
flowchart LR
    subgraph Field["Raceway Field Instrumentation"]
        PA["Optical DO Probe A (RS485 or 4 to 20 mA)"]
        PB["Optical DO Probe B (RS485 or 4 to 20 mA)"]
        HW["Hardwired Flow, Pump Current, LOX Pressure, Power"]
    end

    subgraph Existing["Existing Certified Farm Safety Loop"]
        OG["OxyGuard or Existing Farm PLC"]
        SOL["Emergency LOX Solenoid and Siren"]
        OG -->|"Hardwired control authority"| SOL
    end

    subgraph Shadow["Fishstral Read Only Shadow Node"]
        GW["shadow_gateway.py (read_only=True, stdlib only)"]
        VP["Physics Virtual Third Probe (2oo3 voting)"]
        LOG["NDJSON Audit Log (shadow_audit.jsonl)"]
        GW --> VP --> LOG
    end

    PA --> OG
    PB --> OG
    HW --> OG
    PA -.->|"Read only tap or mirror register"| GW
    PB -.->|"Read only tap or mirror register"| GW
    HW -.->|"Read only digital and analog mirror"| GW
    GW x--x|"BLOCKED: Zero coil writes allowed"| SOL
```

### Physical Isolation Rules

1. Keep existing OxyGuard controllers, certified PLCs, and emergency LOX solenoid relays wired exactly as commissioned today.
2. Mirror sensor values into the Fishstral shadow gateway over a read only Modbus TCP slave mirror, an optical RS485 splitter, or read only PLC holding registers.
3. Run the shadow gateway with `read_only=True` (enforced in code inside `src/edge/shadow_gateway.py`). Any attempt to write actuator coils (`1`, `2`, or `3`) raises `ReadOnlyWriteBlockedError` and logs a `blocked_write_violation` record.
4. For RS485 optical dissolved oxygen probes such as the Yosemitech Y504-A or generic Modbus RTU sensors (default `9600` baud, `8N1`, slave IDs `1` and `2`), let the edge PLC poll native IEEE 754 `float32` pairs and scale each reading into `int16` (`scale = 0.01`, invalid sentinel `-32768`) inside the `%IW` input registers below.

## Exact Modbus RTU / TCP Register Map

Matches `src/safety/modbus_map.py` (IEC 61131-3 OpenPLC / Siemens / Codesys compatible).

### Input Registers (Function Code 04, Read Only)

| Address | Name | IEC Address | Type | Scale | Unit | Access | Description |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30001 | `do_probe_a_mg_l` | `%IW0` | `int16` | `0.01` | `mg/L` | `ro` | Co located outlet optical probe A dissolved oxygen scaled by 100 (`-32768` invalid sentinel) |
| 30002 | `do_probe_b_mg_l` | `%IW1` | `int16` | `0.01` | `mg/L` | `ro` | Co located outlet optical probe B dissolved oxygen scaled by 100 (`-32768` invalid sentinel) |
| 30003 | `pump_current_amps` | `%IW2` | `int16` | `0.01` | `A` | `ro` | Hardwired pump motor current transducer reading scaled by 100 |
| 30004 | `lox_pressure_bar` | `%IW3` | `int16` | `0.01` | `bar` | `ro` | Hardwired liquid oxygen manifold pressure scaled by 100 |
| 30005 | `virtual_do_mg_l` | `%IW4` | `int16` | `0.01` | `mg/L` | `ro` | Physics mass balance EKF virtual third probe estimate scaled by 100 |
| 30006 | `scan_status_word` | `%IW5` | `uint16` | `1.0` | `bitmask` | `ro` | `bit0` `probe_a_ok`, `bit1` `probe_b_ok`, `bit2` `flow_switch_ok`, `bit3` `aerator_power_ok`, `bit4` `maintenance_switch_on`, `bit5` `virtual_do_ok`, `bit6` `virtual_cusum_drift` |

### Holding Registers (Shadow Output Recommendation, Function Code 03/06)

During shadow mode, these registers are recorded locally inside `shadow_audit.jsonl` and never written to the production PLC.

| Address | Name | IEC Address | Type | Scale | Unit | Access | Description |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40001 | `interlock_state_code` | `%QW0` | `uint16` | `1.0` | `enum` | `rw` | `0` `NORMAL`, `1` `TIER_0_PROBE_DIVERGENCE`, `2` `TIER_2_EMERGENCY_INTERLOCK`, `3` `MAINTENANCE_OVERRIDE` |
| 40002 | `voting_mode_code` | `%QW1` | `uint16` | `1.0` | `enum` | `rw` | Voting mode code emitted by `evaluate_plc_interlock` (see table below) |
| 40003 | `suspect_probe_code` | `%QW2` | `uint16` | `1.0` | `enum` | `rw` | `0` `none`, `1` `probe_a`, `2` `probe_b`, `3` `both_probes`, `4` `unknown_drift` |
| 40004 | `active_trip_bitmask` | `%QW3` | `uint16` | `1.0` | `bitmask` | `rw` | Active hardwired and probe trip flags for SCADA logging |
| 40005 | `delay_ticks` | `%QW4` | `uint16` | `1.0` | `ticks` | `rw` | Decision latency in PLC scan ticks (`0` for deterministic interlock) |

### Coils (Function Code 01/05)

| Address | Name | IEC Address | Type | Access | Description |
| --- | --- | --- | --- | --- | --- |
| 1 | `emergency_interlock` | `%QX0.0` | `bool` | `rw` | True when emergency interlock is active (blocked in shadow mode) |
| 2 | `aeration_relay_energize` | `%QX0.1` | `bool` | `rw` | Solenoid valve or emergency aeration contactor coil (blocked in shadow mode) |
| 3 | `maintenance_ticket` | `%QX0.2` | `bool` | `rw` | True when operator probe inspection ticket is raised (blocked in shadow mode) |
| 4 | `ai_gated` | `%QX0.3` | `bool` | `ro` | Always `False` for Layer 1 PLC interlock decisions |
| 5 | `flow_switch_ok` | `%IX0.0` | `bool` | `ro` | Mirror of hardwired raceway flow switch contact |
| 6 | `aerator_power_ok` | `%IX0.1` | `bool` | `ro` | Mirror of hardwired aerator auxiliary power contact |
| 7 | `maintenance_switch_on` | `%IX0.2` | `bool` | `ro` | Mirror of local cabinet maintenance key switch |

### Enum and Trip Bitmask Reference

* **Voting modes (`40002`):** `0` `2oo2_healthy`, `1` `2oo2_dual_drop`, `2` `2oo2_divergence_isolated`, `3` `2oo2_drift_warning`, `4` `1oo2_borderline_critical`, `5` `1oo2_degraded_safe`, `6` `1oo2_surviving_probe_drop`, `7` `0oo2_dual_probe_loss`, `8` `hardwired_trip`, `9` `maintenance_switch`, `10` `2oo3_hybrid`, `11` `1oo2_virtual_audit`.
* **Active trip bitmask (`40004`):** `bit0` `flow_switch_open`, `bit1` `aerator_power_loss`, `bit2` `pump_current_drop`, `bit3` `lox_pressure_drop`, `bit4` `dual_probe_critical`, `bit5` `borderline_critical_agreement`, `bit6` `single_surviving_probe_critical`, `bit7` `dual_probe_offline`, `bit8` `hybrid_2oo3_median_critical`.

## IEC 61131-3 Structured Text (ST) Reference Snippet

Copy this deterministic function block into OpenPLC, Siemens TIA Portal (SCL), or Codesys for bench testing. It mirrors the core Layer 1 hardwired override and `2oo3` median voting rules from `src/safety/plc_interlock.py` with zero AI dependencies.

```iecst
FUNCTION_BLOCK FB_FishstralShadowInterlock
VAR_INPUT
    iw_do_a_x100     : INT;    (* %IW0, 30001, -32768 = invalid *)
    iw_do_b_x100     : INT;    (* %IW1, 30002, -32768 = invalid *)
    iw_pump_a_x100   : INT;    (* %IW2, 30003 *)
    iw_lox_bar_x100  : INT;    (* %IW3, 30004 *)
    iw_do_virt_x100  : INT;    (* %IW4, 30005 *)
    iw_status_word   : UINT;   (* %IW5, 30006 *)
    crit_do_x100     : INT := 700;   (* 7.00 mg/L *)
    div_do_x100      : INT := 200;   (* 2.00 mg/L *)
    min_pump_x100    : INT := 200;   (* 2.00 A *)
    min_lox_x100     : INT := 150;   (* 1.50 bar *)
END_VAR
VAR_OUTPUT
    state_code       : UINT;   (* 0 NORMAL, 1 TIER_0, 2 TIER_2, 3 MAINT *)
    voting_code      : UINT;
    suspect_code     : UINT;   (* 0 none, 1 A, 2 B, 3 both, 4 unknown *)
    trip_mask        : UINT;
    emergency_alarm  : BOOL;
    maint_ticket     : BOOL;
END_VAR
VAR
    a_ok, b_ok, v_ok : BOOL;
    flow_ok, pwr_ok  : BOOL;
    maint_on         : BOOL;
    diff_ab, med_val : INT;
    d_av, d_bv       : INT;
END_VAR

trip_mask := 0;
suspect_code := 0;
emergency_alarm := FALSE;
maint_ticket := FALSE;

a_ok := ((iw_status_word AND 16#0001) <> 0) AND (iw_do_a_x100 > -32768);
b_ok := ((iw_status_word AND 16#0002) <> 0) AND (iw_do_b_x100 > -32768);
flow_ok := (iw_status_word AND 16#0004) <> 0;
pwr_ok := (iw_status_word AND 16#0008) <> 0;
maint_on := (iw_status_word AND 16#0010) <> 0;
v_ok := ((iw_status_word AND 16#0020) <> 0) AND (iw_do_virt_x100 > -32768);

(* 1. Highest priority: hardwired PLC trips override maintenance mode *)
IF NOT flow_ok THEN trip_mask := trip_mask OR 16#0001; END_IF;
IF NOT pwr_ok  THEN trip_mask := trip_mask OR 16#0002; END_IF;
IF (iw_pump_a_x100 > -32768) AND (iw_pump_a_x100 < min_pump_x100) THEN
    trip_mask := trip_mask OR 16#0004;
END_IF;
IF (iw_lox_bar_x100 > -32768) AND (iw_lox_bar_x100 < min_lox_x100) THEN
    trip_mask := trip_mask OR 16#0008;
END_IF;

IF trip_mask <> 0 THEN
    state_code := 2;
    voting_code := 8;
    emergency_alarm := TRUE;
    RETURN;
END_IF;

(* 2. Local cabinet maintenance key switch *)
IF maint_on THEN
    state_code := 3;
    voting_code := 9;
    maint_ticket := TRUE;
    RETURN;
END_IF;

(* 3. Dual healthy probes with optional 2oo3 virtual probe voting *)
IF a_ok AND b_ok THEN
    IF (iw_do_a_x100 < crit_do_x100) AND (iw_do_b_x100 < crit_do_x100) THEN
        state_code := 2;
        voting_code := 1;
        trip_mask := 16#0010;
        emergency_alarm := TRUE;
        RETURN;
    END_IF;

    diff_ab := ABS(iw_do_a_x100 - iw_do_b_x100);
    IF v_ok AND (diff_ab >= div_do_x100) THEN
        (* Compute median of A, B, and Virtual *)
        IF (iw_do_a_x100 <= iw_do_b_x100) THEN
            IF iw_do_virt_x100 < iw_do_a_x100 THEN med_val := iw_do_a_x100;
            ELSIF iw_do_virt_x100 > iw_do_b_x100 THEN med_val := iw_do_b_x100;
            ELSE med_val := iw_do_virt_x100; END_IF;
        ELSE
            IF iw_do_virt_x100 < iw_do_b_x100 THEN med_val := iw_do_b_x100;
            ELSIF iw_do_virt_x100 > iw_do_a_x100 THEN med_val := iw_do_a_x100;
            ELSE med_val := iw_do_virt_x100; END_IF;
        END_IF;

        d_av := ABS(iw_do_a_x100 - iw_do_virt_x100);
        d_bv := ABS(iw_do_b_x100 - iw_do_virt_x100);
        IF d_av >= d_bv THEN suspect_code := 1; ELSE suspect_code := 2; END_IF;
        voting_code := 10;
        maint_ticket := TRUE;

        IF med_val < crit_do_x100 THEN
            state_code := 2;
            trip_mask := 16#0100;
            emergency_alarm := TRUE;
        ELSE
            state_code := 1;
        END_IF;
        RETURN;
    END_IF;

    IF (iw_do_a_x100 < crit_do_x100) OR (iw_do_b_x100 < crit_do_x100) THEN
        IF diff_ab >= div_do_x100 THEN
            state_code := 1;
            voting_code := 2;
            maint_ticket := TRUE;
            IF iw_do_a_x100 < crit_do_x100 THEN suspect_code := 1; ELSE suspect_code := 2; END_IF;
        ELSE
            state_code := 2;
            voting_code := 4;
            trip_mask := 16#0020;
            emergency_alarm := TRUE;
        END_IF;
        RETURN;
    END_IF;

    IF diff_ab >= div_do_x100 THEN
        state_code := 1;
        voting_code := 3;
        suspect_code := 4;
        maint_ticket := TRUE;
    ELSE
        state_code := 0;
        voting_code := 0;
    END_IF;
    RETURN;
END_IF;

(* 4. Single surviving probe (1oo2 degraded safe) *)
IF a_ok OR b_ok THEN
    IF a_ok THEN suspect_code := 2; ELSE suspect_code := 1; END_IF;
    maint_ticket := TRUE;
    IF (a_ok AND (iw_do_a_x100 < crit_do_x100)) OR (b_ok AND (iw_do_b_x100 < crit_do_x100)) THEN
        state_code := 2;
        voting_code := 6;
        trip_mask := 16#0040;
        emergency_alarm := TRUE;
    ELSE
        state_code := 1;
        voting_code := 5;
    END_IF;
    RETURN;
END_IF;

(* 5. Dual probe loss (0oo2 blind fail safe) *)
state_code := 2;
voting_code := 7;
suspect_code := 3;
trip_mask := 16#0080;
emergency_alarm := TRUE;
maint_ticket := TRUE;
END_FUNCTION_BLOCK
```

## One Command Quickstart (Loopback Simulation)

Run the pure Python standard library shadow gateway locally with zero ML packages:

```bash
python3 -m src.edge.shadow_gateway --simulate --smoke-ticks 60 --output-dir shadow_logs
```

Or run via Docker Compose (writes `shadow_logs/shadow_audit.jsonl` on the host):

```bash
docker compose up --build
```

Expected output summary includes `read_only: true`, `stdlib_only: true`, `ticks_processed: 60`, `blocked_write_attempts: 0`, non zero `drift_detection_ticks` (`2oo3_hybrid`), and non zero `emergency_interlock_ticks` (`hardwired_trip`).

## Safety and Liability Notice

Fishstral is open source research and shadow auditing software distributed under the Apache License 2.0. It is **not** a certified safety instrumented system (SIS) and has **not** been certified for autonomous closed loop life support control on commercial farms. Always maintain independent certified dissolved oxygen alarms, hardwired flow and power interlocks, emergency LOX solenoids, and manual operator escalation procedures. All financial and oxygen savings figures in Fishstral documentation are simulation estimates to verify on site during a 60 day read only shadow pilot.
