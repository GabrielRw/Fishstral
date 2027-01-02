"""Tests for the pure stdlib read only shadow gateway and container manifests."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.edge.shadow_gateway import (
    ReadOnlyWriteBlockedError,
    ShadowGatewayConfig,
    ShadowGatewayRunner,
)

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = frozenset({"torch", "numpy", "pandas", "scipy", "sklearn", "xgboost", "cv2"})


def test_shadow_gateway_uses_only_stdlib_and_safety_modules() -> None:
    source = (ROOT / "src" / "edge" / "shadow_gateway.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(FORBIDDEN_IMPORTS)


def test_shadow_gateway_enforces_read_only_and_logs_blocked_writes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="read_only=True"):
        ShadowGatewayConfig(output_dir=tmp_path, read_only=False)

    cfg = ShadowGatewayConfig(output_dir=tmp_path, read_only=True, smoke_ticks=12)
    runner = ShadowGatewayRunner(cfg)

    with pytest.raises(ReadOnlyWriteBlockedError):
        runner.attempt_coil_write(coil_address=2, value=True, tick=3)

    assert runner.blocked_write_attempts == 1
    audit_lines = (tmp_path / "shadow_audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(audit_lines) == 1
    entry = json.loads(audit_lines[0])
    assert entry["event"] == "blocked_write_violation"
    assert entry["action"] == "blocked"
    assert entry["coil_address"] == 2
    assert entry["is_actuator_coil"] is True


def test_shadow_gateway_cli_smoke_60_ticks_detects_drift_and_flow_trip(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.edge.shadow_gateway",
            "--simulate",
            "--smoke-ticks",
            "60",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["read_only"] is True
    assert summary["stdlib_only"] is True
    assert summary["ticks_processed"] == 60
    assert summary["blocked_write_attempts"] == 0
    assert summary["drift_detection_ticks"] > 0
    assert summary["emergency_interlock_ticks"] > 0
    assert summary["voting_mode_counts"].get("2oo3_hybrid", 0) > 0
    assert summary["voting_mode_counts"].get("hardwired_trip", 0) > 0

    audit_path = tmp_path / "shadow_audit.jsonl"
    assert audit_path.is_file()
    rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 60
    assert all(row["event"] == "shadow_tick" for row in rows)
    assert all(row["read_only"] is True for row in rows)
    assert all(row["shadow_recommendation"]["ai_gated"] is False for row in rows)

    drift_rows = [
        r
        for r in rows
        if r["shadow_recommendation"]["state"] == "TIER_0_PROBE_DIVERGENCE"
        and r["shadow_recommendation"]["voting_mode"] == "2oo3_hybrid"
    ]
    trip_rows = [
        r
        for r in rows
        if r["shadow_recommendation"]["state"] == "TIER_2_EMERGENCY_INTERLOCK"
        and "flow_switch_open" in r["shadow_recommendation"]["active_trips"]
    ]
    assert len(drift_rows) > 0
    assert drift_rows[0]["shadow_recommendation"]["suspect_probe"] == "probe_a"
    assert len(trip_rows) > 0
    assert trip_rows[0]["shadow_recommendation"]["delay_ticks"] == 0


def test_docker_manifests_present_and_configured() -> None:
    dockerfile = ROOT / "Dockerfile"
    compose = ROOT / "docker-compose.yml"
    assert dockerfile.is_file()
    assert compose.is_file()

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "python:3.12-slim" in df_text
    assert "src.edge.shadow_gateway" in df_text
    assert "--simulate" in df_text

    compose_text = compose.read_text(encoding="utf-8")
    assert "./shadow_logs:/data/logs" in compose_text
    assert "src.edge.shadow_gateway" in compose_text
