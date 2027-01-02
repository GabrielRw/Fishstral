#!/usr/bin/env python3
"""Validate experiments/registry.yaml schema completeness and artifact paths."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "experiments" / "registry.yaml"

REQUIRED_ENTRY_KEYS = (
    "id",
    "title",
    "track",
    "status",
    "model_versions",
    "dataset",
    "seed",
    "key_metrics",
    "verdict",
    "reproduction_command",
    "artifacts",
)
REQUIRED_DATASET_KEYS = ("name", "source", "split", "caveats")
ALLOWED_TRACKS = {"track1", "track2", "cross_cutting"}
ALLOWED_STATUSES = {
    "verified",
    "offline_replay",
    "offline_retrospective",
    "offline_fault_injection",
    "offline_hardware_emulation",
    "offline_control_simulation",
    "superseded",
}
ID_PATTERN = re.compile(r"^EXP-\d{3}$")


def validate_registry(
    registry_path: Path = DEFAULT_REGISTRY,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Return a list of validation errors for the experiment registry."""
    errors: list[str] = []
    if not registry_path.is_file():
        return [f"Missing registry file: {registry_path}"]

    try:
        raw: Any = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [f"Invalid YAML in {registry_path}: {exc}"]

    if not isinstance(raw, dict):
        return [f"Registry root must be a mapping in {registry_path}"]

    if "schema_version" not in raw:
        errors.append("Missing top level key: schema_version")

    entries = raw.get("experiments")
    if not isinstance(entries, list) or not entries:
        errors.append("Top level 'experiments' must be a non empty list")
        return errors

    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries):
        prefix = f"experiments[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: entry must be a mapping")
            continue

        exp_id = entry.get("id")
        if not isinstance(exp_id, str) or not ID_PATTERN.match(exp_id):
            errors.append(f"{prefix}: id must match EXP-NNN, got {exp_id!r}")
        elif exp_id in seen_ids:
            errors.append(f"{prefix}: duplicate experiment id {exp_id}")
        else:
            seen_ids.add(exp_id)
            prefix = exp_id

        for key in REQUIRED_ENTRY_KEYS:
            if key not in entry:
                errors.append(f"{prefix}: missing required key '{key}'")

        track = entry.get("track")
        if track not in ALLOWED_TRACKS:
            errors.append(
                f"{prefix}: invalid track {track!r}; expected one of {sorted(ALLOWED_TRACKS)}"
            )

        status = entry.get("status")
        if status not in ALLOWED_STATUSES:
            errors.append(
                f"{prefix}: invalid status {status!r}; expected one of {sorted(ALLOWED_STATUSES)}"
            )

        for str_key in ("title", "verdict", "reproduction_command"):
            val = entry.get(str_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: '{str_key}' must be a non empty string")

        if not isinstance(entry.get("model_versions"), (dict, list)) or not entry.get(
            "model_versions"
        ):
            errors.append(f"{prefix}: 'model_versions' must be a non empty mapping or list")

        if not isinstance(entry.get("key_metrics"), dict) or not entry.get("key_metrics"):
            errors.append(f"{prefix}: 'key_metrics' must be a non empty mapping")

        if not isinstance(entry.get("seed"), int) or isinstance(entry.get("seed"), bool):
            errors.append(f"{prefix}: 'seed' must be an integer")

        dataset = entry.get("dataset")
        if not isinstance(dataset, dict):
            errors.append(f"{prefix}: 'dataset' must be a mapping")
        else:
            for dkey in REQUIRED_DATASET_KEYS:
                dval = dataset.get(dkey)
                if dkey == "caveats":
                    if (
                        not isinstance(dval, list)
                        or not dval
                        or not all(isinstance(item, str) and item.strip() for item in dval)
                    ):
                        errors.append(
                            f"{prefix}: dataset.caveats must be a non empty list of strings"
                        )
                elif not isinstance(dval, str) or not dval.strip():
                    errors.append(f"{prefix}: dataset.{dkey} must be a non empty string")

        artifacts = entry.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            errors.append(f"{prefix}: 'artifacts' must be a non empty list")
        else:
            for rel_path in artifacts:
                if not isinstance(rel_path, str) or not rel_path.strip():
                    errors.append(f"{prefix}: invalid artifact path {rel_path!r}")
                    continue
                target = repo_root / rel_path
                if not target.exists():
                    errors.append(f"{prefix}: missing artifact on disk: {rel_path}")

    return errors


def main() -> int:
    errors = validate_registry()
    if errors:
        print("Experiment registry validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    data = yaml.safe_load(DEFAULT_REGISTRY.read_text(encoding="utf-8"))
    count = len(data["experiments"])
    total_artifacts = sum(len(item["artifacts"]) for item in data["experiments"])
    print(
        f"Experiment registry valid: {count} experiments verified, "
        f"{total_artifacts} artifact references exist on disk."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
