"""Repository governance, registry integrity, template syntax, and file size tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_experiments import validate_registry

MAX_TRACKED_FILE_BYTES = 50 * 1024 * 1024

REQUIRED_FILES = (
    "LICENSE",
    "Dockerfile",
    "docker-compose.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/pages.yml",
    ".github/workflows/release.yml",
    ".github/ruleset-main.json",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/ISSUE_TEMPLATE/technical_decision.yml",
    ".github/ISSUE_TEMPLATE/pilot_inquiry.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "docs/integration_guide.md",
    "docs/partner_brief_en.md",
    "docs/partner_brief_fr.md",
    "docs/decisions/README.md",
    "docs/decisions/0001-dual-track-pivot.md",
    "docs/decisions/0002-timestral-ops-evaluation.md",
    "experiments/README.md",
    "experiments/registry.yaml",
    "scripts/validate_experiments.py",
    "scripts/install_git_hooks.sh",
    "scripts/setup_github_repo.sh",
)


def test_experiment_registry_is_valid_and_complete() -> None:
    errors = validate_registry(ROOT / "experiments" / "registry.yaml", ROOT)
    assert errors == [], f"Registry validation errors: {errors}"

    data = yaml.safe_load((ROOT / "experiments" / "registry.yaml").read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in data["experiments"]]
    assert ids == [f"EXP-{i:03d}" for i in range(1, 19)]


def test_required_governance_files_exist() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).is_file()]
    assert missing == [], f"Missing governance files: {missing}"


def test_github_yaml_and_json_syntax() -> None:
    yaml_paths = sorted((ROOT / ".github").rglob("*.yml")) + sorted(
        (ROOT / ".github").rglob("*.yaml")
    )
    assert yaml_paths, "Expected YAML files under .github/"
    for path in yaml_paths:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"Expected dict root in {path}"

    json_paths = sorted((ROOT / ".github").rglob("*.json"))
    assert json_paths, "Expected JSON files under .github/"
    for path in json_paths:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"Expected dict root in {path}"


def test_no_tracked_git_file_exceeds_50_mb() -> None:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    oversized: list[tuple[str, int]] = []
    for raw_name in proc.stdout.split(b"\0"):
        if not raw_name:
            continue
        rel = raw_name.decode("utf-8")
        path = ROOT / rel
        if path.is_file():
            size = path.stat().st_size
            if size > MAX_TRACKED_FILE_BYTES:
                oversized.append((rel, size))
    assert oversized == [], f"Tracked files exceeding 50 MB: {oversized}"
