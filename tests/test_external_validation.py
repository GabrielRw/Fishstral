"""Cold CI tests for EXP-018 external validation artifacts without reading data/raw/."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "external_manifest.csv"
PARQUET_PATH = REPO_ROOT / "data" / "external_validation.parquet"
SUMMARY_PATH = REPO_ROOT / "results" / "external_validation_summary.json"
FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "external_validation.png"
REPORT_PATH = REPO_ROOT / "reports" / "external_validation.md"

EXPECTED_MANIFEST_COLS = (
    "file_name",
    "local_path",
    "source_name",
    "source_url",
    "doi",
    "version",
    "retrieved_utc",
    "license",
    "size_bytes",
    "md5",
    "sha256",
    "kind",
    "restrictions",
    "notes",
)


def test_external_manifest_schema_and_hashes() -> None:
    assert MANIFEST_PATH.is_file()
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == EXPECTED_MANIFEST_COLS
        rows = list(reader)
    assert len(rows) >= 5
    for row in rows:
        assert row["local_path"].startswith("data/raw/external/")
        assert len(row["sha256"]) == 64
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        assert len(row["md5"]) == 32
        assert int(row["size_bytes"]) > 0
        assert row["doi"]
        assert "cc-by" in row["license"].lower()


def test_external_validation_parquet_bounds_and_no_synthetic_rows() -> None:
    assert PARQUET_PATH.is_file()
    size_bytes = PARQUET_PATH.stat().st_size
    assert 0 < size_bytes < 5 * 1024 * 1024

    df = pd.read_parquet(PARQUET_PATH)
    assert len(df) > 10_000
    assert "is_synthetic" in df.columns
    assert not bool(df["is_synthetic"].any())
    datasets = set(df["dataset_id"].unique())
    assert "mendeley_b9v6tsg3fh_salmon_do" in datasets
    assert "zenodo_17278396_cure4aqua" in datasets
    assert "zenodo_19210095_fishpond" not in datasets
    assert "mendeley_8s73jfvgr5_monteria_v3" not in datasets
    assert "mendeley_3g2b4sh65m_monteria_v1" not in datasets

    # Zero encoded Cure4Aqua outages must be masked to NaN in do_pct.
    outages = df[df["is_zero_outage"]]
    assert len(outages) > 0
    assert outages["do_pct"].isna().all()


def test_external_validation_summary_structure_and_honesty() -> None:
    assert SUMMARY_PATH.is_file()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["experiment_id"] == "EXP-018"
    assert summary["parquet_synthetic_rows"] == 0
    assert summary["parquet_real_rows"] > 10_000
    assert summary["bootstrap_seed"] == 42
    assert summary["model_provenance"]["local_files_only"] is True
    assert len(summary["honest_caveats"]) >= 3

    audited = summary["datasets_audited"]
    assert audited["zenodo_19210095_fishpond"]["included_in_real_parquet"] is False
    assert (
        audited["zenodo_19210095_fishpond"]["circularity_proof"]["turbidity_only_rule_accuracy"]
        == 1.0
    )
    assert audited["mendeley_8s73jfvgr5_monteria_v3"]["included_in_real_parquet"] is False
    assert audited["mendeley_3g2b4sh65m_monteria_v1"]["included_in_real_parquet"] is False

    suites = summary["causal_forecast_suites"]
    for suite_key in (
        "salmon_trial_a_hourly",
        "salmon_trial_b_hourly",
        "cure4aqua_wp6_daily",
    ):
        assert suite_key in suites
        horizons = suites[suite_key]["metrics_by_horizon"]
        assert len(horizons) >= 3
        for models in horizons.values():
            assert "P" in models
            assert "OLS" in models
            assert "T0_5M" in models
            for rec in models.values():
                assert rec["n_origins"] > 0
                assert rec["mae"] >= 0.0
                assert rec["rmse"] >= rec["mae"]
                assert rec["mae_ci95_low"] <= rec["mae"] <= rec["mae_ci95_high"]

    feed = summary["salmon_do_vs_feed_intake"]["pooled_fixed_effect_ols"]
    assert feed["n_tank_trials"] == 18
    assert feed["slope_pct_bw_day_per_mg_l_do"] > 0.0
    assert 0.0 < feed["p_value"] < 0.05


def test_external_validation_figure_and_report_exist() -> None:
    assert FIGURE_PATH.is_file()
    assert FIGURE_PATH.stat().st_size > 20_000
    assert REPORT_PATH.is_file()
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "## Plain language summary" in text
    assert "\u2014" not in text
    assert "\u2013" not in text
