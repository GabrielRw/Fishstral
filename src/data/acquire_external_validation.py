"""Acquire and SHA256 audit free public external aquaculture datasets for EXP-018.

Downloads open access records from official Zenodo and Mendeley Data REST APIs
into gitignored data/raw/external/ and writes data/external_manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_RAW_ROOT = REPO_ROOT / "data" / "raw" / "external"
MANIFEST_PATH = REPO_ROOT / "data" / "external_manifest.csv"

MANIFEST_COLUMNS = (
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

USER_AGENT = "Fishstral-Research/0.5 (academic external validation)"


@dataclass(frozen=True)
class ZenodoTarget:
    """Specification for a public Zenodo record."""

    slug: str
    record_id: str
    source_name: str
    notes: str
    include_suffixes: tuple[str, ...] = (".csv", ".txt", ".xlsx", ".tsv", ".json")


@dataclass(frozen=True)
class MendeleyTarget:
    """Specification for a public Mendeley Data record."""

    slug: str
    dataset_id: str
    source_name: str
    notes: str
    include_suffixes: tuple[str, ...] = (".xlsx", ".csv", ".txt", ".tsv")


ZENODO_TARGETS: tuple[ZenodoTarget, ...] = (
    ZenodoTarget(
        slug="zenodo_19210095_fishpond",
        record_id="19210095",
        source_name="Freshwater fishpond multisensor water quality dataset",
        notes="Zenodo 19210095: 2153 sample 7 sensor pond water quality CSV and readme",
    ),
    ZenodoTarget(
        slug="zenodo_17278396_cure4aqua",
        record_id="17278396",
        source_name="Cure4Aqua WP6 water quality parameters dataset",
        notes="Zenodo 17278396: flow through and RAS tank environmental parameters XLSX",
    ),
)

MENDELEY_TARGETS: tuple[MendeleyTarget, ...] = (
    MendeleyTarget(
        slug="mendeley_b9v6tsg3fh_salmon_do",
        dataset_id="b9v6tsg3fh",
        source_name="Atlantic salmon performance at different dissolved oxygen levels",
        notes="Mendeley b9v6tsg3fh: Trial A and Trial B spreadsheets (50, 60, 95 pct DO)",
        include_suffixes=(".xlsx",),
    ),
    MendeleyTarget(
        slug="mendeley_8s73jfvgr5_monteria_v3",
        dataset_id="8s73jfvgr5",
        source_name="Monteria Colombia tilapia IoT monitoring dataset v3",
        notes="Mendeley 8s73jfvgr5: 6 month pond monitoring workbook audited for provenance",
        include_suffixes=(".xlsx", ".csv"),
    ),
    MendeleyTarget(
        slug="mendeley_3g2b4sh65m_monteria_v1",
        dataset_id="3g2b4sh65m",
        source_name="Monteria Colombia tilapia IoT monitoring dataset v1",
        notes="Mendeley 3g2b4sh65m: companion Monteria pond workbook audited for duplication",
        include_suffixes=(".xlsx", ".csv"),
    ),
)


def compute_hashes(path: Path) -> tuple[str, str]:
    """Return hexadecimal (md5, sha256) digests for a local file."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def download_stream(client: httpx.Client, url: str, dest: Path) -> None:
    """Atomically download a URL to dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in response.iter_bytes(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(dest)


def _normalize_license(raw: Any) -> str:
    if isinstance(raw, dict):
        return str(raw.get("short_name") or raw.get("id") or raw.get("full_name") or "unknown")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "unknown"


def _file_kind(file_name: str) -> str:
    low = file_name.lower()
    if low.endswith(".txt") or low.endswith(".md") or "read me" in low or "readme" in low:
        return "documentation"
    return "data"


def _rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def acquire_zenodo_target(
    client: httpx.Client,
    target: ZenodoTarget,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch metadata and matching files from a public Zenodo record."""
    api_url = f"https://zenodo.org/api/records/{target.record_id}"
    raw_dir = EXTERNAL_RAW_ROOT / target.slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    meta_path = raw_dir / f"zenodo_{target.record_id}_metadata.json"
    if force or not meta_path.is_file():
        resp = client.get(api_url)
        resp.raise_for_status()
        meta = resp.json()
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    metadata_block = meta.get("metadata", {}) or {}
    doi = str(meta.get("doi") or metadata_block.get("doi") or "")
    version = str(metadata_block.get("version") or meta.get("revision") or "v1")
    license_id = _normalize_license(metadata_block.get("license"))
    access_right = str(metadata_block.get("access_right") or "open")
    restrictions = f"open access, {license_id}, attribution required"
    if access_right != "open":
        restrictions = f"access_right={access_right}, {license_id}"

    rows: list[dict[str, Any]] = []
    retrieved = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    for fobj in meta.get("files", []) or []:
        fname = str(fobj.get("key") or "")
        if not fname or not fname.lower().endswith(target.include_suffixes):
            continue
        safe_name = Path(fname).name
        dest = raw_dir / safe_name
        download_url = str((fobj.get("links") or {}).get("self") or "")
        expected_checksum = str(fobj.get("checksum") or "")
        expected_md5 = (
            expected_checksum.split(":", 1)[1].lower()
            if expected_checksum.lower().startswith("md5:")
            else ""
        )
        expected_size = int(fobj.get("size") or 0)

        need_download = force or not dest.is_file()
        if not need_download and expected_size and dest.stat().st_size != expected_size:
            need_download = True
        if need_download:
            download_stream(client, download_url, dest)

        md5_hex, sha256_hex = compute_hashes(dest)
        size_bytes = dest.stat().st_size
        if expected_md5 and md5_hex != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {safe_name}: expected {expected_md5}, got {md5_hex}"
            )
        if expected_size and size_bytes != expected_size:
            raise ValueError(
                f"Size mismatch for {safe_name}: expected {expected_size}, got {size_bytes}"
            )

        rows.append(
            {
                "file_name": safe_name,
                "local_path": _rel_posix(dest),
                "source_name": target.source_name,
                "source_url": download_url,
                "doi": doi,
                "version": version,
                "retrieved_utc": retrieved,
                "license": license_id.lower().replace(" ", "-"),
                "size_bytes": size_bytes,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": _file_kind(safe_name),
                "restrictions": restrictions,
                "notes": target.notes,
            }
        )
    return rows


def acquire_mendeley_target(
    client: httpx.Client,
    target: MendeleyTarget,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch metadata and matching files from a public Mendeley Data record."""
    api_url = f"https://data.mendeley.com/public-api/datasets/{target.dataset_id}"
    raw_dir = EXTERNAL_RAW_ROOT / target.slug
    raw_dir.mkdir(parents=True, exist_ok=True)

    meta_path = raw_dir / f"mendeley_{target.dataset_id}_metadata.json"
    if force or not meta_path.is_file():
        resp = client.get(api_url)
        resp.raise_for_status()
        meta = resp.json()
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    doi_obj = meta.get("doi") or {}
    doi = str(doi_obj.get("id") if isinstance(doi_obj, dict) else doi_obj)
    version = f"v{meta.get('version', 1)}"
    license_id = _normalize_license(meta.get("data_licence"))
    restrictions = f"open access, {license_id}, attribution required"

    rows: list[dict[str, Any]] = []
    retrieved = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    for fobj in meta.get("files", []) or []:
        fname = str(fobj.get("filename") or "")
        if not fname or not fname.lower().endswith(target.include_suffixes):
            continue
        safe_name = Path(fname).name
        dest = raw_dir / safe_name
        cd = fobj.get("content_details") or {}
        download_url = str(cd.get("download_url") or "")
        expected_sha256 = str(cd.get("sha256_hash") or "").lower()
        expected_size = int(cd.get("size") or 0)

        need_download = force or not dest.is_file()
        if not need_download and expected_size and dest.stat().st_size != expected_size:
            need_download = True
        if need_download:
            download_stream(client, download_url, dest)

        md5_hex, sha256_hex = compute_hashes(dest)
        size_bytes = dest.stat().st_size
        if expected_sha256 and sha256_hex != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {safe_name}: expected {expected_sha256}, got {sha256_hex}"
            )
        if expected_size and size_bytes != expected_size:
            raise ValueError(
                f"Size mismatch for {safe_name}: expected {expected_size}, got {size_bytes}"
            )

        rows.append(
            {
                "file_name": safe_name,
                "local_path": _rel_posix(dest),
                "source_name": target.source_name,
                "source_url": download_url,
                "doi": doi,
                "version": version,
                "retrieved_utc": retrieved,
                "license": license_id.lower().replace(" ", "-"),
                "size_bytes": size_bytes,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": _file_kind(safe_name),
                "restrictions": restrictions,
                "notes": target.notes,
            }
        )
    return rows


def write_manifest(rows: list[dict[str, Any]], path: Path = MANIFEST_PATH) -> None:
    """Write deterministic CSV manifest sorted by local_path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (str(r["doi"]), str(r["local_path"])))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in ordered:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})


def main() -> None:
    """Run external dataset acquisition and write data/external_manifest.csv."""
    parser = argparse.ArgumentParser(
        description="Acquire free public external aquaculture datasets for EXP-018."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload metadata and raw files even if present locally.",
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        for ztarget in ZENODO_TARGETS:
            print(f"[acquire] Zenodo {ztarget.record_id} ({ztarget.slug})")
            zrows = acquire_zenodo_target(client, ztarget, force=args.force)
            print(f"[acquire]   verified {len(zrows)} file(s)")
            rows.extend(zrows)

        for mtarget in MENDELEY_TARGETS:
            print(f"[acquire] Mendeley {mtarget.dataset_id} ({mtarget.slug})")
            mrows = acquire_mendeley_target(client, mtarget, force=args.force)
            print(f"[acquire]   verified {len(mrows)} file(s)")
            rows.extend(mrows)

    write_manifest(rows, MANIFEST_PATH)
    total_bytes = sum(int(r["size_bytes"]) for r in rows)
    print(f"[acquire] Wrote {MANIFEST_PATH} with {len(rows)} files ({total_bytes:,} bytes)")


if __name__ == "__main__":
    main()
