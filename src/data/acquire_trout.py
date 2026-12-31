"""Acquire and inventory the Preore (Zenodo 5907365) and Royer and Pastres (Zenodo 7309038) trout datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import stat
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "trout_manifest.csv"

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


@dataclass(frozen=True)
class ZenodoDatasetSpec:
    slug: str
    record_id: str
    archive_filename: str
    archive_url: str
    source_label: str
    expected_size_bytes: int
    expected_md5: str
    default_doi: str
    default_license: str = "cc-by-4.0"

    @property
    def raw_dir(self) -> Path:
        return REPO_ROOT / "data" / "raw" / self.slug

    @property
    def extracted_dir(self) -> Path:
        return self.raw_dir / "extracted"

    @property
    def archive_path(self) -> Path:
        return self.raw_dir / self.archive_filename

    @property
    def metadata_path(self) -> Path:
        return self.raw_dir / f"zenodo_{self.record_id}_metadata.json"

    @property
    def api_url(self) -> str:
        return f"https://zenodo.org/api/records/{self.record_id}"


DATASETS: tuple[ZenodoDatasetSpec, ...] = (
    ZenodoDatasetSpec(
        slug="preore",
        record_id="5907365",
        archive_filename="preore_open_data_archive.zip",
        archive_url="https://zenodo.org/records/5907365/files/preore_open_data_archive.zip?download=1",
        source_label="Preore land based trout farm EU GAIN archive",
        expected_size_bytes=3_896_007,
        expected_md5="d8e2c504ae83996ca82711b9b272e85c",
        default_doi="10.5281/zenodo.5907365",
    ),
    ZenodoDatasetSpec(
        slug="royer",
        record_id="7309038",
        archive_filename="royer_pastres.zip",
        archive_url=(
            "https://zenodo.org/records/7309038/files/"
            "ROYER%20%26%20Pastres,%20Kalman%20Filter%20applied%20to%20Land-based%20Aquaculture.zip?download=1"
        ),
        source_label="Royer and Pastres land based trout raceway archive",
        expected_size_bytes=12_164,
        expected_md5="f7571e6edc47bb8421205ce2161b0f20",
        default_doi="10.5281/zenodo.7309038",
    ),
)


def compute_hashes(path: Path) -> tuple[str, str]:
    """Return (md5_hex, sha256_hex) for a file on disk."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def fetch_zenodo_metadata(client: httpx.Client, url: str) -> dict[str, Any]:
    """Fetch record metadata JSON from Zenodo API."""
    response = client.get(url)
    response.raise_for_status()
    return response.json()


def download_file(client: httpx.Client, url: str, dest: Path) -> None:
    """Stream download a file to dest atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
    tmp_path.replace(dest)


def _is_safe_zip_member(info: zipfile.ZipInfo, target_root: Path) -> Path:
    """Validate that a zip member cannot escape target_root or create symlinks."""
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"Refusing to extract symlink from archive: {info.filename}")
    member_path = PurePosixPath(info.filename)
    if member_path.is_absolute() or ".." in member_path.parts:
        raise ValueError(f"Unsafe path in archive: {info.filename}")
    resolved_root = target_root.resolve()
    resolved_target = (resolved_root / Path(*member_path.parts)).resolve()
    if resolved_root not in resolved_target.parents and resolved_target != resolved_root:
        raise ValueError(f"Zip member escapes target directory: {info.filename}")
    return resolved_target


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    """Safely extract all regular files from zip_path into target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_files: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            dest = _is_safe_zip_member(info, target_dir)
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted_files.append(dest)
    return extracted_files


def classify_kind(path: Path) -> str:
    """Classify an archive or extracted file by extension and role."""
    suffix = path.suffix.lower()
    name = path.name.lower()
    if suffix == ".zip":
        return "archive"
    if suffix in {
        ".csv",
        ".tsv",
        ".parquet",
        ".feather",
        ".hdf5",
        ".h5",
        ".mat",
        ".nc",
        ".xlsx",
        ".xls",
        ".ods",
        ".json",
        ".arrow",
        ".rds",
        ".rdata",
    }:
        return "data"
    if suffix in {".jl", ".py", ".r", ".sh", ".ipynb", ".m"}:
        return "code"
    if suffix in {".md", ".txt", ".rst", ".pdf", ".docx", ".doc"} or name in {
        "license",
        "citation",
        "readme",
    }:
        return "documentation"
    if suffix in {".toml", ".yml", ".yaml", ".ini", ".cfg", ".xml"}:
        return "config"
    if suffix in {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}:
        return "image"
    return "other"


def extract_metadata_summary(meta: dict[str, Any], spec: ZenodoDatasetSpec) -> dict[str, str]:
    """Extract normalized license, version, DOI, and restrictions strings."""
    md = meta.get("metadata", {})
    doi = str(meta.get("doi") or md.get("doi") or spec.default_doi)
    version = str(md.get("version") or "1.0")
    lic_obj = md.get("license")
    if isinstance(lic_obj, dict):
        lic_id = str(lic_obj.get("id") or spec.default_license)
    elif isinstance(lic_obj, str) and lic_obj:
        lic_id = lic_obj
    else:
        lic_id = spec.default_license
    access_right = str(md.get("access_right") or "open")
    embargo = md.get("embargo_date")
    restrictions = (
        f"open access, {lic_id} license, attribution required"
        if access_right == "open" and not embargo
        else f"access_right={access_right}, embargo_date={embargo}"
    )
    return {
        "doi": doi,
        "version": version,
        "license": lic_id,
        "restrictions": restrictions,
    }


def acquire_one(client: httpx.Client, spec: ZenodoDatasetSpec) -> list[dict[str, str]]:
    """Download, verify, extract, and inventory a single Zenodo dataset archive."""
    spec.raw_dir.mkdir(parents=True, exist_ok=True)
    meta = fetch_zenodo_metadata(client, spec.api_url)
    spec.metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Zenodo metadata to {spec.metadata_path.relative_to(REPO_ROOT)}")

    files_meta = meta.get("files", [])
    print(f"Zenodo record {spec.record_id} lists {len(files_meta)} file(s):")
    for item in files_meta:
        print(
            f"  key={item.get('key')} size={item.get('size')} checksum={item.get('checksum')}"
        )

    need_download = True
    retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if spec.archive_path.exists():
        cur_md5, _ = compute_hashes(spec.archive_path)
        cur_size = spec.archive_path.stat().st_size
        if cur_md5 == spec.expected_md5 and cur_size == spec.expected_size_bytes:
            print(f"Archive already present with verified size {cur_size} and MD5 {cur_md5}.")
            need_download = False

    if need_download:
        print(f"Downloading {spec.archive_url} -> {spec.archive_path.relative_to(REPO_ROOT)}")
        download_file(client, spec.archive_url, spec.archive_path)
        retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    actual_size = spec.archive_path.stat().st_size
    md5_hex, sha256_hex = compute_hashes(spec.archive_path)
    print(f"Archive size:   {actual_size} bytes (expected {spec.expected_size_bytes})")
    print(f"Archive MD5:    {md5_hex} (expected {spec.expected_md5})")
    print(f"Archive SHA256: {sha256_hex}")

    if actual_size != spec.expected_size_bytes:
        raise RuntimeError(
            f"Size mismatch for {spec.slug}: expected {spec.expected_size_bytes}, got {actual_size}"
        )
    if md5_hex != spec.expected_md5:
        raise RuntimeError(
            f"MD5 mismatch for {spec.slug}: expected {spec.expected_md5}, got {md5_hex}"
        )

    print(f"Extracting safely into {spec.extracted_dir.relative_to(REPO_ROOT)} ...")
    extracted = safe_extract_zip(spec.archive_path, spec.extracted_dir)
    print(f"Extracted {len(extracted)} file(s) for {spec.slug}.")

    meta_summary = extract_metadata_summary(meta, spec)
    rows: list[dict[str, str]] = [
        {
            "file_name": spec.archive_path.name,
            "local_path": str(spec.archive_path.relative_to(REPO_ROOT)),
            "source_name": spec.source_label,
            "source_url": spec.archive_url,
            "doi": meta_summary["doi"],
            "version": meta_summary["version"],
            "retrieved_utc": retrieved_utc,
            "license": meta_summary["license"],
            "size_bytes": str(actual_size),
            "md5": md5_hex,
            "sha256": sha256_hex,
            "kind": "archive",
            "restrictions": meta_summary["restrictions"],
            "notes": f"Primary Zenodo zip archive; MD5 verified against {spec.expected_md5}",
        }
    ]

    for file_path in sorted(p for p in spec.extracted_dir.rglob("*") if p.is_file()):
        f_md5, f_sha256 = compute_hashes(file_path)
        rel_local = file_path.relative_to(REPO_ROOT)
        rel_inside = file_path.relative_to(spec.extracted_dir)
        rows.append(
            {
                "file_name": file_path.name,
                "local_path": str(rel_local),
                "source_name": f"{spec.archive_filename}!/{rel_inside.as_posix()}",
                "source_url": spec.archive_url,
                "doi": meta_summary["doi"],
                "version": meta_summary["version"],
                "retrieved_utc": retrieved_utc,
                "license": meta_summary["license"],
                "size_bytes": str(file_path.stat().st_size),
                "md5": f_md5,
                "sha256": f_sha256,
                "kind": classify_kind(file_path),
                "restrictions": meta_summary["restrictions"],
                "notes": f"Extracted from Zenodo {spec.record_id} archive",
            }
        )
    return rows


def main() -> int:
    all_rows: list[dict[str, str]] = []
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        for spec in DATASETS:
            print(f"\n=== {spec.slug} (Zenodo {spec.record_id}) ===")
            all_rows.extend(acquire_one(client, spec))

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nWrote {len(all_rows)} inventory row(s) to {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
