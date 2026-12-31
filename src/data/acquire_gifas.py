"""Acquire and inventory the Norwegian GIFAS dataset from Zenodo record 5870744."""

from __future__ import annotations

import csv
import hashlib
import json
import stat
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "gifas"
EXTRACTED_DIR = RAW_DIR / "extracted"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.csv"
METADATA_PATH = RAW_DIR / "zenodo_5870744_metadata.json"

ZENODO_RECORD_ID = "5870744"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ARCHIVE_FILENAME = "PrecisionAquaculture.jl-main.zip"
ARCHIVE_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{ARCHIVE_FILENAME}?download=1"
EXPECTED_MD5 = "4bdbebe343ee9c7adda6db874e654a5f"
DOI = "10.5281/zenodo.5870744"
DEFAULT_LICENSE = "cc-by-4.0"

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


def compute_hashes(path: Path) -> tuple[str, str]:
    """Return (md5_hex, sha256_hex) for a file on disk."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def fetch_zenodo_metadata(client: httpx.Client) -> dict[str, Any]:
    """Fetch record metadata JSON from Zenodo API."""
    response = client.get(ZENODO_API_URL)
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
        ".jld2",
        ".jld",
        ".hdf5",
        ".h5",
        ".mat",
        ".nc",
        ".xlsx",
        ".xls",
        ".json",
        ".arrow",
        ".bson",
    }:
        return "data"
    if suffix in {".jl", ".py", ".r", ".sh", ".ipynb"}:
        return "code"
    if suffix in {".md", ".txt", ".rst", ".pdf"} or name in {"license", "citation", "readme"}:
        return "documentation"
    if suffix in {".toml", ".yml", ".yaml", ".ini", ".cfg", ".xml"}:
        return "config"
    if suffix in {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}:
        return "image"
    return "other"


def extract_metadata_summary(meta: dict[str, Any]) -> dict[str, str]:
    """Extract normalized license, version, DOI, and restrictions strings."""
    md = meta.get("metadata", {})
    doi = str(meta.get("doi") or md.get("doi") or DOI)
    version = str(md.get("version") or "main")
    lic_obj = md.get("license")
    if isinstance(lic_obj, dict):
        lic_id = str(lic_obj.get("id") or DEFAULT_LICENSE)
    elif isinstance(lic_obj, str) and lic_obj:
        lic_id = lic_obj
    else:
        lic_id = DEFAULT_LICENSE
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


def write_manifest(
    archive_path: Path,
    extracted_dir: Path,
    meta_summary: dict[str, str],
    retrieved_utc: str,
    manifest_path: Path,
) -> list[dict[str, str]]:
    """Build and write data/manifest.csv covering the archive and extracted files."""
    rows: list[dict[str, str]] = []
    archive_md5, archive_sha256 = compute_hashes(archive_path)
    rows.append(
        {
            "file_name": archive_path.name,
            "local_path": str(archive_path.relative_to(REPO_ROOT)),
            "source_name": "GIFAS PrecisionAquaculture.jl archive",
            "source_url": ARCHIVE_URL,
            "doi": meta_summary["doi"],
            "version": meta_summary["version"],
            "retrieved_utc": retrieved_utc,
            "license": meta_summary["license"],
            "size_bytes": str(archive_path.stat().st_size),
            "md5": archive_md5,
            "sha256": archive_sha256,
            "kind": "archive",
            "restrictions": meta_summary["restrictions"],
            "notes": f"Primary Zenodo zip archive; MD5 verified against {EXPECTED_MD5}",
        }
    )

    for file_path in sorted(p for p in extracted_dir.rglob("*") if p.is_file()):
        md5_hex, sha256_hex = compute_hashes(file_path)
        rel_local = file_path.relative_to(REPO_ROOT)
        rel_inside = file_path.relative_to(extracted_dir)
        rows.append(
            {
                "file_name": file_path.name,
                "local_path": str(rel_local),
                "source_name": f"{ARCHIVE_FILENAME}!/{rel_inside.as_posix()}",
                "source_url": ARCHIVE_URL,
                "doi": meta_summary["doi"],
                "version": meta_summary["version"],
                "retrieved_utc": retrieved_utc,
                "license": meta_summary["license"],
                "size_bytes": str(file_path.stat().st_size),
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": classify_kind(file_path),
                "restrictions": meta_summary["restrictions"],
                "notes": "Extracted from Zenodo 5870744 archive",
            }
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_DIR / ARCHIVE_FILENAME
    retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        meta = fetch_zenodo_metadata(client)
        METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved Zenodo metadata to {METADATA_PATH.relative_to(REPO_ROOT)}")

        files_meta = meta.get("files", [])
        print(f"Zenodo record {ZENODO_RECORD_ID} lists {len(files_meta)} file(s):")
        for item in files_meta:
            print(
                f"  key={item.get('key')} size={item.get('size')} checksum={item.get('checksum')}"
            )

        need_download = True
        if archive_path.exists():
            cur_md5, _ = compute_hashes(archive_path)
            if cur_md5 == EXPECTED_MD5:
                print(f"Archive already present with verified MD5 {cur_md5}.")
                need_download = False

        if need_download:
            print(f"Downloading {ARCHIVE_URL} -> {archive_path.relative_to(REPO_ROOT)}")
            download_file(client, ARCHIVE_URL, archive_path)
            retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    md5_hex, sha256_hex = compute_hashes(archive_path)
    print(f"Archive size: {archive_path.stat().st_size} bytes")
    print(f"Archive MD5:    {md5_hex}")
    print(f"Archive SHA256: {sha256_hex}")
    if md5_hex != EXPECTED_MD5:
        print(
            f"ERROR: MD5 mismatch! Expected {EXPECTED_MD5}, got {md5_hex}",
            file=sys.stderr,
        )
        return 1

    print(f"Extracting safely into {EXTRACTED_DIR.relative_to(REPO_ROOT)} ...")
    extracted = safe_extract_zip(archive_path, EXTRACTED_DIR)
    print(f"Extracted {len(extracted)} file(s).")

    meta_summary = extract_metadata_summary(meta)
    rows = write_manifest(
        archive_path=archive_path,
        extracted_dir=EXTRACTED_DIR,
        meta_summary=meta_summary,
        retrieved_utc=retrieved_utc,
        manifest_path=MANIFEST_PATH,
    )
    print(f"Wrote {len(rows)} inventory row(s) to {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
