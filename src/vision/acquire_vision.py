"""Acquire compact annotated archives from BoostCompTrack (Zenodo 16880877).

Downloads only compact annotated archives (never multi gigabyte videos),
verifies MD5 checksums against Zenodo API metadata, computes SHA256 hashes,
extracts safely into data/raw/vision/extracted/, and writes a complete file
inventory to data/vision_manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import httpx

ZENODO_RECORD_ID = "16880877"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
DEFAULT_ARCHIVES = [
    "TS_train.zip",
    "CS_train.zip",
    "detector_optimization.zip",
]
MANIFEST_COLUMNS = [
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
]

# Explicit safety ceiling: never download archives larger than 200 MB.
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024


def compute_hashes(path: Path) -> tuple[str, str]:
    md5_hash = hashlib.md5()
    sha256_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            md5_hash.update(chunk)
            sha256_hash.update(chunk)
    return md5_hash.hexdigest(), sha256_hash.hexdigest()


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    """Extract zip safely, preventing path traversal (Zip Slip)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    extracted_files: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = info.filename
            # Skip macOS resource fork metadata noise if present
            parts = Path(member_name).parts
            if "__MACOSX" in parts:
                continue
            dest = (resolved_target / member_name).resolve()
            if resolved_target not in dest.parents and dest != resolved_target:
                raise ValueError(f"Unsafe zip member path detected: {member_name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            extracted_files.append(dest)
    return extracted_files


def fetch_zenodo_metadata(record_id: str = ZENODO_RECORD_ID) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def download_file(url: str, dest: Path, expected_size: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            written = 0
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    out.write(chunk)
                    written += len(chunk)
    if expected_size is not None and written != expected_size:
        raise ValueError(
            f"Size mismatch for {dest.name}: expected {expected_size}, got {written}"
        )
    os.replace(tmp_path, dest)


def classify_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".zip":
        return "archive"
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        return "image"
    if ext in {".txt", ".csv", ".json", ".xml", ".yaml", ".yml"}:
        return "annotation_or_metadata"
    if ext in {".mp4", ".avi", ".mov", ".mkv"}:
        return "video"
    return "other"


def acquire_archives(
    archives: Iterable[str],
    raw_dir: Path,
    manifest_path: Path,
    repo_root: Path,
    skip_existing: bool = True,
) -> list[dict]:
    meta = fetch_zenodo_metadata(ZENODO_RECORD_ID)
    doi = str(meta.get("doi", f"10.5281/zenodo.{ZENODO_RECORD_ID}"))
    version = str(meta.get("metadata", {}).get("version", "1.0"))
    license_id = str(meta.get("metadata", {}).get("license", {}).get("id", "unknown"))
    files_by_key = {f["key"]: f for f in meta.get("files", [])}
    retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_root = raw_dir / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for key in archives:
        if key not in files_by_key:
            raise KeyError(f"Archive {key} not found in Zenodo record {ZENODO_RECORD_ID}")
        finfo = files_by_key[key]
        expected_size = int(finfo["size"])
        if expected_size > MAX_ARCHIVE_BYTES:
            raise ValueError(
                f"Refusing to download {key} ({expected_size} bytes exceeds safety cap)"
            )
        checksum_field = str(finfo.get("checksum", ""))
        expected_md5 = (
            checksum_field.split("md5:", 1)[1].strip().lower()
            if checksum_field.startswith("md5:")
            else ""
        )
        source_url = finfo.get("links", {}).get(
            "self",
            f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{key}?download=1",
        )
        zip_path = raw_dir / key

        need_download = True
        if skip_existing and zip_path.exists() and zip_path.stat().st_size == expected_size:
            local_md5, _ = compute_hashes(zip_path)
            if expected_md5 and local_md5 == expected_md5:
                need_download = False
                print(f"[skip] {key} already present and MD5 verified ({local_md5})")

        if need_download:
            print(f"[download] {key} ({expected_size / 1e6:.2f} MB) from {source_url}")
            download_file(source_url, zip_path, expected_size=expected_size)

        md5_hex, sha256_hex = compute_hashes(zip_path)
        if expected_md5 and md5_hex != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {key}: expected {expected_md5}, got {md5_hex}"
            )
        print(f"[verified] {key}: md5={md5_hex} sha256={sha256_hex[:16]}...")

        rel_zip = os.path.relpath(zip_path, repo_root)
        rows.append(
            {
                "file_name": key,
                "local_path": rel_zip,
                "source_name": "BoostCompTrack_Zenodo_16880877",
                "source_url": source_url,
                "doi": doi,
                "version": version,
                "retrieved_utc": retrieved_utc,
                "license": license_id,
                "size_bytes": zip_path.stat().st_size,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": "archive",
                "restrictions": "CC BY 4.0 attribution required; not paired with GIFAS sensor data",
                "notes": f"MD5 matched Zenodo metadata ({expected_md5})",
            }
        )

        extract_dir = extracted_root / Path(key).stem
        extracted_files = safe_extract_zip(zip_path, extract_dir)
        print(f"[extracted] {key} -> {len(extracted_files)} files into {extract_dir}")

        for ef in sorted(extracted_files):
            ef_md5, ef_sha256 = compute_hashes(ef)
            rel_ef = os.path.relpath(ef, repo_root)
            rows.append(
                {
                    "file_name": ef.name,
                    "local_path": rel_ef,
                    "source_name": "BoostCompTrack_Zenodo_16880877",
                    "source_url": source_url,
                    "doi": doi,
                    "version": version,
                    "retrieved_utc": retrieved_utc,
                    "license": license_id,
                    "size_bytes": ef.stat().st_size,
                    "md5": ef_md5,
                    "sha256": ef_sha256,
                    "kind": classify_kind(ef),
                    "restrictions": "CC BY 4.0 attribution required; not paired with GIFAS sensor data",
                    "notes": f"Extracted from {key}",
                }
            )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[manifest] Wrote {len(rows)} entries to {manifest_path}")
    return rows


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Download compact annotated BoostCompTrack archives from Zenodo."
    )
    parser.add_argument(
        "--archives",
        nargs="+",
        default=DEFAULT_ARCHIVES,
        help="Archive filenames from Zenodo record 16880877.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=repo_root / "data" / "raw" / "vision",
        help="Destination directory for downloaded archives and extracted contents.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "data" / "vision_manifest.csv",
        help="Output CSV manifest path.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download archives even if already present and verified.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    acquire_archives(
        archives=args.archives,
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        repo_root=repo_root,
        skip_existing=not args.force,
    )


if __name__ == "__main__":
    main()
