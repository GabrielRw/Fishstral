"""Acquire expanded salmon datasets and build leak free YOLOv8n v2 dataset.

Downloads:
  1. Healthy and Loser Salmon (Mendeley DOI 10.17632/rvrt4zs969.1, CC BY 4.0)
     Only data.yaml, ReadMe.txt, .jpg images, and matching .txt YOLO labels
     (skips duplicate .png and .json files).
  2. Additional BoostCompTrack archives (Zenodo 16880877, CC BY 4.0) via REST
     content endpoint to avoid HTTP 429:
       TBW_train_1.zip, TBW_train_2.zip, TBW_train_3.zip, CS_val.zip

Performs a strict zero TS_train leakage audit (SHA256 hash and filename camera,
cage, and session prefix checks), consolidates all classes to single class 0
(salmon), validates normalized [0, 1] xywh labels, writes provenance rows
matching data/manifest.csv schema to data/vision_expanded_manifest.csv, and
builds data/raw/vision/yolo_v2_dataset/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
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

ZENODO_RECORD_ID = "16880877"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
BOOST_EXTRA_ARCHIVES = [
    "TBW_train_1.zip",
    "TBW_train_2.zip",
    "TBW_train_3.zip",
    "CS_val.zip",
]
MENDELEY_DATASET_ID = "rvrt4zs969"
MENDELEY_API_URL = f"https://data.mendeley.com/public-api/datasets/{MENDELEY_DATASET_ID}"
MENDELEY_DOI = "10.17632/rvrt4zs969.1"

MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Explicit lowercase tokens derived from TS_train filenames for zero leakage screening.
TS_TRAIN_PREFIX_TOKENS = (
    "korsneset_merd07_20240502",
    "korsneset_merd07",
    "korsneset",
    "merd07",
    "22228352",
    "20240502_084036",
    "1714639236339055959",
    "b2add_caige",
)


def compute_hashes(path: Path) -> tuple[str, str]:
    md5_hash = hashlib.md5()
    sha256_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            md5_hash.update(chunk)
            sha256_hash.update(chunk)
    return md5_hash.hexdigest(), sha256_hash.hexdigest()


def safe_extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    """Extract zip safely, preventing Zip Slip path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if "__MACOSX" in parts:
                continue
            dest = (resolved_target / info.filename).resolve()
            if resolved_target not in dest.parents and dest != resolved_target:
                raise ValueError(f"Unsafe zip member path detected: {info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(dest)
    return extracted


def download_stream_with_retry(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    timeout_s: float = 120.0,
    max_retries: int = 4,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with httpx.Client(
                timeout=timeout_s,
                follow_redirects=True,
                headers={"User-Agent": "Fishstral/0.1 (research benchmark)"},
            ) as client:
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
            return
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_s = 2.0 * (2 ** (attempt - 1))
                print(
                    f"[retry {attempt}/{max_retries}] {dest.name}: {exc} (waiting {sleep_s:.1f}s)"
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed downloading {dest.name} from {url}: {last_err}")


def classify_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".zip":
        return "archive"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in {".txt", ".csv", ".json", ".xml", ".yaml", ".yml"}:
        return "annotation_or_metadata"
    return "other"


def _download_mendeley_item(
    item: dict[str, Any],
    dest_dir: Path,
    skip_existing: bool,
) -> dict[str, Any]:
    filename = str(item["filename"])
    cd = item.get("content_details", {})
    url = str(cd["download_url"])
    expected_size = int(item.get("size") or cd.get("size") or 0)
    expected_sha256 = str(cd.get("sha256_hash", "")).lower()

    if filename.lower().endswith(".jpg") or filename.lower().endswith(".jpeg"):
        dest = dest_dir / "images" / filename
    elif filename.lower().endswith(".txt") and filename.lower() != "readme.txt":
        dest = dest_dir / "labels" / filename
    else:
        dest = dest_dir / filename

    need_download = True
    if skip_existing and dest.exists():
        if expected_size and dest.stat().st_size == expected_size:
            _, local_sha = compute_hashes(dest)
            if not expected_sha256 or local_sha == expected_sha256:
                need_download = False

    if need_download:
        download_stream_with_retry(
            url, dest, expected_size=expected_size or None, timeout_s=60.0, max_retries=4
        )

    md5_hex, sha256_hex = compute_hashes(dest)
    if expected_sha256 and sha256_hex != expected_sha256:
        raise ValueError(
            f"SHA256 mismatch for Mendeley {filename}: expected {expected_sha256}, got {sha256_hex}"
        )
    return {
        "filename": filename,
        "path": dest,
        "url": url,
        "size_bytes": dest.stat().st_size,
        "md5": md5_hex,
        "sha256": sha256_hex,
        "skipped": not need_download,
        "expected_sha256": expected_sha256,
    }


def download_mendeley_salmon(
    dest_dir: Path,
    repo_root: Path,
    skip_existing: bool = True,
    max_workers: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download Healthy and Loser Salmon jpg, txt, yaml, and ReadMe files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(MENDELEY_API_URL)
        resp.raise_for_status()
        meta = resp.json()

    all_files: list[dict[str, Any]] = list(meta.get("files", []))
    version = str(meta.get("version", "1"))
    license_name = str(meta.get("data_licence", {}).get("short_name", "CC BY 4.0")).lower()

    selected: list[dict[str, Any]] = []
    skipped_ext_counts: dict[str, int] = {}
    for item in all_files:
        fname = str(item["filename"])
        lower = fname.lower()
        if lower.endswith((".jpg", ".jpeg", ".txt", ".yaml", ".yml")):
            selected.append(item)
        else:
            ext = Path(fname).suffix.lower() or "no_ext"
            skipped_ext_counts[ext] = skipped_ext_counts.get(ext, 0) + 1

    print(
        f"[mendeley] Metadata reports {len(all_files)} files; downloading {len(selected)} "
        f"(skipping duplicate formats: {skipped_ext_counts})"
    )

    manifest_rows: list[dict[str, Any]] = []
    downloaded = 0
    reused = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_download_mendeley_item, item, dest_dir, skip_existing) for item in selected
        ]
        for fut in as_completed(futures):
            res = fut.result()
            if res["skipped"]:
                reused += 1
            else:
                downloaded += 1
            rel_path = os.path.relpath(res["path"], repo_root)
            manifest_rows.append(
                {
                    "file_name": res["filename"],
                    "local_path": rel_path,
                    "source_name": "Healthy_and_Loser_Salmon_Mendeley_rvrt4zs969",
                    "source_url": res["url"],
                    "doi": MENDELEY_DOI,
                    "version": version,
                    "retrieved_utc": retrieved_utc,
                    "license": license_name,
                    "size_bytes": res["size_bytes"],
                    "md5": res["md5"],
                    "sha256": res["sha256"],
                    "kind": classify_kind(res["path"]),
                    "restrictions": "CC BY 4.0 attribution required; standalone salmon vision dataset",
                    "notes": (
                        f"SHA256 verified against Mendeley API ({res['expected_sha256'][:16]}...)"
                        if res["expected_sha256"]
                        else "Downloaded from Mendeley public API"
                    ),
                }
            )

    manifest_rows.sort(key=lambda r: r["local_path"])
    yaml_path = dest_dir / "data.yaml"
    yaml_info: dict[str, Any] = {}
    if yaml_path.exists():
        yaml_info = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

    info = {
        "dataset_name": meta.get("name", "Healthy and Loser Salmon Dataset"),
        "doi": MENDELEY_DOI,
        "version": version,
        "license": license_name,
        "total_api_files": len(all_files),
        "selected_files": len(selected),
        "downloaded_files": downloaded,
        "reused_files": reused,
        "skipped_duplicate_extensions": skipped_ext_counts,
        "data_yaml": yaml_info,
    }
    print(f"[mendeley] Done: {downloaded} downloaded, {reused} reused. data.yaml={yaml_info}")
    return manifest_rows, info


def download_boost_extra_archives(
    archives: list[str],
    dest_dir: Path,
    repo_root: Path,
    skip_existing: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download additional BoostCompTrack zip archives via Zenodo API content URLs."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_root = dest_dir / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)
    retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(ZENODO_API_URL)
        resp.raise_for_status()
        meta = resp.json()

    doi = str(meta.get("doi", f"10.5281/zenodo.{ZENODO_RECORD_ID}"))
    version = str(meta.get("metadata", {}).get("version", "1.0"))
    license_id = str(meta.get("metadata", {}).get("license", {}).get("id", "cc-by-4.0"))
    files_by_key = {f["key"]: f for f in meta.get("files", [])}

    manifest_rows: list[dict[str, Any]] = []
    archive_summaries: list[dict[str, Any]] = []

    for key in archives:
        if key not in files_by_key:
            raise KeyError(f"Archive {key} not found in Zenodo record {ZENODO_RECORD_ID}")
        finfo = files_by_key[key]
        expected_size = int(finfo["size"])
        if expected_size > MAX_ARCHIVE_BYTES:
            raise ValueError(f"Archive {key} ({expected_size} bytes) exceeds safety ceiling")
        checksum_field = str(finfo.get("checksum", ""))
        expected_md5 = (
            checksum_field.split("md5:", 1)[1].strip().lower()
            if checksum_field.startswith("md5:")
            else ""
        )
        content_url = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/{key}/content"
        zip_path = dest_dir / key

        need_download = True
        if skip_existing and zip_path.exists() and zip_path.stat().st_size == expected_size:
            local_md5, _ = compute_hashes(zip_path)
            if expected_md5 and local_md5 == expected_md5:
                need_download = False
                print(f"[zenodo] Skip {key}, already present and MD5 verified ({local_md5})")

        if need_download:
            print(f"[zenodo] Downloading {key} ({expected_size / 1e6:.2f} MB) from {content_url}")
            download_stream_with_retry(
                content_url, zip_path, expected_size=expected_size, timeout_s=180.0, max_retries=4
            )

        md5_hex, sha256_hex = compute_hashes(zip_path)
        if expected_md5 and md5_hex != expected_md5:
            raise ValueError(f"MD5 mismatch for {key}: expected {expected_md5}, got {md5_hex}")
        print(f"[zenodo] Verified {key}: md5={md5_hex} sha256={sha256_hex[:16]}...")

        rel_zip = os.path.relpath(zip_path, repo_root)
        manifest_rows.append(
            {
                "file_name": key,
                "local_path": rel_zip,
                "source_name": "BoostCompTrack_Zenodo_16880877",
                "source_url": content_url,
                "doi": doi,
                "version": version,
                "retrieved_utc": retrieved_utc,
                "license": license_id,
                "size_bytes": zip_path.stat().st_size,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": "archive",
                "restrictions": "CC BY 4.0 attribution required; not paired with GIFAS sensor data",
                "notes": f"MD5 verified against Zenodo API ({expected_md5})",
            }
        )

        extract_dir = extracted_root / Path(key).stem
        extracted_files = safe_extract_zip(zip_path, extract_dir)
        ext_counts: dict[str, int] = {}
        for ef in sorted(extracted_files):
            ext = ef.suffix.lower() or "no_ext"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
            ef_md5, ef_sha256 = compute_hashes(ef)
            manifest_rows.append(
                {
                    "file_name": ef.name,
                    "local_path": os.path.relpath(ef, repo_root),
                    "source_name": "BoostCompTrack_Zenodo_16880877",
                    "source_url": content_url,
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

        archive_summaries.append(
            {
                "archive": key,
                "size_bytes": zip_path.stat().st_size,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "extracted_count": len(extracted_files),
                "extensions": ext_counts,
            }
        )
        print(f"[zenodo] Extracted {key}: {len(extracted_files)} files {ext_counts}")

    return manifest_rows, {"doi": doi, "archives": archive_summaries}


def _collect_ts_train_fingerprints(ts_dir: Path) -> tuple[set[str], list[dict[str, str]]]:
    images = sorted(p for p in ts_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    hashes: set[str] = set()
    records: list[dict[str, str]] = []
    for p in images:
        _, sha = compute_hashes(p)
        hashes.add(sha)
        records.append({"name": p.name, "sha256": sha})
    return hashes, records


def _check_ts_leakage(img_path: Path, sha256_hex: str, ts_hashes: set[str]) -> str | None:
    if sha256_hex in ts_hashes:
        return "sha256_matches_ts_train"
    full_lower = str(img_path).lower()
    for token in TS_TRAIN_PREFIX_TOKENS:
        if token in full_lower:
            return f"filename_or_path_matches_ts_train_token:{token}"
    return None


def _validate_and_clamp_xywh(
    cx: float, cy: float, w: float, h: float
) -> tuple[float, float, float, float] | None:
    if not (0.0 < w <= 1.001 and 0.0 < h <= 1.001):
        return None
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    if x1 < -0.02 or y1 < -0.02 or x2 > 1.02 or y2 > 1.02:
        return None
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1e-4 or nh <= 1e-4:
        return None
    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    if not (0.0 <= ncx <= 1.0 and 0.0 <= ncy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        return None
    return ncx, ncy, nw, nh


def _parse_labelme_json(
    label_path: Path, img_w: int, img_h: int
) -> tuple[list[tuple[float, float, float, float]], int]:
    data = json.loads(label_path.read_text(encoding="utf-8"))
    jw = int(data.get("imageWidth") or img_w)
    jh = int(data.get("imageHeight") or img_h)
    boxes: list[tuple[float, float, float, float]] = []
    invalid = 0
    for shape in data.get("shapes", []):
        if str(shape.get("label", "")).strip().lower() != "salmon":
            continue
        pts = shape.get("points", [])
        if len(pts) < 2:
            invalid += 1
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 <= x1 or y2 <= y1 or jw <= 0 or jh <= 0:
            invalid += 1
            continue
        cx = ((x1 + x2) / 2.0) / jw
        cy = ((y1 + y2) / 2.0) / jh
        bw = (x2 - x1) / jw
        bh = (y2 - y1) / jh
        norm = _validate_and_clamp_xywh(cx, cy, bw, bh)
        if norm is None:
            invalid += 1
            continue
        boxes.append(norm)
    return boxes, invalid


def _parse_yolo_txt(label_path: Path) -> tuple[list[tuple[float, float, float, float]], int]:
    boxes: list[tuple[float, float, float, float]] = []
    invalid = 0
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            invalid += 1
            continue
        try:
            # Consolidate all classes (e.g., healthy=0, loser=1) into single class 0 (salmon).
            _ = int(float(parts[0]))
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            invalid += 1
            continue
        norm = _validate_and_clamp_xywh(cx, cy, bw, bh)
        if norm is None:
            invalid += 1
            continue
        boxes.append(norm)
    return boxes, invalid


def _session_prefix_from_filename(stem: str) -> str:
    """Group frames by recording session prefix stripping trailing frame index."""
    cleaned = re.sub(r"(_frame)?_f?\d+$", "", stem, flags=re.IGNORECASE)
    return cleaned or stem


def _frame_sort_key(path: Path) -> tuple[str, int, str]:
    match = re.search(r"(\d+)$", path.stem)
    idx = int(match.group(1)) if match else 0
    return (_session_prefix_from_filename(path.stem), idx, path.name)


def _scan_source_records(
    source_id: str,
    root_dir: Path,
    ts_hashes: set[str],
    seen_train_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    images = sorted(
        (p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_frame_sort_key,
    )
    jsons_by_stem = {p.stem: p for p in root_dir.rglob("*.json")}
    txts_by_stem = {p.stem: p for p in root_dir.rglob("*.txt") if p.name.lower() != "readme.txt"}

    records: list[dict[str, Any]] = []
    excluded_ts_leakage: list[dict[str, str]] = []
    excluded_duplicate_sha: list[dict[str, str]] = []
    excluded_unreadable: list[str] = []
    excluded_no_label: list[str] = []
    excluded_empty_boxes: list[str] = []
    invalid_boxes_total = 0
    label_format_counts: dict[str, int] = {}

    for img_path in images:
        _, sha256_hex = compute_hashes(img_path)
        leak_reason = _check_ts_leakage(img_path, sha256_hex, ts_hashes)
        if leak_reason is not None:
            excluded_ts_leakage.append({"file": img_path.name, "reason": leak_reason})
            continue

        if sha256_hex in seen_train_hashes:
            excluded_duplicate_sha.append(
                {"file": img_path.name, "duplicate_of": seen_train_hashes[sha256_hex]}
            )
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None or bgr.size == 0:
            excluded_unreadable.append(img_path.name)
            continue
        img_h, img_w = bgr.shape[:2]

        boxes: list[tuple[float, float, float, float]]
        invalid_count: int
        fmt: str
        if img_path.stem in jsons_by_stem:
            fmt = "labelme_json"
            boxes, invalid_count = _parse_labelme_json(jsons_by_stem[img_path.stem], img_w, img_h)
        elif img_path.stem in txts_by_stem:
            fmt = "yolo_txt"
            boxes, invalid_count = _parse_yolo_txt(txts_by_stem[img_path.stem])
        else:
            excluded_no_label.append(img_path.name)
            continue

        invalid_boxes_total += invalid_count
        if not boxes:
            excluded_empty_boxes.append(img_path.name)
            continue

        seen_train_hashes[sha256_hex] = f"{source_id}:{img_path.name}"
        label_format_counts[fmt] = label_format_counts.get(fmt, 0) + 1
        session_prefix = _session_prefix_from_filename(img_path.stem)
        records.append(
            {
                "source_id": source_id,
                "session_prefix": session_prefix,
                "image_path": img_path,
                "sha256": sha256_hex,
                "width": img_w,
                "height": img_h,
                "format": fmt,
                "boxes": boxes,
            }
        )

    sessions = sorted({r["session_prefix"] for r in records})
    stats = {
        "source_id": source_id,
        "raw_images_found": len(images),
        "kept_images": len(records),
        "kept_boxes": sum(len(r["boxes"]) for r in records),
        "invalid_boxes_skipped": invalid_boxes_total,
        "label_formats": label_format_counts,
        "session_prefixes": sessions,
        "excluded_ts_train_leakage_count": len(excluded_ts_leakage),
        "excluded_ts_train_leakage": excluded_ts_leakage,
        "excluded_duplicate_sha_count": len(excluded_duplicate_sha),
        "excluded_unreadable_count": len(excluded_unreadable),
        "excluded_no_label_count": len(excluded_no_label),
        "excluded_empty_boxes_count": len(excluded_empty_boxes),
    }
    print(
        f"[audit:{source_id}] raw={len(images)} kept={len(records)} "
        f"boxes={stats['kept_boxes']} ts_excluded={len(excluded_ts_leakage)} "
        f"dup_sha={len(excluded_duplicate_sha)} no_label={len(excluded_no_label)} "
        f"invalid_boxes={invalid_boxes_total} formats={label_format_counts}"
    )
    return records, stats


def build_yolo_v2_dataset(
    repo_root: Path,
    mendeley_dir: Path,
    boost_extra_dir: Path,
    output_dir: Path,
    extra_val_frac: float = 0.15,
) -> dict[str, Any]:
    """Audit all candidate sources against TS_train and write yolo_v2_dataset."""
    ts_dir = repo_root / "data" / "raw" / "vision" / "extracted" / "TS_train"
    cs_train_dir = repo_root / "data" / "raw" / "vision" / "extracted" / "CS_train"

    ts_hashes, ts_records = _collect_ts_train_fingerprints(ts_dir)
    if len(ts_records) != 8:
        print(f"[warn] Expected 8 TS_train images, found {len(ts_records)}")
    print(f"[audit] Fingerprinted {len(ts_records)} held out TS_train images")

    seen_hashes: dict[str, str] = {}
    all_source_stats: list[dict[str, Any]] = []

    # 1. CS_train (canonical v1 split: first 25 train, last 6 internal val)
    cs_records, cs_stats = _scan_source_records("CS_train", cs_train_dir, ts_hashes, seen_hashes)
    all_source_stats.append(cs_stats)
    cs_records.sort(key=lambda r: _frame_sort_key(r["image_path"]))
    cs_train_split = cs_records[:25]
    cs_val_split = cs_records[25:]

    train_records: list[dict[str, Any]] = list(cs_train_split)
    val_records: list[dict[str, Any]] = list(cs_val_split)
    val_by_source: dict[str, int] = {"CS_train": len(cs_val_split)}
    train_by_source: dict[str, int] = {"CS_train": len(cs_train_split)}

    # 2. Additional BoostCompTrack archives
    extra_root = boost_extra_dir / "extracted"
    for archive_name in BOOST_EXTRA_ARCHIVES:
        stem = Path(archive_name).stem
        arch_dir = extra_root / stem
        if not arch_dir.exists():
            continue
        recs, stats = _scan_source_records(stem, arch_dir, ts_hashes, seen_hashes)
        all_source_stats.append(stats)
        if not recs:
            continue
        # Group by session prefix and place tail of each session into internal val.
        by_sess: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            by_sess.setdefault(r["session_prefix"], []).append(r)
        t_cnt = 0
        v_cnt = 0
        for sess_recs in by_sess.values():
            sess_recs.sort(key=lambda r: _frame_sort_key(r["image_path"]))
            if len(sess_recs) >= 6:
                n_val = max(1, round(len(sess_recs) * extra_val_frac))
                train_records.extend(sess_recs[:-n_val])
                val_records.extend(sess_recs[-n_val:])
                t_cnt += len(sess_recs) - n_val
                v_cnt += n_val
            else:
                train_records.extend(sess_recs)
                t_cnt += len(sess_recs)
        train_by_source[stem] = t_cnt
        val_by_source[stem] = v_cnt

    # 3. Healthy and Loser Salmon (Mendeley rvrt4zs969.1)
    hl_records, hl_stats = _scan_source_records(
        "healthy_loser_salmon", mendeley_dir, ts_hashes, seen_hashes
    )
    all_source_stats.append(hl_stats)
    if hl_records:
        hl_records.sort(key=lambda r: r["image_path"].name)
        n_val = max(1, round(len(hl_records) * extra_val_frac)) if len(hl_records) >= 10 else 0
        if n_val > 0:
            train_records.extend(hl_records[:-n_val])
            val_records.extend(hl_records[-n_val:])
            train_by_source["healthy_loser_salmon"] = len(hl_records) - n_val
            val_by_source["healthy_loser_salmon"] = n_val
        else:
            train_records.extend(hl_records)
            train_by_source["healthy_loser_salmon"] = len(hl_records)
            val_by_source["healthy_loser_salmon"] = 0

    # Recreate clean images/ and labels/ directories without touching runs/ if present.
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        target = output_dir / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    # Clear cached label files if rebuilding.
    for cache_file in output_dir.glob("labels/*.cache"):
        cache_file.unlink(missing_ok=True)

    def _write_split(items: list[dict[str, Any]], split_name: str) -> tuple[int, int]:
        n_boxes = 0
        for rec in items:
            src_tag = rec["source_id"]
            src_img = rec["image_path"]
            out_stem = f"{src_tag}__{src_img.stem}"
            dst_img = output_dir / "images" / split_name / f"{out_stem}{src_img.suffix.lower()}"
            dst_lbl = output_dir / "labels" / split_name / f"{out_stem}.txt"
            shutil.copy2(src_img, dst_img)
            lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in rec["boxes"]]
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            n_boxes += len(rec["boxes"])
        return len(items), n_boxes

    n_train_imgs, n_train_boxes = _write_split(train_records, "train")
    n_val_imgs, n_val_boxes = _write_split(val_records, "val")

    # Final hard verification: zero SHA256 overlap with TS_train in built dataset.
    leak_violations = 0
    for split_name in ("train", "val"):
        for img_file in (output_dir / "images" / split_name).iterdir():
            if not img_file.is_file():
                continue
            _, sha = compute_hashes(img_file)
            if _check_ts_leakage(img_file, sha, ts_hashes) is not None:
                leak_violations += 1
    if leak_violations > 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {leak_violations} TS_train matches in dataset!")

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "salmon"},
    }
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Save exact CS_train internal val record metadata for apples to apples comparison.
    cs_val_names = [r["image_path"].name for r in cs_val_split]
    extra_boxes_total = sum(
        s["kept_boxes"] for s in all_source_stats if s["source_id"] != "CS_train"
    )
    audit_report = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_train_fingerprints_checked": len(ts_records),
        "ts_train_files": ts_records,
        "ts_train_prefix_tokens": list(TS_TRAIN_PREFIX_TOKENS),
        "ts_train_leakage_violations_in_built_dataset": leak_violations,
        "total_ts_train_candidates_excluded": sum(
            s["excluded_ts_train_leakage_count"] for s in all_source_stats
        ),
        "sources": all_source_stats,
        "dataset_split": {
            "strategy": "cs_train_first_25_train_last_6_val_plus_extra_sources_session_tail_15pct_val",
            "train_images": n_train_imgs,
            "train_boxes": n_train_boxes,
            "train_by_source": train_by_source,
            "val_images": n_val_imgs,
            "val_boxes": n_val_boxes,
            "val_by_source": val_by_source,
            "cs_internal_val_filenames": cs_val_names,
            "extra_kept_boxes_beyond_cs_train": extra_boxes_total,
            "data_yaml": str(yaml_path),
        },
        "val_manifest_records": [
            {
                "source_id": r["source_id"],
                "session_prefix": r["session_prefix"],
                "original_name": r["image_path"].name,
                "dataset_image": f"images/val/{r['source_id']}__{r['image_path'].stem}{r['image_path'].suffix.lower()}",
                "dataset_label": f"labels/val/{r['source_id']}__{r['image_path'].stem}.txt",
                "width": r["width"],
                "height": r["height"],
                "n_boxes": len(r["boxes"]),
            }
            for r in val_records
        ],
    }
    report_path = output_dir / "acquisition_audit.json"
    report_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(
        f"[dataset] Built {output_dir}: train={n_train_imgs} imgs ({n_train_boxes} boxes), "
        f"val={n_val_imgs} imgs ({n_val_boxes} boxes), leakage_violations={leak_violations}"
    )
    return audit_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Acquire expanded salmon datasets and build leak free YOLOv8n v2 dataset."
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--skip-download", action="store_true", help="Only rebuild audit/dataset.")
    parser.add_argument("--extra-val-frac", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mendeley_dir = REPO_ROOT / "data" / "raw" / "vision" / "healthy_loser_salmon"
    boost_extra_dir = REPO_ROOT / "data" / "raw" / "vision" / "boost_extra"
    dataset_dir = REPO_ROOT / "data" / "raw" / "vision" / "yolo_v2_dataset"
    manifest_path = REPO_ROOT / "data" / "vision_expanded_manifest.csv"

    manifest_rows: list[dict[str, Any]] = []
    if not args.skip_download:
        m_rows, m_info = download_mendeley_salmon(
            dest_dir=mendeley_dir,
            repo_root=REPO_ROOT,
            skip_existing=not args.force,
        )
        manifest_rows.extend(m_rows)

        z_rows, z_info = download_boost_extra_archives(
            archives=BOOST_EXTRA_ARCHIVES,
            dest_dir=boost_extra_dir,
            repo_root=REPO_ROOT,
            skip_existing=not args.force,
        )
        manifest_rows.extend(z_rows)

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"[manifest] Wrote {len(manifest_rows)} rows to {manifest_path}")

        meta_path = dataset_dir / "download_metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps({"mendeley": m_info, "zenodo_extra": z_info}, indent=2), encoding="utf-8"
        )

    audit = build_yolo_v2_dataset(
        repo_root=REPO_ROOT,
        mendeley_dir=mendeley_dir,
        boost_extra_dir=boost_extra_dir,
        output_dir=dataset_dir,
        extra_val_frac=args.extra_val_frac,
    )
    print(
        f"[summary] Extra kept boxes beyond CS_train: "
        f"{audit['dataset_split']['extra_kept_boxes_beyond_cs_train']}"
    )


if __name__ == "__main__":
    main()
