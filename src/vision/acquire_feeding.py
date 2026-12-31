"""Acquire labeled underwater fish feeding videos from FishMaster93/UFFIA_demopage.

Downloads the four FFIA feeding intensity videos (None, Weak, Medium, Strong)
plus README.md and index.html pinned to the exact main branch commit SHA,
computes MD5 and SHA256 checksums, verifies every video is readable via OpenCV,
and writes data/feeding_manifest.csv matching the 14 column schema of
data/manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import httpx

REPO_SLUG = "FishMaster93/UFFIA_demopage"
BRANCH = "main"
TARGET_FILES = [
    ("FFIA/None.mp4", "video"),
    ("FFIA/Weak.mp4", "video"),
    ("FFIA/Medium.mp4", "video"),
    ("FFIA/Strong.mp4", "video"),
    ("README.md", "documentation"),
    ("index.html", "documentation"),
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

# Safety ceiling per downloaded file: 100 MB.
MAX_FILE_BYTES = 100 * 1024 * 1024

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "feeding"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "feeding_manifest.csv"


def resolve_commit_sha(repo_slug: str = REPO_SLUG, branch: str = BRANCH) -> str:
    """Resolve the exact commit SHA via gh CLI, falling back to GitHub API."""
    try:
        out = subprocess.check_output(
            ["gh", "api", f"repos/{repo_slug}/commits/{branch}", "--jq", ".sha"],
            text=True,
            stderr=subprocess.PIPE,
            timeout=30,
        ).strip()
        if len(out) == 40 and all(c in "0123456789abcdef" for c in out.lower()):
            return out
    except (subprocess.SubprocessError, FileNotFoundError):
        pass

    api_url = f"https://api.github.com/repos/{repo_slug}/commits/{branch}"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(api_url, headers={"Accept": "application/vnd.github+json"})
        resp.raise_for_status()
        sha = str(resp.json()["sha"]).strip()
    if len(sha) != 40:
        raise ValueError(f"Unexpected commit SHA from {api_url}: {sha!r}")
    return sha


def fetch_repo_metadata(repo_slug: str = REPO_SLUG) -> dict[str, Any]:
    """Fetch repository license and description metadata."""
    try:
        out = subprocess.check_output(
            [
                "gh",
                "api",
                f"repos/{repo_slug}",
                "--jq",
                '{license: (.license.spdx_id // "unspecified"), description: .description}',
            ],
            text=True,
            stderr=subprocess.PIPE,
            timeout=30,
        ).strip()
        return json.loads(out)
    except (subprocess.SubprocessError, FileNotFoundError, json.JSONDecodeError):
        api_url = f"https://api.github.com/repos/{repo_slug}"
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(api_url)
            resp.raise_for_status()
            payload = resp.json()
        lic = payload.get("license") or {}
        return {
            "license": lic.get("spdx_id") or "unspecified",
            "description": payload.get("description") or "",
        }


def compute_hashes(path: Path) -> tuple[str, str]:
    md5_hash = hashlib.md5()
    sha256_hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            md5_hash.update(chunk)
            sha256_hash.update(chunk)
    return md5_hash.hexdigest(), sha256_hash.hexdigest()


def download_file(url: str, dest: Path, max_bytes: int = MAX_FILE_BYTES) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    written = 0
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            content_len = resp.headers.get("content-length")
            if content_len is not None and int(content_len) > max_bytes:
                raise ValueError(
                    f"Remote file exceeds safety ceiling ({content_len} > {max_bytes}): {url}"
                )
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        tmp_path.unlink(missing_ok=True)
                        raise ValueError(f"Stream exceeded safety ceiling ({max_bytes}): {url}")
                    out.write(chunk)
    os.replace(tmp_path, dest)
    return written


def inspect_video(path: Path) -> dict[str, Any]:
    """Inspect video metadata and confirm at least the first and last frames decode."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ok_first, first_frame = cap.read()
    if not ok_first or first_frame is None or first_frame.size == 0:
        cap.release()
        raise RuntimeError(f"Failed to decode first frame of video: {path}")

    # Count actual decodable frames accurately? Fast check on tail frame plus full pass.
    decoded_frames = 1
    while True:
        ok = cap.grab()
        if not ok:
            break
        decoded_frames += 1

    cap.release()

    # Reopen to confirm we can decode a frame near the middle cleanly.
    cap2 = cv2.VideoCapture(str(path))
    mid_idx = max(0, decoded_frames // 2)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ok_mid, mid_frame = cap2.read()
    cap2.release()
    if not ok_mid or mid_frame is None or mid_frame.size == 0:
        raise RuntimeError(f"Failed to decode middle frame ({mid_idx}) of video: {path}")

    if fps <= 0.0 or width <= 0 or height <= 0 or decoded_frames <= 0:
        raise RuntimeError(
            f"Invalid video metadata for {path}: fps={fps}, w={width}, h={height}, frames={decoded_frames}"
        )

    duration_s = decoded_frames / fps
    reported_duration_s = reported_frames / fps if reported_frames > 0 else 0.0
    return {
        "file_name": path.name,
        "local_path": str(path.relative_to(PROJECT_ROOT)),
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "reported_frame_count": reported_frames,
        "decoded_frame_count": decoded_frames,
        "duration_s": round(duration_s, 4),
        "reported_duration_s": round(reported_duration_s, 4),
        "first_frame_shape": list(first_frame.shape),
    }


def build_manifest_rows(
    commit_sha: str,
    retrieved_utc: str,
    repo_meta: dict[str, Any],
    raw_dir: Path,
    skip_existing: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    video_reports: list[dict[str, Any]] = []
    license_label = str(repo_meta.get("license") or "unspecified")
    if license_label.lower() in {"unspecified", "none", "null"}:
        license_label = "no_explicit_repo_license_research_demo"
        restrictions = (
            "Public GitHub supplementary demo page with no explicit SPDX license file; "
            "cite UFFIA paper (Multimodal Fish Feeding Intensity Assessment in Aquaculture) "
            "and verify reuse terms before redistribution"
        )
    else:
        restrictions = f"GitHub repository license {license_label}; cite UFFIA paper"

    for rel_path, kind in TARGET_FILES:
        raw_url = f"https://raw.githubusercontent.com/{REPO_SLUG}/{commit_sha}/{rel_path}"
        dest = raw_dir / rel_path
        if skip_existing and dest.exists() and dest.stat().st_size > 0:
            size_bytes = dest.stat().st_size
            action = "reused"
        else:
            size_bytes = download_file(raw_url, dest)
            action = "downloaded"

        md5_hex, sha256_hex = compute_hashes(dest)
        local_rel = str(dest.relative_to(PROJECT_ROOT))
        notes = (
            f"UFFIA demo page {rel_path} pinned to commit {commit_sha}; "
            f"retrieved from FishMaster93/UFFIA_demopage ({action})"
        )

        if kind == "video":
            vstats = inspect_video(dest)
            video_reports.append(vstats)
            notes = (
                f"{notes}; {vstats['width']}x{vstats['height']} px, "
                f"{vstats['fps']:.3f} fps, {vstats['decoded_frame_count']} decoded frames "
                f"({vstats['duration_s']:.2f} s)"
            )

        rows.append(
            {
                "file_name": dest.name,
                "local_path": local_rel,
                "source_name": f"UFFIA_demopage {rel_path}",
                "source_url": raw_url,
                "doi": "github:FishMaster93/UFFIA_demopage",
                "version": commit_sha,
                "retrieved_utc": retrieved_utc,
                "license": license_label,
                "size_bytes": size_bytes,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "kind": kind,
                "restrictions": restrictions,
                "notes": notes,
            }
        )

    return rows, video_reports


def write_manifest(rows: list[dict[str, Any]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Acquire UFFIA feeding intensity demo videos.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--commit-sha", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commit_sha = args.commit_sha or resolve_commit_sha()
    repo_meta = fetch_repo_metadata()
    retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"Repository: {REPO_SLUG}")
    print(f"Commit SHA: {commit_sha}")
    print(f"Retrieved UTC: {retrieved_utc}")
    print(f"Target dir: {args.raw_dir}")

    rows, video_reports = build_manifest_rows(
        commit_sha=commit_sha,
        retrieved_utc=retrieved_utc,
        repo_meta=repo_meta,
        raw_dir=args.raw_dir,
        skip_existing=args.skip_existing,
    )
    write_manifest(rows, args.manifest)

    print(f"\nWrote {len(rows)} rows to {args.manifest}")
    print("\nVideo inspection summary:")
    print(json.dumps(video_reports, indent=2))


if __name__ == "__main__":
    main()
