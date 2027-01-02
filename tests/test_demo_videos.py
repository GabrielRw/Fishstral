"""Cold CI safe tests for Fishstral demo MP4 assets and FastAPI video endpoint."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.server import app

VIDEOS_DIR = REPO_ROOT / "web" / "public" / "videos"
EXPECTED_VIDEOS = (
    "boostcomptrack_tracked_40s.mp4",
    "uffia_feeding_comparison.mp4",
)
MIN_VIDEO_BYTES = 100 * 1024
MAX_VIDEO_BYTES = 5 * 1024 * 1024


@pytest.mark.parametrize("filename", EXPECTED_VIDEOS)
def test_demo_video_asset_exists_and_has_valid_mp4_header(filename: str) -> None:
    video_path = VIDEOS_DIR / filename
    assert video_path.is_file(), f"Missing demo video: {video_path}"

    size_bytes = video_path.stat().st_size
    assert MIN_VIDEO_BYTES < size_bytes < MAX_VIDEO_BYTES, (
        f"{filename} size {size_bytes} outside expected bounds"
    )

    header = video_path.read_bytes()[:16]
    assert b"ftyp" in header, f"{filename} missing ISO BMFF ftyp header bytes"


def test_api_serves_demo_video_with_mp4_content_type() -> None:
    client = TestClient(app)
    resp = client.get("/api/videos/boostcomptrack_tracked_40s.mp4")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "video/mp4"
    assert len(resp.content) > MIN_VIDEO_BYTES
    assert b"ftyp" in resp.content[:16]


def test_api_rejects_invalid_and_missing_video_names() -> None:
    client = TestClient(app)

    bad_names = [
        "..%2Fsecret.mp4",
        "bad%5Cname.mp4",
        "not_a_video.txt",
        "clip.avi",
        "..mp4",
        "sub/clip.mp4",
    ]
    for bad in bad_names:
        resp = client.get(f"/api/videos/{bad}")
        assert resp.status_code in (400, 404), f"Unexpected status {resp.status_code} for {bad}"

    missing = client.get("/api/videos/does_not_exist.mp4")
    assert missing.status_code == 404
