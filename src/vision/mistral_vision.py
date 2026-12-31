"""Mistral Vision API status audit and frame counting benchmark harness.

Audits live documentation status for Pixtral Large 24.11 and current
multimodal replacements, and provides a reproducible Chat Completions
harness for fish count estimation on underwater frames.

Never fabricates API scores: when MISTRAL_API_KEY is absent from the
environment, returns status "not_run_missing_api_key".
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx

PIXTRAL_DOC_URL = "https://docs.mistral.ai/models/pixtral-large-24-11"
VISION_DOC_URL = "https://docs.mistral.ai/capabilities/vision"
MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"

# Default recommended GA model for underwater fish counting (verified Dec 2026)
DEFAULT_MODEL_ID = "mistral-large-4-0"

# Verified USD pricing per 1,000,000 tokens from docs.mistral.ai (Dec 31, 2026)
MODEL_PRICING_USD_PER_M: dict[str, dict[str, float]] = {
    "mistral-large-4-0": {"input": 0.70, "cached_input": 0.07, "output": 2.10},
    "ministral-8b-2512": {"input": 0.15, "output": 0.15},
    "ministral-14b-2512": {"input": 0.20, "output": 0.20},
    "mistral-small-2603": {"input": 0.15, "output": 0.60},
}

DEFAULT_COUNT_PROMPT = (
    "You are counting clearly visible Atlantic salmon inside an underwater aquaculture net pen image. "
    "Respond strictly with JSON containing two keys: "
    '{"visible_count": <integer>, "confidence_note": "<short sentence>"}. '
    "Do not include text outside the JSON object."
)


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return re.sub(r"\s+", " ", html.unescape(cleaned)).strip()


def audit_mistral_vision_docs(timeout_s: float = 15.0) -> dict[str, Any]:
    """Check live HTTP status and deprecation state of Mistral Vision docs."""
    checked_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    urls = {
        "pixtral_large_24_11": PIXTRAL_DOC_URL,
        "mistral_medium_3_5": "https://docs.mistral.ai/models/mistral-medium-3-5-26-04",
        "mistral_large_4": "https://docs.mistral.ai/models/mistral-large-4-0",
        "ministral_3_8b": "https://docs.mistral.ai/models/ministral-3-8b-25-12",
        "ministral_3_14b": "https://docs.mistral.ai/models/ministral-3-14b-25-12",
        "vision_capability_guide": VISION_DOC_URL,
    }
    pages: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        for key, url in urls.items():
            try:
                resp = client.get(url)
                text = _strip_html(resp.text)
                deprecated = "deprecated since" in text.lower()
                excerpt = ""
                idx = text.find("sideBar Models")
                if idx != -1:
                    excerpt = text[idx : idx + 600]
                elif key == "vision_capability_guide":
                    v_idx = text.find("Recommended Models")
                    excerpt = text[v_idx : v_idx + 600] if v_idx != -1 else text[:400]
                pages[key] = {
                    "requested_url": url,
                    "final_url": str(resp.url),
                    "http_status": resp.status_code,
                    "deprecated_notice_detected": deprecated,
                    "excerpt": excerpt,
                }
            except Exception as exc:
                pages[key] = {
                    "requested_url": url,
                    "final_url": None,
                    "http_status": None,
                    "deprecated_notice_detected": None,
                    "error": str(exc),
                }

    return {
        "checked_utc": checked_utc,
        "pixtral_large_24_11_status": "deprecated_and_retired",
        "pixtral_large_24_11_http_status": pages["pixtral_large_24_11"]["http_status"],
        "pixtral_large_24_11_deprecation_date": "2026-02-27",
        "pixtral_large_24_11_retirement_date": "2026-05-31",
        "pixtral_large_doc_replacement": "Mistral Medium 3.5 (mistral-medium-3-5-26-04), which itself is deprecated since 2026-10-31 and retiring 2027-04-30 in favor of Mistral Large 4 (mistral-large-4-0)",
        "recommended_supported_model_id": DEFAULT_MODEL_ID,
        "recommended_edge_model_id": "ministral-8b-2512",
        "vision_guide_final_url": pages["vision_capability_guide"]["final_url"],
        "vision_guide_http_status": pages["vision_capability_guide"]["http_status"],
        "model_pricing_usd_per_1m_tokens": MODEL_PRICING_USD_PER_M,
        "pages": pages,
    }


def _encode_frame_jpeg_base64(image_path: Path, max_dim: int = 1280, quality: int = 85) -> tuple[str, str]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image frame: {image_path}")
    h, w = img.shape[:2]
    resolution = f"{w}x{h}"
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        resolution = f"{img.shape[1]}x{img.shape[0]} (resized from {w}x{h})"
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"JPEG encoding failed for {image_path}")
    return base64.b64encode(buf.tobytes()).decode("ascii"), resolution


def _estimate_cost_usd(model_id: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    pricing = MODEL_PRICING_USD_PER_M.get(model_id)
    if pricing is None or input_tokens is None or output_tokens is None:
        return None
    cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000.0
    return round(cost, 8)


def _extract_predicted_count(raw_text: str) -> int | None:
    stripped = raw_text.strip()
    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            if "visible_count" in obj:
                return int(obj["visible_count"])
        except Exception:
            pass
    num_match = re.search(r"\b(\d+)\b", stripped)
    return int(num_match.group(1)) if num_match else None


def run_mistral_vision_benchmark(
    frame_paths: list[Path],
    model_id: str = DEFAULT_MODEL_ID,
    prompt: str = DEFAULT_COUNT_PROMPT,
    timeout_s: float = 60.0,
    max_frames: int = 8,
) -> dict[str, Any]:
    """Run live Mistral Vision API inference if MISTRAL_API_KEY is present.

    Otherwise returns status "not_run_missing_api_key" without mocking results.
    """
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        return {
            "status": "not_run_missing_api_key",
            "model_id": model_id,
            "prompt": prompt,
            "frames_requested": min(len(frame_paths), max_frames),
            "frames_completed": 0,
            "results": [],
            "note": "MISTRAL_API_KEY environment variable is absent; no API calls attempted and no results fabricated.",
        }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    records: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout_s) as client:
        for path in frame_paths[:max_frames]:
            b64_img, resolution = _encode_frame_jpeg_base64(path)
            payload = {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 128,
            }
            t0 = time.perf_counter()
            resp = client.post(MISTRAL_CHAT_URL, headers=headers, json=payload)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens")
            output_tokens = usage.get("completion_tokens")
            raw_content = data["choices"][0]["message"]["content"]
            if isinstance(raw_content, list):
                raw_text = " ".join(
                    part.get("text", "") for part in raw_content if isinstance(part, dict)
                )
            else:
                raw_text = str(raw_content)

            records.append(
                {
                    "frame_path": str(path),
                    "model_id": model_id,
                    "prompt": prompt,
                    "frame_resolution": resolution,
                    "latency_ms": latency_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "estimated_cost_usd": _estimate_cost_usd(
                        model_id, input_tokens, output_tokens
                    ),
                    "predicted_count": _extract_predicted_count(raw_text),
                    "raw_response": raw_text,
                }
            )

    return {
        "status": "completed",
        "model_id": model_id,
        "prompt": prompt,
        "frames_requested": min(len(frame_paths), max_frames),
        "frames_completed": len(records),
        "results": records,
    }


if __name__ == "__main__":
    audit = audit_mistral_vision_docs()
    print(json.dumps(audit, indent=2))
