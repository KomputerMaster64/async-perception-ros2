#!/usr/bin/env python3
"""Deterministic CPU FastAPI mock server for Grounded-SAM 2 latency benchmarking.

Exposes:
  - GET  /v1/health
  - POST /v1/segment  (multipart/form-data or application/json with base64 JPEG)

Supports configurable `--simulated-rtt-ms` (and optional `--jitter-ms`) plus
optional pre-computed RLE cache (`--cache-json`) or BOP scene masks
(`--bop-scene-dir`) while providing a deterministic geometry fallback when no
cache is loaded.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import Image

from inference_server.schemas import (
    Detection2D,
    HealthResponse,
    RLEMask,
    SegmentRequestJSON,
    SegmentResponse,
    encode_binary_mask_rle,
)


YCBV_OBJECT_NAMES: dict[int, str] = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}


def normalize_prompt_label(text_prompt: str) -> str:
    """Normalize GroundingDINO-style prompts (e.g. 'mustard bottle.' -> 'mustard bottle')."""
    cleaned = text_prompt.strip().strip(".").strip()
    return cleaned if cleaned else "object"


def prompt_matches_label(text_prompt: str, class_label: str) -> bool:
    prompt_norm = normalize_prompt_label(text_prompt).lower().replace("_", " ")
    label_norm = class_label.lower().replace("_", " ")
    if not prompt_norm:
        return True
    if prompt_norm in label_norm or label_norm in prompt_norm:
        return True
    prompt_tokens = {tok for tok in prompt_norm.split() if len(tok) > 1}
    label_tokens = {tok for tok in label_norm.split() if len(tok) > 1}
    return bool(prompt_tokens & label_tokens)


def decode_jpeg_dimensions(image_bytes: bytes) -> tuple[int, int]:
    """Decode JPEG bytes and return (height, width)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_jpeg payload: {exc}") from exc
    if height <= 0 or width <= 0:
        raise HTTPException(status_code=400, detail="Decoded image has non-positive dimensions.")
    return int(height), int(width)


def mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    )


def synthesize_deterministic_detection(
    frame_stamp_ns: int,
    text_prompt: str,
    img_height: int,
    img_width: int,
    box_threshold: float,
) -> list[Detection2D]:
    """Generate a 100% deterministic RLE mask and bbox from (stamp, prompt, H, W)."""
    label = normalize_prompt_label(text_prompt)
    digest = hashlib.sha256(f"{frame_stamp_ns}:{label}:{img_height}x{img_width}".encode("utf-8")).digest()

    # Deterministic score in [0.82, 0.96] so standard thresholds (0.35) pass predictably.
    score = round(0.82 + (digest[0] / 255.0) * 0.14, 4)
    if score < box_threshold:
        return []

    # Deterministic elliptical mask centered near the middle of the image.
    cx_frac = 0.35 + (digest[1] / 255.0) * 0.30
    cy_frac = 0.35 + (digest[2] / 255.0) * 0.30
    rx_frac = 0.08 + (digest[3] / 255.0) * 0.06
    ry_frac = 0.10 + (digest[4] / 255.0) * 0.08

    cx = cx_frac * img_width
    cy = cy_frac * img_height
    rx = max(8.0, rx_frac * img_width)
    ry = max(8.0, ry_frac * img_height)

    yy, xx = np.ogrid[:img_height, :img_width]
    mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    bbox = mask_to_bbox_xyxy(mask)
    if bbox is None:
        return []

    return [
        Detection2D(
            class_name=label,
            score=score,
            bbox_xyxy=bbox,
            rle_mask=encode_binary_mask_rle(mask),
        )
    ]


@dataclass
class MockServerConfig:
    simulated_rtt_ms: float = 0.0
    jitter_ms: float = 0.0
    seed: int = 42
    cache_json: Path | None = None
    bop_scene_dir: Path | None = None
    start_time_sec: float = 1710000000.0
    fps: float = 30.0
    # Cached detections keyed by int frame_stamp_ns -> list[Detection2D]
    stamp_cache: dict[int, list[Detection2D]] = field(default_factory=dict)
    # Ordered list of (stamp_ns, detections) for nearest-timestamp lookup
    sorted_stamps: list[int] = field(default_factory=list)


def load_cache_json(path: Path) -> dict[int, list[Detection2D]]:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)
    cache: dict[int, list[Detection2D]] = {}
    for stamp_key, det_list in raw.items():
        cache[int(stamp_key)] = [Detection2D.model_validate(item) for item in det_list]
    return cache


def load_bop_scene_masks(
    scene_dir: Path, start_time_sec: float, fps: float
) -> dict[int, list[Detection2D]]:
    """Pre-load BOP YCB-V `mask_visib/*.png` + `scene_gt.json` into COCO RLE cache."""
    gt_path = scene_dir / "scene_gt.json"
    mask_dir = scene_dir / "mask_visib"
    if not gt_path.is_file() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"BOP scene directory must contain scene_gt.json and mask_visib/: {scene_dir}"
        )

    with open(gt_path, "r", encoding="utf-8") as f:
        scene_gt: dict[str, list[dict[str, Any]]] = json.load(f)

    dt_ns = int(round(1_000_000_000.0 / fps))
    start_ns = int(round(start_time_sec * 1_000_000_000.0))
    frame_keys = sorted(scene_gt.keys(), key=int)

    cache: dict[int, list[Detection2D]] = {}
    for seq_idx, frame_key in enumerate(frame_keys):
        frame_idx = int(frame_key)
        stamp_ns = start_ns + seq_idx * dt_ns
        detections: list[Detection2D] = []
        for obj_idx, obj in enumerate(scene_gt[frame_key]):
            mask_path = mask_dir / f"{frame_idx:06d}_{obj_idx:06d}.png"
            if not mask_path.is_file():
                continue
            with Image.open(mask_path) as m_img:
                mask = np.asarray(m_img) > 0
            bbox = mask_to_bbox_xyxy(mask)
            if bbox is None:
                continue
            obj_id = int(obj["obj_id"])
            class_name = YCBV_OBJECT_NAMES.get(obj_id, f"obj_{obj_id:03d}")
            detections.append(
                Detection2D(
                    class_name=class_name,
                    score=0.95,
                    bbox_xyxy=bbox,
                    rle_mask=encode_binary_mask_rle(mask),
                )
            )
        cache[stamp_ns] = detections
    return cache


def create_app(config: MockServerConfig) -> FastAPI:
    app = FastAPI(
        title="async-perception-ros2 Deterministic Mock Inference Server",
        version="0.1.0",
    )
    rng = random.Random(config.seed)

    @app.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            mode="mock",
            simulated_rtt_ms=config.simulated_rtt_ms,
            jitter_ms=config.jitter_ms,
            cached_frames=len(config.stamp_cache),
        )

    @app.post("/v1/segment", response_model=SegmentResponse)
    async def segment(request: Request) -> SegmentResponse:
        t_start = time.perf_counter()
        content_type = request.headers.get("content-type", "").lower()

        if "application/json" in content_type:
            payload_dict = await request.json()
            try:
                req = SegmentRequestJSON.model_validate(payload_dict)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                image_bytes = base64.b64decode(req.image_jpeg_b64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
            frame_stamp_ns = req.frame_stamp_ns
            frame_id = req.frame_id
            text_prompt = req.text_prompt
            box_threshold = req.box_threshold
        elif "multipart/form-data" in content_type:
            form = await request.form()
            try:
                frame_stamp_ns = int(form["frame_stamp_ns"])
                frame_id = str(form.get("frame_id", "camera_color_optical_frame"))
                text_prompt = str(form["text_prompt"])
                box_threshold = float(form.get("box_threshold", 0.35))
                _text_threshold = float(form.get("text_threshold", 0.25))
            except (KeyError, ValueError, TypeError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid form fields: {exc}") from exc

            upload = form.get("image_jpeg")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(
                    status_code=422,
                    detail="Missing multipart file field 'image_jpeg'.",
                )
            image_bytes = await upload.read()
        else:
            raise HTTPException(
                status_code=415,
                detail="Expected multipart/form-data or application/json.",
            )

        img_height, img_width = decode_jpeg_dimensions(image_bytes)

        # Look up cached detections if available; otherwise synthesize deterministically.
        detections: list[Detection2D] = []
        if config.stamp_cache:
            matched_stamp = None
            if frame_stamp_ns in config.stamp_cache:
                matched_stamp = frame_stamp_ns
            elif config.sorted_stamps:
                # Nearest timestamp within 50 ms tolerance.
                nearest = min(config.sorted_stamps, key=lambda s: abs(s - frame_stamp_ns))
                if abs(nearest - frame_stamp_ns) <= 50_000_000:
                    matched_stamp = nearest
            if matched_stamp is not None:
                detections = [
                    det
                    for det in config.stamp_cache[matched_stamp]
                    if det.score >= box_threshold and prompt_matches_label(text_prompt, det.class_name)
                ]
        else:
            detections = synthesize_deterministic_detection(
                frame_stamp_ns=frame_stamp_ns,
                text_prompt=text_prompt,
                img_height=img_height,
                img_width=img_width,
                box_threshold=box_threshold,
            )

        # Apply configurable artificial RTT + optional deterministic jitter.
        target_delay_ms = config.simulated_rtt_ms
        if config.jitter_ms > 0.0:
            target_delay_ms = max(0.0, target_delay_ms + rng.uniform(-config.jitter_ms, config.jitter_ms))

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        remaining_ms = target_delay_ms - elapsed_ms
        if remaining_ms > 0.0:
            await asyncio.sleep(remaining_ms / 1000.0)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return SegmentResponse(
            frame_stamp_ns=frame_stamp_ns,
            frame_id=frame_id,
            server_inference_ms=round(total_ms, 2),
            img_height=img_height,
            img_width=img_width,
            detections=detections,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic CPU FastAPI mock server for Grounded-SAM 2 latency testing."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--simulated-rtt-ms",
        type=float,
        default=0.0,
        help="Artificial server latency in milliseconds applied to POST /v1/segment (default: 0.0).",
    )
    parser.add_argument(
        "--jitter-ms",
        type=float,
        default=0.0,
        help="Optional +/- uniform jitter in milliseconds around --simulated-rtt-ms (default: 0.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for jitter (default: 42).")
    parser.add_argument(
        "--cache-json",
        type=Path,
        default=None,
        help="Optional pre-computed JSON cache mapping frame_stamp_ns -> list[Detection2D].",
    )
    parser.add_argument(
        "--bop-scene-dir",
        type=Path,
        default=None,
        help="Optional BOP YCB-V scene folder (with mask_visib/ and scene_gt.json) to serve cached masks.",
    )
    parser.add_argument(
        "--start-time-sec",
        type=float,
        default=1710000000.0,
        help="Epoch start timestamp used to align BOP frame indices (default: 1710000000.0).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Playback FPS used to align BOP frame indices (default: 30.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.simulated_rtt_ms < 0.0:
        raise ValueError("--simulated-rtt-ms must be >= 0")
    if args.jitter_ms < 0.0:
        raise ValueError("--jitter-ms must be >= 0")

    stamp_cache: dict[int, list[Detection2D]] = {}
    if args.cache_json is not None:
        stamp_cache = load_cache_json(args.cache_json)
    elif args.bop_scene_dir is not None:
        stamp_cache = load_bop_scene_masks(
            args.bop_scene_dir.resolve(),
            start_time_sec=args.start_time_sec,
            fps=args.fps,
        )

    config = MockServerConfig(
        simulated_rtt_ms=args.simulated_rtt_ms,
        jitter_ms=args.jitter_ms,
        seed=args.seed,
        cache_json=args.cache_json,
        bop_scene_dir=args.bop_scene_dir,
        start_time_sec=args.start_time_sec,
        fps=args.fps,
        stamp_cache=stamp_cache,
        sorted_stamps=sorted(stamp_cache.keys()),
    )
    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
