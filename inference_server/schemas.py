"""Pydantic wire schemas and COCO compressed RLE helpers for WAN segmentation.

Zero ROS 2 dependencies: shared by the local deterministic CPU mock server and
remote GPU Grounded-SAM 2 inference server (SPEC.md Section 7.1).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator


class RLEMask(BaseModel):
    """COCO-format compressed run-length encoded 2D binary mask."""

    size: tuple[int, int] = Field(
        ...,
        description="Mask dimensions as [height, width].",
    )
    counts: str = Field(
        ...,
        description="COCO compressed ASCII RLE string (column-major / Fortran order).",
    )

    @field_validator("size")
    @classmethod
    def _validate_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        height, width = value
        if height <= 0 or width <= 0:
            raise ValueError(f"Mask size must be positive, got {value}")
        return value


class Detection2D(BaseModel):
    """Single 2D grounded detection and instance segmentation mask."""

    class_name: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: tuple[float, float, float, float] = Field(
        ...,
        description="Axis-aligned bounding box [x1, y1, x2, y2] in pixel coordinates.",
    )
    rle_mask: RLEMask

    @field_validator("bbox_xyxy")
    @classmethod
    def _validate_bbox(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = value
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bbox_xyxy ordering: {value}")
        return value


class SegmentRequestJSON(BaseModel):
    """Optional JSON+base64 request body for POST /v1/segment."""

    frame_stamp_ns: int = Field(..., ge=0)
    frame_id: str = Field(default="camera_color_optical_frame", min_length=1)
    text_prompt: str = Field(..., min_length=1)
    box_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    text_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    image_jpeg_b64: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded JPEG RGB image bytes.",
    )


class SegmentResponse(BaseModel):
    """Response payload for POST /v1/segment (SPEC.md Section 7.1)."""

    frame_stamp_ns: int = Field(..., ge=0)
    frame_id: str = Field(..., min_length=1)
    server_inference_ms: float = Field(..., ge=0.0)
    img_height: int = Field(..., gt=0)
    img_width: int = Field(..., gt=0)
    detections: list[Detection2D] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response payload for GET /v1/health."""

    status: Literal["healthy"] = "healthy"
    mode: str = Field(default="mock")
    simulated_rtt_ms: float = Field(default=0.0, ge=0.0)
    jitter_ms: float = Field(default=0.0, ge=0.0)
    cached_frames: int = Field(default=0, ge=0)


def encode_binary_mask_rle(mask: np.ndarray) -> RLEMask:
    """Encode a 2D boolean/uint8 mask into standard COCO compressed ASCII RLE.

    Compatible with `pycocotools.mask.decode` without requiring C extensions.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask array, got shape {mask.shape}")
    height, width = int(mask.shape[0]), int(mask.shape[1])
    flat = np.asfortranarray(mask != 0).ravel(order="F")

    if flat.size == 0:
        return RLEMask(size=(height, width), counts="")

    # Compute alternating run lengths starting with background (0) run.
    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    run_starts = np.concatenate(([0], change_idx))
    run_ends = np.concatenate((change_idx, [flat.size]))
    runs = (run_ends - run_starts).tolist()
    if bool(flat[0]):
        runs.insert(0, 0)

    # COCO maskApi.c rleToString: 5-bit signed LEB128 delta coding + ASCII '0' (48).
    chars: list[str] = []
    for idx, run_len in enumerate(runs):
        x = int(run_len)
        if idx > 2:
            x -= int(runs[idx - 2])
        while True:
            chunk = x & 0x1F
            x >>= 5
            more = (x != -1) if (chunk & 0x10) else (x != 0)
            if more:
                chunk |= 0x20
            chars.append(chr(chunk + 48))
            if not more:
                break

    return RLEMask(size=(height, width), counts="".join(chars))


def decode_binary_mask_rle(rle: RLEMask) -> np.ndarray:
    """Decode a COCO compressed ASCII RLEMask back into a (H, W) uint8 binary mask."""
    height, width = rle.size
    counts_str = rle.counts
    runs: list[int] = []

    p = 0
    n = len(counts_str)
    while p < n:
        x = 0
        shift = 0
        more = True
        while more:
            c = ord(counts_str[p]) - 48
            x |= (c & 0x1F) << shift
            more = bool(c & 0x20)
            p += 1
            shift += 5
            if not more and (c & 0x10):
                x |= -1 << shift
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)

    flat = np.zeros(height * width, dtype=np.uint8)
    pos = 0
    val = 0
    for run_len in runs:
        if val == 1 and run_len > 0:
            flat[pos : pos + run_len] = 1
        pos += run_len
        val ^= 1

    return flat.reshape((height, width), order="F")
