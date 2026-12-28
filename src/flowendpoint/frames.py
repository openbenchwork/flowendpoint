"""Coordinate-coded frame-pair fixtures."""

from __future__ import annotations

import numpy as np

from .oracle import field_displacement
from .specs import SOURCE_HEIGHT, SOURCE_WIDTH


def encode_coordinate_frame(
    frame_id: int, height: int = SOURCE_HEIGHT, width: int = SOURCE_WIDTH
) -> np.ndarray:
    """Encode integer pixel coordinates in RGB channels with a checksum.

    R = x, G = y, B = (67*frame_id + 3*x + 5*y) mod 256.
    Nearest-neighbour geometric transforms preserve these markers exactly.
    """
    y_idx, x_idx = np.mgrid[0:height, 0:width]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = x_idx.astype(np.uint8)
    frame[..., 1] = y_idx.astype(np.uint8)
    frame[..., 2] = ((67 * frame_id + 3 * x_idx + 5 * y_idx) % 256).astype(np.uint8)
    return frame


def make_coordinate_frames(
    height: int = SOURCE_HEIGHT, width: int = SOURCE_WIDTH
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 64x48 coordinate-coded source and destination frame pair."""
    return (
        encode_coordinate_frame(0, height=height, width=width),
        encode_coordinate_frame(1, height=height, width=width),
    )


def decode_coordinate_frame(
    frame: np.ndarray, frame_id: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode x, y and checksum-valid flags from an augmented frame."""
    x_dec = frame[..., 0].astype(np.int64)
    y_dec = frame[..., 1].astype(np.int64)
    expected_b = (67 * frame_id + 3 * x_dec + 5 * y_dec) % 256
    checksum_ok = frame[..., 2].astype(np.int64) == expected_b
    return x_dec, y_dec, checksum_ok


def make_flow_array(
    coeffs: list[float] | tuple[float, ...],
    height: int = SOURCE_HEIGHT,
    width: int = SOURCE_WIDTH,
) -> np.ndarray:
    """Evaluate the analytic displacement field on the 64x48 source grid."""
    y_idx, x_idx = np.mgrid[0:height, 0:width]
    u, v = field_displacement(coeffs, x_idx, y_idx)
    return np.stack([u, v], axis=-1).astype(np.float32)
