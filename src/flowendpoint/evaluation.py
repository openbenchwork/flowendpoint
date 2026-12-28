"""Endpoint-error evaluation on marker-verified interior correspondences."""

from __future__ import annotations

import numpy as np

from . import oracle
from .frames import decode_coordinate_frame
from .specs import (
    ENDPOINT_TOLERANCE,
    FAULT_BAD_EPE,
    FAULT_BAD_FRACTION,
    INTERIOR_MARGIN,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
)


def _t2_scale(op: dict) -> float:
    if op["kind"] == "resize":
        return max(float(op["sx"]), float(op["sy"]))
    return 1.0


def evaluation_mask(
    spec: dict,
    frame0_out: np.ndarray,
    frame1_out: np.ndarray,
    coeffs: list[float] | tuple[float, ...],
    margin: int,
) -> dict:
    """Compute analytic expected vectors and valid correspondences.

    A correspondence is valid when:
    - T1(p) is an integer output pixel inside the output bounds/margin;
    - the transformed frame0 coordinate marker at T1(p) decodes back to p;
    - p lies inside the source bounds/margin;
    - the analytic endpoint p + f(p) lies inside the destination frame
      bounds/margin and T2(p + f(p)) lies inside the output bounds/margin;
    - the transformed frame1 coordinate marker near T2(p + f(p)) is
      checksum-valid and geometrically consistent with T2.
    """
    if frame0_out.shape[:2] != frame1_out.shape[:2]:
        raise ValueError("transformed frame pair shapes differ")
    out_h, out_w = frame0_out.shape[:2]
    if (out_h, out_w) != (int(spec["output_height"]), int(spec["output_width"])):
        raise ValueError("transformed frames do not match spec output dimensions")

    py, px = np.mgrid[0:SOURCE_HEIGHT, 0:SOURCE_WIDTH]
    qx_f, qy_f = oracle.transform_point(spec["t1_op"], px, py)
    qx = np.rint(qx_f).astype(np.int64)
    qy = np.rint(qy_f).astype(np.int64)
    integer_ok = (np.abs(qx_f - qx) < 1e-6) & (np.abs(qy_f - qy) < 1e-6)

    q_in_bounds = (
        (qx >= 0) & (qx < out_w) & (qy >= 0) & (qy < out_h) & integer_ok
    )
    qxc = np.clip(qx, 0, out_w - 1)
    qyc = np.clip(qy, 0, out_h - 1)

    dec_x, dec_y, checksum0 = decode_coordinate_frame(frame0_out, frame_id=0)
    marker0_ok = (
        q_in_bounds
        & checksum0[qyc, qxc]
        & (dec_x[qyc, qxc] == px)
        & (dec_y[qyc, qxc] == py)
    )

    u, v = oracle.field_displacement(coeffs, px, py)
    ex = px.astype(np.float64) + u
    ey = py.astype(np.float64) + v

    source_ok = (
        (px >= margin)
        & (px <= SOURCE_WIDTH - 1 - margin)
        & (py >= margin)
        & (py <= SOURCE_HEIGHT - 1 - margin)
    )
    q_margin_ok = (
        (qx >= margin)
        & (qx <= out_w - 1 - margin)
        & (qy >= margin)
        & (qy <= out_h - 1 - margin)
    )
    endpoint_in_dest = (
        (ex >= margin)
        & (ex <= SOURCE_WIDTH - 1 - margin)
        & (ey >= margin)
        & (ey <= SOURCE_HEIGHT - 1 - margin)
    )

    e2x, e2y = oracle.transform_point(spec["t2_op"], ex, ey)
    endpoint_out = (
        (e2x >= margin)
        & (e2x <= out_w - 1 - margin)
        & (e2y >= margin)
        & (e2y <= out_h - 1 - margin)
    )

    rx = np.clip(np.rint(e2x).astype(np.int64), 0, out_w - 1)
    ry = np.clip(np.rint(e2y).astype(np.int64), 0, out_h - 1)
    dec1_x, dec1_y, checksum1 = decode_coordinate_frame(frame1_out, frame_id=1)
    kx = dec1_x[ry, rx]
    ky = dec1_y[ry, rx]
    t2kx, t2ky = oracle.transform_point(spec["t2_op"], kx, ky)
    marker_distance = np.sqrt((t2kx - e2x) ** 2 + (t2ky - e2y) ** 2)
    marker_tol = 0.5 * _t2_scale(spec["t2_op"]) + 0.75
    marker1_ok = (
        checksum1[ry, rx]
        & (marker_distance <= marker_tol)
        & endpoint_out
    )

    candidate_scope = q_in_bounds & source_ok & q_margin_ok & endpoint_in_dest
    valid = candidate_scope & marker0_ok & marker1_ok

    expected_x, expected_y = oracle.expected_flow(
        coeffs, spec["t1_op"], spec["t2_op"], px, py
    )
    expected = np.stack([expected_x, expected_y], axis=-1)[valid]
    return {
        "valid": valid,
        "qx": qx,
        "qy": qy,
        "expected": expected,
        "candidate_correspondences": int(candidate_scope.sum()),
        "source_marker_matched": int((candidate_scope & marker0_ok).sum()),
        "destination_marker_matched": int((candidate_scope & marker1_ok).sum()),
    }


def evaluate_flow_array(
    flow_out: np.ndarray,
    frame0_out: np.ndarray,
    frame1_out: np.ndarray,
    spec: dict,
    coeffs: list[float] | tuple[float, ...],
    margin: int = INTERIOR_MARGIN,
) -> dict:
    """Measure endpoint error (EPE) for one transformed flow array."""
    mask_info = evaluation_mask(spec, frame0_out, frame1_out, coeffs, margin=margin)
    valid = mask_info["valid"]
    count = int(valid.sum())
    if count == 0:
        raise ValueError(f"no valid correspondences for {spec['family']} margin={margin}")
    qx = mask_info["qx"][valid]
    qy = mask_info["qy"][valid]
    observed = flow_out[qy, qx].astype(np.float64)
    expected = mask_info["expected"]
    epe = np.sqrt(np.sum((observed - expected) ** 2, axis=-1))
    bad_count = int(np.sum(epe >= FAULT_BAD_EPE))
    return {
        "valid_correspondences": count,
        "candidate_correspondences": mask_info["candidate_correspondences"],
        "source_marker_matched": mask_info["source_marker_matched"],
        "destination_marker_matched": mask_info["destination_marker_matched"],
        "max_epe": float(epe.max()),
        "mean_epe": float(epe.mean()),
        "p95_epe": float(np.percentile(epe, 95.0)),
        "bad_correspondences": bad_count,
        "bad_fraction": float(bad_count / count),
        "margin_px": int(margin),
    }


__all__ = [
    "ENDPOINT_TOLERANCE",
    "FAULT_BAD_EPE",
    "FAULT_BAD_FRACTION",
    "evaluate_flow_array",
    "evaluation_mask",
]
