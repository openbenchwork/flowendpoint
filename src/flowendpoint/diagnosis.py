"""Fault diagnosis: identify the missing vector component operation."""

from __future__ import annotations

import numpy as np

from .evaluation import evaluate_flow_array
from .specs import ENDPOINT_TOLERANCE, INTERIOR_MARGIN

CANDIDATE_OPERATIONS = (
    "identity",
    "negate_dx",
    "negate_dy",
    "scale_xy",
    "offset_crop_origin",
)

OPERATION_DESCRIPTIONS = {
    "identity": "no component change",
    "negate_dx": "negate horizontal displacement component (u -> -u)",
    "negate_dy": "negate vertical displacement component (v -> -v)",
    "scale_xy": "scale components independently by resize factors (sx, sy)",
    "offset_crop_origin": "add crop origin delta (o1 - o2) to components",
}


def apply_candidate_operation(flow: np.ndarray, operation: str, spec: dict) -> np.ndarray:
    """Apply a candidate component correction to a spatially transformed flow."""
    out = flow.astype(np.float32, copy=True)
    if operation == "identity":
        return out
    if operation == "negate_dx":
        out[..., 0] = -out[..., 0]
        return out
    if operation == "negate_dy":
        out[..., 1] = -out[..., 1]
        return out
    if operation == "scale_xy":
        if spec["t1_op"]["kind"] == "resize":
            sx = float(spec["t1_op"]["sx"])
            sy = float(spec["t1_op"]["sy"])
        else:
            sx = 1.0
            sy = 1.0
        out[..., 0] = out[..., 0] * sx
        out[..., 1] = out[..., 1] * sy
        return out
    if operation == "offset_crop_origin":
        if spec["t1_op"]["kind"] == "crop":
            dx = float(spec["t1_op"]["ox"] - spec["t2_op"]["ox"])
            dy = float(spec["t1_op"]["oy"] - spec["t2_op"]["oy"])
        else:
            dx = 0.0
            dy = 0.0
        out[..., 0] = out[..., 0] + dx
        out[..., 1] = out[..., 1] + dy
        return out
    raise ValueError(f"unknown candidate operation: {operation}")


def diagnose_generic_case(
    flow_out: np.ndarray,
    frame0_out: np.ndarray,
    frame1_out: np.ndarray,
    spec: dict,
    coeffs: list[float] | tuple[float, ...],
) -> dict:
    """Score candidate component corrections against the independent oracle.

    The diagnosis does not inspect the transform family name to pick a fix:
    it applies each candidate component operation to the observed generic-mask
    output and selects the one that minimizes interior maximum endpoint error
    measured by the analytic oracle.
    """
    candidate_max_epe: dict[str, float] = {}
    for operation in CANDIDATE_OPERATIONS:
        corrected = apply_candidate_operation(flow_out, operation, spec)
        metrics = evaluate_flow_array(
            corrected,
            frame0_out,
            frame1_out,
            spec,
            coeffs,
            margin=INTERIOR_MARGIN,
        )
        candidate_max_epe[operation] = float(metrics["max_epe"])

    diagnosed_operation = min(
        CANDIDATE_OPERATIONS,
        key=lambda name: (candidate_max_epe[name], CANDIDATE_OPERATIONS.index(name)),
    )
    expected_operation = spec["expected_operation"]
    repair_max_epe = float(candidate_max_epe[diagnosed_operation])
    return {
        "diagnosed_operation": diagnosed_operation,
        "diagnosed_description": OPERATION_DESCRIPTIONS[diagnosed_operation],
        "expected_operation": expected_operation,
        "violated_operation": spec["violated_operation"],
        "diagnosis_correct": diagnosed_operation == expected_operation,
        "repair_max_epe": repair_max_epe,
        "repair_within_tolerance": repair_max_epe <= ENDPOINT_TOLERANCE,
        "candidate_max_epe": candidate_max_epe,
    }
