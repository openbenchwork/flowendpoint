"""Independent analytic geometry oracle for optical-flow endpoints.

This module intentionally imports only NumPy. It must never call the
augmentation implementations under test (Albumentations wrappers, generic-mask
path, or vector-aware reference path). The gate audits this independence.

Conventions:
- Pixel coordinates are integer indices (x, y) with x in [0, width-1] and
  y in [0, height-1].
- A displacement field f(p) = (u, v) maps source pixel p to endpoint p + f(p).
- A geometric operation T maps continuous pixel coordinates to output
  coordinates. For flips: x' = (W - 1) - x; for crops: x' = x - ox; for resize:
  x' = (x + 0.5) * sx - 0.5, matching OpenCV pixel-center scaling.
- Expected transformed displacement at T1(p) is T2(p + f(p)) - T1(p).
"""

import numpy as np


def field_displacement(coeffs, x, y):
    """Evaluate affine displacement coefficients [u0, ux, uy, v0, vx, vy]."""
    u0, ux, uy, v0, vx, vy = coeffs
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u = u0 + ux * x_arr + uy * y_arr
    v = v0 + vx * x_arr + vy * y_arr
    return u, v


def transform_point(op, x, y):
    """Apply one analytic geometric operation to continuous coordinates."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    kind = op["kind"]
    if kind == "flip":
        if op["axis"] == "horizontal":
            return (float(op["width"]) - 1.0) - x_arr, y_arr
        if op["axis"] == "vertical":
            return x_arr, (float(op["height"]) - 1.0) - y_arr
        raise ValueError(f"unknown flip axis: {op['axis']}")
    if kind == "resize":
        return (x_arr + 0.5) * float(op["sx"]) - 0.5, (
            y_arr + 0.5
        ) * float(op["sy"]) - 0.5
    if kind == "crop":
        return x_arr - float(op["ox"]), y_arr - float(op["oy"])
    if kind == "identity":
        return x_arr, y_arr
    raise ValueError(f"unknown op kind: {kind}")


def expected_flow(coeffs, t1_op, t2_op, px, py):
    """Return expected transformed displacement at T1(p) for source pixel p."""
    u, v = field_displacement(coeffs, px, py)
    ex = np.asarray(px, dtype=np.float64) + u
    ey = np.asarray(py, dtype=np.float64) + v
    x1, y1 = transform_point(t1_op, px, py)
    x2, y2 = transform_point(t2_op, ex, ey)
    return x2 - x1, y2 - y1
