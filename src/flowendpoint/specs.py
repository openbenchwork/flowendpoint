"""Deterministic fixtures, transform specifications, and correction recipes."""

from __future__ import annotations

import numpy as np

SOURCE_HEIGHT = 48
SOURCE_WIDTH = 64

# Eight-pixel-independent region: source, endpoint and output margins are 4 px.
INTERIOR_MARGIN = 4
ENDPOINT_TOLERANCE = 0.001
FAULT_BAD_EPE = 1.0
FAULT_BAD_FRACTION = 0.90

PATH_GENERIC = "generic_mask"
PATH_VECTOR = "vector_aware"
PATHS = (PATH_GENERIC, PATH_VECTOR)
TRANSFORM_FAMILIES = (
    "horizontal_flip",
    "vertical_flip",
    "anisotropic_resize",
    "independent_crop",
)


def make_fields(seed: int) -> list[dict]:
    """Generate three nonzero affine displacement fields from the seed.

    All magnitudes stay well above 0.5 px over the 64x48 grid so a missing sign
    flip or isotropic/anisotropic component operation is far above one pixel.
    Coefficients are [u0, ux, uy, v0, vx, vy] in absolute pixel coordinates:
        u(x, y) = u0 + ux*x + uy*y
        v(x, y) = v0 + vx*x + vy*y
    """
    rng = np.random.default_rng(seed)

    u_const = 3.3 + float(rng.uniform(-0.20, 0.20))
    v_const = 2.7 + float(rng.uniform(-0.20, 0.20))
    field_constant = [u_const, 0.0, 0.0, v_const, 0.0, 0.0]

    u0_diag = 3.4 + float(rng.uniform(-0.20, 0.20))
    ux_diag = 0.020 + float(rng.uniform(-0.003, 0.003))
    v0_diag = -(3.2 + float(rng.uniform(-0.20, 0.20)))
    vy_diag = -(0.014 + float(rng.uniform(-0.003, 0.003)))
    field_diag = [
        u0_diag - ux_diag * 31.5,
        ux_diag,
        0.0,
        v0_diag - vy_diag * 23.5,
        0.0,
        vy_diag,
    ]

    sign_uy = 1.0 if float(rng.random()) < 0.5 else -1.0
    sign_vx = 1.0 if float(rng.random()) < 0.5 else -1.0
    u0_cross = 3.1 + float(rng.uniform(-0.20, 0.20))
    uy_cross = sign_uy * (0.012 + float(rng.uniform(0.0, 0.006)))
    v0_cross = 2.6 + float(rng.uniform(-0.20, 0.20))
    vx_cross = sign_vx * (0.010 + float(rng.uniform(0.0, 0.006)))
    field_cross = [
        u0_cross,
        0.0,
        uy_cross,
        v0_cross - vx_cross * 31.5,
        vx_cross,
        0.0,
    ]

    return [
        {
            "name": "constant_translation",
            "description": "affine constant displacement (nonzero dx, dy)",
            "coeffs": [float(value) for value in field_constant],
        },
        {
            "name": "linear_axis",
            "description": "axis-dependent linear displacement with opposite vertical sign",
            "coeffs": [float(value) for value in field_diag],
        },
        {
            "name": "linear_cross",
            "description": "cross-coordinate linear displacement with seeded slopes",
            "coeffs": [float(value) for value in field_cross],
        },
    ]


def make_transform_specs() -> list[dict]:
    """Return the four pre-registered transformation families."""
    return [
        {
            "family": "horizontal_flip",
            "kind": "flip",
            "t1_op": {"kind": "flip", "axis": "horizontal", "width": SOURCE_WIDTH},
            "t2_op": {"kind": "flip", "axis": "horizontal", "width": SOURCE_WIDTH},
            "output_width": SOURCE_WIDTH,
            "output_height": SOURCE_HEIGHT,
            "expected_operation": "negate_dx",
            "violated_operation": "horizontal displacement sign negation (u -> -u)",
            "recipe": (
                "Apply HorizontalFlip to both frames and flip flow spatially; "
                "negate the x component after flipping: (u', v') = (-u, v)."
            ),
        },
        {
            "family": "vertical_flip",
            "kind": "flip",
            "t1_op": {"kind": "flip", "axis": "vertical", "height": SOURCE_HEIGHT},
            "t2_op": {"kind": "flip", "axis": "vertical", "height": SOURCE_HEIGHT},
            "output_width": SOURCE_WIDTH,
            "output_height": SOURCE_HEIGHT,
            "expected_operation": "negate_dy",
            "violated_operation": "vertical displacement sign negation (v -> -v)",
            "recipe": (
                "Apply VerticalFlip to both frames and flip flow spatially; "
                "negate the y component after flipping: (u', v') = (u, -v)."
            ),
        },
        {
            "family": "anisotropic_resize",
            "kind": "resize",
            "t1_op": {"kind": "resize", "sx": 3.0, "sy": 5.0},
            "t2_op": {"kind": "resize", "sx": 3.0, "sy": 5.0},
            "output_width": SOURCE_WIDTH * 3,
            "output_height": SOURCE_HEIGHT * 5,
            "expected_operation": "scale_xy",
            "violated_operation": "per-axis displacement scaling (u*sx, v*sy)",
            "recipe": (
                "Resize both frames to 192x240 (sx=3, sy=5); resample flow with "
                "bilinear interpolation using the pixel-center inverse map and "
                "scale components independently: (u', v') = (3u, 5v)."
            ),
        },
        {
            "family": "independent_crop",
            "kind": "crop",
            "t1_op": {"kind": "crop", "ox": 8, "oy": 6},
            "t2_op": {"kind": "crop", "ox": 3, "oy": 4},
            "output_width": 52,
            "output_height": 36,
            "expected_operation": "offset_crop_origin",
            "violated_operation": "crop-origin offset adjustment (f + (o1 - o2))",
            "recipe": (
                "Crop frame0 at origin (8, 6) and frame1 at origin (3, 4) with "
                "52x36 output; crop flow to frame0's grid and add the origin delta "
                "(8-3, 6-4) = (5, 2): (u', v') = (u + 5, v + 2)."
            ),
        },
    ]


def make_extra_control_specs() -> list[dict]:
    """Return identity and common-origin crop control transform specs."""
    identity = {
        "family": "identity",
        "kind": "identity",
        "t1_op": {"kind": "identity"},
        "t2_op": {"kind": "identity"},
        "output_width": SOURCE_WIDTH,
        "output_height": SOURCE_HEIGHT,
        "expected_operation": "identity",
        "violated_operation": "none (identity control)",
        "recipe": "Apply NoOp to both frames and leave flow unchanged.",
    }
    common_crop = {
        "family": "common_origin_crop",
        "kind": "crop",
        "t1_op": {"kind": "crop", "ox": 8, "oy": 6},
        "t2_op": {"kind": "crop", "ox": 8, "oy": 6},
        "output_width": 50,
        "output_height": 34,
        "expected_operation": "identity",
        "violated_operation": "none (same crop origin on both frames)",
        "recipe": (
            "Crop both frames and flow with the same origin (8, 6) and 50x34 "
            "output; no component offset is needed because o1 - o2 = (0, 0)."
        ),
    }
    return [identity, common_crop]
