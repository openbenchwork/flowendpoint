"""Real Albumentations pipelines and vector-aware reference implementation.

The generic-mask path passes the 2-channel flow array to Albumentations as a
generic ``mask`` target. The real library moves that mask spatially using its
mask semantics (nearest interpolation) and does not alter vector component
values. The vector-aware path applies the same real Albumentations transforms
to the RGB frames, but transforms the flow field with explicit component sign,
scale and crop-origin operations.
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np


def build_albumentations_transform(spec: dict, which: str) -> A.BasicTransform:
    """Build one real Albumentations transform for T1 (which='t1') or T2."""
    family = spec["family"]
    if family == "identity":
        return A.NoOp(p=1)
    if family == "horizontal_flip":
        return A.HorizontalFlip(p=1)
    if family == "vertical_flip":
        return A.VerticalFlip(p=1)
    if family == "anisotropic_resize":
        return A.Resize(
            height=int(spec["output_height"]),
            width=int(spec["output_width"]),
            interpolation=cv2.INTER_NEAREST,
            p=1,
        )
    if family in ("independent_crop", "common_origin_crop"):
        op = spec["t1_op"] if which == "t1" else spec["t2_op"]
        return A.Crop(
            x_min=int(op["ox"]),
            y_min=int(op["oy"]),
            x_max=int(op["ox"] + spec["output_width"]),
            y_max=int(op["oy"] + spec["output_height"]),
            p=1,
        )
    raise ValueError(f"unsupported transform family: {family}")


def _apply_frames_real(
    frame0: np.ndarray, frame1: np.ndarray, spec: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Apply real Albumentations transforms to the frame pair."""
    family = spec["family"]
    if family == "identity":
        transform = build_albumentations_transform(spec, "t1")
        return (
            transform(image=frame0)["image"],
            transform(image=frame1)["image"],
        )
    if family in ("horizontal_flip", "vertical_flip", "anisotropic_resize", "common_origin_crop"):
        transform = build_albumentations_transform(spec, "t1")
        return (
            transform(image=frame0)["image"],
            transform(image=frame1)["image"],
        )
    if family == "independent_crop":
        t1 = build_albumentations_transform(spec, "t1")
        t2 = build_albumentations_transform(spec, "t2")
        return (
            t1(image=frame0)["image"],
            t2(image=frame1)["image"],
        )
    raise ValueError(f"unsupported transform family: {family}")


def apply_generic_mask_path(
    frame0: np.ndarray, frame1: np.ndarray, flow: np.ndarray, spec: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Real Albumentations generic-mask path (the deliberately naive path).

    T1 is applied to frame0 and the flow array as a generic ``mask`` target.
    T2 is applied to frame1. The mask target receives spatial resampling only;
    its vector component values are never sign-flipped, scaled or offset.
    """
    family = spec["family"]
    if family == "identity":
        t1 = build_albumentations_transform(spec, "t1")
        result0 = t1(image=frame0, mask=flow)
        result1 = t1(image=frame1)
        return result0["image"], result1["image"], result0["mask"]

    if family in ("horizontal_flip", "vertical_flip", "anisotropic_resize", "common_origin_crop"):
        t1 = build_albumentations_transform(spec, "t1")
        result0 = t1(image=frame0, mask=flow)
        result1 = t1(image=frame1)
        return result0["image"], result1["image"], result0["mask"]

    if family == "independent_crop":
        t1 = build_albumentations_transform(spec, "t1")
        t2 = build_albumentations_transform(spec, "t2")
        result0 = t1(image=frame0, mask=flow)
        result1 = t2(image=frame1)
        return result0["image"], result1["image"], result0["mask"]

    raise ValueError(f"unsupported transform family: {family}")


def transform_flow_vector_aware(flow: np.ndarray, spec: dict) -> np.ndarray:
    """Reference vector-aware flow transform with component adjustments."""
    family = spec["family"]
    if family == "identity":
        return flow.astype(np.float32, copy=True)

    if family == "horizontal_flip":
        out = np.flip(flow, axis=1).astype(np.float32, copy=True)
        out[..., 0] = -out[..., 0]
        return out

    if family == "vertical_flip":
        out = np.flip(flow, axis=0).astype(np.float32, copy=True)
        out[..., 1] = -out[..., 1]
        return out

    if family == "anisotropic_resize":
        in_h, in_w = flow.shape[:2]
        out_w = int(spec["output_width"])
        out_h = int(spec["output_height"])
        sx = out_w / in_w
        sy = out_h / in_h
        grid_x, grid_y = np.meshgrid(
            np.arange(out_w, dtype=np.float32),
            np.arange(out_h, dtype=np.float32),
        )
        map_x = ((grid_x + 0.5) / sx - 0.5).astype(np.float32)
        map_y = ((grid_y + 0.5) / sy - 0.5).astype(np.float32)
        flow_x = cv2.remap(
            flow[..., 0].astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        flow_y = cv2.remap(
            flow[..., 1].astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out = np.stack([flow_x * sx, flow_y * sy], axis=-1).astype(np.float32)
        return out

    if family in ("independent_crop", "common_origin_crop"):
        op1 = spec["t1_op"]
        op2 = spec["t2_op"]
        ox1, oy1 = int(op1["ox"]), int(op1["oy"])
        ox2, oy2 = int(op2["ox"]), int(op2["oy"])
        out_w = int(spec["output_width"])
        out_h = int(spec["output_height"])
        out = flow[oy1 : oy1 + out_h, ox1 : ox1 + out_w].astype(np.float32, copy=True)
        out[..., 0] = out[..., 0] + float(ox1 - ox2)
        out[..., 1] = out[..., 1] + float(oy1 - oy2)
        return out

    raise ValueError(f"unsupported transform family: {family}")


def apply_vector_aware_path(
    frame0: np.ndarray, frame1: np.ndarray, flow: np.ndarray, spec: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply real Albumentations frame transforms plus vector-aware flow."""
    out0, out1 = _apply_frames_real(frame0, frame1, spec)
    return out0, out1, transform_flow_vector_aware(flow, spec)
