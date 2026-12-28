# Methodology — flowendpoint v0.1.0

## Question and correctness condition

Optical flow associates each source pixel `p` with a displacement vector
`f(p)`, so its matching destination location is `p + f(p)`. If the source frame
receives geometric transform `T1` and the destination frame receives transform
`T2`, the transformed field must satisfy the endpoint condition

```
f'(T1(p)) = T2(p + f(p)) - T1(p).
```

A generic image/mask transform can move the field spatially while leaving its
component values unchanged. The resulting array can keep the expected shape,
dtype and plausible numeric range while failing this condition.

This repository tests that condition without a trained flow model, GPU, network
access at runtime, or secret/paid services.

## Pinned environment

- Python `3.12.13` (`.python-version`, `uv.lock`)
- `albumentations==2.0.8`
- `opencv-python-headless==4.11.0.86` (runtime OpenCV `4.11.0`)
- `numpy==2.2.6`

Direct dependencies are pinned in `pyproject.toml` and resolved transitive
dependencies are locked in `uv.lock`. All runs are CPU-only and offline at
runtime. The gate records actual package metadata versions in
`reports/evidence.json` under `environment`.

`albumentations==2.0.8` predates the 2.6.2 release described in the proposal as
introducing explicit displacement/vector-field support. `dir(albumentations)`
for the pinned release contains no displacement/flow/vector target names (see
`attribution` in `reports/evidence.json`). This experiment therefore compares
**generic-mask target misuse** (`mask=flow`) against an independent
**vector-aware reference path**. It does not test—and does not impugn—the
later Albumentations vector-field API.

## Deterministic fixtures

At seed 1729:

- **Coordinate-coded frame pair**, each `48x64` RGB `uint8`:
  `R = x`, `G = y`, `B = (67*frame_id + 3*x + 5*y) mod 256`, with
  `frame_id=0` for the source frame and `frame_id=1` for the destination
  frame. Nearest-neighbour transforms preserve these markers exactly; decoding
  checks both coordinates and the checksum.
- **Three nonzero affine displacement fields**, generated from the seed with
  all component magnitudes at least 1.5 px across the grid:
  `constant_translation`, `linear_axis` (opposite-sign vertical component) and
  `linear_cross` (cross-coordinate slopes). Coefficients are
  `[u0, ux, uy, v0, vx, vy]` with
  `u(x,y)=u0+ux*x+uy*y`, `v(x,y)=v0+vx*x+vy*y`; exact values are stored in
  `reports/evidence.json` under `fixture.fields`. The input flow tensor is
  `float32` `48x64x2` evaluated analytically on the source grid.

## Transformation families and paths

Each family is run with all three fields and both implementation paths
(`4 x 3 x 2 = 24` cases). Pixel-center coordinate convention is
`x' = (x + 0.5) * s - 0.5` for resize; flips use `W-1-x` / `H-1-y`; crops use
`x - ox`, `y - oy`.

| Family | Parameters | T1 component effect | Corrected recipe |
|---|---|---|---|
| `horizontal_flip` | 48x64 | spatially flip; negate x component | flip flow spatially, `(u',v')=(-u,v)` |
| `vertical_flip` | 48x64 | spatially flip; negate y component | flip flow spatially, `(u',v')=(u,-v)` |
| `anisotropic_resize` | 64x48 -> 192x240 (`sx=3`, `sy=5`) | bilinear sample at inverse center map; scale components | `(u',v')=(3u,5v)` |
| `independent_crop` | 52x36; frame0 origin `(8,6)`, frame1 origin `(3,4)` | crop flow to frame0 grid; add origin delta `(5,2)` | `(u',v')=(u+5,v+2)` |

The two paths share identical real Albumentations frame transforms (verified
byte-for-byte in `frames_identical_across_paths`):

1. **Generic-mask path (deliberately naive)**: calls real `albumentations==2.0.8`
   transforms with `mask=flow` (`A.HorizontalFlip`, `A.VerticalFlip`,
   `A.Resize(..., interpolation=cv2.INTER_NEAREST)`, `A.Crop`). Albumentations
   resamples the mask spatially using mask semantics and never applies vector
   component sign, scale or crop-origin offset operations.
2. **Vector-aware reference path**: applies the same real Albumentations
   transforms to the frames and transforms the flow with explicit component
   operations: flipped sign(s), `cv2.remap` bilinear inverse-center resampling
   with independent `(sx, sy)` component scaling, or crop plus origin delta.

Because the fields are affine and resize evaluation uses aligned pixel centers
(`qx=3p_x+1`, `qy=5p_y+2`), bilinear resampling is exact up to `float32`
roundoff, giving control errors around `1e-6` px rather than threshold-limited
numbers.

## Independent oracle and marker-verified evaluation

`src/flowendpoint/oracle.py` is a standalone analytic geometry module that
imports **only NumPy**. It computes `f(p)` and `T2(p+f(p)) - T1(p)` in closed
form and never calls any augmentation implementation, Albumentations, OpenCV,
or the vector-aware reference code. Independence is audited two ways:

- static AST audit of imports and forbidden references (`imports == ["numpy"]`);
- a subprocess probe that blocks imports of `albumentations`, `cv2` and the
  implementation modules before running the oracle and compares its output to
  the direct calculation.

A correspondence is valid only when:

- the source pixel `p` is inside the source grid;
- `T1(p)` is an integer output pixel in the output grid;
- the transformed frame0 coordinate marker at `T1(p)` decodes to exactly `p`
  with a valid checksum;
- the analytic endpoint `p+f(p)` is inside the destination frame;
- `T2(p+f(p))` is inside the output grid; and
- the transformed frame1 marker nearest the endpoint has a valid checksum and
  its coordinate is geometrically consistent with `T2` within
  `0.5*max(sx,sy)+0.75` px.

Endpoint error is `EPE = ||observed_flow - analytic_expected_flow||_2`. A
correspondence is "bad" when `EPE >= 1.0` px.

### Evaluation regions

- **Interior (declared for criteria)**: source pixel, analytic endpoint,
  output position and output grid are all at least 4 px from their frame
  boundaries (`margin_px=4`), and marker checks pass. This excludes
  out-of-bounds and interpolation-border correspondences.
- **Full in-bounds (kill probe)**: the same checks with `margin_px=0`, keeping
  only in-bounds correspondences. Any record that appears to fail on the full
  in-bounds set but passes in the interior is counted in
  `border_only_failures` (K1).

## Diagnosis and repair

For each of the 12 failing generic-mask cases, diagnosis applies five candidate
component operations to the observed generic-mask output:
`identity`, `negate_dx`, `negate_dy`, `scale_xy`, `offset_crop_origin` (with
the case's transform parameters for scale/origin). Each candidate is scored by
its maximum interior EPE against the independent oracle; the lowest-error
operation is reported as the diagnosis. The expected/violated operation labels
are pre-registered per family. `repair_max_epe` is the diagnosed candidate's
maximum interior EPE. Corrected pipeline recipes are checked into
`reports/evidence.json` and summarized in `reports/findings.md`.

## Extra controls and repeatability

Eight extra controls combine two control kinds, two paths and two fields
(`constant_translation`, `linear_axis`):

- **identity**: real `A.NoOp(p=1)` on frames plus identity flow; and
- **common-origin crop**: both frames/flow cropped at origin `(8,6)` to
  `50x34`, so the origin delta is zero.

A control is a false positive if its interior maximum EPE exceeds `0.001` px.
The full experiment core is executed twice independently; canonical JSON
(sorted keys, compact separators) is hashed for both runs and `repeat_equal`
requires byte-identical canonical serialization.

## Gate and kill checks

`experiments/check_gate.py` reads `reports/evidence.json` and recomputes every
observed value from raw per-case/per-control records using the frozen
thresholds in `GATE.md` and `src/flowendpoint/gate.py`; it emits
`reports/gate.json` with per-criterion
`{id, description, threshold, observed, passed}`, kill criteria with
`triggered`, and `all_success_passed`, `kill_triggered`, `gate_passed`.
No expected outcome is hardcoded in the checker.

- **K1**: `border_only_failures > 0` triggers.
- **K2**: any forbidden oracle import/reference or failed blocked-import dynamic
  probe contributes to `oracle_dependency_violations > 0`, which triggers.
- **K3**: any vector-aware control over `0.001` px or any supported fault
  family not diagnosed triggers.

## Bounded scope and limitations

- Only four deterministic geometric families and three synthetic affine fields
  on `64x48` frames are covered; random parameter sweeps, rotation/shear,
  nonlinear/occlusion flow, real video datasets and learned flow estimators are
  out of scope for v0.1.0.
- Frame markers use nearest-neighbour interpolation, including during resize;
  the vector-aware flow resize uses bilinear `cv2.remap`. Subpixel resampling
  of realistic non-affine fields would introduce interpolation error beyond the
  affine fixture error.
- Diagnosis covers a closed candidate operation set tied to the four families;
  it is not a general-purpose arbitrary-pipeline debugger.
- Pinned `albumentations==2.0.8` has no vector-field target API. Failures here
  are attributed to generic-mask misuse, not to a library defect or to the
  later 2.6.2 displacement support, which was not run.
- No external adoption or maintainer acceptance is part of the gate.

## Reproduction

```sh
uv sync --locked --python 3.12.13
uv run python -m flowendpoint gate --seed 1729 --report reports/gate.json
uv run python experiments/regenerate_reports.py
uv run python experiments/check_gate.py
uv run pytest
uv run ruff check .
uv build
```
