# Findings — flowendpoint v0.1.0

Deterministic run: `seed=1729`, checked-in `reports/evidence.json`, decision
`reports/gate.json`. Environment: Python 3.12.13,
`albumentations==2.0.8`, `opencv-python-headless==4.11.0.86` (OpenCV runtime
4.11.0), `numpy==2.2.6`. CPU-only, offline at runtime, no model weights.

## Gate result

`gate_passed = true`, `all_success_passed = true`, `kill_triggered = false`.

| ID | Criterion | Threshold | Observed | Passed |
|---|---|---|---|---|
| S1 | 4 families x 3 fields x 2 paths; valid interior correspondences | `cases == 24`, `min_valid_correspondences >= 256` | cases `24`; min valid `805` | yes |
| S2 | Detect 12 incorrect generic-target pipelines; >=1 px error on >=90% evaluated correspondences | `faults_detected == 12`, `min_bad_fraction >= 0.90` | detected `12`; min bad fraction `1.0` | yes |
| S3 | 12 vector-aware controls within tolerance on interior region | `control_cases == 12`, `control_max_epe <= 0.001` | controls `12`; max EPE `1.485e-06` px | yes |
| S4 | Correct operation diagnosis in 12 failing cases; corrected pipeline tolerance | `diagnosis_correct == 12`, `repair_max_epe <= 0.001` | correct `12`; repair max EPE `1.485e-06` px | yes |
| S5 | 8 identity/common-origin controls, no false alarms, identical repeat | `extra_controls == 8`, `false_positives == 0`, `repeat_equal == true` | controls `8`; false positives `0`; repeat equal `true` | yes |

Kill criteria:

| ID | Kill condition | Observed | Triggered |
|---|---|---|---|
| K1 | Any apparent failure disappears after excluding out-of-bounds/interpolation-border effects (`border_only_failures > 0`) | `border_only_failures=0`; apparent failures full `12`, interior `12` | no |
| K2 | Oracle needs implementation under test (`oracle_dependency_violations > 0`) | `0`; oracle imports only `numpy`; blocked-import dynamic probe passed | no |
| K3 | Valid vector-aware control over tolerance or supported fault family undiagnosable | controls over tolerance `0`; families diagnosed `4/4`; undiagnosed `0` | no |

Canonical repeat hashes (two independent executions):
`04cc3b04a9385efc739b6cf1eeb3ae5dfd778e8f375e71257b78ce1eeec21254`
for both `run1_canonical_sha256` and `run2_canonical_sha256`.

## Per-transform error report

All values are on the declared interior region (`margin_px=4`). Generic-mask
cases are the 12 deliberately incorrect pipelines; vector-aware cases are the
correct controls. `valid` is the number of marker-verified valid interior
correspondences (range over the three fields). Generic bad fraction is `1.0`
for every case; every evaluated generic correspondence has EPE >= 1 px.

| Transform | Generic valid (3 fields) | Generic max EPE (px) | Vector max EPE (px) | Diagnosis (all 3) | Repair max EPE (px) |
|---|---|---|---|---|---|
| `horizontal_flip` | 1872–1924 | 6.225–7.666 | <= 1.639e-07 | `negate_dx` (u -> -u) | <= 1.639e-07 |
| `vertical_flip` | 1872–1924 | 5.135–7.307 | <= 1.639e-07 | `negate_dy` (v -> -v) | <= 1.639e-07 |
| `anisotropic_resize` (sx=3, sy=5) | 1872–1924 | 12.009–16.471 | <= 1.485e-06 | `scale_xy` (u*3, v*5) | <= 1.485e-06 |
| `independent_crop` (origins (8,6)/(3,4)) | 805–910 | 5.385–5.385 | <= 6.788e-07 | `offset_crop_origin` (+5,+2) | <= 6.788e-07 |

Corrected pipeline recipes (also in `reports/evidence.json`):

- **Horizontal flip**: apply `HorizontalFlip` to both frames, flip flow
  spatially, then negate x: `(u', v') = (-u, v)`.
- **Vertical flip**: apply `VerticalFlip` to both frames, flip flow spatially,
  then negate y: `(u', v') = (u, -v)`.
- **Anisotropic resize**: resize both frames to 192x240 (`sx=3`, `sy=5`);
  bilinear-resample flow with the pixel-center inverse map and scale
  components independently: `(u', v') = (3u, 5v)`.
- **Independent crop**: crop frame0 at origin `(8,6)` and frame1 at `(3,4)` to
  52x36; crop flow to frame0's grid and add the origin delta:
  `(u', v') = (u + 5, v + 2)`.

Diagnosis was scored without using the family label to select the answer:
for each failing case all five candidate operations (`identity`, `negate_dx`,
`negate_dy`, `scale_xy`, `offset_crop_origin`) were applied to the observed
generic-mask output and scored by maximum interior EPE against the independent
oracle. In every case only the expected operation fell below `0.001` px (other
candidates remained >= 5.13 px or larger).

## Extra controls

Eight controls (4 identity `A.NoOp` + 4 common-origin crop at `(8,6)` to 50x34;
each control kind tested with both paths and fields `constant_translation` and
`linear_axis`) all passed with maximum interior EPE `1.639e-07` px, worst-case
`valid=836`, zero false positives. This separates correct same-origin generic
mask crop from the independent-crop origin bug: crop misuse appears only when
the paired frames receive different crop origins.

## Attribution: generic-mask misuse vs library vector-field support

The failures above are **generic-mask target misuse**. Passing flow as
`mask=flow` to `albumentations==2.0.8` makes the real library apply spatial mask
semantics (including nearest resampling) while leaving vector components
unchanged. The real library is not malfunctioning here; it was never asked to
treat the array as a displacement field. `dir(albumentations)` for pinned 2.0.8
contains no displacement/flow/vector target names and
`tested_library_vector_field_path=false`. The proposal notes that
Albumentations 2.6.2 introduces explicit displacement/vector-field support;
this experiment does not install or test 2.6.2 and does not claim a defect in
that API.

The vector-aware reference path shares the same real Albumentations frame
transforms (all 24 cases have `frames_identical_across_paths=true`) and differs
only by explicit component operations. Marker checks substantiate the geometry:
all in-scope candidate source markers decoded exactly, and destination markers
were checksum/geometry consistent, leaving 805–1924 valid interior
correspondences per case.

## Border and oracle kill checks

- **Border exclusion (K1)**: with `margin_px=0`, the 12 generic cases still
  fail and the 12 vector cases plus 8 controls still pass; no failure is
  border/interpolation-only. `border_only_failures=0`.
- **Oracle independence (K2)**: `src/flowendpoint/oracle.py` imports only
  `numpy`; AST audit found no forbidden imports/references, and a subprocess
  that blocked `albumentations`, `cv2`, and implementation modules produced
  identical expected-flow values. `oracle_dependency_violations=0`.
- **Control/fault coverage (K3)**: all 12 vector controls within tolerance and
  all four fault families diagnosed.

## Prior art and honesty

Closest prior art from the proposal (verified links as provided there):

- RAFT augmentation (`core/utils/augmentor.py`) explicitly rescales flow and
  changes signs on flips:
  https://raw.githubusercontent.com/princeton-vl/RAFT/master/core/utils/augmentor.py
- `flow-transforms-pytorch` provides optical-flow-specific augmentation:
  https://github.com/hmorimitsu/flow-transforms-pytorch
- Albumentations additional-targets guide:
  https://albumentations.ai/docs/4-advanced-guides/additional-targets/
- Albumentations 2.6.2 release (advertised displacement/vector-field support):
  https://albumentations.ai/docs/releases/2.6.2
- `cv-stuttgart/flow_library` flow handling/visualization/error utilities:
  https://github.com/cv-stuttgart/flow_library

Correct optical-flow augmentation math is well established. The proposal's
bounded search log (2026-12-28) did not reveal an existing independent
augmentation endpoint verifier covering arbitrary user transforms and
separately transformed source/destination frames; that novelty assessment is
**candidate; not maintainer-confirmed**, and no claim is made that no
equivalent tool exists.

## What was and was not run

Ran locally on CPU: 24 main cases (4 families x 3 fields x 2 paths), 8 extra
controls, two full canonical executions, real pinned Albumentations/OpenCV
generic-mask and frame transforms, analytic oracle audit, and automated gate.
Not run: learned or classical flow estimators, real video/image datasets,
rotation/shear/nonlinear/occlusion flows, random parameter sweeps,
Albumentations 2.6.2 vector-field targets, GPUs, paid APIs, network runtime,
listeners/services, or external adoption measurements.
