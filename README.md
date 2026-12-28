# flowendpoint

Independent endpoint-geometry verifier for optical-flow labels under geometric
image augmentation. It passes synthetic coordinate-coded frame pairs and
displacement fields through real augmentation paths and detects when flow
vectors no longer point from a transformed source pixel to its transformed
analytic endpoint.

Repository: <https://github.com/openbenchwork/flowendpoint> · License:
Apache-2.0 · Version: `v0.1.0`

## Gate snapshot (seed 1729)

Pre-registered philosophy and frozen thresholds: [`GATE.md`](GATE.md). Automated
decision from checked-in raw evidence: [`reports/gate.json`](reports/gate.json).
Narrative: [`reports/findings.md`](reports/findings.md).

**`gate_passed = true`**, `all_success_passed = true`, `kill_triggered = false`

| Criterion | Threshold | Observed |
|---|---|---|
| S1 cases / valid interior correspondences | `cases == 24`, `min_valid >= 256` | `cases=24`, `min_valid=805` |
| S2 incorrect generic pipelines detected | `faults_detected == 12`, `min_bad_fraction >= 0.90` | `12`, `1.0` |
| S3 vector-aware controls max EPE | `control_cases == 12`, `<= 0.001` px | `12`, `1.485e-06` px |
| S4 diagnosis / repaired max EPE | `diagnosis_correct == 12`, `<= 0.001` px | `12`, `1.485e-06` px |
| S5 extra controls / false alarms / repeat | `8`, `0`, `repeat_equal == true` | `8`, `0`, `true` |

Kill criteria: **not triggered** — K1 `border_only_failures=0` (12 apparent
failures on both full and interior sets); K2 `oracle_dependency_violations=0`
(oracle imports only NumPy, blocked-import dynamic probe passed); K3
`control_over_tolerance=0`, `diagnosed_fault_families=4/4`.

Pinned environment actually used: Python `3.12.13`,
`albumentations==2.0.8`, `opencv-python-headless==4.11.0.86` (runtime OpenCV
`4.11.0`), `numpy==2.2.6`.

### What ran and what did not

Ran locally on CPU, offline at runtime: deterministic `64x48` coordinate-coded
frame pairs; three nonzero affine displacement fields seeded by `--seed 1729`;
four transformation families (`horizontal_flip`, `vertical_flip`,
`anisotropic_resize` 64x48->192x240 with `sx=3, sy=5`, `independent_crop`
origins `(8,6)`/`(3,4)` to 52x36); real Albumentations generic-mask path
(`mask=flow`) vs vector-aware reference path; 24 main cases, 8 extra controls
(identity + common-origin crop), two canonical repeat executions, and
marker-verified analytic-oracle evaluation.

Not run: learned/classical flow estimators, real video datasets, rotation,
shear, nonlinear/occlusion fields, Albumentations 2.6.2 vector-field targets,
GPUs, paid APIs, network at runtime, model weights, services/listeners, or
external adoption measurements.

## Findings in brief

1. Passing flow as a generic Albumentations mask (`mask=flow`) silently moves
   vectors spatially while leaving components unchanged. Across all three
   nonzero fields and four transforms, **100%** of evaluated generic-mask
   correspondences had at least 1 px endpoint error (max EPE 5.135–16.471 px),
   although shapes and dtypes looked valid.
2. The vector-aware reference path reduced maximum interior EPE to
   **1.485e-06 px** across all 12 controls; correcting the diagnosed component
   operation repaired all 12 generic cases to the same tolerance.
3. Diagnosis identified the missing component operation in **12/12** cases:
   x sign negation (horizontal flip), y sign negation (vertical flip),
   per-axis scaling (anisotropic resize), and crop-origin offset (independent
   crop). Every family was 3/3 corrected with only the expected candidate
   below tolerance.
4. **Attribution**: these are generic-mask-target misuse failures, not a
   library defect. Pinned `albumentations==2.0.8` exposes no displacement/flow/
   vector-field target API in `dir(albumentations)`; later advertised 2.6.2
   vector-field support was not installed or tested.
5. **Border exclusion**: keeping only interior correspondences (4 px margin
   plus marker validation) did not remove any failure (`border_only_failures=0`;
   12 failures full and interior). Eight identity/common-origin controls had
   zero false positives (max EPE `1.639e-07` px).

## Quick start

Requires `uv` (uses the pinned Python in `.python-version` and `uv.lock`):

```sh
uv sync --locked --python 3.12.13
uv run python -m flowendpoint gate --seed 1729 --report reports/gate.json
uv run python experiments/regenerate_reports.py
uv run python experiments/check_gate.py
uv run pytest
uv run ruff check .
uv build
```

To write the full evidence and CSV tables through the CLI:

```sh
uv run python -m flowendpoint gate \
  --seed 1729 \
  --report reports/gate.json \
  --evidence reports/evidence.json \
  --cases-csv reports/cases.csv \
  --extra-controls-csv reports/extra_controls.csv
```

Test jobs: `uv run pytest -m "not live"` (14 offline geometry/gate tests) and
`uv run pytest` (27 total tests; 13 live tests exercise real Albumentations/
OpenCV transforms and full gate runs). No tests are skipped.

## CLI and API

CLI:

```text
python -m flowendpoint gate --seed 1729 --report reports/gate.json
  [--evidence PATH] [--cases-csv PATH] [--extra-controls-csv PATH]
```

Exit status is `0` only when `gate_passed` is true; a summary JSON is printed.

Python API:

```python
from flowendpoint.gate import build_evidence, evaluate_gate
from flowendpoint.evaluation import evaluate_flow_array
from flowendpoint.transforms import apply_generic_mask_path, apply_vector_aware_path
from flowendpoint.specs import make_fields, make_transform_specs
from flowendpoint.frames import make_coordinate_frames, make_flow_array

evidence = build_evidence(1729)          # runs real fixtures/transforms + repeat
report = evaluate_gate(evidence)         # criteria/kill criteria from raw evidence
assert report["gate_passed"]
```

- `build_evidence(seed)` executes real pinned Albumentations/OpenCV paths twice
  and returns canonical raw evidence (fixtures, per-case full/interior metrics,
  diagnoses, recipes, control results, oracle audit, attribution, repeat hash).
- `evaluate_gate(evidence)` recomputes every threshold comparison and emits
  `criteria`, `kill_criteria`, `all_success_passed`, `kill_triggered`,
  `gate_passed`.
- `apply_generic_mask_path(frame0, frame1, flow, spec)` is the real
  Albumentations generic-mask path (`mask=flow`).
- `apply_vector_aware_path(frame0, frame1, flow, spec)` applies the same real
  frame transforms plus explicit vector sign/scale/crop-offset operations.

## Repository layout

- `src/flowendpoint/` — fixtures, oracle, Albumentations paths, evaluation,
  diagnosis, audit, gate runner and report writer.
- `experiments/check_gate.py` — recomputes `reports/gate.json` from checked-in
  `reports/evidence.json` (no hardcoded outcomes).
- `experiments/regenerate_reports.py` — deterministic regeneration for seed
  1729.
- `reports/` — checked-in generated evidence/CSV/gate and findings narrative.
- `docs/methodology.md` — full geometry, evaluation region, oracle audit and
  limitations.
- `tests/` — offline and live pinned-library tests.
- `GATE.md`, `AGENTS.md`, `CHANGELOG.md`, `LICENSE`.

## Prior art and limitations

Closest prior art (from the proposal):

- RAFT augmentation flow sign/scale handling:
  <https://raw.githubusercontent.com/princeton-vl/RAFT/master/core/utils/augmentor.py>
- `flow-transforms-pytorch`: <https://github.com/hmorimitsu/flow-transforms-pytorch>
- Albumentations additional targets:
  <https://albumentations.ai/docs/4-advanced-guides/additional-targets/>
- Albumentations 2.6.2 release (advertised displacement/vector-field support):
  <https://albumentations.ai/docs/releases/2.6.2>
- `cv-stuttgart/flow_library`: <https://github.com/cv-stuttgart/flow_library>

Correct optical-flow augmentation math is well established. The proposal's
bounded search log (2026-12-28) did not surface a matching independent
endpoint verifier for arbitrary user transforms with separately transformed
source/destination frames; that novelty assessment is **candidate; not
maintainer-confirmed**. This project does not claim to be the first or only
such verifier.

Honest limitations:

- Synthetic affine displacement fields on `64x48` frames with four
  deterministic transforms only; no real video flow, occlusion, rotation/shear
  or nonlinear fields, and no flow model training/evaluation.
- Pinned `albumentations==2.0.8` predates 2.6.2's vector-field target support;
  no test of that API and no claim of a library defect.
- Diagnosis searches a closed candidate operation set tied to the four
  transform families; it is not an arbitrary-pipeline debugger.
- Resize frame markers use nearest-neighbour interpolation while vector-aware
  flow resampling uses bilinear `cv2.remap`; aligned pixel-center evaluation
  keeps affine-field control error near `1e-6` px rather than at the `0.001` px
  threshold.
- CPU-only, offline runtime, no model weights, no paid APIs, no secrets, no
  services/listeners. Gate criteria depend only on local reproducible evidence.
