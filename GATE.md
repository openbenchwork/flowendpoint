# Pre-registered gate — flowendpoint

Source: `proposals/batch-19-selected.md`, section `## 5. flowendpoint` (verbatim
success criteria and kill criteria; thresholds frozen before implementation).

Gate command:

```sh
uv run python -m flowendpoint gate --seed 1729 --report reports/gate.json
```

The automated gate checker is also run as:

```sh
uv run python experiments/check_gate.py
```

which recomputes the decision from checked-in report evidence and emits
`reports/gate.json`.

## Success criteria

| # | Criterion | Threshold |
|---|---|---|
| S1 | Exercise four transformation families × three displacement fields × two implementation paths, with at least 256 valid interior correspondences per case. | `cases == 24`, `min_valid_correspondences >= 256` |
| S2 | Detect all 12 deliberately incorrect generic-target pipelines. Each exhibits at least one pixel of endpoint error on at least 90% of its evaluated correspondences. | `faults_detected == 12`, `min_bad_fraction >= 0.90` |
| S3 | All 12 vector-aware controls have maximum endpoint error at most `0.001` pixels on the declared interior evaluation region. | `control_cases == 12`, `control_max_epe <= 0.001` |
| S4 | Correctly identify the violated component operation in all 12 failing cases and verify that the corrected pipeline reduces maximum endpoint error to at most `0.001` pixels. | `diagnosis_correct == 12`, `repair_max_epe <= 0.001` |
| S5 | Pass eight identity and common-origin crop controls without false alarms, with identical canonical reports on two executions. | `extra_controls == 8`, `false_positives == 0`, `repeat_equal == true` |

## Kill criteria

- **K1** — Kill if any apparent failure disappears once out-of-bounds correspondences and interpolation-border effects are excluded, measured by `border_only_failures > 0`.
- **K2** — Kill if the checker needs the implementation under test to calculate its expected displacement, measured by `oracle_dependency_violations > 0`.
- **K3** — Kill if any valid vector-aware control exceeds the error tolerance or a supported fault family cannot be diagnosed.

## Scope notes (not criteria)

- Pinned runtime dependencies: `albumentations==2.0.8`,
  `opencv-python-headless==4.11.0.86`, `numpy==2.2.6`. If a pinned release is
  unavailable, use the closest available pinned release of the same real
  package and record exact versions; never replace real Albumentations
  augmentation behavior with mocks, and never change thresholds or kill
  criteria.
- CPU-only, offline at runtime, no model weights, no paid APIs, no secrets, no
  public services/listeners.
- Gate must pass (`all_success_passed == true` and `kill_triggered == false`)
  before any public repo, tag, or release is created. Distribution and
  adoption are post-release concerns only.
