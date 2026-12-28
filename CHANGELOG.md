# Changelog

All notable changes to `flowendpoint` are documented here.

## v0.1.0 — 2026-12-28

### Added

- Pre-registered gate (`GATE.md`) with five frozen success criteria and three
  kill criteria, plus automated recomputation (`experiments/check_gate.py`).
- Synthetic 64x48 coordinate-coded frame pairs and three nonzero affine
  displacement fields seeded from `--seed 1729`.
- Four transformation families through real `albumentations==2.0.8` and
  `opencv-python-headless==4.11.0.86` / `numpy==2.2.6`:
  horizontal flip, vertical flip, anisotropic resize (64x48 to 192x240,
  sx=3, sy=5), and independently offset crops.
- Generic-mask path (`mask=flow`) compared against a vector-aware reference
  path with identical real Albumentations frame transforms.
- Independent analytic geometry oracle (NumPy-only) with marker-verified
  interior evaluation, full-vs-interior border kill probe, and AST/subprocess
  oracle-independence audit.
- Fault diagnosis over candidate component operations and per-transform
  corrected pipeline recipes; eight identity/common-origin crop controls;
  two-run canonical repeat equality.
- Checked-in generated reports (`reports/evidence.json`, `reports/cases.csv`,
  `reports/extra_controls.csv`, `reports/gate.json`) and `reports/findings.md`.
- Documentation (`README.md`, `docs/methodology.md`, `AGENTS.md`), 27 tests
  including live pinned-library integration tests, and GitHub Actions CI for
  offline/live tests plus gate freshness on `ubuntu-latest`.

### Gate snapshot

`gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.
See `reports/gate.json` for observed values against thresholds.

### Limitations

Pinned `albumentations==2.0.8` predates the advertised 2.6.2 vector-field
target API; this release verifies generic-mask misuse versus a vector-aware
reference path and does not test or impugn later Albumentations displacement
support. Fixtures are synthetic affine fields on four deterministic transforms,
not real video flows or learned optical-flow models.
