# AGENTS.md — flowendpoint

Project instructions for AI agents working in this repository.

## Purpose

`flowendpoint` is an independent endpoint-geometry verifier for optical-flow
labels under geometric image augmentation. It passes synthetic 64x48
coordinate-coded frame pairs and three nonzero displacement fields through
real pinned Albumentations/OpenCV augmentation paths and compares:

- the **generic-mask path**: flow passed as `mask=flow` (spatial transform only);
- the **vector-aware reference path**: explicit sign, per-axis scale and
  crop-origin offset component operations;
- an **independent analytic oracle** that imports only NumPy.

## Gate

- Pre-registered criteria and kill criteria: `GATE.md` (thresholds frozen;
  do not weaken).
- Checked-in raw evidence: `reports/evidence.json`.
- Checked-in decision: `reports/gate.json`.
- Recomputing the gate from evidence: `uv run python experiments/check_gate.py`.
- Deterministic regeneration of evidence/CSV/gate:
  `uv run python experiments/regenerate_reports.py`.
- Gate status at v0.1.0: `gate_passed == true`, no kill triggered.
- After changing experiment code/fixtures, re-run `regenerate_reports.py` and
  commit the updated reports; CI checks report freshness with `git diff`.

## Commands

```sh
uv sync --locked --python 3.12.13
uv run ruff check .
uv run pytest -m "not live"
uv run pytest
uv run python -m flowendpoint gate --seed 1729 --report reports/gate.json
uv run python experiments/regenerate_reports.py
uv run python experiments/check_gate.py
uv build
```

Pinned runtime: Python 3.12.13, `albumentations==2.0.8`,
`opencv-python-headless==4.11.0.86`, `numpy==2.2.6`.

## Rules

- Keep the oracle (`src/flowendpoint/oracle.py`) independent: it may import
  only NumPy and must not call pipeline/reference code. The gate audits this.
- Do not replace real Albumentations behavior with mocks or weaken numeric
  thresholds/kill criteria in `GATE.md` or `src/flowendpoint/gate.py`.
- Offline runtime only: CPU, no model weights, no paid APIs, no secrets, no
  listeners/services. Do not commit binaries, caches or `.runtime/` artifacts.
- Attribute failures to generic-mask misuse under pinned `albumentations==2.0.8`;
  do not claim a defect in or test of later vector-field support (e.g. 2.6.2).
- Keep `reports/findings.md`, `README.md`, `docs/methodology.md` honest and
  consistent with checked-in evidence.
- Work only in this repository; do not touch workspace-level files, ledger,
  website, or sibling projects.
