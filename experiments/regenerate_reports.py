#!/usr/bin/env python3
"""Deterministically regenerate all checked-in reports for seed 1729."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXPERIMENTS = ROOT / "experiments"
for entry in (SRC, EXPERIMENTS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import check_gate  # noqa: E402

from flowendpoint.gate import build_evidence  # noqa: E402
from flowendpoint.report import (  # noqa: E402
    write_cases_csv,
    write_extra_controls_csv,
    write_json,
)

SEED = 1729


def main() -> int:
    reports = ROOT / "reports"
    evidence = build_evidence(SEED)
    write_json(reports / "evidence.json", evidence)
    write_cases_csv(reports / "cases.csv", evidence["cases"])
    write_extra_controls_csv(reports / "extra_controls.csv", evidence["extra_controls"])
    return check_gate.main([])


if __name__ == "__main__":
    raise SystemExit(main())
