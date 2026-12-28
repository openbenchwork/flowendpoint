#!/usr/bin/env python3
"""Recompute gate criteria from checked-in evidence and emit reports/gate.json.

This script never runs the augmentation experiment itself and never contains
expected pass values: every observed value is recomputed from the raw
per-case/per-control evidence in reports/evidence.json and the thresholds in
flowendpoint.gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flowendpoint.gate import evaluate_gate  # noqa: E402
from flowendpoint.report import write_json  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        default=str(ROOT / "reports" / "evidence.json"),
        help="Checked-in raw evidence JSON.",
    )
    parser.add_argument(
        "--report",
        default=str(ROOT / "reports" / "gate.json"),
        help="Path for recomputed gate JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evidence_path = Path(args.evidence)
    if not evidence_path.exists():
        raise SystemExit(f"missing evidence file: {evidence_path}")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    report = evaluate_gate(evidence)
    write_json(args.report, report)
    summary = {
        "gate_passed": report["gate_passed"],
        "all_success_passed": report["all_success_passed"],
        "kill_triggered": report["kill_triggered"],
        "criteria": [
            {"id": item["id"], "passed": item["passed"], "observed": item["observed"]}
            for item in report["criteria"]
        ],
        "kill_criteria": [
            {
                "id": item["id"],
                "triggered": item["triggered"],
                "observed": item["observed"],
            }
            for item in report["kill_criteria"]
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
