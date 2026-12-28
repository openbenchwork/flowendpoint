"""Command-line interface for flowendpoint."""

from __future__ import annotations

import argparse
import json

from .gate import build_evidence, evaluate_gate
from .report import write_cases_csv, write_extra_controls_csv, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flowendpoint",
        description="Verify optical-flow labels survive geometric image augmentation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gate_parser = subparsers.add_parser(
        "gate",
        help="Run the pre-registered deterministic gate experiment and write JSON.",
    )
    gate_parser.add_argument("--seed", type=int, default=1729, help="Fixture seed.")
    gate_parser.add_argument(
        "--report",
        default="reports/gate.json",
        help="Path for the gate JSON report (default: reports/gate.json).",
    )
    gate_parser.add_argument(
        "--evidence",
        default=None,
        help="Optional path to write the full canonical evidence JSON.",
    )
    gate_parser.add_argument(
        "--cases-csv",
        default=None,
        help="Optional path to write the 24-case CSV table.",
    )
    gate_parser.add_argument(
        "--extra-controls-csv",
        default=None,
        help="Optional path to write the 8-control CSV table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gate":
        evidence = build_evidence(args.seed)
        if args.evidence:
            write_json(args.evidence, evidence)
        if args.cases_csv:
            write_cases_csv(args.cases_csv, evidence["cases"])
        if args.extra_controls_csv:
            write_extra_controls_csv(
                args.extra_controls_csv, evidence["extra_controls"]
            )
        report = evaluate_gate(evidence)
        write_json(args.report, report)
        summary = {
            "gate_passed": report["gate_passed"],
            "all_success_passed": report["all_success_passed"],
            "kill_triggered": report["kill_triggered"],
            "report": args.report,
            "criteria": {
                criterion["id"]: {
                    "passed": criterion["passed"],
                    "observed": criterion["observed"],
                }
                for criterion in report["criteria"]
            },
            "kill_criteria": {
                kill["id"]: {
                    "triggered": kill["triggered"],
                    "observed": kill["observed"],
                }
                for kill in report["kill_criteria"]
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if report["gate_passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
