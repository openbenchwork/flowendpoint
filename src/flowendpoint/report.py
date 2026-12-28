"""Deterministic JSON and CSV serialization for gate reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def write_json(path: str | Path, payload: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_cases_csv(path: str | Path, cases: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "family",
        "field",
        "path",
        "output_height",
        "output_width",
        "frames_identical_across_paths",
        "valid_interior",
        "max_epe_interior",
        "mean_epe_interior",
        "p95_epe_interior",
        "bad_correspondences_interior",
        "bad_fraction_interior",
        "valid_full",
        "max_epe_full",
        "bad_fraction_full",
        "violated_component_operation",
        "expected_operation",
        "diagnosed_operation",
        "diagnosis_correct",
        "repair_max_epe",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            interior = case["interior"]
            full = case["full"]
            diagnosis = case.get("diagnosis", {})
            writer.writerow(
                {
                    "case_id": case["id"],
                    "family": case["family"],
                    "field": case["field"],
                    "path": case["path"],
                    "output_height": case["output_shape"][0],
                    "output_width": case["output_shape"][1],
                    "frames_identical_across_paths": case[
                        "frames_identical_across_paths"
                    ],
                    "valid_interior": interior["valid_correspondences"],
                    "max_epe_interior": repr(interior["max_epe"]),
                    "mean_epe_interior": repr(interior["mean_epe"]),
                    "p95_epe_interior": repr(interior["p95_epe"]),
                    "bad_correspondences_interior": interior["bad_correspondences"],
                    "bad_fraction_interior": repr(interior["bad_fraction"]),
                    "valid_full": full["valid_correspondences"],
                    "max_epe_full": repr(full["max_epe"]),
                    "bad_fraction_full": repr(full["bad_fraction"]),
                    "violated_component_operation": diagnosis.get(
                        "violated_operation", ""
                    ),
                    "expected_operation": diagnosis.get(
                        "expected_operation", case["family"]
                    ),
                    "diagnosed_operation": diagnosis.get("diagnosed_operation", ""),
                    "diagnosis_correct": diagnosis.get("diagnosis_correct", ""),
                    "repair_max_epe": (
                        repr(diagnosis["repair_max_epe"])
                        if "repair_max_epe" in diagnosis
                        else ""
                    ),
                }
            )


def write_extra_controls_csv(path: str | Path, controls: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "control_id",
        "control_kind",
        "family",
        "field",
        "path",
        "output_height",
        "output_width",
        "valid_interior",
        "max_epe_interior",
        "mean_epe_interior",
        "bad_fraction_interior",
        "valid_full",
        "max_epe_full",
        "bad_fraction_full",
        "false_positive",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for control in controls:
            interior = control["interior"]
            full = control["full"]
            writer.writerow(
                {
                    "control_id": control["id"],
                    "control_kind": control["control_kind"],
                    "family": control["family"],
                    "field": control["field"],
                    "path": control["path"],
                    "output_height": control["output_shape"][0],
                    "output_width": control["output_shape"][1],
                    "valid_interior": interior["valid_correspondences"],
                    "max_epe_interior": repr(interior["max_epe"]),
                    "mean_epe_interior": repr(interior["mean_epe"]),
                    "bad_fraction_interior": repr(interior["bad_fraction"]),
                    "valid_full": full["valid_correspondences"],
                    "max_epe_full": repr(full["max_epe"]),
                    "bad_fraction_full": repr(full["bad_fraction"]),
                    "false_positive": bool(interior["max_epe"] > 0.001),
                }
            )
