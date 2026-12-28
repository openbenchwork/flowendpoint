"""Run the deterministic gate experiment and evaluate pre-registered criteria."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version

import albumentations as A
import cv2
import numpy as np

from .audit import attribution_probe, audit_oracle_independence
from .diagnosis import diagnose_generic_case
from .evaluation import evaluate_flow_array
from .frames import make_coordinate_frames, make_flow_array
from .specs import (
    ENDPOINT_TOLERANCE,
    FAULT_BAD_EPE,
    FAULT_BAD_FRACTION,
    INTERIOR_MARGIN,
    PATH_GENERIC,
    PATH_VECTOR,
    PATHS,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    make_extra_control_specs,
    make_fields,
    make_transform_specs,
)
from .transforms import apply_generic_mask_path, apply_vector_aware_path

EVIDENCE_SCHEMA = "flowendpoint-gate-evidence-v1"
REPORT_SCHEMA = "flowendpoint-gate-report-v1"


def canonical_json(obj: dict) -> str:
    """Stable canonical JSON used for repeat equality and hashes."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_core(evidence: dict) -> dict:
    """Return the repeatable core evidence, excluding metadata wrappers."""
    return {
        key: value
        for key, value in evidence.items()
        if key not in ("schema_version", "environment", "repeat")
    }


def canonical_core_sha256(evidence: dict) -> str:
    return hashlib.sha256(canonical_json(canonical_core(evidence)).encode("utf-8")).hexdigest()


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "albumentations": version("albumentations"),
        "opencv-python-headless": version("opencv-python-headless"),
        "numpy": version("numpy"),
        "cv2_runtime": str(cv2.__version__),
        "albumentations_runtime": str(A.__version__),
    }


def _measure_path(
    frame0: np.ndarray,
    frame1: np.ndarray,
    flow: np.ndarray,
    spec: dict,
    coeffs: list[float],
    path: str,
) -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if path == PATH_GENERIC:
        out0, out1, out_flow = apply_generic_mask_path(frame0, frame1, flow, spec)
    elif path == PATH_VECTOR:
        out0, out1, out_flow = apply_vector_aware_path(frame0, frame1, flow, spec)
    else:
        raise ValueError(f"unknown path: {path}")
    full = evaluate_flow_array(out_flow, out0, out1, spec, coeffs, margin=0)
    interior = evaluate_flow_array(
        out_flow, out0, out1, spec, coeffs, margin=INTERIOR_MARGIN
    )
    return full, interior, out0, out1, out_flow, flow


def build_core_evidence(seed: int) -> dict:
    """Execute the real fixtures, pipelines, evaluation and audits once."""
    fields = make_fields(seed)
    specs = make_transform_specs()
    cases: list[dict] = []

    for spec in specs:
        for field in fields:
            frame0, frame1 = make_coordinate_frames()
            flow = make_flow_array(field["coeffs"])
            gen0, gen1, gen_flow = apply_generic_mask_path(frame0, frame1, flow, spec)
            vec0, vec1, vec_flow = apply_vector_aware_path(frame0, frame1, flow, spec)
            frames_identical = bool(
                np.array_equal(gen0, vec0) and np.array_equal(gen1, vec1)
            )
            for path, out0, out1, out_flow in (
                (PATH_GENERIC, gen0, gen1, gen_flow),
                (PATH_VECTOR, vec0, vec1, vec_flow),
            ):
                full = evaluate_flow_array(
                    out_flow, out0, out1, spec, field["coeffs"], margin=0
                )
                interior = evaluate_flow_array(
                    out_flow,
                    out0,
                    out1,
                    spec,
                    field["coeffs"],
                    margin=INTERIOR_MARGIN,
                )
                record = {
                    "id": f"{spec['family']}__{field['name']}__{path}",
                    "family": spec["family"],
                    "field": field["name"],
                    "path": path,
                    "output_shape": [int(out0.shape[0]), int(out0.shape[1])],
                    "frames_identical_across_paths": frames_identical,
                    "full": full,
                    "interior": interior,
                }
                if path == PATH_GENERIC:
                    record["diagnosis"] = diagnose_generic_case(
                        gen_flow, gen0, gen1, spec, field["coeffs"]
                    )
                cases.append(record)

    extra_controls: list[dict] = []
    extra_fields = fields[:2]
    for spec in make_extra_control_specs():
        for path in PATHS:
            for field in extra_fields:
                frame0, frame1 = make_coordinate_frames()
                flow = make_flow_array(field["coeffs"])
                if path == PATH_GENERIC:
                    out0, out1, out_flow = apply_generic_mask_path(
                        frame0, frame1, flow, spec
                    )
                else:
                    out0, out1, out_flow = apply_vector_aware_path(
                        frame0, frame1, flow, spec
                    )
                full = evaluate_flow_array(
                    out_flow, out0, out1, spec, field["coeffs"], margin=0
                )
                interior = evaluate_flow_array(
                    out_flow,
                    out0,
                    out1,
                    spec,
                    field["coeffs"],
                    margin=INTERIOR_MARGIN,
                )
                extra_controls.append(
                    {
                        "id": f"{spec['family']}__{field['name']}__{path}",
                        "control_kind": spec["family"],
                        "family": spec["family"],
                        "path": path,
                        "field": field["name"],
                        "output_shape": [int(out0.shape[0]), int(out0.shape[1])],
                        "full": full,
                        "interior": interior,
                    }
                )

    oracle_audit = audit_oracle_independence()
    attribution = attribution_probe()
    recipes = {
        spec["family"]: {
            "expected_operation": spec["expected_operation"],
            "violated_operation": spec["violated_operation"],
            "recipe": spec["recipe"],
        }
        for spec in specs
    }
    return {
        "seed": int(seed),
        "fixture": {
            "frame_height": SOURCE_HEIGHT,
            "frame_width": SOURCE_WIDTH,
            "coordinate_encoding": "R=x, G=y, B=(67*frame_id + 3*x + 5*y) % 256",
            "fields": fields,
        },
        "evaluation_region": {
            "margin_px": INTERIOR_MARGIN,
            "endpoint_tolerance_px": ENDPOINT_TOLERANCE,
            "fault_bad_epe_px": FAULT_BAD_EPE,
            "fault_bad_fraction": FAULT_BAD_FRACTION,
            "description": (
                "Source pixel p, its analytic endpoint p+f(p), transformed "
                "output coordinates and output grid are all at least 4 px from "
                "their respective frame boundaries; marker checks are enforced."
            ),
        },
        "paths": list(PATHS),
        "transform_specs": specs,
        "cases": cases,
        "extra_controls": extra_controls,
        "recipes": recipes,
        "oracle_audit": oracle_audit,
        "attribution": attribution,
    }


def build_evidence(seed: int) -> dict:
    """Run the experiment twice and record canonical repeat equality."""
    core1 = build_core_evidence(seed)
    core2 = build_core_evidence(seed)
    canonical1 = canonical_json(core1)
    canonical2 = canonical_json(core2)
    repeat = {
        "run1_canonical_sha256": hashlib.sha256(canonical1.encode("utf-8")).hexdigest(),
        "run2_canonical_sha256": hashlib.sha256(canonical2.encode("utf-8")).hexdigest(),
        "repeat_equal": bool(canonical1 == canonical2),
    }
    return {
        "schema_version": EVIDENCE_SCHEMA,
        "environment": _environment(),
        **core1,
        "repeat": repeat,
    }


def _is_failure(metrics: dict) -> bool:
    if metrics["valid_correspondences"] == 0:
        return True
    return (
        metrics["max_epe"] > ENDPOINT_TOLERANCE
        or metrics["bad_fraction"] >= FAULT_BAD_FRACTION
    )


def evaluate_gate(evidence: dict) -> dict:
    """Recompute all success and kill criteria from checked-in evidence."""
    cases = evidence["cases"]
    extra_controls = evidence["extra_controls"]
    generic_cases = [case for case in cases if case["path"] == PATH_GENERIC]
    vector_cases = [case for case in cases if case["path"] == PATH_VECTOR]

    # S1
    cases_count = len(cases)
    min_valid = (
        min(case["interior"]["valid_correspondences"] for case in cases)
        if cases
        else 0
    )
    s1_passed = cases_count == 24 and min_valid >= 256
    criteria = [
        {
            "id": "S1",
            "description": (
                "Exercise four transformation families × three displacement "
                "fields × two implementation paths, with at least 256 valid "
                "interior correspondences per case."
            ),
            "threshold": {"cases": 24, "min_valid_correspondences": 256},
            "observed": {
                "cases": cases_count,
                "min_valid_correspondences": int(min_valid),
            },
            "passed": bool(s1_passed),
        }
    ]

    # S2
    faults_detected = sum(
        1
        for case in generic_cases
        if case["interior"]["bad_fraction"] >= FAULT_BAD_FRACTION
        and case["interior"]["max_epe"] >= FAULT_BAD_EPE
    )
    min_bad_fraction = (
        min(case["interior"]["bad_fraction"] for case in generic_cases)
        if generic_cases
        else 0.0
    )
    s2_passed = faults_detected == 12 and min_bad_fraction >= FAULT_BAD_FRACTION
    criteria.append(
        {
            "id": "S2",
            "description": (
                "Detect all 12 deliberately incorrect generic-target pipelines. "
                "Each exhibits at least one pixel of endpoint error on at least "
                "90% of its evaluated correspondences."
            ),
            "threshold": {"faults_detected": 12, "min_bad_fraction": FAULT_BAD_FRACTION},
            "observed": {
                "faults_detected": int(faults_detected),
                "min_bad_fraction": float(min_bad_fraction),
            },
            "passed": bool(s2_passed),
        }
    )

    # S3
    control_cases = len(vector_cases)
    control_max_epe = (
        max(case["interior"]["max_epe"] for case in vector_cases)
        if vector_cases
        else None
    )
    s3_passed = (
        control_cases == 12
        and control_max_epe is not None
        and control_max_epe <= ENDPOINT_TOLERANCE
    )
    criteria.append(
        {
            "id": "S3",
            "description": (
                "All 12 vector-aware controls have maximum endpoint error at "
                "most 0.001 pixels on the declared interior evaluation region."
            ),
            "threshold": {"control_cases": 12, "control_max_epe": ENDPOINT_TOLERANCE},
            "observed": {
                "control_cases": int(control_cases),
                "control_max_epe": control_max_epe,
            },
            "passed": bool(s3_passed),
        }
    )

    # S4
    diagnosis_correct = sum(
        1
        for case in generic_cases
        if case.get("diagnosis", {}).get("diagnosis_correct") is True
    )
    repair_max_epe = (
        max(case["diagnosis"]["repair_max_epe"] for case in generic_cases)
        if generic_cases and all("diagnosis" in case for case in generic_cases)
        else None
    )
    s4_passed = (
        diagnosis_correct == 12
        and repair_max_epe is not None
        and repair_max_epe <= ENDPOINT_TOLERANCE
    )
    criteria.append(
        {
            "id": "S4",
            "description": (
                "Correctly identify the violated component operation in all 12 "
                "failing cases and verify that the corrected pipeline reduces "
                "maximum endpoint error to at most 0.001 pixels."
            ),
            "threshold": {
                "diagnosis_correct": 12,
                "repair_max_epe": ENDPOINT_TOLERANCE,
            },
            "observed": {
                "diagnosis_correct": int(diagnosis_correct),
                "repair_max_epe": repair_max_epe,
            },
            "passed": bool(s4_passed),
        }
    )

    # S5
    extra_controls_count = len(extra_controls)
    false_positives = sum(
        1
        for control in extra_controls
        if control["interior"]["max_epe"] > ENDPOINT_TOLERANCE
    )
    current_hash = canonical_core_sha256(evidence)
    repeat_info = evidence.get("repeat", {})
    repeat_equal = bool(
        repeat_info.get("repeat_equal") is True
        and repeat_info.get("run1_canonical_sha256") == current_hash
        and repeat_info.get("run2_canonical_sha256") == current_hash
    )
    s5_passed = (
        extra_controls_count == 8 and false_positives == 0 and repeat_equal is True
    )
    criteria.append(
        {
            "id": "S5",
            "description": (
                "Pass eight identity and common-origin crop controls without "
                "false alarms, with identical canonical reports on two executions."
            ),
            "threshold": {
                "extra_controls": 8,
                "false_positives": 0,
                "repeat_equal": True,
            },
            "observed": {
                "extra_controls": int(extra_controls_count),
                "false_positives": int(false_positives),
                "repeat_equal": bool(repeat_equal),
            },
            "passed": bool(s5_passed),
        }
    )

    # K1: border-only failures
    all_records = list(cases) + list(extra_controls)
    border_only_ids = [
        record["id"]
        for record in all_records
        if _is_failure(record["full"]) and not _is_failure(record["interior"])
    ]
    full_failures = sum(1 for record in all_records if _is_failure(record["full"]))
    interior_failures = sum(
        1 for record in all_records if _is_failure(record["interior"])
    )
    k1_triggered = len(border_only_ids) > 0

    # K2: oracle dependency
    audit = evidence.get("oracle_audit", {})
    forbidden_imports = list(audit.get("forbidden_imports", []))
    forbidden_references = list(audit.get("forbidden_references", []))
    dynamic_passed = bool(audit.get("dynamic_probe_passed", False))
    oracle_violations = (
        len(forbidden_imports)
        + len(forbidden_references)
        + (0 if dynamic_passed else 1)
    )
    k2_triggered = oracle_violations > 0

    # K3: control tolerance / supported fault diagnosis
    control_over_tolerance = sum(
        1
        for case in vector_cases
        if case["interior"]["max_epe"] > ENDPOINT_TOLERANCE
    )
    supported_families = sorted({case["family"] for case in generic_cases})
    diagnosed_families: list[str] = []
    undiagnosed_families: list[str] = []
    for family in supported_families:
        family_cases = [case for case in generic_cases if case["family"] == family]
        if family_cases and all(
            case.get("diagnosis", {}).get("diagnosis_correct") is True
            for case in family_cases
        ):
            diagnosed_families.append(family)
        else:
            undiagnosed_families.append(family)
    k3_triggered = control_over_tolerance > 0 or len(undiagnosed_families) > 0

    kill_criteria = [
        {
            "id": "K1",
            "description": (
                "Kill if any apparent failure disappears once out-of-bounds "
                "correspondences and interpolation-border effects are excluded, "
                "measured by border_only_failures > 0."
            ),
            "observed": {
                "border_only_failures": len(border_only_ids),
                "border_only_ids": border_only_ids,
                "apparent_failures_full": int(full_failures),
                "apparent_failures_interior": int(interior_failures),
            },
            "triggered": bool(k1_triggered),
        },
        {
            "id": "K2",
            "description": (
                "Kill if the checker needs the implementation under test to "
                "calculate its expected displacement, measured by "
                "oracle_dependency_violations > 0."
            ),
            "observed": {
                "oracle_dependency_violations": int(oracle_violations),
                "forbidden_imports": forbidden_imports,
                "forbidden_references": forbidden_references,
                "dynamic_probe_passed": dynamic_passed,
            },
            "triggered": bool(k2_triggered),
        },
        {
            "id": "K3",
            "description": (
                "Kill if any valid vector-aware control exceeds the error "
                "tolerance or a supported fault family cannot be diagnosed."
            ),
            "observed": {
                "control_over_tolerance": int(control_over_tolerance),
                "supported_fault_families": len(supported_families),
                "diagnosed_fault_families": len(diagnosed_families),
                "undiagnosed_fault_families": len(undiagnosed_families),
                "undiagnosed_family_names": undiagnosed_families,
            },
            "triggered": bool(k3_triggered),
        },
    ]

    all_success_passed = all(criterion["passed"] for criterion in criteria)
    kill_triggered = any(kill["triggered"] for kill in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)
    return {
        "schema_version": REPORT_SCHEMA,
        "gate_spec": "GATE.md",
        "seed": int(evidence.get("seed", 0)),
        "environment": evidence.get("environment", {}),
        "evidence_canonical_sha256": current_hash,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": bool(all_success_passed),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": gate_passed,
    }
