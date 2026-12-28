"""Live tests against pinned real Albumentations/OpenCV behavior and gate runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from flowendpoint.evaluation import evaluate_flow_array
from flowendpoint.frames import make_coordinate_frames, make_flow_array
from flowendpoint.gate import (
    build_evidence,
    canonical_core_sha256,
    evaluate_gate,
)
from flowendpoint.specs import (
    ENDPOINT_TOLERANCE,
    FAULT_BAD_FRACTION,
    INTERIOR_MARGIN,
    PATH_GENERIC,
    PATH_VECTOR,
    make_extra_control_specs,
    make_fields,
    make_transform_specs,
)
from flowendpoint.transforms import (
    apply_generic_mask_path,
    apply_vector_aware_path,
)

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[1]


def _family_specs() -> dict[str, dict]:
    return {spec["family"]: spec for spec in make_transform_specs()}


def test_real_generic_mask_path_spatial_only_values_and_vector_reference() -> None:
    specs = _family_specs()
    coeffs = make_fields(1729)[0]["coeffs"]
    u0, v0 = coeffs[0], coeffs[3]
    frame0, frame1 = make_coordinate_frames()
    flow = make_flow_array(coeffs)

    # Horizontal flip: real Albumentations moves the flow mask spatially but
    # leaves the x component positive; vector-aware reference negates it.
    spec = specs["horizontal_flip"]
    g0, g1, gflow = apply_generic_mask_path(frame0, frame1, flow, spec)
    v0f, v1f, vflow = apply_vector_aware_path(frame0, frame1, flow, spec)
    assert np.array_equal(g0, v0f) and np.array_equal(g1, v1f)
    qx, qy = (64 - 1 - 10, 12)
    assert np.allclose(gflow[qy, qx], flow[12, 10])
    assert np.allclose(vflow[qy, qx], [-u0, v0])

    # Vertical flip: same spatial-only mask behavior, missing y negation.
    spec = specs["vertical_flip"]
    g0, g1, gflow = apply_generic_mask_path(frame0, frame1, flow, spec)
    v0f, v1f, vflow = apply_vector_aware_path(frame0, frame1, flow, spec)
    assert np.array_equal(g0, v0f) and np.array_equal(g1, v1f)
    qx, qy = (10, 48 - 1 - 12)
    assert np.allclose(gflow[qy, qx], flow[12, 10])
    assert np.allclose(vflow[qy, qx], [u0, -v0])

    # Anisotropic resize (sx=3, sy=5): mask values are resampled but unscaled.
    spec = specs["anisotropic_resize"]
    g0, g1, gflow = apply_generic_mask_path(frame0, frame1, flow, spec)
    v0f, v1f, vflow = apply_vector_aware_path(frame0, frame1, flow, spec)
    assert np.array_equal(g0, v0f) and np.array_equal(g1, v1f)
    assert g0.shape == (240, 192, 3)
    assert gflow.shape == (240, 192, 2)
    qx, qy = (3 * 10 + 1, 5 * 12 + 2)
    assert np.allclose(gflow[qy, qx], flow[12, 10])
    assert np.allclose(vflow[qy, qx], [3.0 * u0, 5.0 * v0])

    # Independently offset crops: mask gets frame0's crop without offset fix.
    spec = specs["independent_crop"]
    g0, g1, gflow = apply_generic_mask_path(frame0, frame1, flow, spec)
    v0f, v1f, vflow = apply_vector_aware_path(frame0, frame1, flow, spec)
    assert np.array_equal(g0, v0f) and np.array_equal(g1, v1f)
    assert g0.shape == (36, 52, 3)
    assert gflow.shape == (36, 52, 2)
    qx, qy = (20 - 8, 20 - 6)
    assert np.allclose(gflow[qy, qx], flow[20, 20])
    assert np.allclose(vflow[qy, qx], flow[20, 20] + np.array([5.0, 2.0]))


def test_real_transform_frames_are_identical_across_paths(evidence: dict) -> None:
    assert len(evidence["cases"]) == 24
    dims = {
        "horizontal_flip": [48, 64],
        "vertical_flip": [48, 64],
        "anisotropic_resize": [240, 192],
        "independent_crop": [36, 52],
    }
    for case in evidence["cases"]:
        assert case["frames_identical_across_paths"] is True
        assert case["output_shape"] == dims[case["family"]]
    assert len(evidence["extra_controls"]) == 8


def test_vector_aware_twelve_controls_under_tolerance(evidence: dict) -> None:
    vector_cases = [case for case in evidence["cases"] if case["path"] == PATH_VECTOR]
    assert len(vector_cases) == 12
    assert {case["family"] for case in vector_cases} == set(_family_specs())
    assert {case["field"] for case in vector_cases} == {
        field["name"] for field in make_fields(1729)
    }
    for case in vector_cases:
        assert case["interior"]["valid_correspondences"] >= 256
        assert case["interior"]["max_epe"] <= ENDPOINT_TOLERANCE
        assert case["interior"]["bad_fraction"] == 0.0


def test_generic_mask_twelve_faults_bad_fraction_and_error(evidence: dict) -> None:
    generic_cases = [case for case in evidence["cases"] if case["path"] == PATH_GENERIC]
    assert len(generic_cases) == 12
    for case in generic_cases:
        assert case["interior"]["valid_correspondences"] >= 256
        assert case["interior"]["bad_fraction"] >= FAULT_BAD_FRACTION
        assert case["interior"]["max_epe"] >= 1.0
        assert case["full"]["bad_fraction"] >= FAULT_BAD_FRACTION


def test_diagnosis_all_twelve_and_repair_tolerance(evidence: dict) -> None:
    generic_cases = [case for case in evidence["cases"] if case["path"] == PATH_GENERIC]
    assert len(generic_cases) == 12
    operation_counts: dict[str, int] = {}
    for case in generic_cases:
        diagnosis = case["diagnosis"]
        assert diagnosis["diagnosis_correct"] is True
        assert diagnosis["diagnosed_operation"] == diagnosis["expected_operation"]
        assert diagnosis["repair_max_epe"] <= ENDPOINT_TOLERANCE
        assert diagnosis["repair_within_tolerance"] is True
        # Only the right component correction should get under tolerance.
        under = [
            operation
            for operation, value in diagnosis["candidate_max_epe"].items()
            if value <= ENDPOINT_TOLERANCE
        ]
        assert under == [diagnosis["diagnosed_operation"]]
        operation_counts[diagnosis["diagnosed_operation"]] = (
            operation_counts.get(diagnosis["diagnosed_operation"], 0) + 1
        )
    assert operation_counts == {
        "negate_dx": 3,
        "negate_dy": 3,
        "scale_xy": 3,
        "offset_crop_origin": 3,
    }


def test_eight_extra_controls_and_no_false_positives(evidence: dict) -> None:
    controls = evidence["extra_controls"]
    assert len(controls) == 8
    assert sum(control["control_kind"] == "identity" for control in controls) == 4
    assert (
        sum(control["control_kind"] == "common_origin_crop" for control in controls)
        == 4
    )
    assert sum(control["path"] == PATH_GENERIC for control in controls) == 4
    assert sum(control["path"] == PATH_VECTOR for control in controls) == 4
    for control in controls:
        assert control["interior"]["valid_correspondences"] >= 256
        assert control["interior"]["max_epe"] <= ENDPOINT_TOLERANCE
        assert control["interior"]["bad_fraction"] == 0.0


def test_border_exclusion_produces_no_border_only_failures(evidence: dict) -> None:
    all_records = evidence["cases"] + evidence["extra_controls"]

    def failure(metrics: dict) -> bool:
        return (
            metrics["max_epe"] > ENDPOINT_TOLERANCE
            or metrics["bad_fraction"] >= FAULT_BAD_FRACTION
        )

    border_only = [
        record["id"]
        for record in all_records
        if failure(record["full"]) and not failure(record["interior"])
    ]
    assert border_only == []
    for record in all_records:
        assert record["full"]["valid_correspondences"] >= record["interior"][
            "valid_correspondences"
        ]
        assert record["full"]["margin_px"] == 0
        assert record["interior"]["margin_px"] == INTERIOR_MARGIN
    assert sum(failure(record["interior"]) for record in all_records) == 12


def test_transformed_markers_filter_bad_correspondences() -> None:
    spec = make_extra_control_specs()[0]
    coeffs = make_fields(1729)[0]["coeffs"]
    frame0, frame1 = make_coordinate_frames()
    flow = make_flow_array(coeffs)
    out0, out1, out_flow = apply_generic_mask_path(frame0, frame1, flow, spec)
    baseline = evaluate_flow_array(out_flow, out0, out1, spec, coeffs, margin=4)
    tampered0 = out0.copy()
    tampered0[20, 20, 0] = 0  # corrupt transformed source coordinate marker
    degraded = evaluate_flow_array(out_flow, tampered0, out1, spec, coeffs, margin=4)
    assert degraded["valid_correspondences"] < baseline["valid_correspondences"]
    tampered1 = out1.copy()
    tampered1[22, 23, 1] = 0  # corrupt a transformed destination marker
    degraded1 = evaluate_flow_array(out_flow, out0, tampered1, spec, coeffs, margin=4)
    assert degraded1["valid_correspondences"] < baseline["valid_correspondences"]


def test_repeat_hashes_and_checked_in_reports_are_fresh(
    evidence: dict, checked_in_evidence: dict, checked_in_gate: dict
) -> None:
    assert evidence == checked_in_evidence
    assert evidence["repeat"]["repeat_equal"] is True
    current = canonical_core_sha256(evidence)
    assert evidence["repeat"]["run1_canonical_sha256"] == current
    assert evidence["repeat"]["run2_canonical_sha256"] == current
    assert evaluate_gate(evidence) == checked_in_gate


def test_environment_and_attribution_record_pinned_versions(evidence: dict) -> None:
    env = evidence["environment"]
    assert env["python"] == "3.12.13"
    assert env["albumentations"] == "2.0.8"
    assert env["albumentations_runtime"] == "2.0.8"
    assert env["opencv-python-headless"] == "4.11.0.86"
    assert env["cv2_runtime"] == "4.11.0"
    assert env["numpy"] == "2.2.6"
    attribution = evidence["attribution"]
    assert attribution["albumentations_version"] == "2.0.8"
    assert attribution["has_vector_field_api"] is False
    assert attribution["public_vector_field_names"] == []
    assert attribution["tested_library_vector_field_path"] is False
    audit = evidence["oracle_audit"]
    assert audit["oracle_dependency_violations"] == 0
    assert audit["dynamic_probe_passed"] is True


def test_gate_report_structure_and_all_pass(evidence: dict) -> None:
    report = evaluate_gate(evidence)
    assert report["all_success_passed"] is True
    assert report["kill_triggered"] is False
    assert report["gate_passed"] is True
    for criterion in report["criteria"]:
        assert set(criterion) == {
            "id",
            "description",
            "threshold",
            "observed",
            "passed",
        }
        assert criterion["passed"] is True
    for kill in report["kill_criteria"]:
        assert set(kill) == {"id", "description", "observed", "triggered"}
        assert kill["triggered"] is False
    observed = {item["id"]: item["observed"] for item in report["criteria"]}
    assert observed["S1"]["cases"] == 24
    assert observed["S1"]["min_valid_correspondences"] >= 256
    assert observed["S2"]["faults_detected"] == 12
    assert observed["S2"]["min_bad_fraction"] >= 0.90
    assert observed["S3"]["control_cases"] == 12
    assert observed["S3"]["control_max_epe"] <= 0.001
    assert observed["S4"]["diagnosis_correct"] == 12
    assert observed["S4"]["repair_max_epe"] <= 0.001
    assert observed["S5"] == {
        "extra_controls": 8,
        "false_positives": 0,
        "repeat_equal": True,
    }


def test_cli_gate_writes_report_matching_checked_in(
    tmp_path: Path, checked_in_gate: dict
) -> None:
    report_path = tmp_path / "gate.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "flowendpoint",
            "gate",
            "--seed",
            "1729",
            "--report",
            str(report_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert written == checked_in_gate
    summary = json.loads(proc.stdout)
    assert summary["gate_passed"] is True
    assert summary["all_success_passed"] is True
    assert summary["kill_triggered"] is False


def test_live_build_evidence_repeatable_without_fixture() -> None:
    first = build_evidence(1729)
    second_core = canonical_core_sha256(first)
    assert first["repeat"]["repeat_equal"] is True
    assert first["repeat"]["run1_canonical_sha256"] == second_core
    assert first["repeat"]["run2_canonical_sha256"] == second_core
