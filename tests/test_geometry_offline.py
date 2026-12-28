"""Offline geometry, fixture, oracle and gate-recomputation tests."""

from __future__ import annotations

import copy

import numpy as np

from flowendpoint import oracle
from flowendpoint.audit import audit_oracle_independence
from flowendpoint.diagnosis import apply_candidate_operation
from flowendpoint.frames import (
    decode_coordinate_frame,
    encode_coordinate_frame,
    make_coordinate_frames,
    make_flow_array,
)
from flowendpoint.gate import canonical_core_sha256, evaluate_gate
from flowendpoint.specs import (
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    make_extra_control_specs,
    make_fields,
    make_transform_specs,
)


def test_fields_are_three_distinct_nonzero_affine_fields() -> None:
    fields = make_fields(1729)
    assert len(fields) == 3
    assert len({field["name"] for field in fields}) == 3
    py, px = np.mgrid[0:SOURCE_HEIGHT, 0:SOURCE_WIDTH]
    for field in fields:
        coeffs = field["coeffs"]
        assert len(coeffs) == 6
        u, v = oracle.field_displacement(coeffs, px, py)
        assert np.min(np.abs(u)) >= 1.5
        assert np.min(np.abs(v)) >= 1.5
        assert not np.allclose(u, v)
    f0 = make_fields(1729)
    f1 = make_fields(1730)
    assert f0[0]["coeffs"] != f1[0]["coeffs"]


def test_coordinate_frame_pair_round_trip_and_pair_independence() -> None:
    frame0, frame1 = make_coordinate_frames()
    assert frame0.shape == (SOURCE_HEIGHT, SOURCE_WIDTH, 3)
    assert frame1.shape == (SOURCE_HEIGHT, SOURCE_WIDTH, 3)
    assert frame0.dtype == np.uint8 and frame1.dtype == np.uint8
    py, px = np.mgrid[0:SOURCE_HEIGHT, 0:SOURCE_WIDTH]
    for frame_id, frame in ((0, frame0), (1, frame1)):
        x_dec, y_dec, checksum_ok = decode_coordinate_frame(frame, frame_id)
        assert np.array_equal(x_dec, px)
        assert np.array_equal(y_dec, py)
        assert bool(np.all(checksum_ok))
    assert not np.array_equal(frame0, frame1)


def test_coordinate_marker_tamper_is_detected() -> None:
    frame = encode_coordinate_frame(0)
    frame[12, 17, 0] = 0  # was x=17
    x_dec, y_dec, checksum_ok = decode_coordinate_frame(frame, 0)
    assert x_dec[12, 17] != 17
    assert not checksum_ok[12, 17]  # checksum also changes because x changed
    frame2 = encode_coordinate_frame(0)
    frame2[12, 17, 2] = (int(frame2[12, 17, 2]) + 1) % 256
    x_dec2, y_dec2, checksum_ok2 = decode_coordinate_frame(frame2, 0)
    assert x_dec2[12, 17] == 17 and y_dec2[12, 17] == 12
    assert not checksum_ok2[12, 17]


def test_oracle_expected_flow_flip_signs() -> None:
    coeffs = make_fields(1729)[0]["coeffs"]
    px = np.array([10.0, 33.0, 50.0])
    py = np.array([8.0, 20.0, 39.0])
    u, v = oracle.field_displacement(coeffs, px, py)
    specs = {spec["family"]: spec for spec in make_transform_specs()}
    h_x, h_y = oracle.expected_flow(
        coeffs, specs["horizontal_flip"]["t1_op"], specs["horizontal_flip"]["t2_op"], px, py
    )
    v_x, v_y = oracle.expected_flow(
        coeffs, specs["vertical_flip"]["t1_op"], specs["vertical_flip"]["t2_op"], px, py
    )
    assert np.allclose(h_x, -u) and np.allclose(h_y, v)
    assert np.allclose(v_x, u) and np.allclose(v_y, -v)


def test_oracle_expected_flow_resize_scaling_and_crop_offset() -> None:
    coeffs = make_fields(1729)[1]["coeffs"]
    px = np.array([12.0, 30.0, 45.0])
    py = np.array([10.0, 22.0, 35.0])
    u, v = oracle.field_displacement(coeffs, px, py)
    specs = {spec["family"]: spec for spec in make_transform_specs()}
    r_x, r_y = oracle.expected_flow(
        coeffs,
        specs["anisotropic_resize"]["t1_op"],
        specs["anisotropic_resize"]["t2_op"],
        px,
        py,
    )
    assert np.allclose(r_x, 3.0 * u) and np.allclose(r_y, 5.0 * v)
    c_x, c_y = oracle.expected_flow(
        coeffs,
        specs["independent_crop"]["t1_op"],
        specs["independent_crop"]["t2_op"],
        px,
        py,
    )
    assert np.allclose(c_x, u + 5.0) and np.allclose(c_y, v + 2.0)


def test_oracle_transform_geometry_is_aligned_and_invertible() -> None:
    px = np.arange(0, SOURCE_WIDTH, dtype=np.float64)
    py = np.arange(0, SOURCE_HEIGHT, dtype=np.float64)
    specs = {spec["family"]: spec for spec in make_transform_specs()}
    resize = specs["anisotropic_resize"]["t1_op"]
    qx, qy = oracle.transform_point(resize, px, py)
    assert np.allclose(qx, 3.0 * px + 1.0)
    assert np.allclose(qy, 5.0 * py + 2.0)
    # Inverse pixel-center map recovers integer source coordinates at aligned q.
    assert np.allclose((qx + 0.5) / resize["sx"] - 0.5, px)
    assert np.allclose((qy + 0.5) / resize["sy"] - 0.5, py)

    flip = specs["horizontal_flip"]["t1_op"]
    x2, y2 = oracle.transform_point(flip, *oracle.transform_point(flip, px, py))
    assert np.allclose(x2, px) and np.allclose(y2, py)

    crop = specs["independent_crop"]["t1_op"]
    x3, y3 = oracle.transform_point(crop, px, py)
    assert np.allclose(x3, px - 8.0) and np.allclose(y3, py - 6.0)


def test_oracle_independence_audit_is_clean() -> None:
    audit = audit_oracle_independence()
    assert audit["forbidden_imports"] == []
    assert audit["forbidden_references"] == []
    assert audit["dynamic_probe_passed"] is True
    assert audit["oracle_dependency_violations"] == 0
    assert audit["imports"] == ["numpy"]


def test_candidate_operation_math_on_synthetic_flow() -> None:
    flow = np.zeros((4, 5, 2), dtype=np.float32)
    flow[..., 0] = 2.0
    flow[..., 1] = -3.0
    spec = {"t1_op": {"kind": "resize", "sx": 3.0, "sy": 5.0}, "t2_op": {"kind": "resize"}}
    assert np.allclose(apply_candidate_operation(flow, "identity", spec), flow)
    assert np.allclose(
        apply_candidate_operation(flow, "negate_dx", spec)[..., 0], -2.0
    )
    assert np.allclose(
        apply_candidate_operation(flow, "negate_dy", spec)[..., 1], 3.0
    )
    scaled = apply_candidate_operation(flow, "scale_xy", spec)
    assert np.allclose(scaled[..., 0], 6.0) and np.allclose(scaled[..., 1], -15.0)
    crop_spec = {
        "t1_op": {"kind": "crop", "ox": 8, "oy": 6},
        "t2_op": {"kind": "crop", "ox": 3, "oy": 4},
    }
    shifted = apply_candidate_operation(flow, "offset_crop_origin", crop_spec)
    assert np.allclose(shifted[..., 0], 7.0) and np.allclose(shifted[..., 1], -1.0)


def test_extra_control_specs_cover_identity_and_common_origin_crop() -> None:
    specs = make_extra_control_specs()
    assert len(specs) == 2
    families = {spec["family"] for spec in specs}
    assert families == {"identity", "common_origin_crop"}
    for spec in specs:
        assert spec["t1_op"] == spec["t2_op"] or spec["family"] == "identity"


def test_flow_fixture_shape_and_dtype() -> None:
    flow = make_flow_array(make_fields(1729)[0]["coeffs"])
    assert flow.shape == (SOURCE_HEIGHT, SOURCE_WIDTH, 2)
    assert flow.dtype == np.float32
    assert float(np.min(np.abs(flow[..., 0]))) > 2.0
    assert float(np.min(np.abs(flow[..., 1]))) > 2.0


def test_gate_recomputation_matches_checked_in_report(
    checked_in_evidence: dict, checked_in_gate: dict
) -> None:
    recomputed = evaluate_gate(checked_in_evidence)
    assert recomputed == checked_in_gate
    assert recomputed["gate_passed"] is True
    assert recomputed["all_success_passed"] is True
    assert recomputed["kill_triggered"] is False
    assert [item["id"] for item in recomputed["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert [item["id"] for item in recomputed["kill_criteria"]] == ["K1", "K2", "K3"]
    assert recomputed["evidence_canonical_sha256"] == canonical_core_sha256(
        checked_in_evidence
    )


def test_gate_detects_tampered_evidence_values(checked_in_evidence: dict) -> None:
    tampered = copy.deepcopy(checked_in_evidence)
    generic_case = next(
        case for case in tampered["cases"] if case["path"] == "generic_mask"
    )
    generic_case["interior"]["bad_fraction"] = 0.5
    generic_case["interior"]["max_epe"] = 2.0
    report = evaluate_gate(tampered)
    assert report["criteria"][1]["passed"] is False  # S2 no longer 12/12
    assert report["gate_passed"] is False

    tampered2 = copy.deepcopy(checked_in_evidence)
    tampered2["repeat"]["run2_canonical_sha256"] = "0" * 64
    report2 = evaluate_gate(tampered2)
    assert report2["criteria"][4]["observed"]["repeat_equal"] is False
    assert report2["criteria"][4]["passed"] is False
    assert report2["gate_passed"] is False


def test_checked_in_evidence_canonical_hash_is_consistent(
    checked_in_evidence: dict,
) -> None:
    repeat = checked_in_evidence["repeat"]
    current = canonical_core_sha256(checked_in_evidence)
    assert repeat["run1_canonical_sha256"] == current
    assert repeat["run2_canonical_sha256"] == current
    assert repeat["repeat_equal"] is True


def test_checked_in_cases_csv_has_24_rows() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    lines = (root / "reports" / "cases.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 25  # header + 24 cases
    control_lines = (
        (root / "reports" / "extra_controls.csv").read_text(encoding="utf-8").splitlines()
    )
    assert len(control_lines) == 9  # header + 8 controls
