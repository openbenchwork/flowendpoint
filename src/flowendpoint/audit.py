"""Independent-oracle audit and library-support attribution helpers."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ALLOWED_ORACLE_IMPORTS = {"numpy"}
FORBIDDEN_ORACLE_REFERENCES = {
    "albumentations",
    "cv2",
    "pipelines",
    "transforms",
    "evaluation",
    "diagnosis",
    "generic_mask_path",
    "vector_aware_path",
    "apply_generic_mask_path",
    "apply_vector_aware_path",
    "transform_flow_vector_aware",
}


def _oracle_path() -> Path:
    return Path(__file__).resolve().with_name("oracle.py")


def _static_oracle_audit() -> dict:
    path = _oracle_path()
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    references: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported_modules.append(module.split(".")[0])
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ORACLE_REFERENCES:
                references.append(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ORACLE_REFERENCES:
                references.append(node.attr)
    imported_unique = sorted(set(imported_modules))
    forbidden_imports = sorted(set(imported_unique) - ALLOWED_ORACLE_IMPORTS)
    return {
        "oracle_path": str(path.relative_to(path.parents[2])),
        "oracle_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "imports": imported_unique,
        "allowed_imports": sorted(ALLOWED_ORACLE_IMPORTS),
        "forbidden_imports": forbidden_imports,
        "forbidden_references": sorted(set(references)),
    }


def _blocked_subprocess_probe() -> dict:
    blocked = [
        "albumentations",
        "cv2",
        "flowendpoint.transforms",
        "flowendpoint.pipelines",
        "flowendpoint.evaluation",
        "flowendpoint.diagnosis",
    ]
    code = r"""
import json, sys

BLOCKED = __BLOCKED__

class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        for name in BLOCKED:
            if fullname == name or fullname.startswith(name + "."):
                raise ImportError("blocked for oracle independence probe: " + fullname)
        return None

sys.meta_path.insert(0, Blocker())

import numpy as np
from flowendpoint import oracle

coeffs = [3.3, 0.02, 0.0, -3.1, 0.0, -0.015]
t1 = {"kind": "crop", "ox": 8, "oy": 6}
t2 = {"kind": "crop", "ox": 3, "oy": 4}
px = np.array([[0, 10, 63], [5, 31, 60]], dtype=np.float64)
py = np.array([[0, 5, 47], [20, 23, 40]], dtype=np.float64)
ex, ey = oracle.expected_flow(coeffs, t1, t2, px, py)
print(json.dumps({"expected_flow": [ex.tolist(), ey.tolist()]}, sort_keys=True))
""".replace("__BLOCKED__", json.dumps(blocked))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        payload = json.loads(proc.stdout.strip())
    except Exception as exc:  # pragma: no cover - defensive audit path
        return {"passed": False, "error": repr(exc)}

    # Direct in-process oracle computation to compare against the blocked probe.
    import numpy as np

    from . import oracle

    coeffs = [3.3, 0.02, 0.0, -3.1, 0.0, -0.015]
    t1 = {"kind": "crop", "ox": 8, "oy": 6}
    t2 = {"kind": "crop", "ox": 3, "oy": 4}
    px = np.array([[0, 10, 63], [5, 31, 60]], dtype=np.float64)
    py = np.array([[0, 5, 47], [20, 23, 40]], dtype=np.float64)
    ex, ey = oracle.expected_flow(coeffs, t1, t2, px, py)
    direct = {"expected_flow": [ex.tolist(), ey.tolist()]}
    return {
        "passed": payload == direct,
        "blocked_modules": blocked,
        "sample_expected_flow": direct["expected_flow"],
    }


def audit_oracle_independence() -> dict:
    """Audit that expected displacement comes only from analytic geometry."""
    static = _static_oracle_audit()
    dynamic = _blocked_subprocess_probe()
    violations = (
        len(static["forbidden_imports"])
        + len(static["forbidden_references"])
        + (0 if dynamic["passed"] else 1)
    )
    return {
        **static,
        "dynamic_probe": dynamic,
        "dynamic_probe_passed": bool(dynamic["passed"]),
        "oracle_dependency_violations": int(violations),
    }


def attribution_probe() -> dict:
    """Record whether the pinned library exposes a vector-field target API."""
    import albumentations as A

    public_names = sorted(dir(A))
    matching = [
        name
        for name in public_names
        if any(token in name.lower() for token in ("displacement", "flow", "vector"))
    ]
    return {
        "albumentations_version": A.__version__,
        "public_vector_field_names": matching,
        "has_vector_field_api": bool(matching),
        "tested_library_vector_field_path": False,
        "tested_paths": ["generic-mask target (mask=flow)", "vector-aware reference path"],
        "attribution": (
            "Observed failures are generic-mask-target misuse: the flow array was "
            "passed as a generic mask, which resamples values spatially without "
            "vector component sign/scale/offset operations. The pinned "
            "albumentations==2.0.8 release exposes no displacement/vector-field "
            "target API in dir(albumentations), so this experiment does not test "
            "or impugn Albumentations' later (2.6.2) vector-field support."
        ),
    }
