"""Shared fixtures for flowendpoint tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flowendpoint.gate import build_evidence  # noqa: E402


@pytest.fixture(scope="session")
def evidence() -> dict:
    return build_evidence(1729)


@pytest.fixture(scope="session")
def cases_by_id(evidence: dict) -> dict:
    return {case["id"]: case for case in evidence["cases"]}


@pytest.fixture(scope="session")
def checked_in_evidence() -> dict:
    return json.loads((ROOT / "reports" / "evidence.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def checked_in_gate() -> dict:
    return json.loads((ROOT / "reports" / "gate.json").read_text(encoding="utf-8"))
