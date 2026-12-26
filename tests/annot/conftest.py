from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from annot_stub_ontology import StubOntology

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "annot"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def ontology() -> StubOntology:
    return StubOntology()
