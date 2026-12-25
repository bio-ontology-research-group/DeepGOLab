from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from protfunc.ontology import Ontology
from protfunc.types import ProteinTermMatrix, TermSpace

FIX = Path(__file__).parents[1] / "fixtures" / "ontology"


def g(i: int) -> str:
    return f"GO:{i:07d}"


def matrix(onto: Ontology, rows: dict[str, dict[int, float]], columns=None, kind="scores") -> ProteinTermMatrix:
    space = onto.term_space() if columns is None else TermSpace(onto.release_id, [g(c) for c in columns])
    triples = [(p, g(t), v) for p, row in rows.items() for t, v in row.items()]
    return ProteinTermMatrix.from_triples(list(rows), space, triples, kind=kind)


def as_dict(m: ProteinTermMatrix) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {p: {} for p in m.proteins.tolist()}
    for p, t, v in m.triples():
        out[p][int(t[3:])] = float(np.round(v, 6))
    return out


@pytest.fixture(scope="session")
def old() -> Ontology:
    return Ontology.load(FIX / "old.obo")


@pytest.fixture(scope="session")
def new() -> Ontology:
    return Ontology.load(FIX / "new.obo")
