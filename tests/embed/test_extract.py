"""`deepgolab.features.extract`: FASTA reading, the sequence selection, resumability and the stats.

Expected values are counted by hand from the eight sequences of `RECORDS` (lengths 10, 20, ..., 80)
below; the embeddings come from the randomly initialised 32-dimensional ESM-2 of `conftest.py`.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from deepgolab.features import PLMEmbedding
from deepgolab.features.extract import extract, read_fasta, write_fasta
from deepgolab.features.store import seq_key

#: eight distinct sequences of length 10, 20, ..., 80 residues
RECORDS = {f"s{i}": ("ACDEFGHIKL" * i)[: 10 * i] for i in range(1, 9)}


@pytest.fixture
def fasta(tmp_path):
    p = tmp_path / "in.fasta"
    write_fasta(p, {seq_key(s): s for s in RECORDS.values()})
    return p


def _feat(tiny_esm, tmp_path, max_len=1022):
    return PLMEmbedding(tiny_esm, pooling="mean", dtype="float32", max_len=max_len,
                        local_files_only=True, store_root=tmp_path / "store")


def test_read_fasta_keeps_the_first_header_token_and_joins_wrapped_lines(tmp_path):
    p = tmp_path / "w.fasta"
    p.write_text(">abc some description\nACDE\nFGHI\n\n>def\nKLMN\n")
    assert list(read_fasta(p)) == [("abc", "ACDEFGHI"), ("def", "KLMN")]


def test_extract_fills_the_store_and_reports_rates(tiny_esm, fasta, tmp_path):
    feat = _feat(tiny_esm, tmp_path)
    stats = extract(fasta, feat, chunk=3, progress_path=tmp_path / "stats.json")
    assert (stats["sequences_in_fasta"], stats["to_compute"], stats["done"]) == (8, 8, 8)
    # 10 + 20 + ... + 80 = 360 residues, none longer than max_len
    assert stats["residues_total"] == 360 and stats["truncated"] == 0
    assert stats["finished"] is True and stats["rows_in_store_after"] == 8
    assert stats["revision"] is None  # a local directory has no hub revision
    assert json.loads((tmp_path / "stats.json").read_text())["done"] == 8

    keys = [seq_key(s) for s in RECORDS.values()]
    got = feat.store.get(keys)
    assert got.shape == (8, 32)
    # the store must hold what a direct forward pass gives
    direct = feat.embed(list(RECORDS.values()))
    np.testing.assert_allclose(got, direct, atol=1e-5)


def test_extract_is_resumable(tiny_esm, fasta, tmp_path):
    feat = _feat(tiny_esm, tmp_path)
    extract(fasta, feat, chunk=3)
    again = extract(fasta, feat, chunk=3)
    assert (again["already_in_store"], again["to_compute"], again["done"]) == (8, 0, 0)
    assert again["rows_in_store_after"] == 8


def test_limit_takes_the_shortest_and_sample_spreads_over_the_lengths(tiny_esm, fasta, tmp_path):
    short = extract(fasta, _feat(tiny_esm, tmp_path / "a"), limit=3)
    assert short["sequences_requested"] == 3 and short["residues_total"] == 10 + 20 + 30

    # linspace(0, 7, 4).round() = [0, 2, 5, 7] -> the sequences of 10, 30, 60 and 80 residues
    spread = extract(fasta, _feat(tiny_esm, tmp_path / "b"), sample=4)
    assert spread["sequences_requested"] == 4 and spread["residues_total"] == 10 + 30 + 60 + 80


def test_truncation_is_counted_and_applied(tiny_esm, fasta, tmp_path):
    feat = _feat(tiny_esm, tmp_path, max_len=25)
    stats = extract(fasta, feat, chunk=4)
    assert stats["truncated"] == 6                       # 30, 40, 50, 60, 70, 80 residues
    assert stats["residues_computed"] == 10 + 20 + 6 * 25
    # the stored row of the 80-residue sequence equals the embedding of its first 25 residues
    long_seq = RECORDS["s8"]
    row = feat.store.get([seq_key(long_seq)])[0]
    np.testing.assert_allclose(row, feat.embed([long_seq[:25]])[0], atol=1e-5)
