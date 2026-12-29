"""Deterministic synthetic tests for deepgolab.bench.views."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.bench.views import _digest_view, build_views
from deepgolab.datasets.base import Dataset, SparseView
from deepgolab.features.store import EmbeddingStore, EmbeddingView, encoder_id, seq_key
from deepgolab.hits import HitTable
from deepgolab.predictors.network import Graph
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

TESTS_ROOT = Path(__file__).resolve().parents[1]


def _make_dataset(sequences: dict[str, str], views: dict) -> Dataset:
    pids = sorted(sequences)
    ts = TermSpace("go:2024-01-01:synthetic", np.array(["GO:0000001", "GO:0000002"], dtype=object))
    mat = sp.csr_matrix(np.ones((len(pids), 2), dtype=np.float32))
    labels = ProteinTermMatrix(pids, ts, mat, "labels")
    folds = ["train" if i == 0 else "test" for i in range(len(pids))]
    split = Split(np.asarray(pids, dtype=object), np.asarray(folds, dtype=object))
    return Dataset(
        name="synthetic_bench",
        proteins=ProteinSet(pids, {"sequence": dict(sequences), **views}),
        labels={"mf": labels},
        term_space={"mf": ts},
        splits={"bench": split},
        labels_propagated={"mf": labels},
    )


def test_strict_schema_and_bad_inputs(tmp_path: Path) -> None:
    base, cache = tmp_path / "base", tmp_path / "cache"
    base.mkdir()
    seqs = {"P1": "ACDEF", "P2": "GHIKL"}

    with pytest.raises(ValueError, match="specs"):
        build_views("not_a_list", seqs, base, cache)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="specs"):
        build_views(["not_a_dict"], seqs, base, cache)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="sequences"):
        build_views([], {}, base, cache)
    with pytest.raises(ValueError, match="protein id"):
        build_views([], {"P 1": "ACDEF"}, base, cache)
    with pytest.raises(ValueError, match="sequence"):
        build_views([], {"P1": "ACD123"}, base, cache)
    with pytest.raises(ValueError, match="base directory"):
        build_views([], seqs, tmp_path / "nonexistent", cache)

    bad_file = tmp_path / "file_cache"
    bad_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="cache"):
        build_views([], seqs, base, bad_file)

    bad_specs = [
        {"name": "v1", "kind": "unknown_kind"},
        {"name": "v1", "kind": "custom", "unknown_extra": 1},
        {"name": "v1", "kind": "custom", "normalize": "yes"},
        {"name": "sequence", "kind": "custom"},
        {"name": "taxon", "kind": "custom"},
        {"name": "structure", "kind": "custom"},
        {"name": "not_structure", "kind": "structure", "path": "s.tsv"},
        {"name": "dom", "kind": "domains", "path": "/abs/path.tsv"},
        {"name": "dom", "kind": "domains", "path": "../escape.tsv"},
        {"name": "dom", "kind": "domains", "path": "d.tsv", "values": "score"},
        {"name": "net", "kind": "network", "path": "n.tsv", "output": "hits"},
        {"name": "emb", "kind": "plm", "model": "esm2_t6_8M_UR50D", "pooling": "invalid_pool"},
    ]
    for bad in bad_specs:
        with pytest.raises(ValueError):
            build_views([bad], seqs, base, cache)

    with pytest.raises(ValueError, match="duplicate view name"):
        build_views(
            [{"name": "dup", "kind": "custom"}, {"name": "dup", "kind": "custom"}],
            seqs,
            base,
            cache,
        )
    with pytest.raises(ValueError, match="collides in Dataset.save"):
        build_views(
            [{"name": "a:b", "kind": "custom"}, {"name": "a_b", "kind": "custom"}],
            seqs,
            base,
            cache,
        )


def test_aa_composition_incremental_across_releases_and_no_stale_reuse(tmp_path: Path) -> None:
    base, cache = tmp_path / "base", tmp_path / "cache"
    base.mkdir()
    spec = [{"name": "embedding:aa", "kind": "custom", "feature": "aa_composition"}]

    # Release 1: P1 and P3 share a sequence -> 2 unique sequences computed, 1 deduplicated
    rel1 = {"P1": "ACDEF", "P2": "AAAA", "P3": "acdef"}
    v1, m1 = build_views(spec, rel1, base, cache)
    info1 = m1["views"]["embedding:aa"]
    assert isinstance(v1["embedding:aa"], EmbeddingView)
    assert info1["reused_count"] == 0 and info1["computed_count"] == 2
    assert info1["deduplicated_count"] == 1 and info1["cache_hit"] is False
    arr1 = v1["embedding:aa"].get(["P1", "P2", "P3"])
    assert arr1.shape == (3, 20)
    np.testing.assert_allclose(arr1[0], arr1[2])
    assert arr1[1, 0] == pytest.approx(1.0) and arr1[1, 1:].sum() == pytest.approx(0.0)

    # Release 2: P1 unchanged (reused), P2 mutated to WWWW (no stale AAAA reuse), P4 added, P3 dropped
    rel2 = {"P1": "ACDEF", "P2": "WWWW", "P4": "YYYY"}
    v2, m2 = build_views(spec, rel2, base, cache)
    info2 = m2["views"]["embedding:aa"]
    assert info2["reused_count"] == 1 and info2["computed_count"] == 2 and info2["cache_hit"] is False
    arr2 = v2["embedding:aa"].get(["P1", "P2", "P4"])
    np.testing.assert_allclose(arr2[0], arr1[0])
    # W is index 18 in ACDEFGHIKLMNPQRSTVWY; Y is index 19
    assert arr2[1, 18] == pytest.approx(1.0) and arr2[1, 0] == pytest.approx(0.0)
    assert arr2[2, 19] == pytest.approx(1.0)

    # Re-running Release 2 hits cache completely; precomputed=True also succeeds
    pre_spec = [{"name": "embedding:aa", "kind": "custom", "feature": "aa_composition", "precomputed": True}]
    v2_hit, m2_hit = build_views(pre_spec, rel2, base, cache)
    info_hit = m2_hit["views"]["embedding:aa"]
    assert info_hit["cache_hit"] is True and info_hit["reused_count"] == 3 and info_hit["computed_count"] == 0
    assert info_hit["digest"] == info2["digest"]
    np.testing.assert_allclose(v2_hit["embedding:aa"].get(["P1", "P2", "P4"]), arr2)

    # Precomputed mode rejects an unseen sequence
    with pytest.raises(ValueError, match="precomputed-only"):
        build_views(pre_spec, {**rel2, "P5": "MMMM"}, base, cache)

    # Changing feature parameter (normalize=False) creates distinct cache identity
    raw_spec = [{"name": "embedding:aa", "kind": "custom", "feature": "aa_composition", "normalize": False}]
    v_raw, m_raw = build_views(raw_spec, {"P2": "WWWW"}, base, cache)
    assert m_raw["views"]["embedding:aa"]["cache_key"] != info2["cache_key"]
    assert v_raw["embedding:aa"].get(["P2"])[0, 18] == pytest.approx(4.0)


def test_domains_matrix_network_structure_and_dataset_roundtrip(tmp_path: Path) -> None:
    base, cache = tmp_path / "base", tmp_path / "cache"
    (base / "structures").mkdir(parents=True)
    seqs = {"P1": "ACDEF", "P2": "GHIKL", "P3": "ACDEF"}

    # 1. InterPro-like domains TSV with optional seq_key verification
    (base / "domains.tsv").write_text(
        f"# InterPro hits\nP1\tInterPro:IPR000001;IPR000002\t{seq_key('ACDEF')}\n"
        f"P2\t-\t{seq_key('GHIKL')}\n"
        f"P3\tIPR000002\t{seq_key('ACDEF')}\n"
        "P_EXTRA\tIPR999999\tdeadbeef\n",
        encoding="utf-8",
    )
    # 2. Dense custom numeric NPZ (distinguishes P1 and P3 despite identical sequence!) + keys
    np.savez(
        base / "dense.npz",
        ids=np.array(["P1", "P2", "P3"]),
        keys=np.array([seq_key(seqs["P1"]), seq_key(seqs["P2"]), seq_key(seqs["P3"])]),
        matrix=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        vocab=np.array(["d0", "d1"]),
    )
    # 3. Sparse COO custom numeric NPZ (P3 omitted -> missing='zero')
    np.savez(
        base / "sparse.npz",
        ids=np.array(["P1", "P2"]),
        row=np.array([0, 1]),
        col=np.array([2, 0]),
        data=np.array([0.5, 1.5], dtype=np.float32),
        shape=np.array([2, 3]),
    )
    # 4. Interactions TSV (both SparseView for 'network:ppi' and HitTable for 'hits:ppi')
    (base / "ppi.tsv").write_text("P1\tP2\t0.8\nP1\tP1\t1.0\nP_OUT\tP1\t0.4\n", encoding="utf-8")
    # 5. Structure relative coordinate files
    (base / "structures" / "P1.pdb").write_text("HEADER P1 V1\n", encoding="utf-8")
    (base / "structures" / "P2.cif").write_text("data_P2\n", encoding="utf-8")

    specs = [
        {"name": "domains", "kind": "domains", "path": "domains.tsv", "seq_key_col": 2},
        {"name": "matrix:dense", "kind": "matrix", "path": "dense.npz"},
        {"name": "matrix:sparse", "kind": "matrix", "path": "sparse.npz", "missing": "zero"},
        {"name": "network:ppi", "kind": "network", "path": "ppi.tsv"},
        {"name": "hits:ppi", "kind": "network", "path": "ppi.tsv"},
        {"name": "structure", "kind": "structure", "directory": "structures", "mode": "path"},
    ]
    views, meta = build_views(specs, seqs, base, cache)
    assert meta["totals"]["cache_hits"] == 0

    assert isinstance(views["domains"], SparseView)
    assert views["domains"].vocab.tolist() == ["IPR000001", "IPR000002"]
    np.testing.assert_allclose(views["domains"].get(["P1", "P2", "P3"]).toarray(), [[1, 1], [0, 0], [0, 1]])

    assert isinstance(views["matrix:dense"], EmbeddingView)
    np.testing.assert_allclose(views["matrix:dense"].get(["P1", "P3"]), [[1.0, 2.0], [5.0, 6.0]])

    assert isinstance(views["matrix:sparse"], SparseView)
    np.testing.assert_allclose(
        views["matrix:sparse"].get(["P1", "P2", "P3"]).toarray(), [[0, 0, 0.5], [1.5, 0, 0], [0, 0, 0]]
    )

    assert isinstance(views["network:ppi"], SparseView)
    np.testing.assert_allclose(
        views["network:ppi"].get(["P1", "P2", "P3"]).toarray(), [[0, 0.8, 0], [0.8, 0, 0], [0, 0, 0]]
    )

    assert isinstance(views["hits:ppi"], HitTable)
    g = Graph.from_edges(views["hits:ppi"])
    assert set(g.nodes.tolist()) == {"P1", "P2"}

    assert views["structure"] == {"P1": "structures/P1.pdb", "P2": "structures/P2.cif", "P3": None}

    # Second call reuses every cached view
    _, meta_cached = build_views(specs, seqs, base, cache)
    assert meta_cached["totals"]["cache_hits"] == 6 and meta_cached["totals"]["computed_count"] == 0

    # Round-trip through Dataset.save and Dataset.load
    ds = _make_dataset(seqs, views)
    saved_dir = tmp_path / "saved_ds"
    ds.save(saved_dir)
    loaded = Dataset.load(saved_dir)
    pids = sorted(seqs)
    for vname, orig_v in views.items():
        assert _digest_view(loaded.proteins.views[vname], pids) == meta["views"][vname]["digest"]
    assert loaded.proteins.view("structure") == ["structures/P1.pdb", "structures/P2.cif", None]

    # Updating a structure file invalidates the structure cache (no stale reuse)
    old_struct_digest = meta["views"]["structure"]["source_sha256"]
    (base / "structures" / "P1.pdb").write_text("HEADER P1 V2 UPDATED\n", encoding="utf-8")
    _, meta_updated = build_views([specs[-1]], seqs, base, cache)
    assert meta_updated["views"]["structure"]["cache_hit"] is False
    assert meta_updated["views"]["structure"]["source_sha256"] != old_struct_digest

    # Mutating P1's sequence with stale keys in domains.tsv or dense.npz is rejected
    mutated_seqs = {**seqs, "P1": "ACDEFW"}
    with pytest.raises(ValueError, match="stale"):
        build_views([specs[0]], mutated_seqs, base, cache)
    with pytest.raises(ValueError, match="stale"):
        build_views([specs[1]], mutated_seqs, base, cache)


def test_metadata_is_strictly_deterministic_across_locations(tmp_path: Path) -> None:
    seqs = {"P2": "GHIKL", "P1": "ACDEF"}
    dumps = []
    for sub in ("loc_a", "loc_b"):
        b, c = tmp_path / sub / "base", tmp_path / sub / "cache"
        b.mkdir(parents=True)
        (b / "dom.tsv").write_text("P1\tIPR000001\n", encoding="utf-8")
        (b / "s.tsv").write_text("P1\t1ABC-A\n", encoding="utf-8")
        specs = [
            {"name": "aa", "kind": "custom", "feature": "aa_composition"},
            {"name": "domains", "kind": "domains", "path": "dom.tsv"},
            {"name": "structure", "kind": "structure", "path": "s.tsv", "mode": "id"},
        ]
        _, meta = build_views(specs, seqs, b, c)
        serialized = json.dumps(meta, sort_keys=True)
        assert str(tmp_path) not in serialized
        dumps.append(serialized)
    assert dumps[0] == dumps[1]


def test_precomputed_plm_revision_identity_and_no_torch_import(tmp_path: Path) -> None:
    base, cache = tmp_path / "base", tmp_path / "cache"
    base.mkdir()
    seqs = {"P1": "ACDEF", "P2": "GHIKL"}

    # Seed precomputed EmbeddingStore for revision 'revA'
    enc_a = f"{encoder_id('esm2_t6_8M_UR50D', -1, 'mean', 1022, 'float32', 'truncate')}.rev-revA"
    store = EmbeddingStore(cache / "embeddings", enc_a, dim=4, dtype="float32", config={"rev": "revA"})
    store.put([seq_key("ACDEF"), seq_key("GHIKL")], np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32))

    # Revision mismatch ('revB') is not reused and fails precomputed check
    spec_b = [
        {
            "name": "embedding:plm",
            "kind": "plm",
            "model": "esm2_t6_8M_UR50D",
            "revision": "revB",
            "dtype": "float32",
            "precomputed": True,
        }
    ]
    with pytest.raises(ValueError, match="revB"):
        build_views(spec_b, seqs, base, cache)

    # Verify in fresh Python subprocess that simple views + precomputed PLM never import torch
    code = (
        "import sys; from pathlib import Path; from deepgolab.bench.views import build_views; "
        f"b, c = Path({str(base)!r}), Path({str(cache)!r}); "
        "specs = ["
        "{'name': 'aa', 'kind': 'custom', 'feature': 'aa_composition'}, "
        "{'name': 'embedding:plm', 'kind': 'plm', 'model': 'esm2_t6_8M_UR50D', "
        "'revision': 'revA', 'dtype': 'float32', 'precomputed': True}]; "
        "v, m = build_views(specs, {'P1': 'ACDEF', 'P2': 'GHIKL'}, b, c); "
        "assert v['embedding:plm'].get(['P1']).shape == (1, 4); "
        "assert m['views']['embedding:plm']['model_revision'] == 'revA'; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plm_extracts_missing_sequences_only_and_tracks_local_revision(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from deepgolab.features.plm import PLMEmbedding

    base, cache = tmp_path / "base", tmp_path / "cache"
    model_dir = base / "models" / "tiny_esm"
    model_dir.mkdir(parents=True)
    torch.manual_seed(0)
    cfg = transformers.EsmConfig(
        vocab_size=33,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        pad_token_id=1,
        mask_token_id=32,
        max_position_embeddings=64,
        position_embedding_type="rotary",
    )
    transformers.EsmModel(cfg, add_pooling_layer=False).save_pretrained(model_dir)
    transformers.EsmTokenizer(str(TESTS_ROOT / "fixtures" / "neural" / "esm_vocab.txt")).save_pretrained(
        model_dir
    )

    spec = [
        {
            "name": "embedding:tiny",
            "kind": "plm",
            "model": "models/tiny_esm",
            "dtype": "float32",
            "max_len": 32,
            "local_files_only": True,
            "device": "cpu",
        }
    ]
    calls: list[list[str]] = []
    orig_iter = PLMEmbedding._embed_iter

    def _counted_iter(self, sequences: list[str]):
        calls.append(list(sequences))
        return orig_iter(self, sequences)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(PLMEmbedding, "_embed_iter", _counted_iter)
    try:
        v1, m1 = build_views(spec, {"P1": "ACDEF", "P2": "GHIKL", "P3": "ACDEF"}, base, cache)
        assert len(calls) == 1 and len(calls[0]) == 2
        assert m1["views"]["embedding:tiny"]["reused_count"] == 0
        assert m1["views"]["embedding:tiny"]["computed_count"] == 2
        rev1 = m1["views"]["embedding:tiny"]["model_revision"]
        assert rev1.startswith("local-")

        # Release 2 adds P4 only -> PLMEmbedding runs ONLY on P4's sequence
        v2, m2 = build_views(spec, {"P1": "ACDEF", "P2": "GHIKL", "P4": "MNPQR"}, base, cache)
        assert len(calls) == 2 and calls[1] == ["MNPQR"]
        assert m2["views"]["embedding:tiny"]["reused_count"] == 2
        assert m2["views"]["embedding:tiny"]["computed_count"] == 1
        np.testing.assert_allclose(v2["embedding:tiny"].get(["P1"]), v1["embedding:tiny"].get(["P1"]))

        # Per-residue pooling='none' also round-trips through Dataset.save/load
        res_spec = [{**spec[0], "name": "embedding:res", "pooling": "none"}]
        vr, mr = build_views(res_spec, {"P1": "ACDEF", "P2": "GHI"}, base, cache)
        ds = _make_dataset({"P1": "ACDEF", "P2": "GHI"}, vr)
        ds.save(tmp_path / "res_ds")
        reloaded = Dataset.load(tmp_path / "res_ds")
        assert [a.shape for a in reloaded.proteins.views["embedding:res"].get(["P1", "P2"])] == [
            (5, 16),
            (3, 16),
        ]
        assert (
            _digest_view(reloaded.proteins.views["embedding:res"], ["P1", "P2"])
            == (mr["views"]["embedding:res"]["digest"])
        )
    finally:
        monkeypatch.undo()
