"""Deterministic synthetic tests for ``deepgolab.bench.adapters.export_method``."""

from __future__ import annotations

import importlib
import shutil
import uuid
from pathlib import Path
from typing import Any, get_args

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from deepgolab import deepec, deepgo
from deepgolab.bench.adapters import (
    ALL_REFERENCE_METHODS,
    SUPPORTED_METHODS,
    UNSUPPORTED_METHODS,
    export_method,
)
from deepgolab.datasets.base import Dataset, SparseView
from deepgolab.features.store import EmbeddingStore, EmbeddingView, seq_key
from deepgolab.hits import HitTable
from deepgolab.methods import ReferenceRecipe
from deepgolab.ontology import Ontology
from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix, Split, TermSpace

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_BASE = REPO_ROOT / ".pytest_cache" / "bench_adapters_scratch"

TOY_OBO = """\
format-version: 1.2
data-version: releases/2024-01-01

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0005488
name: binding
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0003824
name: catalytic activity
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0016740
name: transferase activity
namespace: molecular_function
is_a: GO:0003824 ! catalytic activity
"""

TOY_INTERPRO2GO = """\
!version: $Revision: 1.0 $
!date: 2024/01/01 00:00:00
InterPro:IPR000001 Toy binding domain > GO:binding ; GO:0005488
InterPro:IPR000002 Toy catalytic domain > GO:transferase activity ; GO:0016740
"""


@pytest.fixture()
def work_dir():
    """Repo-local temporary workspace under gitignored ``.pytest_cache`` (never touches /tmp)."""
    d = SCRATCH_BASE / uuid.uuid4().hex
    d.mkdir(parents=True, exist_ok=False)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        if SCRATCH_BASE.exists() and not any(SCRATCH_BASE.iterdir()):
            SCRATCH_BASE.rmdir()


def _assert_json_clean(obj: Any) -> None:
    assert not isinstance(obj, (np.ndarray, np.generic, Path))
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_json_clean(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_json_clean(item)
    else:
        assert obj is None or isinstance(obj, (bool, int, float, str))


def _build_go_dataset(
    base: Path,
    *,
    poison_test_labels: bool = False,
    with_official_ipr2go: bool = False,
    namespaced_time_split: bool = False,
) -> tuple[Dataset, Split]:
    base.mkdir(parents=True, exist_ok=True)
    obo_path = base / "src_go.obo"
    obo_path.write_text(TOY_OBO, encoding="utf-8")
    ont = Ontology.load(obo_path, relations=("is_a", "part_of"))

    if namespaced_time_split:
        train_ids = ["t0:P1", "t0:P2", "t0:P3", "t0:P4"]
        valid_ids = ["t05:P1", "t05:P2"]
        test_ids = ["t1:P1", "t1:P2"]
    else:
        train_ids = ["TR1", "TR2", "TR3", "TR4"]
        valid_ids = ["VA1", "VA2"]
        test_ids = ["TE1", "TE2"]
    ids = train_ids + valid_ids + test_ids

    seqs = {
        ids[0]: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS",
        ids[1]: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRT",
        ids[2]: "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        ids[3]: "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWW",
        ids[4]: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRV",
        ids[5]: "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWF",
        ids[6]: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRA",
        ids[7]: "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWA",
    }
    keys = {pid: seq_key(f"{pid}:{seqs[pid]}") for pid in ids}

    store_root = base / "emb_stores"
    plm_store = EmbeddingStore(store_root, "toy_plm", dim=4, dtype="float32")
    vec4 = np.asarray(
        [
            [1.0, 0.0, 0.2, 0.1],
            [0.9, 0.1, 0.2, 0.1],
            [0.0, 1.0, 0.1, 0.2],
            [0.1, 0.9, 0.1, 0.2],
            [0.95, 0.05, 0.2, 0.1],
            [0.05, 0.95, 0.1, 0.2],
            [1.0, 0.0, 0.2, 0.1],
            [0.0, 1.0, 0.1, 0.2],
        ],
        dtype=np.float32,
    )
    plm_store.put([keys[p] for p in ids], vec4)
    plm_view = EmbeddingView(plm_store, keys)

    dom_emb_store = EmbeddingStore(store_root, "toy_domaingo", dim=256, dtype="float32")
    rng = np.random.default_rng(7)
    proto_a = rng.uniform(0.1, 0.9, size=(1, 256)).astype(np.float32)
    proto_b = rng.uniform(0.1, 0.9, size=(1, 256)).astype(np.float32)
    vec256 = np.vstack([proto_a, proto_a * 0.98, proto_b, proto_b * 0.98, proto_a, proto_b, proto_a, proto_b])
    dom_emb_store.put([keys[p] for p in ids], vec256)
    dom_emb_view = EmbeddingView(dom_emb_store, keys)

    # Domains SparseView: IPR000003 is test-only and must not leak into training vocabularies.
    dom_vocab = ["IPR000001", "IPR000002", "IPR000003"]
    dom_mat = sp.csr_matrix(
        np.asarray(
            [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 1, 0],
                [1, 0, 0],
                [0, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
            ],
            dtype=np.float32,
        )
    )
    domains_view = SparseView(ids, dom_vocab, dom_mat)

    # Alignment HitTable including a test->test hit that export_method must strip.
    hit_df = pl.DataFrame(
        {
            "query": [ids[4], ids[5], ids[6], ids[7], ids[6]],
            "target": [ids[0], ids[2], ids[0], ids[2], ids[7]],
            "pident": [92.0, 88.0, 95.0, 90.0, 99.0],
            "length": [36, 36, 36, 36, 36],
            "evalue": [1e-20, 1e-18, 1e-25, 1e-22, 1e-30],
            "bitscore": [120.0, 110.0, 140.0, 130.0, 200.0],
            "qlen": [36, 36, 36, 36, 36],
            "tlen": [36, 36, 36, 36, 36],
            "qcov": [100.0, 100.0, 100.0, 100.0, 100.0],
            "tcov": [100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    hits_view = HitTable(hit_df, meta={"tool": "diamond"})

    # Multi-channel protein networks (including a textmining channel that NetGO must exclude).
    adj_exp = np.zeros((8, 8), dtype=np.float32)
    for u, v, w in (
        (0, 1, 0.9),
        (0, 4, 0.8),
        (0, 6, 0.85),
        (2, 3, 0.9),
        (2, 5, 0.8),
        (2, 7, 0.85),
        (1, 3, 0.1),
    ):
        adj_exp[u, v] = adj_exp[v, u] = w
    adj_coexp = np.zeros((8, 8), dtype=np.float32)
    for u, v, w in ((1, 6, 0.7), (3, 7, 0.75), (0, 2, 0.05)):
        adj_coexp[u, v] = adj_coexp[v, u] = w
    adj_tm = np.zeros((8, 8), dtype=np.float32)
    adj_tm[6, 2] = adj_tm[2, 6] = 0.99

    views = {
        "sequence": seqs,
        "embedding:plm": plm_view,
        "embedding:domaingo": dom_emb_view,
        "domains": domains_view,
        "hits:diamond": hits_view,
        "network:experimental": SparseView(ids, ids, sp.csr_matrix(adj_exp)),
        "network:coexpression": SparseView(ids, ids, sp.csr_matrix(adj_coexp)),
        "network:textmining": SparseView(ids, ids, sp.csr_matrix(adj_tm)),
    }

    # Full matrix has 4 columns including GO:0003674; training term_space restricts to 3 non-root terms.
    all_terms = TermSpace(
        ont.release_id,
        np.asarray(["GO:0003674", "GO:0005488", "GO:0003824", "GO:0016740"], dtype=object),
    )
    paper_terms = TermSpace(
        ont.release_id,
        np.asarray(["GO:0005488", "GO:0003824", "GO:0016740"], dtype=object),
    )

    direct_triples = [
        (ids[0], "GO:0005488", 1.0),
        (ids[1], "GO:0005488", 1.0),
        (ids[2], "GO:0016740", 1.0),
        (ids[3], "GO:0016740", 1.0),
        (ids[4], "GO:0005488", 1.0),
        (ids[5], "GO:0016740", 1.0),
    ]
    if poison_test_labels:
        direct_triples.extend(
            [
                (ids[6], "GO:0005488", 1.0),
                (ids[6], "GO:0016740", 1.0),
                (ids[7], "GO:0005488", 1.0),
            ]
        )
    else:
        direct_triples.append((ids[7], "GO:0016740", 1.0))

    direct_mat = ProteinTermMatrix.from_triples(ids, all_terms, direct_triples, kind="labels")
    prop_mat = ont.propagate(direct_mat, mode="max").select_terms(all_terms)
    prop_mat.kind = "labels"

    meta: dict[str, Any] = {}
    if with_official_ipr2go:
        ipr_path = base / "src_interpro2go"
        ipr_path.write_text(TOY_INTERPRO2GO, encoding="utf-8")
        meta["interpro2go_path"] = str(ipr_path)

    split = Split(
        proteins=np.asarray(ids, dtype=object),
        fold=np.asarray(["train"] * 4 + ["valid"] * 2 + ["test"] * 2, dtype=object),
    )
    ds = Dataset(
        name="synthetic_go",
        proteins=ProteinSet(ids, views),
        labels={"mf": direct_mat},
        labels_propagated={"mf": prop_mat},
        term_space={"mf": paper_terms},
        ontology_path=obo_path,
        splits={"main": split},
        meta=meta,
    )
    return ds, split


def _build_ec_dataset(base: Path, *, poison_test_labels: bool = False) -> tuple[Dataset, Split]:
    base.mkdir(parents=True, exist_ok=True)
    ids = ["E_TR1", "E_TR2", "E_TR3", "E_TR4", "E_TE1", "E_TE2"]
    seqs = {
        "E_TR1": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS",
        "E_TR2": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRT",
        "E_TR3": "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        "E_TR4": "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWW",
        "E_TE1": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRA",
        "E_TE2": "FGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWA",
    }
    keys = {p: seq_key(p) for p in ids}
    store_root = base / "ec_stores"

    proj_store = EmbeddingStore(store_root, "hifinn_proj", dim=4, dtype="float32")
    proj_vecs = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.98, 0.2, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.2, 0.98, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    proj_vecs /= np.linalg.norm(proj_vecs, axis=1, keepdims=True)
    proj_store.put([keys[p] for p in ids], proj_vecs)

    plm_store = EmbeddingStore(store_root, "ec_plm", dim=4, dtype="float32")
    plm_store.put([keys[p] for p in ids], proj_vecs)
    plm_store.put_residue([keys[p] for p in ids], [np.tile(proj_vecs[i], (5, 1)) for i in range(len(ids))])

    hit_df = pl.DataFrame(
        {
            "query": ["E_TE1", "E_TE2"],
            "target": ["E_TR1", "E_TR3"],
            "pident": [95.0, 92.0],
            "length": [36, 36],
            "evalue": [1e-25, 1e-22],
            "bitscore": [140.0, 130.0],
            "qlen": [36, 36],
            "tlen": [36, 36],
            "qcov": [100.0, 100.0],
            "tcov": [100.0, 100.0],
        }
    )

    tspace = TermSpace("ec:synthetic:v1", np.asarray(["EC:1.1.1.1", "EC:2.7.11.1"], dtype=object))
    triples = [
        ("E_TR1", "EC:1.1.1.1", 1.0),
        ("E_TR2", "EC:1.1.1.1", 1.0),
        ("E_TR3", "EC:2.7.11.1", 1.0),
        ("E_TR4", "EC:2.7.11.1", 1.0),
    ]
    if poison_test_labels:
        triples.extend([("E_TE1", "EC:2.7.11.1", 1.0), ("E_TE2", "EC:1.1.1.1", 1.0)])
    labels = ProteinTermMatrix.from_triples(ids, tspace, triples, kind="labels")

    split = Split(
        proteins=np.asarray(ids, dtype=object),
        fold=np.asarray(["train"] * 4 + ["test"] * 2, dtype=object),
    )
    ds = Dataset(
        name="synthetic_ec",
        proteins=ProteinSet(
            ids,
            {
                "sequence": seqs,
                "embedding:proj": EmbeddingView(proj_store, keys),
                "embedding:plm": EmbeddingView(plm_store, keys),
                "hits:diamond": HitTable(hit_df),
            },
        ),
        labels={"ec": labels},
        term_space={"ec": tspace},
        splits={"main": split},
    )
    return ds, split


def test_coverage_matches_reference_recipe_allowlist():
    schema_methods = set(get_args(ReferenceRecipe.model_fields["method"].annotation))
    assert set(ALL_REFERENCE_METHODS) == schema_methods
    assert set(SUPPORTED_METHODS) | set(UNSUPPORTED_METHODS) == schema_methods
    assert set(SUPPORTED_METHODS).isdisjoint(UNSUPPORTED_METHODS)
    assert len(SUPPORTED_METHODS) == 14
    assert set(UNSUPPORTED_METHODS) == {"dpfunc"}


def test_priority_methods_end_to_end_run(work_dir: Path):
    ds, split = _build_go_dataset(work_dir, with_official_ipr2go=False)

    # 1. goPredSim: uses propagated labels (GO:0003824 propagated from GO:0016740) and no test truth.
    gp_in = work_dir / "gopredsim_in"
    gp_out = work_dir / "gopredsim_out"
    gp_report = export_method(ds, split, "mf", "gopredsim", gp_in, views={"embedding": "embedding:plm"})
    _assert_json_clean(gp_report)
    assert gp_report["labels_source"] == "propagated"
    assert gp_report["test_labels_exported"] is False

    gp_summary = importlib.import_module("deepgolab.gopredsim").run(gp_in, gp_out, "mf", {"k": 1})
    assert gp_summary["metrics"] is None
    with np.load(gp_out / "predictions.npz", allow_pickle=False) as z:
        assert "truth" not in z.files
        assert z["ids"].tolist() == ["TE1", "TE2"]
        assert z["terms"].tolist() == ["GO:0005488", "GO:0003824", "GO:0016740"]
        # TE1 matches TR1 (GO:0005488); TE2 matches TR3 (propagated GO:0003824 + GO:0016740).
        assert float(z["scores"][0, 0]) == pytest.approx(1.0)
        assert float(z["scores"][1, 1]) == pytest.approx(1.0)
        assert float(z["scores"][1, 2]) == pytest.approx(1.0)

    # 2. Domain-PFP: DomainGO-prob embeddings + BLAST + PPI multimodal run.
    dp_in = work_dir / "domainpfp_in"
    dp_out = work_dir / "domainpfp_out"
    dp_out.mkdir()
    dp_report = export_method(
        ds,
        split,
        "mf",
        "domainpfp",
        dp_in,
        views={"embedding": "embedding:domaingo", "hits": "hits:diamond", "network": "network:experimental"},
    )
    _assert_json_clean(dp_report)
    dp_summary = importlib.import_module("deepgolab.domainpfp").run(
        dp_in, dp_out, "mf", {"k_neighbors": 2, "use_blast": True, "use_ppi": True}
    )
    assert dp_summary["metrics"] is None
    with np.load(dp_out / "predictions.npz", allow_pickle=False) as z:
        assert "truth" not in z.files
        assert z["scores"].shape == (2, 3)
        assert float(z["scores"][0, 0]) > float(z["scores"][0, 2])

    # 3a. InterPro2GO empirical mode (no official mapping file needed).
    ipr_emp_in = work_dir / "ipr_emp_in"
    ipr_emp_out = work_dir / "ipr_emp_out"
    ipr_emp_out.mkdir()
    ipr_emp_rep = export_method(ds, split, "mf", "interpro2go", ipr_emp_in)
    assert ipr_emp_rep["recommended_params"] == {"mapping_mode": "empirical"}
    ipr_mod = importlib.import_module("deepgolab.interpro2go")
    emp_summary = ipr_mod.run(ipr_emp_in, ipr_emp_out, "mf", {"mapping_mode": "empirical"})
    assert emp_summary["evaluation"] is None

    # 3b. InterPro2GO official mode when ds.meta["interpro2go_path"] is supplied.
    ds_off, _ = _build_go_dataset(work_dir / "off", with_official_ipr2go=True)
    ipr_off_in = work_dir / "ipr_off_in"
    ipr_off_out = work_dir / "ipr_off_out"
    ipr_off_out.mkdir()
    ipr_off_rep = export_method(ds_off, split, "mf", "interpro2go", ipr_off_in)
    assert ipr_off_rep["recommended_params"] == {"mapping_mode": "official"}
    off_summary = ipr_mod.run(ipr_off_in, ipr_off_out, "mf", {})
    assert off_summary["evaluation"] is None
    with np.load(ipr_off_out / "predictions.npz", allow_pickle=False) as z:
        assert "truth" not in z.files
        assert z["scores"].tolist() == [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]


@pytest.mark.parametrize(
    ("method", "views", "run_params"),
    [
        ("blast2go", None, {"annotation_cutoff": 10.0}),
        ("wei2go", None, {"min_total_score": 1.0}),
        ("genemania", {"network": "network:experimental,network:coexpression"}, {}),
        ("fastsinksource", {"network": "network:experimental,network:coexpression"}, {"max_iters": 20}),
        (
            "mashup",
            {"network": "network:experimental,network:coexpression"},
            {"ndim": 3, "svm_c_grid": [1.0], "svm_gamma_grid": [0.1], "cv_folds": 2},
        ),
        (
            "deepnf",
            {"network": "network:experimental,network:coexpression"},
            {
                "branch_dim": 4,
                "bottleneck_dim": 3,
                "epochs": 1,
                "batch_size": 4,
                "svm_c_grid": [1.0],
                "svm_gamma_grid": [0.1],
                "cv_folds": 2,
            },
        ),
        ("golabeler", None, {"kmer_size": 1, "ltr_n_estimators": 2, "candidate_top_k": 3}),
        ("netgo", None, {"kmer_size": 1, "ltr_n_estimators": 2, "candidate_top_k": 3}),
    ],
)
def test_homology_network_and_ltr_methods_end_to_end(
    work_dir: Path,
    method: str,
    views: dict[str, str] | None,
    run_params: dict[str, Any],
):
    ds, split = _build_go_dataset(work_dir)
    exp_dir = work_dir / f"{method}_in"
    run_dir = work_dir / f"{method}_out"
    run_dir.mkdir()

    report = export_method(ds, split, "mf", method, exp_dir, views=views)
    _assert_json_clean(report)
    assert report["test_labels_exported"] is False
    if method == "netgo":
        # Verify textmining channel was automatically excluded from NetGO network export.
        assert "network:textmining" not in report["views_used"]["network"]

    summary = importlib.import_module(f"deepgolab.{method}").run(exp_dir, run_dir, "mf", run_params)
    assert summary["method"] == method
    assert (run_dir / "predictions.npz").is_file()


def test_sequence_neural_and_ec_methods_end_to_end(work_dir: Path):
    # 1. DeepGO inference using pre-initialized deterministic weights (no training job).
    go_ds, go_split = _build_go_dataset(work_dir / "go_seq")
    dg_in = work_dir / "deepgo_in"
    dg_out = work_dir / "deepgo_out"
    dg_out.mkdir()
    dg_rep = export_method(go_ds, go_split, "mf", "deepgo", dg_in)
    _assert_json_clean(dg_rep)

    ont = Ontology.load(dg_in / "go.obo", relations=("is_a",))
    hier = deepgo.build_hierarchy(["GO:0005488", "GO:0003824", "GO:0016740"], ontology=ont)
    dg_model = deepgo.DeepGONetwork(
        hier,
        max_ngrams=34,
        embedding_dim=4,
        conv_filters=2,
        conv_kernel=3,
        pool_length=2,
        pool_stride=1,
        use_ppi=False,
        shared_dim=8,
        node_dim=4,
    )
    deepgo.save_weights_npz(dg_model, dg_in / "mf_weights.npz")
    dg_sum = deepgo.run(
        dg_in,
        dg_out,
        "mf",
        {
            "max_seq_len": 36,
            "max_ngrams": 34,
            "embedding_dim": 4,
            "conv_filters": 2,
            "conv_kernel": 3,
            "pool_length": 2,
            "pool_stride": 1,
            "use_ppi": False,
            "shared_dim": 8,
            "node_dim": 4,
        },
    )
    assert dg_sum["mode"] == "inference"
    assert dg_sum["metrics"] is None

    # 2. DeepEC inference with pre-saved tiny cascade weights + exported homology fallback hits.
    ec_ds, ec_split = _build_ec_dataset(work_dir / "ec_seq")
    de_in = work_dir / "deepec_in"
    de_out = work_dir / "deepec_out"
    de_out.mkdir()
    de_rep = export_method(ec_ds, ec_split, "ec", "deepec", de_in, views={"hits": "hits:diamond"})
    _assert_json_clean(de_rep)
    common = dict(window_len=40, conv_filters=2, kernel_sizes=(4, 8, 16), hidden_dim=4, hidden_layers=1)
    cascade = deepec.DeepECCascade(
        binary_cnn=deepec.DeepECCNN(2, **common),
        ec3_cnn=deepec.DeepECCNN(2, **common),
        ec4_cnn=deepec.DeepECCNN(2, **common),
        terms_3d=("EC:1.1.1", "EC:2.7.11"),
        terms_4d=("EC:1.1.1.1", "EC:2.7.11.1"),
    )
    deepec.save_cascade_npz(cascade, de_in / "cascade_weights.npz")
    de_sum = deepec.run(
        de_in,
        de_out,
        "ec",
        {"window_len": 40, "conv_filters": 2, "hidden_dim": 4, "hidden_layers": 1},
    )
    assert de_sum["mode"] == "inference"
    assert de_sum["metrics"] is None

    # 3. HiFi-NN exact k-NN retrieval (train=False) from pre-projected EmbeddingView + residue export check.
    hf_in = work_dir / "hifinn_in"
    hf_out = work_dir / "hifinn_out"
    hf_out.mkdir()
    hf_rep = export_method(
        ec_ds, ec_split, "ec", "hifinn", hf_in, views={"projected_embedding": "embedding:proj"}
    )
    assert hf_rep["requires_training"] is False
    hf_sum = importlib.import_module("deepgolab.hifinn").run(hf_in, hf_out, "ec", {"output_dim": 4, "k": 2})
    assert hf_sum["method"] == "hifinn"
    with np.load(hf_out / "predictions.npz", allow_pickle=False) as z:
        assert "truth" not in z.files
        assert float(z["scores"][0, 0]) > 0.9
        assert float(z["scores"][1, 1]) > 0.9

    hf_res_in = work_dir / "hifinn_res_in"
    hf_res_rep = export_method(
        ec_ds, ec_split, "ec", "hifinn", hf_res_in, views={"embedding": "embedding:plm"}
    )
    assert hf_res_rep["recommended_params"]["per_residue"] is True
    with np.load(hf_res_in / "queries.npz", allow_pickle=False) as qz:
        assert "residue_embeddings" in qz.files and "lengths" in qz.files


def test_zero_test_label_leakage_and_namespaced_time_split(work_dir: Path):
    """Mutating test-fold labels must leave exported files and predictions byte/value-identical."""
    ds_clean, split = _build_go_dataset(
        work_dir / "clean", poison_test_labels=False, namespaced_time_split=True
    )
    ds_poison, _ = _build_go_dataset(work_dir / "poison", poison_test_labels=True, namespaced_time_split=True)

    checks: list[tuple[str, dict[str, str] | None, dict[str, Any]]] = [
        ("gopredsim", {"embedding": "embedding:plm"}, {"k": 1}),
        (
            "domainpfp",
            {"embedding": "embedding:domaingo", "hits": "hits:diamond"},
            {"k_neighbors": 2, "use_blast": True},
        ),
        ("interpro2go", None, {"mapping_mode": "empirical"}),
        ("blast2go", None, {"annotation_cutoff": 10.0}),
        ("genemania", {"network": "network:experimental"}, {}),
        (
            "mashup",
            {"network": "network:experimental"},
            {"ndim": 3, "svm_c_grid": [1.0], "svm_gamma_grid": [0.1], "cv_folds": 2},
        ),
        ("golabeler", None, {"kmer_size": 1, "ltr_n_estimators": 2, "candidate_top_k": 3}),
    ]
    for method, views, params in checks:
        in_a, in_b = work_dir / f"{method}_a", work_dir / f"{method}_b"
        out_a, out_b = work_dir / f"{method}_out_a", work_dir / f"{method}_out_b"
        out_a.mkdir()
        out_b.mkdir()
        rep_a = export_method(ds_clean, split, "mf", method, in_a, views=views)
        rep_b = export_method(ds_poison, split, "mf", method, in_b, views=views)
        assert rep_a["files"] == rep_b["files"]

        # Verify restricted hits never target non-train proteins even when test->test hit was in HitTable.
        if method == "blast2go":
            exported_hits = HitTable.load(in_a / "hits").table
            assert set(exported_hits["target"].to_list()) <= set(split.ids("train").tolist())

        mod = importlib.import_module(f"deepgolab.{method}")
        mod.run(in_a, out_a, "mf", params)
        mod.run(in_b, out_b, "mf", params)
        with (
            np.load(out_a / "predictions.npz", allow_pickle=False) as za,
            np.load(out_b / "predictions.npz", allow_pickle=False) as zb,
        ):
            sc_key = "scores" if "scores" in za.files else "data"
            np.testing.assert_array_equal(za[sc_key], zb[sc_key])

    # EC zero-leakage check + direct-labels fallback (labels_propagated is empty).
    ec_clean, ec_split = _build_ec_dataset(work_dir / "ec_clean", poison_test_labels=False)
    ec_poison, _ = _build_ec_dataset(work_dir / "ec_poison", poison_test_labels=True)
    saved_ec = Dataset.load(ec_clean.save(work_dir / "ec_saved_ds"))
    rep_ec_a = export_method(
        saved_ec, ec_split, "ec", "hifinn", work_dir / "hf_a", views={"projected_embedding": "embedding:proj"}
    )
    rep_ec_b = export_method(
        ec_poison,
        ec_split,
        "ec",
        "hifinn",
        work_dir / "hf_b",
        views={"projected_embedding": "embedding:proj"},
    )
    assert rep_ec_a["labels_source"] == "direct"
    assert rep_ec_a["files"] == rep_ec_b["files"]
    hifinn_mod = importlib.import_module("deepgolab.hifinn")
    (work_dir / "hf_out_a").mkdir()
    (work_dir / "hf_out_b").mkdir()
    hifinn_mod.run(work_dir / "hf_a", work_dir / "hf_out_a", "ec", {"output_dim": 4, "k": 2})
    hifinn_mod.run(work_dir / "hf_b", work_dir / "hf_out_b", "ec", {"output_dim": 4, "k": 2})
    with (
        np.load(work_dir / "hf_out_a" / "predictions.npz", allow_pickle=False) as ha,
        np.load(work_dir / "hf_out_b" / "predictions.npz", allow_pickle=False) as hb,
    ):
        np.testing.assert_array_equal(ha["scores"], hb["scores"])


def test_refuses_unsupported_and_invalid_inputs(work_dir: Path):
    ds, split = _build_go_dataset(work_dir)
    ec_ds, ec_split = _build_ec_dataset(work_dir / "ec")

    # Unsupported DPFunc (missing 3D contact graphs in Dataset).
    with pytest.raises(ValueError, match="DPFunc requires per-protein 3D C-alpha"):
        export_method(ds, split, "mf", "dpfunc", work_dir / "bad_dpfunc")

    # Unknown method and bad types.
    with pytest.raises(ValueError, match="Unknown ReferenceRecipe method"):
        export_method(ds, split, "mf", "not_a_method", work_dir / "bad_m")
    with pytest.raises(TypeError, match="ds must be"):
        export_method("not_ds", split, "mf", "gopredsim", work_dir / "bad_ds")  # type: ignore[arg-type]

    # Aspect / method mismatch.
    with pytest.raises(ValueError, match="requires aspect='ec'"):
        export_method(ds, split, "mf", "deepec", work_dir / "bad_asp1")
    with pytest.raises(ValueError, match="requires GO aspect"):
        export_method(ec_ds, ec_split, "ec", "gopredsim", work_dir / "bad_asp2")

    # Strict ViewsConfig: unknown keys, non-string values, or role disallowed for method.
    with pytest.raises(ValueError):
        export_method(ds, split, "mf", "gopredsim", work_dir / "bad_v1", views={"unknown_role": "x"})
    with pytest.raises(ValueError):
        export_method(ds, split, "mf", "gopredsim", work_dir / "bad_v2", views={"embedding": 123})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="Unsupported view role"):
        export_method(ds, split, "mf", "gopredsim", work_dir / "bad_v3", views={"hits": "hits:diamond"})

    # Multiple embedding views without explicit disambiguation must refuse rather than guess.
    with pytest.raises(ValueError, match="Multiple candidate views for role 'embedding'"):
        export_method(ds, split, "mf", "gopredsim", work_dir / "ambig_emb")

    # Domain-PFP refuses raw binary domain SparseView when no DomainGO-prob EmbeddingView exists.
    dom_only_ds = Dataset(
        name="dom_only",
        proteins=ProteinSet(ds.proteins.ids, {"domains": ds.proteins.views["domains"]}),
        labels=ds.labels,
        term_space=ds.term_space,
    )
    with pytest.raises(ValueError, match="raw binary domain SparseView cannot substitute"):
        export_method(dom_only_ds, split, "mf", "domainpfp", work_dir / "bad_dompfp")

    # Passing a non-protein feature SparseView as 'network' is rejected.
    with pytest.raises(ValueError, match="no overlap with Dataset protein IDs"):
        export_method(ds, split, "mf", "genemania", work_dir / "bad_net", views={"network": "domains"})

    # InterPro2GO rejects non-IPR domain signatures.
    pfam_sv = SparseView(ds.proteins.ids, ["PF00001"], sp.csr_matrix(np.ones((8, 1), dtype=np.float32)))
    pfam_ds = Dataset(
        name="pfam_ds",
        proteins=ProteinSet(ds.proteins.ids, {"domains": pfam_sv}),
        labels=ds.labels,
        term_space=ds.term_space,
        ontology_path=ds.ontology_path,
    )
    with pytest.raises(ValueError, match="IPR######"):
        export_method(pfam_ds, split, "mf", "interpro2go", work_dir / "bad_ipr")

    # Blast2GO / Wei2GO refuse HitTable lacking evalue (no fabricated evalues).
    no_ev_hits = HitTable(
        pl.DataFrame({"query": ["TE1"], "target": ["TR1"], "pident": [90.0], "bitscore": [100.0]})
    )
    no_ev_ds = Dataset(
        name="no_ev",
        proteins=ProteinSet(ds.proteins.ids, {"hits": no_ev_hits}),
        labels=ds.labels,
        term_space=ds.term_space,
        ontology_path=ds.ontology_path,
    )
    with pytest.raises(ValueError, match="non-null 'evalue'"):
        export_method(no_ev_ds, split, "mf", "wei2go", work_dir / "bad_wei2go")

    # GOLabeler refuses 2-way split lacking a held-out LTR/valid fold.
    two_way = Split(
        proteins=ds.proteins.ids,
        fold=np.asarray(["train"] * 6 + ["test"] * 2, dtype=object),
    )
    with pytest.raises(ValueError, match="held-out LTR fold"):
        export_method(ds, two_way, "mf", "golabeler", work_dir / "bad_ltr")

    # Ontology release mismatch between labels and term_space is rejected.
    bad_ts_ds = Dataset(
        name="mismatch",
        proteins=ds.proteins,
        labels=ds.labels,
        term_space={"mf": TermSpace("go:1999-01-01:deadbeef", ds.term_space["mf"].terms)},
    )
    with pytest.raises(OntologyMismatch):
        export_method(
            bad_ts_ds, split, "mf", "gopredsim", work_dir / "bad_ont", views={"embedding": "embedding:plm"}
        )
