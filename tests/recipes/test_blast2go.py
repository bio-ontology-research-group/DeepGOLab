"""Deterministic numerical and schema tests for Blast2GO (Conesa 2005) and Wei2GO (Reijnders 2022)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from deepgolab import blast2go, wei2go
from deepgolab.types import ProteinTermMatrix

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "recipes" / "methods"

TOY_OBO = """\
format-version: 1.2
data-version: releases/2026-01-01

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0000001
name: catalytic_parent
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000002
name: kinase_child_a
namespace: molecular_function
alt_id: GO:0099992
is_a: GO:0000001

[Term]
id: GO:0000006
name: tyrosine_kinase_leaf
namespace: molecular_function
is_a: GO:0000002

[Term]
id: GO:0000003
name: ligase_child_b
namespace: molecular_function
is_a: GO:0000001

[Term]
id: GO:0000004
name: binding_branch
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000005
name: dna_binding_leaf
namespace: molecular_function
relationship: part_of GO:0000004

[Term]
id: GO:0000099
name: obsolete_term
namespace: molecular_function
is_obsolete: true

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0000010
name: phosphorylation_process
namespace: biological_process
is_a: GO:0008150

[Term]
id: GO:0000011
name: protein_phosphorylation_leaf
namespace: biological_process
is_a: GO:0000010
"""


@pytest.mark.parametrize("name", ["blast2go", "wei2go"])
def test_recipe_yaml_top_keys_and_types(name: str) -> None:
    path = RECIPES / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"method", "protocol", "params", "benchmark"}
    assert data["method"] == name
    assert data["protocol"] == "reference"
    assert isinstance(data["params"], dict)
    for k, v in data["params"].items():
        assert not (isinstance(v, str) and k.endswith(("cutoff", "evalue", "weight", "threshold", "score")))


def test_blast2go_run_numerical_abstraction_domains_and_annex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    in_dir = tmp_path / "input"
    out_mf = tmp_path / "out" / "mf"
    out_bp = tmp_path / "out" / "bp"
    in_dir.mkdir(parents=True)
    out_mf.mkdir(parents=True)
    out_bp.mkdir(parents=True)

    (in_dir / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (in_dir / "queries.txt").write_text("Q1\nQ2\nQ3\n", encoding="utf-8")

    # T1 uses alt_id GO:0099992 -> resolves to GO:0000002; T4 has NOT on GO:0000005 and obsolete GO:0000099.
    (in_dir / "annotations.tsv").write_text(
        "protein\tterm\tevidence\tqualifier\n"
        "T1\tGO:0099992\tIEA\t\n"
        "T1\tGO:0000010\tIEA\t\n"
        "T2\tGO:0000003\tIEA\t\n"
        "T3\tGO:0000004\tIDA\t\n"
        "T4\tGO:0000002\tIDA\t\n"
        "T4\tGO:0000005\tIDA\tNOT\n"
        "T4\tGO:0000099\tIDA\t\n",
        encoding="utf-8",
    )

    # Q1: T1 (75 * 0.7 = 52.5) and T2 (74 * 0.7 = 51.8); T4 row fails evalue_cutoff (1e-3 > 1e-6);
    #     T3 row fails min_hsp_length (20 < 33).
    # Q2: T4 (80 * 1.0 = 80.0 -> GO:0000002) and T3 (60 * 1.0 = 60.0 -> GO:0000004).
    (in_dir / "hits.tsv").write_text(
        "query\ttarget\tpident\tlength\tevalue\tbitscore\n"
        "Q1\tsp|T1|HIT1\t75.0\t100\t1e-20\t130.0\n"
        "Q1\tT2\t74.0\t90\t1e-18\t120.0\n"
        "Q1\tT4\t99.0\t150\t1e-3\t250.0\n"
        "Q1\tT3\t95.0\t20\t1e-12\t90.0\n"
        "Q2\tT4\t80.0\t120\t1e-30\t210.0\n"
        "Q2\tT3\t60.0\t85\t1e-14\t105.0\n",
        encoding="utf-8",
    )

    # InterPro domain on Q2 refines GO:0000004 to its part_of child GO:0000005.
    (in_dir / "interpro2go").write_text(
        "!interpro2go\n"
        "InterPro:IPR000001 DNA binding domain > GO:dna_binding_leaf ; GO:0000005\n",
        encoding="utf-8",
    )
    (in_dir / "domain_hits.tsv").write_text(
        "protein\tsignature\n"
        "Q2\tIPR000001\n",
        encoding="utf-8",
    )

    # Annex maps MF GO:0000001 -> BP GO:0000011 (more specific child of GO:0000010).
    (in_dir / "annex.tsv").write_text(
        "GO:0000001\tGO:0000011\n",
        encoding="utf-8",
    )
    (in_dir / "mf-truth.tsv").write_text(
        "protein\tterm\n"
        "Q1\tGO:0000001\n"
        "Q2\tGO:0000002\n"
        "Q2\tGO:0000005\n",
        encoding="utf-8",
    )

    params = yaml.safe_load((RECIPES / "blast2go.yaml").read_text(encoding="utf-8"))["params"]
    summary = blast2go.run(in_dir, out_mf, "mf", params)

    # Returned dict must be strictly JSON-serializable with no arrays/matrices.
    dumped = json.dumps(summary, allow_nan=False)
    assert json.loads(dumped) == summary
    assert summary["input_counts"]["queries"] == 3
    assert summary["input_counts"]["raw_hits"] == 6
    assert summary["input_counts"]["hits_after_evalue"] == 5
    assert summary["input_counts"]["hits_after_hsp_length"] == 4
    assert summary["output_counts"]["annotated_queries"] == 2
    assert summary["output_counts"]["unannotated_queries"] == 1
    assert summary["output_counts"]["blast_leaf_annotations"] == 3
    assert summary["output_counts"]["domain_added"] == 1
    assert summary["output_counts"]["general_terms_pruned"] == 1
    assert summary["output_counts"]["leaf_annotations"] == 3
    assert summary["evaluation"]["cafa_fmax"] == pytest.approx(1.0)
    assert summary["evaluation"]["deepgo_fmax"] == pytest.approx(1.0)

    # Verify all NPZ files load with allow_pickle=False and check exact candidate decomposition.
    npz_files = (
        "raw_scores.npz",
        "leaf_annotations.npz",
        "propagated_annotations.npz",
        "predictions.npz",
    )
    for npz_name in npz_files:
        with np.load(out_mf / npz_name, allow_pickle=False) as z:
            assert len(z.files) >= 5

    raw = np.load(out_mf / "raw_scores.npz", allow_pickle=False)
    proteins = raw["proteins"].tolist()
    terms = raw["terms"].tolist()
    indptr = raw["indptr"]
    assert proteins == ["Q1", "Q2", "Q3"]

    def row_decomp(q_idx: int) -> dict[str, tuple[float, float, float, bool]]:
        lo, hi = int(indptr[q_idx]), int(indptr[q_idx + 1])
        return {
            terms[int(raw["indices"][k])]: (
                float(raw["as_data"][k]),
                float(raw["dt_data"][k]),
                float(raw["at_data"][k]),
                bool(raw["selected"][k]),
            )
            for k in range(lo, hi)
        }

    q1_scores = row_decomp(0)
    assert q1_scores["GO:0000002"] == pytest.approx((52.5, 52.5, 0.0, False))
    assert q1_scores["GO:0000003"] == pytest.approx((51.8, 51.8, 0.0, False))
    assert q1_scores["GO:0000001"] == pytest.approx((57.5, 52.5, 5.0, True))

    q2_scores = row_decomp(1)
    assert q2_scores["GO:0000002"] == pytest.approx((80.0, 80.0, 0.0, True))
    assert q2_scores["GO:0000001"] == pytest.approx((80.0, 80.0, 0.0, False))
    assert q2_scores["GO:0000004"] == pytest.approx((60.0, 60.0, 0.0, False))
    assert q2_scores["GO:0000005"] == pytest.approx((100.0, 100.0, 0.0, True))
    assert row_decomp(2) == {}

    leaf_mat = ProteinTermMatrix.load(out_mf / "leaf_annotations")
    assert set(leaf_mat.triples()) == {
        ("Q1", "GO:0000001", 1.0),
        ("Q2", "GO:0000002", 1.0),
        ("Q2", "GO:0000005", 1.0),
    }
    prop_mat = ProteinTermMatrix.load(out_mf / "propagated_annotations")
    q2_prop = {t for p, t, _ in prop_mat.triples() if p == "Q2"}
    assert q2_prop == {"GO:0003674", "GO:0000001", "GO:0000002", "GO:0000004", "GO:0000005"}

    # Strict Götz 2008 Table 2 style zeros IEA, raises cutoff to 75, and disables abstraction & domains.
    out_strict = tmp_path / "out_strict" / "mf"
    out_strict.mkdir(parents=True)
    strict_summary = blast2go.run(
        in_dir, out_strict, "mf", {**params, "style": "strict", "use_domains": False}
    )
    assert strict_summary["output_counts"]["annotated_queries"] == 1
    strict_leaves = ProteinTermMatrix.load(out_strict / "leaf_annotations")
    assert set(strict_leaves.triples()) == {("Q2", "GO:0000002", 1.0)}

    # BP run: Q1 has direct BP mapping GO:0000010 (75*0.7=52.5 < 55), while Annex derives GO:0000011
    # from MF GO:0000001 for both Q1 (direct MF GO:0000001) and Q2 (implied ancestor of MF GO:0000002).
    bp_summary = blast2go.run(in_dir, out_bp, "bp", params)
    assert bp_summary["output_counts"]["annex_added"] == 2
    bp_leaves = ProteinTermMatrix.load(out_bp / "leaf_annotations")
    assert set(bp_leaves.triples()) == {
        ("Q1", "GO:0000011", 1.0),
        ("Q2", "GO:0000011", 1.0),
    }


def test_wei2go_run_closed_form_equations_and_script_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    in_dir = tmp_path / "wei_in"
    out_paper = tmp_path / "wei_out_paper" / "mf"
    out_script = tmp_path / "wei_out_script" / "mf"
    in_dir.mkdir(parents=True)
    out_paper.mkdir(parents=True)
    out_script.mkdir(parents=True)

    (in_dir / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (in_dir / "queries.txt").write_text("Q1\nQ2\n", encoding="utf-8")

    # 8 IEA rows vs 2 non-IEA (IDA) rows across GOA -> exact P = 8 / 2 = 4.0 -> log2(P) = 2.0.
    # Four distinct MF proteins (U1..U4) -> root count C(GO:0003674) = 4:
    #   GO:0000006: {U1} -> count 1 -> IC = log10(4)
    #   GO:0000002: {U1} -> count 1 -> IC = log10(4)
    #   GO:0000003: {U2} -> count 1 -> IC = log10(4)
    #   GO:0000001: {U1, U2, U3} -> count 3 -> IC = log10(4/3)
    #   GO:0000004: {U1, U2, U3, U4} -> count 4 -> IC = 0.0
    (in_dir / "annotations.tsv").write_text(
        "protein\tterm\tevidence\n"
        "U1\tGO:0000006\tIDA\n"
        "U1\tGO:0000004\tIEA\n"
        "U2\tGO:0000003\tIEA\n"
        "U2\tGO:0000004\tIEA\n"
        "U3\tGO:0000001\tIEA\n"
        "U3\tGO:0000004\tIEA\n"
        "U4\tGO:0000004\tIEA\n"
        "U4\tGO:0000005\tIDA\n"
        "U1\tGO:0000010\tIEA\n"
        "U2\tGO:0000010\tIEA\n",
        encoding="utf-8",
    )

    (in_dir / "pfam2go").write_text(
        "!pfam2go\n"
        "Pfam:PF00001 Ligase domain > GO:ligase_child_b ; GO:0000003\n",
        encoding="utf-8",
    )

    # Headerless 12-col DIAMOND outfmt 6:
    # Q1 -> sp|U1|UNI1 with E = 1e-10 (-log10 E = 10.0); E = 2.5 row is > 1.0 and must be dropped.
    (in_dir / "diamond.tab").write_text(
        "Q1\tsp|U1|UNI1\t85.0\t120\t18\t0\t1\t120\t1\t120\t1e-10\t210.0\n"
        "Q1\tU2\t40.0\t60\t36\t0\t1\t60\t1\t60\t2.5\t35.0\n",
        encoding="utf-8",
    )

    # Standard HMMER3 hmmscan --tblout with profile name in col 1 and versioned PF00001.21 in col 2.
    (in_dir / "hmmscan.tbl").write_text(
        "# target name accession query name accession E-value score bias\n"
        "Ligase_dom PF00001.21 Q1 - 1e-5 58.0 0.0\n"
        "Ligase_dom PF00001.21 Q2 - 3.2 12.0 0.0\n",
        encoding="utf-8",
    )

    params = yaml.safe_load((RECIPES / "wei2go.yaml").read_text(encoding="utf-8"))["params"]
    summary = wei2go.run(in_dir, out_paper, "mf", {**params, "min_total_score": 5.0})

    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["evidence_weighting"] == {
        "iea_annotations": 8,
        "non_iea_annotations": 2,
        "ratio_p": pytest.approx(4.0),
        "log2_p_multiplier": pytest.approx(2.0),
    }
    assert summary["input_counts"]["raw_diamond_hits"] == 2
    assert summary["input_counts"]["kept_diamond_hits"] == 1
    assert summary["input_counts"]["raw_hmmscan_hits"] == 2
    assert summary["input_counts"]["kept_hmmscan_hits"] == 1
    assert summary["output_counts"]["queries_with_predictions"] == 1
    assert summary["output_counts"]["queries_without_predictions"] == 1
    assert summary["output_counts"]["all_predictions"] == 5
    # Only GO:0000006 and GO:0000002 (~6.0206) exceed min_total_score=5.0.
    assert summary["output_counts"]["thresholded_predictions"] == 2

    for npz_name in ("raw_scores.npz", "predictions.npz", "propagated_predictions.npz"):
        with np.load(out_paper / npz_name, allow_pickle=False) as z:
            assert len(z.files) >= 5

    raw = np.load(out_paper / "raw_scores.npz", allow_pickle=False)
    terms = raw["terms"].tolist()
    lo, hi = int(raw["indptr"][0]), int(raw["indptr"][1])
    assert int(raw["indptr"][2]) == hi  # Q2 has 0 surviving hits

    q1 = {
        terms[int(raw["indices"][k])]: {
            "w0": float(raw["w0_data"][k]),
            "w": float(raw["w_data"][k]),
            "inc": float(raw["inc_data"][k]),
            "gs": float(raw["gs_data"][k]),
            "ts": float(raw["ts_data"][k]),
        }
        for k in range(lo, hi)
    }

    ic_leaf = math.log10(4.0)
    ic_0001 = math.log10(4.0 / 3.0)

    # GO:0000006 and GO:0000002 share MICA GO:0000002 with identical IC = log10(4), so Sim = 1.0 >= 0.7
    # and GS(0006) = GS(0002) = 20/35 + 20/35 = 40/35 -> InC / GS = 0.5.
    assert q1["GO:0000006"] == pytest.approx(
        {"w0": 20.0, "w": 20.0, "inc": 20.0 / 35.0, "gs": 40.0 / 35.0, "ts": 10.0 * ic_leaf}
    )
    assert q1["GO:0000002"] == pytest.approx(
        {"w0": 0.0, "w": 20.0, "inc": 20.0 / 35.0, "gs": 40.0 / 35.0, "ts": 10.0 * ic_leaf}
    )
    assert q1["GO:0000003"] == pytest.approx(
        {"w0": 5.0, "w": 5.0, "inc": 5.0 / 35.0, "gs": 5.0 / 35.0, "ts": 5.0 * ic_leaf}
    )
    assert q1["GO:0000001"] == pytest.approx(
        {"w0": 0.0, "w": 25.0, "inc": 25.0 / 35.0, "gs": 25.0 / 35.0, "ts": 25.0 * ic_0001}
    )
    assert q1["GO:0000004"] == pytest.approx(
        {"w0": 10.0, "w": 10.0, "inc": 10.0 / 35.0, "gs": 10.0 / 35.0, "ts": 0.0}
    )

    max_ts = 10.0 * ic_leaf
    pred_mat = ProteinTermMatrix.load(out_paper / "predictions")
    pred_map = {(p, t): s for p, t, s in pred_mat.triples()}
    assert pred_map[("Q1", "GO:0000006")] == pytest.approx(1.0)
    assert pred_map[("Q1", "GO:0000002")] == pytest.approx(1.0)
    assert pred_map[("Q1", "GO:0000003")] == pytest.approx(0.5)
    assert pred_map[("Q1", "GO:0000001")] == pytest.approx((25.0 * ic_0001) / max_ts)
    assert ("Q1", "GO:0000004") not in pred_map

    # Propagated predictions enforce parent >= child (GO:0000001 rises to 1.0 via child GO:0000002).
    prop_mat = ProteinTermMatrix.load(out_paper / "propagated_predictions")
    prop_map = {(p, t): s for p, t, s in prop_mat.triples()}
    assert prop_map[("Q1", "GO:0000001")] == pytest.approx(1.0)

    # Compare against upstream reference_script mode on the same inputs:
    # - HMMScan E=1e-5 (< 1e250) is clamped to 2.225074e-308 and multiplied by log2(P)=2.0.
    # - Unhit intermediate ancestors GO:0000002 and GO:0000001 are never emitted.
    wei2go.run(
        in_dir,
        out_script,
        "mf",
        {**params, "implementation": "reference_script", "ic_count_mode": "annotations"},
    )
    raw_script = np.load(out_script / "raw_scores.npz", allow_pickle=False)
    s_terms = [
        raw_script["terms"][int(raw_script["indices"][k])]
        for k in range(int(raw_script["indptr"][0]), int(raw_script["indptr"][1]))
    ]
    assert set(s_terms) == {"GO:0000003", "GO:0000004", "GO:0000006"}
    w0_by_t = dict(zip(s_terms, raw_script["w0_data"].tolist()))
    assert w0_by_t["GO:0000003"] == pytest.approx(-math.log10(2.225074e-308) * 2.0)


def test_blast2go_ppos_coverage_and_wei2go_native_split_tables(tmp_path: Path) -> None:
    # 1. Blast2GO prefers BLAST positive similarity (ppos) over pident and enforces hsp_hit_coverage.
    b_in = tmp_path / "b2g_ppos"
    b_out = tmp_path / "b2g_ppos_out" / "mf"
    b_in.mkdir(parents=True)
    b_out.mkdir(parents=True)
    (b_in / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (b_in / "annotations.tsv").write_text(
        "protein\tterm\tevidence\n"
        "T1\tGO:0000002\tIDA\n"
        "T2\tGO:0000003\tIDA\n",
        encoding="utf-8",
    )
    # T1 has pident=45 (<55) but ppos=68 (>=55) and tcov=80 (>=70) -> selected at score 68.0.
    # T2 has ppos=90 but tcov=50 (<70) -> dropped by hsp_hit_coverage=70.0.
    (b_in / "hits.tsv").write_text(
        "query\ttarget\tpident\tppos\tlength\ttcov\tevalue\tbitscore\n"
        "Q1\tT1\t45.0\t68.0\t80\t80.0\t1e-15\t110.0\n"
        "Q1\tT2\t85.0\t90.0\t80\t50.0\t1e-25\t180.0\n",
        encoding="utf-8",
    )
    b_summary = blast2go.run(b_in, b_out, "mf", {"hsp_hit_coverage": 70.0})
    assert "similarity_uses_pident_not_blast_positives" not in b_summary["limitations"]
    assert b_summary["input_counts"]["hits_after_coverage"] == 1
    b_raw = np.load(b_out / "raw_scores.npz", allow_pickle=False)
    b_terms = [b_raw["terms"][int(i)] for i in b_raw["indices"]]
    b_as = dict(zip(b_terms, b_raw["as_data"].tolist()))
    assert b_as["GO:0000002"] == pytest.approx(68.0)
    assert "GO:0000003" not in b_as

    # 2. Wei2GO supports native goaUniprot_IEA.tab + goaUniprot_noIEA.tab + goCounts.tab layout.
    w_in = tmp_path / "w2g_native"
    w_out = tmp_path / "w2g_native_out" / "mf"
    (w_in / "data").mkdir(parents=True)
    w_out.mkdir(parents=True)
    (w_in / "data" / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (w_in / "data" / "goaUniprot_IEA.tab").write_text(
        "Protein\tGO term\n"
        "U1\tGO:0000004\n"
        "U2\tGO:0000003\n"
        "U3\tGO:0000001\n"
        "U4\tGO:0000004\n",
        encoding="utf-8",
    )
    (w_in / "data" / "goaUniprot_noIEA.tab").write_text(
        "Protein\tGO term\n"
        "U1\tGO:0000002\n",
        encoding="utf-8",
    )
    (w_in / "data" / "goCounts.tab").write_text(
        "GO:0000001\t2\n"
        "GO:0000002\t1\n"
        "GO:0000003\t1\n"
        "GO:0000004\t6\n",
        encoding="utf-8",
    )
    (w_in / "diamond.tab").write_text(
        "Q1\tU1\t80.0\t100\t20\t0\t1\t100\t1\t100\t1e-10\t150.0\n",
        encoding="utf-8",
    )
    w_summary = wei2go.run(w_in, w_out, "mf", {})
    # 4 IEA / 1 non-IEA -> P = 4.0 -> log2(P) = 2.0; root total from goCounts = 10 -> IC(0002) = 1.0.
    assert w_summary["evidence_weighting"]["log2_p_multiplier"] == pytest.approx(2.0)
    w_raw = np.load(w_out / "raw_scores.npz", allow_pickle=False)
    w_ts = dict(zip([w_raw["terms"][int(i)] for i in w_raw["indices"]], w_raw["ts_data"].tolist()))
    assert w_ts["GO:0000002"] == pytest.approx(1.0 * 1.0 * 20.0)

    with pytest.raises(ValueError, match="aspects"):
        blast2go.run(b_in, b_out, "ec", {})
    with pytest.raises(ValueError, match="aspects"):
        wei2go.run(w_in, w_out, "ec", {})
