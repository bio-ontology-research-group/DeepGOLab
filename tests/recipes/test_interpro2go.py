"""Deterministic numerical, file-parsing, and validation tests for InterPro2GO (Burge et al. 2012)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from deepgolab import interpro2go

ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = ROOT / "recipes" / "methods" / "interpro2go.yaml"

TOY_OBO = """\
format-version: 1.2
data-version: releases/2012-01-18
default-namespace: gene_ontology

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
id: GO:0003677
name: DNA binding
namespace: molecular_function
is_a: GO:0005488 ! binding

[Term]
id: GO:0044212
name: transcription regulatory region DNA binding
namespace: molecular_function
alt_id: GO:0099999
is_a: GO:0003677 ! DNA binding
relationship: part_of GO:0006355 ! cross-namespace link to BP that must not leak into MF

[Term]
id: GO:0005515
name: protein binding
namespace: molecular_function
is_a: GO:0005488 ! binding

[Term]
id: GO:0003700
name: DNA-binding transcription factor activity
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0016757
name: transferase activity, transferring glycosyl groups
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0008920
name: lipopolysaccharide heptosyltransferase activity
namespace: molecular_function
is_a: GO:0016757 ! transferase activity, transferring glycosyl groups

[Term]
id: GO:0000011
name: complex catalytic parent
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000012
name: subunit catalytic part
namespace: molecular_function
relationship: part_of GO:0000011 {is_inferred="false"} ! part_of parent within MF

[Term]
id: GO:0000099
name: obsolete binding term
namespace: molecular_function
is_obsolete: true
replaced_by: GO:0005515

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0006355
name: regulation of transcription, DNA-dependent
namespace: biological_process
is_a: GO:0008150

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component

[Term]
id: GO:0005634
name: nucleus
namespace: cellular_component
is_a: GO:0005575

[Typedef]
id: part_of
name: part of
"""

TOY_INTERPRO2GO = """\
!interpro2go
!version: $Revision: 1.34 $
!date: 2012/01/18 11:04:02
!Mapping of InterPro entries to GO (Burge et al. 2012 motifs)
InterPro:IPR002117 p53 tumour suppressor family > GO:DNA-binding transcription factor activity ; GO:0003700
InterPro:IPR002117 p53 tumour suppressor family > GO:regulation of transcription, DNA-dependent ; GO:0006355
InterPro:IPR002117 p53 tumour suppressor family > GO:nucleus ; GO:0005634
InterPro:IPR011615 p53, DNA-binding domain > GO:transcription regulatory region DNA binding ; GO:0099999
InterPro:IPR013872 p53 transactivation domain > GO:protein binding ; GO:0005515
InterPro:IPR011908 5'->3' LPS heptosyltransferase I > GO:LPS ; heptosyltransferase activity ; GO:0008920
InterPro:IPR000777 Subunit catalytic domain > GO:subunit catalytic part ; GO:0000012
InterPro:IPR000999 Legacy signature > GO:obsolete binding term ; GO:0000099
"""


def _assert_json_safe_tree(obj: Any) -> None:
    assert not isinstance(obj, (np.ndarray, sp.spmatrix, np.generic))
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_json_safe_tree(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_json_safe_tree(item)
    else:
        assert obj is None or isinstance(obj, (bool, int, float, str))


def test_recipe_yaml_schema_and_defaults() -> None:
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == "interpro2go"
    assert raw["protocol"] == "reference"
    assert raw["params"] == interpro2go.DEFAULT_PARAMS


def test_official_transfer_ancestor_propagation_and_hitless_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Official InterPro2GO is deterministic rule-based transfer and MUST work under PROTFUNC_NO_TRAIN=1.
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    root = tmp_path / "data"
    out_mf = tmp_path / "out" / "mf"
    root.mkdir(parents=True)
    out_mf.mkdir(parents=True)

    (root / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (root / "interpro2go").write_text(TOY_INTERPRO2GO, encoding="utf-8")

    # Target MF terms intentionally omit specific leaf GO:0008920 and GO:0000012 so ancestor
    # propagation through off-vocabulary OBO leaves into GO:0016757 and GO:0000011 is exercised.
    target_terms = np.array(
        [
            "GO:0003674",  # 0: MF root
            "GO:0005488",  # 1: binding
            "GO:0003677",  # 2: DNA binding
            "GO:0044212",  # 3: transcription regulatory region DNA binding (via alt_id GO:0099999)
            "GO:0005515",  # 4: protein binding
            "GO:0003700",  # 5: DNA-binding transcription factor activity
            "GO:0016757",  # 6: transferase activity, transferring glycosyl groups (parent of GO:0008920)
            "GO:0000011",  # 7: complex catalytic parent (part_of parent of GO:0000012)
        ],
        dtype=str,
    )
    query_ids = np.array(["Q1", "Q2", "Q3", "Q4"], dtype=str)

    # Headerless {aspect}_hits.tsv:
    # - Q1 via sp|Q1|P53_HUMAN matches IPR002117, duplicate IPR011615 rows, and IPR013872.
    # - Q2 matches IPR011908;IPR000777 (off-vocab leaves GO:0008920 via is_a and GO:0000012 via part_of).
    # - Q3 matches unmapped IPR011916 plus obsolete-mapped IPR000999.
    # - Q4 has NO rows in mf_hits.tsv at all (hitless protein).
    # - EXTRA1 is an extra non-query protein ignored by default.
    (root / "mf_hits.tsv").write_text(
        "sp|Q1|P53_HUMAN\tIPR002117\n"
        "Q1\tInterPro:IPR011615\n"
        "Q1\tIPR011615\tIPR013872\n"
        "Q2\tIPR011908;IPR000777\n"
        "Q3\tIPR011916\n"
        "Q3\tIPR000999\n"
        "EXTRA1\tIPR002117\n",
        encoding="utf-8",
    )

    expected_propagated = np.array(
        [
            # 3674, 5488, 3677, 44212, 5515, 3700, 16757, 0011
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],  # Q1
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # Q2 (propagated via is_a + part_of)
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Q3 (unmapped + dropped obsolete)
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Q4 (no hits at all)
        ],
        dtype=np.float32,
    )
    labels = expected_propagated.astype(np.uint8)
    np.savez_compressed(root / "mf_inputs.npz", ids=query_ids, terms=target_terms, labels=labels)

    params = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))["params"]
    summary = interpro2go.run(root, out_mf, "mf", params)

    _assert_json_safe_tree(summary)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["mapping_metadata"]["version"] == "$Revision: 1.34 $"
    assert summary["mapping_metadata"]["date"] == "2012/01/18 11:04:02"
    assert summary["counts"]["test_proteins_total"] == 4
    assert summary["counts"]["test_proteins_with_any_ipr_hit"] == 3
    assert summary["counts"]["test_proteins_without_ipr_hits"] == 1
    assert summary["counts"]["test_proteins_with_target_predictions"] == 2
    assert summary["counts"]["test_proteins_all_zero_scores"] == 2
    assert summary["counts"]["extra_hit_proteins_ignored"] == 1
    assert summary["counts"]["mapping_alt_ids_resolved"] == 1
    assert summary["counts"]["mapping_obsolete_dropped"] == 1
    assert summary["counts"]["mapping_other_aspect_filtered"] == 2
    assert summary["evaluation"]["fmax"] == pytest.approx(1.0)

    with np.load(out_mf / "predictions.npz", allow_pickle=False) as pred:
        assert set(pred.files) == {"ids", "terms", "scores", "truth"}
        assert pred["ids"].tolist() == ["Q1", "Q2", "Q3", "Q4"]
        assert pred["terms"].tolist() == target_terms.tolist()
        assert pred["scores"].dtype == np.float32
        np.testing.assert_array_equal(pred["scores"], expected_propagated)
        np.testing.assert_array_equal(pred["truth"], labels)

    # Disable ancestor propagation and omit optional labels -> no 'truth' key in predictions.npz,
    # and Q2 off-vocabulary leaves no longer propagate to GO:0016757 / GO:0000011.
    np.savez_compressed(root / "mf_no_labels.npz", ids=query_ids, terms=target_terms)
    out_direct = tmp_path / "out_direct" / "mf"
    out_direct.mkdir(parents=True)
    summary_direct = interpro2go.run(
        root,
        out_direct,
        "mf",
        {
            **params,
            "inputs_file": "mf_no_labels.npz",
            "propagate_ancestors": False,
            "obsolete_policy": "replaced_by",
        },
    )
    assert summary_direct["evaluation"] is None
    assert summary_direct["counts"]["mapping_obsolete_replaced"] == 1
    expected_direct = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],  # Q1 direct terms only
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Q2 leaves not in target_terms
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Q3 obsolete GO:0000099 -> replaced_by GO:0005515
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Q4 hitless
        ],
        dtype=np.float32,
    )
    with np.load(out_direct / "predictions.npz", allow_pickle=False) as pred_direct:
        assert set(pred_direct.files) == {"ids", "terms", "scores"}
        np.testing.assert_array_equal(pred_direct["scores"], expected_direct)

    # Verify is_a-only propagation excludes part_of parent GO:0000011 and exclude_root zeros GO:0003674.
    out_isa = tmp_path / "out_isa" / "mf"
    out_isa.mkdir(parents=True)
    interpro2go.run(
        root,
        out_isa,
        "mf",
        {**params, "relations": ["is_a"], "exclude_root": True},
    )
    with np.load(out_isa / "predictions.npz", allow_pickle=False) as pred_isa:
        # Column 0 (root GO:0003674) and Column 7 (part_of parent GO:0000011) must both be 0.0.
        assert np.all(pred_isa["scores"][:, 0] == 0.0)
        assert pred_isa["scores"][1, 6] == 1.0
        assert pred_isa["scores"][1, 7] == 0.0


def test_full_interproscan_tsv_ignores_embedded_go_and_handles_empty_hits(tmp_path: Path) -> None:
    root = tmp_path / "iprscan"
    out_mf = tmp_path / "out" / "mf"
    out_empty = tmp_path / "out_empty" / "mf"
    root.mkdir(parents=True)
    out_mf.mkdir(parents=True)
    out_empty.mkdir(parents=True)

    (root / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (root / "interpro2go").write_text(TOY_INTERPRO2GO, encoding="utf-8")

    ids = np.array(["P1", "P2"], dtype=str)
    terms = np.array(["GO:0005488", "GO:0005515", "GO:0003700"], dtype=str)
    np.savez_compressed(root / "mf_inputs.npz", ids=ids, terms=terms)

    # Full 14-column InterProScan 5 TSV:
    # Row 1 (P1): matches IPR013872 (GO:0005515 in dated interpro2go), while col 14 embeds
    #             stale/newer GO:0003700(InterPro) which MUST be ignored!
    # Row 2 (P1): unintegrated MobiDBLite row ('-' in col 12).
    # Row 3 (P1): IPR002117 row with E-value 1e-2 filtered out when max_evalue=1e-5.
    # Row 4 (P2): status 'F' row filtered out -> P2 gets all zeros.
    (root / "mf_hits.tsv").write_text(
        "P1\td41d8cd98f00b204e9800998ecf8427e\t393\tPfam\tPF08563\tTAD\t1\t60\t1.0E-15\tT\t18-01-2012\t"
        "IPR013872\tp53 TAD\tGO:0003700(InterPro)\n"
        "P1\td41d8cd98f00b204e9800998ecf8427e\t393\tMobiDBLite\tmobi\tDisorder\t61\t90\t-\tT\t18-01-2012\t-\t-\n"
        "P1\td41d8cd98f00b204e9800998ecf8427e\t393\tSMART\tSM00001\tp53\t95\t289\t1.0E-2\tT\t18-01-2012\t"
        "IPR002117\tp53 family\tGO:0003700(InterPro)\n"
        "P2\td41d8cd98f00b204e9800998ecf8427e\t200\tPfam\tPF08563\tTAD\t10\t50\t1.0E-20\tF\t18-01-2012\t"
        "IPR013872\tp53 TAD\tGO:0005515(InterPro)\n",
        encoding="utf-8",
    )

    summary = interpro2go.run(root, out_mf, "mf", {"max_evalue": 1.0e-5})
    assert summary["counts"]["hit_rows_unintegrated"] == 1
    assert summary["counts"]["hit_rows_evalue_filtered"] == 1
    assert summary["counts"]["hit_rows_status_filtered"] == 1

    with np.load(out_mf / "predictions.npz", allow_pickle=False) as pred:
        # P1 gets GO:0005515 + ancestor GO:0005488, and NOT embedded GO:0003700; P2 gets all zeros.
        expected = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_array_equal(pred["scores"], expected)

    # Completely empty hits TSV yields all-zero predictions for all test proteins.
    (root / "empty_hits.tsv").write_text("", encoding="utf-8")
    interpro2go.run(root, out_empty, "mf", {"hits_file": "empty_hits.tsv"})
    with np.load(out_empty / "predictions.npz", allow_pickle=False) as pred_empty:
        np.testing.assert_array_equal(pred_empty["scores"], np.zeros((2, 3), dtype=np.float32))


def test_empirical_fitting_respects_protfunc_no_train_and_exact_probabilities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "emp"
    out_mf = tmp_path / "out" / "mf"
    root.mkdir(parents=True)
    out_mf.mkdir(parents=True)

    (root / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    terms = np.array(["GO:0005488", "GO:0003677", "GO:0005515"], dtype=str)

    # 3 training proteins:
    # - T1 has IPR000001, labeled GO:0003677 (propagates to GO:0005488)
    # - T2 has IPR000001, labeled GO:0005515 (propagates to GO:0005488)
    # -> P(. | IPR000001) = [1.0, 0.5, 0.5]
    # - T3 has IPR000002, labeled GO:0003677
    # -> P(. | IPR000002) = [1.0, 1.0, 0.0] (or dropped if min_train_proteins=2)
    train_ids = np.array(["T1", "T2", "T3"], dtype=str)
    train_labels = np.array(
        [
            [0, 1, 0],
            [0, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    np.savez_compressed(root / "mf_train_inputs.npz", ids=train_ids, terms=terms, labels=train_labels)
    (root / "mf_train_hits.tsv").write_text(
        "T1\tIPR000001\nT2\tIPR000001\nT3\tIPR000002\n",
        encoding="utf-8",
    )

    test_ids = np.array(["Q1", "Q2"], dtype=str)
    np.savez_compressed(root / "mf_inputs.npz", ids=test_ids, terms=terms)
    (root / "mf_hits.tsv").write_text("Q1\tIPR000001\tIPR000002\n", encoding="utf-8")

    # 1. PROTFUNC_NO_TRAIN=1 MUST block empirical fitting.
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        interpro2go.run(root, out_mf, "mf", {"mapping_mode": "empirical"})

    # 2. With PROTFUNC_NO_TRAIN unset, verify exact noisy-OR probabilities:
    # Q1 matches IPR000001 ([1.0, 0.5, 0.5]) and IPR000002 ([1.0, 1.0, 0.0]):
    # noisy_or -> [1.0, 1 - (1 - 0.5)*(1 - 1.0) = 1.0, 1 - (1 - 0.5)*(1 - 0.0) = 0.5]; Q2 -> [0, 0, 0].
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    interpro2go.run(
        root,
        out_mf,
        "mf",
        {"mapping_mode": "empirical", "combine": "noisy_or"},
    )
    with np.load(out_mf / "predictions.npz", allow_pickle=False) as pred:
        expected = np.array([[1.0, 1.0, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(pred["scores"], expected, rtol=0, atol=1e-6)


def test_strict_input_validation_errors(tmp_path: Path) -> None:
    root = tmp_path / "bad"
    out_mf = tmp_path / "out" / "mf"
    root.mkdir(parents=True)
    out_mf.mkdir(parents=True)

    (root / "go.obo").write_text(TOY_OBO, encoding="utf-8")
    (root / "interpro2go").write_text(TOY_INTERPRO2GO, encoding="utf-8")
    (root / "mf_hits.tsv").write_text("Q1\tIPR002117\n", encoding="utf-8")
    np.savez_compressed(
        root / "mf_inputs.npz",
        ids=np.array(["Q1"], dtype=str),
        terms=np.array(["GO:0003700"], dtype=str),
    )

    # Invalid aspect, missing out dir, unknown config parameter
    with pytest.raises(ValueError, match="aspect"):
        interpro2go.run(root, out_mf, "ec", {})
    with pytest.raises(FileNotFoundError, match="Output"):
        interpro2go.run(root, tmp_path / "missing_out", "mf", {})
    with pytest.raises(ValueError, match="Unknown interpro2go parameter"):
        interpro2go.run(root, out_mf, "mf", {"bogus_param": 1})

    # Pickled object array in inputs NPZ must be rejected
    pickled_npz = root / "pickled_inputs.npz"
    np.savez(
        pickled_npz,
        ids=np.array(["Q1"], dtype=object),
        terms=np.array(["GO:0003700"], dtype=str),
    )
    with pytest.raises(ValueError, match="Pickled|object"):
        interpro2go.run(root, out_mf, "mf", {"inputs_file": "pickled_inputs.npz"})

    # Duplicate query IDs, non-binary labels, and cross-aspect target GO term (BP term in MF inputs)
    dup_npz = root / "dup_inputs.npz"
    np.savez_compressed(
        dup_npz,
        ids=np.array(["Q1", "Q1"], dtype=str),
        terms=np.array(["GO:0003700"], dtype=str),
    )
    with pytest.raises(ValueError, match="duplicate"):
        interpro2go.run(root, out_mf, "mf", {"inputs_file": "dup_inputs.npz"})

    bad_lbl_npz = root / "bad_lbl.npz"
    np.savez_compressed(
        bad_lbl_npz,
        ids=np.array(["Q1"], dtype=str),
        terms=np.array(["GO:0003700"], dtype=str),
        labels=np.array([[2]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="binary"):
        interpro2go.run(root, out_mf, "mf", {"inputs_file": "bad_lbl.npz"})

    cross_ns_npz = root / "cross_ns.npz"
    np.savez_compressed(
        cross_ns_npz,
        ids=np.array(["Q1"], dtype=str),
        terms=np.array(["GO:0006355"], dtype=str),  # biological_process term inside mf_inputs!
    )
    with pytest.raises(ValueError, match="namespace"):
        interpro2go.run(root, out_mf, "mf", {"inputs_file": "cross_ns.npz"})

    # Obsolete mapped term raises when obsolete_policy == 'error'
    with pytest.raises(ValueError, match="obsolete"):
        interpro2go.run(root, out_mf, "mf", {"obsolete_policy": "error"})

    # Malformed interpro2go line
    (root / "bad_interpro2go").write_text("IPR002117\tGO:0003700\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed interpro2go"):
        interpro2go.run(root, out_mf, "mf", {"mapping_file": "bad_interpro2go"})

    # Header row or space-separated row or extra query when allow_extra_hit_proteins=False in hits TSV
    (root / "header_hits.tsv").write_text("accession\tipr\nQ1\tIPR002117\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid InterPro accession"):
        interpro2go.run(root, out_mf, "mf", {"hits_file": "header_hits.tsv"})

    (root / "space_hits.tsv").write_text("Q1 IPR002117\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tab-separated"):
        interpro2go.run(root, out_mf, "mf", {"hits_file": "space_hits.tsv"})

    (root / "extra_hits.tsv").write_text("Q1\tIPR002117\nUNKNOWN_PROT\tIPR002117\n", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_extra_hit_proteins=False"):
        interpro2go.run(
            root,
            out_mf,
            "mf",
            {"hits_file": "extra_hits.tsv", "allow_extra_hit_proteins": False},
        )

    # Ontology cycle detection
    (root / "cyclic.obo").write_text(
        "format-version: 1.2\n\n"
        "[Term]\nid: GO:0000001\nname: a\nnamespace: molecular_function\nis_a: GO:0000002\n\n"
        "[Term]\nid: GO:0000002\nname: b\nnamespace: molecular_function\nis_a: GO:0000001\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        interpro2go.run(root, out_mf, "mf", {"ontology_file": "cyclic.obo"})
