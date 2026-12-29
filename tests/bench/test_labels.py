"""Deterministic synthetic tests for deepgolab.bench.labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from deepgolab.bench.labels import Vocabulary, temporal
from pydantic import ValidationError

FIX_ONT = Path(__file__).resolve().parents[1] / "fixtures" / "ontology"


def test_schema_strictness_and_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        Vocabulary(["not", "a", "dict"], tmp_path)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Vocabulary({"name": "flat"}, str(tmp_path))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="existing directory"):
        Vocabulary({"name": "flat"}, tmp_path / "missing_dir")
    with pytest.raises(ValidationError):
        Vocabulary({"name": "flat", "extra_field": 1}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "flat", "propagate": True}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "flat", "propagate": "yes"}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "obo"}, tmp_path)  # missing path
    with pytest.raises(ValidationError):
        Vocabulary({"name": "edges"}, tmp_path)  # missing path
    with pytest.raises(ValidationError):
        Vocabulary({"name": "ec", "path": "anything.tsv"}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "ec", "unknown": "keep"}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "flat", "relations": ["is_a"]}, tmp_path)
    with pytest.raises(ValidationError):
        Vocabulary({"name": "obo", "path": "x.obo", "relations": ["is_a", "is_a"]}, tmp_path)

    v = Vocabulary({"name": "flat"}, tmp_path)
    with pytest.raises(TypeError):
        v.direct(["P1"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        v.direct({"P1": ["K00001"]})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        v.direct({"": {"K00001"}})
    with pytest.raises(ValueError):
        v.direct({"P1": {"bad term"}})


def test_flat_vocabulary_kegg_aliases_and_unknown_policies(tmp_path: Path) -> None:
    vocab_file = tmp_path / "ko.tsv"
    vocab_file.write_text("# KEGG Orthology subset\nK00001\nK00002\nK00844\n", encoding="utf-8")
    alias_file = tmp_path / "aliases.tsv"
    alias_file.write_text("K99991\tK00001\nK99992\tK99991\n", encoding="utf-8")

    v_drop = Vocabulary(
        {"name": "flat", "path": "ko.tsv", "aliases": "aliases.tsv", "release": "kegg:2024-01"},
        tmp_path,
    )
    assert v_drop.meta["source_sha256"] == hashlib.sha256(vocab_file.read_bytes()).hexdigest()
    assert v_drop.meta["aliases_sha256"] == hashlib.sha256(alias_file.read_bytes()).hexdigest()
    assert v_drop.meta["release"] == "kegg:2024-01"
    assert v_drop.meta["propagate"] is False
    assert v_drop.meta["n_terms"] == 3
    json.dumps(v_drop.meta)

    ann = {"P1": {"K99992", "K00844", "K_UNKNOWN"}, "P2": {"K_UNKNOWN"}}
    assert v_drop.direct(ann) == {"P1": {"K00001", "K00844"}}
    assert v_drop.closure(ann) == {"P1": {"K00001", "K00844"}}

    v_err = Vocabulary(
        {"name": "flat", "path": "ko.tsv", "aliases": "aliases.tsv", "unknown": "error"},
        tmp_path,
    )
    with pytest.raises(ValueError, match="unknown term"):
        v_err.direct(ann)

    v_keep = Vocabulary({"name": "flat"}, tmp_path)
    assert v_keep.direct({"P1": {"ko:K00001", "custom:42"}}) == {"P1": {"ko:K00001", "custom:42"}}


def test_alias_cycle_and_conflict_rejected(tmp_path: Path) -> None:
    cyc = tmp_path / "cyc.tsv"
    cyc.write_text("A\tB\nB\tA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle in alias"):
        Vocabulary({"name": "flat", "aliases": "cyc.tsv"}, tmp_path)

    conf = tmp_path / "conf.tsv"
    conf.write_text("A\tB\nA\tC\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting alias"):
        Vocabulary({"name": "flat", "aliases": "conf.tsv"}, tmp_path)


def test_ec_hierarchical_prefixes_and_validation(tmp_path: Path) -> None:
    aliases = tmp_path / "ec_alias.tsv"
    aliases.write_text("EC:1.1.1.999\t2.7.11.1\n", encoding="utf-8")

    ec = Vocabulary({"name": "ec", "aliases": "ec_alias.tsv", "release": "ec:2023"}, tmp_path)
    raw = {
        "P1": {"EC:2.7.11.1"},
        "P2": {"1.1.-.-", "EC:3.4.21.n1"},
        "P3": {"EC:1.1.1.999"},
    }
    assert ec.direct(raw) == {
        "P1": {"2.7.11.1"},
        "P2": {"1.1.-.-", "3.4.21.n1"},
        "P3": {"2.7.11.1"},
    }
    assert ec.closure(raw) == {
        "P1": {"2.-.-.-", "2.7.-.-", "2.7.11.-", "2.7.11.1"},
        "P2": {
            "1.-.-.-",
            "1.1.-.-",
            "3.-.-.-",
            "3.4.-.-",
            "3.4.21.-",
            "3.4.21.n1",
        },
        "P3": {"2.-.-.-", "2.7.-.-", "2.7.11.-", "2.7.11.1"},
    }

    with pytest.raises(ValueError, match="invalid EC"):
        ec.direct({"P_BAD": {"1.-.1.1"}})
    with pytest.raises(ValueError, match="invalid EC"):
        ec.direct({"P_BAD": {"8.1.1.1"}})

    ec_drop = Vocabulary({"name": "ec", "unknown": "drop"}, tmp_path)
    assert ec_drop.direct({"P1": {"8.1.1.1", "EC:1.2"}}) == {"P1": {"1.2.-.-"}}


def test_edges_graph_closure_and_cycle_rejection(tmp_path: Path) -> None:
    edges = tmp_path / "kegg_brite.tsv"
    edges.write_text(
        "# child\tparent\nC1\tP1\nC1\tP2\nP1\tROOT\nP2\tROOT\nISO\t-\n",
        encoding="utf-8",
    )
    v = Vocabulary({"name": "edges", "path": "kegg_brite.tsv"}, tmp_path)
    assert v.direct({"X": {"C1", "UNKNOWN"}, "Y": {"ISO"}}) == {"X": {"C1"}, "Y": {"ISO"}}
    assert v.closure({"X": {"C1"}, "Y": {"ISO"}}) == {
        "X": {"C1", "P1", "P2", "ROOT"},
        "Y": {"ISO"},
    }

    v_no_prop = Vocabulary(
        {"name": "edges", "path": "kegg_brite.tsv", "propagate": False},
        tmp_path,
    )
    assert v_no_prop.closure({"X": {"C1"}}) == {"X": {"C1"}}

    cyc = tmp_path / "cycle.tsv"
    cyc.write_text("A\tB\nB\tC\nC\tA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle detected"):
        Vocabulary({"name": "edges", "path": "cycle.tsv"}, tmp_path)

    loop = tmp_path / "loop.tsv"
    loop.write_text("A\tA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="self-loop detected"):
        Vocabulary({"name": "edges", "path": "loop.tsv"}, tmp_path)


def test_obo_vocabulary_policies_relations_and_cycle_rejection(tmp_path: Path) -> None:
    v_rep = Vocabulary(
        {"name": "obo", "path": "old.obo", "relations": ["is_a", "part_of"], "obsolete": "replace"},
        FIX_ONT,
    )
    # GO:0000099 -> alt_id of GO:0000002; GO:0000030 -> obsolete replaced_by GO:0000003
    ann = {
        "P1": {"GO:0000099"},
        "P2": {"GO:0000030", "GO:9999999"},
        "P3": {"GO:0000013"},
    }
    assert v_rep.direct(ann) == {
        "P1": {"GO:0000002"},
        "P2": {"GO:0000003"},
        "P3": {"GO:0000013"},
    }
    assert v_rep.closure({"P2": {"GO:0000030"}}) == {"P2": {"GO:0000003", "GO:0000002", "GO:0000001"}}
    # GO:0000013 has `regulates GO:0000011`, excluded under is_a + part_of
    assert v_rep.closure({"P3": {"GO:0000013"}}) == {"P3": {"GO:0000013", "GO:0000010"}}

    v_reg = Vocabulary(
        {"name": "obo", "path": "old.obo", "relations": ["is_a", "part_of", "regulates"]},
        FIX_ONT,
    )
    assert v_reg.closure({"P3": {"GO:0000013"}}) == {"P3": {"GO:0000013", "GO:0000011", "GO:0000010"}}

    v_drop = Vocabulary({"name": "obo", "path": "old.obo", "obsolete": "drop"}, FIX_ONT)
    assert v_drop.direct({"P2": {"GO:0000030"}}) == {}

    v_err = Vocabulary({"name": "obo", "path": "old.obo", "obsolete": "error"}, FIX_ONT)
    with pytest.raises(ValueError, match="obsolete term"):
        v_err.direct({"P2": {"GO:0000030"}})

    # OBO with a cycle along selected relations must be rejected
    bad_obo = tmp_path / "cyclic.obo"
    bad_obo.write_text(
        "format-version: 1.2\nontology: go\n\n"
        "[Term]\nid: GO:0000001\nname: a\nnamespace: molecular_function\nis_a: GO:0000002\n\n"
        "[Term]\nid: GO:0000002\nname: b\nnamespace: molecular_function\nis_a: GO:0000001\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cycle detected"):
        Vocabulary({"name": "obo", "path": "cyclic.obo"}, tmp_path)


def test_temporal_obo_no_train_leakage_and_ancestor_rename_handling() -> None:
    """Verify temporal semantics across old.obo (2020) -> new.obo (2021).

    In old.obo -> new.obo:
      - GO:0000003 (protein binding, is_a GO:0000002) merged as alt_id into GO:0000002
      - GO:0000005 (kinase, is_a 4, part_of 12 -> is_a 10) obsoleted, replaced_by GO:0000006
        (is_a 4; drops part_of 12)
      - GO:0000006 does NOT exist in old.obo
      - GO:0000014 (step of A, part_of 11, is_a 10) obsoleted without replacement in new.obo
      - GO:0000016 exists only in new.obo
    """
    old_v = Vocabulary({"name": "obo", "path": "old.obo"}, FIX_ONT)
    new_v = Vocabulary({"name": "obo", "path": "new.obo"}, FIX_ONT)

    before = {
        # P_RENAME: had GO:0000005 in old (and a bogus future term GO:0000016 which old must drop).
        # In after, curated with GO:0000006 (renamed from 5) and GO:0000010 (old ancestor via 12).
        # Neither 6 nor 10 may count as a new gain!
        "P_RENAME": {"GO:0000005", "GO:0000016"},
        # P_MERGE: had GO:0000003 in old; in after has GO:0000002 (merge target) + new GO:0000021.
        "P_MERGE": {"GO:0000003"},
        # P_LOST: had GO:0000022 (part_of 21) and GO:0000004; in after only keeps GO:0000004 -> lost 22.
        "P_LOST": {"GO:0000022", "GO:0000004"},
        # P_RETIRED: had GO:0000014 (obsoleted without replacement in new) -> retired, not removed.
        "P_RETIRED": {"GO:0000014"},
        # P_ANC_ONLY: had child GO:0000022 in old; curator restated parent GO:0000021 -> no gain/loss.
        "P_ANC_ONLY": {"GO:0000022"},
    }
    after = {
        "P_RENAME": {"GO:0000006", "GO:0000010"},
        "P_MERGE": {"GO:0000002", "GO:0000021"},
        "P_LOST": {"GO:0000004"},
        "P_RETIRED": set(),
        "P_ANC_ONLY": {"GO:0000022", "GO:0000021"},
        # P_NK: unannotated in old, gains GO:0000016 in after
        "P_NK": {"GO:0000016"},
    }

    res_all = temporal(before, after, old_v, new_v, mode="all")
    # Train has strictly old IDs; GO:0000016 was dropped because old.obo doesn't have it,
    # and GO:0000005 stays GO:0000005 (NOT rewritten to GO:0000006!).
    assert res_all["train"] == {
        "P_RENAME": {"GO:0000005"},
        "P_MERGE": {"GO:0000003"},
        "P_LOST": {"GO:0000022", "GO:0000004"},
        "P_RETIRED": {"GO:0000014"},
        "P_ANC_ONLY": {"GO:0000022"},
    }
    assert res_all["test"] == {
        "P_MERGE": {"GO:0000021"},
        "P_NK": {"GO:0000016"},
    }
    assert "P_RENAME" not in res_all["test"]
    assert "P_ANC_ONLY" not in res_all["test"]
    # P_RENAME lost nothing because GO:0000005 -> GO:0000006 is still present in after.
    # P_LOST lost GO:0000022; P_RETIRED's GO:0000014 was retired by ontology, not counted as removed.
    assert res_all["removed"] == {
        "P_LOST": {"GO:0000022"},
    }
    assert res_all["meta"]["counts"]["retired_unmapped_direct_annotations"] == 1
    json.dumps(res_all["meta"])

    res_new = temporal(before, after, old_v, new_v, mode="new")
    assert res_new["test"] == {"P_NK": {"GO:0000016"}}

    res_add = temporal(before, after, old_v, new_v, mode="additional")
    assert res_add["test"] == {"P_MERGE": {"GO:0000021"}}


def test_temporal_explicit_mapping_split_and_delete(tmp_path: Path) -> None:
    """Support explicit mapping path for renamed/split/deleted terms on arbitrary edge graphs."""
    old_tsv = tmp_path / "old_edges.tsv"
    old_tsv.write_text("T_OLD_SPLIT\tT_ROOT\nT_OLD_DEL\tT_ROOT\nT_KEEP\tT_ROOT\n", encoding="utf-8")

    new_tsv = tmp_path / "new_edges.tsv"
    new_tsv.write_text(
        "T_NEW_A\tT_ROOT\nT_NEW_B\tT_ROOT\nT_KEEP\tT_ROOT\nT_BRAND_NEW\tT_ROOT\n",
        encoding="utf-8",
    )

    map_tsv = tmp_path / "map_old_to_new.tsv"
    map_tsv.write_text(
        "# old\tnew\nT_OLD_SPLIT\tT_NEW_A|T_NEW_B\nT_OLD_DEL\t-\n",
        encoding="utf-8",
    )

    old_v = Vocabulary({"name": "edges", "path": "old_edges.tsv", "release": "g:v1"}, tmp_path)
    new_v = Vocabulary(
        {"name": "edges", "path": "new_edges.tsv", "mapping": "map_old_to_new.tsv", "release": "g:v2"},
        tmp_path,
    )

    before = {
        "P1": {"T_OLD_SPLIT"},
        "P2": {"T_OLD_DEL"},
        "P3": {"T_OLD_SPLIT"},
    }
    after = {
        # P1 keeps both split targets and restated T_ROOT -> zero new gain, zero removed
        "P1": {"T_NEW_A", "T_NEW_B", "T_ROOT"},
        # P2 had only deleted term, now annotated with T_BRAND_NEW -> P2 had prior positive annotation in old!
        "P2": {"T_BRAND_NEW"},
        # P3 kept only T_NEW_A of the split -> lost T_NEW_B
        "P3": {"T_NEW_A"},
    }

    out_all = temporal(before, after, old_v, new_v, mode="all")
    assert out_all["train"] == {
        "P1": {"T_OLD_SPLIT"},
        "P2": {"T_OLD_DEL"},
        "P3": {"T_OLD_SPLIT"},
    }
    assert out_all["test"] == {"P2": {"T_BRAND_NEW"}}
    assert out_all["removed"] == {"P3": {"T_NEW_B"}}

    # P2 had a valid prior positive annotation in `old`, so "new" excludes P2 and "additional" keeps it
    assert temporal(before, after, old_v, new_v, mode="new")["test"] == {}
    assert temporal(before, after, old_v, new_v, mode="additional")["test"] == {"P2": {"T_BRAND_NEW"}}


def test_temporal_validation_errors(tmp_path: Path) -> None:
    v_flat = Vocabulary({"name": "flat"}, tmp_path)
    v_ec = Vocabulary({"name": "ec"}, tmp_path)
    with pytest.raises(ValueError, match="incompatible vocabulary kinds"):
        temporal({}, {}, v_flat, v_ec, mode="all")
    with pytest.raises(ValueError, match="mode must be one of"):
        temporal({}, {}, v_flat, v_flat, mode="invalid")
    with pytest.raises(TypeError):
        temporal({}, {}, v_flat, "not_a_vocab", mode="all")  # type: ignore[arg-type]
