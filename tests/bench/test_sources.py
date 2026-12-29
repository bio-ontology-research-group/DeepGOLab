"""Deterministic synthetic unit tests for ``deepgolab.bench.sources.read_release``."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from deepgolab.bench.sources import read_release

SYNTH_DAT = """\
ID   ENZ1_HUMAN              Reviewed;           6 AA.
AC   P10001; Q00099;
DT   01-JAN-2020, integrated into UniProtKB/Swiss-Prot.
DT   01-JAN-2020, sequence version 1.
DT   01-JAN-2024, entry version 5.
DE   RecName: Full=Synthetic kinase 1;
DE            EC=2.7.11.1 {ECO:0000269|PubMed:111111,
DE            ECO:0000305|PubMed:222222};
DE   Includes:
DE     RecName: Full=Auxiliary domain;
DE              EC=3.1.3.16 {ECO:0000501|UniProtKB-EC};
OX   NCBI_TaxID=9606;
DR   GO; GO:0004672; F:protein kinase activity; IDA:UniProtKB.
DR   GO; GO:0006468; P:protein phosphorylation; IEA:InterPro.
DR   GO; GO:0005634; C:nucleus; EXP:UniProtKB.
SQ   SEQUENCE   6 AA;  600 MW;  0000000000000000 CRC64;
     MKVLAA
//
ID   ENZ2_ECOLI              Reviewed;           5 AA.
AC   P20002;
DE   RecName: Full=Unverified hydrolase;
DE            EC=3.5.2.6;
OX   NCBI_TaxID=83333;
DR   GO; GO:0008800; F:beta-lactamase activity; IEA:UniProtKB-EC.
SQ   SEQUENCE   5 AA;  500 MW;  0000000000000000 CRC64;
     ACDEF
//
ID   NOAN_MOUSE              Reviewed;           4 AA.
AC   P30003;
DE   RecName: Full=Uncharacterized protein;
OX   NCBI_TaxID=10090;
SQ   SEQUENCE   4 AA;  400 MW;  0000000000000000 CRC64;
     GGGG
//
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gaf_row(
    pid: str,
    term: str,
    aspect: str = "F",
    evidence: str = "IDA",
    qualifier: str = "",
    db: str = "UniProtKB",
    taxon: str = "taxon:9606",
) -> str:
    fields = [
        db,
        pid,
        pid,
        qualifier,
        term,
        "PMID:1",
        evidence,
        "",
        aspect,
        "Name",
        "",
        "protein",
        taxon,
        "20240115",
        "UniProt",
        "",
        "",
    ]
    return "\t".join(fields)


def test_swissprot_dat_plain_and_gzip_go_and_provenance(tmp_path: Path) -> None:
    dat_plain = tmp_path / "sprot.dat"
    dat_plain.write_text(SYNTH_DAT, encoding="utf-8")
    dat_gz = tmp_path / "sub" / "sprot.dat.gz"
    dat_gz.parent.mkdir()
    with gzip.open(dat_gz, "wt", encoding="utf-8") as fh:
        fh.write(SYNTH_DAT)

    res_plain = read_release({"release": "2024_01", "swissprot": "sprot.dat"}, tmp_path)
    res_gz = read_release(
        {
            "release": "2024_01",
            "swissprot": "sub/sprot.dat.gz",
            "task": "go",
            "aspect": "mf",
            "evidence": ["EXP", "IDA"],
        },
        tmp_path,
    )

    assert set(res_plain.keys()) == {"release", "sequences", "annotations", "taxa", "meta"}
    assert res_plain["release"] == "2024_01"
    assert res_plain["sequences"] == {"P10001": "MKVLAA", "P20002": "ACDEF", "P30003": "GGGG"}
    assert res_plain["taxa"] == {"P10001": 9606, "P20002": 83333, "P30003": 10090}
    assert res_plain["annotations"] == {
        "P10001": {"GO:0004672", "GO:0006468", "GO:0005634"},
        "P20002": {"GO:0008800"},
    }

    # Filtered by aspect=mf and experimental evidence=[EXP, IDA]: only P10001 GO:0004672 survives
    assert res_gz["annotations"] == {"P10001": {"GO:0004672"}}
    assert res_gz["meta"]["counts"]["aspect_filtered"] == 2
    assert res_gz["meta"]["counts"]["evidence_filtered"] == 1

    # Provenance must be JSON-serializable and include exact sha256
    encoded = json.dumps(res_gz["meta"], allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["sha256"]["swissprot"] == _sha256(dat_gz)
    assert decoded["files"]["swissprot"]["path"] == "sub/sprot.dat.gz"


def test_swissprot_embedded_ec_and_missing_evidence_policy(tmp_path: Path) -> None:
    dat_path = tmp_path / "sprot.dat"
    dat_path.write_text(SYNTH_DAT, encoding="utf-8")

    # Unfiltered: missing evidence on P20002 (EC=3.5.2.6;) is kept
    unfiltered = read_release({"release": "2024_01", "swissprot": "sprot.dat", "task": "ec"}, tmp_path)
    assert unfiltered["annotations"] == {
        "P10001": {"EC:2.7.11.1", "EC:3.1.3.16"},
        "P20002": {"EC:3.5.2.6"},
    }
    assert unfiltered["meta"]["policies"]["missing_evidence"] == "keep_when_unfiltered"
    assert unfiltered["meta"]["counts"]["missing_evidence_kept"] == 1

    # Filtered by EXP (mapped from ECO:0000269): IEA (ECO:0000501) and missing evidence are dropped
    exp_only = read_release(
        {"release": "2024_01", "swissprot": "sprot.dat", "task": "ec", "evidence": ["EXP"]},
        tmp_path,
    )
    assert exp_only["annotations"] == {"P10001": {"EC:2.7.11.1"}}
    assert exp_only["meta"]["policies"]["missing_evidence"] == "drop_when_evidence_filtered"
    assert exp_only["meta"]["counts"]["missing_evidence_dropped"] == 1
    assert exp_only["meta"]["counts"]["evidence_filtered"] == 1

    # Filtering directly by raw ECO identifier also works
    by_eco = read_release(
        {"release": "2024_01", "swissprot": "sprot.dat", "task": "ec", "evidence": ["ECO:0000501"]},
        tmp_path,
    )
    assert by_eco["annotations"] == {"P10001": {"EC:3.1.3.16"}}


def test_release_only_catalog_resolution_and_hash_verification(tmp_path: Path) -> None:
    rel_dir = tmp_path / "releases"
    rel_dir.mkdir()
    sp_gz = rel_dir / "uniprot_sprot_2024_01.dat.gz"
    with gzip.open(sp_gz, "wt", encoding="utf-8") as fh:
        fh.write(SYNTH_DAT)
    digest = _sha256(sp_gz)

    cat_json = tmp_path / "catalog.json"
    cat_json.write_text(
        json.dumps(
            {
                "releases": {
                    "2024_01": {
                        "path": "releases/uniprot_sprot_2024_01.dat.gz",
                        "sha256": digest,
                        "size": sp_gz.stat().st_size,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    res = read_release({"release": "2024_01", "catalog": "catalog.json", "task": "go"}, tmp_path)
    assert res["release"] == "2024_01"
    assert len(res["sequences"]) == 3
    assert res["meta"]["sources"]["resolved_from_catalog"] is True
    assert res["meta"]["sha256"]["catalog"] == _sha256(cat_json)
    assert res["meta"]["sha256"]["swissprot"] == digest

    # YAML flat catalog format with 'swissprot' alias key
    cat_yaml = tmp_path / "catalog.yaml"
    cat_yaml.write_text(
        f'"2024_01":\n  swissprot: releases/uniprot_sprot_2024_01.dat.gz\n  sha256: {digest}\n',
        encoding="utf-8",
    )
    res_yaml = read_release({"release": "2024_01", "catalog": "catalog.yaml"}, tmp_path)
    assert res_yaml["sequences"] == res["sequences"]

    # Wrong hash in catalog must fail
    bad_cat = tmp_path / "bad_catalog.json"
    bad_cat.write_text(
        json.dumps({"2024_01": {"path": "releases/uniprot_sprot_2024_01.dat.gz", "sha256": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_release({"release": "2024_01", "catalog": "bad_catalog.json"}, tmp_path)

    # Unknown release in catalog must fail
    with pytest.raises(ValueError, match="not found in catalog"):
        read_release({"release": "2099_99", "catalog": "catalog.json"}, tmp_path)


def test_custom_annotations_override_embedded_labels(tmp_path: Path) -> None:
    (tmp_path / "sprot.dat").write_text(SYNTH_DAT, encoding="utf-8")
    # Custom TSV annotates ONLY P30003 (unannotated in .dat) and leaves P10001/P20002 unannotated.
    # Embedded labels on P10001 and P20002 must NOT leak into the returned annotations.
    (tmp_path / "custom.tsv").write_text(
        "protein\tterm\tevidence\nP30003\tGO:0005515\tEXP\n",
        encoding="utf-8",
    )
    res = read_release(
        {"release": "2024_01", "swissprot": "sprot.dat", "annotations": "custom.tsv", "format": "tsv"},
        tmp_path,
    )
    assert res["annotations"] == {"P30003": {"GO:0005515"}}
    assert res["meta"]["sources"]["annotations"] == "annotations_file"
    assert res["meta"]["sources"]["overrode_embedded_annotations"] is True


def test_fasta_generic_tasks_multi_row_tsv_and_taxa(tmp_path: Path) -> None:
    (tmp_path / "seqs.fa").write_text(
        ">sp|P10001|K1_HUMAN Kinase\nmkvl\naa\n>P20002 Hydrolase\nACDEF\n>P30003-2 Explicit isoform\nWWWW\n",
        encoding="utf-8",
    )
    (tmp_path / "taxa.tsv").write_text(
        "# comment\nprotein\ttaxon\nP10001-1\t9606\nP20002\ttaxon:83333\nP30003-2\t10090\n",
        encoding="utf-8",
    )

    # KEGG multi-row TSV
    (tmp_path / "kegg.tsv").write_text(
        "# KEGG annotations\nP10001\tko:K00844\tEXP\nP10001\tmap00010\tIDA\nP20002\tko:K01452\n",
        encoding="utf-8",
    )
    kegg = read_release(
        {
            "release": "kegg_r1",
            "fasta": "seqs.fa",
            "annotations": "kegg.tsv",
            "taxa": "taxa.tsv",
            "task": "kegg",
        },
        tmp_path,
    )
    assert kegg["sequences"] == {"P10001": "MKVLAA", "P20002": "ACDEF", "P30003-2": "WWWW"}
    assert kegg["taxa"] == {"P10001": 9606, "P20002": 83333, "P30003-2": 10090}
    assert kegg["meta"]["counts"]["isoforms_collapsed_taxa"] == 1
    assert kegg["annotations"] == {
        "P10001": {"ko:K00844", "map00010"},
        "P20002": {"ko:K01452"},
    }

    # EC TSV normalizes bare and EC:-prefixed numbers alike
    (tmp_path / "ec.tsv").write_text(
        "P10001\t2.7.11.1\tEXP\nP10001\tEC:2.7.11.n2\tIDA\nP20002\t1.1.1.-\tIEA\n",
        encoding="utf-8",
    )
    ec = read_release(
        {"release": "ec_r1", "fasta": "seqs.fa", "annotations": "ec.tsv", "task": "ec"},
        tmp_path,
    )
    assert ec["annotations"] == {
        "P10001": {"EC:2.7.11.1", "EC:2.7.11.n2"},
        "P20002": {"EC:1.1.1.-"},
    }

    # Custom task preserves arbitrary clean label vocabularies
    (tmp_path / "pheno.tsv").write_text(
        "P10001\tHP:0001250\tcurated\nP30003-2\tFUNC_CLASS_A\tpredicted\n",
        encoding="utf-8",
    )
    custom = read_release(
        {
            "release": "cust_r1",
            "fasta": "seqs.fa",
            "annotations": "pheno.tsv",
            "task": "custom",
            "evidence": ["curated"],
        },
        tmp_path,
    )
    assert custom["annotations"] == {"P10001": {"HP:0001250"}}


def test_explicit_policies_isoforms_not_and_gaf(tmp_path: Path) -> None:
    (tmp_path / "seqs.fa").write_text(
        ">P10001\nMKVLAA\n>P20002\nACDEF\n>P20002-2\nACDEFGH\n",
        encoding="utf-8",
    )
    gaf_lines = [
        "!gaf-version: 2.2",
        # Isoforms P10001-1 and P10001-3 collapse onto canonical P10001
        _gaf_row("P10001-1", "GO:0005515", aspect="F", evidence="IPI", qualifier="enables"),
        _gaf_row("P10001-3", "GO:0016301", aspect="F", evidence="IDA", qualifier="enables"),
        # NOT qualifiers (GAF 2.1 bare NOT and GAF 2.2 NOT|involved_in) must be excluded
        _gaf_row("P10001", "GO:0003677", aspect="F", evidence="IDA", qualifier="NOT"),
        _gaf_row("P10001", "GO:0006915", aspect="P", evidence="IMP", qualifier="NOT|involved_in"),
        # Exact isoform P20002-2 exists in sequences -> stays on P20002-2; P20002-1 collapses to P20002
        _gaf_row("P20002-2", "GO:0008800", aspect="F", evidence="EXP", qualifier="enables"),
        _gaf_row("P20002-1", "GO:0005737", aspect="C", evidence="HDA", qualifier="located_in"),
    ]
    gaf_gz = tmp_path / "goa.gaf.gz"
    with gzip.open(gaf_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(gaf_lines) + "\n")

    res = read_release({"release": "r_gaf", "fasta": "seqs.fa", "annotations": "goa.gaf.gz"}, tmp_path)
    assert res["annotations"] == {
        "P10001": {"GO:0005515", "GO:0016301"},
        "P20002-2": {"GO:0008800"},
        "P20002": {"GO:0005737"},
    }
    assert res["meta"]["counts"]["not_excluded"] == 2
    assert res["meta"]["counts"]["isoforms_collapsed_annotations"] == 3

    # TSV NOT qualifier (4th column and NOT| prefix) exclusion
    (tmp_path / "not.tsv").write_text(
        "P10001\tGO:0005515\tIDA\nP10001\tGO:0003677\tIDA\tNOT|enables\nP20002\tNOT|GO:0008800\tEXP\n",
        encoding="utf-8",
    )
    res_tsv = read_release(
        {"release": "r_tsv_not", "fasta": "seqs.fa", "annotations": "not.tsv", "format": "tsv"},
        tmp_path,
    )
    assert res_tsv["annotations"] == {"P10001": {"GO:0005515"}}
    assert res_tsv["meta"]["counts"]["not_excluded"] == 2


def test_no_silent_id_mismatches_and_sequence_conflicts(tmp_path: Path) -> None:
    (tmp_path / "sprot.dat").write_text(SYNTH_DAT, encoding="utf-8")

    # Unknown ID in TSV annotations (even on a NOT or filtered-evidence row!) raises ValueError
    (tmp_path / "bad_id.tsv").write_text("P99999\tGO:0005515\tIEA\tNOT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ID mismatch.*P99999"):
        read_release(
            {
                "release": "r1",
                "swissprot": "sprot.dat",
                "annotations": "bad_id.tsv",
                "evidence": ["EXP"],
            },
            tmp_path,
        )

    # Orphan isoform whose base accession is absent from sequences raises ValueError
    (tmp_path / "bad_iso.tsv").write_text("P99999-2\tGO:0005515\tEXP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ID mismatch.*P99999-2"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "annotations": "bad_iso.tsv"}, tmp_path)

    # Secondary accession Q00099 (of P10001) in annotations is flagged explicitly, never silently dropped
    (tmp_path / "sec_id.tsv").write_text("Q00099\tGO:0005515\tEXP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Q00099.*secondary of 'P10001'"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "annotations": "sec_id.tsv"}, tmp_path)

    # Unknown ID in GAF raises ValueError
    (tmp_path / "bad.gaf").write_text(
        "!gaf-version: 2.2\n" + _gaf_row("GHOST1", "GO:0005515") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ID mismatch.*GHOST1"):
        read_release(
            {"release": "r1", "swissprot": "sprot.dat", "annotations": "bad.gaf", "format": "gaf"},
            tmp_path,
        )

    # Unknown ID or conflicting collapsed isoform TaxIDs in taxa TSV raise ValueError
    (tmp_path / "bad_taxa.tsv").write_text("NO_SUCH_PROT\t9606\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ID mismatch.*NO_SUCH_PROT"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "taxa": "bad_taxa.tsv"}, tmp_path)

    (tmp_path / "conflict_taxa.tsv").write_text("P10001-1\t9606\nP10001-2\t10090\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting TaxIDs"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "taxa": "conflict_taxa.tsv"}, tmp_path)

    # SwissProt + FASTA combination: matching sequence + extra protein succeeds, mismatch fails
    (tmp_path / "extra_ok.fa").write_text(">P10001\nMKVLAA\n>P40004\nYYYY\n", encoding="utf-8")
    merged = read_release({"release": "r1", "swissprot": "sprot.dat", "fasta": "extra_ok.fa"}, tmp_path)
    assert merged["sequences"]["P40004"] == "YYYY"
    assert merged["meta"]["sources"]["sequences"] == "swissprot+fasta"

    (tmp_path / "conflict.fa").write_text(">P10001\nDIFFERENT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Sequence mismatch"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "fasta": "conflict.fa"}, tmp_path)

    (tmp_path / "sec_conflict.fa").write_text(">Q00099\nMKVLAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="secondary of 'P10001'"):
        read_release({"release": "r1", "swissprot": "sprot.dat", "fasta": "sec_conflict.fa"}, tmp_path)


def test_strict_schema_and_bad_input_rejection(tmp_path: Path) -> None:
    (tmp_path / "seqs.fa").write_text(">P1\nMKVL\n", encoding="utf-8")
    (tmp_path / "sprot.dat").write_text(SYNTH_DAT, encoding="utf-8")
    (tmp_path / "ann.tsv").write_text("P1\tGO:0005515\tEXP\n", encoding="utf-8")

    bad_specs = [
        {},  # missing release
        {"release": 2024, "fasta": "seqs.fa"},  # non-str release
        {"release": "bad id", "fasta": "seqs.fa"},  # whitespace in release
        {"release": "r1"},  # no sequence source
        {"release": "r1", "fasta": "seqs.fa", "unknown_key": True},  # extra key forbidden
        {"release": "r1", "swissprot": "sprot.dat", "catalog": "cat.json"},  # mutually exclusive
        {"release": "r1", "fasta": "seqs.fa", "format": "tsv"},  # format without annotations
        {"release": "r1", "fasta": "seqs.fa", "evidence": "EXP"},  # str instead of list[str]
        {"release": "r1", "fasta": "seqs.fa", "annotations": "ann.tsv", "evidence": []},  # empty list
        {"release": "r1", "fasta": "seqs.fa", "annotations": "ann.tsv", "task": "ec", "aspect": "mf"},
        {"release": "r1", "fasta": "seqs.fa", "annotations": "ann.tsv", "format": "tsv", "aspect": "mf"},
        {"release": "r1", "fasta": "seqs.fa", "annotations": "ann.tsv", "format": "gaf", "task": "ec"},
        {"release": "r1", "swissprot": "sprot.dat", "task": "kegg"},  # SwissProt has no embedded KEGG
        {"release": "r1", "fasta": "https://example.org/a.fa"},  # network URL forbidden
        {"release": "r1", "fasta": "/abs/path/a.fa"},  # absolute path forbidden
        {"release": "r1", "fasta": "../escape.fa"},  # parent traversal forbidden
    ]
    for bad in bad_specs:
        with pytest.raises(ValueError):
            read_release(bad, tmp_path)

    with pytest.raises(ValueError):
        read_release(["not_a_dict"], tmp_path)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        read_release({"release": "r1", "fasta": "missing.fa"}, tmp_path)
    with pytest.raises(FileNotFoundError):
        read_release({"release": "r1", "fasta": "seqs.fa"}, tmp_path / "no_such_dir")

    # Malformed file contents: bad GO term, bad EC term, duplicate FASTA ID, corrupt gzip
    (tmp_path / "bad_go.tsv").write_text("P1\tGO:123\tEXP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid go term"):
        read_release({"release": "r1", "fasta": "seqs.fa", "annotations": "bad_go.tsv"}, tmp_path)

    (tmp_path / "bad_ec.tsv").write_text("P1\t1.-.3.4\tEXP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid EC term"):
        read_release(
            {"release": "r1", "fasta": "seqs.fa", "annotations": "bad_ec.tsv", "task": "ec"},
            tmp_path,
        )

    (tmp_path / "dup.fa").write_text(">P1\nMKV\n>P1\nAAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate FASTA ID"):
        read_release({"release": "r1", "fasta": "dup.fa"}, tmp_path)

    (tmp_path / "corrupt.fa.gz").write_bytes(b"\x1f\x8bnot_valid_gzip_stream")
    with pytest.raises(ValueError, match="Corrupt gzip"):
        read_release({"release": "r1", "fasta": "corrupt.fa.gz"}, tmp_path)

    # Empty protein column via leading tab, malformed GAF, and unquoted integer key in YAML catalog
    (tmp_path / "empty_pid.tsv").write_text("\tGO:0005515\tEXP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid protein ID"):
        read_release({"release": "r1", "fasta": "seqs.fa", "annotations": "empty_pid.tsv"}, tmp_path)

    (tmp_path / "trunc.gaf").write_text("!gaf-version: 2.2\nUniProtKB\tP1\ttoo_short\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed GAF"):
        read_release(
            {"release": "r1", "fasta": "seqs.fa", "annotations": "trunc.gaf", "format": "gaf"},
            tmp_path,
        )

    (tmp_path / "int_key.yaml").write_text(
        f"2024_01:\n  path: sprot.dat\n  sha256: {_sha256(tmp_path / 'sprot.dat')}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid catalog entry"):
        read_release({"release": "2024_01", "catalog": "int_key.yaml"}, tmp_path)


def test_unlabelled_fasta_and_swissprot_taxa_override(tmp_path: Path) -> None:
    (tmp_path / "targets.fa").write_text(">P10001\nMKVLAA\n", encoding="utf-8")
    unlabelled = read_release({"release": "t0_targets", "fasta": "targets.fa"}, tmp_path)
    assert unlabelled["annotations"] == {}
    assert unlabelled["taxa"] == {}
    assert unlabelled["meta"]["sources"]["annotations"] == "none"

    (tmp_path / "sprot.dat").write_text(SYNTH_DAT, encoding="utf-8")
    (tmp_path / "override_taxa.tsv").write_text("P10001\t10116\n", encoding="utf-8")
    over = read_release({"release": "r1", "swissprot": "sprot.dat", "taxa": "override_taxa.tsv"}, tmp_path)
    assert over["taxa"] == {"P10001": 10116, "P20002": 83333, "P30003": 10090}
    assert over["meta"]["sources"]["taxa"] == "swissprot+taxa_file"
