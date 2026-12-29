"""Tests for deepgolab.bench.partition.make_split."""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
import pytest
from deepgolab import tools
from deepgolab.bench.partition import make_split
from deepgolab.splits import DROPPED
from deepgolab.types import Split
from pydantic import ValidationError


def _have_tool(name: str) -> bool:
    try:
        tools.require(name)
        return True
    except tools.ToolNotFound:
        return False


# Synthetic distinct 60-aa non-repetitive sequence families (avoid low-complexity masking in search tools)
_FAMILIES = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYD",
    "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG",
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK",
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
    "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADG",
]


def _make_synthetic_dataset() -> tuple[list[str], dict[str, str], dict[str, int]]:
    """12 synthetic proteins: 6 families of 2 near-identical homologs each, across 4 taxa."""
    ids: list[str] = []
    seqs: dict[str, str] = {}
    taxa_list = [9606, 9606, 10090, 10090, 7227, 3702]
    taxa: dict[str, int] = {}
    for fam_idx, base_seq in enumerate(_FAMILIES):
        p1 = f"PROT_{fam_idx}_A"
        p2 = f"PROT_{fam_idx}_B"
        # Mutate 2 residues out of 45 (~95.6% identity)
        mut = list(base_seq)
        mut[5] = "A" if mut[5] != "A" else "V"
        mut[20] = "L" if mut[20] != "L" else "I"
        ids.extend([p1, p2])
        seqs[p1] = base_seq
        seqs[p2] = "".join(mut)
        taxa[p1] = taxa_list[fam_idx]
        taxa[p2] = taxa_list[fam_idx]
    return ids, seqs, taxa


def _write_synthetic_pdb(path: Path, coords: list[tuple[float, float, float]], seq: str) -> None:
    """Write a minimal valid C-alpha PDB file for Foldseek."""
    aa3 = {
        "A": "ALA",
        "C": "CYS",
        "D": "ASP",
        "E": "GLU",
        "F": "PHE",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "K": "LYS",
        "L": "LEU",
        "M": "MET",
        "N": "ASN",
        "P": "PRO",
        "Q": "GLN",
        "R": "ARG",
        "S": "SER",
        "T": "THR",
        "V": "VAL",
        "W": "TRP",
        "Y": "TYR",
    }
    lines = []
    for i, ((x, y, z), aa) in enumerate(zip(coords, seq), start=1):
        res = aa3.get(aa, "ALA")
        lines.append(f"ATOM  {i:5d}  CA  {res} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _helix_coords(n: int, pitch: float, radius: float) -> list[tuple[float, float, float]]:
    out = []
    for i in range(n):
        theta = i * 1.7
        out.append((radius * math.cos(theta), radius * math.sin(theta), i * pitch))
    return out


def _sheet_coords(n: int, strand_len: int) -> list[tuple[float, float, float]]:
    out = []
    for i in range(n):
        strand = i // strand_len
        pos = i % strand_len
        y = (pos if strand % 2 == 0 else (strand_len - 1 - pos)) * 3.5
        z = 0.4 if pos % 2 == 0 else -0.4
        out.append((strand * 4.8, y, z))
    return out


# --------------------------------------------------------------------------------------------------
# Random split
# --------------------------------------------------------------------------------------------------


def test_random_split_deterministic_and_report(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids, seqs, taxa = _make_synthetic_dataset()
    spec = {"name": "random", "fractions": {"train": 0.6, "valid": 0.2, "test": 0.2}, "seed": 42}
    sp1, rep1 = make_split(ids, seqs, taxa, spec, base, work)
    sp2, _ = make_split(ids, {}, {}, spec, base, work)
    sp3, _ = make_split(ids, {}, {}, {**spec, "seed": 43}, base, work)

    assert isinstance(sp1, Split)
    assert sp1.proteins.tolist() == ids
    assert sp1.fold.tolist() == sp2.fold.tolist()
    assert sp1.fold.tolist() != sp3.fold.tolist()
    assert sp1.counts() == {"train": 7, "valid": 3, "test": 2}
    assert rep1["strategy"] == "random"
    assert rep1["summary"]["nonempty_train_test"] is True
    assert rep1["audit"]["ids_preserved_exact_order"] is True
    assert rep1["audit"]["no_known_cross_fold_violations"] is True
    json.dumps(rep1)


# --------------------------------------------------------------------------------------------------
# Identity split (precomputed TSV & Parquet, components & prune, coverage & truncation)
# --------------------------------------------------------------------------------------------------


def test_identity_precomputed_tsv_and_parquet_components(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids = ["P0", "P1", "P2", "P3", "P4", "P5"]
    # {P0,P1} at 85% high cov; {P2,P3} at 70% high cov; P1-P2 at 80% but low qcov=25%; P4, P5 isolated
    df = pl.DataFrame(
        {
            "query": ["P0", "P2", "P1", "P0"],
            "target": ["P1", "P3", "P2", "P0"],
            "pident": [85.0, 70.0, 80.0, 100.0],
            "bitscore": [150.0, 120.0, 60.0, 200.0],
            "qcov": [95.0, 90.0, 25.0, 100.0],
            "tcov": [95.0, 92.0, 90.0, 100.0],
        }
    )
    tsv_rel = Path("hits.tsv")
    df.write_csv(base / tsv_rel, separator="\t")
    pq_rel = Path("hits.parquet")
    df.write_parquet(base / pq_rel)

    spec = {
        "name": "identity",
        "min_identity": 50.0,
        "min_coverage": 60.0,
        "method": "components",
        "fractions": {"train": 0.67, "test": 0.33},
        "seed": 1,
        "hits": str(tsv_rel),
    }
    sp_tsv, rep_tsv = make_split(ids, {}, {}, spec, base, work)
    sp_pq, rep_pq = make_split(ids, {}, {}, {**spec, "hits": str(pq_rel)}, base, work)

    assert sp_tsv.fold.tolist() == sp_pq.fold.tolist()
    fmap = dict(zip(sp_tsv.proteins.tolist(), sp_tsv.fold.tolist()))
    assert fmap["P0"] == fmap["P1"]
    assert fmap["P2"] == fmap["P3"]
    assert rep_tsv["audit"]["no_known_cross_fold_violations"] is True
    assert rep_tsv["audit"]["edge_audit"]["n_cross_fold_violations"] == 0
    assert rep_tsv["audit"]["leak_report"]["max_identity"] == 0.0
    assert rep_pq["audit"]["search"]["mode"] == "precomputed"


def test_identity_prune_method_drops_bridge(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids = [f"P{i}" for i in range(6)]
    tri = [("P0", "P1"), ("P1", "P2"), ("P0", "P2"), ("P3", "P4"), ("P4", "P5"), ("P3", "P5")]
    rows = [(a, b, 92.0, 180.0, 100.0, 100.0) for a, b in tri] + [("P2", "P3", 55.0, 90.0, 100.0, 100.0)]
    df = pl.DataFrame(rows, schema=["query", "target", "pident", "bitscore", "qcov", "tcov"], orient="row")
    df.write_csv(base / "bridge.tsv", separator="\t")

    sp, rep = make_split(
        ids,
        {},
        {},
        {
            "name": "identity",
            "min_identity": 50.0,
            "min_coverage": 50.0,
            "method": "prune",
            "fractions": {"train": 0.5, "test": 0.5},
            "seed": 0,
            "hits": "bridge.tsv",
        },
        base,
        work,
    )
    assert sp.counts().get(DROPPED) == 1
    assert rep["summary"]["n_dropped"] == 1
    assert rep["audit"]["no_known_cross_fold_violations"] is True
    assert rep["audit"]["leak_report"]["max_identity"] == 0.0


def test_identity_rejects_missing_coverage_and_truncated_hits(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids = ["P0", "P1", "P2", "P3"]
    no_cov = pl.DataFrame({"query": ["P0"], "target": ["P1"], "pident": [80.0], "bitscore": [100.0]})
    no_cov.write_csv(base / "nocov.tsv", separator="\t")

    with pytest.raises(ValueError, match="min_coverage > 0 requires 'qcov' and 'tcov'"):
        make_split(ids, {}, {}, {"name": "identity", "min_coverage": 50.0, "hits": "nocov.tsv"}, base, work)

    # Precomputed Parquet with sidecar max_target_seqs=2 and 2 hits for P0 across 4 proteins -> truncated
    trunc_df = pl.DataFrame(
        {
            "query": ["P0", "P0", "P2"],
            "target": ["P0", "P1", "P3"],
            "pident": [100.0, 90.0, 85.0],
            "bitscore": [200.0, 150.0, 140.0],
            "qcov": [100.0, 100.0, 100.0],
            "tcov": [100.0, 100.0, 100.0],
        }
    )
    trunc_df.write_parquet(base / "trunc.parquet")
    (base / "trunc.json").write_text(json.dumps({"tool": "mmseqs", "max_target_seqs": 2}), encoding="utf-8")

    with pytest.raises(ValueError, match="truncation"):
        make_split(ids, {}, {}, {"name": "identity", "hits": "trunc.parquet"}, base, work)


@pytest.mark.parametrize("tool_name", ["mmseqs", "diamond", "blast"])
def test_identity_auto_search_tools(tmp_path: Path, tool_name: str) -> None:
    req = "blastp" if tool_name == "blast" else tool_name
    if not _have_tool(req) or (tool_name == "blast" and not _have_tool("makeblastdb")):
        pytest.skip(f"{tool_name} not available")
    base, work = tmp_path / "base", tmp_path / f"work_{tool_name}"
    base.mkdir(exist_ok=True)
    ids, seqs, taxa = _make_synthetic_dataset()

    sp, rep = make_split(
        ids,
        seqs,
        taxa,
        {
            "name": "identity",
            "tool": tool_name,
            "min_identity": 50.0,
            "min_coverage": 70.0,
            "fractions": {"train": 0.67, "valid": 0.17, "test": 0.16},
            "seed": 7,
            "threads": 1,
        },
        base,
        work,
    )
    fmap = dict(zip(sp.proteins.tolist(), sp.fold.tolist()))
    for fam_idx in range(len(_FAMILIES)):
        assert fmap[f"PROT_{fam_idx}_A"] == fmap[f"PROT_{fam_idx}_B"]
    assert rep["audit"]["search"]["mode"] == "generated"
    assert rep["audit"]["search"]["version"]
    assert rep["audit"]["hit_coverage"]["truncated"] is False
    assert rep["audit"]["no_known_cross_fold_violations"] is True
    assert rep["audit"]["leak_report"]["max_identity"] < 50.0


# --------------------------------------------------------------------------------------------------
# Structure split (supplied hits with explicit metric/threshold & Foldseek directory)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "thr", "sim_val", "dissim_val"),
    [
        ("tmscore", 0.5, 0.82, 0.25),
        ("pident", 35.0, 65.0, 18.0),
        ("bitscore", 80.0, 140.0, 30.0),
        ("evalue", 1e-5, 1e-12, 1e-2),
    ],
)
def test_structure_supplied_hits_metrics(
    tmp_path: Path, metric: str, thr: float, sim_val: float, dissim_val: float
) -> None:
    base, work = tmp_path / "base", tmp_path / f"work_{metric}"
    base.mkdir(exist_ok=True)
    ids = ["S0", "S1", "S2", "S3", "S4", "S5"]
    df = pl.DataFrame(
        {
            "query": ["S0", "S2", "S1"],
            "target": ["S1", "S3", "S2"],
            metric: [sim_val, sim_val, dissim_val],
            "qcov": [95.0, 90.0, 90.0],
            "tcov": [95.0, 90.0, 90.0],
        }
    )
    hits_rel = f"struct_{metric}.tsv"
    df.write_csv(base / hits_rel, separator="\t")

    sp, rep = make_split(
        ids,
        {},
        {},
        {
            "name": "structure",
            "hits": hits_rel,
            "metric": metric,
            "threshold": thr,
            "min_coverage": 50.0,
            "fractions": {"train": 0.67, "test": 0.33},
            "seed": 2,
        },
        base,
        work,
    )
    fmap = dict(zip(sp.proteins.tolist(), sp.fold.tolist()))
    assert fmap["S0"] == fmap["S1"]
    assert fmap["S2"] == fmap["S3"]
    assert rep["audit"]["no_known_cross_fold_violations"] is True
    assert rep["audit"]["edge_audit"]["n_cross_fold_violations"] == 0


def test_structure_foldseek_on_directory(tmp_path: Path) -> None:
    if not _have_tool("foldseek"):
        pytest.skip("foldseek not available")
    base, work = tmp_path / "base", tmp_path / "work_fs"
    sdir = base / "structures"
    sdir.mkdir(parents=True)

    # 3 distinct synthetic folds of 50 residues, 2 near-identical copies each (0.15 A perturbation)
    helix1 = _helix_coords(50, pitch=1.5, radius=2.3)
    sheet1 = _sheet_coords(50, strand_len=10)
    helix_wide = _helix_coords(50, pitch=0.8, radius=5.5)
    geoms = [
        (helix1, _FAMILIES[0][:50]),
        (sheet1, _FAMILIES[2][:50]),
        (helix_wide, _FAMILIES[3][:50]),
    ]
    ids: list[str] = []
    for g_idx, (coords, seq) in enumerate(geoms):
        pa, pb = f"STR_{g_idx}_A", f"STR_{g_idx}_B"
        ids.extend([pa, pb])
        _write_synthetic_pdb(sdir / f"{pa}.pdb", coords, seq)
        perturbed = [(x + 0.1, y - 0.1, z + 0.05) for x, y, z in coords]
        _write_synthetic_pdb(sdir / f"{pb}.pdb", perturbed, seq)
    # Extra unrelated file in directory should not pollute staged set
    _write_synthetic_pdb(sdir / "EXTRA_UNLISTED.pdb", helix1, _FAMILIES[0][:50])

    sp, rep = make_split(
        ids,
        {},
        {},
        {
            "name": "structure",
            "structures": "structures",
            "metric": "tmscore",
            "threshold": 0.5,
            "fractions": {"train": 0.67, "test": 0.33},
            "seed": 0,
            "threads": 1,
        },
        base,
        work,
    )
    fmap = dict(zip(sp.proteins.tolist(), sp.fold.tolist()))
    for g_idx in range(3):
        assert fmap[f"STR_{g_idx}_A"] == fmap[f"STR_{g_idx}_B"]
    assert rep["audit"]["search"]["tool"] == "foldseek"
    assert rep["audit"]["search"]["n_structures_staged"] == 6
    assert rep["audit"]["no_known_cross_fold_violations"] is True


# --------------------------------------------------------------------------------------------------
# Taxon & Predefined splits
# --------------------------------------------------------------------------------------------------


def test_taxon_split_with_valid_and_test_taxa(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids, _, taxa = _make_synthetic_dataset()
    sp, rep = make_split(
        ids,
        {},
        taxa,
        {"name": "taxon", "test_taxa": [7227], "valid_taxa": [3702], "seed": 0},
        base,
        work,
    )
    assert sp.counts() == {"train": 8, "valid": 2, "test": 2}
    for p, f in zip(sp.proteins.tolist(), sp.fold.tolist()):
        if taxa[p] == 7227:
            assert f == "test"
        elif taxa[p] == 3702:
            assert f == "valid"
        else:
            assert f == "train"
    assert rep["audit"]["taxon_audit"]["n_cross_fold_taxon_overlaps"] == 0


def test_predefined_split_preserves_input_order_and_rejects_mismatch(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids = ["P3", "P1", "P2", "P0"]
    tsv = base / "splits" / "fold.tsv"
    tsv.parent.mkdir()
    tsv.write_text("protein\tfold\nP0\ttrain\nP1\ttrain\nP2\tvalid\nP3\ttest\n", encoding="utf-8")

    sp, rep = make_split(ids, {}, {}, {"name": "predefined", "path": "splits/fold.tsv"}, base, work)
    assert sp.proteins.tolist() == ids
    assert sp.fold.tolist() == ["test", "train", "valid", "train"]
    assert rep["audit"]["source"]["n_rows"] == 4

    # Missing protein in TSV
    with pytest.raises(ValueError, match="mismatch"):
        make_split(ids + ["P4"], {}, {}, {"name": "predefined", "path": "splits/fold.tsv"}, base, work)

    # Duplicate protein in TSV
    dup = base / "dup.tsv"
    dup.write_text("protein\tfold\nP0\ttrain\nP0\ttest\nP1\ttrain\nP2\ttest\nP3\ttrain\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        make_split(ids, {}, {}, {"name": "predefined", "path": "dup.tsv"}, base, work)


# --------------------------------------------------------------------------------------------------
# Strict schema & bad-input rejections
# --------------------------------------------------------------------------------------------------


def test_strict_schema_and_input_validation_rejections(tmp_path: Path) -> None:
    base, work = tmp_path / "base", tmp_path / "work"
    base.mkdir()
    ids = ["P0", "P1", "P2", "P3"]

    # Unknown extra key in spec
    with pytest.raises(ValidationError):
        make_split(ids, {}, {}, {"name": "random", "unknown_field": 123}, base, work)

    # Temporal split intentionally unsupported
    with pytest.raises(ValidationError):
        make_split(ids, {}, {}, {"name": "time"}, base, work)

    # Invalid percentage out of [0, 100]
    with pytest.raises(ValidationError):
        make_split(ids, {}, {}, {"name": "identity", "min_identity": 120.0}, base, work)
    with pytest.raises(ValidationError):
        make_split(ids, {}, {}, {"name": "identity", "min_coverage": -1.0}, base, work)

    # Structure supplied hits without explicit threshold
    with pytest.raises(ValidationError, match="explicit 'threshold'"):
        make_split(ids, {}, {}, {"name": "structure", "hits": "h.tsv", "metric": "tmscore"}, base, work)

    # Structure with both structures and hits
    with pytest.raises(ValidationError, match="exactly one"):
        make_split(
            ids,
            {},
            {},
            {"name": "structure", "structures": "s", "hits": "h.tsv", "threshold": 0.5},
            base,
            work,
        )

    # Overlapping test_taxa and valid_taxa
    with pytest.raises(ValidationError, match="overlap"):
        make_split(
            ids,
            {},
            {p: 9606 for p in ids},
            {"name": "taxon", "test_taxa": [1], "valid_taxa": [1]},
            base,
            work,
        )

    # Duplicate ids
    with pytest.raises(ValueError, match="duplicate"):
        make_split(["P0", "P0"], {}, {}, {"name": "random"}, base, work)

    # Path traversal outside base
    with pytest.raises(ValueError, match="escapes base"):
        make_split(ids, {}, {}, {"name": "predefined", "path": "../outside.tsv"}, base, work)
    with pytest.raises(ValueError, match="relative to base"):
        make_split(ids, {}, {}, {"name": "predefined", "path": str(base / "abs.tsv")}, base, work)

    # Invalid amino acid character in sequences
    with pytest.raises(ValueError, match="invalid characters"):
        make_split(["P0", "P1"], {"P0": "ACDEF123", "P1": "ACDEF"}, {}, {"name": "random"}, base, work)

    # Empty train or test resulting from single giant component
    giant = pl.DataFrame(
        {
            "query": ["P0", "P1", "P2"],
            "target": ["P1", "P2", "P3"],
            "pident": [95.0, 95.0, 95.0],
            "bitscore": [200.0, 200.0, 200.0],
        }
    )
    giant.write_csv(base / "giant.tsv", separator="\t")
    with pytest.raises(ValueError, match="non-empty 'train' and 'test'"):
        make_split(ids, {}, {}, {"name": "identity", "min_identity": 50.0, "hits": "giant.tsv"}, base, work)

    # Taxon split where all proteins are placed in test_taxa -> empty train rejected
    with pytest.raises(ValueError, match="non-empty 'train' and 'test'"):
        make_split(ids, {}, dict.fromkeys(ids, 9606), {"name": "taxon", "test_taxa": [9606]}, base, work)
