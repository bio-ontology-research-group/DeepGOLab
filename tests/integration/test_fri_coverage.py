"""Verify deepFRI2 evaluation denominators, label spaces, MMseqs partitions, and sequence overlap."""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"


def _load_fri_coverage():
    spec = importlib.util.spec_from_file_location("fri_coverage", BENCH / "fri_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fri_coverage_reference_table():
    cov = json.loads((BENCH / "fri-coverage.json").read_text())
    targets = json.loads((BENCH / "deepfri-targets.json").read_text())
    v1_checks = json.loads((BENCH / "deepfri-checks.json").read_text())
    v2_checks = json.loads((BENCH / "deepfri2-checks.json").read_text())

    assert cov["branches"].keys() == {"MF", "BP", "CC"}
    assert cov["mf_curve_denominators"] == {"eval": 7518, "test": 704, "cazy": 1612}
    expected_test_scored = {"MF": 704, "BP": 1466, "CC": 634}
    expected_test_annot = {"MF": 848, "BP": 2160, "CC": 820}
    expected_cazy = {"MF": 1612, "BP": 1192, "CC": 433}
    expected_exact_train = {"MF": 29, "BP": 84, "CC": 28}

    for branch, row in cov["branches"].items():
        den = row["denominators"]
        trow = targets[branch]
        assert den["train"] == trow["train"]
        assert den["eval_scored"] == trow["validation"]
        assert den["test_store_struct_ids"] == trow["test_store_size"] == 1863
        assert den["test_annotated_all"] == expected_test_annot[branch]
        assert den["test_scored"] == expected_test_scored[branch]
        assert den["test_annotated_all"] - den["test_dropped_without_struct_id"] == den["test_scored"]
        assert den["test_scored_len_le_max_seq_len"] == den["test_scored"]
        assert den["cazy_scored"] == expected_cazy[branch]

        part = row["mmseqs_partition"]
        assert part["split_clusters"] == 0
        assert part["train_clusters"] + part["eval_clusters"] == part["clusters_total"]

        ov = row["overlap"]
        assert ov["accession_train_eval"] == 0
        assert ov["accession_trainval_test_annotated"] == 0
        assert ov["accession_trainval_test_scored"] == 0
        assert ov["exact_seq_train_eval"] == 0
        assert ov["test_scored_proteins_exact_seq_in_train"] == expected_exact_train[branch]

        lab = row["labels"]
        assert lab["model_terms"] == v2_checks[branch]["labels"] == trow["labels"]
        assert lab["root_in_model_terms"] is True
        assert (
            lab["test_scored_gt_nonroot_in_model"] + lab["test_scored_gt_nonroot_outside_model"]
            == lab["test_scored_gt_nonroot_terms"]
        )
        assert lab["test_scored_gt_nonroot_outside_model"] > 0
        assert lab["deepfri1"]["model_terms"] == v1_checks[branch.lower()]["outputs"]

        rcov = row["reported_coverage"]
        assert rcov["unweighted"]["test_coverage"] == trow["test_coverage"]
        for weight_key in ("unweighted", "weighted"):
            for m, val in rcov[weight_key]["test_coverage"].items():
                n = round(val * den["test_scored"])
                assert round(n / den["test_scored"], 3) == round(val, 3)

        hom = cov["test_scored_homology"]["branches"][branch]
        for key in ("train", "train_plus_eval"):
            h = hom[key]
            assert h["n_queries"] == den["test_scored"]
            assert h["local_pident_ge_90"] <= h["local_pident_ge_50"] <= h["local_pident_ge_30"]
            assert h["global80_pident_ge_90"] <= h["global80_pident_ge_50"] <= h["global80_pident_ge_30"]
            assert h["global80_pident_ge_50"] <= h["local_pident_ge_50"]
        assert hom["train"]["global80_pident_ge_50"] <= hom["train_plus_eval"]["global80_pident_ge_50"]


def _build_synthetic_fixture(root: Path, split_cluster: bool = False) -> tuple[Path, Path, Path, Path]:
    repo = root / "deepFRI2"
    trainer = root / "deepFRI2-trainer"
    v1 = root / "v1_models"
    (repo / "params").mkdir(parents=True)
    (trainer / "configs").mkdir(parents=True)
    v1.mkdir(parents=True)

    obo_bytes = b"format-version: 1.2\n[Term]\nid: GO:0003674\n"
    (repo / "params/go_20250722.obo").write_bytes(obo_bytes)
    (trainer / "configs/data.yaml").write_text(
        "data:\n"
        "  data_version: '20250908'\n"
        "  go_version: '20250722'\n"
        "  dataset_name: 'DS_{data_version}'\n"
        "  testset_suffix: '_test_AF3'\n"
        "  cazyset_suffix: '_cazy_uniprot'\n"
        "  annotation_threshold: 50\n"
        "  max_seq_len: 1020\n"
        "preprocess:\n"
        "  exclude_roots: false\n"
        "  split:\n"
        "    min_seq_id: 0.5\n"
    )
    (trainer / "configs/paths.yaml").write_text(
        "layout:\n  struct_test_ids: '{source_data}/inputs/{data_version}/testset/proteins.txt'\n"
    )

    v1_cfg = {"gcn": {"models": {"mf": "m_mf", "bp": "m_bp", "cc": "m_cc"}}}
    (v1 / "model_config.json").write_text(json.dumps(v1_cfg))

    roots = {"MF": "GO:0003674", "BP": "GO:0008150", "CC": "GO:0005575"}
    archive = root / "data.zip"
    p_train = "AF-P00001-F1-model_v4_A"
    p_eval = "AF-P00002-F1-model_v4_A"

    with zipfile.ZipFile(archive, "w") as z:
        troot = "data/source_data/training/"
        z.writestr(troot + "inputs/20250908/graphs/20250722/go.obo", obo_bytes)
        z.writestr(troot + "inputs/20250908/testset/proteins.txt", "T00001\nT00002\n")
        z.writestr(
            troot + "sequences/DS_20250908_test_AF3_ca.fasta",
            ">T00001_A\nMKTAYIAK\n>T00002_A\nGGGGGGGG\n",
        )
        z.writestr(troot + "sequences/DS_20250908_cazy_uniprot_ca.fasta", ">C00001_A\nCCCCCCCC\n")

        for b, root_go in roots.items():
            in_go, out_go, old_go = f"GO:100000{b[0]}", f"GO:200000{b[0]}", f"GO:900000{b[0]}"
            (repo / "params" / b).mkdir(parents=True, exist_ok=True)
            (repo / "params" / b / "labels_syn.json").write_text(json.dumps({"0": root_go, "1": in_go}))
            (v1 / f"m_{b.lower()}_model_params.json").write_text(json.dumps({"goterms": [in_go, old_go]}))

            z.writestr(
                troot + f"inputs/20250908/graphs/20250722/graph_{b}.json",
                json.dumps({"nodes": [{"id": root_go}, {"id": in_go}, {"id": out_go}]}),
            )
            base = troot + f"target_matrix/DS_20250908/20250722__{b}__50/"
            cbase = troot + f"target_matrix/cazy/20250908/uniprot/{b}_50/"
            go_idx = {b: {root_go: 0, in_go: 1}}
            z.writestr(base + "target_matrix/go_indices.pkl", pickle.dumps(go_idx))
            z.writestr(cbase + "go_indices.pkl", pickle.dumps(go_idx))
            pv_trainval = {b: {"P00001": 1, "P00002": 1}}
            z.writestr(base + "target_matrix/protein_vectors.pkl", pickle.dumps(pv_trainval))
            # T00003 is annotated in test but absent from testset/proteins.txt, so dropped from test_scored
            z.writestr(
                base + "target_matrix/protein_vectors_test.pkl",
                pickle.dumps({b: {"T00001": 1, "T00002": 1, "T00003": 1}}),
            )
            z.writestr(cbase + "protein_vectors.pkl", pickle.dumps({b: {"C00001": 1}}))

            gt = pd.DataFrame({"DB_Object_ID": ["P00001", "P00002"], "GO_ID_all": [in_go, in_go]})
            gt_te = pd.DataFrame(
                {
                    "DB_Object_ID": ["T00001", "T00001", "T00002", "T00002", "T00003"],
                    "GO_ID_all": [root_go, in_go, root_go, out_go, in_go],
                }
            )
            gt_cz = pd.DataFrame({"AlphaFoldDB_Entry": ["C00001"], "GO": [in_go]})
            z.writestr(base + "target_matrix/grand_truth.pkl", pickle.dumps({b: gt}))
            z.writestr(base + "target_matrix/grand_truth_test.pkl", pickle.dumps({b: gt_te}))
            z.writestr(cbase + "grand_truth.pkl", pickle.dumps({b: gt_cz}))

            # T00001 shares exact sequence MKTAYIAK with training protein P00001
            z.writestr(base + "sequences_trainval.fasta", f">{p_train}\nMKTAYIAK\n>{p_eval}\nAAAAAAAA\n")
            z.writestr(
                base + "sequences_test.fasta",
                ">T00001\nMKTAYIAK\n>T00002\nGGGGGGGG\n>T00003\nTTTTTTTT\n",
            )
            z.writestr(base + "mmseqs_output/train.tsv", f"{p_train}\t{in_go}\n")
            z.writestr(base + "mmseqs_output/eval.tsv", f"{p_eval}\t{in_go}\n")
            rep_eval = p_train if split_cluster else p_eval
            z.writestr(
                base + "mmseqs_output/clusters.tsv",
                f"{p_train}\t{p_train}\n{rep_eval}\t{p_eval}\n",
            )

            header = "method,eval_coverage,test_coverage,cazy_coverage\n"
            methods = (
                "deepFRI",
                "deepFRI2 (sequence)",
                "deepFRI2 (structure)",
                "deepFRI2 (fusion)",
            )
            rows = "".join(f"{m},1.0,0.5,1.0\n" for m in methods)
            for flag in ("False", "True"):
                table_member = (
                    f"data/source_data/supplementary_tables/suppl_cafa_summary_table_{b}_{flag}.csv"
                )
                z.writestr(table_member, header + rows)

    return archive, repo, trainer, v1


def test_fri_coverage_synthetic_audit(tmp_path):
    mod = _load_fri_coverage()
    archive, repo, trainer, v1 = _build_synthetic_fixture(tmp_path)
    out = mod.audit(archive, repo, trainer, v1, verify=False)
    mf = out["branches"]["MF"]
    assert mf["denominators"]["test_annotated_all"] == 3
    assert mf["denominators"]["test_dropped_without_struct_id"] == 1
    assert mf["denominators"]["test_scored"] == 2
    assert mf["overlap"]["accession_trainval_test_scored"] == 0
    assert mf["overlap"]["test_scored_proteins_exact_seq_in_train"] == 1
    assert mf["labels"]["test_scored_gt_nonroot_in_model"] == 1
    assert mf["labels"]["test_scored_gt_nonroot_outside_model"] == 1
    assert mf["labels"]["deepfri1"]["missing_from_go_20250722_graph"] == 1

    bad_archive, repo2, trainer2, _ = _build_synthetic_fixture(tmp_path / "bad", split_cluster=True)
    with pytest.raises(ValueError, match="MMseqs cluster partition"):
        mod.audit(bad_archive, repo2, trainer2, verify=False)

    evil = pickle.dumps(Path("disallowed"))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        mod._unpickle(evil)


@pytest.mark.slow
def test_fri_coverage_release():
    req = ("DEEPFRI2_DATA", "DEEPFRI2_REPO", "DEEPFRI2_TRAINER")
    if any(not os.getenv(k) for k in req):
        pytest.skip(f"Set {', '.join(req)} to rerun fri_coverage")
    cmd = [sys.executable, str(BENCH / "fri_coverage.py"), *(os.environ[k] for k in req)]
    if v1 := os.getenv("DEEPFRI_MODELS"):
        cmd += ["--v1-models", v1]
    if threads := os.getenv("FRI_COVERAGE_DIAMOND_THREADS"):
        cmd += ["--diamond-threads", threads]
    actual = json.loads(subprocess.check_output(cmd))
    expected = json.loads((BENCH / "fri-coverage.json").read_text())
    if "DEEPFRI_MODELS" not in os.environ:
        for b in expected["branches"].values():
            b["labels"].pop("deepfri1", None)
    if "FRI_COVERAGE_DIAMOND_THREADS" not in os.environ:
        expected.pop("test_scored_homology", None)
    assert actual == expected
