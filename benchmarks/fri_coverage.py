"""Audit deepFRI2 test/eval/CAZy denominators, label spaces, MMseqs partitions, and sequence overlap."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pickle
import subprocess
from pathlib import Path

import polars as pl
import yaml

HERE = Path(__file__).resolve().parent
QUEUE = yaml.safe_load((HERE / "next.yaml").read_text())
BRANCHES = ("MF", "BP", "CC")
ROOTS = {"MF": "GO:0003674", "BP": "GO:0008150", "CC": "GO:0005575"}
METHODS = ("deepFRI", "deepFRI2 (sequence)", "deepFRI2 (structure)", "deepFRI2 (fusion)")

_ALLOWED_GLOBALS = {
    ("builtins", "bytearray"),
    ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pandas", "DataFrame"),
    ("pandas", "Index"),
    ("pandas", "RangeIndex"),
    ("pandas", "StringDtype"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.arrays", "ArrowStringArray"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pyarrow.lib", "_restore_array"),
    ("pyarrow.lib", "py_buffer"),
    ("pyarrow.lib", "type_for_alias"),
    ("torch", "Size"),
    ("torch._utils", "_rebuild_sparse_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch.serialization", "_get_layout"),
    ("torch.sparse_coo", "_rebuild_tensor_v2"),
    ("torch.storage", "_load_from_bytes"),
}


class DataOnlyUnpickler(pickle.Unpickler):
    """Restrict archive pickles to plain containers, numpy/pandas frames, and sparse tensors."""

    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")
        return super().find_class(module, name)


def _unpickle(raw: bytes):
    return DataOnlyUnpickler(io.BytesIO(raw)).load()


def _strip_accession(protein_id: str) -> str:
    if protein_id.startswith("AF-") and protein_id.endswith("-F1-model_v4_A"):
        return protein_id[3:-14]
    if protein_id.endswith("_A"):
        return protein_id[:-2]
    return protein_id


def _read_fasta(stream) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    for raw in stream:
        line = raw.decode().strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur is not None:
                seqs[cur] = "".join(buf)
            cur, buf = line[1:].strip().split()[0], []
        else:
            buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def _verify_checkout(root: Path, expected: str, paths: list[str]) -> None:
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected:
        raise ValueError(f"Expected {expected} in {root}, got {head}")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--exit-code", "--quiet", "HEAD", "--", *paths], check=True
    )


def _load_v1_terms(v1_models: Path) -> dict[str, set[str]]:
    cfg = json.loads((v1_models / "model_config.json").read_text())
    out = {}
    for branch in BRANCHES:
        prefix = Path(cfg["gcn"]["models"][branch.lower()]).name
        params = json.loads((v1_models / f"{prefix}_model_params.json").read_text())
        out[branch] = set(params["goterms"])
    return out


def _consistent_numerator(cov: float, denom: int) -> bool:
    n = round(cov * denom)
    return 0 <= n <= denom and round(n / denom, 3) == round(cov, 3)


def _diamond_homology(
    queries: dict[str, str],
    pool: dict[str, str],
    branch_sets: dict[str, tuple[set[str], set[str], set[str]]],
    threads: int,
) -> dict:
    from deepgolab.tools import diamond, workdir

    with workdir("fri_coverage") as wd:
        q_fa, db_fa = wd / "queries.fa", wd / "pool.fa"
        q_fa.write_text("".join(f">{k}\n{v}\n" for k, v in sorted(queries.items())))
        db_fa.write_text("".join(f">{k}\n{v}\n" for k, v in sorted(pool.items())))
        hits = diamond.search(
            q_fa, db_fa, wd / "hits", sensitivity="more-sensitive", evalue=1e-3, threads=threads
        )

    per_branch = {}
    for branch, (train_acc, eval_acc, test_scored) in branch_sets.items():
        branch_out = {}
        for target_name, targets in (("train", train_acc), ("train_plus_eval", train_acc | eval_acc)):
            sub = hits.table.filter(
                pl.col("query").is_in(list(test_scored)) & pl.col("target").is_in(list(targets))
            )
            loc = sub.group_by("query").agg(pl.col("pident").max())
            d_loc = dict(zip(loc["query"].to_list(), loc["pident"].to_list()))
            g80 = (
                sub.filter(pl.min_horizontal("qcov", "tcov") >= 80)
                .group_by("query")
                .agg(pl.col("pident").max())
            )
            d_g80 = dict(zip(g80["query"].to_list(), g80["pident"].to_list()))
            branch_out[target_name] = {
                "n_queries": len(test_scored),
                "n_no_hit": sum(p not in d_loc for p in test_scored),
                "local_pident_ge_30": sum(d_loc.get(p, 0.0) >= 30.0 for p in test_scored),
                "local_pident_ge_50": sum(d_loc.get(p, 0.0) >= 50.0 for p in test_scored),
                "local_pident_ge_90": sum(d_loc.get(p, 0.0) >= 90.0 for p in test_scored),
                "global80_pident_ge_30": sum(d_g80.get(p, 0.0) >= 30.0 for p in test_scored),
                "global80_pident_ge_50": sum(d_g80.get(p, 0.0) >= 50.0 for p in test_scored),
                "global80_pident_ge_90": sum(d_g80.get(p, 0.0) >= 90.0 for p in test_scored),
            }
        per_branch[branch] = branch_out
    return {
        "tool": hits.meta["tool"],
        "version": hits.meta["version"],
        "sensitivity": hits.meta["sensitivity"],
        "evalue": hits.meta["evalue"],
        "branches": per_branch,
    }


def audit(
    data_zip: Path,
    repo: Path,
    trainer: Path,
    v1_models: Path | None = None,
    *,
    diamond_threads: int = 0,
    verify: bool = True,
) -> dict:
    entry = QUEUE["deepfri2"]
    if verify:
        expected = entry["archive"]
        with data_zip.open("rb") as fh:
            if (
                data_zip.stat().st_size != expected["bytes"]
                or hashlib.file_digest(fh, "md5").hexdigest() != expected["md5"]
            ):
                raise ValueError("Archive size or MD5 mismatch against benchmarks/next.yaml")
        _verify_checkout(repo, entry["commit"], ["params", "src/deepFRI2/config.py"])
        _verify_checkout(
            trainer,
            entry["trainer_commit"],
            ["configs/data.yaml", "configs/paths.yaml", "src/deepfri2_trainer/utils/evaluator.py"],
        )

    data_cfg = yaml.safe_load((trainer / "configs/data.yaml").read_text())
    paths_cfg = yaml.safe_load((trainer / "configs/paths.yaml").read_text())
    dblock = data_cfg["data"]
    data_ver = str(dblock["data_version"])
    go_ver = str(dblock["go_version"])
    thresh = int(dblock["annotation_threshold"])
    dataset = dblock["dataset_name"].format(data_version=data_ver)
    test_suffix = dblock["testset_suffix"]
    cazy_suffix = dblock["cazyset_suffix"]
    max_seq_len = int(dblock["max_seq_len"])
    exclude_roots = bool(data_cfg["preprocess"]["exclude_roots"])

    v1_terms = _load_v1_terms(v1_models) if v1_models is not None else None
    params_dir = repo / "params"
    obo_repo_sha = hashlib.sha256((params_dir / f"go_{go_ver}.obo").read_bytes()).hexdigest()

    import zipfile

    root_prefix = "data/source_data/"
    train_root = root_prefix + "training/"
    with zipfile.ZipFile(data_zip) as z:
        obo_zip_sha = hashlib.sha256(
            z.read(train_root + f"inputs/{data_ver}/graphs/{go_ver}/go.obo")
        ).hexdigest()
        if obo_zip_sha != obo_repo_sha:
            raise ValueError("GO OBO mismatch between deepFRI2/params and source_data archive")

        struct_ids = set(
            z.read(train_root + f"inputs/{data_ver}/testset/proteins.txt").decode().split()
        )
        with z.open(train_root + f"sequences/{dataset}{test_suffix}_ca.fasta") as fh:
            test_store = {_strip_accession(k): v for k, v in _read_fasta(fh).items()}
        if set(test_store) != struct_ids:
            raise ValueError("testset/proteins.txt differs from test_AF3_ca.fasta accessions")

        with z.open(train_root + f"sequences/{dataset}{cazy_suffix}_ca.fasta") as fh:
            cazy_store = {_strip_accession(k): v for k, v in _read_fasta(fh).items()}

        mf_curve_denoms = {}
        curves_member = root_prefix + "intermediate/finetuning/cafa_detail_curves.pkl"
        if curves_member in z.namelist():
            curves = _unpickle(z.read(curves_member))["all"]
            for split_name in ("eval", "test", "cazy"):
                sub = curves[(curves["method"] == "Fusion model") & (curves["split"] == split_name)]
                row = sub.loc[sub["f"].idxmax()]
                mf_curve_denoms[split_name] = int(round(float(row["n"]) / float(row["cov"])))

        pool_seqs: dict[str, str] = {}
        branch_sets: dict[str, tuple[set[str], set[str], set[str]]] = {}
        branches_report: dict[str, dict] = {}

        for branch in BRANCHES:
            tbase = train_root + f"target_matrix/{dataset}/{go_ver}__{branch}__{thresh}/"
            cbase = train_root + f"target_matrix/cazy/{data_ver}/uniprot/{branch}_{thresh}/"
            graph_nodes = {
                n["id"]
                for n in json.loads(
                    z.read(train_root + f"inputs/{data_ver}/graphs/{go_ver}/graph_{branch}.json")
                )["nodes"]
            }

            go_idx = _unpickle(z.read(tbase + "target_matrix/go_indices.pkl"))[branch]
            cazy_go_idx = _unpickle(z.read(cbase + "go_indices.pkl"))[branch]
            repo_labels = json.loads(next((params_dir / branch).glob("labels_*.json")).read_text())
            if {go: int(i) for i, go in repo_labels.items()} != go_idx or cazy_go_idx != go_idx:
                raise ValueError(f"{branch} GO label map mismatch across trainer, CAZy, and params")

            pv = _unpickle(z.read(tbase + "target_matrix/protein_vectors.pkl"))[branch]
            pv_test = _unpickle(z.read(tbase + "target_matrix/protein_vectors_test.pkl"))[branch]
            gt = _unpickle(z.read(tbase + "target_matrix/grand_truth.pkl"))[branch]
            gt_test = _unpickle(z.read(tbase + "target_matrix/grand_truth_test.pkl"))[branch]
            cazy_pv = _unpickle(z.read(cbase + "protein_vectors.pkl"))[branch]
            cazy_gt = _unpickle(z.read(cbase + "grand_truth.pkl"))[branch]

            with z.open(tbase + "sequences_trainval.fasta") as fh:
                seq_tv = {_strip_accession(k): v for k, v in _read_fasta(fh).items()}
            with z.open(tbase + "sequences_test.fasta") as fh:
                seq_te = {_strip_accession(k): v for k, v in _read_fasta(fh).items()}
            pool_seqs.update(seq_tv)

            train_raw = {
                line.split("\t", 1)[0]
                for line in z.read(tbase + "mmseqs_output/train.tsv").decode().splitlines()
                if line.strip()
            }
            eval_raw = {
                line.split("\t", 1)[0]
                for line in z.read(tbase + "mmseqs_output/eval.tsv").decode().splitlines()
                if line.strip()
            }
            clusters: dict[str, set[str]] = {}
            for line in z.read(tbase + "mmseqs_output/clusters.tsv").decode().splitlines():
                if line.strip():
                    rep, mem = line.split()
                    clusters.setdefault(rep, set()).update((rep, mem))

            clustered_all = set().union(*clusters.values()) if clusters else set()
            split_clusters = sum(
                1 for members in clusters.values() if (members & train_raw) and (members & eval_raw)
            )
            if split_clusters or clustered_all != (train_raw | eval_raw) or (train_raw & eval_raw):
                raise ValueError(f"{branch} MMseqs cluster partition integrity check failed")

            train_acc = {_strip_accession(x) for x in train_raw}
            eval_acc = {_strip_accession(x) for x in eval_raw}
            if (train_acc | eval_acc) != set(pv) or (train_acc | eval_acc) != set(seq_tv):
                raise ValueError(f"{branch} train/eval IDs do not match protein_vectors or FASTA")

            test_annot_acc = set(pv_test)
            if test_annot_acc != set(seq_te):
                raise ValueError(f"{branch} protein_vectors_test differs from sequences_test.fasta")
            # Matches deepfri2_trainer.utils.evaluator.load_ground_truth(..., split="test")
            test_scored_acc = test_annot_acc & struct_ids
            if any(seq_te[p] != test_store[p] for p in test_scored_acc):
                raise ValueError(f"{branch} sequence mismatch between sequences_test and test_AF3_ca")

            cazy_acc = set(cazy_pv)
            if cazy_acc - set(cazy_store):
                raise ValueError(f"{branch} CAZy target proteins missing from CAZy FASTA")

            gt_eval = gt[gt["DB_Object_ID"].isin(eval_acc)]
            gt_test_scored = gt_test[gt_test["DB_Object_ID"].isin(test_scored_acc)]
            cazy_gt_scored = cazy_gt[cazy_gt["AlphaFoldDB_Entry"].isin(cazy_acc)]

            eval_denom = int(gt_eval["DB_Object_ID"].nunique())
            test_denom = int(gt_test_scored["DB_Object_ID"].nunique())
            cazy_denom = int(cazy_gt_scored["AlphaFoldDB_Entry"].nunique())
            if (eval_denom, test_denom, cazy_denom) != (
                len(eval_acc),
                len(test_scored_acc),
                len(cazy_acc),
            ):
                raise ValueError(f"{branch} ground-truth unique proteins differ from kept split IDs")
            if branch == "MF" and mf_curve_denoms:
                if (
                    mf_curve_denoms["eval"],
                    mf_curve_denoms["test"],
                    mf_curve_denoms["cazy"],
                ) != (eval_denom, test_denom, cazy_denom):
                    raise ValueError("MF curve denominators disagree with load_ground_truth counts")

            train_seqs = {seq_tv[p] for p in train_acc}
            eval_seqs = {seq_tv[p] for p in eval_acc}

            root = ROOTS[branch]
            idx_set = set(go_idx)
            idx_nonroot = idx_set - {root}
            test_terms = set(gt_test_scored["GO_ID_all"])
            test_terms_nonroot = test_terms - {root}
            by_prot = gt_test_scored.groupby("DB_Object_ID")["GO_ID_all"].agg(set)

            labels_info: dict[str, object] = {
                "graph_terms": len(graph_nodes),
                "model_terms": len(idx_set),
                "root_term": root,
                "root_in_model_terms": root in idx_set,
                "exclude_roots_config": exclude_roots,
                "test_scored_gt_pairs": int(
                    len(gt_test_scored[["DB_Object_ID", "GO_ID_all"]].drop_duplicates())
                ),
                "test_scored_gt_terms": len(test_terms),
                "test_scored_gt_nonroot_terms": len(test_terms_nonroot),
                "test_scored_gt_nonroot_in_model": len(test_terms_nonroot & idx_nonroot),
                "test_scored_gt_nonroot_outside_model": len(test_terms_nonroot - idx_nonroot),
                "test_scored_proteins_only_root": sum(s <= {root} for s in by_prot),
                "test_scored_proteins_with_nonroot_in_model": sum(
                    bool((s - {root}) & idx_nonroot) for s in by_prot
                ),
            }
            if v1_terms is not None:
                v1_set = v1_terms[branch]
                labels_info["deepfri1"] = {
                    "model_terms": len(v1_set),
                    "in_go_20250722_graph": len(v1_set & graph_nodes),
                    "missing_from_go_20250722_graph": len(v1_set - graph_nodes),
                    "in_deepfri2_model_terms": len(v1_set & idx_set),
                    "test_scored_gt_nonroot_covered": len(test_terms_nonroot & v1_set),
                    "test_scored_proteins_with_nonroot_in_v1": sum(
                        bool((s - {root}) & v1_set) for s in by_prot
                    ),
                }

            cov_tables: dict[str, dict] = {}
            for flag, key in (("False", "unweighted"), ("True", "weighted")):
                raw = z.read(
                    root_prefix + f"supplementary_tables/suppl_cafa_summary_table_{branch}_{flag}.csv"
                ).decode()
                rows = {r["method"]: r for r in csv.DictReader(io.StringIO(raw))}
                entry_cov = {
                    "eval_coverage": {m: float(rows[m]["eval_coverage"]) for m in METHODS},
                    "test_coverage": {m: float(rows[m]["test_coverage"]) for m in METHODS},
                }
                if "cazy_coverage" in rows[METHODS[0]]:
                    entry_cov["cazy_coverage"] = {m: float(rows[m]["cazy_coverage"]) for m in METHODS}
                for split_key, denom in (("test_coverage", test_denom), ("eval_coverage", eval_denom)):
                    for m, val in entry_cov[split_key].items():
                        if not _consistent_numerator(val, denom):
                            raise ValueError(
                                f"{branch} {key} {m} {split_key}={val} incompatible with {denom}"
                            )
                cov_tables[key] = entry_cov

            branch_sets[branch] = (train_acc, eval_acc, test_scored_acc)
            branches_report[branch] = {
                "denominators": {
                    "train": len(train_acc),
                    "eval_scored": eval_denom,
                    "test_store_struct_ids": len(struct_ids),
                    "test_annotated_all": len(test_annot_acc),
                    "test_dropped_without_struct_id": len(test_annot_acc - struct_ids),
                    "test_scored": test_denom,
                    "test_scored_len_le_1000": sum(len(test_store[p]) <= 1000 for p in test_scored_acc),
                    "test_scored_len_le_max_seq_len": sum(
                        len(test_store[p]) <= max_seq_len for p in test_scored_acc
                    ),
                    "cazy_store": len(cazy_store),
                    "cazy_scored": cazy_denom,
                },
                "mmseqs_partition": {
                    "clusters_total": len(clusters),
                    "train_clusters": sum(bool(c & train_raw) for c in clusters.values()),
                    "eval_clusters": sum(bool(c & eval_raw) for c in clusters.values()),
                    "split_clusters": split_clusters,
                    "max_cluster_size": max(len(c) for c in clusters.values()),
                    "configured_min_seq_id": float(data_cfg["preprocess"]["split"]["min_seq_id"]),
                },
                "overlap": {
                    "accession_train_eval": len(train_acc & eval_acc),
                    "accession_trainval_test_annotated": len((train_acc | eval_acc) & test_annot_acc),
                    "accession_trainval_test_scored": len((train_acc | eval_acc) & test_scored_acc),
                    "accession_train_cazy_scored": len(train_acc & cazy_acc),
                    "accession_eval_cazy_scored": len(eval_acc & cazy_acc),
                    "accession_test_scored_cazy_scored": len(test_scored_acc & cazy_acc),
                    "exact_seq_train_eval": len(train_seqs & eval_seqs),
                    "test_scored_proteins_exact_seq_in_train": sum(
                        test_store[p] in train_seqs for p in test_scored_acc
                    ),
                    "test_scored_proteins_exact_seq_in_eval": sum(
                        test_store[p] in eval_seqs for p in test_scored_acc
                    ),
                    "test_annotated_proteins_exact_seq_in_trainval": sum(
                        seq_te[p] in (train_seqs | eval_seqs) for p in test_annot_acc
                    ),
                    "cazy_scored_proteins_exact_seq_in_train": sum(
                        cazy_store[p] in train_seqs for p in cazy_acc
                    ),
                    "cazy_scored_proteins_exact_seq_in_eval": sum(
                        cazy_store[p] in eval_seqs for p in cazy_acc
                    ),
                },
                "labels": labels_info,
                "reported_coverage": cov_tables,
            }

    result: dict[str, object] = {
        "dataset": dataset,
        "data_version": data_ver,
        "go_version": go_ver,
        "annotation_threshold": thresh,
        "max_seq_len": max_seq_len,
        "obo_sha256": obo_repo_sha,
        "struct_test_ids_layout": paths_cfg["layout"]["struct_test_ids"],
        "mf_curve_denominators": mf_curve_denoms,
        "branches": branches_report,
    }
    if diamond_threads > 0:
        result["test_scored_homology"] = _diamond_homology(
            test_store, pool_seqs, branch_sets, threads=diamond_threads
        )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip", type=Path, help="Path to deepFRI2 Zenodo data.zip")
    ap.add_argument("repo", type=Path, help="Path to deepFRI2 inference checkout")
    ap.add_argument("trainer", type=Path, help="Path to deepFRI2-trainer checkout")
    ap.add_argument("--v1-models", type=Path, default=None, help="Optional DeepFRI 1 trained_models dir")
    ap.add_argument("--diamond-threads", type=int, default=0, help="Run DIAMOND homology check if > 0")
    args = ap.parse_args()
    report = audit(
        args.zip.resolve(),
        args.repo.resolve(),
        args.trainer.resolve(),
        args.v1_models.resolve() if args.v1_models else None,
        diamond_threads=args.diamond_threads,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
