"""The `Dataset` container produced by every dataset builder, with save/load to a directory."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from deepgolab.features.store import EmbeddingStore, EmbeddingView
from deepgolab.hits import HitTable
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace

ASPECTS = ("mf", "bp", "cc")
NAMESPACE_TO_ASPECT = {"molecular_function": "mf", "biological_process": "bp", "cellular_component": "cc"}
LETTER_TO_ASPECT = {"F": "mf", "P": "bp", "C": "cc"}


def _relocate(path: str | None, directory: Path | None = None) -> Path | None:
    """The ontology path recorded in ``dataset.json`` is absolute (``<data root>/resources/<sha>/...``).  A dataset
    directory copied to another machine keeps working when the same resource file sits under that machine's
    ``$PROTFUNC_DATA`` (snapshot.data_root): if the recorded path is missing, look for it there."""
    if not path:
        return None
    p = Path(path)
    if directory is not None and not p.is_absolute() and (directory / p).is_file():
        return directory / p
    if not p.exists() and "resources" in p.parts:
        from deepgolab.snapshot import data_root

        q = data_root().joinpath(*p.parts[p.parts.index("resources"):])
        if q.exists():
            return q
    return p


class SparseView:
    """Sparse feature rows per protein (e.g. InterPro domain membership). `get(ids)` returns a CSR matrix
    (rows in the order of `ids`; unknown ids give empty rows); `vocab` names the columns."""

    def __init__(self, ids: Sequence[str], vocab: Sequence[str], matrix: sp.spmatrix):
        self.ids = np.asarray(list(ids), dtype=object)
        self.vocab = np.asarray(list(vocab), dtype=object)
        self.matrix = sp.csr_matrix(matrix, dtype=np.float32)
        if self.matrix.shape != (len(self.ids), len(self.vocab)):
            raise ValueError("matrix shape does not match ids and vocab")
        self._row = {p: i for i, p in enumerate(self.ids.tolist())}

    def get(self, ids) -> sp.csr_matrix:
        idx = np.array([self._row.get(p, -1) for p in list(ids)], dtype=np.int64)
        # row selection as a sparse product: cost grows with the rows asked for, not with the whole matrix
        # (the former vstack copied every row on each call, which dominated a training loop's batch loading)
        have = np.nonzero(idx >= 0)[0]
        sel = sp.csr_matrix((np.ones(len(have), dtype=np.float32), (have, idx[have])),
                            shape=(len(idx), self.matrix.shape[0]))
        return (sel @ self.matrix).tocsr()

    def save(self, path: Path) -> None:
        m = self.matrix
        np.savez_compressed(path, data=m.data, indices=m.indices, indptr=m.indptr, shape=np.asarray(m.shape),
                            ids=np.asarray(self.ids.tolist(), dtype=str), vocab=np.asarray(self.vocab.tolist(), dtype=str))

    @classmethod
    def load(cls, path: Path) -> SparseView:
        z = np.load(path, allow_pickle=False)
        m = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return cls(z["ids"].tolist(), z["vocab"].tolist(), m)


@dataclass
class Dataset:
    """A benchmark dataset: proteins with views, labels per aspect, term lists, splits and provenance.

    * `labels[aspect]`: direct (non-propagated) annotations as a 0/1 ProteinTermMatrix; rows are the proteins
      with at least one annotation in the aspect; columns are every term of the aspect that occurs in the
      annotations of the dataset.
    * `labels_propagated[aspect]`: the propagated annotations as published (same rows and columns as `labels`
      or a superset of columns), empty if the source provides none.
    * `term_space[aspect]`: the term list the original paper trained on (a subset of the columns above;
      `ProteinTermMatrix.select_terms` restricts a matrix to it).
    * `splits[name]`: published train/valid/test assignments (`Split`).
    * `meta`: source files with sha256, paper, definition of "experimental", ontology release, notes.
    """

    name: str
    proteins: ProteinSet
    labels: dict[str, ProteinTermMatrix]
    term_space: dict[str, TermSpace]
    ontology_path: Path | None = None
    splits: dict[str, Split] = field(default_factory=dict)
    labels_propagated: dict[str, ProteinTermMatrix] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- helpers ------------------------------------------------------------------------------
    def ontology(self, relations=("is_a", "part_of")):
        from deepgolab.ontology import Ontology  # lazy: owned by another package

        if self.ontology_path is None:
            raise ValueError("dataset has no ontology_path")
        return Ontology.load(self.ontology_path, relations=tuple(relations))

    def ontology_release(self) -> str:
        return next(iter(self.term_space.values())).ontology

    def fold_counts(self, split: str, aspect: str, propagated: bool = True) -> dict[str, int]:
        """Number of proteins per fold with at least one label in the aspect."""
        m = (self.labels_propagated if propagated and self.labels_propagated else self.labels)[aspect]
        have = set(m.proteins.tolist())
        sp_ = self.splits[split]
        out: dict[str, int] = {}
        for p, f in zip(sp_.proteins.tolist(), sp_.fold.tolist()):
            if p in have:
                out[f] = out.get(f, 0) + 1
        return out

    # ---- persistence --------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as pq

        d = Path(directory)
        (d / "views").mkdir(parents=True, exist_ok=True)
        (d / "splits").mkdir(exist_ok=True)
        ids = self.proteins.ids.tolist()
        cols: dict[str, Any] = {"protein": ids}
        extra_views: list[dict[str, str]] = []
        for vname, v in self.proteins.views.items():
            if vname == "sequence":
                cols["sequence"] = [v.get(p) for p in ids] if isinstance(v, dict) else list(v.get(ids))
            elif vname == "structure":  # PDB chain id per protein (no coordinates), e.g. deepfri_go
                cols["structure"] = [v.get(p) for p in ids] if isinstance(v, dict) else list(v.get(ids))
            elif vname == "taxon":
                tx = [v.get(p) for p in ids] if isinstance(v, dict) else list(v.get(ids))
                cols["taxon"] = pa.array(tx, type=pa.int32())
            elif isinstance(v, HitTable):
                fn = "hits_" + vname.split(":", 1)[1].replace("/", "_")
                v.save(d / "views" / fn)
                extra_views.append({"name": vname, "kind": "hits", "file": fn})
            elif isinstance(v, EmbeddingView):
                fn = "embedding_" + vname.replace(":", "_").replace("/", "_")
                pq.write_table(pa.table({"protein": list(v.id_to_key), "key": list(v.id_to_key.values())}),
                               d / "views" / (fn + ".parquet"))
                (d / "views" / (fn + ".json")).write_text(json.dumps(
                    {"store_root": str(v.store.dir.parent.resolve()), "encoder": v.store.encoder}))
                extra_views.append({"name": vname, "kind": "embedding", "file": fn})
            elif isinstance(v, SparseView):
                fn = "sparse_" + vname.replace(":", "_").replace("/", "_") + ".npz"
                v.save(d / "views" / fn)
                extra_views.append({"name": vname, "kind": "sparse", "file": fn})
            else:
                raise NotImplementedError(f"cannot save view {vname!r} of type {type(v).__name__}")
        pq.write_table(pa.table(cols), d / "proteins.parquet")
        for a, m in self.labels.items():
            m.save(d / f"labels_{a}")
        for a, m in self.labels_propagated.items():
            m.save(d / f"labels_propagated_{a}")
        for n, s in self.splits.items():
            s.save(d / "splits" / n)
        head = {
            "name": self.name,
            "ontology_path": str(self.ontology_path) if self.ontology_path else None,
            "term_space": {a: {"ontology": t.ontology, "terms": t.terms.tolist()} for a, t in self.term_space.items()},
            "labels": sorted(self.labels), "labels_propagated": sorted(self.labels_propagated),
            "splits": sorted(self.splits), "views": extra_views, "meta": self.meta,
        }
        (d / "dataset.json").write_text(json.dumps(head, indent=1, default=str))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> Dataset:
        import pyarrow.parquet as pq

        d = Path(directory)
        h = json.loads((d / "dataset.json").read_text())
        t = pq.read_table(d / "proteins.parquet")
        ids = t["protein"].to_pylist()
        views: dict[str, Any] = {}
        if "sequence" in t.column_names:
            views["sequence"] = dict(zip(ids, t["sequence"].to_pylist()))
        if "structure" in t.column_names:
            views["structure"] = dict(zip(ids, t["structure"].to_pylist()))
        if "taxon" in t.column_names:
            views["taxon"] = dict(zip(ids, t["taxon"].to_pylist()))
        for v in h["views"]:
            if v["kind"] == "hits":
                views[v["name"]] = HitTable.load(d / "views" / v["file"])
            elif v["kind"] == "embedding":
                ref = json.loads((d / "views" / (v["file"] + ".json")).read_text())
                tab = pq.read_table(d / "views" / (v["file"] + ".parquet"))
                root = Path(ref["store_root"])
                if not (root / ref["encoder"]).exists():  # dataset directory copied to another machine
                    from deepgolab.snapshot import data_root

                    root = data_root() / "embeddings"
                store = EmbeddingStore(root, ref["encoder"], create=False)
                views[v["name"]] = EmbeddingView(store, dict(zip(tab["protein"].to_pylist(), tab["key"].to_pylist())))
            else:
                views[v["name"]] = SparseView.load(d / "views" / v["file"])
        return cls(
            name=h["name"],
            proteins=ProteinSet(ids, views),
            labels={a: ProteinTermMatrix.load(d / f"labels_{a}") for a in h["labels"]},
            labels_propagated={a: ProteinTermMatrix.load(d / f"labels_propagated_{a}") for a in h["labels_propagated"]},
            term_space={a: TermSpace(x["ontology"], np.asarray(x["terms"], dtype=object)) for a, x in h["term_space"].items()},
            ontology_path=_relocate(h["ontology_path"], d),
            splits={n: Split.load(d / "splits" / n) for n in h["splits"]},
            meta=h["meta"],
        )
