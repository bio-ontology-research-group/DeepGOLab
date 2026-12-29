"""Bulk embedding extraction from a FASTA file into an :class:`EmbeddingStore`.

Used to compute protein language model embeddings for whole datasets, on a GPU cluster or on CPU::

    python -m deepgolab.features.extract --fasta proteins.fasta --model esm2_t33_650M_UR50D \
        --store-root $PROTFUNC_DATA/embeddings --dtype float16 --token-budget 16384

The FASTA ids are used as store keys, so write it with ``seq_key(sequence)`` as the id (see
``EmbeddingStore``): rows are then shared by every protein with that sequence and by every dataset.

Properties the extraction relies on:

* **resumable** - only ``store.missing(keys)`` is computed, and each chunk of ``flush_every``
  sequences is written (append + atomic index part) before the next one starts. Re-running after a
  crash or a Slurm time limit continues where it stopped.
* **length-sorted** - the remaining sequences are processed shortest first, so a chunk holds
  sequences of similar length and little padding is computed. (``PLMEmbedding`` also sorts inside a
  chunk, but only over the ``flush_every`` sequences it is given.)
* **truncation** - ``max_len`` residues are kept (``long="truncate"``); the number of sequences that
  were truncated is reported and written into the run statistics.

``stats.json`` next to the store directory records the model, its hub revision, the dtype, the
truncation, wall time, proteins/s and residues/s.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .plm import PLMEmbedding, data_root
from .store import seq_key


def read_fasta(path: str | os.PathLike) -> Iterator[tuple[str, str]]:
    """(id, sequence) of a FASTA file; the id is the first whitespace-separated token of the header."""
    ident, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if ident is not None:
                    yield ident, "".join(chunks)
                ident, chunks = line[1:].split()[0], []
            else:
                chunks.append(line)
    if ident is not None:
        yield ident, "".join(chunks)


def write_fasta(path: str | os.PathLike, records: dict[str, str]) -> None:
    with open(path, "w") as fh:
        for k, s in records.items():
            fh.write(f">{k}\n{s}\n")


def extract(
    fasta: str | os.PathLike,
    featurizer: PLMEmbedding,
    *,
    limit: int | None = None,
    sample: int | None = None,
    key_from_sequence: bool = False,
    log_every: float = 60.0,
    chunk: int | None = None,
    progress_path: str | os.PathLike | None = None,
) -> dict:
    """Fill ``featurizer.store`` with the embeddings of every sequence in `fasta`.

    Returns a statistics dictionary (also written to `progress_path` while it runs, if given).
    `key_from_sequence` recomputes the store key from the sequence instead of trusting the FASTA id.
    `limit` keeps the `limit` shortest sequences, `sample` keeps `sample` sequences spread evenly over
    the length-sorted list (a representative test set that also contains the longest sequences).
    """
    records: dict[str, str] = {}
    for ident, seq in read_fasta(fasta):
        s = seq.strip().upper()
        key = seq_key(s) if key_from_sequence else ident
        records.setdefault(key, s)
    keys = list(records)
    if limit is not None or sample is not None:
        order = sorted(keys, key=lambda k: len(records[k]))
        if limit is not None:
            order = order[:limit]
        if sample is not None and sample < len(order):
            order = [order[i] for i in np.linspace(0, len(order) - 1, sample).round().astype(int)]
        keys = order
    store = featurizer.store
    todo = store.missing(keys)
    todo.sort(key=lambda k: len(records[k]))
    n_before = len(store)
    stats = {
        "model": featurizer.model_name,
        "revision": featurizer.model_revision(),
        "encoder_id": featurizer.id,
        "dtype": featurizer.dtype,
        "dim": featurizer.dim,
        "device": featurizer._device(),
        "max_len": featurizer.max_len,
        "long": featurizer.long,
        "token_budget": featurizer.token_budget,
        "fasta": str(fasta),
        "store": str(store.dir),
        "sequences_in_fasta": len(records),
        "sequences_requested": len(keys),
        "sample": sample,
        "already_in_store": len(keys) - len(todo),
        "rows_in_store_before": n_before,
        "to_compute": len(todo),
        "truncated": int(sum(len(records[k]) > featurizer.max_len for k in todo)),
        "residues_total": int(sum(len(records[k]) for k in todo)),
        "residues_computed": int(sum(min(len(records[k]), featurizer.max_len) for k in todo)),
        "done": 0,
        "finished": False,
    }

    def flush_stats() -> None:
        if progress_path:
            tmp = Path(str(progress_path) + ".tmp")
            tmp.write_text(json.dumps(stats, indent=1))
            os.replace(tmp, progress_path)

    flush_stats()
    size = int(chunk or featurizer.flush_every)
    t0 = time.perf_counter()
    last = t0
    done = residues = 0
    for lo in range(0, len(todo), size):
        part = todo[lo : lo + size]
        res: dict[int, np.ndarray] = {}
        for i, a in featurizer._embed_iter([records[k] for k in part]):
            res[i] = a
        store.put(part, np.stack([res[i] for i in range(len(part))]))
        done += len(part)
        residues += sum(min(len(records[k]), featurizer.max_len) for k in part)
        now = time.perf_counter()
        if now - last >= log_every or lo + size >= len(todo):
            el = now - t0
            stats.update(done=done, seconds=round(el, 1), proteins_per_s=round(done / el, 2),
                         residues_per_s=round(residues / el, 1))
            flush_stats()
            print(f"[extract] {done}/{len(todo)} seq  {done / el:.2f} seq/s  {residues / el:.0f} res/s",
                  flush=True)
            last = now
    el = max(time.perf_counter() - t0, 1e-9)
    stats.update(done=done, finished=True, seconds=round(el, 1),
                 proteins_per_s=round(done / el, 2) if done else 0.0,
                 residues_per_s=round(residues / el, 1) if done else 0.0,
                 rows_in_store_after=len(store))
    flush_stats()
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="compute PLM embeddings for a FASTA into an EmbeddingStore")
    p.add_argument("--fasta", required=True)
    p.add_argument("--model", default="esm2_t33_650M_UR50D")
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--pooling", default="mean")
    p.add_argument("--max-len", type=int, default=1022)
    p.add_argument("--long", default="truncate", choices=("truncate", "window"))
    p.add_argument("--dtype", default="float16")
    p.add_argument("--device", default="auto")
    p.add_argument("--token-budget", type=int, default=8192)
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--flush-every", type=int, default=2048)
    p.add_argument("--store-root", default=None)
    p.add_argument("--limit", type=int, default=None, help="only the N shortest sequences")
    p.add_argument("--sample", type=int, default=None,
                   help="N sequences spread evenly over the length-sorted list (test runs)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--stats", default=None, help="where to write stats.json")
    a = p.parse_args(argv)
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)
    feat = PLMEmbedding(a.model, layer=a.layer, pooling=a.pooling, max_len=a.max_len, long=a.long,
                        device=a.device, dtype=a.dtype, token_budget=a.token_budget, max_batch=a.max_batch,
                        store_root=a.store_root or (data_root() / "embeddings"),
                        local_files_only=a.local_files_only, flush_every=a.flush_every)
    stats = extract(a.fasta, feat, limit=a.limit, sample=a.sample, progress_path=a.stats)
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
