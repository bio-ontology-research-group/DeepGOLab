"""Protein language model embeddings (HuggingFace transformers) with a persistent EmbeddingStore.

Supported families (detected from ``config.model_type``): ESM-2 (``facebook/esm2_t6_8M_UR50D`` ...
``esm2_t36_3B_UR50D``), ProtT5 encoder (``Rostlab/prot_t5_xl_half_uniref50-enc``), ProtBERT
(``Rostlab/prot_bert``). A short name such as ``esm2_t33_650M_UR50D`` is expanded to the hub id.

Conventions
* ``layer`` indexes ``hidden_states`` of the model (0 = embedding output, -1 = last). For the last layer
  HuggingFace returns the state after the final layer norm (ESM ``emb_layer_norm_after``, T5 final norm).
* ``pooling``: ``mean`` over the residue positions only (no <cls>/<eos>/<pad> tokens), ``cls`` (first
  token; ESM and ProtBERT only), ``max`` over residue positions, ``none`` = per-residue embeddings
  (stored as shards, ``view.get`` returns a list of [len, dim] arrays).
* long sequences: ``long="truncate"`` keeps the first ``max_len`` residues; ``long="window"`` runs windows
  of ``max_len`` residues with step ``stride`` (default max_len // 2; the last window is aligned to the
  sequence end) and averages the per-residue states over the windows covering a residue; ``mean`` then
  equals the mean of these averaged states, ``cls`` the mean of the window <cls> vectors, ``max`` the
  maximum over windows of the per-window maxima (an approximation: the average is not taken first).
* batches are formed after sorting windows by length, so that padded tokens per batch <= ``token_budget``.
* half precision: with CUDA and ``dtype="float16"`` the model runs in fp16; on CPU it always runs in fp32.
  The store dtype is ``dtype`` in both cases.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..registry import register
from .store import EmbeddingStore, EmbeddingView, Featurizer, encoder_id, seq_key

_HUB = {"esm2": "facebook/", "esm1b": "facebook/", "esm1v": "facebook/", "prot_t5": "Rostlab/",
        "prot_bert": "Rostlab/"}
_NONSTANDARD = str.maketrans({"U": "X", "Z": "X", "O": "X", "B": "X"})


def data_root() -> Path:
    return Path(os.environ.get("PROTFUNC_DATA", "~/.cache/protfunc")).expanduser()


def _hub_name(model: str) -> str:
    if "/" in model or os.path.exists(model):
        return model
    for prefix, org in _HUB.items():
        if model.startswith(prefix):
            return org + model
    return model


def window_layout(n: int, max_len: int, stride: int) -> list[tuple[int, int]]:
    """(start, end) windows over n residues: step `stride`, last window aligned to the end."""
    if n <= max_len:
        return [(0, n)]
    starts = list(range(0, n - max_len + 1, stride))
    if starts[-1] != n - max_len:
        starts.append(n - max_len)
    return [(s, s + max_len) for s in starts]


@register("featurizer", "plm")
class PLMEmbedding(Featurizer):
    def __init__(self, model: str = "esm2_t33_650M_UR50D", layer: int = -1, pooling: str = "mean",
                 max_len: int = 1022, long: str = "truncate", stride: int | None = None, device: str = "auto",
                 dtype: str = "float16", token_budget: int = 8192, max_batch: int = 128,
                 store_root: str | os.PathLike | None = None, local_files_only: bool = False,
                 progress: bool = False, flush_every: int = 1024, revision: str | None = None):
        if pooling not in ("mean", "cls", "max", "none"):
            raise ValueError("pooling must be mean, cls, max or none")
        if long not in ("truncate", "window"):
            raise ValueError("long must be truncate or window")
        self.model_name = _hub_name(model)
        self.layer, self.pooling, self.max_len, self.long = int(layer), pooling, int(max_len), long
        self.stride = int(stride or max(1, self.max_len // 2))
        self.device, self.dtype = device, dtype
        self.token_budget, self.max_batch, self.flush_every = int(token_budget), int(max_batch), int(flush_every)
        self.store_root = Path(store_root) if store_root else data_root() / "embeddings"
        self.local_files_only, self.progress = local_files_only, progress
        self._model = self._tok = self._store = None
        from transformers import AutoConfig

        self.revision = revision
        opts = {"revision": revision} if revision else {}
        cfg = AutoConfig.from_pretrained(self.model_name, local_files_only=local_files_only, **opts)
        self._cfg = cfg
        self.family = {"esm": "esm", "t5": "t5", "bert": "bert"}.get(cfg.model_type)
        if self.family is None:
            raise ValueError(f"unsupported model type {cfg.model_type!r}")
        if self.family == "t5" and pooling == "cls":
            raise ValueError("ProtT5 has no <cls> token; use mean, max or none")
        self.dim = int(getattr(cfg, "hidden_size", None) or cfg.d_model)
        self.n_layers = int(cfg.num_hidden_layers if hasattr(cfg, "num_hidden_layers") else cfg.num_layers)
        if not -self.n_layers - 1 <= self.layer <= self.n_layers:
            raise ValueError(f"layer {self.layer} outside [-{self.n_layers + 1}, {self.n_layers}]")
        self.prefix = 0 if self.family == "t5" else 1  # special tokens before / after the residues
        self.id = encoder_id(self.model_name, self.layer, self.pooling, self.max_len, self.dtype, self.long)
        if revision:
            from hashlib import sha256
            self.id += ".rev-" + sha256(revision.encode()).hexdigest()[:16]
        self.output_shape = (self.dim,)

    def model_revision(self) -> str | None:
        """The hub commit the checkpoint was resolved to (``None`` for a local path).

        Three sources, in order: the ``_commit_hash`` that ``AutoConfig`` attaches (not set by every
        transformers version, and not in offline mode), the name of the ``snapshots/<sha>/``
        directory the cached ``config.json`` lies in (works offline), and finally the hub.
        """
        rev = getattr(self._cfg, "_commit_hash", None)
        if rev:
            return str(rev)
        try:  # cached: the snapshot directory is named after the commit
            from huggingface_hub import try_to_load_from_cache

            hit = try_to_load_from_cache(self.model_name, "config.json", revision=self.revision)
            if isinstance(hit, str):
                parts = Path(hit).parts
                if "snapshots" in parts:
                    return parts[parts.index("snapshots") + 1]
        except Exception:  # pragma: no cover - no huggingface_hub, or a local path
            pass
        try:  # not cached yet and online: ask the hub
            from huggingface_hub import HfApi

            if self.local_files_only:
                return None
            return str(HfApi().model_info(self.model_name, revision=self.revision).sha)
        except Exception:  # pragma: no cover - offline or a local path
            return None

    def config(self) -> dict:
        return {"model": self.model_name, "layer": self.layer, "pooling": self.pooling, "max_len": self.max_len,
                "long": self.long, "stride": self.stride, "dtype": self.dtype,
                "store_root": str(self.store_root), "local_files_only": self.local_files_only}

    # ---- model --------------------------------------------------------------------------------------
    def _device(self) -> str:
        import torch

        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer, T5EncoderModel

        kw = {"local_files_only": self.local_files_only}
        if self.revision:
            kw["revision"] = self.revision
        tok_kw = dict(kw)
        if self.family != "esm":
            tok_kw["do_lower_case"] = False
        self._tok = AutoTokenizer.from_pretrained(self.model_name, **tok_kw)
        cls = T5EncoderModel if self.family == "t5" else AutoModel
        if self.family != "t5":
            kw["add_pooling_layer"] = False  # the pooler is never used
        try:  # `dtype` replaced `torch_dtype` in transformers 4.56 / 5; fp32 explicitly (hub fp16 weights are upcast)
            model = cls.from_pretrained(self.model_name, dtype=torch.float32, **kw)
        except TypeError:
            model = cls.from_pretrained(self.model_name, torch_dtype=torch.float32, **kw)
        model = model.eval()
        dev = self._device()
        if dev.startswith("cuda") and self.dtype in ("float16", "bfloat16"):
            model = model.to(getattr(torch, self.dtype))
        self._model = model.to(dev)
        self._run_dev = dev

    def _text(self, residues: str) -> str:
        if self.family == "esm":
            return residues
        return " ".join(residues.translate(_NONSTANDARD))

    def _hidden(self, chunks: list[str]):
        """Hidden states [B, T, D] on the run device, in the model's compute dtype."""
        import torch

        enc = self._tok([self._text(c) for c in chunks], return_tensors="pt", padding=True, truncation=False,
                        add_special_tokens=True)
        enc = {k: v.to(self._run_dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            if self.layer in (-1, self.n_layers):
                return self._model(**enc).last_hidden_state
            return self._model(**enc, output_hidden_states=True).hidden_states[self.layer]

    def _forward(self, chunks: list[str]):
        """Hidden states [B, T, D] (float32, CPU) and the residue count of each chunk."""
        return self._hidden(chunks).float().cpu()

    def _forward_pooled(self, chunks: list[str]) -> np.ndarray:
        """Mean over the residue positions of each chunk, pooled on the run device: float32 [B, D].

        Only for ``pooling="mean"`` with one chunk per sequence (``long="truncate"``). The sum is
        accumulated in float32 even when the model runs in fp16, exactly as the CPU path does, and
        only [B, D] instead of [B, T, D] crosses the device boundary -- which is what keeps a GPU
        busy at dataset scale (the per-residue tensor of a 16k-token batch is 80 MB).
        """
        import torch

        h = self._hidden(chunks)
        n = torch.tensor([len(c) for c in chunks], device=h.device, dtype=torch.float32)
        pos = torch.arange(h.shape[1], device=h.device)[None, :]
        keep = (pos >= self.prefix) & (pos < self.prefix + n[:, None])
        tot = (h * keep[:, :, None].to(h.dtype)).sum(dim=1, dtype=torch.float32)
        return (tot / n[:, None]).cpu().numpy()

    # ---- extraction ---------------------------------------------------------------------------------
    def embed(self, sequences: list[str]):
        """Embed sequences directly (no store). Pooled: float32 [n, dim]; pooling='none': list of [len, dim]."""
        out: dict[int, np.ndarray] = {}
        for i, a in self._embed_iter(sequences):
            out[i] = a
        res = [out[i] for i in range(len(sequences))]
        return res if self.pooling == "none" else (np.stack(res) if res else np.zeros((0, self.dim), np.float32))

    def _embed_iter(self, sequences: list[str]):
        """Yield (index, embedding) as sequences complete (arbitrary order)."""
        seqs = [s.strip().upper() for s in sequences]
        if any(len(s) == 0 for s in seqs):
            raise ValueError("empty sequence")
        self._load()
        items = []  # (seq index, start, end)
        layouts = {}
        for i, s in enumerate(seqs):
            n = len(s)
            lay = window_layout(n, self.max_len, self.stride) if self.long == "window" else [(0, min(n, self.max_len))]
            layouts[i] = lay
            items += [(i, a, b) for a, b in lay]
        items.sort(key=lambda t: t[2] - t[1])
        # per-sequence accumulators
        cover = {}
        acc: dict[int, dict] = {}
        for i, lay in layouts.items():
            n = lay[-1][1] if self.long == "truncate" else len(seqs[i])
            c = np.zeros(n, dtype=np.float32)
            for a, b in lay:
                c[a:b] += 1
            cover[i] = c
            acc[i] = {"left": len(lay)}
        prog = None
        if self.progress:
            from tqdm import tqdm

            prog = tqdm(total=len(seqs), unit="seq")
        batch: list[tuple[int, int, int]] = []

        fast_mean = self.pooling == "mean" and self.long == "truncate"

        def run(batch):
            chunks = [seqs[i][a:b] for i, a, b in batch]
            if fast_mean:  # one chunk per sequence, cover == 1: pool on the device, see _forward_pooled
                pooled = self._forward_pooled(chunks)
                for k, (i, _a, _b) in enumerate(batch):
                    acc[i]["left"] -= 1
                    yield i, np.asarray(pooled[k], dtype=np.float32)
                    if prog:
                        prog.update(1)
                return
            h = self._forward(chunks)
            for k, (i, a, b) in enumerate(batch):
                n = b - a
                hs = h[k, self.prefix:self.prefix + n].numpy()
                st = acc[i]
                if self.pooling == "mean":
                    w = (1.0 / cover[i][a:b])[:, None]
                    st["v"] = st.get("v", 0) + (hs * w).sum(0, dtype=np.float64)
                elif self.pooling == "max":
                    m = hs.max(0)
                    st["v"] = m if "v" not in st else np.maximum(st["v"], m)
                elif self.pooling == "cls":
                    st["v"] = st.get("v", 0) + h[k, 0].numpy().astype(np.float64)
                else:
                    if "v" not in st:
                        st["v"] = np.zeros((len(cover[i]), self.dim), dtype=np.float32)
                    st["v"][a:b] += hs / cover[i][a:b][:, None]
                st["left"] -= 1
                if st["left"] == 0:
                    v = st.pop("v")
                    if self.pooling == "mean":
                        v = v / len(cover[i])
                    elif self.pooling == "cls":
                        v = v / len(layouts[i])
                    yield i, np.asarray(v, dtype=np.float32)
                    if prog:
                        prog.update(1)

        width = 0
        for it in items:
            w = max(width, it[2] - it[1] + 2)
            if batch and (len(batch) + 1) * w > self.token_budget or len(batch) >= self.max_batch:
                yield from run(batch)
                batch, w = [], it[2] - it[1] + 2
            batch.append(it)
            width = w
        if batch:
            yield from run(batch)
        if prog:
            prog.close()

    # ---- store --------------------------------------------------------------------------------------
    @property
    def store(self) -> EmbeddingStore:
        if self._store is None:
            self._store = EmbeddingStore(self.store_root, self.id, dim=self.dim, dtype=self.dtype,
                                         config=self.config())
        return self._store

    def compute(self, proteins) -> EmbeddingView:
        seqs = dict(zip(proteins.ids.tolist(), proteins.view("sequence")))
        id_to_key = {pid: seq_key(s) for pid, s in seqs.items()}
        key_to_seq = {k: seqs[p] for p, k in id_to_key.items()}
        st = self.store
        need = st.missing_residue(key_to_seq) if self.pooling == "none" else st.missing(key_to_seq)
        for lo in range(0, len(need), self.flush_every):
            part = need[lo:lo + self.flush_every]
            res = {}
            for i, a in self._embed_iter([key_to_seq[k] for k in part]):
                res[i] = a
            ordered = [res[i] for i in range(len(part))]
            if self.pooling == "none":
                st.put_residue(part, ordered)
            else:
                st.put(part, np.stack(ordered))
        return PLMView(self, id_to_key)


class PLMView(EmbeddingView):
    def __init__(self, feat: PLMEmbedding, id_to_key: dict[str, str]):
        super().__init__(feat.store, id_to_key)
        self.pooling = feat.pooling

    def get(self, ids):
        keys = [self.id_to_key[i] for i in ids]
        return self.store.get_residue(keys) if self.pooling == "none" else self.store.get(keys)
