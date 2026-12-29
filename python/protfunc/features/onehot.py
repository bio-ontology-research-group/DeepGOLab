"""One-hot featurizer with the conventions of DeepGOPlus.

Sources (all quoted in docs/neural.md):

* paper (Kulmanov & Hoehndorf 2020): "one-hot encoded representation of size 21 x 2000 ... sequences with
  a length less than 2,000 are padded with zeros and longer sequences are split into smaller chunks".
* ``aminoacids.py`` at deepgoplus commit dddf4dd (2019-03-06), alphabet ``ARNDCQEGHILKMFPSTWYV``,
  ``AAINDEX[a] = i + 1``, ``MAXLEN = 2000``, ``to_onehot`` returns [MAXLEN, 21]: channel 0 is set for
  every padded position and for every letter outside the alphabet (U O B Z J X *); longer sequences are
  truncated to the first MAXLEN residues.
* ``aminoacids.py`` at deepgoplus master / deepgo2 (commit 8e8dcb1 / 58bb521): the alphabet gets an
  extra letter ``X`` (channel 21), ``MAXLEN = 1000``, ``to_onehot`` returns [22, MAXLEN], unknown letters
  go to channel 21, padding to channel 0.

Presets: ``deepgoplus`` (21 x 2000, first source), ``deepgo2`` (22 x 1000, last source). Output layout
is channels-first [C, L] (what ``torch.nn.Conv1d`` expects).
"""
from __future__ import annotations

import numpy as np

from ..registry import register
from .store import Featurizer

AA20 = "ARNDCQEGHILKMFPSTWYV"
PRESETS = {
    "deepgoplus": {"alphabet": AA20, "max_len": 2000, "unknown": "pad"},
    "deepgo2": {"alphabet": AA20 + "X", "max_len": 1000, "unknown": "last"},
}


class OneHotView:
    """Lazy view: encodes the requested sequences on the fly (cheaper than reading 168 kB per protein)."""

    def __init__(self, feat: OneHot, sequences: dict[str, str]):
        self.feat, self.sequences = feat, sequences
        self.shape = feat.output_shape

    def get(self, ids) -> np.ndarray:
        return self.feat.encode([self.sequences[i] for i in ids])


@register("featurizer", "onehot")
class OneHot(Featurizer):
    """One-hot encoding. ``alphabet``/``max_len`` default to the ``deepgoplus`` preset."""

    def __init__(self, preset: str | None = "deepgoplus", alphabet: str | None = None, max_len: int | None = None,
                 unknown: str | None = None, dtype: str = "float32"):
        base = dict(PRESETS[preset]) if preset else {"alphabet": AA20, "max_len": 2000, "unknown": "pad"}
        self.preset = preset
        self.alphabet = alphabet or base["alphabet"]
        self.max_len = max_len or base["max_len"]
        self.unknown = unknown or base["unknown"]  # "pad": channel 0 (2019 code) | "last": channel C-1
        if self.unknown == "last" and "X" not in self.alphabet:
            raise ValueError("unknown='last' needs an 'X' in the alphabet")
        self.dtype = np.dtype(dtype)
        self.n_channels = len(self.alphabet) + 1
        self.output_shape = (self.n_channels, self.max_len)
        self.id = f"onehot.{self.n_channels}x{self.max_len}.{self.unknown}"
        lut = np.zeros(256, dtype=np.int64)  # letter -> channel; 0 = padding / unknown
        if self.unknown == "last":
            lut[:] = self.n_channels - 1
        for i, a in enumerate(self.alphabet):
            lut[ord(a)] = i + 1
            lut[ord(a.lower())] = i + 1
        self._lut = lut

    def config(self) -> dict:
        return {"preset": None, "alphabet": self.alphabet, "max_len": self.max_len, "unknown": self.unknown,
                "dtype": str(self.dtype)}

    def encode(self, sequences) -> np.ndarray:
        """[B, C, L]; positions after the sequence end have channel 0 set; longer sequences are truncated."""
        out = np.zeros((len(sequences), self.n_channels, self.max_len), dtype=self.dtype)
        for b, s in enumerate(sequences):
            codes = np.frombuffer(s[: self.max_len].encode("latin1", "replace"), dtype=np.uint8)
            n = len(codes)
            out[b, self._lut[codes], np.arange(n)] = 1
            out[b, 0, n:] = 1
        return out

    def compute(self, proteins) -> OneHotView:
        seqs = proteins.view("sequence")
        return OneHotView(self, dict(zip(proteins.ids.tolist(), seqs)))


@register("featurizer", "proteinfer")
class ProteInferResidues(Featurizer):
    """Twenty residue channels and one validity mask. Gaps count towards length."""

    alphabet = "ACDEFGHIKLMNPQRSTVWY"

    def __init__(self, max_len=2048):
        self.max_len = int(max_len)
        if self.max_len <= 0:
            raise ValueError("max_len must be positive")
        self.id = f"proteinfer.{max_len}"
        self.output_shape = (21, self.max_len)
        codes = dict(zip(self.alphabet, np.eye(20, dtype="f4"), strict=True))
        codes["U"] = codes["C"]
        codes["X"] = codes["O"] = np.full(20, .05, dtype="f4")
        codes["B"] = (codes["D"] + codes["N"]) / 2
        codes["Z"] = (codes["E"] + codes["Q"]) / 2
        codes["."] = np.zeros(20, dtype="f4")
        self.codes = codes

    def config(self):
        return {"max_len": self.max_len}

    def encode(self, sequences):
        out = np.zeros((len(sequences), *self.output_shape), dtype="f4")
        for i, sequence in enumerate(sequences):
            if not 0 < len(sequence) <= self.max_len:
                raise ValueError("Empty or overlength sequence. Increase max_len instead of truncating.")
            try:
                out[i, :-1, :len(sequence)] = np.stack([self.codes[c] for c in sequence.upper()], axis=1)
            except KeyError as exc:
                raise ValueError(f"Unsupported residue {exc}") from exc
            out[i, -1, :len(sequence)] = 1
        return out

    def compute(self, proteins):
        return OneHotView(self, dict(zip(proteins.ids.tolist(), proteins.view("sequence"), strict=True)))
