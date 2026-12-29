"""The ProtT5 code path of `PLMEmbedding`, which no test had ever executed.

`reports/neural.md` says: "ProtT5 and ProtBERT: code paths written (spacing, UZOB -> X, no `<cls>`
for T5) but never run against their checkpoints."  Before spending GPU time on
`Rostlab/prot_t5_xl_half_uniref50-enc` (11 GB), this builds a *tiny randomly initialised* T5
encoder with the real ProtT5 tokenizer and checks the four things the family branch decides:

* the config's `model_type` is `t5`, the dimension comes from `d_model`, `prefix == 0`
  (T5 puts no token in front of the residues, only `</s>` behind them);
* the input is space-separated and U/Z/O/B are replaced by X (`_text`);
* mean pooling averages exactly the residue positions -- the same result as a direct
  `T5EncoderModel` forward pass whose `</s>` column is dropped;
* `pooling="cls"` is refused.

The tokenizer is downloaded from the hub (a 240 kB sentencepiece model), so the test is marked
`slow` like the other hub tests.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

PROT_T5 = "Rostlab/prot_t5_xl_half_uniref50-enc"
SEQS = ["MKVLAAGIVGL", "MSSTUZOBRK", "ACDEFGHIKLMNPQRSTVWY"]


@pytest.fixture(scope="module")
def tiny_t5(tmp_path_factory):
    """A 3-layer random T5 encoder with the real ProtT5 tokenizer, as a local directory."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, T5Config, T5EncoderModel

    src = snapshot_download(PROT_T5, allow_patterns=["tokenizer_config.json", "spiece.model",
                                                     "special_tokens_map.json", "tokenizer.json"])
    d = tmp_path_factory.mktemp("tiny_t5")
    tok = AutoTokenizer.from_pretrained(src, do_lower_case=False)
    tok.save_pretrained(d)
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=tok.vocab_size, d_model=24, d_ff=48, d_kv=8, num_layers=3,
                   num_heads=3, is_encoder_decoder=False, feed_forward_proj="gated-gelu")
    T5EncoderModel(cfg).save_pretrained(d)
    shutil.copy(Path(src) / "spiece.model", Path(d) / "spiece.model")
    return str(d)


def test_t5_family_is_detected_and_has_no_leading_special_token(tiny_t5):
    from deepgolab.features import PLMEmbedding

    f = PLMEmbedding(tiny_t5, pooling="mean", dtype="float32", local_files_only=True)
    assert (f.family, f.prefix, f.dim) == ("t5", 0, 24)
    with pytest.raises(ValueError, match="no <cls>"):
        PLMEmbedding(tiny_t5, pooling="cls", local_files_only=True)


def test_sequences_are_spaced_and_nonstandard_residues_become_x(tiny_t5):
    from deepgolab.features import PLMEmbedding

    f = PLMEmbedding(tiny_t5, pooling="mean", dtype="float32", local_files_only=True)
    assert f._text("MSSTUZOBRK") == "M S S T X X X X R K"


def test_mean_pooling_equals_a_direct_forward_pass_without_the_eos_column(tiny_t5, tmp_path):
    import torch
    from deepgolab.features import PLMEmbedding
    from transformers import AutoTokenizer, T5EncoderModel

    f = PLMEmbedding(tiny_t5, pooling="mean", dtype="float32", local_files_only=True,
                     store_root=tmp_path)
    got = f.embed(SEQS)

    tok = AutoTokenizer.from_pretrained(tiny_t5, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(tiny_t5).eval()
    want = []
    for s in SEQS:
        text = " ".join(s.replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X"))
        enc = tok(text, return_tensors="pt")
        with torch.inference_mode():
            h = model(**enc).last_hidden_state[0]
        assert h.shape[0] == len(s) + 1          # residues + </s>, nothing in front
        want.append(h[: len(s)].mean(0).numpy())
    np.testing.assert_allclose(got, np.stack(want), atol=2e-5)


def test_model_revision_is_found_offline_from_the_cache(monkeypatch):
    """`model_revision()` must work in a Slurm job with HF_HUB_OFFLINE=1 (it did not before)."""
    from huggingface_hub import snapshot_download
    from deepgolab.features import PLMEmbedding

    snapshot_download(PROT_T5, allow_patterns=["config.json"])   # make sure it is cached
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    rev = PLMEmbedding(PROT_T5, local_files_only=True).model_revision()
    assert rev is not None and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
