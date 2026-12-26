"""Fixtures for the embedding work package: a tiny local ESM checkpoint and the mini dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS / "integration"))

import mini_dataset  # noqa: E402,F401  (registers the `mini_go` dataset builder)

sys.modules["embed_conftest"] = sys.modules[__name__]


@pytest.fixture(scope="session")
def tiny_esm(tmp_path_factory):
    """A randomly initialised 32-dimensional ESM-2 with the real ESM-2 vocabulary, as a local directory.

    Same construction as ``tests/neural/conftest.py`` (duplicated on purpose: pytest imports every
    ``conftest.py`` under the name ``conftest``, so a fixture cannot be shared across areas).
    """
    import torch
    from transformers import EsmConfig, EsmModel, EsmTokenizer

    d = tmp_path_factory.mktemp("tiny_esm_embed")
    torch.manual_seed(0)
    cfg = EsmConfig(vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                    intermediate_size=64, pad_token_id=1, mask_token_id=32, max_position_embeddings=1026,
                    position_embedding_type="rotary")
    EsmModel(cfg, add_pooling_layer=False).save_pretrained(d)
    EsmTokenizer(str(TESTS / "fixtures" / "neural" / "esm_vocab.txt")).save_pretrained(d)
    return str(d)
