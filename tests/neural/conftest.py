from pathlib import Path

import pytest

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "neural"


@pytest.fixture(scope="session")
def tiny_esm(tmp_path_factory):
    """A small randomly initialised ESM model + the real ESM-2 vocabulary, saved as a local directory."""
    import torch
    from transformers import EsmConfig, EsmModel, EsmTokenizer

    d = tmp_path_factory.mktemp("tiny_esm")
    torch.manual_seed(0)
    cfg = EsmConfig(vocab_size=33, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64,
                    pad_token_id=1, mask_token_id=32, max_position_embeddings=1026, position_embedding_type="rotary")
    EsmModel(cfg, add_pooling_layer=False).save_pretrained(d)
    EsmTokenizer(str(FIX / "esm_vocab.txt")).save_pretrained(d)
    return str(d)
