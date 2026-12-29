import numpy as np
import pytest
from deepgolab.features import OneHot, PLMEmbedding
from deepgolab.features.plm import window_layout
from deepgolab.types import ProteinSet


def ps(seqs):
    ids = [f"P{i}" for i in range(len(seqs))]
    return ProteinSet(ids, {"sequence": dict(zip(ids, seqs))})


def test_onehot_deepgoplus_2019_convention():
    # aminoacids.py @ dddf4dd: alphabet ARNDCQEGHILKMFPSTWYV -> channels 1..20, channel 0 = padding/unknown,
    # shape [21, 2000] here (the repo stores [2000, 21]; we are channels-first).
    f = OneHot("deepgoplus")
    x = f.encode(["ACXw"])  # A=1, C=5 (index 4 + 1), X unknown -> 0, w (lower case) = W = 18
    assert x.shape == (1, 21, 2000) and f.output_shape == (21, 2000)
    assert x[0, 1, 0] == 1 and x[0, 5, 1] == 1 and x[0, 0, 2] == 1 and x[0, 18, 3] == 1
    assert x[0, :, :4].sum() == 4 and x[0, 0, 4:].sum() == 2000 - 4  # padding in channel 0
    assert (x.sum(1) == 1).all()  # exactly one channel set per position


def test_onehot_deepgo2_convention_and_truncation():
    # deepgo2 aminoacids.py: 21 letters incl. X (channel 21), 22 channels, MAXLEN 1000, unknown -> X
    f = OneHot("deepgo2")
    x = f.encode(["AU" + "R" * 1100])
    assert x.shape == (1, 22, 1000)
    assert x[0, 1, 0] == 1 and x[0, 21, 1] == 1  # U is not in the alphabet -> X channel
    assert x[0, 2, 2:].sum() == 998 and x[0, 0].sum() == 0  # truncated to 1000, no padding
    assert (x.sum(1) == 1).all()


def test_onehot_view_via_proteinset():
    f = OneHot("deepgoplus", max_len=10)
    p = ps(["AAA", "RRRRR"])
    p.views[f.view_name] = f.compute(p)
    x = p.view(f.view_name)
    assert x.shape == (2, 21, 10) and x[1, 2, :5].sum() == 5


def test_window_layout():
    assert window_layout(5, 8, 4) == [(0, 5)]
    assert window_layout(20, 8, 4) == [(0, 8), (4, 12), (8, 16), (12, 20)]
    assert window_layout(21, 8, 4) == [(0, 8), (4, 12), (8, 16), (12, 20), (13, 21)]


SEQS = ["MKVLAAGIVGLLLA", "ACDEFGHIKLMNPQRSTVWY", "MKT", "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG", "MKVLAAGIVG"]


def direct(model_dir, seqs, layer=-1, pooling="mean", windows=None):
    """Reference: one forward pass per sequence (batch of 1, no padding) with plain transformers calls."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    out = []
    for s in seqs:
        enc = tok(s, return_tensors="pt")
        with torch.no_grad():
            hs = m(**enc, output_hidden_states=True).hidden_states[layer][0]
        n = len(s)
        res = hs[1:1 + n]  # drop <cls> and <eos>
        out.append({"mean": res.mean(0), "max": res.max(0).values, "cls": hs[0], "none": res}[pooling].numpy())
    return out


@pytest.mark.parametrize("pooling", ["mean", "cls", "max"])
@pytest.mark.parametrize("layer", [-1, 2, 0])
def test_plm_pooling_layers_match_direct_forward(tiny_esm, tmp_path, pooling, layer):
    f = PLMEmbedding(tiny_esm, layer=layer, pooling=pooling, max_len=100, dtype="float32", device="cpu",
                     token_budget=40, store_root=tmp_path, local_files_only=True)
    got = f.embed(SEQS)  # token_budget=40 forces padded multi-sequence batches
    ref = np.stack(direct(tiny_esm, SEQS, layer, pooling))
    np.testing.assert_allclose(got, ref, atol=2e-5)


def test_plm_per_residue(tiny_esm, tmp_path):
    f = PLMEmbedding(tiny_esm, pooling="none", max_len=100, dtype="float32", device="cpu",
                     store_root=tmp_path, local_files_only=True)
    got = f.embed(SEQS)
    for g, r in zip(got, direct(tiny_esm, SEQS, -1, "none")):
        np.testing.assert_allclose(g, r, atol=2e-5)


def test_plm_truncate_uses_first_max_len_residues(tiny_esm, tmp_path):
    f = PLMEmbedding(tiny_esm, pooling="mean", max_len=6, dtype="float32", device="cpu", store_root=tmp_path,
                     local_files_only=True)
    got = f.embed(["MKVLAAGIVGLLLA"])
    np.testing.assert_allclose(got, np.stack(direct(tiny_esm, ["MKVLAA"])), atol=2e-5)


def test_plm_sliding_windows_average_overlapping_residues(tiny_esm, tmp_path):
    seq = "MKVLAAGIVGLLLAQWERT"  # 19 residues, windows of 8 step 4 -> (0,8) (4,12) (8,16) (11,19)
    f = PLMEmbedding(tiny_esm, pooling="mean", max_len=8, long="window", stride=4, dtype="float32",
                     device="cpu", store_root=tmp_path, local_files_only=True)
    lay = window_layout(len(seq), 8, 4)
    assert lay == [(0, 8), (4, 12), (8, 16), (11, 19)]
    acc = np.zeros((len(seq), 32))
    cnt = np.zeros(len(seq))
    for a, b in lay:
        acc[a:b] += direct(tiny_esm, [seq[a:b]], -1, "none")[0]
        cnt[a:b] += 1
    ref = (acc / cnt[:, None]).mean(0)
    np.testing.assert_allclose(f.embed([seq])[0], ref, atol=2e-5)
    c = PLMEmbedding(tiny_esm, pooling="cls", max_len=8, long="window", stride=4, dtype="float32", device="cpu",
                     store_root=tmp_path, local_files_only=True)
    refc = np.mean([direct(tiny_esm, [seq[a:b]], -1, "cls")[0] for a, b in lay], axis=0)
    np.testing.assert_allclose(c.embed([seq])[0], refc, atol=2e-5)


def test_plm_compute_writes_store_dedups_and_resumes(tiny_esm, tmp_path, monkeypatch):
    f = PLMEmbedding(tiny_esm, max_len=100, dtype="float32", device="cpu", store_root=tmp_path, local_files_only=True)
    seqs = ["MKVLAAG", "ACDEFG", "MKVLAAG"]  # P0 and P2 identical
    p = ps(seqs)
    v = f.compute(p)
    assert len(f.store) == 2  # identical sequences share one row
    x = v.get(["P2", "P1", "P0"])
    np.testing.assert_allclose(x[0], x[2])
    np.testing.assert_allclose(x[:2], f.embed(["MKVLAAG", "ACDEFG"])[[0, 1]], atol=1e-6)
    # a second featurizer on the same store computes nothing
    g = PLMEmbedding(tiny_esm, max_len=100, dtype="float32", device="cpu", store_root=tmp_path, local_files_only=True)
    monkeypatch.setattr(PLMEmbedding, "_embed_iter", lambda *a, **k: pytest.fail("recomputed"))
    np.testing.assert_allclose(g.compute(p).get(["P0"]), x[2:], atol=1e-7)


@pytest.mark.slow
def test_esm2_t6_mean_pooling_matches_transformers_forward(tmp_path):
    """facebook/esm2_t6_8M_UR50D from the hub (needs network on first run), 5 sequences, float32 store."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    seqs = ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHV",
            "MAAAAAAAAAGGGG", "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPRGRRQPIPKARRPEGRTWAQPGYPWPLYGNEGCGWAGWLLSPRGSRPSWGPTDPRRRSRNLGKVIDTLTCGFADLMGYIPLVGAPLGGVARALAHGVRVLEDGVNYATGNLPGCSFSIFLLALLSCLTVPASA",
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"]
    f = PLMEmbedding("esm2_t6_8M_UR50D", pooling="mean", max_len=1022, dtype="float32", device="cpu", store_root=tmp_path)
    got = f.compute(ps(seqs)).get([f"P{i}" for i in range(5)])
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    m = AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D").eval()
    ref = []
    for s in seqs:
        enc = tok(s, return_tensors="pt")
        with torch.no_grad():
            h = m(**enc).last_hidden_state[0]
        ref.append(h[1:-1].mean(0).numpy())  # <cls> first, <eos> last
    np.testing.assert_allclose(got, np.stack(ref), atol=1e-5)
    assert got.shape == (5, 320)
