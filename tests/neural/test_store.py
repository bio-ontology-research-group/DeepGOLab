import multiprocessing as mp
import time

import numpy as np
import pytest
from deepgolab.features import EmbeddingStore, encoder_id, seq_key


def val(key: str, dim: int = 8) -> np.ndarray:
    """Deterministic row for a key (so readers can verify what they read)."""
    base = int(key[:6], 16) % 997
    return (base + np.arange(dim)).astype(np.float32)


def test_seq_key_is_sha1_of_uppercased_sequence():
    # reference value from the command line: printf MKV | sha1sum
    assert seq_key("MKV") == "df2edc09e8bfa7eb164dfa3bfc93bf039fc5bb91"
    assert seq_key("mkv ") == seq_key("MKV")


def test_encoder_id_contains_all_parameters():
    i = encoder_id("facebook/esm2_t6_8M_UR50D", -1, "mean", 1022, "float16")
    assert i == "esm2_t6_8M_UR50D.L-1.mean.len1022.float16"
    assert encoder_id("facebook/esm2_t6_8M_UR50D", 3, "cls", 512, "float32", "window").endswith("L3.cls.len512.float32.window")


def test_roundtrip_dedup_and_order(tmp_path):
    s = EmbeddingStore(tmp_path, "enc", dim=8, dtype="float16")
    keys = [seq_key(x) for x in ("AAA", "CCC", "GGG")]
    arr = np.stack([val(k) for k in keys])
    assert s.put(keys, arr) == 3
    assert s.put(keys[:2] + [seq_key("TTT")], np.stack([val(k) for k in keys[:2] + [seq_key("TTT")]])) == 1  # dedup
    assert s.put([keys[0], keys[0]], np.stack([val(keys[0])] * 2) + 1000) == 0  # present: first write wins
    got = s.get([keys[2], keys[0]])
    np.testing.assert_array_equal(got, np.stack([val(keys[2]), val(keys[0])]))
    assert s.missing(keys + ["x", "x", "y"]) == ["x", "y"]
    assert len(s) == 4
    # duplicate keys inside one batch share one row
    s2 = EmbeddingStore(tmp_path, "enc2", dim=8, dtype="float32")
    k = seq_key("AAA")
    assert s2.put([k, k, seq_key("CC")], np.stack([val(k), val(k) + 5, val(seq_key("CC"))])) == 2
    np.testing.assert_array_equal(s2.get([k]), val(k)[None])


def test_pooled_file_is_a_valid_npy_and_reopen_resumes(tmp_path):
    s = EmbeddingStore(tmp_path, "enc", dim=8, dtype="float16")
    keys = [seq_key(str(i)) for i in range(5)]
    s.put(keys[:3], np.stack([val(k) for k in keys[:3]]))
    s.put(keys[3:], np.stack([val(k) for k in keys[3:]]))
    m = np.load(tmp_path / "enc" / "pooled.npy")
    assert m.shape == (5, 8) and m.dtype == np.float16
    np.testing.assert_array_equal(m, np.stack([val(k) for k in keys]).astype(np.float16))
    # reopen (new process state): resumable, only the missing keys are reported
    r = EmbeddingStore(tmp_path, "enc")
    assert r.missing(keys + [seq_key("new")]) == [seq_key("new")]
    with pytest.raises(ValueError):
        EmbeddingStore(tmp_path, "enc", dim=9)
    with pytest.raises(KeyError):
        r.get([seq_key("new")])


def test_crashed_put_leaves_no_trace(tmp_path):
    s = EmbeddingStore(tmp_path, "enc", dim=8, dtype="float32")
    k = [seq_key("a"), seq_key("b")]
    s.put(k[:1], val(k[0])[None])
    with open(tmp_path / "enc" / "pooled.npy", "ab") as f:  # rows written, index part never renamed in
        f.write(np.full((3, 8), 7, np.float32).tobytes())
    s2 = EmbeddingStore(tmp_path, "enc")
    assert len(s2) == 1
    s2.put(k[1:], val(k[1])[None])
    np.testing.assert_array_equal(np.load(tmp_path / "enc" / "pooled.npy"), np.stack([val(x) for x in k]))


def test_residue_shards_and_offsets(tmp_path):
    s = EmbeddingStore(tmp_path, "res", dim=4, dtype="float32")
    a, b, c = (np.arange(n * 4, dtype=np.float32).reshape(n, 4) + 100 * n for n in (3, 1, 5))
    k = [seq_key(x) for x in ("A", "B", "C")]
    assert s.put_residue(k[:2], [a, b]) == 2
    assert s.put_residue(k[1:], [b + 1, c]) == 1  # B already present
    out = s.get_residue([k[2], k[0], k[1]])
    np.testing.assert_array_equal(out[0], c)
    np.testing.assert_array_equal(out[1], a)
    np.testing.assert_array_equal(out[2], b)
    assert s.missing_residue(k + ["z"]) == ["z"]


def _reader(root, n_total, stop_file, q):
    s = EmbeddingStore(root, "enc")
    seen_sizes, bad = set(), 0
    while True:
        done = stop_file.exists()
        keys = s.keys()
        seen_sizes.add(len(keys))
        if keys:
            got = s.get(keys)
            exp = np.stack([val(k) for k in keys])
            bad += int((got != exp).any())
        if done:
            break
    q.put((len(keys), bad, len(seen_sizes)))


def test_two_reader_processes_while_writing(tmp_path):
    n_batches, per = 30, 20
    EmbeddingStore(tmp_path, "enc", dim=8, dtype="float32")
    stop = tmp_path / "STOP"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    readers = [ctx.Process(target=_reader, args=(tmp_path, n_batches * per, stop, q)) for _ in range(2)]
    for r in readers:
        r.start()
    w = EmbeddingStore(tmp_path, "enc")
    for b in range(n_batches):
        keys = [seq_key(f"{b}-{i}") for i in range(per)]
        w.put(keys, np.stack([val(k) for k in keys]))
        time.sleep(0.01)
    stop.write_text("x")
    res = [q.get(timeout=60) for _ in readers]
    for r in readers:
        r.join(timeout=30)
    for n, bad, sizes in res:
        assert n == n_batches * per  # saw everything after the writer finished
        assert bad == 0  # never saw a torn or wrong row
        assert sizes >= 2  # and really observed the store while it grew
