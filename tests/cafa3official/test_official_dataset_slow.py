"""Slow: the `cafa3_official` builder on the real files (needs $PROTFUNC_DATA with the cafa3_official and
cafa3_deepgoplus downloads).  Expected numbers come from the files' own READMEs or from the DeepGOPlus copy of
the same benchmark, not from our output."""

from __future__ import annotations

import os

import pytest
from deepgolab._release import file_sha256
from deepgolab.datasets import SNAPSHOT_DIR, build_dataset
from deepgolab.snapshot import Snapshot

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def ds():
    s = Snapshot.load(SNAPSHOT_DIR / "cafa3_official.yaml")
    need = ["cafa3_supplement", "cafa3_training_data", "go_cafa3"]
    if not os.environ.get("PROTFUNC_DATA") or not all(s.archive_path(n).exists() for n in need):
        pytest.skip(
            "data not downloaded (set PROTFUNC_DATA; Snapshot.fetch of snapshots/cafa3_official.yaml)"
        )
    return build_dataset("cafa3_official", s)


def test_training_set_is_the_66841_proteins_of_the_cafa3_release(ds):
    # CAFA3_training_data/00README.txt + DeepGOPlus Table 1 / train_data.pkl: 66,841 proteins
    assert ds.meta["training_set"]["proteins"] == 66841
    assert ds.meta["direct_label_resolution_train"] == {
        "unknown": 0,
        "obsolete": 0,
        "alt_resolved": 0,
        "aspect_letter_mismatch": 0,
        "not_in_fasta": 0,
    }


def test_mfo_benchmark_size_matches_the_benchmark_readme(ds):
    # benchmark20171115/00README.txt: 965 proteins (46.7 %) were removed from MFO because protein binding
    # was their only MFO annotation.  965 / 0.467 = 2066.4 proteins before the removal -> 1101 (+-1 by
    # rounding of 46.7 %).
    before = 965 / 0.467
    assert abs(ds.meta["benchmark"]["proteins_per_aspect"]["mf"] - (round(before) - 965)) <= 1


def test_nk_lk_lists_partition_typex(ds):
    sizes = ds.meta["benchmark"]["list_sizes_all"]
    for a in ("mf", "bp", "cc"):
        assert sizes[a]["nk"] + sizes[a]["lk"] == sizes[a]["nklk"]
        nk, lk = (set(ds.meta["benchmark_lists"][a][t]["all"]) for t in ("nk", "lk"))
        assert not nk & lk


def test_benchmark_ground_truth_is_identical_to_the_deepgoplus_copy(ds):
    """The DeepGOPlus archive carries a copy of benchmark20171115/groundtruth: byte-identical leaf-only
    files."""
    dg = Snapshot.load(SNAPSHOT_DIR / "cafa3_deepgoplus.yaml")
    if not dg.archive_path("data_cafa").exists():
        pytest.skip("DeepGOPlus archive not downloaded")
    dg.fetch(["data_cafa"])
    import io
    import tarfile
    from hashlib import sha256

    from deepgolab.datasets.cafa3_official import official_paths

    P = official_paths(Snapshot.load(SNAPSHOT_DIR / "cafa3_official.yaml"))
    with tarfile.open(P["benchmark_tar"]) as tf:
        for a in ("MFO", "BPO", "CCO"):
            ours = sha256(
                tf.extractfile(f"benchmark20171115/groundtruth/leafonly_{a}.txt").read()
            ).hexdigest()
            theirs = file_sha256(
                dg.path("data_cafa") / "benchmark20171115" / "groundtruth" / f"leafonly_{a}.txt"
            )
            assert ours == theirs, a
    assert io.BytesIO  # keep import
    # their test set (3,328 targets) is exactly the union of the proteins of our ground truth ...
    targets = dg.path("data_cafa") / "benchmark20171115" / "groundtruth" / "targets.txt"
    test_ids = set(targets.read_text().split())
    from deepgolab.datasets.cafa3_official import read_tar_members

    raw = read_tar_members(P["benchmark_tar"])
    gt = {
        line.split()[0]
        for a in ("MFO", "BPO", "CCO")
        for line in raw[f"benchmark20171115/groundtruth/leafonly_{a}.txt"].decode().splitlines()
        if line.strip()
    }
    assert test_ids == gt and len(test_ids) == 3328
    # ... while the official LISTS differ from the ground truth by one id: T2089630000462 is in
    # bpo_all_type1.txt without ground truth, and T2089630003090 has ground truth but is in no list
    in_lists = {p for a in ("mf", "bp", "cc") for p in ds.meta["benchmark_lists"][a]["nklk"]["all"]}
    assert in_lists - gt == {"T2089630000462"} and gt - in_lists == {"T2089630003090"}
