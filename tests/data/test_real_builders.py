"""Slow: the real builders on the real files (needs the downloads in $PROTFUNC_DATA, ~10 GB, or network).
Expected numbers are the ones STATED IN THE PAPERS (quoted in docs/datasets.md), not our own output."""
import os

import pytest
from deepgolab.datasets import SNAPSHOT_DIR, build_dataset
from deepgolab.snapshot import Snapshot

pytestmark = pytest.mark.slow


def _snapshot(name):
    s = Snapshot.load(SNAPSHOT_DIR / f"{name}.yaml")
    if not os.environ.get("PROTFUNC_DATA") or not all(r.sha256 and s.archive_path(r.name).exists() for r in s.spec.resources):
        pytest.skip("data not downloaded (set PROTFUNC_DATA and run: python -m deepgolab.datasets build <name> --out ...)")
    return s


def test_cafa3_counts_match_deepgoplus_table1():
    ds = build_dataset("cafa3_deepgoplus", _snapshot("cafa3_deepgoplus"))
    # Table 1, DeepGOPlus paper: training size / testing size / number of classes
    paper = {"mf": (36110, 1137, 677), "bp": (53500, 2392, 3992), "cc": (50596, 1265, 551)}
    for a, (train, test, classes) in paper.items():
        c = ds.fold_counts("time_cafa3", a)
        assert c["train"] + c["valid"] == train and c["test"] == test, a
        assert len(ds.term_space[a]) == classes, a
    assert len(ds.splits["time_cafa3"].ids("train")) + len(ds.splits["time_cafa3"].ids("valid")) == 66841
    assert len(ds.splits["time_cafa3"].ids("test")) == 3328
    assert ds.meta["source"]["resource"]["as_of"] == "2017-11-15"


def test_deepgozero_counts_match_table1():
    ds = build_dataset("deepgozero_swissprot", _snapshot("deepgozero_swissprot"))
    # Table 1, DeepGOZero paper: terms, proteins, groups, train, valid, test
    paper = {"mf": (6868, 43279, 22445, 34716, 3851, 4712), "bp": (21381, 58729, 29311, 47733, 5552, 5444),
             "cc": (2832, 59257, 30006, 48318, 4970, 5969)}
    for a, (terms, prots, groups, tr, va, te) in paper.items():
        assert len(ds.term_space[a]) == terms
        assert ds.fold_counts(f"identity50_{a}", a) == {"train": tr, "valid": va, "test": te}
        assert len(ds.labels[a].proteins) == prots
        assert ds.meta["groups"][a] == {"n_groups": groups, "groups_spanning_folds": 0}


def test_deepgo_se_counts_match_table6_except_the_two_wrong_cells():
    ds = build_dataset("deepgo_se", _snapshot("deepgo_se"))
    # Table 6, DeepGO-SE paper: terms, proteins, train, valid, test. The paper's MFO split cells (52,072 / 2,964 /
    # 4,221) and CCO split cells (48,318 / 4,970 / 5,969) are wrong: they are the CCO split of this data and the CCO
    # split of DeepGOZero, and do not add up to the stated protein counts (docs/datasets.md); the values below for
    # those two rows are the ones in the data, which add up to the paper's protein counts.
    paper = {"mf": (6851, 43279, 38533, 1901, 2845), "bp": (21356, 58729, 52584, 2870, 3275),
             "cc": (2829, 59257, 52072, 2964, 4221)}
    for a, (terms, prots, tr, va, te) in paper.items():
        assert len(ds.term_space[a]) == terms
        assert len(ds.labels[a].proteins) == prots == tr + va + te
        assert ds.fold_counts(f"nohit_{a}", a) == {"train": tr, "valid": va, "test": te}
    assert len(ds.proteins.ids) == 77638  # the paper's text says 77,647 (nine proteins have no propagated label)
    v = ds.proteins.views["embedding:esm2_t36_3B"]
    assert v.get(ds.proteins.ids[:5].tolist()).shape == (5, 2560)
    assert ds.meta["embedding"]["same_sequence_other_aspect_compared"]["rows_different"] == 0
