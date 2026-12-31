"""Test the similarity transfer and no-hit fallback separately from neural training."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml


def test_tale_score_including_no_hit(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    import score_tale

    cfg = yaml.safe_load((root / "recipes/tale/ours.yaml").read_text())
    (tmp_path / "mf.json").write_text("{}")
    (tmp_path / "mf-hits.tsv").write_text("0 0 1\n0 1 3\n")
    np.savez(tmp_path / "mf.npz", labels=[[0, 2], [0, 1]])
    np.savez(tmp_path / "mf-truth.npz", ids=["p", "q"], terms=["x", "y"], labels=[[0], [1]])
    for member in [1, 2, 3]:
        d = tmp_path / f"mf-{member}"
        d.mkdir()
        run = dict(recipe=cfg, data={}, aspect="mf", member=member, seed=cfg["seed"] + member - 1)
        (d / "run.json").write_text(json.dumps(run))
        np.save(d / "test.npy", np.array([[0.1 * member, 0.6], [0.2, 0.8]], dtype=np.float32))
    seen = []

    def capture(pred, truth):
        seen.append(pred.matrix.toarray())
        return {"all": 0.0}

    monkeypatch.setattr(score_tale, "resolve", lambda kind, name: capture)
    score_tale.score(tmp_path, tmp_path, "mf", equation=False)
    np.testing.assert_allclose(seen[0], [[1, 0.75], [0, 0]])
    np.testing.assert_allclose(seen[2], [[0.2, 0.6], [0.2, 0.8]])
    np.testing.assert_allclose(seen[4], [[0.68, 0.69], [0.2, 0.8]])
    individual = score_tale.score(tmp_path, tmp_path, "mf", single=3)
    assert individual == {"member": 3, "tale.fmax": 0.0, "tale.auprc": 0.0}
    np.testing.assert_allclose(seen[-1], [[0.3, 0.6], [0.2, 0.8]])
    with pytest.raises(ValueError, match="member"):
        score_tale.score(tmp_path, tmp_path, "mf", single=4)
    run["seed"] += 1
    (d / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="Incompatible"):
        score_tale.score(tmp_path, tmp_path, "mf")
    run["seed"] -= 1
    (d / "run.json").write_text(json.dumps(run))
    seen.clear()
    score_tale.score(tmp_path, tmp_path, "mf", equation=True)
    np.testing.assert_allclose(seen[4], [[0.68, 0.69], [0.08, 0.32]])
    with pytest.raises(ValueError, match="Incompatible"):
        score_tale.score(tmp_path, tmp_path, "mf", released=True)

    checkpoints = json.loads((root / "benchmarks/tale-checkpoints.json").read_text())
    run.update(source="released", checkpoint=checkpoints[d.name], max_error=0.0)
    run["recipe"] = {k: v for k, v in cfg.items() if k != "benchmark"}
    (d / "run.json").write_text(json.dumps(run))
    assert score_tale.score(tmp_path, tmp_path, "mf", single=3, released=True) == individual
    for change in ({"benchmark": "tale-filtered"}, {"epochs": 1}):
        (d / "run.json").write_text(json.dumps({**run, "recipe": {**run["recipe"], **change}}))
        with pytest.raises(ValueError, match="Incompatible"):
            score_tale.score(tmp_path, tmp_path, "mf", single=3, released=True)


def test_tale_transfer_rounds_after_each_hit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import score_tale

    path = tmp_path / "hits.tsv"
    path.write_text("".join(f"0 {i} 1\n" for i in range(10)))
    labels = np.array([[0]] * 9 + [[1]])
    actual = score_tale.bitscore_transfer(path, labels, 2, 2).toarray()
    partial = np.float32(0)
    for _ in range(9):
        partial = np.float32(float(partial) + 0.1)
    assert partial != np.float32(0.9)
    np.testing.assert_array_equal(actual, np.array([[partial, 0.1], [0, 0]], dtype=np.float32))
