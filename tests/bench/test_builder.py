import json
import random
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from deepgolab.bench.builder import build, read_spec, verify
from deepgolab.bench.cli import benchmark
from deepgolab.bench.experiment import datasets, run
from deepgolab.methods import load_method
from deepgolab.recipe import Recipe

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "examples/benchmarks"


def test_existing_recipes_use_definitions():
    for path in (ROOT / "recipes").rglob("*.yaml"):
        if path.name == "scores.yaml":
            continue
        spec, _ = read_spec(path)
        source = yaml.safe_load(path.read_text())
        assert source["benchmark"] == spec["name"]
        if spec["kind"] == "published" and "method" not in source:
            recipe = Recipe.load(path)
            assert recipe.dataset.name == spec["dataset"]["name"]
            assert Recipe.model_validate(recipe.as_dict()).as_dict() == recipe.as_dict()
        elif "method" in source:
            assert load_method(path).benchmark == spec["name"]


def test_interval(tmp_path):
    dest = tmp_path / "bench"
    build(EX / "interval.yaml", dest, cache=tmp_path / "cache")
    start, end, a, key = datasets(dest)
    assert start.splits[key].ids("train").tolist() == ["A", "B", "D"]
    assert end.splits[key].ids("test").tolist() == ["B", "C"]
    assert set(start.term_space[a].terms) == {"old", "b", "d", "root"}
    assert "new" in end.term_space[a].terms
    changes = json.loads((dest / "changes.json").read_text())
    assert changes["gained"] == {"B": ["new"], "C": ["renamed"]}
    assert changes["mapping"]["old"] == ["renamed"]
    assert "d" in changes["removed"]["D"]
    assert "root" in changes["known"]["B"]
    totals = end.meta["features"]["totals"]
    assert totals["reused_count"] == 3 and totals["computed_count"] == 1
    report = run(dest, tmp_path / "pred")
    assert (report["train_ontology"], report["test_ontology"]) == ("graph-1", "graph-2")
    assert report["fmax"] == pytest.approx(2 / 7)
    with pytest.raises(FileExistsError):
        build(EX / "interval.yaml", dest)
    (dest / "end/mapping.tsv").write_text("old\tnew\n")
    with pytest.raises(ValueError, match="checksum"):
        verify(dest)


def test_kegg_cli(tmp_path):
    dest = tmp_path / "benchmark"
    runner = CliRunner()
    for args in (
        ["build", str(EX / "kegg.yaml"), "--out", str(dest)],
        ["verify", str(dest)],
        ["run", str(dest), "--out", str(tmp_path / "out")],
    ):
        r = runner.invoke(benchmark, args)
        assert r.exit_code == 0, (r.output, r.exception)
    assert json.loads(r.output)["fmax"] == pytest.approx(1 / 3)


def test_time_validation_and_eligibility(tmp_path):
    shutil.copytree(EX, tmp_path / "inputs")
    recipe = tmp_path / "inputs/interval.yaml"
    data = yaml.safe_load(recipe.read_text())
    data["end"]["source"]["release"] = "2022_01"
    recipe.write_text(yaml.safe_dump(data))
    dest = tmp_path / "bench"
    with pytest.raises(ValueError, match="chronological"):
        build(recipe, dest)
    assert not dest.exists()
    data["end"]["source"]["release"] = "2026_01"
    data["split"]["mode"] = "additional"
    recipe.write_text(yaml.safe_dump(data))
    build(recipe, dest, cache=tmp_path / "cache")
    assert datasets(dest)[1].splits["benchmark"].ids("test").tolist() == ["B"]


@pytest.mark.skipif(not shutil.which("diamond"), reason="DIAMOND absent")
def test_identity_search(tmp_path):
    data = yaml.safe_load((EX / "kegg.yaml").read_text())
    rng = random.Random(12)
    seqs = ["".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=120)) for _ in range(9)]
    seqs.append(seqs[0])
    (tmp_path / "proteins.fa").write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(seqs)))
    (tmp_path / "pathways.tsv").write_text("".join(f"{i}\tK00001\n" for i in range(10)))
    data["split"] = dict(name="identity", min_identity=50.0, min_coverage=80.0, tool="diamond", threads=1)
    recipe = tmp_path / "spec.yaml"
    recipe.write_text(yaml.safe_dump(data))
    build(recipe, tmp_path / "bench")
    ds, _, _, key = datasets(tmp_path / "bench")
    s = ds.splits[key]
    folds = dict(zip(s.proteins, s.fold, strict=True))
    assert folds["0"] == folds["9"]
    assert {"test", "train"} <= set(s.fold)


def test_precomputed_residue_cache(tmp_path):
    import numpy as np
    from deepgolab.bench.views import build_views
    from deepgolab.features.store import EmbeddingStore, encoder_id, seq_key

    model = "vendor/model"
    revision = "a" * 40
    encoder = encoder_id(model, -1, "none", 1022, "float16", "truncate") + ".rev-" + revision
    store = EmbeddingStore(
        tmp_path / "embeddings", encoder, dim=2, dtype="float16", config={"pooling": "none"}
    )
    seqs = {"a": "AC", "b": "AKL"}
    store.put_residue([seq_key(s) for s in seqs.values()], [np.ones((len(s), 2)) for s in seqs.values()])
    spec = dict(name="esm", kind="plm", model=model, revision=revision, pooling="none", precomputed=True)
    views, meta = build_views([spec], seqs, tmp_path, tmp_path)
    assert [x.shape for x in views["esm"].get(["b", "a"])] == [(3, 2), (2, 2)]
    assert meta["totals"]["reused_count"] == 2
    with pytest.raises(ValueError, match="missing"):
        build_views([spec], {"a": "AD"}, tmp_path, tmp_path)


def test_external_features_verified(tmp_path):
    import numpy as np

    d = tmp_path / "data"
    build(EX / "interval.yaml", d, cache=tmp_path / "cache")
    view = datasets(d)[0].proteins.views["composition"]
    files = list(view.store.dir.glob("*.npy"))
    assert files
    matrix = np.load(files[0], mmap_mode="r+")
    matrix[0, 0] += 1
    matrix.flush()
    with pytest.raises(ValueError, match="checksum"):
        verify(d)


def test_swiss_catalog_with_two_ontologies(tmp_path):
    d = tmp_path / "data"
    build(EX / "swiss/interval.yaml", d)
    train, test, aspect, _ = datasets(d)
    assert train.ontology().release_id == train.term_space[aspect].ontology
    assert test.ontology().release_id == test.term_space[aspect].ontology
    assert train.ontology().release_id != test.ontology().release_id
    changes = json.loads((d / "changes.json").read_text())
    assert changes["gained"] == {"P10001": ["GO:0000002"], "P10002": ["GO:0000001"]}
    assert "GO:0000002" not in train.term_space[aspect].terms
    assert run(d, tmp_path / "scores")["test"] == 2


def test_cross_release_domain_order():
    from types import SimpleNamespace

    from deepgolab.bench.experiment import _align_features
    from deepgolab.datasets import SparseView
    from deepgolab.types import ProteinSet
    from scipy.sparse import csr_matrix

    def ds(vocab, values):
        return SimpleNamespace(
            proteins=ProteinSet(["p"], {"domains": SparseView(["p"], vocab, csr_matrix([values]))})
        )

    old = ds(["a", "b"], [1, 1])
    new = ds(["future", "a"], [1, 1])
    _align_features(old, new)
    assert new.proteins.views["domains"].get(["p"]).toarray().tolist() == [[1, 0]]


def test_yeast_method_inputs_share_an_annotated_holdout(tmp_path):
    import numpy as np
    from deepgolab.bench.yeast import export
    from deepgolab.genemania import load_inputs
    from deepgolab.mashup import load_aspect_annotations, load_multinetwork_inputs
    from scipy import sparse

    inputs = tmp_path / "inputs"
    (inputs / "labels").mkdir(parents=True)
    genes = np.array([f"g{i}" for i in range(11)])
    y = np.eye(2)[np.arange(11) % 2]
    y[-1] = 0
    np.savez(inputs / "labels/level2.npz", genes=genes, terms=["x", "y"], labels=y)
    for i in range(6):
        sparse.save_npz(inputs / f"net{i}.npz", sparse.eye(11, format="csr"))

    def build_input(name):
        spec = load_method(ROOT / f"recipes/methods/{name}.yaml")
        return export(inputs, tmp_path / name, "level2", name, spec.mips_split)

    gm = load_inputs(build_input("genemania"), "level2")
    assert len(gm.test_ids) == 2 and len(gm.train_ids) == 8 and len(gm.nodes) == 11
    for name in ("mashup", "deepnf"):
        path = build_input(name)
        net = load_multinetwork_inputs(path)
        labels = load_aspect_annotations(path, "level2", net.proteins)
        assert len(net.adjacencies) == 6
        assert set(genes[labels.test_idx]) == set(gm.test_ids)
        assert set(genes[labels.train_idx]) == set(gm.train_ids)
        assert "g10" not in gm.test_ids and "g10" not in gm.train_ids
