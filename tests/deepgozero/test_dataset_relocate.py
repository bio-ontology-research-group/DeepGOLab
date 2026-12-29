"""A dataset directory copied to another machine finds its ontology file under that machine's $PROTFUNC_DATA."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "data"))

from deepgolab.datasets.base import Dataset  # noqa: E402
from test_dataset import make_dataset  # noqa: E402


def test_ontology_path_is_relocated(tmp_path, monkeypatch):
    ds = make_dataset()
    old_root = tmp_path / "ws" / "resources" / "ab" / "abcdef" / "unpacked" / "data"
    ds.ontology_path = old_root / "go.obo"          # recorded on the machine that built the dataset
    d = ds.save(tmp_path / "dataset")
    # the other machine: same relative layout under its own data root, the old absolute path does not exist
    new_root = tmp_path / "cluster"
    obo = new_root / "resources" / "ab" / "abcdef" / "unpacked" / "data" / "go.obo"
    obo.parent.mkdir(parents=True)
    obo.write_text("format-version: 1.2\n")
    monkeypatch.setenv("PROTFUNC_DATA", str(new_root))
    assert Dataset.load(d).ontology_path == obo
    # nothing to relocate to: the recorded path is kept unchanged
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path / "empty"))
    assert Dataset.load(d).ontology_path == old_root / "go.obo"
