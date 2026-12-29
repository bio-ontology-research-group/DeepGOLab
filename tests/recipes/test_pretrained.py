"""Offline registry, verified weight caching and CLI model inference."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from click.testing import CliRunner
from deepgolab import pretrained as models
from deepgolab.cli import main
from deepgolab.nn.tale import TALE
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]


def test_release_targets_and_results():
    reg = models.catalog()
    tale = json.loads((ROOT / "reports/retrained-equation-606236.json").read_text())
    table = yaml.safe_load((ROOT / "benchmarks/deepgozero-table8.yaml").read_text())
    for a in models.ASPECTS:
        assert reg["tale"]["branches"][a]["scores"] == {
            k.split(".")[1]: [v["published"], v["obtained"]] for k, v in tale[a]["TALE"].items()
        }
        zero = json.loads((ROOT / f"reports/zero-{a}.json").read_text())["batch"]["scores"]
        assert reg["deepgozero"]["branches"][a]["scores"] == {
            k: [table[a][k][2] if k.startswith("GO:") else v["published"], v["value"]]
            for k, v in zero.items()
        }
        for model in reg.values():
            b = model["branches"][a]
            assert b["bytes"] > 0 and len(bytes.fromhex(b["sha256"])) == 32
            assert max(b["max_errors"]) < 1e-4


def test_offline_registry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path))
    run = CliRunner()
    listing = run.invoke(main, ["models", "list"])
    assert listing.exit_code == 0
    assert "1/6" in listing.output and "8/25" in listing.output
    assert "0.651423" in run.invoke(main, ["models", "info", "deepgozero"]).output
    assert "Unknown model" in run.invoke(main, ["models", "download", "../foo"]).output
    with pytest.raises(FileNotFoundError):
        models.download("tale", "mf", offline=True)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    cfg = dict(
        length=6,
        hidden_size=8,
        num_hidden_layers=1,
        num_heads=2,
        filter_size=8,
        dropout=0.0,
        joint_similarity_kernel_size=2,
        joint_similarity_filter_size=2,
    )
    meta = dict(model="tale", aspect="mf", format=1, config=cfg, terms=["GO:0000001", "GO:0000002"])
    tensors = {}
    for i in (1, 2, 3):
        net = TALE(cfg, [[0, 2], [1, 0]], [[0, 1]])
        with torch.no_grad():
            net.classifier.weight.zero_()
            net.classifier.bias.copy_(torch.tensor([0.0, float(i)]))
        tensors.update({f"{i}.{k}": v for k, v in net.state_dict().items()})
    artifact = tmp_path / "weights.safetensors"
    save_file(
        {k: t.contiguous() for k, t in tensors.items()}, artifact, metadata={"deepgolab": json.dumps(meta)}
    )
    spec = dict(sha256=models.digest(artifact), bytes=artifact.stat().st_size)
    monkeypatch.setattr(models, "catalog", lambda: {"tale": dict(release="example", branches={"mf": spec})})
    monkeypatch.setenv("PROTFUNC_DATA", str(tmp_path))

    def fake_download(self, resource, progress):
        dst = self._part_path(resource)
        dst.write_bytes(artifact.read_bytes())
        return dst

    monkeypatch.setattr(models.Snapshot, "_download", fake_download)
    return artifact


def test_cache_and_predictions(tiny, tmp_path, monkeypatch):
    run = CliRunner()
    result = run.invoke(main, ["models", "download", "tale", "--aspect", "mf"])
    assert result.exit_code == 0, result.output
    file = Path(result.output.strip().split("\t")[1])
    monkeypatch.setattr(models.Snapshot, "_download", lambda *a: pytest.fail("unexpected network access"))
    seq = tmp_path / "in.fa"
    seq.write_text(">one test\narN\nDCEQ\n>two\nV\n")
    out = tmp_path / "out.tsv"
    args = ["predict", "tale", str(seq), "--offline", "--aspect", "mf", "--out", str(out), "--top-k", "1"]
    result = run.invoke(main, args)
    assert result.exit_code == 0, result.output
    lines = out.read_text().splitlines()
    assert len(lines) == 3 and lines[2].startswith("two\tmf\tGO:0000002\t")
    assert float(lines[1].split("\t")[3]) == pytest.approx(torch.arange(1.0, 4.0).sigmoid().mean().item())
    assert not list(models.predict("tale", seq, aspect="mf", min_score=0.99))
    seq.write_text(">one\nA\n>one\nX\n")
    assert run.invoke(main, args).exit_code != 0
    assert out.read_text().splitlines() == lines
    file.write_bytes(b"x" * file.stat().st_size)
    with pytest.raises(models.ChecksumError):
        models.download("tale", "mf", offline=True)


def test_download_mismatch_is_rejected(tiny):
    tiny.write_bytes(b"bad")
    with pytest.raises(models.ChecksumError):
        models.download("tale", "mf")
    with pytest.raises(FileNotFoundError):
        models.download("tale", "mf", offline=True)


@pytest.mark.parametrize("bad", ["", ">\nA", ">one\n", ">one\n>two\nA", "A\n>one\nA", ">one\nAA*"])
def test_invalid_fasta(tmp_path, bad):
    f = tmp_path / "in.fa"
    f.write_text(bad)
    with pytest.raises(ValueError):
        list(models._records(f))


def test_inputs(tmp_path):
    seqs = [("a", "AR"), ("b", "VUXZ")]
    x = models._encode({"model": "tale", "config": {"length": 3}}, seqs)
    assert x.tolist() == [[1, 2, 0], [20, 23, 24]]
    f = tmp_path / "data.tsv"
    f.write_text("a\tIPR000001\nb\tIPR000002\na\tIPR000001\n")
    records = list(models._domains(f))
    meta = {"model": "deepgozero", "domains": ["IPR000002", "IPR000001"]}
    assert models._encode(meta, records).tolist() == [[0, 1], [1, 0]]
    with pytest.raises(ValueError, match="No recognized"):
        models._encode(meta, [("id", {"IPR123456"})])
    f.write_text(">a\nAR")
    with pytest.raises(ValueError, match="InterPro"):
        list(models._domains(f))
