"""CLI for DeepGO Lab model releases."""

from pathlib import Path

import click

from . import pretrained
from .recipe import DEFAULT_TOLERANCE
from .snapshot import ChecksumError


def _checks(branch):
    for metric, (reference, value) in branch["scores"].items():
        yield metric, reference, value, abs(reference - value) <= DEFAULT_TOLERANCE.get(metric, 0.005)


def _summary(model):
    checks = [passed for branch in model["branches"].values() for *_, passed in _checks(branch)]
    return f"{sum(checks)}/{len(checks)}"


@click.group()
def models():
    """Inspect and download models trained by DeepGO Lab."""


@models.command("list")
def list_models():
    """List retrained models and the number of published scores they matched."""
    click.echo("model\tinput\tdownload (MB)\tbenchmark matches")
    for name, model in pretrained.catalog().items():
        size = sum(b["bytes"] for b in model["branches"].values())
        click.echo(f"{name}\t{model['inputs']}\t{size / 1e6:.1f}\t{_summary(model)}")


@models.command("info")
@click.argument("name")
def model_info(name):
    """Compare original study targets and scores for our retrained model."""
    try:
        model = pretrained.entry(name)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"{model['title']} · DeepGO Lab retraining · {model['release']} · {model['inputs']}")
    click.echo(f"{model['benchmark']} · {_summary(model)} within tolerance (Smin 0.05, others 0.005)")
    click.echo("branch\tmetric\tpublished\tretrained\tmatch")
    for branch, spec in model["branches"].items():
        for key, ref, score, passed in _checks(spec):
            click.echo(f"{branch}\t{key}\t{ref:.3f}\t{score:.6f}\t{'yes' if passed else 'no'}")


@models.command("download")
@click.argument("name")
@click.option("--aspect", type=click.Choice(pretrained.ASPECTS), help="Default: all three branches.")
def download_model(name, aspect):
    """Cache and verify inference weights under PROTFUNC_DATA."""
    try:
        for branch, path in pretrained.download(name, aspect).items():
            click.echo(f"{branch}\t{path}")
    except (ChecksumError, OSError, ValueError) as e:
        raise click.ClickException(str(e)) from e


@click.command("predict")
@click.argument("name")
@click.argument("inputs", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--aspect", type=click.Choice(pretrained.ASPECTS), help="Default: all three branches.")
@click.option("--top-k", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--min-score", type=click.FloatRange(0, 1), default=0.0, show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=2, show_default=True)
@click.option("--offline", is_flag=True, help="Require verified local weights.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), help="TSV output, default stdout.")
def predict(name, inputs, out, **options):
    """Score FASTA with tale or two-column protein / InterPro TSV with deepgozero."""
    from contextlib import nullcontext
    from tempfile import NamedTemporaryFile

    if out and inputs.resolve() == out.resolve():
        raise click.UsageError("Choose an output path different from the input")
    temporary = None
    try:
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        output = (
            NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False)
            if out
            else nullcontext(click.get_text_stream("stdout"))
        )
        with output as f:
            if out:
                temporary = Path(f.name)
            f.write("protein\taspect\tgo_id\tscore\n")
            for row in pretrained.predict(name, inputs, **options):
                f.write(f"{row.protein}\t{row.aspect}\t{row.term}\t{row.score:.9g}\n")
        if out:
            temporary.replace(out)
    except ImportError as e:
        raise click.ClickException("Install the model dependencies with uv pip install -e '.[models]'") from e
    except (OSError, ValueError, RuntimeError) as e:
        raise click.ClickException(str(e)) from e
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
