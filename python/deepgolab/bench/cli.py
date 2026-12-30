"""Benchmark commands from the source checkout."""

import json
from pathlib import Path

import click

from .builder import build, verify
from .experiment import datasets, run


@click.group()
def benchmark():
    """Build, verify and run frozen protein annotation benchmarks."""


@benchmark.command("build")
@click.argument("recipe")
@click.option("--out", required=True, type=Path)
@click.option("--root", type=Path, help="Directory of original method inputs")
@click.option("--cache", type=Path, help="Shared cache for published datasets or custom features")
@click.option("--trust-plugins", is_flag=True, help="Allow the recipe to execute Python modules")
def prepare(recipe, out, root, cache, trust_plugins):
    """Build from a YAML definition, a method recipe or a registered benchmark name."""
    click.echo(
        json.dumps(
            build(recipe, out, cache=cache, root=root, trust_plugins=trust_plugins)["report"],
            indent=2,
            default=str,
        )
    )


@benchmark.command("verify")
@click.argument("directory", type=Path)
def check(directory):
    """Check frozen data, ontology and split checksums."""
    result = verify(directory)
    click.echo(f"{result['name']} verified {len(result['files'])} files")


@benchmark.command("run")
@click.argument("directory", type=Path)
@click.option("--out", required=True, type=Path)
@click.option("--predictor", default="naive")
@click.option("--params", default="{}", help="JSON object of predictor options")
@click.option("--aspect")
def evaluate(directory, out, predictor, params, aspect):
    """Run a registry predictor with a fixed protein-centric Fmax evaluation."""
    click.echo(json.dumps(run(directory, out, predictor, aspect, json.loads(params)), indent=2))


@benchmark.command("export")
@click.argument("directory", type=Path)
@click.option("--out", required=True, type=Path)
@click.option("--method", required=True)
@click.option("--views", default="{}", help="JSON mapping from input roles to dataset views")
@click.option("--aspect")
def export(directory, out, method, views, aspect):
    """Convert a static benchmark to an original method's input schema."""
    from .adapters import export_method

    train, test, aspect, key = datasets(directory, aspect)
    if train is not test:
        raise click.UsageError("Separate time points require benchmark run")
    click.echo(
        json.dumps(export_method(train, train.splits[key], aspect, method, out, json.loads(views)), indent=2)
    )
