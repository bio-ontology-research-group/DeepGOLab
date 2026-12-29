"""python -m deepgolab.datasets build <name> --out <dir> [--snapshot lockfile.yaml]"""
from __future__ import annotations

import click

from deepgolab.datasets import LOCKFILES, build_dataset


@click.group()
def cli():
    """Dataset builders."""


@cli.command("list")
def list_():
    for n in sorted(LOCKFILES):
        click.echo(n)


@cli.command()
@click.argument("name", type=click.Choice(sorted(LOCKFILES)))
@click.option("--out", required=True, type=click.Path(file_okay=False), help="directory to write the Dataset to")
@click.option("--snapshot", "snapshot", default=None, type=click.Path(dir_okay=False), help="lockfile (default: snapshots/<name>.yaml)")
def build(name, out, snapshot):
    """Fetch the resources of NAME's snapshot (to $PROTFUNC_DATA), convert and save to --out."""
    ds = build_dataset(name, snapshot)
    ds.save(out)
    click.echo(f"{name}: {len(ds.proteins)} proteins, ontology {ds.ontology_release()}, written to {out}")


if __name__ == "__main__":
    cli()
