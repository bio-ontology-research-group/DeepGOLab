"""``deepgolab`` command line.

    deepgolab run RECIPE.yaml [--out DIR] [--only PREDICTOR] [--aspect mf] [--predictions-from DIR] [--force]
    deepgolab data fetch|build NAME
    deepgolab eval --pred X.npz --truth Y.npz --ontology go.obo --metric cafa|deepgo
    deepgolab list predictors|metrics|splits|datasets|...
    deepgolab split FASTA --identity 50 --out DIR     # identity split + leak report
    deepgolab rebase OLD.obo NEW.obo                  # moving terms between two GO releases

See ``docs/recipes.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import polars as pl

from deepgolab.bench.cli import benchmark
from deepgolab.model_cli import models, predict
from deepgolab.recipe import DEEPGO_RELATIONS, Recipe
from deepgolab.registry import KINDS, available

KIND_ALIASES = {
    "predictors": "predictor", "metrics": "metric", "splits": "split", "datasets": "dataset",
    "combiners": "combiner", "postprocess": "postprocess", "featurizers": "featurizer",
    "encoders": "encoder", "scorers": "scorer", "losses": "loss",
}


def _relations(text: str) -> tuple[str, ...]:
    if text in ("deepgo", "with_rels"):
        return DEEPGO_RELATIONS
    return tuple(x.strip() for x in text.split(",") if x.strip())


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="deepgolab")
def main() -> None:
    """DeepGO Lab builds and evaluates protein function prediction methods."""


# --------------------------------------------------------------------------------------------------
main.add_command(benchmark)
main.add_command(models)
main.add_command(predict)


@main.command("run")
@click.argument("recipe", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", "out_dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="run directory (default: runs/<recipe name>)")
@click.option("--only", multiple=True, help="run only this predictor (id or registry name); repeatable")
@click.option("--aspect", "aspects", multiple=True, type=click.Choice(["mf", "bp", "cc"]),
              help="run only this aspect (repeatable); targets of the other aspects are dropped")
@click.option("--predictions-from", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=None, help="take predictions a predictor already has in this run directory "
                                 "(e.g. copied back from a cluster) instead of fitting it")
@click.option("--force", is_flag=True, help="recompute everything, ignore the cache")
@click.option("--no-cache", is_flag=True, help="neither read nor write the cache")
@click.option("--quiet", is_flag=True, help="no progress output")
@click.option("--benchmark-dir", type=click.Path(exists=True,file_okay=False,path_type=Path),
              help="Use a verified build of this recipe’s published benchmark")
@click.option("--trust-plugins", is_flag=True, help="Allow this recipe to execute Python plugins")
def run_cmd(recipe: Path, out_dir: Path | None, only, aspects, predictions_from: Path | None,
            force: bool, no_cache: bool, quiet: bool, benchmark_dir: Path | None,
            trust_plugins: bool) -> None:
    """Execute a recipe and write predictions, metrics, manifest and reproduction report."""
    import yaml

    from deepgolab.run import run_recipe

    raw = yaml.safe_load(recipe.read_text())
    if isinstance(raw, dict) and "training" in raw and "benchmark" not in raw:
        if only or aspects or predictions_from or force or no_cache:
            raise click.UsageError("Fold studies use their own training and evaluation settings")
        from deepgolab.bench.crossval import run_study

        try:
            results = run_study(recipe, out_dir, benchmark_dir=benchmark_dir, trust_plugins=trust_plugins)
        except (FileNotFoundError, FileExistsError, ValueError, KeyError) as error:
            raise click.ClickException(str(error)) from error
        if not quiet:
            click.echo(json.dumps(results, indent=2))
        return
    r = Recipe.load(recipe, trust_plugins=trust_plugins)
    if aspects:
        missing = [a for a in aspects if a not in r.aspects]
        if missing:
            raise click.UsageError(f"the recipe does not evaluate {missing}; it has {r.aspects}")
        r = r.model_copy(update={"aspects": [a for a in r.aspects if a in aspects],
                                 "targets": [t for t in r.targets if t.aspect in aspects]})
    out = out_dir or Path("runs") / r.name
    report = run_recipe(r, out, only=list(only) or None, predictions_from=predictions_from,
                        force=force, use_cache=not no_cache, benchmark_dir=benchmark_dir,
                        log=(lambda *a, **k: None) if quiet else click.echo)
    click.echo(f"\nwrote {out}/")
    click.echo(report.metrics.to_pandas().to_string(index=False) if report.metrics.height else "no metrics")
    if report.targets:
        n_ok = sum(1 for t in report.targets if t.passed)
        click.echo(f"\ntargets: {n_ok}/{len(report.targets)} within tolerance "
                   f"(see {out}/reproduction.md)")
        for t in report.failed_targets:
            got = "n/a" if t.obtained is None else f"{t.obtained:.3f}"
            click.echo(f"  FAIL {t.predictor} {t.metric}.{t.column} {t.aspect}: "
                       f"published {t.published:.3f}, obtained {got}, tolerance {t.tolerance:g}")
        raise SystemExit(1 if report.failed_targets else 0)


# --------------------------------------------------------------------------------------------------
@main.group("data")
def data_grp() -> None:
    """Fetch snapshot resources and build datasets."""


@data_grp.command("fetch")
@click.argument("name")
@click.option("--resource", multiple=True, help="fetch only these resources of the lockfile")
def data_fetch(name: str, resource) -> None:
    """Download and verify the resources of a snapshot (by lockfile name or path)."""
    from deepgolab.datasets import LOCKFILES, SNAPSHOT_DIR
    from deepgolab.snapshot import Snapshot

    path = Path(name)
    if not path.exists():
        path = SNAPSHOT_DIR / LOCKFILES.get(name, f"{name}.yaml")
    snap = Snapshot.load(path)
    snap.fetch(list(resource) or None)
    for rname in sorted(snap.resources):
        click.echo(f"{rname}\t{snap.path(rname)}")


@data_grp.command("build")
@click.argument("name")
@click.option("--out", "out_dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="write the Dataset to this directory")
@click.option("--snapshot", "snapshot", type=click.Path(exists=True, path_type=Path), default=None)
def data_build(name: str, out_dir: Path | None, snapshot: Path | None) -> None:
    """Build a registered dataset and print its shape."""
    from deepgolab.datasets import build_dataset

    ds = build_dataset(name, snapshot)
    click.echo(f"{ds.name}: {len(ds.proteins)} proteins, ontology {ds.ontology_release()}")
    for aspect, m in sorted(ds.labels.items()):
        click.echo(f"  {aspect}: {m.shape[0]} proteins x {m.shape[1]} terms, "
                   f"paper terms {len(ds.term_space[aspect])}")
    for sname in sorted(ds.splits):
        click.echo(f"  split {sname}: {ds.splits[sname].counts()}")
    if out_dir:
        ds.save(out_dir)
        click.echo(f"wrote {out_dir}")


# --------------------------------------------------------------------------------------------------
@main.command("eval")
@click.option("--pred", required=True, type=click.Path(exists=True, path_type=Path), help="scores .npz")
@click.option("--truth", required=True, type=click.Path(exists=True, path_type=Path), help="labels .npz")
@click.option("--ontology", required=True, type=click.Path(exists=True, path_type=Path), help="go.obo")
@click.option("--metric", type=click.Choice(["cafa", "deepgo"]), default="cafa")
@click.option("--relations", default="is_a,part_of",
              help="comma separated, or 'deepgo' for the relation set of DeepGO's with_rels=True")
@click.option("--ia", type=click.Path(exists=True, path_type=Path), default=None,
              help=".npy with one weight per truth column")
@click.option("--ia-from", "ia_from", type=click.Path(exists=True, path_type=Path), default=None,
              help="label .npz from which the weights are computed (CAFA information accretion for "
                   "--metric cafa, DeepGO information content for --metric deepgo)")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None, help="write the table")
def eval_cmd(pred: Path, truth: Path, ontology: Path, metric: str, relations: str,
             ia: Path | None, ia_from: Path | None, out_path: Path | None) -> None:
    """Evaluate a prediction against a ground truth under the CAFA or the DeepGO conventions."""
    from deepgolab import metrics as M
    from deepgolab._recipe.weights import deepgo_information_content, information_accretion
    from deepgolab.ontology import Ontology
    from deepgolab.types import ProteinTermMatrix

    go = Ontology.load(ontology, relations=_relations(relations))
    p = ProteinTermMatrix.load(pred)
    t = ProteinTermMatrix.load(truth)
    weights = None
    if ia is not None:
        weights = np.load(ia)
    elif ia_from is not None:
        labels = ProteinTermMatrix.load(ia_from)
        if metric == "deepgo":
            weights, _ = deepgo_information_content(go, [labels], t.terms)
        else:
            weights, _ = information_accretion(go, labels, t.terms)
    fn = M.cafa_eval if metric == "cafa" else M.deepgo_eval
    kw = {"ia": weights, "ia_terms": t.terms} if weights is not None else {}
    df = fn(p, t, go, **kw)
    click.echo(f"ontology {go.release_id}, {len(t.proteins)} benchmark proteins")
    click.echo(str(df))
    if out_path:
        df.write_parquet(out_path) if out_path.suffix == ".parquet" else df.write_csv(out_path)
        click.echo(f"wrote {out_path}")


# --------------------------------------------------------------------------------------------------
@main.command("list")
@click.argument("kind", required=False)
def list_cmd(kind: str | None) -> None:
    """List the registered parts of a kind (predictors, metrics, splits, datasets, ...)."""
    import deepgolab.run  # noqa: F401  (registers the recipe-only predictors)

    if kind is None:
        click.echo(" ".join(sorted(set(KIND_ALIASES) | set(KINDS))))
        return
    k = KIND_ALIASES.get(kind, kind)
    if k not in KINDS:
        raise click.BadParameter(f"unknown kind {kind!r}; known: {sorted(set(KIND_ALIASES) | set(KINDS))}")
    names = available(k)
    if not names:
        click.echo(f"(no {k} registered; an optional dependency may be missing)")
    for n in names:
        click.echo(n)


# --------------------------------------------------------------------------------------------------
@main.command("split")
@click.argument("fasta", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", "out_dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--identity", default=50.0, show_default=True, help="similarity threshold in percent")
@click.option("--coverage", default=0.0, show_default=True, help="minimum query and target coverage")
@click.option("--method", type=click.Choice(["components", "prune"]), default="components", show_default=True)
@click.option("--tool", type=click.Choice(["diamond", "mmseqs"]), default="diamond", show_default=True)
@click.option("--sensitivity", default="more-sensitive", show_default=True)
@click.option("--evalue", default=1e-3, show_default=True)
@click.option("--fractions", default="train=0.81,valid=0.09,test=0.10", show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--strict", is_flag=True, help="an edge needs pident > threshold instead of >=")
@click.option("--hits", type=click.Path(exists=True, path_type=Path), default=None,
              help="use an existing all-vs-all hit table (Parquet) instead of running the aligner")
@click.option("--threads", default=None, type=int)
def split_cmd(fasta: Path, out_dir: Path, identity: float, coverage: float, method: str, tool: str,
              sensitivity: str, evalue: float, fractions: str, seed: int, strict: bool,
              hits: Path | None, threads: int | None) -> None:
    """Split a FASTA into folds so that no two folds share similar sequences, and report the leakage."""
    from deepgolab.annotations import ProteinTable
    from deepgolab.hits import HitTable
    from deepgolab.splits import identity_split, leak_report
    from deepgolab.tools import diamond, mmseqs

    fr = {}
    for part in fractions.split(","):
        k, _, v = part.partition("=")
        fr[k.strip()] = float(v)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(ProteinTable.from_fasta(fasta).table["accession"].to_pylist())
    if hits is not None:
        table = HitTable.load(hits)
    elif tool == "diamond":
        table = diamond.search(fasta, fasta, out_dir / "hits", sensitivity=sensitivity, evalue=evalue,
                               max_target_seqs=0, threads=threads)
    else:
        table = mmseqs.search(fasta, fasta, out_dir / "hits", evalue=evalue, threads=threads)
    table.save(out_dir / "hits")
    split = identity_split(ids, table, identity, fr, seed=seed, method=method,
                           min_coverage=coverage, strict=strict)
    report = leak_report(split, table)
    split.save(out_dir / "split")
    (out_dir / "leak_report.json").write_text(json.dumps(report, indent=1, default=str))
    click.echo(f"{len(ids)} proteins, {len(table)} hits ({table.meta.get('tool')} "
               f"{table.meta.get('version')})")
    click.echo(f"folds: {split.counts()}")
    click.echo(f"max identity test vs train: {report['max_identity']:.1f} % "
               f"({report['n_with_hit']} of {report['n']} test proteins have any hit to train)")
    click.echo(f"histogram: {report['histogram']}")
    click.echo(f"wrote {out_dir}/split.parquet, {out_dir}/hits.parquet, {out_dir}/leak_report.json")


# --------------------------------------------------------------------------------------------------
@main.command("rebase")
@click.argument("old", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("new", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--annotations", type=click.Path(exists=True, path_type=Path), default=None,
              help="label/score .npz to move between the releases (otherwise only the term table)")
@click.option("--lift", is_flag=True, help="map a dropped term to its nearest mappable ancestors")
@click.option("--relations", default="is_a,part_of", show_default=True)
@click.option("--out", "out_dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="write rebase_table.parquet, report.json and (with --annotations) rebased.npz")
def rebase_cmd(old: Path, new: Path, annotations: Path | None, lift: bool, relations: str,
               out_dir: Path | None) -> None:
    """Report what moving terms from one GO release to another does: same, alt_id, replaced_by, dropped."""
    from deepgolab.ontology import Ontology, rebase_map
    from deepgolab.types import ProteinTermMatrix

    rel = _relations(relations)
    o, n = Ontology.load(old, relations=rel), Ontology.load(new, relations=rel)
    rb = rebase_map(o, n, lift=lift)
    counts = rb.table.group_by("rule").len().sort("rule")
    click.echo(f"{o.release_id} -> {n.release_id}")
    click.echo(f"{len(o.terms)} terms in the old release, {len(n.terms)} in the new one")
    for row in counts.iter_rows(named=True):
        click.echo(f"  {row['rule']:>18}: {row['len']}")
    report = {"old": o.release_id, "new": n.release_id, "lift": lift, "relations": list(rel),
              "terms_per_rule": {r["rule"]: r["len"] for r in counts.iter_rows(named=True)}}
    moved = None
    if annotations is not None:
        m = ProteinTermMatrix.load(annotations)
        moved, entry_report = rb.apply(m)
        report["entries"] = entry_report
        click.echo(f"annotations: {m.matrix.nnz} entries -> {moved.matrix.nnz} "
                   f"({len(moved.terms)} columns); per rule: {entry_report}")
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        rb.table.write_parquet(out_dir / "rebase_table.parquet")
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str))
        if moved is not None:
            moved.save(out_dir / "rebased")
        click.echo(f"wrote {out_dir}")
    elif isinstance(counts, pl.DataFrame):
        pass


@main.command("reproduce", context_settings={"ignore_unknown_options": True}, add_help_option=False)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def reproduce_cmd(args):
    """Run a versioned reproduction from the checkout."""
    from deepgolab.reproduce import main as reproduce

    reproduce(list(args))


@main.command("method", context_settings={"ignore_unknown_options": True}, add_help_option=False)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def method_cmd(args):
    """Prepare, train, predict or score a method with its original protocol."""
    from deepgolab.methods import main as run_method

    run_method(list(args))


if __name__ == "__main__":  # pragma: no cover
    main()
