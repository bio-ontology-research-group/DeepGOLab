"""Execute the versioned reproduction catalogue in a DeepGO Lab checkout."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from deepgolab.methods import ReferenceRecipe, execute, load_method

Stage = Literal["run", "prepare", "train", "predict", "score"]


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    recipe: str
    kind: Literal[
        "experiment",
        "method",
        "yeast",
        "swiss",
        "tale",
        "deepec",
        "netgo",
        "wei2go",
        "fastsinksource",
        "interpro2go",
        "domainpfp",
        "gopredsim",
        "hifinn",
        "dpfunc",
    ]
    stages: list[Stage] = Field(min_length=1)
    inputs: list[str] = []
    aspects: list[Literal["mf", "bp", "cc", "go", "ec", "level1", "level2", "level3"]] = []
    scope: str = ""
    released: bool = False
    only: list[str] = []
    train: list[str] = []
    calibrated: bool = False
    dense_graph: bool = False
    workers: int | None = Field(default=None, ge=0)
    trials: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_plan(self):
        if self.kind == "experiment":
            if self.inputs or self.aspects or self.released or self.trials:
                raise ValueError("Experiment inputs and aspects belong to the predictor recipe")
            if self.stages != (["train", "score"] if self.train else ["run"]):
                raise ValueError("Neural experiments require training and scoring")
        else:
            if self.train or self.only or self.dense_graph or self.workers is not None:
                raise ValueError("Predictor options apply only to experiments")
            if not self.inputs or (self.kind == "method" and not self.aspects):
                raise ValueError("Missing method inputs or aspects")
            if self.released and "train" in self.stages:
                raise ValueError("Released artifacts cannot be marked as retraining")
            if bool(self.trials) != (self.kind == "yeast"):
                raise ValueError("Specify trials for yeast cross-validation only")
        return self


class Catalogue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1]
    runs: dict[str, Run]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(source):
    return Catalogue.model_validate(yaml.safe_load((source / "reproductions/catalog.yaml").read_text())).runs


def experiment(run, recipe, dest, stage, bench, cache, record):
    from deepgolab.bench.builder import build
    from deepgolab.recipe import Recipe
    from deepgolab.run import run_recipe

    cfg = Recipe.load(recipe)
    neural = {p.id for p in cfg.predictors if p.name in ("neural", "neural_zero_shot")}
    chosen = set(run.only) or {p.id for p in cfg.predictors}
    if neural & chosen != set(run.train) or chosen - {p.id for p in cfg.predictors}:
        raise ValueError("Predictor selection differs from the training plan")
    if bench is None:
        bench = dest / "benchmark"
        if not bench.exists():
            build(recipe, bench, cache=cache)
    fingerprint = digest(bench / "manifest.json")
    record["benchmark_sha256"] = fingerprint
    imported = None
    selected = run.only
    if stage == "train":
        selected = run.train
        cfg.metrics.clear()
        cfg.targets.clear()
    if stage == "score":
        previous = json.loads((dest / "train.json").read_text())
        for key in ("recipe_sha256", "run", "benchmark_sha256", "source_sha256"):
            if previous[key] != record[key]:
                raise ValueError(f"Training and scoring differ in {key}")
        if not previous["completed"]:
            raise ValueError("Incomplete training")
        imported = dest / "train"
        if not previous["predictions"] or predictions(imported) != previous["predictions"]:
            raise ValueError("Missing or changed training predictions")
    with ExitStack() as stack:
        if stage == "train":
            from deepgolab.nn.resume import checkpoints

            signature = json.dumps(
                [record[k] for k in ("source_sha256", "run", "benchmark_sha256")], sort_keys=True
            )
            stack.enter_context(checkpoints(dest / "checkpoints", signature))
            if run.dense_graph:
                import torch

                stack.enter_context(torch.cuda.stream(torch.cuda.Stream()))
            for model in cfg.predictors:
                if model.id not in selected:
                    continue
                params = model.params
                if run.dense_graph:
                    if (
                        params["scorer"] != "flat"
                        or params["loss"] != "bce"
                        or params["encoder"]["name"] != "mlp"
                    ):
                        raise ValueError("Dense graph adapter needs a flat MLP with BCE")
                    params["trainer"]["dense_graph"] = True
                if run.workers is not None:
                    params["trainer"]["num_workers"] = run.workers
        report = run_recipe(
            cfg,
            dest / stage,
            benchmark_dir=bench,
            use_cache=False,
            only=selected or None,
            predictions_from=imported,
        )
    if stage == "train":
        record["predictions"] = predictions(dest / stage)
        if not record["predictions"]:
            raise ValueError("Training produced no predictions")
    else:
        measured = [t for t in report.targets if t.obtained is not None]
        record.update(
            measured=len(measured), matched=sum(bool(t.passed) for t in measured), rows=report.metrics.height
        )
        print("Measured", len(measured), "matched", record["matched"], "rows", record["rows"])


def predictions(dest):
    return {p.name: digest(p) for p in (dest / "predictions").glob("*.npz")}


def method(run, recipe, dest, stage, paths, aspect, source, member, record):
    if recipe.stem == "deepgraphgo" and stage == "train" and (paths[0] / aspect / "split.npz").is_file():
        # A staged training job can take the five prepared matrices directly.
        work = dest / aspect
        work.mkdir(exist_ok=True)
        for stem in ("features", "graph", "split", "train", "valid"):
            p = (paths[0] / aspect / (stem + ".npz")).resolve(strict=True)
            target = work / p.name
            if not target.exists():
                target.symlink_to(p)
            elif not target.samefile(p):
                raise ValueError("Mixed DeepGraphGO inputs")
    if len(paths) == 2:
        # Replaying saved predictions is always a separate catalogue entry.
        files = {"clean": ["inputs", "distances"], "pfresgo": ["inputs", "predictions", "expected"]}
        for stem in files[recipe.stem]:
            p = paths[1] / aspect / (stem + ".npz")
            record.setdefault("artifacts", {})[p.name] = digest(p)
            (dest / aspect).mkdir(exist_ok=True)
            shutil.copyfile(p, dest / aspect / p.name)
    result = execute(
        recipe,
        stage,
        paths[0],
        dest,
        aspect,
        source,
        member=member,
        released=run.released and stage in ("predict", "score"),
        pilot=False,
        check=False,
        catalogue_root=dest.parent,
    )
    if "paused_epoch" in result:
        record["paused_epoch"] = result["paused_epoch"]
    record["comparison"] = result.get("comparison")
    if result.get("execution_mode"):
        record["execution_mode"] = result["execution_mode"]


def paper(run, recipe, dest, stage, paths, aspect, source, trial, record):
    """Only reviewed repository adapters can be selected by a catalogue."""
    k = run.kind
    root, *rest = paths

    def call(script, *args):
        cmd = [sys.executable, "-u", str(source / "benchmarks" / (script + ".py")), *map(str, args)]
        if k not in ("yeast", "swiss", "tale"):
            cmd.extend(["--recipe", str(recipe)])
        record.setdefault("commands", []).append(cmd)
        label = "-".join(str(x) for x in (script, stage, aspect, trial) if x is not None)
        log = dest / (label + ".log")
        with (
            log.open("a") as stream,
            subprocess.Popen(cmd, cwd=source, stdout=subprocess.PIPE, text=True) as proc,
        ):
            for line in proc.stdout:
                stream.write(line)
                print(line, end="", flush=True)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)

    if k == "yeast":
        for level in (1, 2, 3):
            call(
                "yeast_cv",
                recipe.stem + ("_platt" if run.calibrated else ""),
                level,
                trial,
                "--root",
                root,
                "--out",
                dest,
                "--recipe",
                recipe,
            )
    elif k == "swiss":
        params = load_method(recipe).params
        if not params["train"] or params["device"] != "cuda":
            raise ValueError("DeepGO Swiss archive fits require train: true and device: cuda")
        if stage == "train":
            call("retrain_archives", dest / "prepared", dest / aspect, recipe, "--aspect", aspect)
        else:
            args = ["--aspect", aspect, "--scores", dest / aspect / "scores.npy"] if stage == "score" else []
            if stage == "score" and not params["round_scores"]:
                args.append("--unrounded")
            call("deepgo_swiss", root, dest / "prepared", stage, *args)
    elif k == "tale":
        call(
            "score_tale",
            root,
            "--runs",
            rest[0],
            "--hits",
            rest[1],
            "--aspects",
            aspect,
            "--no-hit",
            load_method(recipe).no_hit,
            "--recipe",
            recipe,
            "--released",
        )
    elif k == "interpro2go":
        call(
            "interpro2go_swiss",
            root,
            *rest,
            dest,
            "--sha",
            "d0ed1a52c5fa40763205786d677fa6cf848cb2b9a0a92e91d2216f734b78eb13",
        )
    elif k == "dpfunc":
        call("dpfunc_sample", root, "--features", rest[0], "--weights", rest[1])
    elif k == "domainpfp":
        call("domainpfp_netgo", root, "--from-weights", rest[0])
    else:
        script = {
            "fastsinksource": "fastsinksource_core",
            "wei2go": "wei2go_tables",
            "netgo": "netgo_baseline",
            "gopredsim": "gopredsim_cafa3",
            "deepec": "deepec_example",
            "hifinn": "hifinn_example",
        }[k]
        call(script, *paths)


def purpose(run, raw):
    """Summarize the evidence produced by this specific entry."""
    if "train" in run.stages:
        return "fresh training"
    if run.kind == "yeast":
        return "cross-validation with prepared inputs"
    if run.kind == "experiment":
        return "predictor experiment"
    if run.kind == "wei2go":
        return "archived curves"
    if run.kind == "tale" or run.released:
        if run.stages == ["score"] and raw.get("method") != "deepgose":
            return "saved predictions or scores"
        return "inference with released weights"
    if run.kind in ("dpfunc", "hifinn", "deepec"):
        return "released example"
    if run.kind != "method":
        return "component check"
    cfg = raw.get("params", {})
    if cfg.get("evaluate_only"):
        return "saved predictions or scores"
    if cfg.get("train"):
        return "fresh training"
    if "train" in cfg or cfg.get("pretrained_dir"):
        return "inference with supplied weights"
    if raw.get("method") in ("blast2go", "wei2go", "interpro2go"):
        return "annotation transfer"
    return "fit or predict from supplied features"


def describe(source, run):
    """Resolve the actual stage selection and configuration without accessing data."""
    path = (source / run.recipe).resolve()
    if not path.is_relative_to(source / "recipes"):
        raise ValueError("Recipe outside checkout")
    raw = yaml.safe_load(path.read_text())
    editable = None
    if run.kind == "experiment":
        from .recipe import Recipe

        recipe = Recipe.load(path)
        config = recipe.model_dump(mode="json", exclude_none=True)
        if run.only:
            config["predictors"] = [p for p in config["predictors"] if p["id"] in run.only]
    elif run.kind in ("fastsinksource", "netgo", "wei2go"):
        from .paper_profiles import profile

        config = profile(run.kind, path).model_dump(mode="json")
    else:
        spec = load_method(path)
        if isinstance(spec, ReferenceRecipe):
            if (
                run.kind == "yeast"
                or run.kind in ("dpfunc", "domainpfp", "hifinn", "gopredsim")
                or (run.released and spec.method == "deepgo")
            ):
                from .paper_profiles import check_archive

                editable = sorted(check_archive(spec))
        config = spec.model_dump(mode="json", exclude_none=True)
        if run.kind == "method":
            from .methods import plan

            for stage in run.stages:
                for aspect in run.aspects:
                    plan(
                        spec,
                        stage,
                        Path("."),
                        Path("out"),
                        aspect,
                        source,
                        released=run.released and stage in ("predict", "score"),
                    )
    result = {
        "purpose": purpose(run, raw),
        "plan": run.model_dump(mode="json", exclude_defaults=True),
        "recipe_sha256": digest(path),
        "configuration": config,
    }
    if editable is not None:
        result["editable_parameters"] = editable
    if raw.get("benchmark"):
        from .bench.published import definition

        result["benchmark"] = definition(raw["benchmark"])
    return result


def bind_recipe(dest, run, recipe):
    """Parallel ensemble members must agree on the recipe before creating artifacts."""
    from tempfile import NamedTemporaryFile

    identity = {"plan": run.model_dump(mode="json"), "configuration": yaml.safe_load(recipe.read_text())}
    benchmark = identity["configuration"].get("benchmark")
    if benchmark:
        from .bench.published import definition

        identity["benchmark"] = definition(benchmark)
    path = dest / "recipe.json"
    with NamedTemporaryFile(mode="w", dir=dest) as f:
        json.dump(identity, f, sort_keys=True, allow_nan=False, default=str)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.read_bytes() != Path(f.name).read_bytes():
                raise ValueError(f"Recipe changed in {dest}. Choose a fresh --out directory.")


def run_one(source, args, run, paths, stage, aspect, trial, code_hash):
    recipe = (source / run.recipe).resolve()
    if not recipe.is_relative_to(source / "recipes"):
        raise ValueError("Recipe outside checkout")
    dest = args.out.resolve() / args.name
    dest.mkdir(parents=True, exist_ok=True)
    tag = "-".join(str(x) for x in (stage, aspect, trial, args.member) if x is not None)
    path = dest / (tag + ".json")
    started = time.time()
    record = dict(
        run=run.model_dump(),
        purpose=purpose(run, yaml.safe_load(recipe.read_text())),
        recipe_sha256=digest(recipe),
        source_sha256=code_hash,
        stage=stage,
        aspect=aspect,
        trial=trial,
        member=args.member,
        started=started,
        python=sys.version,
        host=platform.node(),
        job=os.getenv("SLURM_JOB_ID"),
        inputs=dict(zip(run.inputs, map(str, paths), strict=True)),
        completed=False,
    )
    lock = (dest / ".ensemble.lock").open("a")
    try:
        # A whole ensemble excludes individual members. Distinct members can run together.
        parallel = args.member is not None or trial is not None
        fcntl.flock(lock, (fcntl.LOCK_SH if parallel else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        own = (dest / ("." + tag + ".lock")).open("a")
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError(f"Conflicting reproduction in {dest}") from exc
    try:
        bind_recipe(dest, run, recipe)
    except BaseException:
        own.close()
        lock.close()
        raise
    record["inputs_sha256"] = {
        key: digest(p if p.is_file() else p / "manifest.json")
        for key, p in zip(run.inputs, paths, strict=True)
        if p.is_file() or (p / "manifest.json").is_file()
    }
    path.write_text(json.dumps(record, indent=2))
    try:
        if os.getenv("PROTFUNC_NO_TRAIN") and (
            stage == "train" or run.kind in ("yeast", "domainpfp", "gopredsim")
        ):
            raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
        if run.kind == "experiment":
            experiment(run, recipe, dest, stage, args.benchmark, args.cache, record)
        elif run.kind == "method":
            method(run, recipe, dest, stage, paths, aspect, source, args.member, record)
        else:
            paper(run, recipe, dest, stage, paths, aspect, source, trial, record)
        record["completed"] = "paused_epoch" not in record
    except BaseException as error:
        record["error"] = repr(error)
        raise
    finally:
        record["seconds"] = time.time() - started
        try:
            pending = path.with_suffix(".partial")
            pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            pending.replace(path)
        finally:
            own.close()
            lock.close()
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument(
        "--describe", action="store_true", help="Expand the recipe and stages without running them"
    )
    p.add_argument("--recipe", type=Path, help="Use an edited copy under recipes/ for this run")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--stage")
    p.add_argument("--aspect")
    p.add_argument("--trial", type=int)
    p.add_argument("--member", type=int)
    args = p.parse_args(argv)
    source = Path.cwd().resolve()
    runs = load(source)
    if args.list:
        for name, r in runs.items():
            raw = yaml.safe_load((source / r.recipe).read_text())
            print(name, ",".join(r.stages), ",".join(r.inputs), purpose(r, raw), r.scope)
        return
    if args.name not in runs or Path(args.name).name != args.name or args.name == "..":
        p.error("Choose a reproduction with --list")
    run = runs[args.name]
    if args.recipe:
        path = args.recipe.resolve(strict=True)
        if not path.is_relative_to(source / "recipes") or path.stem != Path(run.recipe).stem:
            p.error("Use the same recipe filename under a subdirectory of recipes/")
        before, after = [yaml.safe_load(p.read_text()) for p in (source / run.recipe, path)]
        if any(before.get(k) != after.get(k) for k in ("method", "protocol", "kind", "stage")):
            p.error("A variant must keep the method and protocol of its catalogue entry")
        run = run.model_copy(update={"recipe": str(path.relative_to(source))})
    if args.describe or args.recipe:
        resolved = describe(source, run)
        if args.describe:
            print(yaml.safe_dump(resolved, sort_keys=False))
            return
    if args.stage and args.stage not in run.stages or args.aspect and args.aspect not in run.aspects:
        p.error("Stage or aspect outside the recipe")
    if args.trial is not None and args.trial not in range(run.trials):
        p.error("Trial outside the recipe")
    if args.member is not None and (args.stage != "train" or run.kind != "method"):
        p.error("Member selection requires a method training stage")
    if args.benchmark and run.kind != "experiment":
        p.error("Use --inputs for a method")
    locations = yaml.safe_load(args.inputs.read_text()) if args.inputs else {}
    paths = []
    for key in run.inputs:
        if key not in locations:
            p.error("Missing input location for " + key)
        paths.append((args.inputs.parent / locations[key]).resolve(strict=True))
    code = hashlib.sha256()
    for folder in ("python/deepgolab", "scripts", "benchmarks", "recipes", "snapshots"):
        for f in sorted((source / folder).rglob("*")):
            if f.suffix in (".py", ".yaml") and f.is_file():
                code.update(str(f.relative_to(source)).encode())
                code.update(digest(f).encode())
    for stage in [args.stage] if args.stage else run.stages:
        aspects = [args.aspect] if args.aspect else run.aspects or [None]
        if run.kind == "swiss" and stage == "prepare":
            aspects = [None]
        for aspect in aspects:
            for trial in [args.trial] if args.trial is not None else range(run.trials) or [None]:
                result = run_one(source, args, run, paths, stage, aspect, trial, code.hexdigest())
                if "paused_epoch" in result:
                    return


if __name__ == "__main__":
    main()
