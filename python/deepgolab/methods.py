"""Recipe entry point shared by CPU preparation, GPU training and independent scoring.

The command is also usable as a module in cluster environments without the Rust extension.
The optional Python backends live in a source checkout and are never selected by executable
paths from YAML.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, TypeAdapter


class Method(BaseModel):
    benchmark: str | None = None
    model_config = ConfigDict(extra="forbid", strict=True)


class ProtNoteRecipe(Method):
    method: Literal["protnote"]
    protocol: Literal["go_rand_test"]
    workers: int = Field(ge=1, le=5, default=1)
    seeds: list[int] = Field(min_length=5, max_length=5)


class PFresGORecipe(Method):
    method: Literal["pfresgo"]
    protocol: Literal["nrpdb95"]
    batch_size: PositiveInt


class CleanRecipe(Method):
    method: Literal["clean"]
    protocol: Literal["split100"]
    queries: Literal["new"]
    layer: Literal[33]
    tokens: PositiveInt


class DeepFRI2Recipe(Method):
    method: Literal["deepfri2"]
    stage: Literal["sequence", "structure", "fusion"]
    train_on: Literal["train+eval"]
    selection: Literal["last"]
    epochs: PositiveInt
    workers: PositiveInt
    seed: int
    batch_size: PositiveInt
    learning_rate: PositiveFloat


class TaleRecipe(Method):
    method: Literal["tale"]
    protocol: Literal["ours", "filtered"]
    no_hit: Literal["equation", "script"]


class PURecipe(Method):
    method: Literal["pugo"]
    protocol: Literal["similarity"]
    members: Literal[10]


class DeepGOSERecipe(Method):
    method: Literal["deepgose"]
    protocol: Literal["swissprot"]
    members: dict[Literal["mf", "bp", "cc"], list[int]] = Field(min_length=3)


class ZeroTableRecipe(Method):
    method: Literal["deepgozero"]
    protocol: Literal["journal_table8"]


class GraphRecipe(Method):
    method: Literal["deepfri"]
    protocol: Literal["pdb", "merged"]
    evaluation: Literal["gearnet95"]
    graph_activation: Literal["elu", "relu"] = "elu"
    mask_padding: bool = False


class InteractionRecipe(Method):
    method: Literal["deepgraphgo"]
    top: PositiveInt
    hidden: PositiveInt
    depth: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    epochs: PositiveInt
    batch_size: PositiveInt
    seeds: list[int] = Field(min_length=3, max_length=3)


class ReferenceRecipe(Method):
    """These names are the entire allowlist of importable reference method adapters."""

    method: Literal[
        "blast2go",
        "wei2go",
        "genemania",
        "fastsinksource",
        "mashup",
        "deepnf",
        "deepgo",
        "deepec",
        "golabeler",
        "netgo",
        "gopredsim",
        "domainpfp",
        "dpfunc",
        "hifinn",
        "interpro2go",
    ]
    protocol: Literal["reference"]
    params: dict[str, object] = Field(default_factory=dict)


SCHEMA = TypeAdapter(
    Annotated[
        ProtNoteRecipe
        | PFresGORecipe
        | CleanRecipe
        | InteractionRecipe
        | DeepFRI2Recipe
        | TaleRecipe
        | PURecipe
        | DeepGOSERecipe
        | ZeroTableRecipe
        | GraphRecipe
        | ReferenceRecipe,
        Field(discriminator="method"),
    ]
)


def load_method(path: Path):
    spec = SCHEMA.validate_python(yaml.safe_load(path.read_text()))
    if spec.benchmark:
        from deepgolab.bench.published import definition

        binding = definition(spec.benchmark)
        key = spec.method
        if key == "deepfri2":
            key += "-" + spec.stage
        if key == "deepfri":
            # The PDB benchmark is shared by activation and padding controls.
            key += "-" + spec.protocol
            if spec.protocol == "merged" and spec.graph_activation == "relu":
                key += "-relu"
        if key == "tale" and spec.protocol == "filtered":
            key += "-filtered"
        if key == "deepgozero":
            key += "-table8"
        if key not in binding.get("methods", []):
            raise ValueError(f"Benchmark {spec.benchmark} does not support {key}")
    return spec


def plan(spec, action, root, out, aspect, source, *, member=None, released=False, pilot=False, check=False):
    """Build argument vectors. No shell interpolation, submission or fitting."""
    if isinstance(spec, ReferenceRecipe):
        aspects = ("ec",) if spec.method in ("deepec", "hifinn") else ("mf", "bp", "cc")
        if spec.method == "deepgo" and action == "score" and released:
            if aspect not in aspects or member is not None or pilot or check:
                raise ValueError("DeepGO scoring requires --released --aspect mf|bp|cc")
            return [
                [
                    sys.executable,
                    "-u",
                    str(source / "benchmarks/deepgo_table3.py"),
                    str(root / "eval_data.tar.gz"),
                    "--aspect",
                    aspect,
                ]
            ]
        if action != "run" or aspect not in aspects or member is not None or released or pilot or check:
            raise ValueError(f"{spec.method} requires run --aspect {'|'.join(aspects)} with no stage flags")
        return []
    if isinstance(spec, ProtNoteRecipe):
        from deepgolab.protnote import SEEDS

        if (
            tuple(spec.seeds) != SEEDS
            or aspect != "go"
            or action != "score"
            or not released
            or member is not None
            or pilot
            or check
        ):
            raise ValueError("ProtNote requires score --released --aspect go with all five original runs")
        return []
    if isinstance(spec, CleanRecipe):
        if (
            aspect != "ec"
            or action not in ("prepare", "predict", "score")
            or member is not None
            or pilot
            or check
        ):
            raise ValueError("CLEAN supports preparing, predicting and scoring EC from released weights")
        return []
    if aspect not in ("mf", "bp", "cc") or action not in ("prepare", "train", "predict", "score"):
        raise ValueError("Unknown aspect or action")
    if (pilot or check) and (
        (spec.method not in ("deepfri2", "deepgraphgo") and not (isinstance(spec, GraphRecipe) and pilot))
        or action != "train"
        or (pilot and check)
    ):
        raise ValueError(
            "Use --pilot for DeepFRI, or --check or --pilot for deepfri2 or deepgraphgo training"
        )
    if member is not None and (action != "train" or spec.method not in ("tale", "pugo", "deepgraphgo")):
        raise ValueError("Select members only for ensemble training")
    if released and (action not in ("predict", "score") or spec.method == "pugo"):
        raise ValueError("Unsupported released-weight operation")
    if isinstance(spec, DeepGOSERecipe):
        from deepgolab.deepgose import MEMBERS

        if spec.members != MEMBERS or action != "score" or not released:
            raise ValueError("DeepGO-SE requires score --released with the original ensemble")
        return []
    if isinstance(spec, ZeroTableRecipe):
        if action != "score" or not released:
            raise ValueError("Table 8 replay requires score --released")
        return []
    if isinstance(spec, PFresGORecipe):
        if action == "train" or (action != "prepare" and not released):
            raise ValueError("PFresGO requires predict or score with --released")
        return []
    if isinstance(spec, InteractionRecipe):
        if len(set(spec.seeds)) != 3 or (member is not None and member not in (1, 2, 3)):
            raise ValueError("Expected three distinct seeds and member 1, 2 or 3")
        if released or action == "predict":
            raise ValueError("DeepGraphGO predicts during training")
        return []
    b = source / "benchmarks"
    scripts = source / "scripts"
    a = aspect
    dest = out / a

    def py(path, *args):
        return [sys.executable, "-u", str(path), *map(str, args)]

    if isinstance(spec, TaleRecipe):
        cfg = source / "recipes/tale" / (spec.protocol + ".yaml")
        if released and spec.protocol != "ours":
            raise ValueError("Released TALE requires the original protocol")
        if action == "prepare":
            db = root / f"{a}-train"
            return [
                py(b / "prepare_tale.py", root / "TALE", root, "--aspect", a,
                   *(["--locked-files"] if (root / "TALE" / "mf-split.npz").exists() else [])),
                ["diamond", "makedb", "--in", str(root / f"{a}-train.fa"), "-d", str(db), "--threads", "4"],
                [
                    "diamond",
                    "blastp",
                    "-d",
                    str(db),
                    "-q",
                    str(root / f"{a}-test.fa"),
                    "--outfmt",
                    "6",
                    "qseqid",
                    "sseqid",
                    "bitscore",
                    "--threads",
                    "4",
                    "--tmpdir",
                    str(root),
                    "--out",
                    str(root / f"{a}-hits.tsv"),
                ],
            ]
        if action == "train":
            if member is not None and member not in range(1, 4):
                raise ValueError("TALE members are numbered 1 to 3")
            return [
                py(scripts / "tale.py", a, n, "--recipe", cfg, "--out", out, "--data", root)
                for n in ([member] if member else range(1, 4))
            ]
        if action == "score":
            return [
                py(
                    b / "score_tale.py",
                    root,
                    "--runs",
                    out,
                    "--aspects",
                    a,
                    "--no-hit",
                    spec.no_hit,
                    *(["--released"] if released else ["--recipe", cfg]),
                )
            ]
    if isinstance(spec, PURecipe):
        frozen = root / "frozen"
        if action == "prepare":
            return [py(b / "prepare_pugo.py", root / "data", frozen, "--aspect", a)]
        if action == "train":
            if member is not None and member not in range(1, spec.members + 1):
                raise ValueError("PU-GO members are numbered 1 to 10")
            return [
                py(
                    scripts / "pugo_train.py",
                    frozen / a,
                    out,
                    "--seed",
                    (member or 1) - 1,
                    "--end",
                    (member or spec.members) - 1,
                )
            ]
        if action == "score":
            return [py(b / "score_pugo_run.py", root / "data", frozen, out, a, "--ensemble")]
    if isinstance(spec, GraphRecipe):
        if released and spec.mask_padding:
            raise ValueError("Released weights do not represent a masked training run")
        if action == "prepare":
            return [
                py(b / "fri1_pack.py", root / "PDB-GO.tar.gz", root / "packed"),
                *(
                    [py(b / "fri1_pack.py", root / "SWISS-MODEL-GO.tar.gz", root / "swiss-packed")]
                    if spec.protocol == "merged"
                    else []
                ),
                py(b / "fri1_partition.py", root / "packed", root / "deepfri/preprocessing/data"),
            ]
        if action == "train":
            return [
                py(
                    scripts / "fri1_train.py",
                    root,
                    a,
                    dest,
                    *(["--merged"] if spec.protocol == "merged" else []),
                    "--graph-activation",
                    spec.graph_activation,
                    *(["--mask-padding"] if spec.mask_padding else []),
                    *(["--pilot"] if pilot else []),
                )
            ]
        if action == "predict":
            return [
                py(
                    b / "fri_gearnet.py",
                    root / "deepfri",
                    root,
                    root / "GeneOntology.zip",
                    dest,
                    "--aspects",
                    a,
                    *([] if released else ["--weights", dest / "best.h5"]),
                )
            ]
        if action == "score":
            return [py(b / "score_fri_gearnet.py", dest, "--torchdrug", root / "torchdrug", "--aspects", a)]
    if isinstance(spec, DeepFRI2Recipe):
        if spec.stage != "sequence" and released:
            raise ValueError("Released replay requires the sequence recipe")
        if action == "prepare":
            return [
                py(
                    b / "fri2_sequence.py",
                    "prepare",
                    root,
                    "--repo",
                    root / "deepFRI2",
                    "--archive",
                    root / "data.zip",
                )
            ]
        if action == "train" or (action == "predict" and not released):
            return []  # Calls the library directly in execute.
        if action == "predict" and released:
            return [py(b / "fri2_sequence.py", "infer", root / "stage")]
        if action == "score":
            return [
                py(
                    b / "score_fri2_sequence.py",
                    root,
                    "--repo",
                    root / "deepFRI2",
                    "--output",
                    dest / "scores.json",
                    "--aspect",
                    a.upper(),
                    "--stage",
                    spec.stage,
                    "--predictions",
                    root / "stage/predictions.npz" if released else dest / "predictions.npz",
                    *([] if released else ["--retrained"]),
                )
            ]
    raise ValueError("This method predicts during training or has no separate prediction stage")


def execute(recipe, action, root, out, aspect, source, *, catalogue_root=None, **options):
    spec = load_method(recipe)
    root, out, source = root.resolve(), out.resolve(), source.resolve()
    benchmark_digest = None
    if (root / "recipe.yaml").exists() and (root / "manifest.json").exists():
        from deepgolab.bench.builder import verify
        from deepgolab.bench.published import definition

        if out.is_relative_to(root):
            raise ValueError("Run outputs must be outside the frozen benchmark")
        benchmark_digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        if (root / "inputs").is_dir():
            manifest = verify(root)
            if manifest["name"] != spec.benchmark or yaml.safe_load(
                (root / "recipe.yaml").read_text()
            ) != definition(spec.benchmark):
                raise ValueError("Frozen benchmark does not match the method recipe")
            from deepgolab.bench.native import stage

            root = stage(root, out / "work" / benchmark_digest, spec.method)
        elif isinstance(spec, ReferenceRecipe) and action == "run":
            from deepgolab.bench.adapters import export_method
            from deepgolab.bench.experiment import datasets

            ds, end, aspect, key = datasets(root, aspect)
            if ds is not end:
                raise ValueError("Separate temporal releases require benchmark run")
            root = out / aspect / "benchmark-input"
            export_method(ds, ds.splits[key], aspect, spec.method, root)
        else:
            raise ValueError("This method needs its original benchmark layout")
    commands = plan(spec, action, root, out, aspect, source, **options)
    if action == "train" and not options.get("check") and os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    dest = out / aspect
    dest.mkdir(exist_ok=True, parents=True)
    record = dict(
        recipe=spec.model_dump(exclude_none=True),
        benchmark_sha256=benchmark_digest,
        aspect=aspect,
        action=action,
        options=options,
        commands=commands,
        root=str(root),
        started=time.time(),
        job=os.getenv("SLURM_JOB_ID"),
        recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
    )
    log = dest / f"{action}-{time.time_ns()}.json"
    log.write_text(json.dumps(record, indent=2))
    try:
        if isinstance(spec, ReferenceRecipe) and action == "run":
            module = importlib.import_module(f"deepgolab.{spec.method}")
            summary = module.run(root, dest, aspect, spec.params.copy())
            if not isinstance(summary, dict):
                raise TypeError(f"{spec.method} must return a summary mapping")
            report = json.dumps(summary, indent=2, allow_nan=False)
            record["result"] = summary
            (dest / "summary.json").write_text(report + "\n")
            print(report)
        if isinstance(spec, DeepGOSERecipe):
            from deepgolab import deepgose

            targets = yaml.safe_load((source / "benchmarks/deepgose-journal.yaml").read_text())
            hashes = json.loads((source / "benchmarks/deepgose-weights.json").read_text())
            report = deepgose.replay(root, aspect, spec.members[aspect], targets[aspect], hashes[aspect])
            (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(report)
        if isinstance(spec, ZeroTableRecipe):
            from deepgolab import deepgozero_table

            targets = yaml.safe_load((source / "benchmarks/deepgozero-table8.yaml").read_text())
            report = deepgozero_table.score(root, aspect, targets[aspect])
            (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(report)
        if isinstance(spec, ProtNoteRecipe):
            from deepgolab import protnote

            targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())["protnote"]["targets"]
            report = protnote.score(root, {k: v["go"] for k, v in targets.items()}, spec.workers)
            (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(report)
        if isinstance(spec, PFresGORecipe):
            from deepgolab import pfresgo

            if action == "prepare":
                pfresgo.prepare(root, dest, aspect)
            elif action == "predict":
                pfresgo.predict(root, dest, aspect, spec.batch_size)
            else:
                targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                report = pfresgo.score(root, dest, aspect, targets["pfresgo"]["targets"]["fmax"][aspect])
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
        if isinstance(spec, CleanRecipe):
            from deepgolab import clean

            if action == "prepare":
                clean.prepare(root, dest)
            elif action == "predict":
                clean.predict(root, dest, spec.model_dump())
            else:
                targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                report = clean.score(root, dest, targets["clean"]["targets"]["flat.weighted_f1"]["ec"])
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
        if isinstance(spec, InteractionRecipe):
            from deepgolab import interaction

            cfg = spec.model_dump()
            if action == "prepare":
                interaction.prepare(root, dest, aspect, cfg)
            elif action == "train":
                chosen = options.get("member")
                for n in [chosen] if chosen else [1, 2, 3]:
                    interaction.train(dest, cfg, n, check=options.get("check"), pilot=options.get("pilot"))
                    if options.get("check") or options.get("pilot"):
                        break
            else:
                targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                report = interaction.score(
                    root, dest, aspect, cfg, targets["deepgraphgo"]["targets"]["fmax"][aspect]
                )
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
        if isinstance(spec, DeepFRI2Recipe) and action == "train":
            from deepgolab.fri2 import run

            status = run(
                root,
                dest,
                aspect.upper(),
                spec.model_dump(),
                check=options.get("check"),
                pilot=options.get("pilot"),
                catalogue_root=catalogue_root,
            )
            if status and "paused_epoch" in status:
                record.update(status, completed=False)
                return record
        if isinstance(spec, DeepFRI2Recipe) and not options.get("released"):
            from deepgolab import fri2

            if action == "predict":
                fri2.predict(root, dest, aspect.upper(), spec.model_dump(), catalogue_root=catalogue_root)
            elif action == "score":
                fri2.check_predictions(dest, aspect.upper(), spec.model_dump())
        if isinstance(spec, GraphRecipe) and action == "predict" and not options.get("released"):
            from deepgolab.fri1 import check_training

            check_training(dest, spec, aspect)
        if isinstance(spec, GraphRecipe) and action == "score":
            from deepgolab.fri1 import check_prediction

            record["training_source"] = check_prediction(
                dest,
                aspect,
                spec.protocol,
                options.get("released", False),
                spec.graph_activation,
                spec.mask_padding,
            )
        for cmd in commands:
            capture = action == "score" and not isinstance(spec, DeepFRI2Recipe)
            env = os.environ.copy()
            if isinstance(spec, GraphRecipe) and action == "train":
                env["PYTHONPATH"] = os.pathsep.join([str(root / "deepfri"), env.get("PYTHONPATH", "")])
            result = subprocess.run(
                cmd, check=True, env=env, stdout=subprocess.PIPE if capture else None, text=True
            )
            if capture:
                report = json.loads(result.stdout)
                if "training_source" in record:
                    report[aspect]["training_source"] = record["training_source"]
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(result.stdout)
        if action == "score":
            from deepgolab.comparison import write_comparison

            report = json.loads((dest / "scores.json").read_text())
            record["comparison"] = write_comparison(
                dest, spec, aspect, report, options.get("released", False)
            )
        record["completed"] = True
    finally:
        record["elapsed_seconds"] = time.time() - record["started"]
        log.write_text(json.dumps(record, indent=2))
    return record


def main(argv=None):
    p = argparse.ArgumentParser(prog="deepgolab method", description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("action", choices=["prepare", "train", "predict", "score", "run"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--aspect", choices=["mf", "bp", "cc", "ec", "go"], required=True)
    p.add_argument("--source", type=Path, default=Path.cwd(), help="deepgolab source checkout")
    p.add_argument("--member", type=int)
    p.add_argument("--released", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = p.parse_args(argv)
    execute(**vars(args))


if __name__ == "__main__":
    main()
