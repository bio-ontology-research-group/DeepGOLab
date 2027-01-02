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

import yaml

from deepgolab.bench.yeast import LEVELS
from deepgolab.method_spec import SCHEMA as SCHEMA
from deepgolab.method_spec import CleanRecipe as CleanRecipe
from deepgolab.method_spec import DeepFRI2Recipe as DeepFRI2Recipe
from deepgolab.method_spec import DeepGOSERecipe as DeepGOSERecipe
from deepgolab.method_spec import GraphRecipe as GraphRecipe
from deepgolab.method_spec import InteractionRecipe as InteractionRecipe
from deepgolab.method_spec import Method as Method
from deepgolab.method_spec import PFresGORecipe as PFresGORecipe
from deepgolab.method_spec import ProtNoteRecipe as ProtNoteRecipe
from deepgolab.method_spec import PURecipe as PURecipe
from deepgolab.method_spec import ReferenceRecipe as ReferenceRecipe
from deepgolab.method_spec import TaleRecipe as TaleRecipe
from deepgolab.method_spec import ZeroTableRecipe as ZeroTableRecipe
from deepgolab.method_spec import load_method as load_method
from deepgolab.pugo_config import normalize_pugo_dict, strip_tale_defaults


def plan(spec, action, root, out, aspect, source, *, member=None, released=False, pilot=False, check=False):
    """Build argument vectors. No shell interpolation, submission or fitting."""
    if isinstance(spec, ReferenceRecipe):
        aspects = ("ec",) if spec.method in ("deepec", "hifinn") else ("mf", "bp", "cc")
        if spec.mips_split is not None:
            aspects = (*aspects, *LEVELS)
        if spec.method == "deepgo" and action == "score" and released:
            from .deepgo import validate_table3_replay_params

            validate_table3_replay_params(spec.params)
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

        if spec.mode == "replay":
            if aspect != "go" or action != "score" or not released or member is not None or pilot or check:
                raise ValueError("ProtNote replay mode requires score --released --aspect go")
            if spec.benchmark == "protnote-random" and tuple(spec.seeds) != SEEDS:
                raise ValueError("ProtNote published benchmark requires all five original runs")
            return []
        if aspect not in ("go", "mf", "bp", "cc", "ec") or action not in (
            "prepare",
            "train",
            "predict",
            "score",
        ):
            raise ValueError("ProtNote fit mode supports prepare, train, predict and score on go|mf|bp|cc|ec")
        if released:
            raise ValueError("ProtNote fit mode does not use --released; use mode: replay for frozen logits")
        if (pilot or check) and (action != "train" or (pilot and check)):
            raise ValueError("Use --check or --pilot only during ProtNote fit training")
        if member is not None and (action != "train" or not (1 <= member <= len(spec.seeds))):
            raise ValueError(f"ProtNote fit members are numbered 1 to {len(spec.seeds)} for train")
        return []
    if isinstance(spec, CleanRecipe):
        if aspect != "ec" or member is not None or (pilot and check):
            raise ValueError("CLEAN requires --aspect ec with no ensemble member")
        if released and action not in ("predict", "score"):
            raise ValueError("Unsupported released-weight operation")
        if (pilot or check) and (action != "train" or not spec.training.enabled):
            raise ValueError("Use --check or --pilot only when training CLEAN")
        if spec.training.enabled:
            if released or action not in ("prepare", "train", "predict", "score"):
                raise ValueError(
                    "Trainable CLEAN recipe supports prepare, train, predict and score without --released"
                )
        elif action not in ("prepare", "predict", "score"):
            raise ValueError("CLEAN supports preparing, predicting and scoring EC from released weights")
        return []
    if isinstance(spec, PFresGORecipe):
        if aspect not in ("mf", "bp", "cc") or action not in ("prepare", "train", "predict", "score"):
            raise ValueError("Unknown aspect or action")
        if member is not None or (pilot and check):
            raise ValueError("PFresGO does not use ensemble members or combined --pilot --check")
        if released and action not in ("predict", "score"):
            raise ValueError("Unsupported released-weight operation")
        if (pilot or check) and (action != "train" or not spec.training.enabled):
            raise ValueError(
                "PFresGO released recipe does not train; enable training.enabled for --check/--pilot"
            )
        if spec.training.enabled:
            if released:
                raise ValueError("Trainable PFresGO recipe cannot be run with --released")
        elif action == "train" or (action != "prepare" and not released):
            raise ValueError("PFresGO requires predict or score with --released")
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
    if member is not None and (
        action != "train" or spec.method not in ("tale", "pugo", "deepgraphgo", "deepgose")
    ):
        raise ValueError("Select members only for ensemble training")
    if released and (action not in ("predict", "score") or (spec.method == "pugo" and action != "score")):
        raise ValueError("Unsupported released-weight operation")
    if isinstance(spec, DeepGOSERecipe):
        from deepgolab.deepgose import MEMBERS
        from deepgolab.nn.ensemble import validate_network

        validate_network(spec.network)

        if member is not None and member not in range(1, len(spec.ensemble.seeds) + 1):
            raise ValueError("DeepGO-SE member numbers start at 1 and cannot exceed the seed count")
        if released:
            if spec.members != MEMBERS or action != "score":
                raise ValueError("DeepGO-SE requires score --released with the original ensemble")
            if spec.ensemble.keep != len(MEMBERS[aspect]):
                raise ValueError(
                    "The released DeepGO-SE ensemble has six members. Use training for a different selection."
                )
            original = load_method(source / "recipes/methods/deepgose.yaml")
            if spec.network != original.network or spec.ensemble.seeds != original.ensemble.seeds:
                raise ValueError("Changes to DeepGO-SE network, training or seeds require fresh fits")
        return []
    if isinstance(spec, ZeroTableRecipe):
        if action != "score" or not released:
            raise ValueError("Table 8 replay requires score --released")
        return []
    if isinstance(spec, InteractionRecipe):
        n_seeds = len(spec.training.seeds)
        if len(set(spec.training.seeds)) != n_seeds or (member is not None and not (1 <= member <= n_seeds)):
            raise ValueError(f"Expected {n_seeds} distinct seeds and member in 1..{n_seeds}")
        if spec.benchmark == "ppi-deepgraphgo" and n_seeds != 3:
            raise ValueError("Published ppi-deepgraphgo benchmark requires three distinct seeds")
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
        default_cfg_path = source / "recipes/tale" / (spec.protocol + ".yaml")
        default_cfg = strip_tale_defaults(yaml.safe_load(default_cfg_path.read_text()))
        resolved_cfg = spec.resolved_config(source)
        custom_tale = resolved_cfg != default_cfg
        cfg = (out / f".tale-{a}-config.yaml") if custom_tale else default_cfg_path
        if released and (spec.protocol != "ours" or custom_tale):
            raise ValueError("Released TALE requires the original protocol and architecture settings")
        if action == "prepare":
            db = root / f"{a}-train"
            threads = str(spec.diamond_threads)
            prep_args = [
                b / "prepare_tale.py",
                root / "TALE",
                root,
                "--aspect",
                a,
                *(["--locked-files"] if (root / "TALE" / "mf-split.npz").exists() else []),
                *(["--recipe", cfg, "--no-verify-hparams"] if custom_tale else []),
            ]
            return [
                py(*prep_args),
                [
                    "diamond",
                    "makedb",
                    "--in",
                    str(root / f"{a}-train.fa"),
                    "-d",
                    str(db),
                    "--threads",
                    threads,
                ],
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
                    threads,
                    "--tmpdir",
                    str(root),
                    "--out",
                    str(root / f"{a}-hits.tsv"),
                ],
            ]
        n_members = spec.member_count(source)
        if action == "train":
            if member is not None and member not in range(1, n_members + 1):
                raise ValueError(f"TALE members are numbered 1 to {n_members}")
            return [
                py(scripts / "tale.py", a, n, "--recipe", cfg, "--out", out, "--data", root)
                for n in ([member] if member else range(1, n_members + 1))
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
        default_pu_path = source / "recipes/pugo" / (spec.protocol + ".yaml")
        default_pu = normalize_pugo_dict(yaml.safe_load(default_pu_path.read_text()))
        resolved_pu = spec.resolved_config(source)
        custom_pu = resolved_pu != default_pu
        pu_cfg_arg = ["--recipe", out / f".pugo-{a}-config.yaml"] if custom_pu else []
        m_ids = spec.member_ids
        if released:
            # Released PU-GO replay checks architecture & arms against the published release archive
            if (
                resolved_pu["network"] != default_pu["network"]
                or resolved_pu["aspects"] != default_pu["aspects"]
                or resolved_pu.get("loss", "pu_ranking_multi") != "pu_ranking_multi"
                or resolved_pu.get("baseline", "bce") != "bce"
                or not set(m_ids).issubset(set(range(1, 11)))
            ):
                raise ValueError(
                    "Released PU-GO requires original network, aspects, arms and members in 1..10"
                )
        if action == "prepare":
            return [py(b / "prepare_pugo.py", root / "data", frozen, "--aspect", a, *pu_cfg_arg)]
        if action == "train":
            if member is not None and member not in m_ids:
                raise ValueError(f"PU-GO member {member} is not in declared members {m_ids}")
            start_idx = m_ids.index(member) if member is not None else 0
            end_idx = start_idx if member is not None else len(m_ids) - 1
            return [
                py(
                    scripts / "pugo_train.py",
                    frozen / a,
                    out,
                    "--seed",
                    start_idx,
                    "--end",
                    end_idx,
                    *pu_cfg_arg,
                )
            ]
        if action == "score":
            return [
                py(
                    b / "score_pugo_run.py",
                    root / "data",
                    frozen,
                    out,
                    a,
                    "--ensemble",
                    *(["--released"] if released else []),
                    *pu_cfg_arg,
                )
            ]
    if isinstance(spec, GraphRecipe):
        if released:
            from deepgolab.fri1 import validate_fri1_released

            validate_fri1_released(spec, a)
        if action == "prepare":
            pack_flags = [
                "--cmap-type",
                spec.features.cmap_type,
                "--cmap-thresh",
                spec.features.cmap_thresh,
            ]
            swiss_prepacked = (root / "swiss-packed/stats.json").is_file() and not (
                root / "SWISS-MODEL-GO.tar.gz"
            ).is_file()
            if (
                spec.protocol == "merged"
                and swiss_prepacked
                and (spec.features.cmap_type != "ca" or float(spec.features.cmap_thresh) != 10.0)
            ):
                raise ValueError(
                    "Pre-packed SWISS-MODEL shards only contain ca contacts <= 10.0 A; "
                    "provide SWISS-MODEL-GO.tar.gz to repack custom contacts"
                )
            return [
                py(b / "fri1_pack.py", root / "PDB-GO.tar.gz", root / "packed", *pack_flags),
                *(
                    [
                        py(
                            b / "fri1_pack.py",
                            root / "SWISS-MODEL-GO.tar.gz",
                            root / "swiss-packed",
                            *pack_flags,
                        )
                    ]
                    if spec.protocol == "merged" and not swiss_prepacked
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
                    "--spec",
                    json.dumps(spec.aspect_config(a), sort_keys=True),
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
                    "--cmap-type",
                    spec.features.cmap_type,
                    "--cmap-thresh",
                    spec.features.cmap_thresh,
                    "--batch-size",
                    spec.inference.batch_size,
                    "--max-batch-error",
                    spec.inference.max_batch_error_tol,
                    *(["--align"] if spec.inference.align_terms else []),
                    *(
                        [
                            "--seqres",
                            root / "deepfri/preprocessing/data/nrPDB-GO_2019.06.18_test_sequences.fasta",
                        ]
                        if spec.features.seq_source == "seqres"
                        else []
                    ),
                    *([] if released else ["--weights", dest / "best.h5"]),
                )
            ]
        if action == "score":
            return [
                py(
                    b / "score_fri_gearnet.py",
                    dest,
                    *(["--torchdrug", root / "torchdrug"] if spec.evaluation.verify_torchdrug else []),
                    "--aspects",
                    a,
                    "--tolerance",
                    spec.evaluation.tolerance,
                    "--csv-threshold",
                    spec.evaluation.csv_export_threshold,
                    "--max-batch-error",
                    spec.inference.max_batch_error_tol,
                    "--metrics",
                    *spec.evaluation.metrics,
                )
            ]
    if isinstance(spec, DeepFRI2Recipe):
        if released:
            from deepgolab.fri2 import validate_fri2_released

            validate_fri2_released(spec)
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
                    "--max-seq-len",
                    spec.features.max_seq_len,
                    "--annotation-threshold",
                    spec.features.annotation_threshold,
                )
            ]
        if action == "train" or (action == "predict" and not released):
            return []  # Calls the library directly in execute.
        if action == "predict" and released:
            return [
                py(
                    b / "fri2_sequence.py",
                    "infer",
                    root / "stage",
                    "--batch-size",
                    spec.inference.batch_size,
                    "--embed-model",
                    spec.features.embed_model,
                )
            ]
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
                    "--min-score",
                    spec.inference.cafa_min_score,
                    "--tolerance",
                    spec.evaluation.tolerance,
                    "--cafa-cpus",
                    spec.evaluation.cafa_cpus,
                    "--metrics",
                    *spec.evaluation.metrics,
                    *(["--exclude-roots"] if spec.evaluation.exclude_roots else []),
                    *([] if spec.evaluation.without_train_duplicates else ["--no-duplicate-control"]),
                    *([] if released else ["--retrained"]),
                )
            ]
    raise ValueError("This method predicts during training or has no separate prediction stage")


def execute(recipe, action, root, out, aspect, source, *, catalogue_root=None, **options):
    spec = load_method(recipe)
    root, out, source = root.resolve(), out.resolve(), source.resolve()
    benchmark_digest = None
    if isinstance(spec, DeepGOSERecipe):
        # A frozen dataset and the model assets are siblings. Keep the assets
        # outside the immutable tree and accept either path as the entry point.
        if root.name == "dataset" and (root / "manifest.json").is_file():
            root = root.parent
        manifest = root / "dataset" / "manifest.json"
        if manifest.is_file():
            if out.is_relative_to(manifest.parent):
                raise ValueError("Run outputs must be outside the frozen benchmark")
            benchmark_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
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
            if aspect in LEVELS:
                from .bench.yeast import export

                root = export(root, dest / "mips-input", aspect, spec.method, spec.mips_split)
            module = importlib.import_module(f"deepgolab.{spec.method}")
            summary = module.run(root, dest, aspect, spec.params.copy())
            if not isinstance(summary, dict):
                raise TypeError(f"{spec.method} must return a summary mapping")
            report = json.dumps(summary, indent=2, allow_nan=False)
            record["result"] = summary
            if "mode" in summary:
                record["execution_mode"] = summary["mode"]
            (dest / "summary.json").write_text(report + "\n")
            print(report)
        if isinstance(spec, DeepGOSERecipe):
            from deepgolab import deepgose

            report = deepgose.execute(
                spec,
                action,
                root,
                dest,
                aspect,
                source,
                released=options.get("released"),
                member=options.get("member"),
            )
            record["result"] = report
            if action == "score":
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(report)
        if isinstance(spec, ZeroTableRecipe):
            from deepgolab import deepgozero_table

            targets = yaml.safe_load((source / "benchmarks/deepgozero-table8.yaml").read_text())
            report = deepgozero_table.score(
                root, aspect, targets[aspect], columns=spec.columns, verify_curve=spec.verify_curve
            )
            (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(report)
        if isinstance(spec, ProtNoteRecipe):
            from deepgolab import protnote

            cfg = spec.model_dump()
            if spec.mode == "replay":
                targets = {}
                if spec.benchmark == "protnote-random":
                    raw_targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())["protnote"][
                        "targets"
                    ]
                    targets = {k: v["go"] for k, v in raw_targets.items()}
                report = protnote.score(root, targets, spec.evaluation.workers, cfg=cfg)
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
            else:
                if action == "prepare":
                    protnote.prepare(root, dest, cfg)
                elif action == "train":
                    chosen = options.get("member")
                    for n in [chosen] if chosen else range(1, len(spec.training.seeds) + 1):
                        protnote.train(
                            dest, cfg, n, check=options.get("check", False), pilot=options.get("pilot", False)
                        )
                        if options.get("check") or options.get("pilot"):
                            break
                elif action == "predict":
                    protnote.predict(dest, cfg)
                else:
                    targets = {}
                    if spec.benchmark == "protnote-random" and aspect == "go":
                        raw_targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())[
                            "protnote"
                        ]["targets"]
                        targets = {k: v["go"] for k, v in raw_targets.items()}
                    resolved = protnote.resolve_config(cfg)
                    report = protnote.score_fitted(root, resolved, targets, out=dest)
                    (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                    print(report)
        if isinstance(spec, PFresGORecipe):
            from deepgolab import pfresgo

            use_rel = bool(options.get("released", False))
            if action == "prepare":
                pfresgo.prepare(root, dest, aspect, spec)
            elif action == "train":
                record["train"] = pfresgo.train(
                    root,
                    dest,
                    aspect,
                    spec,
                    check=bool(options.get("check")),
                    pilot=bool(options.get("pilot")),
                )
            elif action == "predict":
                pfresgo.predict(root, dest, aspect, spec, released=use_rel)
            else:
                target = None
                if spec.benchmark == "pfresgo-nrpdb":
                    targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                    target = targets["pfresgo"]["targets"]["fmax"][aspect]
                report = pfresgo.score(root, dest, aspect, target, spec, released=use_rel)
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
        if isinstance(spec, CleanRecipe):
            from deepgolab import clean

            use_rel = not spec.training.enabled or bool(options.get("released", False))
            if action == "prepare":
                clean.prepare(root, dest, spec)
            elif action == "train":
                record["train"] = clean.train(
                    root,
                    dest,
                    spec,
                    check=bool(options.get("check")),
                    pilot=bool(options.get("pilot")),
                )
            elif action == "predict":
                clean.predict(root, dest, spec, released=use_rel)
            else:
                target = None
                if spec.benchmark == "clean-split100":
                    targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                    target = targets["clean"]["targets"]["flat.weighted_f1"]["ec"]
                report = clean.score(root, dest, target, spec, released=use_rel)
                (dest / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(report)
        if isinstance(spec, InteractionRecipe):
            from deepgolab import interaction

            cfg = spec.model_dump()
            if action == "prepare":
                interaction.prepare(root, dest, aspect, cfg)
            elif action == "train":
                chosen = options.get("member")
                for n in [chosen] if chosen else range(1, len(spec.training.seeds) + 1):
                    interaction.train(dest, cfg, n, check=options.get("check"), pilot=options.get("pilot"))
                    if options.get("check") or options.get("pilot"):
                        break
            else:
                target = None
                if spec.benchmark == "ppi-deepgraphgo":
                    targets = yaml.safe_load((source / "benchmarks/next.yaml").read_text())
                    target = targets["deepgraphgo"]["targets"]["fmax"][aspect]
                report = interaction.score(root, dest, aspect, cfg, target)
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
                spec=spec,
            )
        if isinstance(spec, TaleRecipe):
            default_cfg = strip_tale_defaults(
                yaml.safe_load((source / "recipes/tale" / (spec.protocol + ".yaml")).read_text())
            )
            resolved_cfg = spec.resolved_config(source)
            if resolved_cfg != default_cfg:
                (out / f".tale-{aspect}-config.yaml").write_text(
                    yaml.safe_dump(resolved_cfg, sort_keys=False)
                )
        if isinstance(spec, PURecipe):
            default_pu = normalize_pugo_dict(
                yaml.safe_load((source / "recipes/pugo" / (spec.protocol + ".yaml")).read_text())
            )
            resolved_pu = spec.resolved_config(source)
            if resolved_pu != default_pu:
                (out / f".pugo-{aspect}-config.yaml").write_text(yaml.safe_dump(resolved_pu, sort_keys=False))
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
            has_targets = True
            if isinstance(spec, ProtNoteRecipe) and spec.benchmark != "protnote-random":
                has_targets = False
            if isinstance(spec, InteractionRecipe) and spec.benchmark != "ppi-deepgraphgo":
                has_targets = False
            if isinstance(spec, (PFresGORecipe, CleanRecipe)):
                has_targets = json.loads((dest / "scores.json").read_text()).get("published") is not None
            if has_targets:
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
    p.add_argument("--aspect", choices=["mf", "bp", "cc", "ec", "go", *LEVELS], required=True)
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
