"""Build a portable benchmark with distinct model-time and scoring-time data."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..datasets import Dataset, build_dataset
from ..pretrained import digest
from ..snapshot import data_root
from ..types import ProteinSet, ProteinTermMatrix, Split, TermSpace
from .published import ROOT, definition


def read_spec(recipe, *, trust_plugins=False):
    path = Path(recipe)
    if path.is_file():
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("Expected a benchmark mapping")
        if "training" in data and "benchmark" not in data:
            from .study import load_study

            return load_study(path, trust_plugins)[1], path.resolve().parent
        if "benchmark" in data:
            value = data["benchmark"]
            if isinstance(value, str) and value.endswith((".yaml", ".yml")):
                return read_spec(path.parent / value, trust_plugins=trust_plugins)
            return definition(value), ROOT
        return data, path.resolve().parent
    return definition(str(recipe)), ROOT


def _check_fields(d, fields):
    if not isinstance(d, dict):
        raise ValueError("Expected mapping")
    unknown = d.keys() - set(fields.split())
    if unknown:
        raise ValueError(f"Unknown benchmark field(s) {sorted(unknown)}")


def _matrix(ids, labels, release):
    terms = TermSpace(release, sorted({t for p in ids for t in labels.get(p, ())}))
    return ProteinTermMatrix.from_triples(
        ids, terms, ((p, t, 1.0) for p in ids for t in labels.get(p, ())), kind="labels"
    )


def _persist(ds, folder, ontology=None):
    ds.save(folder)
    src = ontology or ds.ontology_path
    if src:
        target = folder / "ontology" / Path(src).name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, target)
        if ds.ontology_path:
            path = folder / "dataset.json"
            info = json.loads(path.read_text())
            info["ontology_path"] = str(target.relative_to(folder))
            path.write_text(json.dumps(info, indent=2))


def _release(
    name, side, aspect, source, annotations, vocab, onto, features, split, base, cache, out, *, exclude=None
):
    if features:
        from .development import feature_views as build_views
    sequences = source["sequences"]
    ids = list(sequences)
    if set(ids) != set(split.proteins):
        raise ValueError("Split does not cover the supplied proteins")
    views, meta = build_views(features, sequences, base, cache) if features else ({}, {})
    if {"sequence", "taxon"} & views.keys():
        raise ValueError("Reserved view name")
    views["sequence"] = sequences
    if source["taxa"]:
        views["taxon"] = source["taxa"]
    closed = vocab.closure(annotations)
    if exclude:
        closed = {p: set(ts) - exclude.get(p, set()) for p, ts in closed.items()}
    # Never derive the model vocabulary from the union of train and future positives.
    fit_ids = split.ids("train") if side != "end" else split.ids("test")
    terms = sorted({t for p in fit_ids for t in closed.get(p, ())})
    if not terms:
        raise ValueError(f"No positive labels for {side}")
    release = str(vocab.meta.get("release") or onto.get("release") or source["release"])
    obo = base / onto["path"] if onto["name"] == "obo" else None
    if obo:
        from ..ontology import Ontology

        release = Ontology.load(obo, relations=tuple(onto.get("relations", ["is_a", "part_of"]))).release_id
    metadata = dict(release=source["release"], sources=source["meta"], ontology=vocab.meta, features=meta)
    ds = Dataset(
        name,
        ProteinSet(ids, views),
        {aspect: _matrix(ids, annotations, release)},
        {aspect: TermSpace(release, terms)},
        ontology_path=obo,
        splits={"benchmark": split},
        labels_propagated={aspect: _matrix(ids, closed, release)},
        meta=metadata,
    )
    _persist(ds, out / side, base / onto["path"] if "path" in onto else None)
    if onto.get("aliases"):
        shutil.copyfile(base / onto["aliases"], out / side / "aliases.tsv")
    if onto.get("mapping"):
        shutil.copyfile(base / onto["mapping"], out / side / "mapping.tsv")
    return dict(
        release=source["release"],
        proteins=len(ids),
        folds=split.counts(),
        terms=len(terms),
        ontology=vocab.meta,
    )


def _ordered(start, end):
    # ISO dates and numbered Swiss-Prot releases sort chronologically within each family.
    if start == end:
        raise ValueError("Time split requires distinct releases")
    for fmt in (r"\d{4}[_-]\d{2}", r"\d{4}-\d{2}-\d{2}"):
        if (
            re.fullmatch(fmt, start)
            and re.fullmatch(fmt, end)
            and start.replace("_", "-") >= end.replace("_", "-")
        ):
            raise ValueError("Releases must be chronological")


def _custom(spec, base, work, out, cache):
    from .development import partition
    from .development import read_point as read_release
    from .labels import Vocabulary, temporal
    from .partition import make_split

    _check_fields(spec, "kind name aspect source ontology features split end development plugin_hashes")
    name, aspect = spec["name"], spec["aspect"]
    if not isinstance(aspect, str) or not re.fullmatch("[a-zA-Z0-9_-]+", aspect):
        raise ValueError("Unsafe aspect")
    source, onto, features = spec["source"], spec["ontology"], spec.get("features", [])
    before = read_release(source, base)
    old = Vocabulary(onto, base)
    split = spec["split"]
    args = (name, "start", aspect, before)
    info = {"aspect": aspect, "split": "benchmark"}
    if "development" in spec:
        assignment, info["development"] = partition(
            before, old.direct(before["annotations"]), spec["development"], base, work, out
        )
        for purpose in ("cv", "holdout"):
            codes = spec["development"].get(purpose + "_evidence")
            if codes is not None:
                filtered = read_release({**source, "evidence": codes}, base)
                selected = old.closure(old.direct(filtered["annotations"]))
                ids = [p for p in before["sequences"] if selected.get(p)]
                if not ids:
                    raise ValueError(f"No {purpose} annotations with requested evidence")
                info[purpose + "_evidence"] = filtered["meta"]
                (out / (purpose + "_truth.json")).write_text(
                    json.dumps({p: sorted(selected[p]) for p in ids})
                )
        if split["name"] == "development":
            info["start"] = _release(
                *args, old.direct(before["annotations"]), old, onto, features, assignment, base, cache, out
            )
            return info
    if split["name"] != "time":
        if "end" in spec:
            raise ValueError("end requires a time split")
        seq = before["sequences"]
        groups, info["audit"] = make_split(list(seq), seq, before["taxa"], split, base, work)
        direct = old.direct(before["annotations"])
        info["start"] = _release(*args, direct, old, onto, features, groups, base, cache, out)
        return info
    _check_fields(split, "name mode changed_sequences include_new_proteins")
    if "end" not in spec:
        raise ValueError("Time split requires an end release and its ontology")
    end = spec["end"]
    _check_fields(end, "source ontology features")
    second = end["source"]
    if source.get("task", "go") != second.get("task", "go") or source.get("aspect") != second.get("aspect"):
        raise ValueError("Time points must describe the same task")
    after = read_release(second, base)
    _ordered(before["release"], after["release"])
    new = Vocabulary(end["ontology"], base)
    mode = split.get("mode", "new")
    # Apply the scoring evidence policy to *both* snapshots when detecting
    # changes. Also mask anything seen during fitting, even with weaker evidence.
    prior = before["annotations"]
    if source.get("evidence") != second.get("evidence"):
        old_eval = read_release({**source, "evidence": second.get("evidence")}, base)
        prior = {
            p: set(prior.get(p, ())) | set(old_eval["annotations"].get(p, ()))
            for p in set(prior) | set(old_eval["annotations"])
        }
        info["historical_scoring_policy"] = old_eval["meta"]
    delta = temporal(prior, after["annotations"], old, new, mode)
    if "historical_scoring_policy" in info:
        # Do not report a removal just because a code was excluded by the scoring filter.
        comparable = temporal(old_eval["annotations"], after["annotations"], old, new, mode)
        delta["removed"] = comparable["removed"]
        delta["meta"]["counts"]["removed_annotations"] = sum(map(len, delta["removed"].values()))
        delta["meta"]["counts"]["removed_proteins"] = len(delta["removed"])
    fit = old.direct(before["annotations"])
    policy = split.get("changed_sequences", "exclude")
    if policy not in ("exclude", "start", "end"):
        raise ValueError("changed_sequences needs exclude, start or end")
    include_new = split.get("include_new_proteins", True)
    if not isinstance(include_new, bool):
        raise ValueError("include_new_proteins must be boolean")
    a, b = before["sequences"], after["sequences"]
    changed = {p for p in a.keys() & b.keys() if a[p] != b[p]}
    gains = {
        p: ts
        for p, ts in delta["test"].items()
        if ts and p in b and (p in a or include_new) and (policy != "exclude" or p not in changed)
    }
    if not gains:
        raise ValueError("No eligible gained annotations")
    if policy == "start":
        after["sequences"] = {p: a.get(p, s) for p, s in b.items()}
    mapping = {
        t: list(new._map_old_term_to_self(t)[0])
        for t in {t for labels in old.closure(delta["train"]).values() for t in labels}
    }
    known = {
        p: new._implied(
            {target for t in old._implied(delta["train"].get(p, set())) for target in mapping.get(t, [])}
        )
        for p in gains
        if p in delta["train"]
    }
    old_ids = list(a)
    # Keep time points physically separate. The same accession may occur on both sides.
    train = Split(old_ids, ["train" if fit.get(p) else "unlabelled" for p in a])
    test = Split(list(b), ["test" if p in gains else "excluded" for p in b])
    info["start"] = _release(*args, fit, old, onto, features, train, base, cache, out)
    info["end"] = _release(
        name,
        "end",
        aspect,
        after,
        gains,
        new,
        end["ontology"],
        end.get("features", features),
        test,
        base,
        cache,
        out,
        exclude=known,
    )
    info["interval"] = {"start": before["release"], "end": after["release"]}
    info["audit"] = dict(
        mode=mode,
        changed_sequences=len(changed),
        introduced=len(b.keys() - a.keys()),
        disappeared=len(a.keys() - b.keys()),
        eligible=len(gains),
        changes=delta["meta"],
    )
    with (out / "changes.json").open("w") as f:
        json.dump(
            {
                k: {p: sorted(ts) for p, ts in rows.items() if ts or k == "mapping"}
                for k, rows in dict(
                    gained=gains, removed=delta["removed"], known=known, mapping=mapping
                ).items()
            },
            f,
            sort_keys=True,
        )
    # Retain the complete later direct annotations for auditing, outside model inputs.
    with (out / "end" / "observed.json").open("w") as f:
        json.dump({p: sorted(ts) for p, ts in after["annotations"].items()}, f, sort_keys=True)
    return info


def published(spec, out, cache=None):
    from ..datasets import SNAPSHOT_DIR

    _check_fields(spec, "name kind dataset snapshot split ontology interval")
    lock = SNAPSHOT_DIR / spec["snapshot"]
    dataset = spec["dataset"]

    def materialize():
        return build_dataset(dataset["name"], lock, **dataset.get("params", {}))

    if cache:
        from ..run import LIBRARY_VERSION, Cache

        key = dict(
            dataset=dataset["name"],
            params=dataset.get("params", {}),
            lockfile_sha256=digest(lock),
            library=LIBRARY_VERSION,
        )
        directory, _ = Cache(cache).directory("dataset", key, lambda path: materialize().save(path))
        ds = Dataset.load(directory)
    else:
        ds = materialize()
    selected = {a: spec["split"]["name"].format(aspect=a) for a in ds.labels}
    for k in selected.values():
        if k not in ds.splits:
            raise ValueError(f"Missing split {k}")
    _persist(ds, out / "start")
    shutil.copyfile(lock, out / "snapshot.yaml")
    return dict(
        interval=spec.get("interval"),
        aspects=sorted(ds.labels),
        splits=selected,
        proteins=len(ds.proteins.ids),
        ontology=ds.ontology_release(),
        counts={k: ds.splits[k].counts() for k in sorted(set(selected.values()))},
    )


def build(recipe, out, *, cache=None, root=None, trust_plugins=False):
    """Write a new frozen directory. Incomplete builds never replace existing output."""
    spec, base = read_spec(recipe, trust_plugins=trust_plugins)
    if not re.fullmatch("[a-zA-Z0-9_-]+", spec["name"]):
        raise ValueError("Unsafe name")
    path = Path(out).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".build-") as tmp:
        work = Path(tmp)
        dest = work / "result"
        dest.mkdir()
        hashes = {}
        if spec["kind"] == "published":
            report = published(spec, dest, cache)
        elif spec["kind"] == "custom":
            report = _custom(spec, base, work, dest, Path(cache) if cache else data_root() / "features")
        elif spec["kind"] in ("native", "supplied"):
            from .native import build_native

            report = build_native(spec, root, dest, hashes)
        else:
            raise ValueError("Unknown benchmark kind")
        (dest / "recipe.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        files = {}
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                key = str(p.relative_to(dest))
                files[key] = hashes.get(key) or digest(p)
        manifest = dict(version=1, name=spec["name"], kind=spec["kind"], report=report, files=files)
        (dest / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False, default=str) + "\n"
        )
        os.rename(dest, path)
    return manifest


def verify(path):
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    if m["version"] != 1 or "recipe.yaml" not in m["files"]:
        raise ValueError("Invalid manifest")
    actual = {
        str(p.relative_to(path)) for p in path.rglob("*") if p.is_file() and p != path / "manifest.json"
    }
    if actual != m["files"].keys():
        raise ValueError("Benchmark file list changed")
    for name, sha in m["files"].items():
        if digest(path / name) != sha:
            raise ValueError(f"Benchmark checksum mismatch for {name}")
    spec = yaml.safe_load((path / "recipe.yaml").read_text())
    if m["name"] != spec["name"] or m["kind"] != spec["kind"]:
        raise ValueError("Manifest does not describe recipe")
    if m["kind"] == "native":
        from .native import check_inputs

        check_inputs(spec, {key[7:]: sha for key, sha in m["files"].items() if (path / key).is_symlink()})
    if m["kind"] == "custom":
        for point in ("start", "end"):
            folder = path / point
            if not folder.exists():
                continue
            ds = Dataset.load(folder)
            for key, meta in ds.meta["features"].get("views", {}).items():
                if meta["view_type"] == "EmbeddingView":
                    from .views import _digest_view

                    if _digest_view(ds.proteins.views[key], sorted(ds.proteins.ids)) != meta["digest"]:
                        raise ValueError(f"Benchmark feature checksum mismatch for {key}")
    return m
