"""Build DeepGOZero with mOWL and score a held-out class without fitting the model."""

import argparse
import hashlib
import os
import tarfile
from pathlib import Path

import torch
import yaml
from deepgolab.recipe import Recipe
from deepgolab.registry import build
from deepgolab.types import TermSpace

ROOT = Path(__file__).resolve().parents[2]


def assemble(zero_shot=False):
    """Keep the DeepGOZero data and encoder. Replace the ontology component."""
    suffix = "_zeroshot" if zero_shot else ""
    source = ROOT / "recipes" / f"deepgozero_swissprot{suffix}.yaml"
    recipe = yaml.safe_load(source.read_text())
    recipe["name"] = "deepgozero_mowl" + suffix
    recipe["description"] = "DeepGOZero with the mOWL ELEm objective on the original Swiss-Prot split."
    recipe.pop("targets")  # The embedding objective differs from the historical implementation.
    model = next(p for p in recipe["predictors"] if p["name"] in ("neural", "neural_zero_shot"))
    params = model["params"]
    params["scorer"]["name"] = "mowl_elem"
    params["trainer"]["num_workers"] = 0  # Avoid forking a JVM.
    return recipe, params


def prepare_axioms(snapshot, scorer):
    """The historical snapshot unpacks the tables but leaves go.norm in the archive."""
    path = Path(os.path.expandvars(scorer["axioms"]))
    if path.exists():
        return  # read_axioms checks the existing file against the recipe hash.
    with tarfile.open(snapshot.archive_path("data"), "r|gz") as archive:
        for member in archive:
            if member.name == "data/go.norm" and member.isfile():
                contents = archive.extractfile(member).read()
                if hashlib.sha256(contents).hexdigest() != scorer["axioms_sha256"]:
                    raise ValueError("Unexpected DeepGOZero go.norm checksum")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(contents)
                return
    raise FileNotFoundError("Missing data/go.norm in the DeepGOZero archive")


@torch.no_grad()
def check(params, archive=False):
    """Connect the actual domain encoder and scorer. These are untrained shape checks."""
    from deepgolab.nn.predictor import Net

    scorer = dict(params["scorer"])
    ontology = None
    shape = params["featurizer"]["shape"]
    x = torch.zeros(2, *shape)
    if archive:
        from deepgolab.datasets._convert import frame_columns
        from deepgolab.ontology import Ontology
        from deepgolab.snapshot import Snapshot

        if not os.environ.get("PROTFUNC_DATA"):
            raise ValueError("Set PROTFUNC_DATA to the directory holding the DeepGOZero snapshot")
        snapshot = Snapshot.load(ROOT / "snapshots/deepgozero_swissprot.yaml")
        prepare_axioms(snapshot, scorer)
        root = snapshot.path("data") / "data" / "mf"
        ontology = Ontology.load(root.parent / "go.obo")
        # Match each test protein's domains to the archived feature columns.
        vocab = frame_columns(root / "interpros.pkl")["interpros"]
        columns = {v: i for i, v in enumerate(vocab)}
        if len(columns) != shape[0] or len(vocab) != shape[0]:
            raise ValueError("InterPro vocabulary differs from the recipe")
        rows = frame_columns(root / "test_data.pkl", columns=["interpros"])["interpros"]
        for i, domains in enumerate(rows[:2]):
            x[i, [columns[d] for d in domains if d in columns]] = 1
        print("Matched domains per protein", x.sum(dim=1).int().tolist())
        raw = frame_columns(root / "terms.pkl")["gos"]
        # Use the same primary identifiers as the published recipe runner.
        terms = [t for t in raw if ontology.resolve(t) == t]
        print(f"MF vocabulary: {len(terms)} primary terms from {len(raw)} archived identifiers")
        held = [t for t in params["hold_out"] if t in terms]
        space = TermSpace(ontology.release_id, [t for t in terms if t not in held])
    else:
        # Three artificial classes. Only the first two have supervised output columns.
        x[0, 0] = x[1, 1] = 1
        space = TermSpace("toy", ["GO:0000001", "GO:0000002"])
        held = ["GO:0000003"]
        scorer = {"name": "mowl_elem", "axioms": Path(__file__).with_name("toy.norm")}
    torch.manual_seed(0)
    encoder = build("encoder", params["encoder"], input_shape=tuple(shape))
    head = build("scorer", scorer, in_dim=encoder.out_dim, terms=space, ontology=ontology)
    net = Net(encoder, head).eval()
    proteins = net.encoder(x)
    seen = head(proteins)
    index = head.axioms.class_index()
    held_ids = torch.tensor([index[t] for t in held], dtype=torch.long)
    unseen = head.score_classes(proteins, held_ids)
    penalty = net.regularizer()
    if not held or not all(torch.isfinite(v).all() for v in (seen, unseen, penalty)):
        raise ValueError("Invalid zero-shot demonstration")
    print(f"Domain inputs {tuple(x.shape)} -> protein vectors {tuple(proteins.shape)}")
    print(f"Supervised logits {tuple(seen.shape)}, held-out logits {tuple(unseen.shape)}")
    print("Axiom counts", {form: len(getattr(head, form)) for form in head.forms})
    print("Untrained model. No accuracy estimate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for two recipes")
    parser.add_argument("--archive", action="store_true", help="Use the prepared MF vocabulary and GO axioms")
    args = parser.parse_args()
    standard, _ = assemble()
    zero, params = assemble(zero_shot=True)
    for recipe in (standard, zero):
        Recipe.parse(yaml.safe_dump(recipe))
    check(params, archive=args.archive)
    args.out.mkdir(parents=True, exist_ok=False)
    for recipe in (standard, zero):
        path = args.out / (recipe["name"] + ".yaml")
        path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        print(path)
