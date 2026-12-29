"""Score final outputs with a method's protocol. No fitting, tuning or automatic target claims."""

import argparse
import json
from pathlib import Path

import numpy as np
from deepgolab.ontology import Ontology
from deepgolab.replay import ScoreRecipe
from deepgolab.types import ProteinTermMatrix

RECIPES = Path(__file__).resolve().parents[1] / "recipes/benchmarks/scores.yaml"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method")
    p.add_argument("predictions", type=Path)
    p.add_argument("truth", type=Path)
    p.add_argument("--obo", type=Path)
    p.add_argument("--relations", nargs="+", default=["is_a", "part_of"])
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    spec = ScoreRecipe.load(RECIPES, args.method)
    ontology = Ontology.load(args.obo, relations=args.relations) if args.obo else None
    options = {}
    if args.weights:
        with np.load(args.weights) as w:
            options.update(ia=w["ia"], ia_terms=w["terms"])
    print(
        json.dumps(
            spec.score(
                ProteinTermMatrix.load(args.predictions),
                ProteinTermMatrix.load(args.truth),
                ontology,
                **options,
            ),
            indent=2,
            allow_nan=False,
        )
    )
