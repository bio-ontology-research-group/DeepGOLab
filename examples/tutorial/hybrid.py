"""Turn the CAFA3 baselines into a validated DeepGOPlus recipe without fitting a model."""

import argparse
from pathlib import Path

import yaml
from deepgolab.recipe import Recipe

RECIPES = Path(__file__).resolve().parents[2] / "recipes"


def assemble():
    recipe = yaml.safe_load((RECIPES / "deepgoplus_cafa3_baselines.yaml").read_text())
    recipe["name"] = "tutorial_deepgoplus"
    recipe["description"] = "DeepGOCNN and DiamondScore on the original CAFA3 split."

    # Keep the archived test search. Validation hits may only transfer from training rows.
    transfer = next(p for p in recipe["predictors"] if p["id"] == "diamond_score")
    transfer["valid_fit_folds"] = ["train"]
    cnn = {
        "id": "deepgocnn",
        "name": "neural",
        "fit_scope": "dataset",
        "fit_folds": ["train"],
        "terms": "paper",
        "params": {
            "featurizer": {"name": "onehot", "preset": "deepgoplus"},
            "encoder": {"name": "deepgocnn", "preset": "deepgoplus"},
            "scorer": {"name": "flat", "init": "glorot_uniform"},
            "loss": "bce",
            "floor": 0.01,
            "trainer": {
                "epochs": 12,
                "batch_size": 32,
                "lr": 0.0003,
                "optimizer": "adam",
                "eps": 1e-7,
                "early_stopping": {"metric": "val_loss", "patience": 6},
                "seed": 0,
                "device": "auto",
                "num_workers": 4,
            },
        },
    }
    recipe["predictors"] = [transfer, cnn]
    recipe["combiner"] = {
        "id": "deepgoplus",
        "name": "weighted_sum",
        "components": ["diamond_score", "deepgocnn"],
        "params": {"grid": [i / 100 for i in range(40, 70)]},
    }

    # A joint CNN may reach ancestors outside a single GO branch.
    recipe["postprocess"] = [{"name": "propagate", "params": {"mode": "max", "full": True}}]
    metric = next(m for m in recipe["metrics"] if m["name"] == "deepgo_eval")
    metric["params"]["joint_zero_from"] = "deepgocnn"

    # Keep the target values and their sources separate from the model definition.
    reference = yaml.safe_load((RECIPES / "deepgoplus_cafa3.yaml").read_text())
    recipe["targets"] = reference["targets"]
    for key in set(reference) | set(recipe):
        if key not in {"name", "description"} and recipe.get(key) != reference.get(key):
            raise ValueError(f"Rebuilt recipe differs from the reference in {key}")
    return recipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New YAML file")
    out = parser.parse_args().out
    text = yaml.safe_dump(assemble(), sort_keys=False)
    validated = Recipe.parse(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        f.write(text)
    print(f"Validated {out} with {len(validated.targets)} targets. No training or scoring performed.")
