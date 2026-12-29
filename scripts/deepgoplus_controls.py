"""Generate CAFA3 comparisons from the unchanged baseline, sharing targets and selection rules."""
from pathlib import Path

import yaml


def controls():
    path = Path(__file__).resolve().parents[1] / "recipes" / "deepgoplus_cafa3.yaml"
    for arm in ("order", "keras_adam", "keras"):
        recipe = yaml.safe_load(path.read_text())
        recipe["name"] = "deepgoplus_cafa3_" + arm
        recipe["description"] = (
            f"CAFA3 control {arm}. Use the 2019 fixed training order. "
            "The second and third controls also use TF 1.12 Adam. "
            "The third adds Keras truncated Glorot initialization. "
            "Select by validation loss only. " + recipe["description"]
        )
        recipe["dataset"] = {"name": recipe["dataset"], "params": {"published_order": True}}
        params = next(p for p in recipe["predictors"] if p["id"] == "deepgocnn")["params"]
        params["trainer"]["shuffle"] = False
        if arm != "order":
            params["trainer"]["optimizer"] = "keras_adam"
        if arm == "keras":
            params["encoder"]["init"] = "keras_glorot_normal"
        yield arm, recipe


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for arm, config in controls():
        (out / f"{arm}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
