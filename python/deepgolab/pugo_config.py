"""Keep the benchmark declaration separate from older serialized training parameters."""


def validate_config(saved, recipe):
    if saved == recipe:
        return recipe
    if not isinstance(saved, dict) or recipe.get("benchmark") != "pugo-similarity":
        raise ValueError("Invalid PU-GO benchmark")
    if {"benchmark": "pugo-similarity", **saved} != recipe:
        raise ValueError("PU-GO training settings differ from the recipe")
    return recipe
