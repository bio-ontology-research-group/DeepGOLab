"""Locate the versioned benchmark definitions for source and wheel installations."""
from pathlib import Path


def root():
    source = Path(__file__).resolve().parents[2]
    for candidate in (source, Path.cwd().resolve()):
        if (candidate / "reproductions/catalog.yaml").is_file() and (
            candidate / "python/deepgolab/reproduce.py"
        ).is_file():
            return candidate
    return source


ROOT = root()
