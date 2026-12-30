"""Load explicitly trusted experiment plugins before validating registered names."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

from .registry import _load_builtin

_LOADED: dict[str, str] = {}


def load_plugins(names, base: Path, *, trust=False) -> dict[str, str]:
    if not isinstance(names, list) or not all(isinstance(x, str) and x for x in names):
        raise ValueError("plugins must be a list of module names or relative Python files")
    if not names:
        return {}
    if not trust:
        raise ValueError("Recipes with plugins execute Python. Review the code and use --trust-plugins.")
    _load_builtin()
    result = {}
    for name in names:
        if name.endswith(".py"):
            path = (base / name).resolve()
            if Path(name).is_absolute() or not path.is_relative_to(base.resolve()):
                raise ValueError("Plugin files must be inside the recipe directory")
            key = "_deepgolab_" + hashlib.sha256(str(path).encode()).hexdigest()
            spec = importlib.util.spec_from_file_location(key, path)
        else:
            if not all(x.isidentifier() for x in name.split(".")):
                raise ValueError(f"Invalid plugin module {name!r}")
            key = name
            spec = importlib.util.find_spec(name)
            if not spec or not spec.origin:
                raise ValueError(f"Plugin {name} not found")
            path = Path(spec.origin)
        code = path.read_bytes()
        sha = hashlib.sha256(code).hexdigest()
        if key in _LOADED and _LOADED[key] != sha:
            raise RuntimeError(f"Plugin {name} changed. Restart Python to reload it.")
        if key not in _LOADED:
            if name.endswith(".py"):
                module = importlib.util.module_from_spec(spec)
                sys.modules[key] = module
                try:
                    exec(compile(code, str(path), "exec"), module.__dict__)
                except BaseException:
                    sys.modules.pop(key, None)
                    raise
            else:
                importlib.import_module(key)
            _LOADED[key] = sha
        result[name] = sha
    return result
