"""Fixtures for the end-to-end recipe tests: the synthetic dataset and a throw-away cache."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import mini_dataset  # noqa: E402,F401  (registers the `mini_go` and `mini_mixed` dataset builders)


@pytest.fixture
def cache_root(tmp_path: Path) -> Path:
    """A per-test cache directory, so a test never reads or writes $PROTFUNC_DATA/cache."""
    return tmp_path / "cache"


# Several test areas have a `conftest.py`; pytest imports them all under the module name
# `conftest`, so `from conftest import ...` in a test file can pick up another area's module.
# The tests of this area therefore import `integration_conftest`, which is this module.
sys.modules["integration_conftest"] = sys.modules[__name__]
