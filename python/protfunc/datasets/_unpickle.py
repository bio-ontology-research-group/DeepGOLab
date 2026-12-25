"""Restricted unpickling of the pandas/numpy pickles that published datasets ship.

Pickles from the internet can execute arbitrary code when loaded. The DeepGO family publishes its
datasets as pandas pickles, so they cannot be avoided, but they can be loaded safely: `Unpickler` below
resolves a global (``module.name``) only if it is on an allow-list of pure *reconstruction* functions and
classes of numpy and pandas (no ``os``, ``subprocess``, ``builtins.eval``, ``numpy.load`` ...). Everything
else raises `UnsafePickleError` before anything is called. `persistent_load` is refused, too.

`scan_globals` lists the globals a pickle asks for without running any of them (all are replaced by an
inert stand-in), which is how the allow-list was derived from the real files (see docs/datasets.md).

The allow-list can be extended per call (`extra`) when a new pandas/numpy version renames a module.
Residual risk: the allowed pandas/numpy reconstructors receive attacker-chosen *data* (e.g. a malformed
BlockManager state) and could crash or exhaust memory; they cannot import or call other code. Use on
files whose sha256 is pinned in a Snapshot, never on arbitrary uploads.
"""
from __future__ import annotations

import contextlib
import io
import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO

# module -> allowed names. Only constructors / reconstruction helpers and plain value types.
ALLOWED_GLOBALS: dict[str, frozenset[str]] = {
    "builtins": frozenset({"set", "frozenset", "bytearray", "slice", "range", "complex", "object", "list", "dict", "tuple"}),
    "collections": frozenset({"OrderedDict", "defaultdict"}),
    "copyreg": frozenset({"_reconstructor"}),
    "functools": frozenset({"partial"}),  # pandas pickles blocks as partial(new_block, ndim=2); the wrapped callable is itself checked
    "datetime": frozenset({"datetime", "date", "timedelta", "timezone"}),
    "_codecs": frozenset({"encode"}),  # bytes written by protocol 2 pickles: _codecs.encode(str, "latin1")
    "numpy": frozenset({"ndarray", "dtype", "bool_", "int8", "int16", "int32", "int64", "uint8", "uint16",
                        "uint32", "uint64", "float16", "float32", "float64", "str_", "bytes_", "object_"}),
    "numpy.core.multiarray": frozenset({"_reconstruct", "scalar"}),
    "numpy.core._multiarray_umath": frozenset({"_reconstruct", "scalar"}),
    "numpy._core._multiarray_umath": frozenset({"_reconstruct", "scalar"}),
    "numpy._core.multiarray": frozenset({"_reconstruct", "scalar"}),
    "numpy.core.numeric": frozenset({"_frombuffer"}),
    "numpy._core.numeric": frozenset({"_frombuffer"}),
    "numpy.dtypes": frozenset({"Int64DType", "Float32DType", "Float64DType", "ObjectDType", "BoolDType",
                               "Int32DType", "UInt8DType", "StrDType", "BytesDType"}),
    "pandas": frozenset({"DataFrame", "Series", "Index", "RangeIndex"}),  # public paths, written by pandas >= 2
    "pandas.core.frame": frozenset({"DataFrame"}),
    "pandas.core.series": frozenset({"Series"}),
    "pandas.core.internals": frozenset({"BlockManager", "SingleBlockManager"}),
    "pandas.core.internals.managers": frozenset({"BlockManager", "SingleBlockManager"}),
    "pandas.core.internals.blocks": frozenset({"new_block", "Block", "ObjectBlock", "NumericBlock",
                                               "IntBlock", "FloatBlock", "BoolBlock", "ExtensionBlock"}),
    "pandas._libs.internals": frozenset({"_unpickle_block", "BlockPlacement"}),
    "pandas.core.indexes.base": frozenset({"Index", "_new_Index"}),
    "pandas.core.indexes.range": frozenset({"RangeIndex"}),
    "pandas.core.indexes.numeric": frozenset({"Int64Index", "Float64Index", "UInt64Index"}),
    "pandas.core.indexes.multi": frozenset({"MultiIndex"}),
    "pandas.core.indexes.datetimes": frozenset({"DatetimeIndex", "_new_DatetimeIndex"}),
    "pandas.core.arrays.categorical": frozenset({"Categorical"}),
    "pandas._libs.arrays": frozenset({"NDArrayBacked"}),
    "pandas._libs.tslibs.timestamps": frozenset({"Timestamp", "_unpickle_timestamp"}),
    "pandas._libs.tslibs.timedeltas": frozenset({"Timedelta"}),
    "pandas._libs.tslibs.timezones": frozenset({"tz_standardize"}),
    "pandas._libs.tslibs.offsets": frozenset({"Day"}),
}


# Classes that newer pandas removed; the pickles are mapped to the current equivalent (still allow-listed
# by their OLD name, so the check is on what the file asks for, not on what it gets).
RENAMED: dict[tuple[str, str], tuple[str, str]] = {
    # pandas <= 1.3 pickled blocks via new_block(values, placement=slice, ndim); current pandas reads them via
    # _unpickle_block (this is the same re-routing pandas.compat.pickle_compat does for read_pickle)
    ("pandas.core.internals.blocks", "new_block"): ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.indexes.numeric", "Int64Index"): ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.numeric", "Float64Index"): ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.numeric", "UInt64Index"): ("pandas.core.indexes.base", "Index"),
}


class UnsafePickleError(pickle.UnpicklingError):
    """The pickle references a global that is not on the allow-list."""


class Unpickler(pickle.Unpickler):
    def __init__(self, file: BinaryIO, extra: dict[str, Iterable[str]] | None = None, **kw):
        super().__init__(file, **kw)
        self.allowed = {m: set(n) for m, n in ALLOWED_GLOBALS.items()}
        for m, names in (extra or {}).items():
            self.allowed.setdefault(m, set()).update(names)

    def find_class(self, module: str, name: str) -> Any:
        if name not in self.allowed.get(module, ()):
            raise UnsafePickleError(f"global {module}.{name} is not allow-listed; refusing to unpickle")
        module, name = RENAMED.get((module, name), (module, name))
        return super().find_class(module, name)

    def persistent_load(self, pid):
        raise UnsafePickleError("persistent ids are not supported")


def restricted_load(path_or_file: str | Path | BinaryIO, extra: dict[str, Iterable[str]] | None = None) -> Any:
    """Unpickle a file with the allow-list above. Never use plain `pickle.load` on downloaded files."""
    if isinstance(path_or_file, (str, Path)):
        with open(path_or_file, "rb") as f:
            return Unpickler(io.BufferedReader(f), extra).load()
    return Unpickler(path_or_file, extra).load()


def restricted_loads(data: bytes, extra: dict[str, Iterable[str]] | None = None) -> Any:
    return Unpickler(io.BytesIO(data), extra).load()


class _Inert:
    """Stand-in for every global in `scan_globals`: swallows construction, calls and state."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Inert()

    def __setstate__(self, state):
        pass

    def __reduce__(self):  # pragma: no cover
        return (_Inert, ())


class _Scanner(pickle.Unpickler):
    def __init__(self, f):
        super().__init__(f)
        self.seen: set[tuple[str, str]] = set()

    def find_class(self, module, name):
        self.seen.add((module, name))
        return _Inert

    def persistent_load(self, pid):
        return _Inert()


def scan_globals(path_or_file: str | Path | BinaryIO) -> set[tuple[str, str]]:
    """The set of (module, name) globals a pickle references. Nothing from the pickle is executed."""
    if isinstance(path_or_file, (str, Path)):
        with open(path_or_file, "rb") as f:
            return _scan(io.BufferedReader(f))
    return _scan(path_or_file)


def _scan(f: BinaryIO) -> set[tuple[str, str]]:
    s = _Scanner(f)
    # an inert stand-in may break a later opcode; the globals seen up to then are still the answer
    with contextlib.suppress(Exception):
        s.load()
    return s.seen
