import io
import os
import pickle

import pytest

pd = pytest.importorskip("pandas")

from deepgolab.datasets._unpickle import UnsafePickleError, restricted_load, restricted_loads, scan_globals


def test_reads_benign_pandas_pickle(tmp_path):
    # the same shape as the DeepGO files: object columns holding str, set and list values
    # (object dtype and an object column index, as in files written by pandas 1.x; pandas 3's default string
    # dtype would pull pyarrow classes into the pickle and is deliberately not allow-listed)
    df = pd.DataFrame({"proteins": ["P1", "P2"], "sequences": ["MKV", "MA"], "annotations": [{"GO:1", "GO:2"}, set()],
                       "n": [3, 4]}, dtype=object)
    df.columns = pd.Index(list(df.columns), dtype=object)
    p = tmp_path / "x.pkl"
    df.to_pickle(p)
    out = restricted_load(p)
    assert out["proteins"].tolist() == ["P1", "P2"]
    assert out["annotations"].tolist() == [{"GO:1", "GO:2"}, set()]
    assert out["n"].tolist() == [3, 4]
    assert any(m.startswith("pandas") and n == "DataFrame" for m, n in scan_globals(p))


class Evil:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))  # would create a directory if executed


def test_refuses_non_allow_listed_global_and_does_not_run_it(tmp_path):
    marker = str(tmp_path / "pwned")
    blob = pickle.dumps(Evil(marker))
    with pytest.raises(UnsafePickleError, match="posix.mkdir|os.mkdir"):
        restricted_loads(blob)
    assert not os.path.exists(marker)
    # the scanner lists the global without executing it
    assert scan_globals(io.BytesIO(blob)) and not os.path.exists(marker)


@pytest.mark.parametrize("call", [("builtins", "eval"), ("builtins", "exec"), ("os", "system"), ("subprocess", "Popen"),
                                  ("numpy", "load"), ("pickle", "loads")])
def test_dangerous_globals_refused(call):
    mod, name = call
    # protocol 0 GLOBAL opcode: c<module>\n<name>\n, then a call with an empty tuple
    blob = f"c{mod}\n{name}\n(tR.".encode()
    with pytest.raises(UnsafePickleError):
        restricted_loads(blob)


def test_extra_allow_list_is_explicit():
    blob = pickle.dumps(__import__("fractions").Fraction(1, 3))
    with pytest.raises(UnsafePickleError):
        restricted_loads(blob)
    assert restricted_loads(blob, extra={"fractions": ["Fraction"]}) == __import__("fractions").Fraction(1, 3)
