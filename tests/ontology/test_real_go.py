"""Real GO releases (downloaded once into $PROTFUNC_DATA/ontology, not committed).

Expected values come from an independent pure-Python OBO reader and BFS closure written here, and
for information accretion from the CAFA reference script ia.py (github.com/claradepaolis/
InformationAccretion) if a copy is found in work/ or at $PROTFUNC_IA_REFERENCE.
"""
import os
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from deepgolab.ontology import Ontology, rebase_map
from deepgolab.types import ProteinTermMatrix, TermSpace

pytestmark = pytest.mark.slow

DATA = Path(os.environ.get("PROTFUNC_DATA", "~/.cache/protfunc")).expanduser() / "ontology"
BASE = "https://release.geneontology.org"
FILES = {
    "2010": ("go_2010-01-01.obo", f"{BASE}/2010-01-01/ontology/go.obo"),  # no go-basic in 2010
    "2016": ("go-basic_2016-06-01.obo", f"{BASE}/2016-06-01/ontology/go-basic.obo"),
    "2026": ("go-basic_2026-08-05.obo", f"{BASE}/2026-08-05/ontology/go-basic.obo"),
}


def fetch(key: str) -> Path:
    name, url = FILES[key]
    path = DATA / name
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(url, path.with_suffix(".part"))
        except OSError as e:
            pytest.skip(f"cannot download {url}: {e}")
        path.with_suffix(".part").rename(path)
    return path


def reference_parents(path: Path) -> dict[str, list[str]]:
    """Non-obsolete term -> is_a/part_of parents."""
    terms = {}
    for stanza in path.read_text().split("\n[")[1:]:
        if not stanza.startswith("Term]") or "\nis_obsolete: true" in stanza:
            continue
        tid = re.search(r"^id: (\S+)", stanza, re.MULTILINE).group(1)
        terms[tid] = re.findall(r"^(?:is_a:|relationship: part_of) (GO:\d+)", stanza, re.MULTILINE)
    return terms


def bfs(parents, start):
    seen, todo = {start}, [start]
    while todo:
        for p in parents.get(todo.pop(), []):
            if p in parents and p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


@pytest.mark.parametrize("key", list(FILES))
def test_closure_against_bfs(key):
    path = fetch(key)
    # the 2010 file has no `ontology:` header, so the name must be given
    onto = Ontology.load(path, name="go")
    assert re.fullmatch(r"go:(\d{4}-\d{2}-\d{2}):[0-9a-f]{8}", onto.release_id), onto.release_id
    ref = reference_parents(path)
    assert onto.terms.tolist() == sorted(ref)
    children: dict[str, list[str]] = {}
    for t, ps in ref.items():
        for p in ps:
            children.setdefault(p, []).append(t)
    children = {t: children.get(t, []) for t in ref}
    closure = onto.closure()
    index = {t: i for i, t in enumerate(onto.terms)}
    for t in random.Random(0).sample(sorted(ref), 500):
        expected = bfs(ref, t)
        assert onto.ancestors(t) == expected, t
        assert set(onto.terms[closure[index[t]].indices]) == expected, t
        assert onto.descendants(t) == bfs(children, t), t
    assert set(onto.namespaces().values()) == {"GO:0003674", "GO:0005575", "GO:0008150"}


def test_release_ids_and_gzip(tmp_path):
    import gzip

    path = fetch("2016")
    onto = Ontology.load(path)
    assert onto.release_id.startswith("go:2016-05-31:")
    gz = tmp_path / "go-basic.obo.gz"
    gz.write_bytes(gzip.compress(path.read_bytes(), 1))
    packed = Ontology.load(gz)
    assert packed.terms.tolist() == onto.terms.tolist()
    assert packed.release_id.startswith("go:2016-05-31:")


@pytest.mark.parametrize("lift", [False, True])
def test_rebase_real(lift):
    old, new = Ontology.load(fetch("2016")), Ontology.load(fetch("2026"))
    rb = rebase_map(old, new, lift=lift)
    counts = rb.counts()
    print(f"\n2016->2026 lift={lift}: {counts}")
    assert sum(counts.values()) == len(old.terms)
    assert rb.table["old_term"].n_unique() == len(old.terms)
    live = set(new.terms)
    assert set(rb.table["new_term"].drop_nulls()) <= live
    assert counts["dropped_missing"] == 0  # GO keeps every id, as term or alt_id
    ref = reference_parents(fetch("2026"))
    assert counts["same"] == sum(t in ref for t in old.terms)
    if lift:
        assert rb.table["new_term"].null_count() == 0


def reference_script() -> Path:
    here = Path(__file__).parents[2] / "work" / "InformationAccretion" / "ia.py"
    path = Path(os.environ.get("PROTFUNC_IA_REFERENCE", here))
    if not path.exists():
        pytest.skip("reference ia.py not available")
    pytest.importorskip("obonet")
    pytest.importorskip("pandas")
    return path


def test_information_accretion_against_ia_py(tmp_path):
    script = reference_script()
    path = fetch("2026")
    onto = Ontology.load(path)
    rng = random.Random(1)
    terms = onto.terms.tolist()
    pool = rng.sample(terms, 3000)  # a restricted pool so that many terms get several proteins
    rows = [(f"p{i}", t) for i in range(1500) for t in rng.sample(pool, rng.randint(1, 8))]
    annot = tmp_path / "terms.tsv"
    annot.write_text("EntryID\tterm\n" + "".join(f"{p}\t{t}\n" for p, t in rows))
    out = tmp_path / "IA.txt"
    subprocess.run(
        [sys.executable, "-I", str(script), "-a", str(annot), "-g", str(path), "-o", str(out), "--prop"],
        check=True, capture_output=True,
    )
    expected = {line.split("\t")[0]: float(line.split("\t")[1]) for line in out.read_text().splitlines()}
    assert set(expected) == set(terms)
    proteins = [f"p{i}" for i in range(1500)]
    labels = ProteinTermMatrix.from_triples(
        proteins, onto.term_space(), [(p, t, 1.0) for p, t in rows], kind="labels"
    )
    want = np.array([expected[t] for t in terms])
    np.testing.assert_allclose(onto.information_accretion(labels), want, atol=1e-9)
    assert (want > 0).sum() > 1000


def test_propagate_against_bfs():
    path = fetch("2026")
    onto, ref = Ontology.load(path), reference_parents(path)
    rng = random.Random(2)
    columns = rng.sample(onto.terms.tolist(), 5000)  # a subset in random order
    space = TermSpace(onto.release_id, columns)
    n = 1500  # several of the parallel chunks
    rows = [(f"p{i}", t, rng.random()) for i in range(n) for t in rng.sample(columns, 20)]
    m = ProteinTermMatrix.from_triples([f"p{i}" for i in range(n)], space, rows)
    wanted = set(columns)
    for full in (False, True):
        expected: dict[tuple[str, str], float] = {}
        for p, t, v in m.triples():
            for a in bfs(ref, t):
                if full or a in wanted:
                    expected[p, a] = max(v, expected.get((p, a), 0.0))
        got = {(p, t): v for p, t, v in onto.propagate(m, full=full).triples()}
        assert got == expected
