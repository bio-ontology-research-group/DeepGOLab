"""Oracle tests against the reference implementation `cafaeval` (CAFA-evaluator).

`cafaeval` is GPL-3.0; it is used here as a *test oracle only* and installed from PyPI
(``cafaeval==1.3.0``, https://github.com/BioComputingUP/CAFA-evaluator).  No code of it is copied
into deepgolab.  The partial-knowledge variant is the fork
https://github.com/claradepaolis/CAFA-evaluator-PK (commit e386b085e204ccfbd75a4f52c1a8b25987d8b465,
de Paolis Kaluza et al. 2026), cloned into ``work/pk`` by hand; those tests skip if it is absent.

What is compared, to 1e-6:
  * the whole per-threshold table (precision, recall, coverage, ru, mi, and their IA-weighted
    counterparts) of ``cafa_curves``;
  * fmax / wfmax / smin and their thresholds, precision, recall and coverage of ``cafa_eval``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from deepgolab.metrics import cafa_curves, cafa_eval

pytest.importorskip("cafaeval")
from cafaeval.evaluation import cafa_eval as ref_cafa_eval

PK_SRC = Path(__file__).resolve().parents[2] / "work" / "pk" / "src"
TOL = 1e-6


def _ref(obo, data, tmp, *, with_ia: bool, no_orphans: bool, known: bool = False):
    gt, pdir, ia, kn = data.write(tmp)
    kw = {"ia": str(ia) if with_ia else None, "no_orphans": no_orphans, "prop": "max",
          "th_step": 0.01, "n_cpu": 1}
    if known:
        df, best = _ref_pk(str(obo), str(pdir), str(gt), exclude=str(kn), **kw)
    else:
        df, best = ref_cafa_eval(str(obo), str(pdir), str(gt), **kw)
    return df.reset_index(), best


def _ref_pk(*args, **kw):
    """Load the partial-knowledge fork in place of the installed `cafaeval` package."""
    if not PK_SRC.exists():
        pytest.skip("CAFA-evaluator-PK clone not present in work/pk")
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "cafaeval"}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(PK_SRC))
    try:
        spec = importlib.util.find_spec("cafaeval.evaluation")
        if spec is None or PK_SRC.as_posix() not in (spec.origin or ""):
            pytest.skip("could not import the PK fork")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cafaeval.evaluation"] = mod
        spec.loader.exec_module(mod)
        return mod.cafa_eval(*args, **kw)
    finally:
        sys.path.remove(str(PK_SRC))
        for k in list(sys.modules):
            if k.split(".")[0] == "cafaeval":
                del sys.modules[k]
        sys.modules.update(saved)


def _compare_curves(ours, ref, *, with_ia: bool):
    """Compare our per-threshold table with the reference's, row by row."""
    ref_rows = {(r["ns"], round(r["tau"], 10)): r for _, r in ref.iterrows()}
    checked = 0
    for row in ours.iter_rows(named=True):
        key = (row["aspect"], round(row["threshold"], 10))
        if key not in ref_rows:
            # the reference drops rows with zero coverage
            assert row["coverage"] == 0.0, f"{key} missing from the reference but has coverage"
            continue
        r = ref_rows[key]
        assert row["precision"] == pytest.approx(r["pr"], abs=TOL), key
        assert row["recall"] == pytest.approx(r["rc"], abs=TOL), key
        assert row["coverage"] == pytest.approx(r["cov"], abs=TOL), key
        assert row["f"] == pytest.approx(r["f"], abs=TOL), key
        assert row["precision_micro"] == pytest.approx(r["pr_micro"], abs=TOL), key
        if with_ia:
            assert row["wprecision"] == pytest.approx(r["pr_w"], abs=TOL), key
            assert row["wrecall"] == pytest.approx(r["rc_w"], abs=TOL), key
            assert row["wcoverage"] == pytest.approx(r["cov_w"], abs=TOL), key
            assert row["ru"] == pytest.approx(r["ru_w"], abs=TOL), key
            assert row["mi"] == pytest.approx(r["mi_w"], abs=TOL), key
            assert row["s"] == pytest.approx(r["s_w"], abs=TOL), key
        else:
            assert row["ru"] == pytest.approx(r["ru"], abs=TOL), key
            assert row["mi"] == pytest.approx(r["mi"], abs=TOL), key
            assert row["s"] == pytest.approx(r["s"], abs=TOL), key
        checked += 1
    assert checked > 100, "almost nothing was compared"


def _compare_best(ours, ref_df, *, with_ia: bool):
    """fmax / wfmax / smin, computed from the reference's own table the way it does it."""
    ref_df = ref_df[ref_df["cov"] > 0]
    for row in ours.iter_rows(named=True):
        g = ref_df[ref_df["ns"] == row["aspect"]].reset_index(drop=True)
        i = int(g["f"].idxmax())
        assert row["fmax"] == pytest.approx(g.loc[i, "f"], abs=TOL), row["aspect"]
        assert row["fmax_threshold"] == pytest.approx(g.loc[i, "tau"], abs=TOL)
        assert row["precision"] == pytest.approx(g.loc[i, "pr"], abs=TOL)
        assert row["recall"] == pytest.approx(g.loc[i, "rc"], abs=TOL)
        assert row["coverage"] == pytest.approx(g.loc[i, "cov"], abs=TOL)
        assert row["cov_max"] == pytest.approx(g["cov"].max(), abs=TOL)
        s_col, i_s = ("s_w", None) if with_ia else ("s", None)
        i_s = int(g[s_col].idxmin())
        assert row["smin"] == pytest.approx(g.loc[i_s, s_col], abs=TOL), row["aspect"]
        assert row["smin_threshold"] == pytest.approx(g.loc[i_s, "tau"], abs=TOL)
        if with_ia:
            i_w = int(g["f_w"].idxmax())
            assert row["wfmax"] == pytest.approx(g.loc[i_w, "f_w"], abs=TOL)
            assert row["wfmax_threshold"] == pytest.approx(g.loc[i_w, "tau"], abs=TOL)


# ---------------------------------------------------------------------------------------------
# fixture ontology, 2000 proteins
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("with_ia", [False, True])
@pytest.mark.parametrize("no_orphans", [True, False])
def test_matches_cafaeval(synth_ont, synth_data, tmp_path, with_ia, no_orphans):
    ref, _best = _ref(synth_ont.path, synth_data, tmp_path, with_ia=with_ia, no_orphans=no_orphans)
    kw = {
        "ia": synth_data.ia if with_ia else None,
        "ia_terms": synth_data.space,
        "exclude_roots": no_orphans,
        "thresholds": np.arange(0.01, 1.00, 0.01),
    }
    ours = cafa_curves(synth_data.pred, synth_data.truth, synth_ont, **kw)
    _compare_curves(ours, ref, with_ia=with_ia)
    best = cafa_eval(synth_data.pred, synth_data.truth, synth_ont, **kw)
    _compare_best(best, ref, with_ia=with_ia)


@pytest.mark.parametrize("with_ia", [False, True])
def test_matches_cafaeval_partial_knowledge(synth_ont, tmp_path, with_ia):
    from metrics_conftest import Synthetic

    data = Synthetic(synth_ont, n_proteins=500, seed=7, n_known=3)
    ref, _best = _ref(synth_ont.path, data, tmp_path, with_ia=with_ia, no_orphans=True, known=True)
    ours = cafa_curves(
        data.pred, data.truth, synth_ont, exclude_roots=True, known=data.known,
        ia=data.ia if with_ia else None, ia_terms=data.space,
        thresholds=np.arange(0.01, 1.00, 0.01),
    )
    _compare_curves(ours, ref, with_ia=with_ia)


# ---------------------------------------------------------------------------------------------
# real GO
# ---------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("with_ia", [False, True])
def test_matches_cafaeval_go_basic(go_basic, tmp_path, with_ia):
    from metrics_conftest import Synthetic

    data = Synthetic(go_basic, n_proteins=2000, seed=23, n_pred=(5, 30))
    ref, _best = _ref(go_basic.path, data, tmp_path, with_ia=with_ia, no_orphans=True)
    kw = {
        "ia": data.ia if with_ia else None,
        "ia_terms": data.space,
        "exclude_roots": True,
        "thresholds": np.arange(0.01, 1.00, 0.01),
    }
    ours = cafa_curves(data.pred, data.truth, go_basic, **kw)
    _compare_curves(ours, ref, with_ia=with_ia)
    best = cafa_eval(data.pred, data.truth, go_basic, **kw)
    _compare_best(best, ref, with_ia=with_ia)
