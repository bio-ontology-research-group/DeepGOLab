//! Python bindings for the `pf-metrics` crate. Owned by the "metrics" work package.
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray,
};
use pf_metrics::{CsrView, SweepParams, K, resample_sum, sweep, sweep_per_protein};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Borrowed numpy arrays of one CSR matrix.
type CsrArgs<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f32>,
);

struct Held<'py> {
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
}

impl<'py> Held<'py> {
    fn new(a: CsrArgs<'py>) -> PyResult<Self> {
        Ok(Held { indptr: a.0, indices: a.1, data: a.2 })
    }
    fn view(&self) -> PyResult<CsrView<'_>> {
        Ok(CsrView {
            indptr: self.indptr.as_slice()?,
            indices: self.indices.as_slice()?,
            data: self.data.as_slice()?,
        })
    }
}

fn params<'a>(
    col_aspect: &'a [i32],
    col_aspect_full: &'a [i32],
    weights: Option<&'a [f64]>,
    thresholds: &'a [f64],
    n_aspects: usize,
    gate: u8,
) -> PyResult<SweepParams<'a>> {
    if col_aspect.len() != col_aspect_full.len() {
        return Err(PyValueError::new_err("col_aspect and col_aspect_full differ in length"));
    }
    if weights.is_some_and(|w| w.len() != col_aspect.len()) {
        return Err(PyValueError::new_err("weights must have one entry per column"));
    }
    if thresholds.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err("thresholds must be sorted ascending"));
    }
    Ok(SweepParams { col_aspect, col_aspect_full, weights, thresholds, n_aspects, gate })
}

type SweepRet = (Py<PyArray2<f64>>, Py<PyArray1<i64>>, Py<PyArray1<i64>>);
type PerProteinRet = (Py<PyArray2<f64>>, Py<PyArray1<i64>>);

/// Sweep the threshold grid and return `(stats[n_aspects, n_tau, 6], n_gt_any, n_gt_toi)`.
///
/// `stats` columns are `n, tp, fp, fn, pr, rc` (see the `pf-metrics` crate docs).
#[pyfunction]
#[pyo3(signature = (pred, truth, known, col_aspect, col_aspect_full, weights, thresholds,
                    n_aspects, gate))]
#[allow(clippy::too_many_arguments)]
fn sweep_py<'py>(
    py: Python<'py>,
    pred: CsrArgs<'py>,
    truth: CsrArgs<'py>,
    known: Option<CsrArgs<'py>>,
    col_aspect: PyReadonlyArray1<'py, i32>,
    col_aspect_full: PyReadonlyArray1<'py, i32>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    thresholds: PyReadonlyArray1<'py, f64>,
    n_aspects: usize,
    gate: u8,
) -> PyResult<SweepRet> {
    let ph = Held::new(pred)?;
    let th = Held::new(truth)?;
    let kh = match known {
        Some(k) => Some(Held::new(k)?),
        None => None,
    };
    let ca = col_aspect.as_slice()?;
    let caf = col_aspect_full.as_slice()?;
    let w = match &weights {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let tau = thresholds.as_slice()?;
    let p = params(ca, caf, w, tau, n_aspects, gate)?;
    let pv = ph.view()?;
    let tv = th.view()?;
    let kv = match &kh {
        Some(k) => Some(k.view()?),
        None => None,
    };
    let out = py.detach(|| sweep(&pv, &tv, kv.as_ref(), &p));
    let n_tau = tau.len();
    let stats = PyArray1::from_slice(py, &out.stats).reshape([n_aspects * n_tau, K])?;
    Ok((
        stats.unbind(),
        PyArray1::from_slice(py, &out.n_gt_any).unbind(),
        PyArray1::from_slice(py, &out.n_gt_toi).unbind(),
    ))
}

/// Per-protein sufficient statistics of one aspect, for the bootstrap.
///
/// Returns `(stats[n_sel, n_tau * 6], selected_protein_rows)`.
#[pyfunction]
#[pyo3(signature = (pred, truth, known, col_aspect, col_aspect_full, weights, thresholds,
                    n_aspects, gate, aspect))]
#[allow(clippy::too_many_arguments)]
fn sweep_per_protein_py<'py>(
    py: Python<'py>,
    pred: CsrArgs<'py>,
    truth: CsrArgs<'py>,
    known: Option<CsrArgs<'py>>,
    col_aspect: PyReadonlyArray1<'py, i32>,
    col_aspect_full: PyReadonlyArray1<'py, i32>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    thresholds: PyReadonlyArray1<'py, f64>,
    n_aspects: usize,
    gate: u8,
    aspect: usize,
) -> PyResult<PerProteinRet> {
    let ph = Held::new(pred)?;
    let th = Held::new(truth)?;
    let kh = match known {
        Some(k) => Some(Held::new(k)?),
        None => None,
    };
    let ca = col_aspect.as_slice()?;
    let caf = col_aspect_full.as_slice()?;
    let w = match &weights {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let tau = thresholds.as_slice()?;
    let p = params(ca, caf, w, tau, n_aspects, gate)?;
    let pv = ph.view()?;
    let tv = th.view()?;
    let kv = match &kh {
        Some(k) => Some(k.view()?),
        None => None,
    };
    let (stats, sel) = py.detach(|| sweep_per_protein(&pv, &tv, kv.as_ref(), &p, aspect));
    let n_cols = tau.len() * K;
    let n_rows = sel.len();
    let arr = PyArray1::from_slice(py, &stats).reshape([n_rows, n_cols])?;
    Ok((arr.unbind(), PyArray1::from_slice(py, &sel).unbind()))
}

/// Sum selected rows of `stats` for every row of `idx`: `out[b] = sum_j stats[idx[b, j]]`.
#[pyfunction]
fn resample_sum_py<'py>(
    py: Python<'py>,
    stats: PyReadonlyArray2<'py, f64>,
    idx: PyReadonlyArray2<'py, i64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let s = stats.as_slice()?;
    let n_cols = stats.shape()[1];
    let n_rows = stats.shape()[0];
    let i = idx.as_slice()?;
    let n_draw = idx.shape()[1];
    let n_rep = idx.shape()[0];
    if i.iter().any(|&r| r < 0 || r as usize >= n_rows) {
        return Err(PyValueError::new_err("resample index out of range"));
    }
    let out = py.detach(|| resample_sum(s, n_cols, i, n_draw));
    Ok(out.to_pyarray(py).reshape([n_rep, n_cols])?.unbind())
}

/// Add this area's functions and classes to the submodule `deepgolab._core.metrics`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sweep_py, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_per_protein_py, m)?)?;
    m.add_function(wrap_pyfunction!(resample_sum_py, m)?)?;
    Ok(())
}
