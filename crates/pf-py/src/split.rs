//! Python bindings for the `pf-split` crate. Owned by the "split" work package.
//! Submodule `deepgolab._core.split`; every function takes numpy arrays (no per-element Python objects).
#![allow(clippy::too_many_arguments)]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pf_split::Edges;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

macro_rules! edges {
    ($q:expr, $t:expr, $w:expr, $cov:expr, $min_w:expr, $min_cov:expr) => {
        Edges {
            q: $q.as_slice()?,
            t: $t.as_slice()?,
            w: $w.as_slice()?,
            cov: $cov.as_slice()?,
            min_w: $min_w,
            min_cov: $min_cov,
        }
    };
}

/// components(n, q, t, w, cov, min_w, min_cov) -> labels uint32 (0..n_components)
#[pyfunction]
fn components<'py>(
    py: Python<'py>,
    n: usize,
    q: PyReadonlyArray1<'py, u32>,
    t: PyReadonlyArray1<'py, u32>,
    w: PyReadonlyArray1<'py, f32>,
    cov: PyReadonlyArray1<'py, f32>,
    min_w: f32,
    min_cov: f32,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let e = edges!(q, t, w, cov, min_w, min_cov);
    let out = py.detach(|| pf_split::components(n, &e)).map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// capped_single_linkage(n, q, t, w, cov, min_w, min_cov, max_size) -> labels uint32
#[pyfunction]
fn capped_single_linkage<'py>(
    py: Python<'py>,
    n: usize,
    q: PyReadonlyArray1<'py, u32>,
    t: PyReadonlyArray1<'py, u32>,
    w: PyReadonlyArray1<'py, f32>,
    cov: PyReadonlyArray1<'py, f32>,
    min_w: f32,
    min_cov: f32,
    max_size: u32,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let e = edges!(q, t, w, cov, min_w, min_cov);
    let out = py
        .detach(|| pf_split::capped_single_linkage(n, &e, max_size))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// assign_groups(sizes uint64, fractions, seed) -> fold per group uint32
#[pyfunction]
fn assign_groups<'py>(
    py: Python<'py>,
    sizes: PyReadonlyArray1<'py, u64>,
    fractions: Vec<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let s = sizes.as_slice()?;
    let out = py
        .detach(|| pf_split::assign_groups(s, &fractions, seed))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// prune(n, q, t, w, cov, min_w, min_cov, fold uint32, k, seed, do_move) -> (fold uint32, stats dict)
/// Dropped proteins get 4294967295.
#[pyfunction]
fn prune<'py>(
    py: Python<'py>,
    n: usize,
    q: PyReadonlyArray1<'py, u32>,
    t: PyReadonlyArray1<'py, u32>,
    w: PyReadonlyArray1<'py, f32>,
    cov: PyReadonlyArray1<'py, f32>,
    min_w: f32,
    min_cov: f32,
    fold: PyReadonlyArray1<'py, u32>,
    k: u32,
    seed: u64,
    do_move: bool,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyDict>)> {
    let e = edges!(q, t, w, cov, min_w, min_cov);
    let mut f = fold.as_slice()?.to_vec();
    if f.len() != n {
        return Err(err("fold length != n".into()));
    }
    let st = py
        .detach(|| {
            let csr = pf_split::build_csr(n, &e)?;
            Ok::<_, String>(pf_split::prune(&csr, &mut f, k, seed, do_move))
        })
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("iterations", st.iterations)?;
    d.set_item("moved", st.moved)?;
    d.set_item("moved_events", st.moved_events)?;
    d.set_item("dropped", st.dropped)?;
    Ok((f.into_pyarray(py), d))
}

/// max_identity_between(n, q, t, w, cov, min_cov, fold uint32, from, to) -> float32 per node
#[pyfunction]
fn max_identity_between<'py>(
    py: Python<'py>,
    n: usize,
    q: PyReadonlyArray1<'py, u32>,
    t: PyReadonlyArray1<'py, u32>,
    w: PyReadonlyArray1<'py, f32>,
    cov: PyReadonlyArray1<'py, f32>,
    min_cov: f32,
    fold: PyReadonlyArray1<'py, u32>,
    from: u32,
    to: u32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let e = edges!(q, t, w, cov, 0.0f32, min_cov);
    let f = fold.as_slice()?;
    let out = py
        .detach(|| pf_split::max_identity_between(n, &e, f, from, to))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// Add this area's functions and classes to the submodule `deepgolab._core.split`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(components, m)?)?;
    m.add_function(wrap_pyfunction!(capped_single_linkage, m)?)?;
    m.add_function(wrap_pyfunction!(assign_groups, m)?)?;
    m.add_function(wrap_pyfunction!(prune, m)?)?;
    m.add_function(wrap_pyfunction!(max_identity_between, m)?)?;
    m.add("DROPPED", pf_split::DROPPED)?;
    Ok(())
}
