//! Python bindings for the `pf-transfer` crate. Owned by the "transfer" work package.
use numpy::{IntoPyArray, PyReadonlyArray1};
use pf_transfer::{Dup, Hits, Labels, Norm, Params};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn threads_from_env() -> usize {
    std::env::var("PROTFUNC_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// aggregate(n_queries, query, target, weight, label_indptr, label_indices, n_terms, norm, dup="keep", top_k=0)
///   -> (indptr int64, indices int32, data float32, stats dict)
///
/// `query` and `target` are int32 positions (negative = ignore the hit; targets that are not training
/// proteins must be passed as -1), `weight` float32 >= 0. The label matrix is the CSR structure of the
/// training labels (stored entries count as annotated). `norm` in {"sum_over_weight_sum", "sum_over_count",
/// "max", "max_over_max"}; `dup` in {"keep", "last", "max", "sum"}.
#[pyfunction]
#[pyo3(signature = (n_queries, query, target, weight, label_indptr, label_indices, n_terms, norm, dup="keep", top_k=0))]
#[allow(clippy::too_many_arguments)]
fn aggregate<'py>(
    py: Python<'py>,
    n_queries: usize,
    query: PyReadonlyArray1<'py, i32>,
    target: PyReadonlyArray1<'py, i32>,
    weight: PyReadonlyArray1<'py, f32>,
    label_indptr: PyReadonlyArray1<'py, i64>,
    label_indices: PyReadonlyArray1<'py, i32>,
    n_terms: usize,
    norm: &str,
    dup: &str,
    top_k: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let norm = Norm::parse(norm).ok_or_else(|| PyValueError::new_err(format!("unknown norm {norm:?}")))?;
    let dup = Dup::parse(dup).ok_or_else(|| PyValueError::new_err(format!("unknown dup {dup:?}")))?;
    let (q, t, w) = (query.as_slice()?, target.as_slice()?, weight.as_slice()?);
    let (ip, ix) = (label_indptr.as_slice()?, label_indices.as_slice()?);
    let params = Params { norm, dup, top_k, threads: threads_from_env() };
    let out = py
        .detach(|| {
            pf_transfer::transfer(
                n_queries,
                &Hits { query: q, target: t, weight: w },
                &Labels { indptr: ip, indices: ix, n_terms },
                &params,
            )
        })
        .map_err(PyValueError::new_err)?;
    let stats = PyDict::new(py);
    stats.set_item("n_hits", out.stats.n_hits)?;
    stats.set_item("ignored_query", out.stats.ignored_query)?;
    stats.set_item("ignored_target", out.stats.ignored_target)?;
    stats.set_item("merged_duplicates", out.stats.merged_duplicates)?;
    stats.set_item("dropped_top_k", out.stats.dropped_top_k)?;
    stats.set_item("queries_with_hits", out.stats.queries_with_hits)?;
    Ok((
        out.indptr.into_pyarray(py),
        out.indices.into_pyarray(py),
        out.data.into_pyarray(py),
        stats,
    )
        .into_pyobject(py)?
        .into_any())
}

/// Add this area's functions and classes to the submodule `deepgolab._core.transfer`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(aggregate, m)?)?;
    Ok(())
}
