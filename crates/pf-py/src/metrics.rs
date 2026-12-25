//! Python bindings for the `pf-metrics` crate. Owned by the "metrics" work package.
use pyo3::prelude::*;

/// Add this area's functions and classes to the submodule `protfunc._core.metrics`.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
