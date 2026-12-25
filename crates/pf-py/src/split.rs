//! Python bindings for the `pf-split` crate. Owned by the "split" work package.
use pyo3::prelude::*;

/// Add this area's functions and classes to the submodule `protfunc._core.split`.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
