//! Python bindings for the `pf-annot` crate. Owned by the "annot" work package.
use pyo3::prelude::*;

/// Add this area's functions and classes to the submodule `protfunc._core.annot`.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
