//! Python bindings for the `pf-transfer` crate. Owned by the "transfer" work package.
use pyo3::prelude::*;

/// Add this area's functions and classes to the submodule `protfunc._core.transfer`.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
