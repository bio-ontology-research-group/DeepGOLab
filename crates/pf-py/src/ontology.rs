//! Python bindings for the `pf-ontology` crate. Owned by the "ontology" work package.
use pyo3::prelude::*;

/// Add this area's functions and classes to the submodule `protfunc._core.ontology`.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
