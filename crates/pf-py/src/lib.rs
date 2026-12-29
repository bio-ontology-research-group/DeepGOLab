//! `deepgolab._core`: one Python submodule per Rust crate.
//! Do not put logic here. Each area owns `src/<area>.rs` and its `register` function.
use pyo3::prelude::*;

mod annot;
mod metrics;
mod ontology;
mod split;
mod transfer;

fn add_sub(
    py: Python<'_>,
    parent: &Bound<'_, PyModule>,
    name: &str,
    reg: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let m = PyModule::new(py, name)?;
    reg(&m)?;
    parent.add_submodule(&m)?;
    // make `import deepgolab._core.<name>` work
    py.import("sys")?
        .getattr("modules")?
        .set_item(format!("deepgolab._core.{name}"), &m)?;
    Ok(())
}

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    add_sub(py, m, "ontology", ontology::register)?;
    add_sub(py, m, "annot", annot::register)?;
    add_sub(py, m, "metrics", metrics::register)?;
    add_sub(py, m, "split", split::register)?;
    add_sub(py, m, "transfer", transfer::register)?;
    Ok(())
}
