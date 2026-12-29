//! Python bindings for the `pf-annot` crate. Owned by the "annot" work package.
//!
//! Everything crosses the boundary as numpy arrays. String columns are handed over as the two
//! raw Arrow buffers — `values` (uint8) and `offsets` (int32) — which `deepgolab.annotations`
//! wraps with `pyarrow.Array.from_buffers`; no Python object is built per value. The `Vec`s are
//! moved into the numpy arrays (`into_pyarray`), so no copy happens on this side either.

use std::collections::HashMap;
use std::path::PathBuf;

use numpy::IntoPyArray;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use pf_annot::annot::AnnotColumns;
use pf_annot::compare::{Side, match_proteins as rs_match};
use pf_annot::strcol::StrCol;
use pf_annot::uniprot::ProteinColumns;
use pf_annot::{gaf, gpad, uniprot};

fn io_err(e: std::io::Error) -> PyErr {
    PyIOError::new_err(e.to_string())
}

/// `{"values": uint8[], "offsets": int32[]}` -- the two buffers of an Arrow string array.
fn str_col(py: Python<'_>, c: StrCol, name: &'static str) -> PyResult<Py<PyDict>> {
    c.check(name)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("values", c.values.into_pyarray(py))?;
    d.set_item("offsets", c.offsets.into_pyarray(py))?;
    Ok(d.unbind())
}

fn i32_col(py: Python<'_>, v: Vec<i32>, valid: Vec<bool>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("values", v.into_pyarray(py))?;
    d.set_item("valid", valid.into_pyarray(py))?;
    Ok(d.unbind())
}

fn annot_to_py(py: Python<'_>, c: AnnotColumns) -> PyResult<Py<PyDict>> {
    c.check()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n = c.len();
    let d = PyDict::new(py);
    d.set_item("n", n)?;
    d.set_item("n_skipped", c.n_skipped)?;
    let meta = PyDict::new(py);
    for (k, v) in &c.meta {
        meta.set_item(k, v)?;
    }
    d.set_item("meta", meta)?;
    d.set_item("protein", str_col(py, c.protein, "protein")?)?;
    d.set_item("term", str_col(py, c.term, "term")?)?;
    d.set_item("aspect", str_col(py, c.aspect, "aspect")?)?;
    d.set_item("evidence", str_col(py, c.evidence, "evidence")?)?;
    d.set_item("qualifier", str_col(py, c.qualifier, "qualifier")?)?;
    d.set_item("assigned_by", str_col(py, c.assigned_by, "assigned_by")?)?;
    d.set_item("reference", str_col(py, c.reference, "reference")?)?;
    d.set_item("with_from", str_col(py, c.with_from, "with_from")?)?;
    d.set_item("date", i32_col(py, c.date, c.date_valid)?)?;
    d.set_item("taxon", i32_col(py, c.taxon, c.taxon_valid)?)?;
    Ok(d.unbind())
}

fn protein_to_py(py: Python<'_>, p: ProteinColumns) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n", p.len())?;
    d.set_item("accession", str_col(py, p.accession, "accession")?)?;
    d.set_item("secondary", str_col(py, p.secondary, "secondary")?)?;
    d.set_item("sec_offsets", p.sec_offsets.into_pyarray(py))?;
    d.set_item("entry_name", str_col(py, p.entry_name, "entry_name")?)?;
    d.set_item("sequence", str_col(py, p.sequence, "sequence")?)?;
    d.set_item("seq_sha1", str_col(py, p.seq_sha1, "seq_sha1")?)?;
    d.set_item("taxon", i32_col(py, p.taxon, p.taxon_valid)?)?;
    d.set_item("created", i32_col(py, p.created, p.created_valid)?)?;
    d.set_item(
        "seq_modified",
        i32_col(py, p.seq_modified, p.seq_modified_valid)?,
    )?;
    d.set_item(
        "annot_modified",
        i32_col(py, p.annot_modified, p.annot_modified_valid)?,
    )?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (path, db=None))]
fn read_gaf(py: Python<'_>, path: PathBuf, db: Option<String>) -> PyResult<Py<PyDict>> {
    let c = py
        .detach(|| gaf::read_gaf(&path, db.as_deref()))
        .map_err(io_err)?;
    annot_to_py(py, c)
}

#[pyfunction]
#[pyo3(signature = (path, gpi=None))]
fn read_gpad(py: Python<'_>, path: PathBuf, gpi: Option<PathBuf>) -> PyResult<Py<PyDict>> {
    let c = py
        .detach(|| -> std::io::Result<AnnotColumns> {
            let g: Option<HashMap<String, i32>> = match &gpi {
                Some(p) => Some(gpad::read_gpi(p)?),
                None => None,
            };
            gpad::read_gpad(&path, g.as_ref())
        })
        .map_err(io_err)?;
    annot_to_py(py, c)
}

#[pyfunction]
fn read_uniprot_dat(py: Python<'_>, path: PathBuf) -> PyResult<(Py<PyDict>, Py<PyDict>)> {
    let (a, p) = py.detach(|| uniprot::read_dat(&path)).map_err(io_err)?;
    Ok((annot_to_py(py, a)?, protein_to_py(py, p)?))
}

/// SHA-1 of a sequence, lowercase hex (same function the flat-file reader uses).
#[pyfunction]
fn sequence_sha1(seq: &str) -> String {
    uniprot::sequence_sha1(seq)
}

/// Match two protein tables. Lists cross the boundary here (one call per release pair, not a
/// hot loop); the result comes back as Arrow buffers.
#[pyfunction]
#[pyo3(signature = (old_acc, old_sec, old_sec_offsets, old_sha, new_acc, new_sec, new_sec_offsets, new_sha))]
#[allow(clippy::too_many_arguments)]
fn match_proteins(
    py: Python<'_>,
    old_acc: Vec<String>,
    old_sec: Vec<String>,
    old_sec_offsets: Vec<i32>,
    old_sha: Vec<String>,
    new_acc: Vec<String>,
    new_sec: Vec<String>,
    new_sec_offsets: Vec<i32>,
    new_sha: Vec<String>,
) -> PyResult<Py<PyDict>> {
    for (name, acc, off, sha) in [
        ("old", &old_acc, &old_sec_offsets, &old_sha),
        ("new", &new_acc, &new_sec_offsets, &new_sha),
    ] {
        if off.len() != acc.len() + 1 {
            return Err(PyValueError::new_err(format!(
                "{name}_sec_offsets must have len(accession)+1 entries"
            )));
        }
        if sha.len() != acc.len() {
            return Err(PyValueError::new_err(format!(
                "{name}_sha must have one entry per accession"
            )));
        }
    }
    let old = Side {
        accession: &old_acc,
        secondary: &old_sec,
        sec_offsets: &old_sec_offsets,
        seq_sha1: &old_sha,
    };
    let new = Side {
        accession: &new_acc,
        secondary: &new_sec,
        sec_offsets: &new_sec_offsets,
        seq_sha1: &new_sha,
    };
    let (r, amb) = rs_match(&old, &new);
    let d = PyDict::new(py);
    d.set_item("n", r.len())?;
    d.set_item("old_acc", str_col(py, r.old_acc, "old_acc")?)?;
    d.set_item("old_valid", r.old_valid.into_pyarray(py))?;
    d.set_item("new_acc", str_col(py, r.new_acc, "new_acc")?)?;
    d.set_item("new_valid", r.new_valid.into_pyarray(py))?;
    d.set_item("status", str_col(py, r.status, "status")?)?;
    d.set_item("seq_changed", r.seq_changed.into_pyarray(py))?;
    d.set_item("ambiguous", PyList::new(py, amb)?)?;
    Ok(d.unbind())
}

/// Add this area's functions and classes to the submodule `deepgolab._core.annot`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_gaf, m)?)?;
    m.add_function(wrap_pyfunction!(read_gpad, m)?)?;
    m.add_function(wrap_pyfunction!(read_uniprot_dat, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_sha1, m)?)?;
    m.add_function(wrap_pyfunction!(match_proteins, m)?)?;
    Ok(())
}
