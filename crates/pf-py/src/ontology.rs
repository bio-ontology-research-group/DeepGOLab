//! Python bindings for the `pf-ontology` crate. Owned by the "ontology" work package.
use std::path::PathBuf;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pf_ontology::graph::{Csr, Graph};
use pf_ontology::obo::{Obo, Term};
use pf_ontology::sparse::{SparseView, information_accretion, map_max};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

type Ints<'py> = Bound<'py, PyArray1<i32>>;
type Longs<'py> = Bound<'py, PyArray1<i64>>;
type Floats<'py> = Bound<'py, PyArray1<f32>>;

fn csr<'py>(py: Python<'py>, c: &Csr) -> (Longs<'py>, Ints<'py>) {
    (
        c.indptr.clone().into_pyarray(py),
        c.indices.clone().into_pyarray(py),
    )
}

/// A parsed OBO file.
#[pyclass(name = "Obo", frozen)]
struct PyObo {
    obo: Arc<Obo>,
    ids: Vec<String>,
}

impl PyObo {
    fn stanza(&self, id: &str) -> PyResult<&Term> {
        self.obo
            .stanza(id)
            .ok_or_else(|| PyKeyError::new_err(id.to_string()))
    }
}

#[pymethods]
impl PyObo {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let (obo, ids) = py.detach(|| {
            Obo::load(&path).map(|o| {
                let ids = o.sorted_ids();
                (o, ids)
            })
        })?;
        Ok(PyObo {
            obo: Arc::new(obo),
            ids,
        })
    }

    /// Non-obsolete term ids, sorted.
    fn ids(&self) -> Vec<String> {
        self.ids.clone()
    }

    fn relations(&self) -> Vec<String> {
        self.obo.relations.clone()
    }

    fn has(&self, id: &str) -> bool {
        self.obo.stanza(id).is_some()
    }

    /// Primary non-obsolete id for a primary or alt id, else None.
    fn resolve(&self, id: &str) -> Option<String> {
        self.obo.resolve(id).map(str::to_string)
    }

    /// Primary id of the stanza describing `id` (obsolete ones included), else None.
    fn primary(&self, id: &str) -> Option<String> {
        self.obo.stanza(id).map(|t| t.id.clone())
    }

    fn name(&self, id: &str) -> PyResult<String> {
        Ok(self.stanza(id)?.name.clone())
    }

    fn namespace(&self, id: &str) -> PyResult<String> {
        Ok(self.stanza(id)?.namespace.clone())
    }

    /// Namespaces of `ids()`, aligned with it.
    fn namespaces(&self) -> Vec<String> {
        self.ids
            .iter()
            .map(|i| self.obo.terms[self.obo.by_id[i]].namespace.clone())
            .collect()
    }

    fn is_obsolete(&self, id: &str) -> bool {
        self.obo.stanza(id).is_some_and(|t| t.obsolete)
    }

    fn parents(&self, id: &str) -> PyResult<Vec<(String, String)>> {
        Ok(self
            .stanza(id)?
            .parents
            .iter()
            .map(|(r, p)| (self.obo.relations[*r as usize].clone(), p.clone()))
            .collect())
    }

    /// (term, replaced_by, consider) of every obsolete term, sorted by term.
    fn obsolete(&self) -> Vec<(String, Vec<String>, Vec<String>)> {
        let mut out: Vec<_> = self
            .obo
            .terms
            .iter()
            .filter(|t| t.obsolete)
            .map(|t| (t.id.clone(), t.replaced_by.clone(), t.consider.clone()))
            .collect();
        out.sort_unstable();
        out
    }

    /// (alt id, primary id) for alt ids of non-obsolete terms
    fn alt_ids(&self) -> Vec<(String, String)> {
        let mut out: Vec<_> = self
            .obo
            .alt
            .iter()
            .filter(|&(_, &i)| !self.obo.terms[i].obsolete)
            .map(|(a, &i)| (a.clone(), self.obo.terms[i].id.clone()))
            .collect();
        out.sort_unstable();
        out
    }

    /// Term graph along `relations`; with `within_namespace`, edges between namespaces are left out.
    #[pyo3(signature = (relations, within_namespace=false))]
    fn graph(&self, py: Python<'_>, relations: Vec<String>, within_namespace: bool) -> PyGraph {
        py.detach(|| {
            let keep: Vec<bool> = self
                .obo
                .relations
                .iter()
                .map(|r| relations.contains(r))
                .collect();
            let index: std::collections::HashMap<&str, i32> = self
                .ids
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i as i32))
                .collect();
            let lists = self
                .ids
                .iter()
                .map(|id| {
                    let term = &self.obo.terms[self.obo.by_id[id]];
                    term.parents
                        .iter()
                        .filter(|(r, _)| keep[*r as usize])
                        // a target given by an alt id counts; obsolete or foreign targets are ignored
                        .filter_map(|(_, p)| {
                            self.obo.resolve(p).and_then(|p| index.get(p).copied())
                        })
                        .filter(|&p| {
                            !within_namespace
                                || self.obo.terms[self.obo.by_id[&self.ids[p as usize]]].namespace
                                    == term.namespace
                        })
                        .collect()
                })
                .collect();
            PyGraph {
                graph: Graph::new(lists),
            }
        })
    }
}

#[pyclass(name = "Graph", frozen)]
struct PyGraph {
    graph: Graph,
}

impl PyGraph {
    fn check(&self, t: usize) -> PyResult<usize> {
        if t < self.graph.n() {
            Ok(t)
        } else {
            Err(PyValueError::new_err("term index out of range"))
        }
    }
}

#[pymethods]
impl PyGraph {
    fn closure<'py>(&self, py: Python<'py>) -> (Longs<'py>, Ints<'py>) {
        csr(py, &self.graph.closure)
    }

    fn parents<'py>(&self, py: Python<'py>) -> (Longs<'py>, Ints<'py>) {
        csr(py, &self.graph.parents)
    }

    fn ancestors(&self, t: usize) -> PyResult<Vec<i32>> {
        Ok(self.graph.closure.row(self.check(t)?).to_vec())
    }

    fn descendants(&self, t: usize) -> PyResult<Vec<i32>> {
        Ok(self.graph.descendants(self.check(t)?))
    }

    fn depth<'py>(&self, py: Python<'py>) -> Ints<'py> {
        self.graph.depth.clone().into_pyarray(py)
    }

    fn topological_order<'py>(&self, py: Python<'py>) -> Ints<'py> {
        self.graph.topo.clone().into_pyarray(py)
    }

    /// `-log2((n_t + pseudocount) / (n_parents + pseudocount))` per term of this graph.
    fn information_accretion<'py>(
        &self,
        py: Python<'py>,
        indptr: PyReadonlyArray1<'py, i64>,
        indices: PyReadonlyArray1<'py, i32>,
        data: PyReadonlyArray1<'py, f32>,
        namespace: PyReadonlyArray1<'py, u32>,
        pseudocount: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = SparseView {
            indptr: indptr.as_slice()?,
            indices: indices.as_slice()?,
            data: data.as_slice()?,
        };
        let ns = namespace.as_slice()?;
        if ns.len() != self.graph.n() {
            return Err(PyValueError::new_err(
                "namespace length differs from the number of terms",
            ));
        }
        let ia = py
            .detach(|| {
                pf_ontology::pool()
                    .install(|| information_accretion(&x, &self.graph, ns, pseudocount))
            })
            .map_err(PyValueError::new_err)?;
        Ok(ia.into_pyarray(py))
    }
}

/// Send each entry of column j to the columns `map_indices[map_indptr[j]:map_indptr[j+1]]`, merging with max.
#[pyfunction]
#[pyo3(name = "map_max")]
#[allow(clippy::too_many_arguments)]
fn py_map_max<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i32>,
    data: PyReadonlyArray1<'py, f32>,
    map_indptr: PyReadonlyArray1<'py, i64>,
    map_indices: PyReadonlyArray1<'py, i32>,
    n_out: usize,
) -> PyResult<(Longs<'py>, Ints<'py>, Floats<'py>)> {
    let x = SparseView {
        indptr: indptr.as_slice()?,
        indices: indices.as_slice()?,
        data: data.as_slice()?,
    };
    let map = Csr {
        indptr: map_indptr.as_slice()?.to_vec(),
        indices: map_indices.as_slice()?.to_vec(),
    };
    let ok = map.indptr.first() == Some(&0)
        && map.indptr.last() == Some(&(map.indices.len() as i64))
        && map.indptr.windows(2).all(|w| w[0] <= w[1]);
    if !ok {
        return Err(PyValueError::new_err("invalid map indptr"));
    }
    let y = py
        .detach(|| pf_ontology::pool().install(|| map_max(&x, &map, n_out)))
        .map_err(PyValueError::new_err)?;
    Ok((
        y.indptr.into_pyarray(py),
        y.indices.into_pyarray(py),
        y.data.into_pyarray(py),
    ))
}

/// Add this area's functions and classes to the submodule `deepgolab._core.ontology`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyObo>()?;
    m.add_class::<PyGraph>()?;
    m.add_function(wrap_pyfunction!(py_map_max, m)?)?;
    Ok(())
}
