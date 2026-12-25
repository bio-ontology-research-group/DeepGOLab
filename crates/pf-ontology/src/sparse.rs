//! Sparse protein x term operations, parallel over proteins.
use rayon::prelude::*;

use crate::graph::{Csr, Graph};

const CHUNK: usize = 512;

/// Output of [`map_max`], a CSR matrix.
pub struct SparseRows {
    pub indptr: Vec<i64>,
    pub indices: Vec<i32>,
    pub data: Vec<f32>,
}

/// Borrowed CSR input. `indptr` must be non-decreasing and end at `indices.len()`.
pub struct SparseView<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [i32],
    pub data: &'a [f32],
}

impl SparseView<'_> {
    pub fn check(&self, n_cols: usize) -> Result<(), String> {
        if self.indices.len() != self.data.len() {
            return Err("indices and data differ in length".into());
        }
        let ok = self.indptr.first() == Some(&0)
            && self.indptr.last() == Some(&(self.indices.len() as i64))
            && self.indptr.windows(2).all(|w| w[0] <= w[1]);
        if !ok {
            return Err("invalid indptr".into());
        }
        if self.indices.iter().any(|&c| c < 0 || c as usize >= n_cols) {
            return Err("column index out of range".into());
        }
        Ok(())
    }

    fn n_rows(&self) -> usize {
        self.indptr.len() - 1
    }
}

/// Every stored entry `(row, j, v)` is sent to all columns in `map.row(j)`; several values
/// arriving in one output cell are merged with max. Propagation and release rebasing are both this.
pub fn map_max(x: &SparseView, map: &Csr, n_out: usize) -> Result<SparseRows, String> {
    x.check(map.n_rows())?;
    if map.indices.iter().any(|&c| c < 0 || c as usize >= n_out) {
        return Err("map target out of range".into());
    }
    let n = x.n_rows();
    let chunks: Vec<(Vec<i64>, Vec<i32>, Vec<f32>)> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || (vec![0f32; n_out], vec![false; n_out], Vec::<i32>::new()),
            |(acc, seen, touched), chunk| {
                let (mut lens, mut idx, mut val) = (Vec::new(), Vec::new(), Vec::new());
                for row in chunk * CHUNK..((chunk + 1) * CHUNK).min(n) {
                    for k in x.indptr[row] as usize..x.indptr[row + 1] as usize {
                        let v = x.data[k];
                        for &a in map.row(x.indices[k] as usize) {
                            let a_ = a as usize;
                            if !seen[a_] {
                                seen[a_] = true;
                                acc[a_] = v;
                                touched.push(a);
                            } else if v > acc[a_] {
                                acc[a_] = v;
                            }
                        }
                    }
                    touched.sort_unstable();
                    lens.push(touched.len() as i64);
                    for &a in touched.iter() {
                        idx.push(a);
                        val.push(acc[a as usize]);
                        seen[a as usize] = false;
                    }
                    touched.clear();
                }
                (lens, idx, val)
            },
        )
        .collect();
    let nnz = chunks.iter().map(|c| c.1.len()).sum();
    let mut out = SparseRows {
        indptr: Vec::with_capacity(n + 1),
        indices: Vec::with_capacity(nnz),
        data: Vec::with_capacity(nnz),
    };
    out.indptr.push(0);
    let mut total = 0i64;
    for (lens, idx, val) in chunks {
        for l in lens {
            total += l;
            out.indptr.push(total);
        }
        out.indices.extend_from_slice(&idx);
        out.data.extend_from_slice(&val);
    }
    Ok(out)
}

/// Information accretion (Clark & Radivojac 2013) as computed by the CAFA `ia.py` script.
///
/// `graph` must not contain edges between namespaces. `ns[t]` is the namespace number of term t.
/// Each protein row (column = term index of `graph`, any stored non-zero = annotated) is propagated,
/// then `ia(t) = -log2((n_t + pseudocount) / (n_parents(t) + pseudocount))`, where `n_parents(t)`
/// counts proteins carrying all direct parents of t; for a term without parents it is the number of
/// proteins with at least one annotation in the namespace.
pub fn information_accretion(
    x: &SparseView,
    graph: &Graph,
    ns: &[u32],
    pseudocount: f64,
) -> Result<Vec<f64>, String> {
    let n = graph.n();
    x.check(n)?;
    let n_ns = ns.iter().map(|&v| v as usize + 1).max().unwrap_or(0);
    let n_parents: Vec<i64> = (0..n).map(|t| graph.parents.row(t).len() as i64).collect();
    struct Acc {
        term: Vec<u64>,
        parents: Vec<u64>,
        in_ns: Vec<u64>,
        seen: Vec<bool>,
        cnt: Vec<u32>,
        set: Vec<i32>,
        kids: Vec<i32>,
    }
    let new_acc = || Acc {
        term: vec![0; n],
        parents: vec![0; n],
        in_ns: vec![0; n_ns],
        seen: vec![false; n],
        cnt: vec![0; n],
        set: Vec::new(),
        kids: Vec::new(),
    };
    let rows = x.n_rows();
    let total = (0..rows.div_ceil(CHUNK))
        .into_par_iter()
        .fold(new_acc, |mut a, chunk| {
            let mut ns_seen = vec![false; n_ns];
            for row in chunk * CHUNK..((chunk + 1) * CHUNK).min(rows) {
                for k in x.indptr[row] as usize..x.indptr[row + 1] as usize {
                    if x.data[k] == 0.0 {
                        continue;
                    }
                    for &t in graph.closure.row(x.indices[k] as usize) {
                        if !a.seen[t as usize] {
                            a.seen[t as usize] = true;
                            a.set.push(t);
                        }
                    }
                }
                for &t in &a.set {
                    a.term[t as usize] += 1;
                    ns_seen[ns[t as usize] as usize] = true;
                    for &c in graph.children.row(t as usize) {
                        if a.cnt[c as usize] == 0 {
                            a.kids.push(c);
                        }
                        a.cnt[c as usize] += 1;
                    }
                }
                for &c in &a.kids {
                    if i64::from(a.cnt[c as usize]) == n_parents[c as usize] {
                        a.parents[c as usize] += 1;
                    }
                    a.cnt[c as usize] = 0;
                }
                a.kids.clear();
                for &t in &a.set {
                    a.seen[t as usize] = false;
                }
                a.set.clear();
                for (s, c) in ns_seen.iter_mut().zip(a.in_ns.iter_mut()) {
                    *c += u64::from(*s);
                    *s = false;
                }
            }
            a
        })
        .reduce(new_acc, |mut a, b| {
            a.term.iter_mut().zip(b.term).for_each(|(x, y)| *x += y);
            a.parents
                .iter_mut()
                .zip(b.parents)
                .for_each(|(x, y)| *x += y);
            a.in_ns.iter_mut().zip(b.in_ns).for_each(|(x, y)| *x += y);
            a
        });
    Ok((0..n)
        .map(|t| {
            let num = total.term[t];
            let den = if n_parents[t] == 0 {
                total.in_ns[ns[t] as usize]
            } else {
                total.parents[t]
            };
            let (a, b) = (num as f64 + pseudocount, den as f64 + pseudocount);
            if num == den || a <= 0.0 || b <= 0.0 {
                0.0
            } else {
                -(a / b).log2()
            }
        })
        .collect())
}
