//! Relation-filtered term graph: parents, ancestor closure (CSR), topological order, depth.
use std::collections::VecDeque;

/// Compressed sparse rows of indices (no values).
#[derive(Debug, Clone, Default)]
pub struct Csr {
    pub indptr: Vec<i64>,
    pub indices: Vec<i32>,
}

impl Csr {
    pub fn from_rows<I: IntoIterator<Item = Vec<i32>>>(rows: I) -> Csr {
        let mut out = Csr {
            indptr: vec![0],
            indices: Vec::new(),
        };
        for r in rows {
            out.indices.extend_from_slice(&r);
            out.indptr.push(out.indices.len() as i64);
        }
        out
    }

    pub fn n_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    pub fn row(&self, i: usize) -> &[i32] {
        &self.indices[self.indptr[i] as usize..self.indptr[i + 1] as usize]
    }

    /// Reverse every edge. Rows of the result are sorted.
    pub fn transpose(&self, n_cols: usize) -> Csr {
        let mut indptr = vec![0i64; n_cols + 1];
        for &c in &self.indices {
            indptr[c as usize + 1] += 1;
        }
        for i in 0..n_cols {
            indptr[i + 1] += indptr[i];
        }
        let mut next = indptr.clone();
        let mut indices = vec![0i32; self.indices.len()];
        for r in 0..self.n_rows() {
            for &c in self.row(r) {
                indices[next[c as usize] as usize] = r as i32;
                next[c as usize] += 1;
            }
        }
        Csr { indptr, indices }
    }
}

/// Strongly connected components of the child->parent graph (iterative Tarjan).
/// Components are returned parents first. In an acyclic graph every component is a single node.
fn components(parents: &Csr) -> Vec<Vec<i32>> {
    let n = parents.n_rows();
    const UNSEEN: usize = usize::MAX;
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<i32> = Vec::new();
    let mut work: Vec<(usize, usize)> = Vec::new(); // (node, next edge)
    let mut out = Vec::new();
    let mut counter = 0;
    for start in 0..n {
        if index[start] != UNSEEN {
            continue;
        }
        work.push((start, 0));
        while let Some(&(v, e)) = work.last() {
            if e == 0 && index[v] == UNSEEN {
                index[v] = counter;
                low[v] = counter;
                counter += 1;
                stack.push(v as i32);
                on_stack[v] = true;
            }
            if let Some(&w) = parents.row(v).get(e) {
                work.last_mut().unwrap().1 += 1;
                let w = w as usize;
                if index[w] == UNSEEN {
                    work.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            work.pop();
            if let Some(&(u, _)) = work.last() {
                low[u] = low[u].min(low[v]);
            }
            if low[v] == index[v] {
                let mut comp = Vec::new();
                loop {
                    let w = stack.pop().unwrap();
                    on_stack[w as usize] = false;
                    comp.push(w);
                    if w as usize == v {
                        break;
                    }
                }
                out.push(comp);
            }
        }
    }
    out
}

/// A term graph over indices `0..n`.
#[derive(Debug)]
pub struct Graph {
    pub parents: Csr,
    pub children: Csr,
    /// row t -> ancestors of t including t, sorted
    pub closure: Csr,
    /// every term comes before its parents (within a cycle the order is arbitrary)
    pub topo: Vec<i32>,
    /// longest path (in edges) to a term without parents
    pub depth: Vec<i32>,
}

impl Graph {
    pub fn new(mut parent_lists: Vec<Vec<i32>>) -> Graph {
        let n = parent_lists.len();
        for (i, p) in parent_lists.iter_mut().enumerate() {
            p.sort_unstable();
            p.dedup();
            p.retain(|&x| x as usize != i);
        }
        let parents = Csr::from_rows(parent_lists);
        let children = parents.transpose(n);
        let comps = components(&parents);

        let mut comp_of = vec![0usize; n];
        for (c, comp) in comps.iter().enumerate() {
            for &v in comp {
                comp_of[v as usize] = c;
            }
        }
        // closure and depth per component, parents first
        let mut comp_closure: Vec<Vec<i32>> = Vec::with_capacity(comps.len());
        let mut comp_depth = vec![0i32; comps.len()];
        let mut mark = vec![usize::MAX; n];
        for (c, comp) in comps.iter().enumerate() {
            let mut acc: Vec<i32> = Vec::new();
            for &v in comp {
                mark[v as usize] = c;
                acc.push(v);
            }
            for &v in comp {
                for &p in parents.row(v as usize) {
                    let pc = comp_of[p as usize];
                    if pc == c {
                        continue;
                    }
                    comp_depth[c] = comp_depth[c].max(comp_depth[pc] + 1);
                    for &a in &comp_closure[pc] {
                        if mark[a as usize] != c {
                            mark[a as usize] = c;
                            acc.push(a);
                        }
                    }
                }
            }
            acc.sort_unstable();
            comp_closure.push(acc);
        }
        let closure = Csr::from_rows((0..n).map(|v| comp_closure[comp_of[v]].clone()));
        let topo = comps.iter().rev().flat_map(|c| c.iter().copied()).collect();
        let depth = (0..n).map(|v| comp_depth[comp_of[v]]).collect();
        Graph {
            parents,
            children,
            closure,
            topo,
            depth,
        }
    }

    pub fn n(&self) -> usize {
        self.parents.n_rows()
    }

    /// Descendants of `t` including `t`, sorted.
    pub fn descendants(&self, t: usize) -> Vec<i32> {
        let mut seen = vec![false; self.n()];
        seen[t] = true;
        let mut queue = VecDeque::from([t as i32]);
        let mut out = vec![t as i32];
        while let Some(v) = queue.pop_front() {
            for &c in self.children.row(v as usize) {
                if !seen[c as usize] {
                    seen[c as usize] = true;
                    queue.push_back(c);
                    out.push(c);
                }
            }
        }
        out.sort_unstable();
        out
    }
}
