//! pf-split: pure Rust, no Python types. Bindings live in crates/pf-py/src/split.rs.
//!
//! Graph algorithms for similarity-aware train/test splitting. Nodes are proteins numbered `0..n`
//! (`u32`); an edge list is four parallel slices `q, t, w, cov` (query node, target node, percent
//! identity, percent coverage = min(qcov, tcov)). An edge is "above threshold" when
//! `w >= min_w && cov >= min_cov`. Edges are undirected; self loops and duplicates are harmless.
//!
//! * [`components`]: union-find connected components (DeepGOZero-style grouping).
//! * [`capped_single_linkage`]: GraphPart step (ii), single linkage in order of decreasing identity,
//!   refusing merges that exceed a size cap.
//! * [`assign_groups`]: size-aware seeded assignment of groups to folds (largest first into the
//!   fold with the largest deficit).
//! * [`prune`]: GraphPart step (iv), iterative move / drop until no cross-fold edge is above threshold.
//! * [`max_identity_between`]: per-node maximum identity to nodes of another fold (leak report).

use rayon::prelude::*;
use std::sync::OnceLock;

/// Fold value of a node that was dropped by [`prune`].
pub const DROPPED: u32 = u32::MAX;
/// Fold value of a node that takes no part (e.g. a protein not in the split).
pub const NO_FOLD: u32 = u32::MAX;

/// Thread pool sized from `PROTFUNC_THREADS` (default: all cores).
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let mut b = rayon::ThreadPoolBuilder::new();
        if let Some(n) = std::env::var("PROTFUNC_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            b = b.num_threads(n);
        }
        b.build().expect("thread pool")
    })
}

/// Borrowed edge list with its thresholds.
#[derive(Clone, Copy)]
pub struct Edges<'a> {
    pub q: &'a [u32],
    pub t: &'a [u32],
    pub w: &'a [f32],
    pub cov: &'a [f32],
    pub min_w: f32,
    pub min_cov: f32,
}

impl<'a> Edges<'a> {
    pub fn check(&self, n: usize) -> Result<(), String> {
        let m = self.q.len();
        if self.t.len() != m || self.w.len() != m || self.cov.len() != m {
            return Err("edge arrays differ in length".into());
        }
        if self.q.iter().chain(self.t.iter()).any(|&x| x as usize >= n) {
            return Err(format!("edge endpoint outside 0..{n}"));
        }
        Ok(())
    }
    #[inline]
    pub fn keep(&self, i: usize) -> bool {
        // NaN identity or coverage never passes
        self.w[i] >= self.min_w && self.cov[i] >= self.min_cov
    }
}

// ---------------------------------------------------------------------------------------------
// union-find

struct Dsu {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Dsu {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }
    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize]; // path halving
            x = self.parent[x as usize];
        }
        x
    }
    /// Union; the smaller node index becomes the root (deterministic). Returns true if merged.
    #[inline]
    fn union(&mut self, a: u32, b: u32) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        let (r, o) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[o as usize] = r;
        self.size[r as usize] += self.size[o as usize];
        true
    }
    fn labels(&mut self) -> Vec<u32> {
        let n = self.parent.len();
        let mut lab = vec![u32::MAX; n];
        let mut out = vec![0u32; n];
        let mut next = 0u32;
        for (i, o) in out.iter_mut().enumerate() {
            let r = self.find(i as u32) as usize;
            if lab[r] == u32::MAX {
                lab[r] = next;
                next += 1;
            }
            *o = lab[r];
        }
        out
    }
}

/// Connected components over the edges above threshold. Labels are `0..n_components`, numbered in
/// order of the smallest node index of each component.
pub fn components(n: usize, e: &Edges) -> Result<Vec<u32>, String> {
    e.check(n)?;
    let mut d = Dsu::new(n);
    for i in 0..e.q.len() {
        if e.keep(i) {
            d.union(e.q[i], e.t[i]);
        }
    }
    Ok(d.labels())
}

/// Single linkage in order of decreasing identity; a merge is refused if the merged group would
/// have more than `max_size` nodes (GraphPart step (ii), "restricted single linkage clustering").
pub fn capped_single_linkage(n: usize, e: &Edges, max_size: u32) -> Result<Vec<u32>, String> {
    e.check(n)?;
    // key: bit pattern of a non-negative f32 is monotone; invert so ascending key = descending identity
    let mut v: Vec<(u32, u32, u32)> = (0..e.q.len())
        .filter(|&i| e.keep(i) && e.q[i] != e.t[i])
        .map(|i| {
            (
                !(e.w[i].max(0.0).to_bits()),
                e.q[i].min(e.t[i]),
                e.q[i].max(e.t[i]),
            )
        })
        .collect();
    pool().install(|| v.par_sort_unstable());
    let mut d = Dsu::new(n);
    for &(_, a, b) in &v {
        let (ra, rb) = (d.find(a), d.find(b));
        if ra != rb && d.size[ra as usize].saturating_add(d.size[rb as usize]) <= max_size {
            d.union(ra, rb);
        }
    }
    Ok(d.labels())
}

// ---------------------------------------------------------------------------------------------
// seeded RNG and assignment

#[derive(Clone)]
pub struct SplitMix64(pub u64);
impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (n > 0), Lemire-free simple rejection-free modulo (bias < 2^-32 for our n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[inline]
fn mix(seed: u64, x: u32) -> u64 {
    SplitMix64(seed ^ (x as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)).next_u64()
}

/// Assign groups (given by their sizes) to `fractions.len()` folds. Groups are visited largest
/// first (ties in seeded random order) and each goes to the fold whose target size
/// `fraction * total` exceeds its current size by the most (ties: lowest fold index).
/// Returns the fold of every group.
pub fn assign_groups(sizes: &[u64], fractions: &[f64], seed: u64) -> Result<Vec<u32>, String> {
    if fractions.is_empty() || fractions.iter().any(|f| f.is_nan() || *f < 0.0) {
        return Err("fractions must be non-negative and non-empty".into());
    }
    let s: f64 = fractions.iter().sum();
    if s <= 0.0 {
        return Err("fractions sum to zero".into());
    }
    let total: u64 = sizes.iter().sum();
    let target: Vec<f64> = fractions.iter().map(|f| f / s * total as f64).collect();
    let mut order: Vec<u32> = (0..sizes.len() as u32).collect();
    SplitMix64(seed).shuffle(&mut order);
    order.sort_by_key(|&g| std::cmp::Reverse(sizes[g as usize])); // stable: random tie order kept
    let mut cur = vec![0f64; fractions.len()];
    let mut out = vec![0u32; sizes.len()];
    for g in order {
        let mut best = 0usize;
        let mut bd = f64::NEG_INFINITY;
        for k in 0..fractions.len() {
            let d = target[k] - cur[k];
            if d > bd + 1e-9 {
                bd = d;
                best = k;
            }
        }
        out[g as usize] = best as u32;
        cur[best] += sizes[g as usize] as f64;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// adjacency and prune

/// Symmetric adjacency of the above-threshold edges: no self loops, no duplicates.
pub struct Csr {
    pub indptr: Vec<u64>,
    pub indices: Vec<u32>,
}

impl Csr {
    pub fn n(&self) -> usize {
        self.indptr.len() - 1
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[u32] {
        &self.indices[self.indptr[i] as usize..self.indptr[i + 1] as usize]
    }
}

pub fn build_csr(n: usize, e: &Edges) -> Result<Csr, String> {
    e.check(n)?;
    let mut deg = vec![0u64; n + 1];
    for i in 0..e.q.len() {
        if e.keep(i) && e.q[i] != e.t[i] {
            deg[e.q[i] as usize] += 1;
            deg[e.t[i] as usize] += 1;
        }
    }
    let mut ptr = vec![0u64; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut fill = ptr.clone();
    let mut idx = vec![0u32; ptr[n] as usize];
    for i in 0..e.q.len() {
        if e.keep(i) && e.q[i] != e.t[i] {
            let (a, b) = (e.q[i] as usize, e.t[i] as usize);
            idx[fill[a] as usize] = b as u32;
            fill[a] += 1;
            idx[fill[b] as usize] = a as u32;
            fill[b] += 1;
        }
    }
    drop(fill);
    // sort each row, then compact duplicates
    pool().install(|| {
        let mut rest: &mut [u32] = &mut idx;
        let mut rows: Vec<&mut [u32]> = Vec::with_capacity(n);
        for i in 0..n {
            let (a, b) = rest.split_at_mut((ptr[i + 1] - ptr[i]) as usize);
            rows.push(a);
            rest = b;
        }
        rows.par_iter_mut().for_each(|r| r.sort_unstable());
    });
    let mut indptr = vec![0u64; n + 1];
    let mut w = 0usize;
    for i in 0..n {
        let (s, t) = (ptr[i] as usize, ptr[i + 1] as usize);
        let mut last = u32::MAX;
        for j in s..t {
            let x = idx[j];
            if x != last {
                idx[w] = x;
                w += 1;
                last = x;
            }
        }
        indptr[i + 1] = w as u64;
    }
    idx.truncate(w);
    idx.shrink_to_fit();
    Ok(Csr {
        indptr,
        indices: idx,
    })
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PruneStats {
    /// iterations of the move/remove loop
    pub iterations: u32,
    /// number of moves (a node moved twice counts twice)
    pub moved_events: u64,
    /// nodes that end in a fold other than their initial one (and are not dropped)
    pub moved: u64,
    /// nodes removed
    pub dropped: u64,
}

/// GraphPart separation step. `fold[i]` in `0..k` is the initial fold of node `i` (nodes with
/// `NO_FOLD` are ignored and never counted as neighbours). Repeat from `i = 1`:
/// (1) if `do_move`, every alive node having more above-threshold neighbours in another fold than in
/// its own moves to the fold with most neighbours (ties keep the current fold, else lowest fold);
/// (2) `c` = number of alive nodes with a neighbour in another fold; stop when `c == 0`; otherwise
/// drop the `ceil(c * max(0, log10(i/100) + 1))` nodes (at least one, at most `c`) with most
/// cross-fold neighbours (ties by seeded hash). On return `fold` holds `DROPPED` for removed nodes.
pub fn prune(csr: &Csr, fold: &mut [u32], k: u32, seed: u64, do_move: bool) -> PruneStats {
    let n = csr.n();
    assert_eq!(fold.len(), n);
    let initial = fold.to_vec();
    let mut st = PruneStats::default();
    let mut order: Vec<u32> = (0..n as u32).collect();
    SplitMix64(seed).shuffle(&mut order);
    let mut counts = vec![0u32; k as usize];
    let mut i = 1u32;
    loop {
        st.iterations = i;
        if do_move {
            for &s in &order {
                let f = fold[s as usize];
                if f >= k {
                    continue;
                }
                counts.iter_mut().for_each(|c| *c = 0);
                for &nb in csr.row(s as usize) {
                    let g = fold[nb as usize];
                    if g < k {
                        counts[g as usize] += 1;
                    }
                }
                let (mut best, mut bc) = (f as usize, counts[f as usize]);
                for (g, &c) in counts.iter().enumerate() {
                    if c > bc {
                        best = g;
                        bc = c;
                    }
                }
                if best as u32 != f {
                    fold[s as usize] = best as u32;
                    st.moved_events += 1;
                }
            }
        }
        // cross-fold neighbour counts (parallel, read-only)
        let fr: &[u32] = fold;
        let cross: Vec<u32> = pool().install(|| {
            (0..n)
                .into_par_iter()
                .map(|s| {
                    let f = fr[s];
                    if f >= k {
                        return 0;
                    }
                    csr.row(s)
                        .iter()
                        .filter(|&&nb| fr[nb as usize] < k && fr[nb as usize] != f)
                        .count() as u32
                })
                .collect()
        });
        let mut cand: Vec<(u32, u64, u32)> = (0..n as u32)
            .filter(|&s| cross[s as usize] > 0)
            .map(|s| (cross[s as usize], mix(seed, s), s))
            .collect();
        let c = cand.len();
        if c == 0 {
            break;
        }
        let factor = ((i as f64 / 100.0).log10() + 1.0).clamp(0.0, 1.0);
        let nrem = ((c as f64 * factor).ceil() as usize).clamp(1, c);
        // top nrem by (cross desc, hash desc)
        if nrem < c {
            cand.select_nth_unstable_by(nrem - 1, |a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        }
        for &(_, _, s) in &cand[..nrem] {
            fold[s as usize] = DROPPED;
            st.dropped += 1;
        }
        i += 1;
    }
    st.moved = (0..n)
        .filter(|&s| fold[s] < k && fold[s] != initial[s])
        .count() as u64;
    st
}

/// For every node of fold `from`, the maximum identity over above-coverage edges to a node of fold
/// `to` (either edge direction); 0 where there is none. Nodes of other folds get 0.
pub fn max_identity_between(
    n: usize,
    e: &Edges,
    fold: &[u32],
    from: u32,
    to: u32,
) -> Result<Vec<f32>, String> {
    e.check(n)?;
    if fold.len() != n {
        return Err("fold length != n".into());
    }
    let m = e.q.len();
    let chunk = (m / (pool().current_num_threads() * 4)).max(1 << 16);
    let out = pool().install(|| {
        (0..m)
            .into_par_iter()
            .step_by(chunk)
            .fold(
                || vec![0f32; n],
                |mut acc, start| {
                    for i in start..(start + chunk).min(m) {
                        if e.cov[i].is_nan()
                            || e.cov[i] < e.min_cov
                            || e.w[i].is_nan()
                            || e.w[i] <= 0.0
                        {
                            continue;
                        }
                        let (a, b) = (e.q[i] as usize, e.t[i] as usize);
                        if fold[a] == from && fold[b] == to && e.w[i] > acc[a] {
                            acc[a] = e.w[i];
                        }
                        if fold[b] == from && fold[a] == to && e.w[i] > acc[b] {
                            acc[b] = e.w[i];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0f32; n],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        if y > *x {
                            *x = y;
                        }
                    }
                    a
                },
            )
    });
    Ok(out)
}

/// Largest above-threshold identity between two nodes of different (alive) folds; 0 if none.
/// Used to verify prune.
pub fn max_cross_identity(n: usize, e: &Edges, fold: &[u32], k: u32) -> f32 {
    let mut mx = 0f32;
    for i in 0..e.q.len() {
        let (a, b) = (e.q[i] as usize, e.t[i] as usize);
        if n > a && n > b && fold[a] < k && fold[b] < k && fold[a] != fold[b] && e.keep(i) {
            mx = mx.max(e.w[i]);
        }
    }
    mx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edges<'a>(
        q: &'a [u32],
        t: &'a [u32],
        w: &'a [f32],
        cov: &'a [f32],
        min_w: f32,
        min_cov: f32,
    ) -> Edges<'a> {
        Edges {
            q,
            t,
            w,
            cov,
            min_w,
            min_cov,
        }
    }

    // Hand-made graph: edges (0-1, 60%), (1-2, 40%), (3-4, 90%), (2-3, 55% but 30% coverage), node 5 isolated.
    const Q: [u32; 4] = [0, 1, 3, 2];
    const T: [u32; 4] = [1, 2, 4, 3];
    const W: [f32; 4] = [60.0, 40.0, 90.0, 55.0];
    const C: [f32; 4] = [100.0, 100.0, 100.0, 30.0];

    #[test]
    fn components_by_hand() {
        // min identity 50, no coverage: {0,1} {2,3,4} {5}   (1-2 is 40 < 50, 2-3 is 55 >= 50)
        let l = components(6, &edges(&Q, &T, &W, &C, 50.0, 0.0)).unwrap();
        assert_eq!(l, vec![0, 0, 1, 1, 1, 2]);
        // min identity 40: everything but 5 in one component
        let l = components(6, &edges(&Q, &T, &W, &C, 40.0, 0.0)).unwrap();
        assert_eq!(l, vec![0, 0, 0, 0, 0, 1]);
        // identity 40 and coverage 50: edge 2-3 removed: {0,1,2} {3,4} {5}
        let l = components(6, &edges(&Q, &T, &W, &C, 40.0, 50.0)).unwrap();
        assert_eq!(l, vec![0, 0, 0, 1, 1, 2]);
        // boundary: identity exactly 60 counts (>=)
        let l = components(6, &edges(&Q, &T, &W, &C, 60.0, 0.0)).unwrap();
        assert_eq!(l, vec![0, 0, 1, 2, 2, 3]);
    }

    #[test]
    fn components_reject_bad_ids() {
        assert!(components(3, &edges(&[0], &[5], &[90.0], &[100.0], 0.0, 0.0)).is_err());
    }

    #[test]
    fn capped_linkage_by_hand() {
        // chain 0-1 (90), 1-2 (80), 2-3 (70); cap 2: merges 0-1 first, then 1-2 refused (size 3), 2-3 ok
        let (q, t, w, c) = (
            [0u32, 1, 2],
            [1u32, 2, 3],
            [90.0f32, 80.0, 70.0],
            [100.0f32; 3],
        );
        let l = capped_single_linkage(4, &edges(&q, &t, &w, &c, 50.0, 0.0), 2).unwrap();
        assert_eq!(l, vec![0, 0, 1, 1]);
        // cap 4: one group
        let l = capped_single_linkage(4, &edges(&q, &t, &w, &c, 50.0, 0.0), 4).unwrap();
        assert_eq!(l, vec![0, 0, 0, 0]);
    }

    #[test]
    fn assign_groups_largest_first_deficit() {
        // sizes 6,3,1 and fractions .6/.3/.1 -> each group to its own fold (deficits 6,3,1... largest first)
        let f = assign_groups(&[1, 6, 3], &[0.6, 0.3, 0.1], 0).unwrap();
        assert_eq!(f, vec![2, 0, 1]);
        // many singletons are distributed in proportion
        let f = assign_groups(&vec![1; 100], &[0.8, 0.1, 0.1], 7).unwrap();
        let c: Vec<usize> = (0..3)
            .map(|k| f.iter().filter(|&&x| x == k).count())
            .collect();
        assert_eq!(c, vec![80, 10, 10]);
        // deterministic and seed dependent
        let s: Vec<u64> = (0..50).map(|i| 1 + (i % 5)).collect();
        assert_eq!(
            assign_groups(&s, &[0.5, 0.5], 3).unwrap(),
            assign_groups(&s, &[0.5, 0.5], 3).unwrap()
        );
        assert_ne!(
            assign_groups(&s, &[0.5, 0.5], 3).unwrap(),
            assign_groups(&s, &[0.5, 0.5], 4).unwrap()
        );
    }

    #[test]
    fn prune_drops_one_endpoint_of_a_bridge() {
        // two triangles (0,1,2) in fold 0 and (3,4,5) in fold 1, bridge 2-3. Nobody has more neighbours
        // in the other fold (node 2: 2 own vs 1 other), so no move; c = 2 (nodes 2 and 3) and the first
        // iteration removes ceil(2 * max(0, log10(.01)+1)) = 0 -> at least 1 node: exactly one of {2,3}.
        let q = [0u32, 1, 0, 3, 4, 3, 2];
        let t = [1u32, 2, 2, 4, 5, 5, 3];
        let (w, c) = ([90.0f32; 7], [100.0f32; 7]);
        let csr = build_csr(6, &edges(&q, &t, &w, &c, 50.0, 0.0)).unwrap();
        let mut fold = vec![0, 0, 0, 1, 1, 1];
        let st = prune(&csr, &mut fold, 2, 1, true);
        assert_eq!((st.moved, st.dropped), (0, 1));
        assert!(fold[2] == DROPPED || fold[3] == DROPPED);
        assert_eq!(fold.iter().filter(|&&f| f == DROPPED).count(), 1);
        assert_eq!(
            max_cross_identity(6, &edges(&q, &t, &w, &c, 50.0, 0.0), &fold, 2),
            0.0
        );
    }

    #[test]
    fn prune_moves_a_misplaced_node() {
        // node 2 starts in fold 0 but all three neighbours (3,4,5; a triangle) are in fold 1: it moves,
        // nothing is dropped. Nodes 0,1 (fold 0) are connected to each other only.
        let q = [0u32, 3, 4, 3, 2, 2, 2];
        let t = [1u32, 4, 5, 5, 3, 4, 5];
        let (w, c) = ([80.0f32; 7], [100.0f32; 7]);
        let e = edges(&q, &t, &w, &c, 50.0, 0.0);
        let csr = build_csr(6, &e).unwrap();
        let mut fold = vec![0, 0, 0, 1, 1, 1];
        let st = prune(&csr, &mut fold, 2, 1, true);
        assert_eq!((st.moved, st.moved_events, st.dropped), (1, 1, 0));
        assert_eq!(fold, vec![0, 0, 1, 1, 1, 1]);
        // without the move step the same node is dropped instead (it has 3 cross edges)
        let mut fold = vec![0, 0, 0, 1, 1, 1];
        let st = prune(&csr, &mut fold, 2, 1, false);
        assert_eq!((st.moved, st.dropped), (0, 1));
        assert_eq!(fold[2], DROPPED);
    }

    #[test]
    fn csr_dedups_and_drops_self_loops() {
        let q = [0u32, 1, 0, 2];
        let t = [1u32, 0, 1, 2];
        let (w, c) = ([90.0f32; 4], [100.0f32; 4]);
        let csr = build_csr(3, &edges(&q, &t, &w, &c, 50.0, 0.0)).unwrap();
        assert_eq!(csr.row(0), &[1]);
        assert_eq!(csr.row(1), &[0]);
        assert_eq!(csr.row(2), &[] as &[u32]);
    }

    #[test]
    fn max_identity_by_hand() {
        // folds: 0,1 train(0); 2,3 test(1); 4 valid(2). hits: 2->0 70, 3->1 40 and 1->3 55 (reverse dir), 3->4 99
        let q = [2u32, 3, 1, 3];
        let t = [0u32, 1, 3, 4];
        let (w, c) = ([70.0f32, 40.0, 55.0, 99.0], [100.0f32; 4]);
        let fold = [0u32, 0, 1, 1, 2];
        let r = max_identity_between(5, &edges(&q, &t, &w, &c, 0.0, 0.0), &fold, 1, 0).unwrap();
        assert_eq!(r, vec![0.0, 0.0, 70.0, 55.0, 0.0]);
        // coverage filter removes the 55 (coverage 100 everywhere here, so use min_cov above it)
        let r = max_identity_between(5, &edges(&q, &t, &w, &c, 0.0, 101.0), &fold, 1, 0).unwrap();
        assert!(r.iter().all(|&x| x == 0.0));
    }

    fn random_graph(n: usize, m: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>) {
        let mut r = SplitMix64(seed);
        let (mut q, mut t, mut w, mut c) = (vec![], vec![], vec![], vec![]);
        for _ in 0..m {
            q.push(r.below(n) as u32);
            t.push(r.below(n) as u32);
            w.push(20.0 + (r.below(800) as f32) / 10.0);
            c.push(50.0 + (r.below(500) as f32) / 10.0);
        }
        (q, t, w, c)
    }

    #[test]
    fn property_prune_separates_and_components_stay_whole() {
        for seed in 0..40u64 {
            let n = 30 + (seed as usize * 7) % 200;
            let m = n * (1 + (seed as usize) % 3);
            let (q, t, w, c) = random_graph(n, m, seed);
            let min_w = 50.0 + (seed % 4) as f32 * 5.0;
            let e = edges(&q, &t, &w, &c, min_w, 60.0);
            // components never separate an above-threshold edge
            let lab = components(n, &e).unwrap();
            for i in 0..m {
                if e.keep(i) {
                    assert_eq!(lab[q[i] as usize], lab[t[i] as usize]);
                }
            }
            // group sizes -> folds: whole components go to one fold
            let ng = *lab.iter().max().unwrap() as usize + 1;
            let mut sizes = vec![0u64; ng];
            lab.iter().for_each(|&l| sizes[l as usize] += 1);
            let gf = assign_groups(&sizes, &[0.8, 0.1, 0.1], seed).unwrap();
            let fold: Vec<u32> = lab.iter().map(|&l| gf[l as usize]).collect();
            assert_eq!(max_cross_identity(n, &e, &fold, 3), 0.0);
            // capped linkage -> arbitrary initial partition -> prune must separate completely
            let cap = (n / 10).max(1) as u32;
            let cl = capped_single_linkage(n, &e, cap).unwrap();
            let mut cs = vec![0u64; *cl.iter().max().unwrap() as usize + 1];
            cl.iter().for_each(|&l| cs[l as usize] += 1);
            assert!(cs.iter().all(|&s| s <= cap as u64));
            let gf = assign_groups(&cs, &[0.5, 0.25, 0.25], seed).unwrap();
            let init: Vec<u32> = cl.iter().map(|&l| gf[l as usize]).collect();
            let csr = build_csr(n, &e).unwrap();
            for do_move in [true, false] {
                let mut fold = init.clone();
                let st = prune(&csr, &mut fold, 3, seed, do_move);
                assert!(max_cross_identity(n, &e, &fold, 3) == 0.0, "seed {seed}");
                let dropped = fold.iter().filter(|&&f| f == DROPPED).count() as u64;
                assert_eq!(dropped, st.dropped);
                assert!(do_move || st.moved == 0);
                // no node that has no above-threshold edge is dropped or moved
                for s in 0..n {
                    if csr.row(s).is_empty() {
                        assert_eq!(fold[s], init[s]);
                    }
                }
            }
        }
    }

    #[test]
    fn prune_is_deterministic() {
        let (q, t, w, c) = random_graph(300, 600, 5);
        let e = edges(&q, &t, &w, &c, 50.0, 0.0);
        let csr = build_csr(300, &e).unwrap();
        let init: Vec<u32> = (0..300).map(|i| (i % 3) as u32).collect();
        let (mut a, mut b) = (init.clone(), init.clone());
        assert_eq!(
            prune(&csr, &mut a, 3, 9, true),
            prune(&csr, &mut b, 3, 9, true)
        );
        assert_eq!(a, b);
    }
}
