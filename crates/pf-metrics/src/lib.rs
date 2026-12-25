//! Threshold sweeps for protein-function-prediction metrics.
//!
//! The crate knows nothing about ontologies.  It works on *already propagated* CSR matrices
//! (`pred` with scores, `truth` with 0/1 labels), one aspect id per column and one weight per
//! column (information accretion / information content; all-ones for the unweighted metrics).
//!
//! The quantities computed per aspect and per threshold are exactly the six columns of
//! CAFA-evaluator's confusion matrix (`n, tp, fp, fn, pr, rc`), summed over the benchmark
//! proteins of that aspect:
//!
//! * `n`  - number of proteins with at least one term predicted at score >= tau,
//! * `tp`, `fp`, `fn` - weight mass of true positives / false positives / false negatives,
//! * `pr` - sum over proteins of per-protein precision (0 where nothing is predicted),
//! * `rc` - sum over proteins of per-protein recall (0 where the protein has no truth terms).
//!
//! Normalisation (which denominator to use) is left to the caller.
//!
//! Complexity is O(nnz(pred) + nnz(truth) + n_proteins * n_aspects * n_thresholds); the score of
//! every predicted term is bucketed once (binary search over the threshold grid) and the buckets
//! are turned into the cumulative counts with one suffix sum per protein and aspect.

use rayon::prelude::*;

/// Number of statistics kept per aspect and threshold: `n, tp, fp, fn, pr, rc`.
pub const K: usize = 6;

/// Benchmark proteins of an aspect = proteins with >= 1 truth term of the aspect.
pub const GATE_ANY: u8 = 0;
/// Benchmark proteins = proteins with >= 1 truth term inside the evaluated term set.
pub const GATE_TOI: u8 = 1;
/// Every row is a benchmark protein, also rows without any truth term.
pub const GATE_ALL: u8 = 2;
/// Partial knowledge, as the CAFA-evaluator-PK fork does it: a protein counts as soon as it has
/// a truth term in the evaluated term set, *before* the terms known at t0 are removed.  (The
/// denominator `ne` is still the count after removal; the fork is inconsistent here on purpose
/// or by accident, and we reproduce it.)
pub const GATE_PK: u8 = 3;

/// Borrowed CSR matrix (indptr/indices/data as handed over from numpy).
pub struct CsrView<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [i32],
    pub data: &'a [f32],
}

impl<'a> CsrView<'a> {
    pub fn rows(&self) -> usize {
        self.indptr.len() - 1
    }
    #[inline]
    pub fn row(&self, i: usize) -> (&'a [i32], &'a [f32]) {
        let s = self.indptr[i] as usize;
        let e = self.indptr[i + 1] as usize;
        (&self.indices[s..e], &self.data[s..e])
    }
}

/// An empty CSR row pair, used when no `known` matrix is given.
const EMPTY_I: [i32; 0] = [];

/// Everything that is constant over the proteins.
pub struct SweepParams<'a> {
    /// Aspect of every column *within the evaluated term set*; -1 excludes the column.
    pub col_aspect: &'a [i32],
    /// Aspect of every column ignoring the evaluated-term mask; -1 = column of no aspect.
    /// Used only to decide which proteins are benchmark proteins of an aspect.
    pub col_aspect_full: &'a [i32],
    /// Column weights (information accretion).  `None` = all ones.
    pub weights: Option<&'a [f64]>,
    /// Ascending threshold grid.
    pub thresholds: &'a [f64],
    pub n_aspects: usize,
    /// Which proteins count as benchmark proteins of an aspect:
    /// * `GATE_ANY` (CAFA): at least one truth term of that aspect, whether or not that term is
    ///   in the evaluated term set;
    /// * `GATE_TOI` (DeepGO, partial knowledge): at least one truth term inside the evaluated,
    ///   not-already-known term set;
    /// * `GATE_ALL` (flat metrics): every row counts, also rows without any truth term.
    pub gate: u8,
}

impl SweepParams<'_> {
    #[inline]
    fn w(&self, c: usize) -> f64 {
        match self.weights {
            Some(w) => w[c],
            None => 1.0,
        }
    }
    fn n_tau(&self) -> usize {
        self.thresholds.len()
    }
}

/// Result of a full sweep.
pub struct SweepOut {
    /// `n_aspects * n_tau * K` statistics, C order.
    pub stats: Vec<f64>,
    /// Proteins with >= 1 truth term of the aspect (ignoring the evaluated-term mask).
    pub n_gt_any: Vec<i64>,
    /// Proteins with >= 1 truth term inside the evaluated, not-already-known term set.
    pub n_gt_toi: Vec<i64>,
}

/// Index of the highest threshold that is <= `s`, or -1 if `s` is below the whole grid.
#[inline]
fn bucket(thresholds: &[f64], s: f64) -> isize {
    thresholds.partition_point(|&t| t <= s) as isize - 1
}

/// Reusable per-thread buffers.
struct Scratch {
    hist_p: Vec<f64>,
    hist_tp: Vec<f64>,
    g: Vec<f64>,
    g_any: Vec<u8>,
    g_toi: Vec<u8>,
    g_toi_all: Vec<u8>,
}

impl Scratch {
    fn new(n_aspects: usize, n_tau: usize) -> Self {
        Scratch {
            hist_p: vec![0.0; n_aspects * n_tau],
            hist_tp: vec![0.0; n_aspects * n_tau],
            g: vec![0.0; n_aspects],
            g_any: vec![0; n_aspects],
            g_toi: vec![0; n_aspects],
            g_toi_all: vec![0; n_aspects],
        }
    }
    fn clear(&mut self) {
        self.hist_p.fill(0.0);
        self.hist_tp.fill(0.0);
        self.g.fill(0.0);
        self.g_any.fill(0);
        self.g_toi.fill(0);
        self.g_toi_all.fill(0);
    }
}

/// Statistics of one protein, written (accumulated or assigned) into `out`.
///
/// `out` has `n_aspects * n_tau * K` entries.  When `assign` is true the protein's own
/// contribution replaces the content of `out` (used for the per-protein statistics that the
/// bootstrap resamples); otherwise it is added.
#[allow(clippy::too_many_arguments)]
fn eval_protein(
    pred: (&[i32], &[f32]),
    truth: (&[i32], &[f32]),
    known: &[i32],
    p: &SweepParams,
    sc: &mut Scratch,
    out: &mut [f64],
    assign: bool,
    gates: &mut [u8],
) {
    let n_tau = p.n_tau();
    sc.clear();
    if assign {
        out.fill(0.0);
    }

    // ---- truth pass: weight mass per aspect, benchmark-protein flags -------------------------
    let mut ki = 0usize;
    for (&ci, &v) in truth.0.iter().zip(truth.1.iter()) {
        if v == 0.0 {
            continue;
        }
        let c = ci as usize;
        let af = p.col_aspect_full[c];
        if af >= 0 {
            sc.g_any[af as usize] = 1;
        }
        let at = p.col_aspect[c];
        if at >= 0 {
            sc.g_toi_all[at as usize] = 1;
        }
        while ki < known.len() && known[ki] < ci {
            ki += 1;
        }
        if ki < known.len() && known[ki] == ci {
            continue; // already known at t0: excluded from the evaluation of this protein
        }
        let a = p.col_aspect[c];
        if a >= 0 {
            sc.g[a as usize] += p.w(c);
            sc.g_toi[a as usize] = 1;
        }
    }

    // ---- prediction pass: bucket every predicted term by threshold ---------------------------
    let mut ti = 0usize;
    let mut ki = 0usize;
    for (&ci, &s) in pred.0.iter().zip(pred.1.iter()) {
        let c = ci as usize;
        let a = p.col_aspect[c];
        if a < 0 {
            continue;
        }
        while ki < known.len() && known[ki] < ci {
            ki += 1;
        }
        if ki < known.len() && known[ki] == ci {
            continue;
        }
        let b = bucket(p.thresholds, s as f64);
        if b < 0 {
            continue;
        }
        while ti < truth.0.len() && truth.0[ti] < ci {
            ti += 1;
        }
        let in_truth = ti < truth.0.len() && truth.0[ti] == ci && truth.1[ti] != 0.0;
        let w = p.w(c);
        let idx = a as usize * n_tau + b as usize;
        sc.hist_p[idx] += w;
        if in_truth {
            sc.hist_tp[idx] += w;
        }
    }

    // ---- suffix sums -> cumulative confusion matrix -------------------------------------------
    #[allow(clippy::needless_range_loop)]
    for a in 0..p.n_aspects {
        let gate = match p.gate {
            GATE_TOI => sc.g_toi[a],
            GATE_PK => sc.g_toi_all[a],
            GATE_ALL => 1,
            _ => sc.g_any[a],
        };
        gates[a] = gate;
        if gate == 0 {
            continue;
        }
        let g = sc.g[a];
        let mut cp = 0.0f64;
        let mut ct = 0.0f64;
        for k in (0..n_tau).rev() {
            cp += sc.hist_p[a * n_tau + k];
            ct += sc.hist_tp[a * n_tau + k];
            let base = (a * n_tau + k) * K;
            if cp > 0.0 {
                out[base] += 1.0;
                out[base + 4] += ct / cp;
            }
            out[base + 1] += ct;
            out[base + 2] += cp - ct;
            out[base + 3] += g - ct;
            if g > 0.0 {
                out[base + 5] += ct / g;
            }
        }
    }
}

/// Is this protein a benchmark protein of `aspect`?  (Truth pass only.)
fn gate_of(truth: (&[i32], &[f32]), known: &[i32], p: &SweepParams, aspect: usize) -> u8 {
    if p.gate == GATE_ALL {
        return 1;
    }
    let mut ki = 0usize;
    for (&ci, &v) in truth.0.iter().zip(truth.1.iter()) {
        if v == 0.0 {
            continue;
        }
        let c = ci as usize;
        if p.gate == GATE_ANY {
            if p.col_aspect_full[c] == aspect as i32 {
                return 1;
            }
            continue;
        }
        if p.gate == GATE_PK {
            if p.col_aspect[c] == aspect as i32 {
                return 1;
            }
            continue;
        }

        while ki < known.len() && known[ki] < ci {
            ki += 1;
        }
        if ki < known.len() && known[ki] == ci {
            continue;
        }
        if p.col_aspect[c] == aspect as i32 {
            return 1;
        }
    }
    0
}

/// Full sweep over all proteins, summing the per-protein statistics.
pub fn sweep(pred: &CsrView<'_>, truth: &CsrView<'_>, known: Option<&CsrView<'_>>, p: &SweepParams) -> SweepOut {
    let n_prot = truth.rows();
    assert_eq!(pred.rows(), n_prot, "pred and truth must have the same number of rows");
    let n_tau = p.n_tau();
    let size = p.n_aspects * n_tau * K;

    let init = || {
        (
            vec![0.0f64; size],
            vec![0i64; p.n_aspects],
            vec![0i64; p.n_aspects],
            Scratch::new(p.n_aspects, n_tau),
            vec![0u8; p.n_aspects],
        )
    };
    let (stats, n_gt_any, n_gt_toi) = (0..n_prot)
        .into_par_iter()
        .fold(init, |mut acc, i| {
            let (ref mut out, ref mut any, ref mut toi, ref mut sc, ref mut gates) = acc;
            let kr = match known {
                Some(k) => k.row(i).0,
                None => &EMPTY_I,
            };
            eval_protein(pred.row(i), truth.row(i), kr, p, sc, out, false, gates);
            for a in 0..p.n_aspects {
                if sc.g_any[a] == 1 {
                    any[a] += 1;
                }
                if sc.g_toi[a] == 1 {
                    toi[a] += 1;
                }
            }
            acc
        })
        .map(|(o, a, t, _, _)| (o, a, t))
        .reduce(
            || (vec![0.0f64; size], vec![0i64; p.n_aspects], vec![0i64; p.n_aspects]),
            |mut x, y| {
                for (u, v) in x.0.iter_mut().zip(y.0.iter()) {
                    *u += v;
                }
                for (u, v) in x.1.iter_mut().zip(y.1.iter()) {
                    *u += v;
                }
                for (u, v) in x.2.iter_mut().zip(y.2.iter()) {
                    *u += v;
                }
                x
            },
        );
    SweepOut { stats, n_gt_any, n_gt_toi }
}

/// Per-protein statistics for ONE aspect, for the bootstrap.
///
/// Returns `(stats, selected)` where `selected` lists the indices of the benchmark proteins of
/// the aspect (in increasing order) and `stats` is `selected.len() * n_tau * K`, C order.
pub fn sweep_per_protein(
    pred: &CsrView<'_>,
    truth: &CsrView<'_>,
    known: Option<&CsrView<'_>>,
    p: &SweepParams,
    aspect: usize,
) -> (Vec<f64>, Vec<i64>) {
    let n_prot = truth.rows();
    let n_tau = p.n_tau();
    let size = p.n_aspects * n_tau * K;

    // First pass (truth only, cheap): which proteins belong to this aspect's benchmark set?
    let flags: Vec<u8> = (0..n_prot)
        .into_par_iter()
        .map(|i| {
            let kr = match known {
                Some(k) => k.row(i).0,
                None => &EMPTY_I,
            };
            gate_of(truth.row(i), kr, p, aspect)
        })
        .collect();
    let selected: Vec<i64> = (0..n_prot).filter(|&i| flags[i] == 1).map(|i| i as i64).collect();

    let mut stats = vec![0.0f64; selected.len() * n_tau * K];
    stats
        .par_chunks_mut(n_tau * K)
        .zip(selected.par_iter())
        .for_each_init(
            || (Scratch::new(p.n_aspects, n_tau), vec![0.0f64; size], vec![0u8; p.n_aspects]),
            |(sc, out, gates), (dst, &i)| {
                let i = i as usize;
                let kr = match known {
                    Some(k) => k.row(i).0,
                    None => &EMPTY_I,
                };
                eval_protein(pred.row(i), truth.row(i), kr, p, sc, out, true, gates);
                dst.copy_from_slice(&out[aspect * n_tau * K..(aspect + 1) * n_tau * K]);
            },
        );
    (stats, selected)
}

/// Sum the rows of `stats` (`n_rows x n_cols`) selected by each row of `idx` (`n_rep x n_draw`).
///
/// This is the bootstrap: the replicate statistics are sums of the per-protein sufficient
/// statistics, so no metric is ever recomputed from the matrices.
pub fn resample_sum(stats: &[f64], n_cols: usize, idx: &[i64], n_draw: usize) -> Vec<f64> {
    let n_rep = idx.len() / n_draw;
    let mut out = vec![0.0f64; n_rep * n_cols];
    out.par_chunks_mut(n_cols)
        .zip(idx.par_chunks(n_draw))
        .for_each(|(dst, rows)| {
            for &r in rows {
                let s = r as usize * n_cols;
                for (d, v) in dst.iter_mut().zip(&stats[s..s + n_cols]) {
                    *d += v;
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed example: 3 proteins, 6 terms, one aspect, thresholds {0.3, 0.6}.
    ///
    /// truth:  p0 -> t0,t1   p1 -> t2        p2 -> (nothing)
    /// pred:   p0 -> t0=0.9, t3=0.4   p1 -> t2=0.2   p2 -> t5=0.8
    ///
    /// tau=0.3:  p0 predicts {t0,t3}: tp=1 fp=1 fn=1 pr=1/2 rc=1/2
    ///           p1 predicts {}     : tp=0 fp=0 fn=1 pr=-   rc=0
    ///           p2 is not a benchmark protein (no truth term) -> ignored
    ///   => n=1, tp=1, fp=1, fn=2, pr=0.5, rc=0.5
    /// tau=0.6:  p0 predicts {t0}   : tp=1 fp=0 fn=1 pr=1   rc=1/2
    ///           p1 predicts {}
    ///   => n=1, tp=1, fp=0, fn=2, pr=1.0, rc=0.5
    #[test]
    fn hand_computed_sweep() {
        let pred = CsrView {
            indptr: &[0, 2, 3, 4],
            indices: &[0, 3, 2, 5],
            data: &[0.9, 0.4, 0.2, 0.8],
        };
        let truth = CsrView {
            indptr: &[0, 2, 3, 3],
            indices: &[0, 1, 2],
            data: &[1.0, 1.0, 1.0],
        };
        let p = SweepParams {
            col_aspect: &[0; 6],
            col_aspect_full: &[0; 6],
            weights: None,
            thresholds: &[0.3, 0.6],
            n_aspects: 1,
            gate: GATE_ANY,
        };
        let out = sweep(&pred, &truth, None, &p);
        assert_eq!(out.n_gt_any, vec![2]);
        assert_eq!(out.stats[0..K], [1.0, 1.0, 1.0, 2.0, 0.5, 0.5]);
        assert_eq!(out.stats[K..2 * K], [1.0, 1.0, 0.0, 2.0, 1.0, 0.5]);
    }

    /// Same example with information-accretion weights: ia = [2,1,4,8,1,1].
    /// tau=0.3: p0 tp=2 (t0), fp=8 (t3), fn=1 (t1), pr=2/10, rc=2/3; p1 fn=4, rc=0
    #[test]
    fn hand_computed_weighted() {
        let pred = CsrView {
            indptr: &[0, 2, 3, 4],
            indices: &[0, 3, 2, 5],
            data: &[0.9, 0.4, 0.2, 0.8],
        };
        let truth = CsrView {
            indptr: &[0, 2, 3, 3],
            indices: &[0, 1, 2],
            data: &[1.0, 1.0, 1.0],
        };
        let ia = [2.0, 1.0, 4.0, 8.0, 1.0, 1.0];
        let p = SweepParams {
            col_aspect: &[0; 6],
            col_aspect_full: &[0; 6],
            weights: Some(&ia),
            thresholds: &[0.3],
            n_aspects: 1,
            gate: GATE_ANY,
        };
        let out = sweep(&pred, &truth, None, &p);
        assert_eq!(out.stats[0], 1.0); // n
        assert_eq!(out.stats[1], 2.0); // tp mass
        assert_eq!(out.stats[2], 8.0); // fp mass
        assert_eq!(out.stats[3], 1.0 + 4.0); // fn mass
        assert!((out.stats[4] - 0.2).abs() < 1e-12);
        assert!((out.stats[5] - 2.0 / 3.0).abs() < 1e-12);
    }

    /// Excluding a term (col_aspect = -1) must drop it from both sides.
    #[test]
    fn excluded_column() {
        let pred = CsrView { indptr: &[0, 2], indices: &[0, 3], data: &[0.9, 0.4] };
        let truth = CsrView { indptr: &[0, 2], indices: &[0, 1], data: &[1.0, 1.0] };
        let p = SweepParams {
            col_aspect: &[-1, 0, 0, 0, 0, 0],
            col_aspect_full: &[0; 6],
            weights: None,
            thresholds: &[0.3],
            n_aspects: 1,
            gate: GATE_ANY,
        };
        let out = sweep(&pred, &truth, None, &p);
        // t0 excluded: predicted {t3}, truth {t1} -> tp=0, fp=1, fn=1, pr=0, rc=0, n=1
        assert_eq!(out.stats[0..K], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(out.n_gt_any, vec![1]);
        assert_eq!(out.n_gt_toi, vec![1]);
    }

    /// Partial knowledge: terms known at t0 drop out of both sides for that protein.
    #[test]
    fn known_terms_excluded() {
        let pred = CsrView { indptr: &[0, 2], indices: &[0, 3], data: &[0.9, 0.4] };
        let truth = CsrView { indptr: &[0, 2], indices: &[0, 1], data: &[1.0, 1.0] };
        let known = CsrView { indptr: &[0, 1], indices: &[0], data: &[1.0] };
        let p = SweepParams {
            col_aspect: &[0; 6],
            col_aspect_full: &[0; 6],
            weights: None,
            thresholds: &[0.3],
            n_aspects: 1,
            gate: GATE_TOI,
        };
        let out = sweep(&pred, &truth, Some(&known), &p);
        // t0 known -> predicted {t3}, truth {t1}
        assert_eq!(out.stats[0..K], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(out.n_gt_toi, vec![1]);
    }

    #[test]
    fn resample_sum_is_a_row_sum() {
        let stats = vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0];
        let out = resample_sum(&stats, 2, &[0, 0, 2, 1], 2);
        assert_eq!(out, vec![2.0, 4.0, 110.0, 220.0]);
    }
}
