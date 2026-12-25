//! pf-transfer: pure Rust, no Python types. Bindings live in crates/pf-py/src/.
//!
//! One kernel, `transfer`, turns a list of weighted hits (query -> training protein) and the training label
//! matrix (CSR, proteins x terms) into a CSR score matrix (queries x terms). Four normalisations cover the
//! published methods (see docs/predictors.md):
//!
//! | `Norm`             | score(q, f)                                   | method                                   |
//! |--------------------|-----------------------------------------------|------------------------------------------|
//! | `SumOverWeightSum` | sum_{s: f in T_s} w_s / sum_s w_s             | DeepGOPlus DiamondScore, BLAST-KNN       |
//! | `SumOverCount`     | sum_{s: f in T_s} w_s / n_hits                | goPredSim reliability index              |
//! | `Max`              | max_{s: f in T_s} w_s                         | CAFA BLAST baseline (w = identity)       |
//! | `MaxOverMax`       | max_{s: f in T_s} w_s / max_s w_s             | DeepGOPlus DiamondBLAST                  |
//!
//! Sums over `s` run over ALL hits of the query to training proteins, also those without annotations.
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    SumOverWeightSum,
    SumOverCount,
    Max,
    MaxOverMax,
}

impl Norm {
    pub fn parse(s: &str) -> Option<Norm> {
        match s {
            "sum_over_weight_sum" => Some(Norm::SumOverWeightSum),
            "sum_over_count" => Some(Norm::SumOverCount),
            "max" => Some(Norm::Max),
            "max_over_max" => Some(Norm::MaxOverMax),
            _ => None,
        }
    }
}

/// What to do with several hits of the same (query, target) pair (several HSPs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dup {
    /// every row is a separate hit
    Keep,
    /// the last row (in input order) wins; this is what the DeepGOPlus scripts do (dict overwrite)
    Last,
    /// the largest weight wins
    Max,
    /// weights are added
    Sum,
}

impl Dup {
    pub fn parse(s: &str) -> Option<Dup> {
        match s {
            "keep" => Some(Dup::Keep),
            "last" => Some(Dup::Last),
            "max" => Some(Dup::Max),
            "sum" => Some(Dup::Sum),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub norm: Norm,
    pub dup: Dup,
    /// keep only the `top_k` hits with the largest weight per query (ties: smaller target index first); 0 = all
    pub top_k: usize,
    /// number of worker threads; 0 = rayon default
    pub threads: usize,
}

pub struct Hits<'a> {
    pub query: &'a [i32],
    pub target: &'a [i32],
    pub weight: &'a [f32],
}

pub struct Labels<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [i32],
    pub n_terms: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub n_hits: u64,
    /// hits whose query index is negative (query not requested)
    pub ignored_query: u64,
    /// hits whose target index is negative or >= n_train (target is not a training protein)
    pub ignored_target: u64,
    /// rows removed by merging duplicates of the same (query, target) pair
    pub merged_duplicates: u64,
    /// hits dropped by `top_k`
    pub dropped_top_k: u64,
    pub queries_with_hits: u64,
}

pub struct Output {
    pub indptr: Vec<i64>,
    pub indices: Vec<i32>,
    pub data: Vec<f32>,
    pub stats: Stats,
}

fn validate(n_queries: usize, hits: &Hits, labels: &Labels, norm: Norm) -> Result<(), String> {
    let h = hits.query.len();
    if hits.target.len() != h || hits.weight.len() != h {
        return Err("hit arrays differ in length".into());
    }
    if h > u32::MAX as usize {
        return Err("more than 2^32-1 hits in one call; split the queries".into());
    }
    if labels.indptr.is_empty() || labels.indptr[0] != 0 {
        return Err("label indptr must start with 0".into());
    }
    let n_train = labels.indptr.len() - 1;
    if *labels.indptr.last().unwrap() as usize != labels.indices.len() {
        return Err("label indptr does not match indices".into());
    }
    if labels.indptr.windows(2).any(|w| w[1] < w[0]) {
        return Err("label indptr is not monotone".into());
    }
    if labels.indices.iter().any(|&t| t < 0 || t as usize >= labels.n_terms) {
        return Err("label term index out of range".into());
    }
    let _ = n_train;
    if let Some(&q) = hits.query.iter().find(|&&q| q >= 0 && q as usize >= n_queries) {
        return Err(format!("query index {q} >= n_queries {n_queries}"));
    }
    if hits.weight.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("hit weights must be finite and >= 0".into());
    }
    if matches!(norm, Norm::Max | Norm::SumOverCount) && hits.weight.iter().any(|&w| w > 1.0) {
        return Err("weights must be <= 1 for the norms 'max' and 'sum_over_count' (scores are in [0, 1])".into());
    }
    Ok(())
}

/// Group hit positions by query. Returns (offsets[n_queries+1], order) where order lists hit positions in
/// input order within each query; hits with negative query are excluded. If the hits are already sorted by
/// query, `order` is None and positions are contiguous.
fn group_by_query(n_queries: usize, query: &[i32]) -> (Vec<usize>, Option<Vec<u32>>, u64) {
    let mut ignored = 0u64;
    let mut sorted = true;
    let mut prev = i32::MIN;
    let mut counts = vec![0usize; n_queries + 1];
    for &q in query {
        if q < 0 {
            ignored += 1;
            sorted = false; // negative queries break contiguity: use the general path
            continue;
        }
        if q < prev {
            sorted = false;
        }
        prev = q;
        counts[q as usize + 1] += 1;
    }
    for i in 0..n_queries {
        counts[i + 1] += counts[i];
    }
    if sorted {
        return (counts, None, ignored);
    }
    let mut next = counts.clone();
    let mut order = vec![0u32; counts[n_queries]];
    for (pos, &q) in query.iter().enumerate() {
        if q >= 0 {
            let slot = &mut next[q as usize];
            order[*slot] = pos as u32;
            *slot += 1;
        }
    }
    (counts, Some(order), ignored)
}

struct Scratch {
    acc: Vec<f64>,
    stamp: Vec<u32>,
    touched: Vec<u32>,
    hits: Vec<(i32, f32)>,
}

struct ChunkOut {
    counts: Vec<u32>,
    indices: Vec<i32>,
    data: Vec<f32>,
    ignored_target: u64,
    merged: u64,
    dropped_top_k: u64,
    with_hits: u64,
}

pub fn transfer(n_queries: usize, hits: &Hits, labels: &Labels, p: &Params) -> Result<Output, String> {
    validate(n_queries, hits, labels, p.norm)?;
    let n_hits = hits.query.len() as u64;
    let (offsets, order, ignored_query) = group_by_query(n_queries, hits.query);
    let n_train = labels.indptr.len() - 1;

    let run = || {
        const CHUNK: usize = 512;
        let n_chunks = n_queries.div_ceil(CHUNK);
        let outs: Vec<ChunkOut> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || Scratch {
                    acc: vec![0.0; labels.n_terms],
                    stamp: vec![0; labels.n_terms],
                    touched: Vec::new(),
                    hits: Vec::new(),
                },
                |sc, c| {
                    let lo = c * CHUNK;
                    let hi = ((c + 1) * CHUNK).min(n_queries);
                    let mut out = ChunkOut {
                        counts: Vec::with_capacity(hi - lo),
                        indices: Vec::new(),
                        data: Vec::new(),
                        ignored_target: 0,
                        merged: 0,
                        dropped_top_k: 0,
                        with_hits: 0,
                    };
                    for q in lo..hi {
                        let before = out.indices.len();
                        score_query(q, hits, order.as_deref(), &offsets, labels, n_train, p, sc, &mut out);
                        out.counts.push((out.indices.len() - before) as u32);
                    }
                    out
                },
            )
            .collect();
        outs
    };
    let outs = if p.threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(p.threads)
            .build()
            .map_err(|e| e.to_string())?;
        pool.install(run)
    } else {
        run()
    };

    let nnz: usize = outs.iter().map(|o| o.indices.len()).sum();
    let mut indptr = Vec::with_capacity(n_queries + 1);
    indptr.push(0i64);
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    let mut stats = Stats { n_hits, ignored_query, ..Default::default() };
    for o in outs {
        for c in &o.counts {
            let last = *indptr.last().unwrap();
            indptr.push(last + *c as i64);
        }
        indices.extend_from_slice(&o.indices);
        data.extend_from_slice(&o.data);
        stats.ignored_target += o.ignored_target;
        stats.merged_duplicates += o.merged;
        stats.dropped_top_k += o.dropped_top_k;
        stats.queries_with_hits += o.with_hits;
    }
    Ok(Output { indptr, indices, data, stats })
}

#[allow(clippy::too_many_arguments)]
fn score_query(
    q: usize,
    hits: &Hits,
    order: Option<&[u32]>,
    offsets: &[usize],
    labels: &Labels,
    n_train: usize,
    p: &Params,
    sc: &mut Scratch,
    out: &mut ChunkOut,
) {
    let (lo, hi) = (offsets[q], offsets[q + 1]);
    sc.hits.clear();
    for k in lo..hi {
        let pos = match order {
            Some(o) => o[k] as usize,
            None => k,
        };
        let t = hits.target[pos];
        if t < 0 || t as usize >= n_train {
            out.ignored_target += 1;
            continue;
        }
        sc.hits.push((t, hits.weight[pos]));
    }
    if sc.hits.is_empty() {
        return;
    }
    // duplicates of the same target (stable sort keeps the input order, so "last" is well defined)
    if p.dup != Dup::Keep {
        let n0 = sc.hits.len();
        sc.hits.sort_by_key(|h| h.0);
        let mut w = 0usize;
        for r in 0..n0 {
            if w > 0 && sc.hits[w - 1].0 == sc.hits[r].0 {
                let (_, x) = sc.hits[r];
                let cur = &mut sc.hits[w - 1].1;
                match p.dup {
                    Dup::Last => *cur = x,
                    Dup::Max => *cur = cur.max(x),
                    Dup::Sum => *cur += x,
                    Dup::Keep => unreachable!(),
                }
            } else {
                sc.hits[w] = sc.hits[r];
                w += 1;
            }
        }
        sc.hits.truncate(w);
        out.merged += (n0 - w) as u64;
    }
    if p.top_k > 0 && sc.hits.len() > p.top_k {
        let cmp = |a: &(i32, f32), b: &(i32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        sc.hits.select_nth_unstable_by(p.top_k - 1, cmp);
        out.dropped_top_k += (sc.hits.len() - p.top_k) as u64;
        sc.hits.truncate(p.top_k);
    }
    out.with_hits += 1;

    let (mut wsum, mut wmax) = (0.0f64, 0.0f64);
    for &(_, w) in &sc.hits {
        wsum += w as f64;
        wmax = wmax.max(w as f64);
    }
    let count = sc.hits.len() as f64;
    let denom = match p.norm {
        Norm::SumOverWeightSum => wsum,
        Norm::SumOverCount => count,
        Norm::Max => 1.0,
        Norm::MaxOverMax => wmax,
    };
    if denom <= 0.0 {
        return; // all weights zero: no information
    }
    let stamp = q as u32 + 1;
    sc.touched.clear();
    let is_max = matches!(p.norm, Norm::Max | Norm::MaxOverMax);
    for &(t, w) in &sc.hits {
        let w = w as f64;
        let (a, b) = (labels.indptr[t as usize] as usize, labels.indptr[t as usize + 1] as usize);
        for &f in &labels.indices[a..b] {
            let f = f as usize;
            if sc.stamp[f] != stamp {
                sc.stamp[f] = stamp;
                sc.acc[f] = w;
                sc.touched.push(f as u32);
            } else if is_max {
                if w > sc.acc[f] {
                    sc.acc[f] = w;
                }
            } else {
                sc.acc[f] += w;
            }
        }
    }
    sc.touched.sort_unstable();
    for &f in &sc.touched {
        let v = (sc.acc[f as usize] / denom).clamp(0.0, 1.0) as f32;
        if v > 0.0 {
            out.indices.push(f as i32);
            out.data.push(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Training: t0 -> {0,1}, t1 -> {0,2}, t2 -> {3}, t3 -> {} ; 4 terms.
    fn labels() -> (Vec<i64>, Vec<i32>) {
        (vec![0, 2, 4, 5, 5], vec![0, 1, 0, 2, 3])
    }

    fn run(q: &[i32], t: &[i32], w: &[f32], nq: usize, norm: Norm, dup: Dup, top_k: usize) -> Output {
        let (ip, ix) = labels();
        transfer(
            nq,
            &Hits { query: q, target: t, weight: w },
            &Labels { indptr: &ip, indices: &ix, n_terms: 4 },
            &Params { norm, dup, top_k, threads: 2 },
        )
        .unwrap()
    }

    fn dense(o: &Output, nq: usize) -> Vec<Vec<f32>> {
        let mut m = vec![vec![0.0f32; 4]; nq];
        for r in 0..nq {
            for k in o.indptr[r] as usize..o.indptr[r + 1] as usize {
                m[r][o.indices[k] as usize] = o.data[k];
            }
        }
        m
    }

    #[test]
    fn weight_sum_by_hand() {
        // query 0: hits t0 (w=3), t1 (w=1), t3 (w=4, no labels, still in the denominator): total 8
        // term0 = (3+1)/8 = .5 ; term1 = 3/8 ; term2 = 1/8 ; term3 = 0
        // query 1: hit t2 (w=2) and a non-training target 9: term3 = 2/2 = 1
        let o = run(&[0, 0, 1, 0, 1], &[0, 1, 2, 3, 9], &[3.0, 1.0, 2.0, 4.0, 7.0], 3, Norm::SumOverWeightSum, Dup::Keep, 0);
        let m = dense(&o, 3);
        assert_eq!(m[0], vec![0.5, 0.375, 0.125, 0.0]);
        assert_eq!(m[1], vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(m[2], vec![0.0; 4]);
        assert_eq!(o.stats.ignored_target, 1);
        assert_eq!(o.stats.queries_with_hits, 2);
    }

    #[test]
    fn max_and_max_over_max() {
        // query 0 hits t0 (.8), t1 (.5), t2 (.3): max: term0 .8, term1 .8, term2 .5, term3 .3
        let o = run(&[0, 0, 0], &[0, 1, 2], &[0.8, 0.5, 0.3], 1, Norm::Max, Dup::Keep, 0);
        assert_eq!(dense(&o, 1)[0], vec![0.8, 0.8, 0.5, 0.3]);
        // max over max with weights 8,5,3: divide by 8
        let o = run(&[0, 0, 0], &[0, 1, 2], &[8.0, 5.0, 3.0], 1, Norm::MaxOverMax, Dup::Keep, 0);
        assert_eq!(dense(&o, 1)[0], vec![1.0, 1.0, 0.625, 0.375]);
    }

    #[test]
    fn count_norm_and_duplicates() {
        // two rows for (0, t0): keep -> 2 hits; last -> one hit w=.2; max -> .6; sum -> .8
        let q = [0, 0, 0];
        let t = [0, 0, 2];
        let w = [0.6, 0.2, 0.5];
        let o = run(&q, &t, &w, 1, Norm::SumOverCount, Dup::Keep, 0);
        assert!((dense(&o, 1)[0][0] - (0.6 + 0.2) / 3.0).abs() < 1e-7);
        let o = run(&q, &t, &w, 1, Norm::SumOverCount, Dup::Last, 0);
        assert!((dense(&o, 1)[0][0] - 0.2 / 2.0).abs() < 1e-7);
        assert_eq!(o.stats.merged_duplicates, 1);
        let o = run(&q, &t, &w, 1, Norm::SumOverCount, Dup::Max, 0);
        assert!((dense(&o, 1)[0][0] - 0.6 / 2.0).abs() < 1e-7);
        let o = run(&q, &t, &w, 1, Norm::SumOverCount, Dup::Sum, 0);
        assert!((dense(&o, 1)[0][0] - 0.8 / 2.0).abs() < 1e-7);
    }

    #[test]
    fn top_k_keeps_largest() {
        // weights 5,4,3 on t0,t1,t2; k=2 keeps t0,t1 : total 9 -> term0 9/9, term1 5/9, term2 4/9, term3 0
        let o = run(&[0, 0, 0], &[0, 1, 2], &[5.0, 4.0, 3.0], 1, Norm::SumOverWeightSum, Dup::Keep, 2);
        let m = dense(&o, 1);
        assert!((m[0][0] - 1.0).abs() < 1e-7 && (m[0][1] - 5.0 / 9.0).abs() < 1e-6);
        assert!((m[0][2] - 4.0 / 9.0).abs() < 1e-6 && m[0][3] == 0.0);
        assert_eq!(o.stats.dropped_top_k, 1);
    }

    #[test]
    fn unsorted_queries_equal_sorted() {
        let a = run(&[1, 0, 1, 0], &[0, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0], 2, Norm::SumOverWeightSum, Dup::Keep, 0);
        let b = run(&[0, 0, 1, 1], &[1, 2, 0, 2], &[2.0, 4.0, 1.0, 3.0], 2, Norm::SumOverWeightSum, Dup::Keep, 0);
        assert_eq!(dense(&a, 2), dense(&b, 2));
    }

    #[test]
    fn rejects_bad_weights() {
        let (ip, ix) = labels();
        let r = transfer(
            1,
            &Hits { query: &[0], target: &[0], weight: &[f32::NAN] },
            &Labels { indptr: &ip, indices: &ix, n_terms: 4 },
            &Params { norm: Norm::Max, dup: Dup::Keep, top_k: 0, threads: 1 },
        );
        assert!(r.is_err());
    }
}
