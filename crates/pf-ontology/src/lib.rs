//! pf-ontology: pure Rust, no Python types. Bindings live in crates/pf-py/src/.
//!
//! OBO parsing ([`obo`]), relation-filtered term graphs with ancestor closure ([`graph`]) and
//! sparse propagation / information accretion ([`sparse`]).
pub mod graph;
pub mod obo;
pub mod sparse;

use std::sync::OnceLock;

/// The rayon pool used by the parallel functions; size from `PROTFUNC_THREADS` (default: all cores).
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("PROTFUNC_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("rayon thread pool")
    })
}

#[cfg(test)]
mod tests;
