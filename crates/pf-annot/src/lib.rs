//! pf-annot: pure Rust, no Python types. Bindings live in crates/pf-py/src/.
//!
//! Streaming readers for the three annotation formats used in protein function benchmarks
//! (GAF, GPAD + GPI, UniProtKB flat file) and the accession matcher between two UniProt
//! releases. Every reader returns columns in Arrow's memory layout (`strcol::StrCol`), so the
//! Python side can wrap them without building one object per value.

pub mod annot;
pub mod compare;
pub mod eco;
pub mod gaf;
pub mod gpad;
pub mod reader;
pub mod strcol;
pub mod uniprot;

pub use annot::AnnotColumns;
pub use compare::{MatchResult, Side, match_proteins};
pub use strcol::StrCol;
pub use uniprot::ProteinColumns;
