//! ECO evidence id -> GO (GAF) evidence code.
//!
//! GPAD stores evidence as an ECO identifier, not as the three-letter GAF code everybody filters
//! on. The mapping is the published one: `gaf-eco-mapping-derived.txt`, permanent URL
//! <http://purl.obolibrary.org/obo/eco/gaf-eco-mapping-derived.txt>, vendored under
//! `crates/pf-annot/data/` (downloaded 2026-12-25). Columns: ECO id, GAF code, optional
//! "Default" when the ECO term is the equivalent of that GAF code.

use std::collections::HashMap;
use std::sync::OnceLock;

const DERIVED: &str = include_str!("../data/gaf-eco-mapping-derived.txt");

fn table() -> &'static HashMap<&'static str, &'static str> {
    static T: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    T.get_or_init(|| {
        let mut m = HashMap::with_capacity(1500);
        for line in DERIVED.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut it = line.split('\t');
            let (Some(eco), Some(code)) = (it.next(), it.next()) else {
                continue;
            };
            let (eco, code) = (eco.trim(), code.trim());
            if eco.is_empty() || code.is_empty() {
                continue;
            }
            m.insert(eco, code);
        }
        m
    })
}

/// GAF evidence code for an ECO id, or `None` if the id is not in the published mapping.
pub fn gaf_code(eco: &str) -> Option<&'static str> {
    table().get(eco).copied()
}

/// Number of mappings loaded (used by the tests to catch a truncated data file).
pub fn len() -> usize {
    table().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_defaults() {
        // Values read out of the vendored file itself.
        assert_eq!(gaf_code("ECO:0000314"), Some("IDA"));
        assert_eq!(gaf_code("ECO:0000269"), Some("EXP"));
        assert_eq!(gaf_code("ECO:0000501"), Some("IEA"));
        assert_eq!(gaf_code("ECO:0007005"), Some("HDA"));
        assert_eq!(gaf_code("ECO:9999999"), None);
        assert!(len() > 1000, "mapping file looks truncated: {}", len());
    }
}
