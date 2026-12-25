//! The column set shared by every annotation reader (GAF, GPAD, UniProt flat file).

use crate::strcol::{OffsetOverflow, StrCol};

/// One annotation table in Arrow layout. Row `i` of every column belongs together.
#[derive(Debug, Default)]
pub struct AnnotColumns {
    pub protein: StrCol,
    pub term: StrCol,
    pub aspect: StrCol,
    pub evidence: StrCol,
    pub qualifier: StrCol,
    /// days since 1970-01-01; `date_valid[i] == false` means null
    pub date: Vec<i32>,
    pub date_valid: Vec<bool>,
    pub assigned_by: StrCol,
    pub taxon: Vec<i32>,
    pub taxon_valid: Vec<bool>,
    pub reference: StrCol,
    pub with_from: StrCol,
    /// lines that were not annotations (header, blank, malformed)
    pub n_skipped: u64,
    /// `!`-header key/value pairs worth keeping
    pub meta: Vec<(String, String)>,
}

impl AnnotColumns {
    pub fn new() -> Self {
        Self {
            protein: StrCol::new(),
            term: StrCol::new(),
            aspect: StrCol::new(),
            evidence: StrCol::new(),
            qualifier: StrCol::new(),
            date: Vec::new(),
            date_valid: Vec::new(),
            assigned_by: StrCol::new(),
            taxon: Vec::new(),
            taxon_valid: Vec::new(),
            reference: StrCol::new(),
            with_from: StrCol::new(),
            n_skipped: 0,
            meta: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.protein.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn push_date(&mut self, d: Option<i32>) {
        self.date.push(d.unwrap_or(0));
        self.date_valid.push(d.is_some());
    }

    #[inline]
    pub fn push_taxon(&mut self, t: Option<i32>) {
        self.taxon.push(t.unwrap_or(0));
        self.taxon_valid.push(t.is_some());
    }

    /// Every column must have the same length, and no string column may have overflowed.
    pub fn check(&self) -> Result<(), OffsetOverflow> {
        self.protein.check("protein")?;
        self.term.check("term")?;
        self.aspect.check("aspect")?;
        self.evidence.check("evidence")?;
        self.qualifier.check("qualifier")?;
        self.assigned_by.check("assigned_by")?;
        self.reference.check("reference")?;
        self.with_from.check("with_from")?;
        let n = self.len();
        debug_assert!(
            [
                self.term.len(),
                self.aspect.len(),
                self.evidence.len(),
                self.qualifier.len(),
                self.assigned_by.len(),
                self.reference.len(),
                self.with_from.len(),
                self.date.len(),
                self.taxon.len(),
            ]
            .iter()
            .all(|&l| l == n)
        );
        Ok(())
    }
}

/// `taxon:9606|taxon:1234` or `NCBITaxon:9606` -> 9606 (the first one only).
pub fn parse_taxon(field: &[u8]) -> Option<i32> {
    let first = field.split(|&c| c == b'|').next()?;
    let digits = match first.iter().rposition(|&c| c == b':') {
        Some(p) => &first[p + 1..],
        None => first,
    };
    if digits.is_empty() || !digits.iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut v: i64 = 0;
    for c in digits {
        v = v * 10 + (c - b'0') as i64;
        if v > i32::MAX as i64 {
            return None;
        }
    }
    Some(v as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taxa() {
        assert_eq!(parse_taxon(b"taxon:9606"), Some(9606));
        assert_eq!(parse_taxon(b"taxon:9606|taxon:10090"), Some(9606));
        assert_eq!(parse_taxon(b"NCBITaxon:562"), Some(562));
        assert_eq!(parse_taxon(b"9606"), Some(9606));
        assert_eq!(parse_taxon(b""), None);
        assert_eq!(parse_taxon(b"taxon:"), None);
    }
}
