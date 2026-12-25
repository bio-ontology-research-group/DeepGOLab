//! Match two protein tables (two UniProt releases) by accession.

use std::collections::HashMap;

use crate::strcol::StrCol;

/// Status of one matched pair. The strings are the ones of the public API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Same,
    Merged,
    SequenceChanged,
    Deleted,
    New,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Same => "same",
            Status::Merged => "merged",
            Status::SequenceChanged => "sequence_changed",
            Status::Deleted => "deleted",
            Status::New => "new",
        }
    }
}

/// One side of the comparison: primary accessions, their secondary accessions and sequence hashes.
pub struct Side<'a> {
    pub accession: &'a [String],
    /// `secondary[sec_offsets[i]..sec_offsets[i+1]]` are the secondary accessions of row `i`
    pub secondary: &'a [String],
    pub sec_offsets: &'a [i32],
    pub seq_sha1: &'a [String],
}

#[derive(Debug, Default)]
pub struct MatchResult {
    pub old_acc: StrCol,
    pub old_valid: Vec<bool>,
    pub new_acc: StrCol,
    pub new_valid: Vec<bool>,
    pub status: StrCol,
    pub seq_changed: Vec<bool>,
}

impl MatchResult {
    fn new() -> Self {
        Self {
            old_acc: StrCol::new(),
            new_acc: StrCol::new(),
            status: StrCol::new(),
            ..Default::default()
        }
    }
    fn push(&mut self, old: Option<&str>, new: Option<&str>, st: Status, seq_changed: bool) {
        match old {
            Some(s) => {
                self.old_acc.push_str(s);
                self.old_valid.push(true);
            }
            None => {
                self.old_acc.push_empty();
                self.old_valid.push(false);
            }
        }
        match new {
            Some(s) => {
                self.new_acc.push_str(s);
                self.new_valid.push(true);
            }
            None => {
                self.new_acc.push_empty();
                self.new_valid.push(false);
            }
        }
        self.status.push_str(st.as_str());
        self.seq_changed.push(seq_changed);
    }
    pub fn len(&self) -> usize {
        self.status.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Match old primary accessions against a new release.
///
/// Rules, in order: the old primary accession is still primary in `new` -> `same`, or
/// `sequence_changed` when the SHA-1 of the sequence differs; otherwise the old accession is a
/// *secondary* accession of some new entry -> `merged` (the entry it was merged into);
/// otherwise -> `deleted`. New primary accessions that no old accession mapped to are `new`.
///
/// If an old accession is a secondary accession of several new entries the match is ambiguous;
/// the alphabetically first new accession is taken and the pair is reported in `ambiguous`.
pub fn match_proteins(old: &Side<'_>, new: &Side<'_>) -> (MatchResult, Vec<String>) {
    let mut new_primary: HashMap<&str, usize> = HashMap::with_capacity(new.accession.len());
    for (i, a) in new.accession.iter().enumerate() {
        new_primary.insert(a.as_str(), i);
    }
    // secondary -> new row; an accession that is also a primary one never counts as secondary
    let mut new_secondary: HashMap<&str, Vec<usize>> = HashMap::new();
    for i in 0..new.accession.len() {
        let a = new.sec_offsets[i] as usize;
        let b = new.sec_offsets[i + 1] as usize;
        for s in &new.secondary[a..b] {
            if !new_primary.contains_key(s.as_str()) {
                new_secondary.entry(s.as_str()).or_default().push(i);
            }
        }
    }

    let mut out = MatchResult::new();
    let mut ambiguous = Vec::new();
    let mut hit = vec![false; new.accession.len()];

    for (oi, oacc) in old.accession.iter().enumerate() {
        let osha = old.seq_sha1.get(oi).map(String::as_str).unwrap_or("");
        if let Some(&ni) = new_primary.get(oacc.as_str()) {
            hit[ni] = true;
            let nsha = new.seq_sha1.get(ni).map(String::as_str).unwrap_or("");
            let changed = osha != nsha;
            let st = if changed {
                Status::SequenceChanged
            } else {
                Status::Same
            };
            out.push(Some(oacc), Some(&new.accession[ni]), st, changed);
        } else if let Some(cands) = new_secondary.get(oacc.as_str()) {
            let mut idx: Vec<usize> = cands.clone();
            idx.sort_by(|&a, &b| new.accession[a].cmp(&new.accession[b]));
            if idx.len() > 1 {
                ambiguous.push(oacc.clone());
            }
            let ni = idx[0];
            hit[ni] = true;
            let nsha = new.seq_sha1.get(ni).map(String::as_str).unwrap_or("");
            out.push(
                Some(oacc),
                Some(&new.accession[ni]),
                Status::Merged,
                osha != nsha,
            );
        } else {
            out.push(Some(oacc), None, Status::Deleted, false);
        }
    }
    for (ni, nacc) in new.accession.iter().enumerate() {
        if !hit[ni] {
            out.push(None, Some(nacc), Status::New, false);
        }
    }
    (out, ambiguous)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn side<'a>(
        acc: &'a [String],
        sec: &'a [String],
        off: &'a [i32],
        sha: &'a [String],
    ) -> Side<'a> {
        Side {
            accession: acc,
            secondary: sec,
            sec_offsets: off,
            seq_sha1: sha,
        }
    }

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn all_five_statuses() {
        // old: A (unchanged), B (sequence changed), C (merged into D), E (deleted)
        // new: A, B, D (secondary C), F (new)
        let oacc = s(&["A", "B", "C", "E"]);
        let osec: Vec<String> = vec![];
        let ooff = vec![0, 0, 0, 0, 0];
        let osha = s(&["h1", "h2", "h3", "h4"]);
        let nacc = s(&["A", "B", "D", "F"]);
        let nsec = s(&["C"]);
        let noff = vec![0, 0, 0, 1, 1];
        let nsha = s(&["h1", "hX", "h3", "h5"]);
        let (r, amb) = match_proteins(
            &side(&oacc, &osec, &ooff, &osha),
            &side(&nacc, &nsec, &noff, &nsha),
        );
        assert!(amb.is_empty());
        let got: Vec<(String, String, String)> = (0..r.len())
            .map(|i| {
                (
                    r.old_acc.get(i).to_string(),
                    r.new_acc.get(i).to_string(),
                    r.status.get(i).to_string(),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                ("A".into(), "A".into(), "same".into()),
                ("B".into(), "B".into(), "sequence_changed".into()),
                ("C".into(), "D".into(), "merged".into()),
                ("E".into(), "".into(), "deleted".into()),
                ("".into(), "F".into(), "new".into()),
            ]
        );
        assert_eq!(r.seq_changed, vec![false, true, false, false, false]);
        assert_eq!(r.old_valid, vec![true, true, true, true, false]);
        assert_eq!(r.new_valid, vec![true, true, true, false, true]);
    }

    #[test]
    fn ambiguous_secondary() {
        let oacc = s(&["C"]);
        let osec: Vec<String> = vec![];
        let ooff = vec![0, 0];
        let osha = s(&["h"]);
        let nacc = s(&["Z", "D"]);
        let nsec = s(&["C", "C"]);
        let noff = vec![0, 1, 2];
        let nsha = s(&["h", "h"]);
        let (r, amb) = match_proteins(
            &side(&oacc, &osec, &ooff, &osha),
            &side(&nacc, &nsec, &noff, &nsha),
        );
        assert_eq!(amb, vec!["C".to_string()]);
        assert_eq!(r.new_acc.get(0), "D"); // alphabetically first
        assert_eq!(r.status.get(1), "new"); // Z was not matched
    }

    #[test]
    fn primary_wins_over_secondary() {
        // old A is still primary in new, even though it is also listed as a secondary of B
        let oacc = s(&["A"]);
        let osec: Vec<String> = vec![];
        let ooff = vec![0, 0];
        let osha = s(&["h"]);
        let nacc = s(&["A", "B"]);
        let nsec = s(&["A"]);
        let noff = vec![0, 0, 1];
        let nsha = s(&["h", "h"]);
        let (r, _) = match_proteins(
            &side(&oacc, &osec, &ooff, &osha),
            &side(&nacc, &nsec, &noff, &nsha),
        );
        assert_eq!(r.status.get(0), "same");
        assert_eq!(r.new_acc.get(0), "A");
    }
}
