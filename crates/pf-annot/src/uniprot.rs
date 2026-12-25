//! UniProtKB flat file (`.dat`, Swiss-Prot / TrEMBL) streaming parser.
//!
//! Read per entry:
//!   `ID   RECA_ECOLI              Reviewed;         353 AA.`
//!   `AC   P0A7G6; P03017; P26347;`            primary = first id of the first AC line
//!   `DT   21-JUL-1986, integrated into UniProtKB/Swiss-Prot.`   -> created
//!   `DT   23-JAN-2007, sequence version 2.`                     -> seq_modified
//!   `DT   04-NOV-2026, entry version 169.`                      -> annot_modified
//!   `OX   NCBI_TaxID=83333;`
//!   `DR   GO; GO:0005737; C:cytoplasm; IC:EcoCyc.`   -> term, aspect letter, evidence, source
//!   `SQ   SEQUENCE   353 AA; ...` followed by the sequence block, entry ends with `//`
//!
//! The flat file carries no per-annotation date: the three `DT` dates belong to the entry, not to
//! the GO annotation. The `date` column is therefore null for every row (see docs/annotations.md).

use std::io::{self, BufRead};
use std::path::Path;

use sha1::{Digest, Sha1};

use crate::annot::AnnotColumns;
use crate::reader::{for_each_line, open, trim};
use crate::strcol::{StrCol, parse_date_uniprot};

/// One row per UniProt entry, in Arrow layout.
#[derive(Debug, Default)]
pub struct ProteinColumns {
    pub accession: StrCol,
    /// secondary accessions, flattened; `sec_offsets` are the Arrow list offsets
    pub secondary: StrCol,
    pub sec_offsets: Vec<i32>,
    pub entry_name: StrCol,
    pub taxon: Vec<i32>,
    pub taxon_valid: Vec<bool>,
    pub sequence: StrCol,
    pub seq_sha1: StrCol,
    pub created: Vec<i32>,
    pub created_valid: Vec<bool>,
    pub seq_modified: Vec<i32>,
    pub seq_modified_valid: Vec<bool>,
    pub annot_modified: Vec<i32>,
    pub annot_modified_valid: Vec<bool>,
}

impl ProteinColumns {
    fn new() -> Self {
        Self {
            accession: StrCol::new(),
            secondary: StrCol::new(),
            sec_offsets: vec![0],
            entry_name: StrCol::new(),
            sequence: StrCol::new(),
            seq_sha1: StrCol::new(),
            ..Default::default()
        }
    }
    pub fn len(&self) -> usize {
        self.accession.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// (term, aspect letter, evidence code, source database) of one `DR   GO;` line.
type GoRow = (Vec<u8>, u8, Vec<u8>, Vec<u8>);

#[derive(Default)]
struct Entry {
    entry_name: Vec<u8>,
    acc: Vec<Vec<u8>>,
    taxon: Option<i32>,
    created: Option<i32>,
    seq_modified: Option<i32>,
    annot_modified: Option<i32>,
    seq: Vec<u8>,
    go: Vec<GoRow>,
    in_seq: bool,
    started: bool,
}

impl Entry {
    fn clear(&mut self) {
        self.entry_name.clear();
        self.acc.clear();
        self.taxon = None;
        self.created = None;
        self.seq_modified = None;
        self.annot_modified = None;
        self.seq.clear();
        self.go.clear();
        self.in_seq = false;
        self.started = false;
    }
}

fn hex_sha1(seq: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(seq);
    let d = h.finalize();
    let mut s = String::with_capacity(40);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Parse `OX   NCBI_TaxID=9606 {ECO:0000313};` -> 9606
fn parse_ox(rest: &[u8]) -> Option<i32> {
    let p = memchr::memchr(b'=', rest)?;
    let mut v: i64 = 0;
    let mut any = false;
    for &ch in &rest[p + 1..] {
        if ch.is_ascii_digit() {
            v = v * 10 + (ch - b'0') as i64;
            any = true;
            if v > i32::MAX as i64 {
                return None;
            }
        } else if any {
            break;
        }
    }
    if any { Some(v as i32) } else { None }
}

/// Parse `GO; GO:0005737; C:cytoplasm; IC:EcoCyc.`
/// Returns (term, aspect letter, evidence code, source database).
fn parse_dr_go(rest: &[u8]) -> Option<GoRow> {
    let parts: Vec<&[u8]> = rest.split(|&c| c == b';').map(trim).collect();
    if parts.len() < 4 || parts[0] != b"GO" {
        return None;
    }
    let term = parts[1];
    if !term.starts_with(b"GO:") {
        return None;
    }
    let aspect = if parts[2].len() > 1 && parts[2][1] == b':' {
        parts[2][0]
    } else {
        b' '
    };
    // last field is "<evidence>:<source>." -- strip the trailing full stop
    let mut ev = parts[3];
    if ev.last() == Some(&b'.') {
        ev = &ev[..ev.len() - 1];
    }
    let (code, src) = match memchr::memchr(b':', ev) {
        Some(p) => (&ev[..p], &ev[p + 1..]),
        None => (ev, &b""[..]),
    };
    Some((term.to_vec(), aspect, code.to_vec(), src.to_vec()))
}

/// Parse a UniProtKB flat file into GO annotations and a protein table.
pub fn read_dat(path: &Path) -> io::Result<(AnnotColumns, ProteinColumns)> {
    read_dat_from(open(path)?)
}

pub fn read_dat_from<R: BufRead>(r: R) -> io::Result<(AnnotColumns, ProteinColumns)> {
    let mut a = AnnotColumns::new();
    let mut p = ProteinColumns::new();
    let mut e = Entry::default();

    let flush = |e: &mut Entry, a: &mut AnnotColumns, p: &mut ProteinColumns| {
        if !e.started || e.acc.is_empty() {
            e.clear();
            return;
        }
        let primary = e.acc[0].clone();
        p.accession.push(&primary);
        for s in &e.acc[1..] {
            p.secondary.push(s);
        }
        p.sec_offsets.push(p.secondary.len() as i32);
        p.entry_name.push(&e.entry_name);
        p.taxon.push(e.taxon.unwrap_or(0));
        p.taxon_valid.push(e.taxon.is_some());
        p.sequence.push(&e.seq);
        p.seq_sha1.push_str(&hex_sha1(&e.seq));
        for (v, ok, val) in [
            (&mut p.created, &mut p.created_valid, e.created),
            (
                &mut p.seq_modified,
                &mut p.seq_modified_valid,
                e.seq_modified,
            ),
            (
                &mut p.annot_modified,
                &mut p.annot_modified_valid,
                e.annot_modified,
            ),
        ] {
            v.push(val.unwrap_or(0));
            ok.push(val.is_some());
        }
        for (term, aspect, ev, src) in &e.go {
            a.protein.push(&primary);
            a.term.push(term);
            if *aspect == b' ' {
                a.aspect.push_empty();
            } else {
                a.aspect.push(&[*aspect]);
            }
            a.evidence.push(ev);
            a.qualifier.push_empty();
            a.push_date(None); // flat files carry no per-annotation date
            a.assigned_by.push(src);
            a.push_taxon(e.taxon);
            a.reference.push_empty();
            a.with_from.push_empty();
        }
        e.clear();
    };

    for_each_line(r, |line| {
        if line == b"//" {
            flush(&mut e, &mut a, &mut p);
            return Ok(());
        }
        if line.len() < 2 {
            return Ok(());
        }
        if e.in_seq {
            // sequence block: continuation lines start with five spaces
            for &ch in line {
                if ch.is_ascii_alphabetic() {
                    e.seq.push(ch.to_ascii_uppercase());
                }
            }
            return Ok(());
        }
        let tag = &line[..2];
        let rest = if line.len() > 5 {
            trim(&line[5..])
        } else {
            b""
        };
        match tag {
            b"ID" => {
                e.started = true;
                let name = rest.split(|&c| c == b' ').next().unwrap_or(b"");
                e.entry_name.extend_from_slice(name);
            }
            b"AC" => {
                e.started = true;
                for part in rest.split(|&c| c == b';') {
                    let part = trim(part);
                    if !part.is_empty() {
                        e.acc.push(part.to_vec());
                    }
                }
            }
            b"DT" => {
                let d = parse_date_uniprot(rest);
                let low = rest.to_ascii_lowercase();
                let has = |needle: &str| low.windows(needle.len()).any(|w| w == needle.as_bytes());
                if has("integrated into") || has("created") {
                    e.created = d;
                } else if has("sequence version") {
                    e.seq_modified = d;
                } else if has("entry version") || has("annotation version") {
                    e.annot_modified = d;
                }
            }
            b"OX" if e.taxon.is_none() => {
                e.taxon = parse_ox(rest);
            }
            b"DR" => {
                if rest.starts_with(b"GO;")
                    && let Some(g) = parse_dr_go(rest)
                {
                    e.go.push(g);
                }
            }
            b"SQ" => e.in_seq = true,
            _ => {}
        }
        Ok(())
    })?;
    flush(&mut e, &mut a, &mut p); // a file whose last entry lacks the "//" terminator
    Ok((a, p))
}

/// SHA-1 of an amino acid sequence, lowercase hex (public so the FASTA import can use it).
pub fn sequence_sha1(seq: &str) -> String {
    hex_sha1(seq.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const ENTRY: &str = "\
ID   TEST_HUMAN              Reviewed;           5 AA.
AC   P11111; P22222;
DT   21-JUL-1986, integrated into UniProtKB/Swiss-Prot.
DT   23-JAN-2007, sequence version 2.
DT   04-NOV-2026, entry version 169.
OS   Homo sapiens (Human).
OX   NCBI_TaxID=9606;
DR   GO; GO:0005737; C:cytoplasm; IDA:UniProtKB.
DR   GO; GO:0005515; F:protein binding; IPI:IntAct.
DR   Pfam; PF00001; X; 1.
SQ   SEQUENCE   5 AA;  500 MW;  0000000000000000 CRC64;
     MKVLA
//
";

    #[test]
    fn one_entry() {
        let (a, p) = read_dat_from(Cursor::new(ENTRY)).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.accession.get(0), "P11111");
        assert_eq!(p.sec_offsets, vec![0, 1]);
        assert_eq!(p.secondary.get(0), "P22222");
        assert_eq!(p.entry_name.get(0), "TEST_HUMAN");
        assert_eq!(p.taxon[0], 9606);
        assert_eq!(p.sequence.get(0), "MKVLA");
        // sha1("MKVLA"), checked with: python -c "import hashlib;print(hashlib.sha1(b'MKVLA').hexdigest())"
        assert_eq!(
            p.seq_sha1.get(0),
            "b99736280cdbfddc21c7cfa3b954bb8678c27365"
        );
        assert_eq!(p.created[0], 6045); // 1986-07-21
        assert!(p.created_valid[0] && p.seq_modified_valid[0] && p.annot_modified_valid[0]);

        assert_eq!(a.len(), 2);
        assert_eq!(a.protein.get(0), "P11111");
        assert_eq!(a.term.get(0), "GO:0005737");
        assert_eq!(a.aspect.get(0), "C");
        assert_eq!(a.evidence.get(0), "IDA");
        assert_eq!(a.assigned_by.get(1), "IntAct");
        assert_eq!(a.evidence.get(1), "IPI");
        assert!(!a.date_valid[0]); // no per-annotation date in a flat file
        assert_eq!(a.taxon[1], 9606);
    }

    #[test]
    fn two_entries_and_missing_terminator() {
        let text = format!(
            "{ENTRY}ID   B_B                     Reviewed;           3 AA.\nAC   Q1;\nSQ   SEQUENCE   3 AA;\n     AAA\n"
        );
        let (a, p) = read_dat_from(Cursor::new(text)).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p.accession.get(1), "Q1");
        assert_eq!(p.sequence.get(1), "AAA");
        assert_eq!(p.sec_offsets, vec![0, 1, 1]);
        assert!(!p.taxon_valid[1]);
        assert_eq!(a.len(), 2);
    }

    #[test]
    fn dr_go_parsing() {
        let g = parse_dr_go(
            b"GO; GO:0004070; F:aspartate carbamoyltransferase activity; EXP:UniProtKB.",
        )
        .unwrap();
        assert_eq!(g.0, b"GO:0004070".to_vec());
        assert_eq!(g.1, b'F');
        assert_eq!(g.2, b"EXP".to_vec());
        assert_eq!(g.3, b"UniProtKB".to_vec());
        assert!(parse_dr_go(b"Pfam; PF00001; X; 1.").is_none());
    }

    #[test]
    fn ox_with_evidence_tag() {
        assert_eq!(
            parse_ox(b"NCBI_TaxID=9606 {ECO:0000313|EMBL:AAA};"),
            Some(9606)
        );
        assert_eq!(parse_ox(b"NCBI_TaxID=562;"), Some(562));
    }
}
