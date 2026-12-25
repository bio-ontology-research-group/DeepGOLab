//! GPAD 1.1 / 2.0 streaming parser, with an optional GPI file for the gene-product taxon.
//!
//! GPAD 1.1 columns (1-based): 1 DB, 2 DB_Object_ID, 3 Qualifier, 4 GO ID, 5 DB:Reference,
//! 6 ECO evidence code, 7 With/From, 8 Interacting taxon ID, 9 Date (YYYYMMDD), 10 Assigned_by,
//! 11 Annotation Extension, 12 Annotation Properties.
//!
//! GPAD 2.0 columns: 1 DB_Object_ID (prefixed), 2 Negation, 3 Relation (RO/BFO id),
//! 4 Ontology_Class_ID, 5 Reference, 6 Evidence_type (ECO), 7 With_or_From,
//! 8 Interacting_taxon_ID, 9 Date (YYYY-MM-DD), 10 Assigned_by, 11 Annotation_Extensions,
//! 12 Annotation_Properties.
//!
//! Two things GPAD does not carry: the GO aspect (filled from the ontology on the Python side)
//! and the taxon of the gene product (column 8 is the *interacting* taxon; the real one lives in
//! the GPI file, so `taxon` stays null unless a GPI is given).

use std::collections::HashMap;
use std::io::{self, BufRead};
use std::path::Path;

use crate::annot::{AnnotColumns, parse_taxon};
use crate::eco;
use crate::reader::{for_each_line, open, split_tabs, trim};
use crate::strcol::{parse_date_compact, parse_date_dashed};

/// GPAD 2.0 relation ids -> the GAF 2.2 qualifier labels.
/// Source: GO Consortium GPAD 2.0 / GAF 2.2 specification relation set.
const RELATIONS: &[(&str, &str)] = &[
    ("RO:0002327", "enables"),
    ("RO:0002326", "contributes_to"),
    ("RO:0002331", "involved_in"),
    ("RO:0002263", "acts_upstream_of"),
    ("RO:0004034", "acts_upstream_of_positive_effect"),
    ("RO:0004035", "acts_upstream_of_negative_effect"),
    ("RO:0002264", "acts_upstream_of_or_within"),
    ("RO:0004032", "acts_upstream_of_or_within_positive_effect"),
    ("RO:0004033", "acts_upstream_of_or_within_negative_effect"),
    ("RO:0002432", "is_active_in"),
    ("RO:0001025", "located_in"),
    ("RO:0002325", "colocalizes_with"),
    ("BFO:0000050", "part_of"),
    ("BFO:0000066", "occurs_in"),
];

fn relation_label(id: &str) -> &str {
    RELATIONS
        .iter()
        .find(|(k, _)| *k == id)
        .map(|(_, v)| *v)
        .unwrap_or(id)
}

/// Strip a leading `DB:` prefix from a GPAD 2.0 identifier (`UniProtKB:P12345` -> `P12345`).
/// GO class ids (`GO:0008150`) are never stripped.
fn strip_db(id: &[u8], keep_prefix: bool) -> &[u8] {
    if keep_prefix {
        return id;
    }
    match memchr::memchr(b':', id) {
        Some(p) if &id[..p] != b"GO" => &id[p + 1..],
        _ => id,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpadVersion {
    V11,
    V20,
}

/// `go_evidence=IDA|contributor-id=...` -> `IDA`
fn property<'a>(props: &'a [u8], key: &str) -> Option<&'a [u8]> {
    for part in props.split(|&c| c == b'|') {
        let part = trim(part);
        if let Some(p) = memchr::memchr(b'=', part)
            && &part[..p] == key.as_bytes()
        {
            return Some(trim(&part[p + 1..]));
        }
    }
    None
}

/// `id -> taxon` built from a GPI file (1.2 or 2.0).
pub fn read_gpi(path: &Path) -> io::Result<HashMap<String, i32>> {
    read_gpi_from(open(path)?)
}

pub fn read_gpi_from<R: BufRead>(r: R) -> io::Result<HashMap<String, i32>> {
    let mut map = HashMap::new();
    let mut version: Option<GpadVersion> = None;
    for_each_line(r, |line| {
        let mut f = [&b""[..]; 11];
        if line.is_empty() {
            return Ok(());
        }
        if line[0] == b'!' {
            let l = String::from_utf8_lossy(line).to_ascii_lowercase();
            if l.contains("gpi-version") {
                version = Some(if l.contains("2.") {
                    GpadVersion::V20
                } else {
                    GpadVersion::V11
                });
            }
            return Ok(());
        }
        let n = split_tabs(line, &mut f);
        // without a version header: a prefixed first column means GPI 2.0
        let v = version.unwrap_or_else(|| {
            if memchr::memchr(b':', f[0]).is_some() {
                GpadVersion::V20
            } else {
                GpadVersion::V11
            }
        });
        let (id, taxon) = match v {
            GpadVersion::V11 => {
                if n < 7 {
                    return Ok(());
                }
                (f[1], f[6])
            }
            GpadVersion::V20 => {
                if n < 6 {
                    return Ok(());
                }
                (strip_db(f[0], false), f[5])
            }
        };
        if let Some(t) = parse_taxon(taxon) {
            map.insert(String::from_utf8_lossy(id).to_string(), t);
        }
        Ok(())
    })?;
    Ok(map)
}

/// The columns one GPAD row contributes, after the version differences are resolved.
struct Row<'a> {
    id: &'a [u8],
    qualifier: Vec<u8>,
    term: &'a [u8],
    reference: &'a [u8],
    evidence: &'a [u8],
    with_from: &'a [u8],
    date: Option<i32>,
    assigned_by: &'a [u8],
}

/// Parse a GPAD file. `gpi` supplies the gene-product taxon when available.
pub fn read_gpad(path: &Path, gpi: Option<&HashMap<String, i32>>) -> io::Result<AnnotColumns> {
    read_gpad_from(open(path)?, gpi)
}

pub fn read_gpad_from<R: BufRead>(
    r: R,
    gpi: Option<&HashMap<String, i32>>,
) -> io::Result<AnnotColumns> {
    let mut c = AnnotColumns::new();
    let mut version: Option<GpadVersion> = None;
    let mut qual = Vec::<u8>::new();
    let mut idbuf = String::new();
    for_each_line(r, |line| {
        let mut f = [&b""[..]; 12];
        if line.is_empty() {
            return Ok(());
        }
        if line[0] == b'!' {
            let body = trim(&line[1..]);
            if let Some(p) = memchr::memchr(b':', body) {
                let key = String::from_utf8_lossy(trim(&body[..p])).to_ascii_lowercase();
                let val = String::from_utf8_lossy(trim(&body[p + 1..])).to_string();
                if key == "gpad-version" || key == "gpa-version" {
                    version = Some(if val.starts_with('2') {
                        GpadVersion::V20
                    } else {
                        GpadVersion::V11
                    });
                    c.meta.push(("gpad-version".to_string(), val));
                } else if key == "date-generated" || key == "generated" {
                    c.meta.push(("date-generated".to_string(), val));
                } else if key == "go-version" || key == "generated-by" || key == "url" {
                    c.meta.push((key, val));
                }
            }
            return Ok(());
        }
        let n = split_tabs(line, &mut f);
        if n < 10 {
            c.n_skipped += 1;
            return Ok(());
        }
        // without a version header: GPAD 2.0 has a prefixed id in column 1 and a GO id in column 4
        let v = version.unwrap_or_else(|| {
            if f[3].starts_with(b"GO:") {
                GpadVersion::V20
            } else {
                GpadVersion::V11
            }
        });
        let props: &[u8] = if n >= 12 { f[11] } else { b"" };

        let row: Row<'_> = match v {
            GpadVersion::V11 => Row {
                id: f[1],
                qualifier: f[2].to_vec(),
                term: f[3],
                reference: f[4],
                evidence: f[5],
                with_from: f[6],
                date: parse_date_compact(f[8]),
                assigned_by: f[9],
            },
            GpadVersion::V20 => {
                qual.clear();
                if !trim(f[1]).is_empty() {
                    qual.extend_from_slice(trim(f[1])); // "NOT"
                }
                let rel = String::from_utf8_lossy(trim(f[2])).to_string();
                if !rel.is_empty() {
                    if !qual.is_empty() {
                        qual.push(b'|');
                    }
                    qual.extend_from_slice(relation_label(&rel).as_bytes());
                }
                let d = parse_date_dashed(f[8]).or_else(|| parse_date_compact(f[8]));
                Row {
                    id: strip_db(f[0], false),
                    qualifier: qual.clone(),
                    term: f[3],
                    reference: f[4],
                    evidence: f[5],
                    with_from: f[6],
                    date: d,
                    assigned_by: f[9],
                }
            }
        };
        let Row {
            id,
            qualifier: qualifier_src,
            term,
            reference,
            evidence: evi,
            with_from: with,
            date,
            assigned_by: assigned,
        } = row;
        if id.is_empty() || term.is_empty() {
            c.n_skipped += 1;
            return Ok(());
        }
        c.protein.push(id);
        c.term.push(term);
        c.aspect.push_empty(); // GPAD has no aspect column; filled from the ontology
        // evidence: the GAF code from the `go_evidence` property if present, else the published
        // ECO -> GAF mapping, else the raw ECO id
        let eco_id = String::from_utf8_lossy(trim(evi)).to_string();
        match property(props, "go_evidence") {
            Some(code) => c.evidence.push(trim(code)),
            None => match eco::gaf_code(&eco_id) {
                Some(code) => c.evidence.push_str(code),
                None => c.evidence.push(eco_id.as_bytes()),
            },
        }
        c.qualifier.push(&qualifier_src);
        c.push_date(date);
        c.assigned_by.push(assigned);
        let taxon = gpi.and_then(|g| {
            idbuf.clear();
            idbuf.push_str(&String::from_utf8_lossy(id));
            g.get(&idbuf).copied()
        });
        c.push_taxon(taxon);
        c.reference.push(reference);
        c.with_from.push(with);
        Ok(())
    })?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const G11: &str = "\
!gpa-version: 1.1
UniProtKB\tP12345\tenables\tGO:0005515\tPMID:1\tECO:0000353\tUniProtKB:Q1\t\t20200101\tUniProt\t\tgo_evidence=IPI
UniProtKB\tP12345\tNOT|involved_in\tGO:0006915\tPMID:2\tECO:0000315\t\t\t20210315\tUniProt\t\t
";

    const G20: &str = "\
!gpad-version: 2.0
UniProtKB:P12345\t\tRO:0002327\tGO:0005515\tPMID:1\tECO:0000314\t\t\t2020-01-01\tUniProt\t\t
UniProtKB:P99999\tNOT\tBFO:0000050\tGO:0006915\tPMID:2\tECO:0000305\t\t\t2021-03-15\tUniProt\t\tgo_evidence=IC
";

    #[test]
    fn gpad11() {
        let c = read_gpad_from(Cursor::new(G11), None).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.protein.get(0), "P12345");
        assert_eq!(c.qualifier.get(1), "NOT|involved_in");
        assert_eq!(c.evidence.get(0), "IPI"); // from go_evidence=
        assert_eq!(c.evidence.get(1), "IMP"); // ECO:0000315 via the published mapping
        assert_eq!(c.date[0], 18262);
        assert!(!c.taxon_valid[0]); // no GPI
        assert_eq!(c.aspect.get(0), "");
    }

    #[test]
    fn gpad20_with_gpi() {
        let gpi = read_gpi_from(Cursor::new(
            "!gpi-version: 2.0\nUniProtKB:P12345\tAAA\tname\t\tprotein\tNCBITaxon:9606\t\t\t\t\t\n",
        ))
        .unwrap();
        let c = read_gpad_from(Cursor::new(G20), Some(&gpi)).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.protein.get(0), "P12345");
        assert_eq!(c.qualifier.get(0), "enables"); // RO:0002327
        assert_eq!(c.qualifier.get(1), "NOT|part_of"); // BFO:0000050
        assert_eq!(c.evidence.get(0), "IDA");
        assert_eq!(c.evidence.get(1), "IC");
        assert_eq!(c.taxon[0], 9606);
        assert!(c.taxon_valid[0]);
        assert!(!c.taxon_valid[1]); // P99999 not in the GPI
    }

    #[test]
    fn gpi12() {
        let gpi = read_gpi_from(Cursor::new(
            "!gpi-version: 1.2\nUniProtKB\tP1\tS\tN\t\tprotein\ttaxon:7227\t\t\t\n",
        ))
        .unwrap();
        assert_eq!(gpi.get("P1"), Some(&7227));
    }

    #[test]
    fn unknown_eco_kept_raw() {
        let c = read_gpad_from(
            Cursor::new(
                "!gpa-version: 1.1\nUniProtKB\tP1\t\tGO:1\tR\tECO:9999999\t\t\t20200101\tX\t\t\n",
            ),
            None,
        )
        .unwrap();
        assert_eq!(c.evidence.get(0), "ECO:9999999");
    }
}
