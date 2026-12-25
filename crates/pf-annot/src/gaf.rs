//! GAF 2.0 / 2.1 / 2.2 (and 1.0) streaming parser.
//!
//! Column numbers are the ones of the GO Consortium specification (1-based):
//! 1 DB, 2 DB Object ID, 3 Symbol, 4 Qualifier, 5 GO ID, 6 DB:Reference, 7 Evidence Code,
//! 8 With/From, 9 Aspect, 10 Name, 11 Synonym, 12 Type, 13 Taxon, 14 Date, 15 Assigned By,
//! 16 Annotation Extension, 17 Gene Product Form ID.
//! GAF 1.0 has only 15 columns; 1-15 have the same meaning, so the same code reads it.

use std::io::{self, BufRead};
use std::path::Path;

use crate::annot::{AnnotColumns, parse_taxon};
use crate::reader::{for_each_line, open, split_tabs};
use crate::strcol::parse_date_compact;

/// Header keys kept in `meta`. `!Generated:` is what some older GOA files write instead of
/// `!date-generated:`; it is stored under `date-generated` as well.
fn header(line: &[u8], meta: &mut Vec<(String, String)>) {
    let body = &line[1..];
    let body = crate::reader::trim(body);
    let Some(colon) = memchr::memchr(b':', body) else {
        return;
    };
    let key = String::from_utf8_lossy(crate::reader::trim(&body[..colon])).to_string();
    let val = String::from_utf8_lossy(crate::reader::trim(&body[colon + 1..])).to_string();
    let norm = match key.to_ascii_lowercase().as_str() {
        "gaf-version" => "gaf-version",
        "date-generated" | "generated" => "date-generated",
        "go-version" => "go-version",
        "gpad-version" => "gpad-version",
        "gpi-version" => "gpi-version",
        "generated-by" => "generated-by",
        "url" => "url",
        _ => return,
    };
    if !meta.iter().any(|(k, _)| k == norm) {
        meta.push((norm.to_string(), val));
    }
}

/// Parse a GAF file. `db_filter`, if given, keeps only rows whose column 1 (DB) equals it.
pub fn read_gaf(path: &Path, db_filter: Option<&str>) -> io::Result<AnnotColumns> {
    read_gaf_from(open(path)?, db_filter)
}

pub fn read_gaf_from<R: BufRead>(r: R, db_filter: Option<&str>) -> io::Result<AnnotColumns> {
    let mut c = AnnotColumns::new();
    let db_filter = db_filter.map(|s| s.as_bytes().to_vec());
    for_each_line(r, |line| {
        let mut f = [&b""[..]; 17];
        if line.is_empty() {
            return Ok(());
        }
        if line[0] == b'!' {
            header(line, &mut c.meta);
            return Ok(());
        }
        let n = split_tabs(line, &mut f);
        // columns 1-15 are needed; a GAF 1.0 row has exactly 15
        if n < 15 {
            c.n_skipped += 1;
            return Ok(());
        }
        if let Some(db) = &db_filter
            && f[0] != &db[..]
        {
            return Ok(());
        }
        if f[1].is_empty() || f[4].is_empty() {
            c.n_skipped += 1;
            return Ok(());
        }
        c.protein.push(f[1]);
        c.term.push(f[4]);
        c.aspect.push(f[8]);
        c.evidence.push(f[6]);
        c.qualifier.push(f[3]);
        c.push_date(parse_date_compact(f[13]));
        c.assigned_by.push(f[14]);
        c.push_taxon(parse_taxon(f[12]));
        c.reference.push(f[5]);
        c.with_from.push(f[7]);
        Ok(())
    })?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const SMALL: &str = "\
!gaf-version: 2.2
!date-generated: 2024-01-15
!go-version: http://purl.obolibrary.org/obo/go/releases/2024-01-01/go.owl
UniProtKB\tP12345\tAAA\t\tGO:0005515\tPMID:1\tIPI\tUniProtKB:Q1\tF\tname\tsyn\tprotein\ttaxon:9606\t20200101\tUniProt\t\t
UniProtKB\tP12345\tAAA\tNOT|involved_in\tGO:0006915\tPMID:2\tIMP\t\tP\tname\tsyn\tprotein\ttaxon:9606|taxon:1\t20210315\tUniProt\t\t
RGD\tR1\tBBB\tenables\tGO:0003674\tRGD:3\tIEA\t\tF\tname\tsyn\tprotein\ttaxon:10116\tbadDATE\tRGD\t\t
";

    #[test]
    fn parses_columns_and_header() {
        let c = read_gaf_from(Cursor::new(SMALL), None).unwrap();
        assert_eq!(c.len(), 3);
        assert_eq!(c.protein.get(0), "P12345");
        assert_eq!(c.term.get(1), "GO:0006915");
        assert_eq!(c.qualifier.get(1), "NOT|involved_in");
        assert_eq!(c.evidence.get(0), "IPI");
        assert_eq!(c.aspect.get(2), "F");
        assert_eq!(c.with_from.get(0), "UniProtKB:Q1");
        assert_eq!(c.reference.get(1), "PMID:2");
        // 2020-01-01 = 18262 days after the epoch (python: (date(2020,1,1)-date(1970,1,1)).days)
        assert_eq!(c.date[0], 18262);
        assert!(c.date_valid[0]);
        assert!(!c.date_valid[2]); // "badDATE"
        assert_eq!(c.taxon[1], 9606); // first taxon of "taxon:9606|taxon:1"
        assert_eq!(
            c.meta,
            vec![
                ("gaf-version".to_string(), "2.2".to_string()),
                ("date-generated".to_string(), "2024-01-15".to_string()),
                (
                    "go-version".to_string(),
                    "http://purl.obolibrary.org/obo/go/releases/2024-01-01/go.owl".to_string()
                ),
            ]
        );
    }

    #[test]
    fn db_filter() {
        let c = read_gaf_from(Cursor::new(SMALL), Some("UniProtKB")).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.n_skipped, 0);
    }

    #[test]
    fn gaf10_fifteen_columns() {
        let line = "UniProtKB\tP1\tA\t\tGO:1\tPMID:1\tIDA\t\tC\tn\ts\tprotein\ttaxon:1\t20100101\tUniProt\n";
        let c = read_gaf_from(Cursor::new(format!("!gaf-version: 1.0\n{line}")), None).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c.assigned_by.get(0), "UniProt");
        assert_eq!(c.meta[0].1, "1.0");
    }

    #[test]
    fn short_rows_are_skipped() {
        let c = read_gaf_from(Cursor::new("a\tb\tc\n"), None).unwrap();
        assert_eq!(c.len(), 0);
        assert_eq!(c.n_skipped, 1);
    }
}
