//! Streaming OBO 1.2/1.4 parser (only the tags needed for protein function ontologies).
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

/// One `[Term]` stanza.
#[derive(Debug, Clone, Default)]
pub struct Term {
    pub id: String,
    pub name: String,
    pub namespace: String,
    pub obsolete: bool,
    pub alt_ids: Vec<String>,
    pub replaced_by: Vec<String>,
    pub consider: Vec<String>,
    /// `(relation index into Obo::relations, parent id)`; `is_a` and `relationship:` lines.
    pub parents: Vec<(u16, String)>,
}

/// A parsed OBO file.
#[derive(Debug, Default)]
pub struct Obo {
    pub data_version: Option<String>,
    pub date: Option<String>,
    pub ontology: Option<String>,
    /// Relation names; index 0 is always `is_a`.
    pub relations: Vec<String>,
    /// All `[Term]` stanzas, obsolete ones included, in file order.
    pub terms: Vec<Term>,
    /// primary id (obsolete included) -> index into `terms`
    pub by_id: HashMap<String, usize>,
    /// alt id -> index of the term that lists it; a non-obsolete term wins over an obsolete one
    pub alt: HashMap<String, usize>,
}

impl Obo {
    pub fn load(path: &Path) -> io::Result<Obo> {
        let file = File::open(path)?;
        let reader: Box<dyn Read> = if path.extension().is_some_and(|e| e == "gz") {
            Box::new(MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        Obo::parse(BufReader::with_capacity(1 << 20, reader))
    }

    pub fn parse<R: BufRead>(mut reader: R) -> io::Result<Obo> {
        #[derive(PartialEq)]
        enum Stanza {
            Header,
            Term,
            Typedef,
            Other,
        }
        let mut obo = Obo {
            relations: vec!["is_a".to_string()],
            ..Default::default()
        };
        let mut rel_index: HashMap<String, u16> = HashMap::from([("is_a".to_string(), 0)]);
        let mut default_namespace = String::new();
        let mut stanza = Stanza::Header;
        let mut term = Term::default();
        // typedef id -> name, to rename relations written as e.g. BFO:0000050
        let mut typedef_id = String::new();
        let mut typedef_names: HashMap<String, String> = HashMap::new();
        let mut buf = Vec::new();
        loop {
            buf.clear();
            if reader.read_until(b'\n', &mut buf)? == 0 {
                break;
            }
            let line = String::from_utf8_lossy(&buf);
            let line = line.trim_end_matches(['\n', '\r']);
            if line.is_empty() || line.starts_with('!') {
                continue;
            }
            if line.starts_with('[') {
                if stanza == Stanza::Term {
                    obo.push(std::mem::take(&mut term));
                }
                stanza = match line.trim_end() {
                    "[Term]" => Stanza::Term,
                    "[Typedef]" => Stanza::Typedef,
                    _ => Stanza::Other,
                };
                term = Term::default();
                typedef_id.clear();
                continue;
            }
            let Some((tag, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match stanza {
                Stanza::Header => match tag {
                    "data-version" => obo.data_version = Some(value.to_string()),
                    "date" => obo.date = Some(value.to_string()),
                    "ontology" => obo.ontology = Some(value.to_string()),
                    "default-namespace" => default_namespace = value.to_string(),
                    _ => {}
                },
                Stanza::Term => match tag {
                    "id" => term.id = first_token(value).to_string(),
                    "name" => term.name = strip_comment(value).to_string(),
                    "namespace" => term.namespace = first_token(value).to_string(),
                    "is_obsolete" => term.obsolete = first_token(value) == "true",
                    "alt_id" => term.alt_ids.push(first_token(value).to_string()),
                    "replaced_by" => term.replaced_by.push(first_token(value).to_string()),
                    "consider" => term.consider.push(first_token(value).to_string()),
                    "is_a" => term.parents.push((0, first_token(value).to_string())),
                    "relationship" => {
                        let mut it = value.split_whitespace();
                        if let (Some(rel), Some(target)) = (it.next(), it.next()) {
                            let next = rel_index.len() as u16;
                            let r = *rel_index.entry(rel.to_string()).or_insert_with(|| {
                                obo.relations.push(rel.to_string());
                                next
                            });
                            term.parents.push((r, target.to_string()));
                        }
                    }
                    _ => {}
                },
                Stanza::Typedef => match tag {
                    "id" => typedef_id = first_token(value).to_string(),
                    "name" if !typedef_id.is_empty() => {
                        typedef_names
                            .insert(typedef_id.clone(), strip_comment(value).replace(' ', "_"));
                    }
                    _ => {}
                },
                Stanza::Other => {}
            }
        }
        if stanza == Stanza::Term {
            obo.push(term);
        }
        for rel in obo.relations.iter_mut() {
            // only ids with a prefix (BFO:..., RO:...) are renamed; `part_of` etc. stay as written
            if rel.contains(':')
                && let Some(name) = typedef_names.get(rel)
            {
                *rel = name.clone();
            }
        }
        if !default_namespace.is_empty() {
            for t in obo.terms.iter_mut().filter(|t| t.namespace.is_empty()) {
                t.namespace = default_namespace.clone();
            }
        }
        // obsolete terms first, so that live ones overwrite them
        for obsolete in [true, false] {
            for (i, t) in obo
                .terms
                .iter()
                .enumerate()
                .filter(|(_, t)| t.obsolete == obsolete)
            {
                for a in &t.alt_ids {
                    obo.alt.insert(a.clone(), i);
                }
            }
        }
        Ok(obo)
    }

    /// The stanza of a primary id, or else of the term listing `id` as alt id.
    pub fn stanza(&self, id: &str) -> Option<&Term> {
        self.by_id
            .get(id)
            .or_else(|| self.alt.get(id))
            .map(|&i| &self.terms[i])
    }

    /// Non-obsolete primary id for a primary or alt id.
    pub fn resolve(&self, id: &str) -> Option<&str> {
        match self.by_id.get(id) {
            Some(&i) if !self.terms[i].obsolete => Some(&self.terms[i].id),
            _ => self
                .alt
                .get(id)
                .map(|&i| &self.terms[i])
                .filter(|t| !t.obsolete)
                .map(|t| t.id.as_str()),
        }
    }

    fn push(&mut self, term: Term) {
        if term.id.is_empty() {
            return;
        }
        match self.by_id.get(&term.id) {
            Some(&i) => self.terms[i] = term,
            None => {
                self.by_id.insert(term.id.clone(), self.terms.len());
                self.terms.push(term);
            }
        }
    }

    /// Non-obsolete term ids in sorted order (this order defines the term index).
    pub fn sorted_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .terms
            .iter()
            .filter(|t| !t.obsolete)
            .map(|t| t.id.clone())
            .collect();
        ids.sort_unstable();
        ids
    }
}

fn first_token(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}

fn strip_comment(s: &str) -> &str {
    match s.find(" ! ") {
        Some(i) => s[..i].trim_end(),
        None => s,
    }
}
