//! Fact-object memory store: facts as first-class, hash-addressed objects.
//!
//! A fact is a canonical tuple `(entity, relation, value, date, source,
//! precedence)` plus the verbatim text it was stated in. The tuple identity
//! is a 64-bit hash, so a fact lookup, a duplicate check and a slot lookup
//! (`entity, relation`) are all one hash-table probe.
//!
//! The store is query-agnostic on purpose: it keeps every stated fact
//! verbatim (provenance included) and never decides what matters until a
//! question arrives. Query time then runs three channels over the same
//! objects - BM25 over the fact text, entity-token match and relation-token
//! match - and returns ranked fact objects, not a rewritten summary.
//!
//! Consolidation is explicit and lossless:
//!
//! * **dedup** - the same `(entity, relation, value, date)` is one object;
//!   a second source merges into its provenance instead of adding a row.
//! * **supersession** - a different value for the same `(entity, relation)`
//!   closes the older object (`valid_to`, `superseded_by`) when the newer
//!   one has more authority: precedence first, then date, then insertion
//!   order. A fact inserted late but dated earlier is kept as history, not
//!   promoted to current.
//! * **recency** - equal authority is broken by date and then by sequence,
//!   so "latest value" is well defined without deleting anything.

use std::collections::HashMap;

use crate::ledger::normalize;
use crate::token;

/// Schema version of the serialized forms. A reader refuses another one.
pub const FACT_SCHEMA: u32 = 1;
const PORTABLE_MAGIC: &str = "rebar-factstore/1";
const PACKED_MAGIC: &[u8; 8] = b"RBFACT1\0";

/// One fact object as it is stated. `value` and `text` are verbatim; the
/// identity fields are canonicalised on insert.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fact {
    pub entity: String,
    pub relation: String,
    pub value: String,
    pub date: String,
    pub source: String,
    pub precedence: u16,
    pub text: String,
}

/// A stored fact object. Superseded objects stay in the store as history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactEntry {
    /// Hash of the canonical identity tuple.
    pub id: u64,
    pub entity: String,
    pub relation: String,
    pub value: String,
    pub date: String,
    pub text: String,
    /// Every source that stated this fact, first source first.
    pub sources: Vec<String>,
    pub precedence: u16,
    /// Insertion sequence; the recency tie-break.
    pub seq: u64,
    /// Date (or `@seq`) of the fact that closed this one.
    pub valid_to: Option<String>,
    /// `seq` of the fact that closed this one.
    pub superseded_by: Option<u64>,
    /// Two values claim the same authority and instant: both stay open and
    /// the read side is told instead of being handed a silent winner.
    pub conflict: bool,
}

impl FactEntry {
    pub fn live(&self) -> bool {
        self.superseded_by.is_none() && self.valid_to.is_none()
    }
}

/// What one assertion did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Asserted {
    /// New object.
    Added(usize),
    /// Same identity: provenance/precedence/recency merged.
    Merged(usize),
    /// A more authoritative value closed older objects.
    Superseded { new: usize, closed: Vec<usize> },
    /// Less authoritative than an existing object: kept as history.
    Historical { new: usize, closed_at: String },
    /// Same authority and instant as a different value: both open.
    Conflict { new: usize, open: Vec<usize> },
}

/// One query hit: the object plus why it was retrieved.
#[derive(Clone, Debug)]
pub struct FactHit<'a> {
    pub fact: &'a FactEntry,
    pub score: f64,
    pub channels: Vec<&'static str>,
}

#[derive(Clone, Debug, Default)]
pub struct FactStats {
    pub objects: usize,
    pub live: usize,
    pub superseded: usize,
    pub conflicts: usize,
    pub sources: usize,
    pub terms: usize,
}

/// The fact-object store.
#[derive(Default)]
pub struct FactStore {
    entries: Vec<FactEntry>,
    /// Canonical tuple hash -> entry indices (a bucket, never one slot, so a
    /// hash collision is still checked field by field).
    by_tuple: HashMap<u64, Vec<usize>>,
    /// `(entity, relation)` hash -> every entry in that slot.
    by_slot: HashMap<u64, Vec<usize>>,
    by_entity_token: HashMap<String, Vec<usize>>,
    by_relation_token: HashMap<String, Vec<usize>>,
    /// stem -> [(entry, term frequency)]
    postings: HashMap<String, Vec<(u32, u16)>>,
    lengths: Vec<u32>,
    total_len: u64,
    seq: u64,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_join(parts: &[&str]) -> u64 {
    let mut buf = String::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            buf.push('\u{1f}');
        }
        buf.push_str(p);
    }
    fnv1a(buf.as_bytes())
}

const DETERMINERS: &[&str] = &[
    "the", "a", "an", "my", "our", "your", "their", "his", "her", "its",
    "this", "that", "these", "those",
];

/// Canonical entity key: normalized, leading determiner dropped, plural
/// folded by the shared stem rule only for the lookup tokens (the key keeps
/// the surface so provenance reads back).
pub fn canon_entity(text: &str) -> String {
    let mut t = normalize(text);
    for d in DETERMINERS {
        if let Some(rest) = t.strip_prefix(d) {
            if rest.starts_with(' ') {
                t = rest.trim_start().to_string();
            }
        }
    }
    // a trailing possessive marker is not part of the entity
    while t.ends_with(" s") {
        t.truncate(t.len() - 2);
    }
    t.trim().to_string()
}

/// Canonical relation key: normalized, then light synonym folding so
/// "is"/"was"/"are" and "has"/"had" are one relation.
pub fn canon_relation(text: &str) -> String {
    let t = normalize(text);
    let toks: Vec<String> = t.split_whitespace().map(fold_verb).collect();
    toks.join(" ")
}

fn fold_verb(tok: &str) -> String {
    let t = token::stem(tok);
    match t.as_str() {
        "be" | "is" | "are" | "was" | "were" | "am" | "been" | "being" => "be".into(),
        "have" | "has" | "had" | "having" => "have".into(),
        "do" | "does" | "did" | "done" | "doing" => "do".into(),
        "get" | "got" | "gotten" | "getting" => "get".into(),
        "go" | "goe" | "went" | "gone" | "going" => "go".into(),
        "buy" | "bought" | "buying" => "buy".into(),
        "move" | "moved" | "moving" => "move".into(),
        "live" | "lived" | "living" => "live".into(),
        "work" | "worked" | "working" => "work".into(),
        "like" | "liked" | "loving" | "love" | "loved" => "like".into(),
        "own" | "owned" | "owning" => "own".into(),
        "study" | "studied" | "studying" => "study".into(),
        other => other.to_string(),
    }
}

/// The date a fact is stamped with, as `YYYYMMDD`, or "" when it has none.
pub fn canon_date(text: &str) -> String {
    token::extract_dates(text).into_iter().next().unwrap_or_default()
}

impl Fact {
    /// Canonicalise in place. `value` and `text` keep their exact wording.
    pub fn canonicalize(&mut self) {
        self.entity = canon_entity(&self.entity);
        self.relation = canon_relation(&self.relation);
        self.value = self.value.trim().to_string();
        self.date = canon_date(&self.date);
        if self.text.trim().is_empty() {
            self.text = match (self.entity.is_empty(), self.value.is_empty()) {
                (false, false) => format!("{} {} {}", self.entity, self.relation, self.value)
                    .trim().to_string(),
                (_, false) => self.value.clone(),
                _ => String::new(),
            };
        }
    }

    fn tuple_hash(&self) -> u64 {
        hash_join(&[&self.entity, &self.relation, &self.value, &self.date])
    }

    fn slot_hash(&self) -> u64 {
        hash_join(&[&self.entity, &self.relation])
    }
}

fn when(date: &str, precedence: u16, seq: u64) -> (u16, u64, u64) {
    let d: u64 = if date.is_empty() { 0 } else { date.parse().unwrap_or(0) };
    (precedence, d, seq)
}

fn stamp(date: &str, seq: u64) -> String {
    if date.is_empty() { format!("@{seq}") } else { date.to_string() }
}

impl FactStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[FactEntry] {
        &self.entries
    }

    /// O(1) tuple lookup: the canonical identity, field-checked inside the
    /// hash bucket so a collision cannot return another fact.
    pub fn get(&self, fact: &Fact) -> Option<&FactEntry> {
        let mut fact = fact.clone();
        fact.canonicalize();
        let id = fact.tuple_hash();
        self.by_tuple.get(&id)?.iter().map(|&i| &self.entries[i]).find(|e| {
            e.entity == fact.entity
                && e.relation == fact.relation
                && e.value == fact.value
                && e.date == fact.date
        })
    }

    /// The newest live fact in one `(entity, relation)` slot, O(1) expected.
    pub fn latest(&self, entity: &str, relation: &str) -> Option<&FactEntry> {
        let id = hash_join(&[&canon_entity(entity), &canon_relation(relation)]);
        self.by_slot
            .get(&id)?
            .iter()
            .map(|&i| &self.entries[i])
            .filter(|e| e.live())
            .max_by_key(|e| when(&e.date, e.precedence, e.seq))
    }

    /// Every object in a slot, current first, history after.
    pub fn slot(&self, entity: &str, relation: &str) -> Vec<&FactEntry> {
        let id = hash_join(&[&canon_entity(entity), &canon_relation(relation)]);
        let mut out: Vec<&FactEntry> = self
            .by_slot
            .get(&id)
            .map(|v| v.iter().map(|&i| &self.entries[i]).collect())
            .unwrap_or_default();
        out.sort_by_key(|e| {
            let w = when(&e.date, e.precedence, e.seq);
            (std::cmp::Reverse(e.live()), std::cmp::Reverse(w))
        });
        out
    }

    /// Insert one structured fact.
    pub fn add(&mut self, fact: Fact) -> Asserted {
        let mut f = fact;
        f.canonicalize();
        if f.source.is_empty() {
            f.source = "memory".to_string();
        }
        let id = f.tuple_hash();
        let slot = f.slot_hash();
        // dedup: identity already present
        if let Some(bucket) = self.by_tuple.get(&id) {
            if let Some(&i) = bucket.iter().find(|&&i| {
                let e = &self.entries[i];
                e.entity == f.entity && e.relation == f.relation
                    && e.value == f.value && e.date == f.date
            }) {
                let e = &mut self.entries[i];
                if !e.sources.contains(&f.source) {
                    e.sources.push(f.source.clone());
                }
                if f.precedence > e.precedence {
                    e.precedence = f.precedence;
                }
                if f.text.len() > e.text.len() {
                    e.text = f.text.clone();
                }
                return Asserted::Merged(i);
            }
        }
        self.seq += 1;
        let seq = self.seq;
        // supersession: compare against the live objects of the same slot
        let slot_members: Vec<usize> =
            self.by_slot.get(&slot).cloned().unwrap_or_default();
        let mine = when(&f.date, f.precedence, seq);
        let mut closed = Vec::new();
        let mut conflict = Vec::new();
        let mut closed_at = String::new();
        for &i in &slot_members {
            let e = &self.entries[i];
            if !e.live() || e.value == f.value {
                continue;
            }
            let theirs = when(&e.date, e.precedence, e.seq);
            let rank = |w: (u16, u64, u64)| (w.0, w.1);
            if rank(mine) > rank(theirs) {
                closed.push(i);
            } else if rank(mine) == rank(theirs) {
                // same authority AND same instant: the read side must be
                // told, not handed a silent last-writer-wins value
                conflict.push(i);
            } else {
                closed_at = stamp(&e.date, e.seq);
            }
        }
        let historical = closed.is_empty() && conflict.is_empty() && !closed_at.is_empty();
        let idx = self.entries.len();
        let mut sources = vec![f.source.clone()];
        sources.dedup();
        let entry = FactEntry {
            id,
            entity: f.entity.clone(),
            relation: f.relation.clone(),
            value: f.value.clone(),
            date: f.date.clone(),
            text: f.text.clone(),
            sources,
            precedence: f.precedence,
            seq,
            valid_to: if historical { Some(closed_at.clone()) } else { None },
            superseded_by: None,
            conflict: !conflict.is_empty(),
        };
        self.entries.push(entry);
        self.by_tuple.entry(id).or_default().push(idx);
        self.by_slot.entry(slot).or_default().push(idx);
        for tok in entity_tokens(&f.entity) {
            self.by_entity_token.entry(tok).or_default().push(idx);
        }
        for tok in relation_tokens(&f.relation) {
            self.by_relation_token.entry(tok).or_default().push(idx);
        }
        let toks = fact_terms(&f);
        let len = toks.len() as u32;
        self.lengths.push(len);
        self.total_len += len as u64;
        for t in toks {
            let p = self.postings.entry(t).or_default();
            match p.last_mut() {
                Some((j, tf)) if *j == idx as u32 => *tf += 1,
                _ => p.push((idx as u32, 1)),
            }
        }
        for &i in &closed {
            let e = &mut self.entries[i];
            e.valid_to = Some(stamp(&f.date, seq));
            e.superseded_by = Some(seq);
        }
        if !conflict.is_empty() {
            for &i in &conflict {
                self.entries[i].conflict = true;
            }
            return Asserted::Conflict { new: idx, open: conflict };
        }
        if !closed.is_empty() {
            return Asserted::Superseded { new: idx, closed };
        }
        if historical {
            return Asserted::Historical { new: idx, closed_at };
        }
        Asserted::Added(idx)
    }

    /// Insert a batch, in order.
    pub fn add_all(&mut self, facts: impl IntoIterator<Item = Fact>) -> usize {
        let mut n = 0;
        for f in facts {
            self.add(f);
            n += 1;
        }
        n
    }

    /// Ingest verbatim text: each sentence becomes one fact object, with a
    /// light structural split into entity / relation / value. The sentence
    /// itself is always kept as the fact text, so a query reads exactly what
    /// was said even when the structure is empty.
    pub fn add_text(&mut self, text: &str, source: &str, date: &str) -> usize {
        let mut n = 0;
        for sentence in split_sentences(text) {
            let mut fact = Fact {
                source: source.to_string(),
                text: sentence.clone(),
                ..Fact::default()
            };
            let d = canon_date(&sentence);
            fact.date = if d.is_empty() { date.to_string() } else { d };
            let (e, r, v) = parse_statement(&sentence);
            fact.entity = e;
            fact.relation = r;
            fact.value = v;
            self.add(fact);
            n += 1;
        }
        n
    }

    /// BM25 (k1=1.5, b=0.75) plus entity and relation channels, over live
    /// objects. `k = 0` returns every live match.
    pub fn query(&self, question: &str, k: usize) -> Vec<FactHit<'_>> {
        self.query_opts(question, k, false)
    }

    /// As [`query`], optionally including superseded objects.
    pub fn query_opts(&self, question: &str, k: usize, history: bool) -> Vec<FactHit<'_>> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let q_terms = query_terms(question);
        if q_terms.is_empty() {
            return Vec::new();
        }
        let mut q_stems: Vec<String> = q_terms.iter().map(|t| token::stem(t)).collect();
        q_stems.sort();
        q_stems.dedup();
        let n = self.entries.len() as f64;
        let avgdl = if self.entries.is_empty() {
            0.0
        } else {
            self.total_len as f64 / n
        };
        // BM25 over the fact text
        let mut scores: HashMap<usize, (f64, Vec<&'static str>)> = HashMap::new();
        let (k1, b) = (1.5f64, 0.75f64);
        for qs in &q_stems {
            let Some(post) = self.postings.get(qs) else { continue };
            let df = post.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(i, tf) in post {
                let e = &self.entries[i as usize];
                if !history && !e.live() {
                    continue;
                }
                let dl = self.lengths[i as usize] as f64;
                let tf = tf as f64;
                let s = idf * (tf * (k1 + 1.0))
                    / (tf + k1 * (1.0 - b + b * dl / avgdl.max(1.0)));
                let row = scores.entry(i as usize).or_default();
                row.0 += s;
                if !row.1.contains(&"bm25") {
                    row.1.push("bm25");
                }
            }
        }
        // entity / relation channels: one hash probe per query token
        for (qi, qs) in q_stems.iter().enumerate() {
            if let Some(ids) = self.by_entity_token.get(qs) {
                for &i in ids {
                    if !history && !self.entries[i].live() {
                        continue;
                    }
                    let row = scores.entry(i).or_default();
                    row.0 += 2.0;
                    if !row.1.contains(&"entity") {
                        row.1.push("entity");
                    }
                }
                let _ = qi;
            }
            if let Some(ids) = self.by_relation_token.get(qs) {
                for &i in ids {
                    if !history && !self.entries[i].live() {
                        continue;
                    }
                    let row = scores.entry(i).or_default();
                    row.0 += 1.2;
                    if !row.1.contains(&"relation") {
                        row.1.push("relation");
                    }
                }
            }
        }
        // an entity phrase stated in the question is the strongest cue
        let qnorm = normalize(question);
        for (i, e) in self.entries.iter().enumerate() {
            if (!history && !e.live()) || e.entity.is_empty() {
                continue;
            }
            if qnorm.contains(&e.entity) && e.entity.split_whitespace().count() >= 3 {
                let row = scores.entry(i).or_default();
                row.0 += 4.0;
                if !row.1.contains(&"entity") {
                    row.1.push("entity");
                }
            }
        }
        let mut hits: Vec<FactHit<'_>> = scores
            .into_iter()
            .map(|(i, (score, channels))| FactHit {
                fact: &self.entries[i],
                score,
                channels,
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.fact.precedence.cmp(&a.fact.precedence))
                .then_with(|| b.fact.date.cmp(&a.fact.date))
                .then_with(|| b.fact.seq.cmp(&a.fact.seq))
        });
        if k > 0 {
            hits.truncate(k);
        }
        hits
    }

    pub fn stats(&self) -> FactStats {
        let live = self.entries.iter().filter(|e| e.live()).count();
        let sources: usize = self.entries.iter().map(|e| e.sources.len()).sum();
        FactStats {
            objects: self.entries.len(),
            live,
            superseded: self.entries.len() - live,
            conflicts: self.entries.iter().filter(|e| e.conflict).count(),
            sources,
            terms: self.postings.len(),
        }
    }

    // -- serialization ---------------------------------------------------
    /// `portable` is UTF-8 JSON (human-readable, survives any text channel);
    /// `packed` is a length-prefixed binary form. Both round-trip the whole
    /// store: objects, history links, provenance and precedence.
    pub fn serialize(&self, packed: bool) -> Vec<u8> {
        if packed {
            self.serialize_packed()
        } else {
            self.serialize_portable().into_bytes()
        }
    }

    pub fn deserialize(data: &[u8], packed: bool) -> Result<FactStore, String> {
        if packed {
            Self::deserialize_packed(data)
        } else {
            let text = std::str::from_utf8(data).map_err(|e| e.to_string())?;
            Self::deserialize_portable(text)
        }
    }

    fn ordered(&self) -> Vec<&FactEntry> {
        let mut rows: Vec<&FactEntry> = self.entries.iter().collect();
        rows.sort_by_key(|e| e.seq);
        rows
    }

    pub fn serialize_portable(&self) -> String {
        let rows: Vec<serde_json::Value> = self
            .ordered()
            .into_iter()
            .map(|e| {
                serde_json::json!({
                    "entity": e.entity,
                    "relation": e.relation,
                    "value": e.value,
                    "date": e.date,
                    "text": e.text,
                    "sources": e.sources,
                    "precedence": e.precedence,
                    "seq": e.seq,
                    "valid_to": e.valid_to,
                    "superseded_by": e.superseded_by,
                    "conflict": e.conflict,
                })
            })
            .collect();
        serde_json::json!({
            "schema": PORTABLE_MAGIC,
            "version": FACT_SCHEMA,
            "facts": rows,
        })
        .to_string()
    }

    pub fn deserialize_portable(text: &str) -> Result<FactStore, String> {
        let doc: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("json: {e}"))?;
        if doc.get("schema").and_then(|v| v.as_str()) != Some(PORTABLE_MAGIC) {
            return Err("not a fact-store payload".into());
        }
        let rows = doc
            .get("facts")
            .and_then(|v| v.as_array())
            .ok_or("missing facts array")?;
        let mut store = FactStore::new();
        for row in rows {
            let get_s = |k: &str| {
                row.get(k).and_then(|v| v.as_str()).unwrap_or_default().to_string()
            };
            let sources: Vec<String> = row
                .get("sources")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let fact = Fact {
                entity: get_s("entity"),
                relation: get_s("relation"),
                value: get_s("value"),
                date: get_s("date"),
                source: sources.first().cloned().unwrap_or_default(),
                precedence: row
                    .get("precedence")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u16,
                text: get_s("text"),
            };
            let idx = store.restore(fact, sources);
            store.entries[idx].seq =
                row.get("seq").and_then(|v| v.as_u64()).unwrap_or(0);
            store.entries[idx].valid_to =
                row.get("valid_to").and_then(|v| v.as_str()).map(str::to_string);
            store.entries[idx].superseded_by =
                row.get("superseded_by").and_then(|v| v.as_u64());
            store.entries[idx].conflict =
                row.get("conflict").and_then(|v| v.as_bool()).unwrap_or(false);
            store.seq = store.seq.max(store.entries[idx].seq);
        }
        Ok(store)
    }

    /// Rebuild one entry without running consolidation (used by loaders, so
    /// a serialized history is restored exactly as it was written).
    fn restore(&mut self, f: Fact, sources: Vec<String>) -> usize {
        let mut f = f;
        f.canonicalize();
        let id = f.tuple_hash();
        let slot = f.slot_hash();
        let idx = self.entries.len();
        let mut sources = sources;
        if sources.is_empty() {
            sources.push(f.source.clone());
        }
        self.entries.push(FactEntry {
            id,
            entity: f.entity.clone(),
            relation: f.relation.clone(),
            value: f.value.clone(),
            date: f.date.clone(),
            text: f.text.clone(),
            sources,
            precedence: f.precedence,
            seq: 0,
            valid_to: None,
            superseded_by: None,
            conflict: false,
        });
        self.by_tuple.entry(id).or_default().push(idx);
        self.by_slot.entry(slot).or_default().push(idx);
        for tok in entity_tokens(&f.entity) {
            self.by_entity_token.entry(tok).or_default().push(idx);
        }
        for tok in relation_tokens(&f.relation) {
            self.by_relation_token.entry(tok).or_default().push(idx);
        }
        let toks = fact_terms(&f);
        let len = toks.len() as u32;
        self.lengths.push(len);
        self.total_len += len as u64;
        for t in toks {
            let p = self.postings.entry(t).or_default();
            match p.last_mut() {
                Some((j, tf)) if *j == idx as u32 => *tf += 1,
                _ => p.push((idx as u32, 1)),
            }
        }
        idx
    }

    fn serialize_packed(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(PACKED_MAGIC);
        put_varint(&mut out, FACT_SCHEMA as u64);
        let rows = self.ordered();
        put_varint(&mut out, rows.len() as u64);
        for e in rows {
            put_str(&mut out, &e.entity);
            put_str(&mut out, &e.relation);
            put_str(&mut out, &e.value);
            put_str(&mut out, &e.date);
            put_str(&mut out, &e.text);
            put_varint(&mut out, e.sources.len() as u64);
            for s in &e.sources {
                put_str(&mut out, s);
            }
            put_varint(&mut out, e.precedence as u64);
            put_varint(&mut out, e.seq);
            put_varint(&mut out, e.valid_to.is_some() as u64);
            if let Some(v) = &e.valid_to {
                put_str(&mut out, v);
            }
            put_varint(&mut out, e.superseded_by.map(|s| s + 1).unwrap_or(0));
            put_varint(&mut out, e.conflict as u64);
        }
        out
    }

    fn deserialize_packed(data: &[u8]) -> Result<FactStore, String> {
        if !data.starts_with(PACKED_MAGIC) {
            return Err("not a packed fact-store payload".into());
        }
        let mut r = Reader { data, pos: PACKED_MAGIC.len() };
        let version = r.varint()?;
        if version != FACT_SCHEMA as u64 {
            return Err(format!("schema version {version} unsupported"));
        }
        let count = r.varint()? as usize;
        let mut store = FactStore::new();
        for _ in 0..count {
            let entity = r.string()?;
            let relation = r.string()?;
            let value = r.string()?;
            let date = r.string()?;
            let text = r.string()?;
            let ns = r.varint()? as usize;
            let mut sources = Vec::with_capacity(ns);
            for _ in 0..ns {
                sources.push(r.string()?);
            }
            let precedence = r.varint()? as u16;
            let seq = r.varint()?;
            let has_valid = r.varint()? != 0;
            let valid_to = if has_valid { Some(r.string()?) } else { None };
            let sup = r.varint()?;
            let conflict = r.varint()? != 0;
            let fact = Fact {
                entity,
                relation,
                value,
                date,
                source: sources.first().cloned().unwrap_or_default(),
                precedence,
                text,
            };
            let idx = store.restore(fact, sources);
            let e = &mut store.entries[idx];
            e.seq = seq;
            e.valid_to = valid_to;
            e.superseded_by = if sup == 0 { None } else { Some(sup - 1) };
            e.conflict = conflict;
            store.seq = store.seq.max(seq);
        }
        if r.pos != data.len() {
            return Err("trailing bytes in packed payload".into());
        }
        Ok(store)
    }

    /// Structural equality of the exported objects (order included), for
    /// round-trip checks in tests and in the FFI parity harness.
    pub fn same_objects(&self, other: &FactStore) -> bool {
        self.ordered() == other.ordered()
    }
}

fn put_varint(out: &mut Vec<u8>, mut n: u64) {
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
        }
        out.push(b);
        if n == 0 {
            break;
        }
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_varint(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64, String> {
        let mut n = 0u64;
        let mut shift = 0;
        loop {
            let b = *self.data.get(self.pos).ok_or("truncated varint")?;
            self.pos += 1;
            n |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(n);
            }
            shift += 7;
            if shift > 63 {
                return Err("varint too long".into());
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.varint()? as usize;
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let bytes = self.data.get(self.pos..end).ok_or("truncated string")?;
        self.pos = end;
        String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())
    }
}

// -- text helpers ---------------------------------------------------------

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?') {
            // a following whitespace or a longer punctuation run ends it
            while let Some(&n) = chars.peek() {
                if matches!(n, '.' | '!' | '?') {
                    cur.push(n);
                    chars.next();
                } else {
                    break;
                }
            }
            let s = cur.trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            cur.clear();
        } else if c == '\n' {
            let s = cur.trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            cur.clear();
        }
    }
    let s = cur.trim();
    if !s.is_empty() {
        out.push(s.to_string());
    }
    out
}

const VERBS: &[&str] = &[
    "is", "was", "are", "were", "am", "has", "had", "have", "got", "likes",
    "liked", "loves", "loved", "works", "worked", "lives", "lived", "moved",
    "owns", "owned", "bought", "buys", "studied", "studies", "said", "says",
    "told", "wants", "wanted", "needs", "needed", "uses", "used", "made",
    "makes", "went", "goes", "named", "called",
];

/// Light structural split of one statement into (entity, relation, value).
/// Deliberately conservative: when no verb frame is found the entity and
/// relation stay empty and the whole sentence is the value, which still
/// retrieves through BM25 and keeps the verbatim text.
fn parse_statement(sentence: &str) -> (String, String, String) {
    let toks: Vec<&str> = sentence.split_whitespace().collect();
    for (i, t) in toks.iter().enumerate() {
        let clean: String = t
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '\'' || *c == '-')
            .collect::<String>()
            .to_lowercase();
        if VERBS.contains(&clean.as_str()) && i > 0 && i + 1 < toks.len() {
            let entity = toks[..i].join(" ");
            let relation = toks[i].to_string();
            let value = toks[i + 1..]
                .join(" ")
                .trim_end_matches(['.', '!', '?', ',', ';', ':'])
                .to_string();
            return (entity, relation, value);
        }
    }
    (String::new(), String::new(), sentence.trim().to_string())
}

fn entity_tokens(entity: &str) -> Vec<String> {
    token::tokenize(entity)
        .into_iter()
        .filter(|t| !is_stop(t))
        .map(|t| token::stem(&t))
        .collect()
}

fn relation_tokens(relation: &str) -> Vec<String> {
    token::tokenize(relation)
        .into_iter()
        .map(|t| token::stem(&t))
        .collect()
}

fn fact_terms(f: &Fact) -> Vec<String> {
    let text = format!("{} {} {} {}", f.entity, f.relation, f.value, f.text);
    token::tokenize(&text)
        .into_iter()
        .filter(|t| !is_stop(t) && t.len() > 1)
        .map(|t| token::stem(&t))
        .collect()
}

fn query_terms(question: &str) -> Vec<String> {
    token::tokenize(question)
        .into_iter()
        .filter(|t| !is_stop(t) && t.len() > 1)
        .collect()
}

fn is_stop(t: &str) -> bool {
    matches!(
        t,
        "a" | "an" | "the" | "and" | "or" | "but" | "if" | "then" | "than"
            | "that" | "this" | "these" | "those" | "i" | "me" | "my" | "mine"
            | "we" | "our" | "you" | "your" | "he" | "him" | "his" | "she"
            | "her" | "it" | "its" | "they" | "them" | "their" | "to" | "of"
            | "in" | "on" | "at" | "for" | "with" | "from" | "by" | "about"
            | "as" | "is" | "was" | "were" | "be" | "been" | "being" | "am"
            | "are" | "do" | "does" | "did" | "have" | "has" | "had" | "can"
            | "could" | "would" | "should" | "will" | "shall" | "may"
            | "might" | "must" | "not" | "no" | "so" | "very" | "just"
            | "really" | "also" | "too" | "much" | "many" | "more" | "most"
            | "some" | "any" | "all" | "what" | "which" | "who" | "whom"
            | "whose" | "when" | "where" | "why" | "how" | "there" | "here"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(e: &str, r: &str, v: &str, d: &str, s: &str) -> Fact {
        Fact {
            entity: e.into(),
            relation: r.into(),
            value: v.into(),
            date: d.into(),
            source: s.into(),
            precedence: 0,
            text: format!("{e} {r} {v}"),
        }
    }

    #[test]
    fn canonical_tuple_identity_is_stable() {
        let a = Fact {
            entity: "The Acme Corp.".into(),
            relation: "was founded in".into(),
            value: "1999".into(),
            ..Fact::default()
        };
        let b = Fact {
            entity: "acme corp".into(),
            relation: "is founded in".into(),
            value: "1999".into(),
            ..Fact::default()
        };
        let (mut a, mut b) = (a, b);
        a.canonicalize();
        b.canonicalize();
        assert_eq!(a.tuple_hash(), b.tuple_hash());
        assert_eq!(canon_entity("my sister"), "sister");
        assert_eq!(canon_relation("was born"), canon_relation("is born"));
    }

    #[test]
    fn dedup_merges_provenance_and_keeps_one_object() {
        let mut s = FactStore::new();
        s.add(fact("alice", "lives in", "Lisbon", "", "turn-1"));
        let got = s.add(fact("Alice", "lives in", "Lisbon", "", "turn-2"));
        assert!(matches!(got, Asserted::Merged(0)));
        assert_eq!(s.len(), 1);
        assert_eq!(s.entries()[0].sources, vec!["turn-1", "turn-2"]);
    }

    #[test]
    fn newer_value_supersedes_and_old_one_is_history() {
        let mut s = FactStore::new();
        s.add(fact("wifi", "is", "net7", "2024-01-01", "note"));
        let got = s.add(fact("wifi", "is", "net9", "2024-06-01", "note"));
        assert!(matches!(got, Asserted::Superseded { .. }));
        assert_eq!(s.latest("wifi", "is").unwrap().value, "net9");
        let all = s.slot("wifi", "is");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].value, "net9");
        assert_eq!(all[1].value, "net7");
        assert!(!all[1].live());
        assert_eq!(all[1].superseded_by, Some(all[0].seq));
    }

    #[test]
    fn older_fact_inserted_late_is_history_not_current() {
        let mut s = FactStore::new();
        s.add(fact("car", "color", "blue", "2024-05-01", "a"));
        let got = s.add(fact("car", "color", "red", "2020-01-01", "b"));
        assert!(matches!(got, Asserted::Historical { .. }));
        assert_eq!(s.latest("car", "color").unwrap().value, "blue");
    }

    #[test]
    fn precedence_beats_recency() {
        let mut a = fact("car", "color", "blue", "2020-01-01", "doc");
        a.precedence = 1;
        let mut b = fact("car", "color", "red", "2025-01-01", "doc");
        b.precedence = 0;
        let mut s = FactStore::new();
        s.add(a);
        s.add(b);
        assert_eq!(s.latest("car", "color").unwrap().value, "blue");
    }

    #[test]
    fn same_authority_and_date_is_a_conflict_not_a_silent_pick() {
        let mut s = FactStore::new();
        s.add(fact("city", "population", "100", "2020", "a"));
        let got = s.add(fact("city", "population", "200", "2020", "b"));
        assert!(matches!(got, Asserted::Conflict { .. }), "{got:?}");
        // both stay readable, flagged, instead of one silently replacing
        let all = s.slot("city", "population");
        assert_eq!(all.len(), 2);
        assert!(all.iter().all(|e| e.live()));
        assert!(all.iter().all(|e| e.conflict));
    }

    #[test]
    fn hash_lookup_is_exact_and_o1() {
        let mut s = FactStore::new();
        for i in 0..1000 {
            s.add(fact(&format!("e{i}"), "rel", &format!("v{i}"), "", "src"));
        }
        let probe = Fact {
            entity: "E500".into(),
            relation: "rel".into(),
            value: "v500".into(),
            ..Fact::default()
        };
        assert_eq!(s.get(&probe).unwrap().value, "v500");
        let miss = Fact {
            entity: "e500".into(),
            relation: "rel".into(),
            value: "other".into(),
            ..Fact::default()
        };
        assert!(s.get(&miss).is_none());
    }

    #[test]
    fn query_uses_bm25_entity_and_relation() {
        let mut s = FactStore::new();
        s.add_all([
            fact("sister", "lives in", "Lisbon", "2023-04-02", "turn 1"),
            fact("brother", "works at", "Acme", "2023-04-03", "turn 2"),
            fact("dog", "named", "Rex", "", "turn 3"),
        ]);
        let hits = s.query("Where does my sister live?", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].fact.entity, "sister");
        assert!(hits[0].channels.contains(&"entity") || hits[0].channels.contains(&"bm25"));
        let hits = s.query("Acme", 1);
        assert_eq!(hits[0].fact.value, "Acme");
    }

    #[test]
    fn query_hides_history_unless_asked() {
        let mut s = FactStore::new();
        s.add(fact("phone", "is", "111", "2020-01-01", "a"));
        s.add(fact("phone", "is", "222", "2021-01-01", "b"));
        let live: Vec<_> = s.query("phone", 0).into_iter().map(|h| h.fact.value.clone()).collect();
        assert_eq!(live, vec!["222"]);
        let all: Vec<_> = s
            .query_opts("phone", 0, true)
            .into_iter()
            .map(|h| h.fact.value.clone())
            .collect();
        assert_eq!(all, vec!["222", "111"]);
    }

    #[test]
    fn text_ingest_keeps_sentences_verbatim() {
        let mut s = FactStore::new();
        let n = s.add_text(
            "My sister is Ana. She lives in Lisbon since 2020-03-01. Hi!",
            "conv-1",
            "",
        );
        assert_eq!(n, 3);
        let texts: Vec<&str> = s.entries().iter().map(|e| e.text.as_str()).collect();
        assert!(texts.contains(&"She lives in Lisbon since 2020-03-01."));
        let dated = s
            .entries()
            .iter()
            .find(|e| e.text.contains("Lisbon"))
            .unwrap();
        assert_eq!(dated.date, "20200301");
        assert_eq!(dated.sources, vec!["conv-1"]);
    }

    #[test]
    fn portable_roundtrip_is_lossless() {
        let mut s = FactStore::new();
        s.add_text("My wifi is net9. The office is in Porto.", "doc-1", "2024-02-02");
        s.add(fact("wifi", "is", "net7", "2020-01-01", "old"));
        let bytes = s.serialize(false);
        let back = FactStore::deserialize(&bytes, false).unwrap();
        assert!(s.same_objects(&back));
        assert_eq!(s.stats().live, back.stats().live);
        assert_eq!(back.latest("wifi", "is").unwrap().value, "net9");
    }

    #[test]
    fn packed_roundtrip_is_lossless_and_smaller() {
        let mut s = FactStore::new();
        for i in 0..50 {
            s.add(fact(
                &format!("entity number {i}"),
                "is located at",
                &format!("the place with number {i}"),
                "2024-01-01",
                "conversation turn",
            ));
        }
        let portable = s.serialize(false);
        let packed = s.serialize(true);
        assert!(packed.len() < portable.len());
        let back = FactStore::deserialize(&packed, true).unwrap();
        assert!(s.same_objects(&back));
    }

    #[test]
    fn unicode_facts_survive_both_modes() {
        let mut s = FactStore::new();
        s.add(fact("請求書", "合計", "12.345 円", "2024-04-05", "文書"));
        s.add(fact("Müller", "wohnt in", "Çağlayan", "", "quelle"));
        for packed in [false, true] {
            let bytes = s.serialize(packed);
            let back = FactStore::deserialize(&bytes, packed).unwrap();
            assert!(s.same_objects(&back), "mode packed={packed}");
        }
    }

    #[test]
    fn a_foreign_payload_is_refused() {
        assert!(FactStore::deserialize(b"not a payload", false).is_err());
        assert!(FactStore::deserialize(b"not a payload", true).is_err());
    }
}
