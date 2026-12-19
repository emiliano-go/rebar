//! Rebar organ context store: out-of-core archive + hybrid retrieval.
//!
//! Layer 1 (source of truth): immutable versioned files
//! `documents/<id>.v<n>.bin` + TSV manifest v2 (id, version, len, FNV
//! fingerprint, collection, owner, tags, kind). `fetch` reads exact
//! byte ranges only; the corpus is never assembled in memory.
//! Layer 2 (retrieval): BM25 (surface+stem tokens), exact case channel,
//! field channel (doc-id/header), date channel, byte-trigram tile keys,
//! and an optional learned-selector channel, fused with RRF
//! `1/(60+rank)` into heading sections carrying `SourceRef`s.
//! Indexes persist per shard in `index/shard-<nn>.bin` (validated
//! against manifest + doc-set fingerprints); a missing/stale sidecar is
//! rebuilt by streaming only that shard's documents. Text docs and
//! sheet docs (kind=1) share the manifest; sheet docs carry no text
//! sections and are served by the structured sheet organ instead.

pub mod memory_organs;
pub mod salience;
pub mod consolidation;
pub mod validity;
pub mod ppr;
pub mod codeindex;
pub mod context;
pub mod engram;
pub mod ffi;
pub mod lang;
pub mod events;
pub mod learned;
pub mod reader;
pub mod rounds;
pub mod reader_features;
pub mod sheet;
pub mod segment;
pub mod sparse;
pub mod token;

pub use token::{extract_dates, stem, tokenize, tokenize_case};

mod archive_ingest;
mod archive_ppr;
mod archive_join;
mod archive_misc;
mod archive_search;
mod archive_store;
mod retrieval;
mod shard;

#[cfg(test)]
mod tests;

pub use retrieval::par_workers;
pub(crate) use archive_join::*;
pub(crate) use retrieval::*;
pub(crate) use shard::*;


use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const TILE: usize = 1024;
pub const DIM: usize = 256;
/// Join window in bytes for a long section. A relationship must be attested
/// inside one window, not merely somewhere in one long document.
const JOIN_WINDOW: usize = 4096;
/// Windows overlap by this much, so a relationship whose two words straddle a
/// window boundary is still seen together by the next window. Without it a
/// join depended on where the 4 KiB cut fell: the same line joined at one
/// document length and not at another (measured on a long single-section log).
const JOIN_OVERLAP: usize = 512;
/// A section at or below this size is one coherent unit, so the join is
/// checked against the whole section: a table's header and its row are the
/// same record even when they are more than `JOIN_WINDOW` bytes apart, and a
/// definition's title and body are one definition. Longer sections keep the
/// strict window, because a 400 KB log mentioning two words far apart is not
/// evidence of a relationship.
const JOIN_SECTION_MAX: usize = 64 * 1024;
/// Sections verified for one multi-span join. A wanted stem that appears in
/// every section must not make the join unbounded; the sections carrying the
/// most wanted stems are kept first.
const MULTI_JOIN_MAX_SECTIONS: usize = 512;
/// Evidence spans returned for one multi-span join: a hop chain longer than
/// this is reported as not joined rather than cited half-way.
const MULTI_JOIN_MAX_SPANS: usize = 4;
/// A bridge stem may link two spans only when it is selective: a word in
/// every section connects everything and proves nothing.
const MULTI_JOIN_MAX_BRIDGE_DF: usize = 4;
/// Bytes read from one candidate section while looking for a multi-span join.
/// The single-span join reads whole sections because it stops at the first
/// hit; a multi-span join verifies many candidates, so each read is bounded.
const MULTI_JOIN_SECTION_BYTES: u64 = 1024 * 1024;
/// Whole-join read budget for candidate verification: a pathological query
/// that puts hundreds of huge sections in every stem's set must not read
/// hundreds of megabytes to refuse a join.
const MULTI_JOIN_SCAN_BYTES: u64 = 16 * 1024 * 1024;
const MANIFEST: &str = "manifest.tsv";
const DOCS_DIR: &str = "documents";
pub(crate) const INDEX_DIR: &str = "index";
const SHEETS_DIR: &str = "sheets";
const LEARNED_FILE: &str = "learned.bin";
const CFG_FILE: &str = "archive.cfg";
const DEFAULT_SHARDS: usize = 16;
/// Cosine floor for trigram hits (integer-dot threshold is derived).
const TRIGRAM_MIN: f32 = 0.15;
const KIND_TEXT: u8 = 0;
pub const KIND_SHEET: u8 = 1;
const VOCAB_FILE: &str = "vocab.bin";
/// Segment runs per shard before a merge (see segment.rs): un-compacted
/// segments degrade query latency, so the count is bounded.
const SEGMENT_MERGE_MIN: usize = 8;
/// Tombstoned-doc share that makes a full shard rebuild worth it.
const COMPACT_DEAD_RATIO: f64 = 0.30;
/// Journal records appended before the manifest snapshot is rewritten.
const JOURNAL_CHECKPOINT_RECORDS: usize = 512;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Msg(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Msg(m) => write!(f, "{m}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self { Error::Io(e) }
}
impl From<String> for Error {
    fn from(s: String) -> Self { Error::Msg(s) }
}
pub type Result<T> = std::result::Result<T, Error>;
fn msg(s: impl Into<String>) -> Error { Error::Msg(s.into()) }

pub fn fnv_update(state: &mut u64, bytes: &[u8]) {
    const PRIME: u64 = 0x100_0000_01b3;
    for &b in bytes {
        *state ^= b as u64;
        *state = state.wrapping_mul(PRIME);
    }
}
fn fnv_init() -> u64 { 0xcbf2_9ce4_8422_2325 }
pub fn fnv_hash(bytes: &[u8]) -> u64 {
    let mut h = fnv_init();
    fnv_update(&mut h, bytes);
    h
}

/// FxHash-style hasher (std SipHash dominates short-key lookups at
/// small corpus scales). Determinism of results does not depend on
/// iteration order: all rankings use explicit tie-breaks.
#[derive(Default)]
pub struct FastHasher(u64);
impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 { self.0 }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        while bytes.len() >= 8 {
            let v = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if !bytes.is_empty() {
            let mut v = 0u64;
            for (i, &b) in bytes.iter().enumerate() { v |= (b as u64) << (8 * i); }
            self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(K);
        }
    }
    #[inline] fn write_u8(&mut self, i: u8) { self.write(&[i]); }
    #[inline] fn write_u16(&mut self, i: u16) { self.write(&i.to_le_bytes()); }
    #[inline] fn write_u32(&mut self, i: u32) { self.write(&i.to_le_bytes()); }
    #[inline] fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }
    #[inline] fn write_usize(&mut self, i: usize) { self.write_u64(i as u64); }
}
pub type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;
/// Python-stem -> archive term ids, the join paths' lookup table.
type StemIndex = FastMap<String, Vec<u32>>;
/// The stem index plus the vocabulary generation it was built from.
type StemCache = std::sync::RwLock<Option<((u64, usize), std::sync::Arc<StemIndex>)>>;
pub type FastSet<T> = HashSet<T, std::hash::BuildHasherDefault<FastHasher>>;

pub fn json_str(s: &str) -> String {
    // Fast path: most evidence text has nothing to escape, and pushing it
    // char by char cost more than the JSON it produced.
    if !s.as_bytes().iter().any(|&b| b == b'"' || b == b'\\' || b < 0x20) {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        out.push_str(s);
        out.push('"');
        return out;
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------- trigram

pub fn trigram_vec(bytes: &[u8]) -> [f32; DIM] {
    let mut v = [0f32; DIM];
    if bytes.len() >= 3 {
        for w in bytes.windows(3) {
            // (h % 2^31) % 256 == h & 255 since 256 divides 2^31
            let h = ((w[0] as u32) * 1_000_003 + (w[1] as u32) * 1009 + w[2] as u32) & 0xff;
            v[h as usize] += 1.0;
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 0.0 { for x in &mut v { *x /= n; } }
    }
    v
}

fn trigram_quantized(bytes: &[u8]) -> [u8; DIM] {
    let mut counts = [0u32; DIM];
    if bytes.len() >= 3 {
        for w in bytes.windows(3) {
            let h = ((w[0] as u32) * 1_000_003 + (w[1] as u32) * 1009 + w[2] as u32) & 0xff;
            counts[h as usize] += 1;
        }
    }
    let ss: f32 = counts.iter().map(|&c| (c as f32) * (c as f32)).sum();
    let mut out = [0u8; DIM];
    if ss > 0.0 {
        let scale = 127.0 / ss.sqrt();
        for i in 0..DIM {
            out[i] = (counts[i] as f32 * scale).round().clamp(0.0, 127.0) as u8;
        }
    }
    out
}

/// Sparse integer query: (bucket, u8-scaled value). Dot with a tile key
/// divided by 127*127 approximates cosine of the normalized vectors.
// BM25 posting entries pack (seg_id, tf) into one u32: 22-bit seg id
// (4M segs/shard) + 10-bit tf (segment tf <= 512 by construction).
const SID_BITS: u32 = 22;
const SID_MASK: u32 = (1 << SID_BITS) - 1;
#[inline]
fn pack_entry(sid: u32, tf: u32) -> u32 {
    sid.min(SID_MASK) | (tf.min(1023) << SID_BITS)
}
#[inline]
fn unpack_entry(e: u32) -> (u32, u32) {
    (e & SID_MASK, e >> SID_BITS)
}

fn sparse_query(bytes: &[u8]) -> Vec<(usize, u32)> {
    let v = trigram_vec(bytes);
    let mut out = Vec::new();
    for (i, &x) in v.iter().enumerate() {
        let q = (x * 127.0).round();
        if q >= 1.0 { out.push((i, q as u32)); }
    }
    out
}

// ---------------------------------------------------------------- types

#[derive(Clone, Debug, PartialEq)]
pub struct SourceRef {
    pub doc_id: String,
    pub version: u32,
    pub start: u64,
    pub end: u64,
    pub section: String,
}

/// One section with the metadata the archive persists for it: the turn
/// number and speaker parsed from its heading at index time, and the date
/// range its body mentions (YYYYMMDD, 0 when undated).
#[derive(Clone, Debug, PartialEq)]
pub struct SectionMeta {
    pub doc_id: String,
    pub version: u32,
    pub start: u64,
    pub end: u64,
    pub section: String,
    pub turn: u32,
    pub speaker: String,
    pub date_min: u64,
    pub date_max: u64,
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub source: SourceRef,
    pub score: f64,
    pub channels: Vec<String>,
}

/// One span of a multi-span join: a section that attests some of the wanted
/// stems, plus the selective bridge stems that link it to the other spans.
#[derive(Clone, Debug)]
pub struct MultiJoinSpan {
    pub source: SourceRef,
    pub stems: Vec<String>,
    pub bridges: Vec<String>,
}

/// Verdict of a cross-document, multi-span join. `joined` is true only when
/// every wanted stem is attested AND the spans form one connected chain
/// through selective bridge stems: a relationship spread over documents is
/// on record, not merely each word somewhere.
#[derive(Clone, Debug)]
pub struct MultiJoin {
    pub joined: bool,
    pub spans: Vec<MultiJoinSpan>,
    pub missing: Vec<String>,
    pub disconnected: Vec<String>,
    pub conflicts: Vec<String>,
    pub scanned: usize,
}

impl MultiJoin {
    fn verdict(joined: bool, spans: Vec<MultiJoinSpan>, missing: Vec<String>,
               disconnected: Vec<String>, conflicts: Vec<String>, scanned: usize) -> Self {
        MultiJoin { joined, spans, missing, disconnected, conflicts, scanned }
    }

    pub fn to_json(&self) -> String {
        let stems: Vec<String> = self.missing.iter().map(|s| json_str(s)).collect();
        let disc: Vec<String> = self.disconnected.iter().map(|s| json_str(s)).collect();
        let conf: Vec<String> = self.conflicts.iter().map(|s| json_str(s)).collect();
        let mut spans = Vec::new();
        for sp in &self.spans {
            let st: Vec<String> = sp.stems.iter().map(|s| json_str(s)).collect();
            let br: Vec<String> = sp.bridges.iter().map(|s| json_str(s)).collect();
            spans.push(format!(
                "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"stems\":[{}],\"bridges\":[{}]}}",
                json_str(&sp.source.doc_id), sp.source.version, sp.source.start,
                sp.source.end, json_str(&sp.source.section),
                st.join(","), br.join(",")));
        }
        format!(
            "{{\"join\":{},\"scanned\":{},\"missing\":[{}],\"disconnected\":[{}],\"conflicts\":[{}],\"spans\":[{}]}}",
            self.joined, self.scanned, stems.join(","), disc.join(","),
            conf.join(","), spans.join(","))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DocMeta {
    pub id: String,
    pub version: u32,
    pub len: u64,
    pub fingerprint: u64,
    pub collection: String,
    pub owner: String,
    pub tags: Vec<String>,
    pub kind: u8,
}
impl DocMeta {
    fn new(id: String, version: u32, len: u64, fingerprint: u64) -> Self {
        DocMeta { id, version, len, fingerprint, collection: String::new(),
            owner: String::new(), tags: Vec::new(), kind: KIND_TEXT }
    }
}

#[derive(Clone, Debug, Default)]
pub struct QueryScope {
    pub doc_ids: Vec<String>,
    pub collections: Vec<String>,
    pub tags_any: Vec<String>,
    pub owners: Vec<String>,
    pub after: Option<String>,
    pub before: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Query {
    pub text: String,
    pub scope: QueryScope,
}
impl Query {
    pub fn parse(input: &str) -> Query {
        let mut q = Query { text: String::new(), scope: QueryScope::default() };
        let mut rest: Vec<&str> = Vec::new();
        for tok in input.split_whitespace() {
            if let Some(v) = tok.strip_prefix("collection:") { q.scope.collections.push(v.into()); }
            else if let Some(v) = tok.strip_prefix("doc:") { q.scope.doc_ids.push(v.into()); }
            else if let Some(v) = tok.strip_prefix("tag:") { q.scope.tags_any.push(v.into()); }
            else if let Some(v) = tok.strip_prefix("owner:") { q.scope.owners.push(v.into()); }
            else if let Some(v) = tok.strip_prefix("after:") { q.scope.after = Some(v.into()); }
            else if let Some(v) = tok.strip_prefix("before:") { q.scope.before = Some(v.into()); }
            else { rest.push(tok); }
        }
        q.text = rest.join(" ");
        q
    }
}

#[derive(Clone, Debug)]
#[derive(Default)]
pub struct IngestOptions {
    pub collection: String,
    pub owner: String,
    pub tags: Vec<String>,
}

fn parse_date_int(s: &str) -> Option<u64> {
    extract_dates(s).first().and_then(|d| d.parse().ok())
}

#[derive(Clone, Debug)]
struct Section {
    doc: usize,
    start: u64,
    end: u64,
    header: String,
    date_min: u64,
    date_max: u64,
    /// Turn metadata read from the heading at index time: the turn number in
    /// its document, the speaker, and (in date_min/date_max) the turn date.
    /// turn 0 + empty speaker mean the heading is not a turn heading.
    turn: u32,
    speaker: String,
}
#[derive(Clone, Debug)]
struct TileMeta { section: usize }
#[derive(Clone, Debug)]
struct SegMeta { section: usize }

/// Global term interning: one owned string per distinct term for the
/// whole archive; shard postings key by u32 id instead of duplicating
/// the string in every shard and channel map.
#[derive(Default)]
pub struct Vocab {
    map: FastMap<String, u32>,
    terms: Vec<String>,
}
impl Vocab {
    pub fn new() -> Self { Vocab::default() }
    pub fn len(&self) -> usize { self.terms.len() }
    pub fn is_empty(&self) -> bool { self.terms.is_empty() }
    pub fn get(&self, s: &str) -> Option<u32> { self.map.get(s).copied() }
    fn intern(&mut self, s: &str) -> u32 {
        match self.map.get(s) {
            Some(&id) => id,
            None => {
                let id = self.terms.len() as u32;
                self.map.insert(s.to_string(), id);
                self.terms.push(s.to_string());
                id
            }
        }
    }
    fn save(&self, path: &Path) -> Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.terms.len() as u32).to_le_bytes());
        for term in &self.terms {
            buf.extend_from_slice(&(term.len() as u32).to_le_bytes());
            buf.extend_from_slice(term.as_bytes());
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &buf)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
    fn load(path: &Path) -> Result<Vocab> {
        let buf = std::fs::read(path)?;
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            if *pos + n > buf.len() { return Err(msg("vocab.bin truncated")); }
            let s = &buf[*pos..*pos + n];
            *pos += n;
            Ok(s)
        };
        let n = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut v = Vocab::default();
        v.map.reserve(n);
        v.terms.reserve(n);
        for _ in 0..n {
            let len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            let s = String::from_utf8_lossy(take(&mut pos, len)?).into_owned();
            let id = v.terms.len() as u32;
            v.map.insert(s.clone(), id);
            v.terms.push(s);
        }
        Ok(v)
    }
}

struct Shard {
    docs: Vec<DocMeta>,
    /// Per doc: true when this row is not the live version any more (a
    /// replaced or deleted document). Tombstoned rows stay in the merged
    /// index until a compaction rebuilds the shard, and every query path
    /// that reads sections skips them through `live`.
    dead: Vec<bool>,
    sections: Vec<Section>,
    tiles: Vec<TileMeta>,
    segs: Vec<SegMeta>,
    seg_len: Vec<u32>,
    tile_keys: Vec<u8>, // tiles * DIM, flat
    postings: FastMap<u32, Vec<u32>>, // packed (seg,tf) entries by term id
    case_postings: FastMap<u32, Vec<u32>>, // exact channel: seg ids only (tf unused)
    field_postings: FastMap<u32, Vec<(u32, u32)>>, // term id -> (section, tf)
    date_postings: FastMap<u32, Vec<u32>>,  // YYYYMMDD term id -> seg ids (tf unused)
    seg_norm: Vec<f32>, // per-seg BM25 length norm, refreshed when avgdl changes
    learned_keys: Vec<[f32; learned::LDIM]>,
    avgdl: f64,
    // Section-level stats for field-weighted scoring. Derived from the
    // persisted sections/segs at open time, so the archive format is
    // unchanged and old archives still load.
    sec_len: Vec<u32>,
    sec_hlen: Vec<u32>,
    avg_sec_len: f64,
    avg_hlen: f64,
    centroid_sum: [f32; DIM],
}
impl Default for Shard {
    fn default() -> Self {
        Shard { docs: Vec::new(), dead: Vec::new(), sections: Vec::new(), tiles: Vec::new(), segs: Vec::new(),
            seg_len: Vec::new(), seg_norm: Vec::new(), tile_keys: Vec::new(), postings: FastMap::default(),
            case_postings: FastMap::default(), field_postings: FastMap::default(),
            date_postings: FastMap::default(), learned_keys: Vec::new(), avgdl: 1.0,
            sec_len: Vec::new(), sec_hlen: Vec::new(), avg_sec_len: 1.0, avg_hlen: 1.0,
            centroid_sum: [0f32; DIM] }
    }
}
struct ShardSearchOut {
    si: usize,
    adds: Vec<(u64, f64, u8)>,
    trigram: Vec<(u64, usize, u32)>,
    lexical_any: bool,
    learned_any: bool,
}

/// Scope resolved once per query: which docs a caller may cite, and the date
/// bounds as integers. Resolving it per candidate section (as the old
/// `scope_matches` did) repeated string comparisons for every ranked
/// section, and a shard with no allowed doc was still fully scored.
struct ScopeMask {
    doc_ok: Vec<Vec<bool>>,
    shards_any: Vec<bool>,
    after: Option<u64>,
    before: Option<u64>,
}

impl ScopeMask {
    fn build(arch: &Archive, scope: &QueryScope) -> ScopeMask {
        let mut doc_ok: Vec<Vec<bool>> = Vec::with_capacity(arch.shards.len());
        let mut shards_any = Vec::with_capacity(arch.shards.len());
        for sh in &arch.shards {
            let row: Vec<bool> = sh.docs.iter().map(|doc| {
                (scope.doc_ids.is_empty() || scope.doc_ids.iter().any(|d| d == &doc.id))
                    && (scope.collections.is_empty() || scope.collections.iter().any(|c| c == &doc.collection))
                    && (scope.owners.is_empty() || scope.owners.iter().any(|o| o == &doc.owner))
                    && (scope.tags_any.is_empty()
                        || scope.tags_any.iter().any(|t| doc.tags.iter().any(|x| x == t)))
            }).collect();
            shards_any.push(row.iter().any(|b| *b));
            doc_ok.push(row);
        }
        ScopeMask {
            doc_ok, shards_any,
            after: scope.after.as_deref().map(|a| parse_date_int(a).unwrap_or(0)),
            before: scope.before.as_deref().map(|b| parse_date_int(b).unwrap_or(u64::MAX)),
        }
    }

    fn doc(&self, si: usize, doc: usize) -> bool {
        self.doc_ok.get(si).and_then(|r| r.get(doc)).copied().unwrap_or(false)
    }

    /// Doc scope plus the section's date range (undated sections never match
    /// a date bound, as before).
    fn section(&self, si: usize, doc: usize, sec: &Section) -> bool {
        if !self.doc(si, doc) { return false; }
        if let Some(av) = self.after {
            if sec.date_max == 0 || sec.date_max < av { return false; }
        }
        if let Some(bv) = self.before {
            if sec.date_min == 0 || sec.date_min > bv { return false; }
        }
        true
    }
}

/// Corpus-wide (selected-shard) statistics for the section-level lexical
/// channel. A shard-local idf is not comparable across a multi-shard archive:
/// a term that is rare in one shard and common in another gets two different
/// weights for the same query.
struct LexStats {
    n: f64,
    avg_body: f32,
    avg_head: f32,
    df: FastMap<u32, usize>,
}

pub enum PrepSource {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

pub struct Prep {
    idx: usize,
    id: String,
    version: u32,
    meta_opts: IngestOptions,
    src: PrepSource,
}

/// One in-memory text blob to ingest (see Archive::ingest_blobs).
pub struct IngestBlob {
    pub doc_id: String,
    pub data: Vec<u8>,
    pub opts: IngestOptions,
}

pub struct Archive {
    root: PathBuf,
    nshards: usize,
    versions: FastMap<(String, u32), DocMeta>,
    // highest version per doc id, kept in step with `versions` so the ingest
    // hot path is O(1) per item instead of scanning every stored version
    latest: FastMap<String, u32>,
    shards: Vec<Shard>,
    learned: Option<learned::LearnedModel>,
    sheets: Vec<sheet::Workbook>,
    defer_save: bool,
    dirty_shards: HashSet<usize>,
    vocab: Vocab,
    /// Terms already durable in vocab.bin + vocab.log.
    vocab_logged: usize,
    /// Replayed append-journal state per shard (base snapshot + segment runs).
    journal: Vec<segment::ShardLog>,
    /// Fragments merged into memory but not yet written as a segment.
    pending: Vec<Vec<segment::Fragment>>,
    /// Records queued for the next journal append.
    pending_records: Vec<segment::Record>,
    /// Versions explicitly tombstoned (replayed; dead is otherwise derived
    /// from `latest`).
    tombstones: HashSet<(String, u32)>,
    /// Files unreferenced after the next checkpoint, deleted once it lands.
    retired_files: Vec<PathBuf>,
    /// Journal records appended since the last checkpoint.
    journal_dirty: usize,
    // Stem map for the join paths, keyed by the vocabulary generation it was
    // built from: an ingest that interns new terms changes the generation, so
    // the next join rebuilds instead of using a stale map (the old OnceLock
    // never invalidated and a long-lived daemon joined on pre-ingest terms).
    py_stem_index: StemCache,
    // Bumped whenever the vocabulary is rewritten (compaction), so a stem map
    // survives ordinary appends but not a renumbering.
    vocab_epoch: std::sync::atomic::AtomicU64,
    /// Cached round-level index, keyed by the live document-set fingerprint.
    pub(crate) rounds: std::sync::RwLock<Option<(u64, std::sync::Arc<rounds::RoundIndex>)>>,
    /// Owner-scoped section salience beside the archive. Interior mutability
    /// because a search reads it (ranking) and writes it (access evidence)
    /// through `&self`, and the daemon serves many queries from one Archive.
    salience: std::sync::Mutex<salience::Salience>,
    /// Owner-scoped community cards beside the archive: a sleep-time digest
    /// of the sections, never consulted by a query unless a caller asks.
    consolidation: std::sync::Mutex<consolidation::Consolidation>,
    /// Structured event/timeline index, keyed by the archive identity it was
    /// built from (an ingest changes the key and the index is rebuilt).
    pub(crate) events_cache:
        std::sync::Mutex<Option<(u64, std::sync::Arc<events::EventIndex>)>>,
    /// Entity-passage PPR channel state (lazy per-shard graphs and knobs).
    ppr: ppr::PprStore,
}

pub struct SheetStoredInfo {
    pub doc_id: String,
    pub version: u32,
}

#[derive(Clone, Debug)]
pub struct TableHit {
    pub doc_id: String,
    pub version: u32,
    pub sheet_name: String,
    pub table_name: String,
    pub range: String,
    pub score: f64,
}

fn sanitize_field(s: &str) -> String {
    s.chars().map(|c| if c == '\t' || c == '\r' || c == '\n' { ' ' } else { c }).collect::<String>().trim().to_string()
}
fn sanitize_tags(tags: &[String]) -> Vec<String> {
    tags.iter().map(|t| t.replace(',', " ").trim().to_string()).filter(|t| !t.is_empty()).collect()
}

/// `path` if free, else `path.<suffix><n>`: base and merged segment names are
/// derived from generations, and a generation can repeat after a rebuild.
fn unique_path(path: &Path, suffix: &str) -> PathBuf {
    if !path.exists() { return path.to_path_buf(); }
    for n in 1..1000u32 {
        let cand = path.with_extension(format!("{suffix}{n}"));
        if !cand.exists() { return cand; }
    }
    path.to_path_buf()
}

fn read_cfg(root: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(root.join(CFG_FILE)).ok()?;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("shards=") {
            if let Ok(n) = v.trim().parse::<usize>() { return Some(n); }
        }
    }
    None
}

/// Archive identity written at create time ("" for archives made before it
/// existed). Callers that cache anything derived from the vocabulary key on
/// it so a re-created archive cannot be mistaken for the old one.
fn read_cfg_epoch(root: &Path) -> String {
    let text = match std::fs::read_to_string(root.join(CFG_FILE)) {
        Ok(t) => t, Err(_) => return String::new(),
    };
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("epoch=") {
            return v.trim().to_string();
        }
    }
    String::new()
}

fn new_epoch() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos()).unwrap_or(0);
    format!("{:x}{:x}", now, std::process::id())
}

fn docset_fp(docs: &[DocMeta]) -> u64 {
    let mut sorted: Vec<&DocMeta> = docs.iter().collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id).then(a.version.cmp(&b.version)));
    let mut h = fnv_init();
    for d in sorted {
        fnv_update(&mut h, d.id.as_bytes());
        fnv_update(&mut h, &d.version.to_le_bytes());
        fnv_update(&mut h, &d.len.to_le_bytes());
        fnv_update(&mut h, &d.fingerprint.to_le_bytes());
        fnv_update(&mut h, d.collection.as_bytes());
        fnv_update(&mut h, d.owner.as_bytes());
        fnv_update(&mut h, d.tags.join(",").as_bytes());
        fnv_update(&mut h, &[d.kind]);
    }
    h
}

fn fingerprint_of(src: &Path) -> Result<(u64, u64)> {
    let mut f = File::open(src)?;
    let mut h = fnv_init();
    let mut n: u64 = 0;
    let mut buf = vec![0u8; 65536];
    loop {
        let r = f.read(&mut buf)?;
        if r == 0 { break; }
        fnv_update(&mut h, &buf[..r]);
        n += r as u64;
    }
    Ok((n, h))
}

fn copy_stream(src: &Path, dest: &Path) -> Result<(u64, u64)> {
    std::fs::create_dir_all(dest.parent().unwrap_or(Path::new(".")))?;
    let mut input = File::open(src)?;
    let mut output = File::create(dest)?;
    let mut fp = fnv_init();
    let mut len: u64 = 0;
    let mut buf = vec![0u8; 65536];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 { break; }
        output.write_all(&buf[..n])?;
        fnv_update(&mut fp, &buf[..n]);
        len += n as u64;
    }
    output.flush()?;
    Ok((len, fp))
}

/// One text file to ingest in bulk (see Archive::ingest_many).
#[derive(Clone, Debug)]
pub struct IngestItem {
    pub path: PathBuf,
    pub doc_id: Option<String>,
    pub opts: IngestOptions,
}
impl IngestItem {
    pub fn new(path: impl Into<PathBuf>, doc_id: Option<String>, opts: IngestOptions) -> Self {
        IngestItem { path: path.into(), doc_id, opts }
    }
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_alphanumeric() || c == '-' || c == '_' {
            out.extend(c.to_lowercase());
        } else if !out.ends_with('-') { out.push('-'); }
    }
    let out = out.trim_matches('-').to_string();
    if out.is_empty() { "doc".to_string() } else { out.chars().take(64).collect() }
}

// ---------------------------------------------------------------- channels

// Per-query fallback defaults, calibrated on the disjoint 101-question set
// (odd/even split) only; the probe and hard held-out sets are never loaded
// during calibration.
