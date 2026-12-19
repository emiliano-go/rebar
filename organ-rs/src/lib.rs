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

pub mod codeindex;
pub mod context;
pub mod engram;
pub mod ffi;
pub mod learned;
pub mod reader;
pub mod sheet;
pub mod segment;
pub mod sparse;
pub mod token;

pub use token::{extract_dates, stem, tokenize, tokenize_case};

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

#[allow(dead_code)]
fn quantize_into(v: &[f32; DIM], out: &mut Vec<u8>) {
    for &x in v.iter() {
        out.push((x * 127.0).round().clamp(0.0, 127.0) as u8);
    }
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
impl Shard {
    /// True when the doc row is still the live version.
    fn live(&self, doc: usize) -> bool {
        !self.dead.get(doc).copied().unwrap_or(false)
    }
    fn dead_count(&self) -> usize { self.dead.iter().filter(|d| **d).count() }
    fn compute_norms(&mut self) {
        self.seg_norm = self.seg_len.iter().map(|&dl| {
            (1.0 - 0.75 + 0.75 * dl as f32 / self.avgdl as f32).max(0.01)
        }).collect();
        self.compute_section_stats();
    }
    /// Per-section body length (sum of its segment lengths) and heading
    /// length, plus their averages. Body tf is folded from the segment
    /// postings at query time; only the lengths need to be kept here.
    fn compute_section_stats(&mut self) {
        self.sec_len = vec![0u32; self.sections.len()];
        for (si, seg) in self.segs.iter().enumerate() {
            if let (Some(len), Some(slot)) = (self.seg_len.get(si), self.sec_len.get_mut(seg.section)) {
                *slot = slot.saturating_add(*len);
            }
        }
        self.sec_hlen = self.sections.iter()
            .map(|s| tokenize(&s.header).len() as u32).collect();
        let n = self.sections.len() as f64;
        self.avg_sec_len = if n > 0.0 {
            (self.sec_len.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
        self.avg_hlen = if n > 0.0 {
            (self.sec_hlen.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
    }
    fn compute_avgdl(&mut self) {
        let n = self.segs.len() as f64;
        self.avgdl = if n > 0.0 {
            (self.seg_len.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
    }
    fn compute_centroid_sum(&mut self) {
        self.centroid_sum = [0f32; DIM];
        self.add_tiles_to_centroid(0);
    }
    fn add_tiles_to_centroid(&mut self, from_tile: usize) {
        for t in from_tile..self.tiles.len() {
            let base = t * DIM;
            for i in 0..DIM {
                self.centroid_sum[i] += self.tile_keys[base + i] as f32 / 127.0;
            }
        }
    }
    fn centroid_cos(&self, sparse: &[(usize, u32)]) -> f32 {
        let norm: f32 = self.centroid_sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm <= 0.0 { return 0.0; }
        let mut s = 0f32;
        for &(d, q) in sparse { s += (q as f32 / 127.0) * (self.centroid_sum[d] / norm); }
        s
    }
    fn apply_heading(&mut self, doc_idx: usize, abs: u64, header: &str, cur: &mut usize) {
        let (turn, speaker, date) = parse_turn_heading(header);
        let c = &mut self.sections[*cur];
        if c.start == abs && c.header.is_empty() && c.end == 0 {
            c.header = header.to_string();
            c.turn = turn;
            c.speaker = speaker;
            if date != 0 { c.date_min = date; c.date_max = date; }
            return;
        }
        c.end = abs;
        self.sections.push(Section { doc: doc_idx, start: abs, end: 0,
            header: header.to_string(), date_min: date, date_max: date,
            turn, speaker });
        *cur = self.sections.len() - 1;
    }
    fn index_stream(&mut self, doc_idx: usize, reader: &mut dyn Read, vocab: &mut Vocab) -> std::result::Result<(), Error> {
        let doc_id = self.docs[doc_idx].id.clone();
        let sec_start = self.sections.len();
        self.sections.push(Section { doc: doc_idx, start: 0, end: 0, header: String::new(),
            date_min: 0, date_max: 0, turn: 0, speaker: String::new() });
        let mut cur_section = self.sections.len() - 1;
        let mut heading_stack: Vec<(usize, String)> = Vec::new();
        let mut at_line_start = true;
        let mut base: u64 = 0;
        let mut tilebuf: Vec<u8> = Vec::with_capacity(TILE);
        let mut chunk = vec![0u8; 65536];
        loop {
            let n = reader.read(&mut chunk)?;
            if n == 0 { break; }
            let mut rest = &chunk[..n];
            while !rest.is_empty() {
                let take = (TILE - tilebuf.len()).min(rest.len());
                tilebuf.extend_from_slice(&rest[..take]);
                rest = &rest[take..];
                if tilebuf.len() == TILE {
                    self.index_tile(doc_idx, &tilebuf, base, &mut at_line_start, &mut cur_section, &mut heading_stack, vocab);
                    base += TILE as u64;
                    tilebuf.clear();
                }
            }
        }
        if !tilebuf.is_empty() {
            let len = tilebuf.len() as u64;
            self.index_tile(doc_idx, &tilebuf, base, &mut at_line_start, &mut cur_section, &mut heading_stack, vocab);
            base += len;
        }
        self.sections[cur_section].end = base;
        // Turn numbers: a heading may carry its own ("## 3 User (...)"), but
        // the common shape has none, so number the turn sections of this doc
        // in order and let an explicit number resynchronize the count.
        let mut n = 0u32;
        for si in sec_start..self.sections.len() {
            if self.sections[si].speaker.is_empty() { continue; }
            match self.sections[si].turn {
                0 => { n += 1; self.sections[si].turn = n; }
                t => n = t,
            }
        }
        // field postings: doc-id tokens (x3, all sections) + header tokens (x2)
        let id_toks = tokenize(&doc_id);
        for si in sec_start..self.sections.len() {
            let mut tf: BTreeMap<String, u32> = BTreeMap::new();
            for t in &id_toks { *tf.entry(t.clone()).or_insert(0) += 3; }
            for t in tokenize(&self.sections[si].header.clone()) {
                *tf.entry(t).or_insert(0) += 2;
            }
            // also stemmed header/id tokens at same weight
            let extra: Vec<(String, u32)> = tf.iter().map(|(t, c)| (stem(t), *c)).collect();
            for (t, c) in extra { tf.entry(t).or_insert(c); }
            for (t, c) in tf {
                let id = vocab.intern(&t);
                self.field_postings.entry(id).or_default().push((si as u32, c));
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn index_tile(&mut self, doc_idx: usize, bytes: &[u8], base: u64,
                  at_line_start: &mut bool, cur_section: &mut usize,
                  heading_stack: &mut Vec<(usize, String)>, vocab: &mut Vocab) {
        let mut headings: Vec<(usize, String)> = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let line_start = (i == 0 && *at_line_start) || (i > 0 && bytes[i - 1] == b'\n');
            let n_hash = if line_start && bytes[i] == b'#' {
                bytes[i..].iter().take_while(|&&b| b == b'#').count()
            } else { 0 };
            if (1..=6).contains(&n_hash) && (i + n_hash == bytes.len() || matches!(bytes[i + n_hash], b' ' | b'\t')) {
                let mut j = i;
                while j < bytes.len() && bytes[j] != b'\n' { j += 1; }
                let level = bytes[i..j].iter().take_while(|&&b| b == b'#').count();
                let title: String = String::from_utf8_lossy(&bytes[i..j]).trim()
                    .trim_start_matches('#').trim().chars().take(120).collect();
                while heading_stack.last().is_some_and(|(lv, _)| *lv >= level) {
                    heading_stack.pop();
                }
                heading_stack.push((level, title));
                let chain = heading_stack.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>().join(" > ");
                headings.push((i, chain));
                i = j;
            } else { i += 1; }
        }
        let mut bounds: Vec<usize> = vec![0];
        for &(pos, _) in &headings { if pos > 0 { bounds.push(pos); } }
        bounds.push(bytes.len());
        if let Some((0, header)) = headings.first() {
            self.apply_heading(doc_idx, base, header, cur_section);
        }
        let tile_section = *cur_section;
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a > 0 {
                if let Some((_, header)) = headings.iter().find(|&&(p, _)| p == a) {
                    self.apply_heading(doc_idx, base + a as u64, header, cur_section);
                }
            }
            if b <= a { continue; }
            let seg_section = *cur_section;
            let seg_id = self.segs.len() as u32;
            let seg_bytes = &bytes[a..b];
            let text_cow;
            let text: &str = match std::str::from_utf8(seg_bytes) {
                Ok(s) => s,
                Err(_) => { text_cow = String::from_utf8_lossy(seg_bytes).into_owned(); &text_cow }
            };
            let (mut toks, mut ctoks): (Vec<std::borrow::Cow<'_, str>>, Vec<std::borrow::Cow<'_, str>>) =
                if seg_bytes.is_ascii() {
                    token::tokenize_ascii_cows(text)
                } else {
                    let (l, c) = token::tokenize_both(text);
                    (l.into_iter().map(std::borrow::Cow::Owned).collect(),
                     c.into_iter().map(std::borrow::Cow::Owned).collect())
                };
            let ntoks = toks.len() as u32;
            // BM25 postings by sort-count over Cow tokens (borrowed slices
            // for known terms: zero allocation on the insert path).
            toks.sort_unstable();
            let mut surfaces: Vec<(std::borrow::Cow<'_, str>, u32)> = Vec::new();
            for tok in toks {
                match surfaces.last_mut() {
                    Some((s, c)) if *s == tok => *c += 1,
                    _ => surfaces.push((tok, 1)),
                }
            }
            let mut extras: Vec<(String, u32)> = Vec::new();
            for (surf, cnt) in &surfaces {
                let st = stem(surf);
                if st != *surf { extras.push((st, *cnt)); }
                if surf.contains('_') {
                    for part in surf.split('_') {
                        if part.chars().count() >= 2 {
                            extras.push((part.to_string(), *cnt));
                        }
                    }
                }
            }
            extras.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            {
                fn push_posting(map: &mut FastMap<u32, Vec<u32>>, id: u32, val: u32) {
                    match map.get_mut(&id) {
                        Some(l) => l.push(val),
                        None => { map.insert(id, vec![val]); }
                    }
                }
                let mut si = surfaces.into_iter().peekable();
                let mut ei = extras.into_iter().peekable();
                while si.peek().is_some() || ei.peek().is_some() {
                    let key_is_surf = match (si.peek(), ei.peek()) {
                        (Some((s, _)), Some((e, _))) => s.as_ref() <= e.as_str(),
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => unreachable!(),
                    };
                    let (key_cow, mut tf) = if key_is_surf {
                        si.next().unwrap()
                    } else {
                        // extras key is owned String; wrap so merge loop is uniform
                        let (k, c) = ei.next().unwrap();
                        (std::borrow::Cow::Owned(k), c)
                    };
                    while let Some((e, c)) = ei.peek() {
                        if e.as_str() == key_cow.as_ref() { tf += *c; ei.next(); } else { break; }
                    }
                    let pid = vocab.intern(key_cow.as_ref());
                    push_posting(&mut self.postings, pid, pack_entry(seg_id, tf));
                }
            }
            // case postings: sort-count, seg id once per distinct term,
            // only for case-bearing tokens (see exact_rank).
            ctoks.sort_unstable();
            {
                let mut prev: Option<&str> = None;
                for tok in &ctoks {
                    let ts: &str = tok.as_ref();
                    if prev != Some(ts) {
                        if ts.chars().any(|c| c.is_uppercase()) {
                            let cid = vocab.intern(ts);
                            match self.case_postings.get_mut(&cid) {
                                Some(l) => l.push(seg_id),
                                None => { self.case_postings.insert(cid, vec![seg_id]); }
                            }
                        }
                        prev = Some(ts);
                    }
                }
            }
            // date postings (cheap gate: only when a date-ish separator exists)
            if seg_bytes.iter().any(|&b| b == b'-' || b == b'/' || b == b'.') {
                let mut dates = extract_dates(text);
                if !dates.is_empty() {
                    dates.sort();
                    dates.dedup();
                    let mut dmin = u64::MAX; let mut dmax = 0u64;
                    for d in &dates {
                        if let Ok(v) = d.parse::<u64>() { dmin = dmin.min(v); dmax = dmax.max(v); }
                        let did = vocab.intern(d);
                        self.date_postings.entry(did).or_default().push(seg_id);
                    }
                    if dmax > 0 {
                        let sec = &mut self.sections[seg_section];
                        if sec.date_min == 0 || dmin < sec.date_min { sec.date_min = dmin; }
                        if dmax > sec.date_max { sec.date_max = dmax; }
                    }
                }
            }
            self.seg_len.push(ntoks);
            self.seg_norm.push(0.0);
            self.segs.push(SegMeta { section: seg_section });
        }
        self.tile_keys.extend_from_slice(&trigram_quantized(bytes));
        self.tiles.push(TileMeta { section: tile_section });
        *at_line_start = bytes.last() == Some(&b'\n');
    }
}

// ---------------------------------------------------------------- archive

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

impl Archive {
    pub fn create(root: &Path) -> Result<Archive> { Archive::create_with_shards(root, DEFAULT_SHARDS) }

    pub fn create_with_shards(root: &Path, nshards: usize) -> Result<Archive> {
        std::fs::create_dir_all(root.join(DOCS_DIR))?;
        std::fs::create_dir_all(root.join(INDEX_DIR))?;
        std::fs::create_dir_all(root.join(SHEETS_DIR))?;
        let cfg = root.join(CFG_FILE);
        if !cfg.exists() {
            // The epoch identifies this archive directory across re-creation:
            // a stem-vocabulary delta cache keyed only by term count would
            // serve stale stems after an archive was deleted and rebuilt with
            // a different corpus that happens to reach the same length.
            let epoch = new_epoch();
            std::fs::write(&cfg, format!("shards={}\nepoch={}\n", nshards.max(1), epoch))?;
        }
        let m = root.join(MANIFEST);
        if !m.exists() { File::create(&m)?; }
        Archive::open(root)
    }

    pub fn open(root: &Path) -> Result<Archive> {
        let nshards = read_cfg(root).unwrap_or(DEFAULT_SHARDS).max(1);
        let mut arch = Archive {
            root: root.to_path_buf(), nshards, versions: FastMap::default(),
            latest: FastMap::default(),
            shards: (0..nshards).map(|_| Shard::default()).collect(),
            learned: None, sheets: Vec::new(), defer_save: false, dirty_shards: HashSet::new(),
            vocab: Vocab::default(), vocab_logged: 0,
            py_stem_index: std::sync::RwLock::new(None),
            vocab_epoch: std::sync::atomic::AtomicU64::new(0),
            journal: (0..nshards).map(|_| segment::ShardLog::default()).collect(),
            pending: (0..nshards).map(|_| Vec::new()).collect(),
            pending_records: Vec::new(),
            tombstones: HashSet::new(),
            retired_files: Vec::new(),
            journal_dirty: 0,
        };
        arch.read_manifest()?;
        // Replay the append journal over the manifest snapshot. Records are
        // absolute state (a doc row, a base generation), so replay is
        // idempotent even when the snapshot already contains them.
        let replay = segment::read_journal(&arch.root).map_err(msg)?;
        for r in &replay.records {
            match r {
                segment::Record::Doc(m) => {
                    arch.versions.insert((m.id.clone(), m.version), m.clone());
                }
                segment::Record::Del { id, version } => {
                    arch.versions.remove(&(id.clone(), *version));
                }
                segment::Record::Tomb { id, version } => {
                    arch.tombstones.insert((id.clone(), *version));
                }
                segment::Record::Seg { shard, .. } | segment::Record::Base { shard, .. } => {
                    if let Some(sl) = arch.journal.get_mut(*shard as usize) { sl.apply(r); }
                }
            }
        }
        arch.rebuild_latest();
        if replay.valid_len < replay.total_len {
            // A crash mid-append left a torn record: cut it before a later
            // append would hide behind it.
            segment::truncate_journal(&arch.root, replay.valid_len).map_err(msg)?;
        }
        let vocab_path = root.join(VOCAB_FILE);
        if vocab_path.exists() {
            arch.vocab = Vocab::load(&vocab_path)?;
        }
        let (logged, vvalid, vtotal) = segment::read_vocab_log(root).map_err(msg)?;
        if vvalid < vtotal {
            segment::truncate_vocab_log(root, vvalid).map_err(msg)?;
        }
        // Replaying log terms over a snapshot is idempotent: intern returns
        // the existing id for a term the snapshot already holds.
        for t in logged { arch.vocab.intern(&t); }
        arch.vocab_logged = arch.vocab.len();
        let mut force_rebuild_all = false;
        if !vocab_path.exists() && arch.vocab.is_empty() {
            // stale v7 sidecars without their vocab cannot be trusted
            let idx_dir = root.join(INDEX_DIR);
            if idx_dir.exists() {
                if let Ok(rd) = std::fs::read_dir(&idx_dir) {
                    if rd.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".bin")) {
                        force_rebuild_all = true;
                    }
                }
            }
        }
        let lp = root.join(LEARNED_FILE);
        if lp.exists() {
            arch.learned = Some(learned::LearnedModel::load(&lp).map_err(msg)?);
        }
        // validate doc files exist with right length (cheap stat per doc)
        for meta in arch.latest_docs() {
            let p = arch.doc_path(&meta.id, meta.version);
            match std::fs::metadata(&p) {
                Ok(md) if md.len() == meta.len => {}
                Ok(md) => return Err(msg(format!("archive document {} size {} != manifest {}", p.display(), md.len(), meta.len))),
                Err(e) => return Err(msg(format!("archive document {} missing/unreadable ({}): {e}", p.display(), meta.id))),
            }
        }
        // group the latest docs by shard once instead of re-sorting the whole
        // latest set for every shard
        let mut expected: Vec<Vec<DocMeta>> = (0..nshards).map(|_| Vec::new()).collect();
        for meta in arch.latest_docs() {
            let si = arch.shard_of(&meta.id);
            expected[si].push(meta);
        }
        let exp_fps: Vec<u64> = expected.iter().map(|docs| docset_fp(docs)).collect();
        let mut rebuilt: Vec<usize> = Vec::new();
        for si in 0..nshards {
            let mut loaded = Shard::default();
            let sl = arch.journal[si].clone();
            if let Some(file) = &sl.base_file {
                let path = segment::segment_dir(&arch.root, si).join(file);
                if let Ok(b) = std::fs::read(&path) {
                    if let Ok((sh, _, _)) = load_shard_bytes(&b) { loaded = sh; }
                }
            } else if !force_rebuild_all {
                // pre-segment archive: shard-NN.bin is base generation 0
                if let Ok((sh, _m, d)) = load_shard(&arch.root, si) {
                    if d == exp_fps[si] && docset_fp(&sh.docs) == exp_fps[si] {
                        loaded = sh;
                    } else if !sh.docs.is_empty() {
                        // A stale base is still history: segments may follow it.
                        // Whether the live set is complete is checked below.
                        loaded = sh;
                    }
                }
            }
            arch.shards[si] = loaded;
            let mut need_rebuild = force_rebuild_all;
            for seg in sl.segments.iter() {
                if seg.last_seq <= sl.base_gen { continue; }
                let path = segment::segment_dir(&arch.root, si).join(&seg.file);
                match segment::SegmentRun::read(&path) {
                    Ok(run) if run.shard as usize == si => {
                        for f in &run.frags { arch.apply_fragment(si, f); }
                    }
                    _ => { need_rebuild = true; }
                }
            }
            arch.mark_dead(si);
            if !need_rebuild && !arch.shard_matches(si, &expected[si]) { need_rebuild = true; }
            if need_rebuild {
                arch.rebuild_shard_live(si)?;
                rebuilt.push(si);
            }
            // avgdl is derived from seg_len, which a base snapshot stores
            // only implicitly: after replaying fragments it must be recomputed
            // or BM25 ranks on the default 1.0 length prior.
            arch.shards[si].compute_avgdl();
            arch.shards[si].compute_norms();
        }
        // Learned keys are not carried in fragments (they depend on the
        // optional model), so a shard that replayed segments gets them
        // recomputed once at open when the model is present.
        if arch.learned.is_some() {
            for si in 0..nshards {
                if arch.journal[si].segments.iter().any(|g| g.last_seq > arch.journal[si].base_gen) {
                    arch.compute_learned_keys(si)?;
                }
            }
        }
        // Base snapshots are written before one checkpoint: a crash before the
        // checkpoint leaves the old journal replaying over the old base.
        for &si in &rebuilt { arch.persist_base_file(si)?; }
        if !rebuilt.is_empty() { arch.checkpoint()?; }
        let mut compacted = false;
        for si in 0..nshards { compacted |= arch.maybe_compact(si)?; }
        if compacted { arch.checkpoint()?; }
        arch.cleanup_orphans();
        arch.load_sheets()?;
        Ok(arch)
    }

    pub fn shard_count(&self) -> usize { self.nshards }
    pub fn shard_of(&self, id: &str) -> usize { (fnv_hash(id.as_bytes()) % self.nshards.max(1) as u64) as usize }

    fn doc_path(&self, id: &str, version: u32) -> PathBuf {
        self.root.join(DOCS_DIR).join(format!("{id}.v{version}.bin"))
    }
    fn shard_path(&self, si: usize) -> PathBuf {
        self.root.join(INDEX_DIR).join(format!("shard-{si:02}.bin"))
    }

    fn manifest_content(&self) -> String {
        let mut metas: Vec<&DocMeta> = self.versions.values().collect();
        metas.sort_by(|a, b| a.id.cmp(&b.id).then(a.version.cmp(&b.version)));
        let mut buf = String::new();
        for m in metas {
            buf.push_str(&format!("1\t{}\t{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\n",
                m.id, m.version, m.len, m.fingerprint,
                sanitize_field(&m.collection), sanitize_field(&m.owner),
                m.tags.join(","), m.kind));
        }
        buf
    }
    fn manifest_fp(&self) -> u64 { fnv_hash(self.manifest_content().as_bytes()) }

    fn write_manifest(&self) -> Result<()> {
        let tmp = self.root.join("manifest.tsv.tmp");
        std::fs::write(&tmp, self.manifest_content())?;
        std::fs::rename(&tmp, self.root.join(MANIFEST))?;
        Ok(())
    }
    fn read_manifest(&mut self) -> Result<()> {
        let path = self.root.join(MANIFEST);
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        self.versions.clear();
        self.latest.clear();
        for (ln, line) in text.lines().enumerate() {
            if line.is_empty() { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 5 || f.len() > 9 {
                return Err(msg(format!("manifest line {}: expected 5-9 fields, got {}", ln + 1, f.len())));
            }
            let version: u32 = f[2].parse().map_err(|_| msg(format!("manifest line {}: bad version", ln + 1)))?;
            let len: u64 = f[3].parse().map_err(|_| msg(format!("manifest line {}: bad length", ln + 1)))?;
            let fingerprint = u64::from_str_radix(f[4], 16)
                .map_err(|_| msg(format!("manifest line {}: bad fingerprint", ln + 1)))?;
            let mut meta = DocMeta::new(f[1].to_string(), version, len, fingerprint);
            if f.len() >= 6 { meta.collection = f[5].to_string(); }
            if f.len() >= 7 { meta.owner = f[6].to_string(); }
            if f.len() >= 8 && !f[7].is_empty() { meta.tags = f[7].split(',').map(|s| s.to_string()).collect(); }
            if f.len() >= 9 { meta.kind = f[8].parse().unwrap_or(KIND_TEXT); }
            self.versions.insert((meta.id.clone(), version), meta);
        }
        self.rebuild_latest();
        Ok(())
    }

    fn rebuild_latest(&mut self) {
        self.latest.clear();
        for (id, version) in self.versions.keys() {
            let slot = self.latest.entry(id.clone()).or_insert(0);
            if *version > *slot { *slot = *version; }
        }
    }

    fn note_version(&mut self, id: &str, version: u32) {
        match self.latest.get_mut(id) {
            Some(slot) if *slot >= version => {}
            Some(slot) => *slot = version,
            None => { self.latest.insert(id.to_string(), version); }
        }
    }

    fn latest_of(&self, id: &str) -> Option<&DocMeta> {
        let version = *self.latest.get(id)?;
        self.versions.get(&(id.to_string(), version))
    }

    fn latest_docs(&self) -> Vec<DocMeta> {
        let mut docs: Vec<DocMeta> = Vec::with_capacity(self.latest.len());
        for (id, version) in &self.latest {
            if let Some(meta) = self.versions.get(&(id.clone(), *version)) {
                docs.push(meta.clone());
            }
        }
        docs.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        docs
    }
    pub fn docs(&self) -> Vec<DocMeta> { self.latest_docs() }

    /// Every stored version of one doc id, newest first. The retrieval index
    /// holds the latest version only, so this is how a query finds out that an
    /// older version is still on record.
    pub fn versions_of(&self, id: &str) -> Vec<DocMeta> {
        let mut v: Vec<DocMeta> = self.versions.iter()
            .filter(|((doc, _), _)| doc == id)
            .map(|(_, m)| m.clone())
            .collect();
        v.sort_unstable_by_key(|a| std::cmp::Reverse(a.version));
        v
    }

    fn expected_shard_docs(&self, si: usize) -> Vec<DocMeta> {
        self.latest_docs().into_iter().filter(|m| self.shard_of(&m.id) == si).collect()
    }

    /// Rebuild one shard in memory from its live documents (the manifest is
    /// the truth): used on open when the persisted state is incomplete and by
    /// compaction to drop tombstoned rows.
    fn rebuild_shard_live(&mut self, si: usize) -> Result<()> {
        let expected = self.expected_shard_docs(si);
        let mut shard = Shard { docs: expected, ..Shard::default() };
        shard.dead = vec![false; shard.docs.len()];
        for di in 0..shard.docs.len() {
            if shard.docs[di].kind != KIND_TEXT { continue; }
            let meta = shard.docs[di].clone();
            let path = self.doc_path(&meta.id, meta.version);
            let mut file = File::open(&path).map_err(|e| msg(format!(
                "archive document {} missing/unreadable ({}): {e}", path.display(), meta.id)))?;
            shard.index_stream(di, &mut file, &mut self.vocab)?;
        }
        shard.compute_avgdl();
        shard.compute_norms();
        shard.compute_centroid_sum();
        self.shards[si] = shard;
        if self.learned.is_some() { self.compute_learned_keys(si)?; }
        Ok(())
    }

    /// Append new vocabulary terms to the log instead of rewriting the whole
    /// vocabulary snapshot per ingest.
    fn save_vocab_delta(&mut self) -> Result<()> {
        if self.vocab.len() == self.vocab_logged { return Ok(()); }
        let terms: Vec<String> = self.vocab.terms[self.vocab_logged..].to_vec();
        segment::append_vocab_log(&self.root, &terms).map_err(msg)?;
        self.vocab_logged = self.vocab.len();
        Ok(())
    }

    /// Write the shard's pending fragments as one immutable segment run and
    /// queue its journal record. The run is durable before the record is.
    fn stage_segment(&mut self, si: usize) -> Result<()> {
        if self.pending[si].is_empty() { return Ok(()); }
        self.save_vocab_delta()?;
        let first = self.journal[si].max_seq + 1;
        let mut frags = std::mem::take(&mut self.pending[si]);
        for (i, f) in frags.iter_mut().enumerate() { f.seq = first + i as u64; }
        let last = first + frags.len() as u64 - 1;
        let run = segment::SegmentRun { shard: si as u32, frags };
        let path = unique_path(&segment::seg_path(&self.root, si, first), "run");
        let (bytes, crc) = run.write_atomic(&path).map_err(msg)?;
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        self.pending_records.push(segment::Record::Seg {
            shard: si as u32, first_seq: first, last_seq: last, file,
            nfrag: run.frags.len() as u32, bytes, crc });
        Ok(())
    }

    /// Append queued records to the journal and fold them into the in-memory
    /// log state. One fsync for the whole batch.
    fn commit_records(&mut self) -> Result<()> {
        if self.pending_records.is_empty() { return Ok(()); }
        let recs = std::mem::take(&mut self.pending_records);
        segment::append_journal(&self.root, &recs).map_err(msg)?;
        for r in &recs {
            if let segment::Record::Seg { shard, .. } | segment::Record::Base { shard, .. } = r {
                if let Some(sl) = self.journal.get_mut(*shard as usize) { sl.apply(r); }
            }
        }
        self.journal_dirty += recs.len();
        Ok(())
    }

    /// Write a full shard snapshot as a new base generation. The BASE record
    /// reaches disk with the next checkpoint; a crash before it leaves the
    /// orphan snapshot ignored and the old journal replaying.
    fn persist_base_file(&mut self, si: usize) -> Result<()> {
        let gen = self.journal[si].max_seq;
        let mfp = self.manifest_fp();
        let dfp = docset_fp(&self.shards[si].docs);
        let buf = serialize_shard(&self.shards[si], mfp, dfp);
        let path = unique_path(&segment::base_path(&self.root, si, gen), "base");
        segment::write_atomic_durable(&path, &buf).map_err(msg)?;
        let crc = fnv_hash(&buf);
        if let Some(old) = self.journal[si].base_file.take() {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(old));
        }
        for seg in std::mem::take(&mut self.journal[si].segments) {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(seg.file));
        }
        self.journal[si].base_gen = gen;
        self.journal[si].base_file = Some(path.file_name().unwrap().to_string_lossy().into_owned());
        self.journal[si].base_crc = crc;
        Ok(())
    }

    /// Rewrite the manifest snapshot and a normalized journal (current base +
    /// pending runs), then drop files the normalized journal no longer names.
    /// Called after every compaction/merge and when the journal grows.
    fn checkpoint(&mut self) -> Result<()> {
        for si in 0..self.nshards { self.stage_segment(si)?; }
        self.commit_records()?;
        self.write_manifest()?;
        let mut recs: Vec<segment::Record> = Vec::new();
        for (si, sl) in self.journal.iter().enumerate() {
            if let Some(file) = &sl.base_file {
                recs.push(segment::Record::Base { shard: si as u32, gen: sl.base_gen,
                    file: file.clone(), crc: sl.base_crc });
            }
            for seg in &sl.segments {
                recs.push(segment::Record::Seg { shard: si as u32,
                    first_seq: seg.first_seq, last_seq: seg.last_seq,
                    file: seg.file.clone(), nfrag: seg.nfrag, bytes: seg.bytes,
                    crc: seg.crc });
            }
        }
        segment::rewrite_journal(&self.root, &recs).map_err(msg)?;
        self.journal_dirty = 0;
        for p in std::mem::take(&mut self.retired_files) { let _ = std::fs::remove_file(p); }
        for si in 0..self.nshards {
            if self.journal[si].base_file.is_some() {
                let _ = std::fs::remove_file(self.shard_path(si));
            }
        }
        Ok(())
    }

    /// Full compaction of one shard: rebuild from live documents and replace
    /// its history with one base generation.
    fn compact_shard(&mut self, si: usize) -> Result<()> {
        self.rebuild_shard_live(si)?;
        self.pending[si].clear();
        self.persist_base_file(si)?;
        Ok(())
    }

    /// Merge the smallest runs of one shard so replay stays bounded without
    /// reindexing anything (fragments are copied verbatim).
    fn merge_segments(&mut self, si: usize) -> Result<()> {
        self.stage_segment(si)?;
        self.commit_records()?;
        if self.journal[si].segments.len() <= SEGMENT_MERGE_MIN { return Ok(()); }
        let mut segs = self.journal[si].segments.clone();
        segs.sort_by_key(|s| s.nfrag);
        let chosen: Vec<segment::SegRec> = segs.into_iter().take(SEGMENT_MERGE_MIN).collect();
        let mut frags = Vec::new();
        for seg in &chosen {
            let run = segment::SegmentRun::read(
                &segment::segment_dir(&self.root, si).join(&seg.file)).map_err(msg)?;
            frags.extend(run.frags);
        }
        frags.sort_by_key(|f| f.seq);
        let first = frags.first().map(|f| f.seq).unwrap_or(1);
        let last = frags.last().map(|f| f.seq).unwrap_or(first);
        let run = segment::SegmentRun { shard: si as u32, frags };
        let path = unique_path(&segment::segment_dir(&self.root, si)
            .join(format!("merge-{first:012}-{last:012}.run")), "merge");
        let (bytes, crc) = run.write_atomic(&path).map_err(msg)?;
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        let sl = &mut self.journal[si];
        sl.segments.retain(|s| !chosen.iter().any(|c| c.file == s.file));
        sl.segments.push(segment::SegRec { first_seq: first, last_seq: last,
            file, nfrag: run.frags.len() as u32, bytes, crc });
        sl.segments.sort_by_key(|s| s.first_seq);
        for seg in chosen {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(seg.file));
        }
        Ok(())
    }

    /// Compact or merge one shard when its policy says so. Returns true when
    /// the journal changed and a checkpoint is due (the caller batches it).
    fn maybe_compact(&mut self, si: usize) -> Result<bool> {
        let sh = &self.shards[si];
        let total = sh.docs.len();
        let dead_ratio = if total == 0 { 0.0 } else { sh.dead_count() as f64 / total as f64 };
        let many_segments = self.journal[si].segments.len() > SEGMENT_MERGE_MIN;
        if dead_ratio >= COMPACT_DEAD_RATIO {
            self.compact_shard(si)?;
            Ok(true)
        } else if many_segments {
            self.merge_segments(si)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn persist_shard(&mut self, si: usize) -> Result<()> {
        if self.defer_save {
            self.dirty_shards.insert(si);
            Ok(())
        } else {
            self.dirty_shards.remove(&si);
            self.stage_segment(si)?;
            self.commit_records()?;
            if self.maybe_compact(si)? { self.checkpoint()?; }
            Ok(())
        }
    }
    pub fn set_defer_save(&mut self, v: bool) { self.defer_save = v; }
    pub fn flush(&mut self) -> Result<()> {
        let dirty: Vec<usize> = self.dirty_shards.drain().collect();
        let mut merged = false;
        for si in dirty {
            self.stage_segment(si)?;
            merged = true;
        }
        if merged { self.commit_records()?; }
        let mut changed = false;
        for si in 0..self.nshards { changed |= self.maybe_compact(si)?; }
        if changed || self.journal_dirty > JOURNAL_CHECKPOINT_RECORDS { self.checkpoint()?; }
        // The durability point: everything appended since the last flush is
        // on disk before the caller is told the ingest is done.
        segment::sync_journal(&self.root).map_err(msg)?;
        Ok(())
    }

    fn mark_dead(&mut self, si: usize) {
        let latest = &self.latest;
        let tombstones = &self.tombstones;
        let sh = &mut self.shards[si];
        sh.dead.clear();
        for d in &sh.docs {
            let live = latest.get(&d.id) == Some(&d.version)
                && !tombstones.contains(&(d.id.clone(), d.version));
            sh.dead.push(!live);
        }
    }

    fn shard_matches(&self, si: usize, expected: &[DocMeta]) -> bool {
        let sh = &self.shards[si];
        let mut live: Vec<&DocMeta> = sh.docs.iter().enumerate()
            .filter(|(i, _)| sh.live(*i)).map(|(_, d)| d).collect();
        if live.len() != expected.len() { return false; }
        let mut exp: Vec<&DocMeta> = expected.iter().collect();
        exp.sort_by(|a, b| a.id.cmp(&b.id));
        live.sort_by(|a, b| a.id.cmp(&b.id));
        live.iter().zip(exp.iter()).all(|(a, b)|
            a.id == b.id && a.version == b.version && a.fingerprint == b.fingerprint)
    }

    /// Remove segment/base files no journal record names (orphans from a crash
    /// between a file write and its record, or files retired after a
    /// checkpoint). Only runs after a successful open.
    fn cleanup_orphans(&self) {
        for si in 0..self.nshards {
            let dir = segment::segment_dir(&self.root, si);
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            let mut keep: HashSet<String> = HashSet::new();
            let sl = &self.journal[si];
            if let Some(f) = &sl.base_file { keep.insert(f.clone()); }
            for seg in &sl.segments { keep.insert(seg.file.clone()); }
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if !keep.contains(&name) { let _ = std::fs::remove_file(e.path()); }
            }
        }
    }

    fn compute_learned_keys(&mut self, si: usize) -> Result<()> {
        let model = match &self.learned { None => {
            self.shards[si].learned_keys.clear();
            return Ok(());
        } Some(m) => m.clone() };
        let refs: Vec<SourceRef> = {
            let sh = &self.shards[si];
            sh.sections.iter().map(|sec| {
                let d = &sh.docs[sec.doc];
                SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() }
            }).collect()
        };
        let mut keys = Vec::with_capacity(refs.len());
        for r in &refs {
            let bytes = self.fetch(r)?;
            let text = String::from_utf8_lossy(&bytes);
            keys.push(model.embed(&tokenize(&text)));
        }
        self.shards[si].learned_keys = keys;
        Ok(())
    }

    fn compute_learned_keys_range(&mut self, si: usize, from_sec: usize) -> Result<()> {
        let model = match &self.learned { None => return Ok(()), Some(m) => m.clone() };
        let refs: Vec<SourceRef> = {
            let sh = &self.shards[si];
            sh.sections.iter().skip(from_sec).map(|sec| {
                let d = &sh.docs[sec.doc];
                SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() }
            }).collect()
        };
        let mut keys = Vec::with_capacity(refs.len());
        for r in &refs {
            let bytes = self.fetch(r)?;
            keys.push(model.embed(&tokenize(&String::from_utf8_lossy(&bytes))));
        }
        let sh = &mut self.shards[si];
        if sh.learned_keys.len() < from_sec { sh.learned_keys.resize(from_sec, [0f32; learned::LDIM]); }
        sh.learned_keys.truncate(from_sec);
        sh.learned_keys.extend(keys);
        Ok(())
    }

    fn load_sheets(&mut self) -> Result<()> {
        let dir = self.root.join(SHEETS_DIR);
        self.sheets.clear();
        if !dir.exists() { return Ok(()); }
        let mut paths: Vec<PathBuf> = Vec::new();
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            if p.extension().map(|x| x == "sheet").unwrap_or(false) { paths.push(p); }
        }
        paths.sort();
        for p in paths {
            let wb = sheet::load_workbook(&p).map_err(msg)?;
            self.sheets.push(wb);
        }
        Ok(())
    }

    fn copy_in(&mut self, src: &Path, id: &str, version: u32) -> Result<(u64, u64)> {
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        copy_stream(src, &self.doc_path(id, version))
    }

    fn next_version(&self, id: &str) -> u32 {
        self.latest.get(id).map(|v| v + 1).unwrap_or(1)
    }

    pub fn ingest(&mut self, src: &Path, doc_id: Option<&str>) -> Result<DocMeta> {
        self.ingest_with(src, doc_id, &IngestOptions::default())
    }

    pub fn ingest_with(&mut self, src: &Path, doc_id: Option<&str>, opts: &IngestOptions) -> Result<DocMeta> {
        let raw_id = doc_id.map(|d| d.to_string()).unwrap_or_else(|| {
            src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "doc".into())
        });
        let id = slugify(&raw_id);
        // dedup: identical content + metadata to the latest version returns
        // it unchanged (repeated consumer ingest of the same paths must not
        // pile up versions)
        {
            let (n, h) = fingerprint_of(src)?;
            if let Some(latest) = self.latest_of(&id) {
                if latest.len == n && latest.fingerprint == h && latest.kind == KIND_TEXT
                    && latest.collection == sanitize_field(&opts.collection)
                    && latest.owner == sanitize_field(&opts.owner)
                    && latest.tags == sanitize_tags(&opts.tags) {
                    return Ok(latest.clone());
                }
            }
        }
        let version = self.next_version(&id);
        let (len, fp) = self.copy_in(src, &id, version)?;
        let mut meta = DocMeta::new(id.clone(), version, len, fp);
        meta.collection = sanitize_field(&opts.collection);
        meta.owner = sanitize_field(&opts.owner);
        meta.tags = sanitize_tags(&opts.tags);
        self.versions.insert((id.clone(), version), meta.clone());
        self.note_version(&id, version);
        self.pending_records.push(segment::Record::Doc(meta.clone()));
        let si = self.shard_of(&id);
        // A replacement tombstones the older versions instead of reindexing
        // the shard: the new version is appended like a new document and the
        // old rows are skipped by every query until compaction drops them.
        self.tombstone_others(si, &id, version);
        let sec_start = self.shards[si].sections.len();
        let tile_start = self.shards[si].tiles.len();
        let mut frag_shard = Shard::default();
        frag_shard.docs.push(meta.clone());
        let mut lvocab = Vocab::default();
        let mut f = File::open(self.doc_path(&id, version))?;
        frag_shard.index_stream(0, &mut f, &mut lvocab)?;
        let frag = self.fragment_of(meta.clone(), &frag_shard, &lvocab.terms);
        self.apply_fragment(si, &frag);
        self.pending[si].push(frag);
        self.shards[si].compute_avgdl();
        self.shards[si].compute_norms();
        self.shards[si].add_tiles_to_centroid(tile_start);
        if self.learned.is_some() {
            self.compute_learned_keys_range(si, sec_start)?;
        }
        self.persist_shard(si)?;
        Ok(meta)
    }

    /// Mark every stored version of `id` except `keep` dead and record
    /// tombstones. Rows stay in the merged shard until compaction.
    fn tombstone_others(&mut self, si: usize, id: &str, keep: u32) {
        let sh = &mut self.shards[si];
        for i in 0..sh.docs.len() {
            if sh.docs[i].id == id && sh.docs[i].version != keep && !sh.dead[i] {
                sh.dead[i] = true;
                let v = sh.docs[i].version;
                self.pending_records.push(segment::Record::Tomb { id: id.to_string(), version: v });
            }
        }
    }

    /// Convert a one-doc fragment shard (as built by `index_stream`) into a
    /// serializable Fragment with archive-global term ids.
    fn fragment_of(&mut self, meta: DocMeta, frag: &Shard, frag_terms: &[String])
        -> segment::Fragment {
        let mut f = segment::Fragment { docs: vec![meta], ..Default::default() };
        for sec in &frag.sections {
            f.sections.push(segment::FragSection { doc: sec.doc as u32,
                start: sec.start, end: sec.end, date_min: sec.date_min,
                date_max: sec.date_max, turn: sec.turn, speaker: sec.speaker.clone(),
                header: sec.header.clone() });
        }
        for t in &frag.tiles { f.tiles.push(t.section as u32); }
        for g in &frag.segs { f.segs.push(g.section as u32); }
        f.seg_len = frag.seg_len.clone();
        f.tile_keys = frag.tile_keys.clone();
        for (lid, list) in &frag.postings {
            f.postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.case_postings {
            f.case_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.date_postings {
            f.date_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.field_postings {
            f.field_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        f
    }

    /// Merge one fragment into the in-memory shard (docs, sections, segments,
    /// postings), offsetting local ids by what the shard already holds.
    fn apply_fragment(&mut self, si: usize, f: &segment::Fragment) {
        let sh = &mut self.shards[si];
        let doc_off = sh.docs.len();
        let sec_off = sh.sections.len();
        let seg_off = sh.segs.len() as u32;
        for d in &f.docs { sh.docs.push(d.clone()); sh.dead.push(false); }
        // Learned keys are not carried in fragments (they depend on the
        // optional model). When a model is in use, keep the vector aligned
        // with sections using zeros that open/training recompute; without one
        // the vector stays empty instead of holding dead placeholders.
        let learned_active = !sh.learned_keys.is_empty();
        for s in &f.sections {
            sh.sections.push(Section { doc: s.doc as usize + doc_off, start: s.start,
                end: s.end, header: s.header.clone(), date_min: s.date_min,
                date_max: s.date_max, turn: s.turn, speaker: s.speaker.clone() });
            if learned_active { sh.learned_keys.push([0f32; learned::LDIM]); }
        }
        for t in &f.tiles { sh.tiles.push(TileMeta { section: *t as usize + sec_off }); }
        for g in &f.segs { sh.segs.push(SegMeta { section: *g as usize + sec_off }); }
        sh.seg_len.extend_from_slice(&f.seg_len);
        sh.seg_norm.extend(std::iter::repeat_n(0.0f32, f.seg_len.len()));
        sh.tile_keys.extend_from_slice(&f.tile_keys);
        for (tid, list) in &f.postings {
            sh.postings.entry(*tid).or_default().extend(list.iter().map(|&e| {
                let (sid, tf) = unpack_entry(e);
                pack_entry(sid + seg_off, tf)
            }));
        }
        for (tid, list) in &f.case_postings {
            sh.case_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&sid| sid + seg_off));
        }
        for (tid, list) in &f.date_postings {
            sh.date_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&sid| sid + seg_off));
        }
        for (tid, list) in &f.field_postings {
            sh.field_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&(sec, tf)| (sec + sec_off as u32, tf)));
        }
    }

    /// Merge one prepared doc into a shard and remember it for the next
    /// segment write.
    fn absorb_fragment(&mut self, meta: DocMeta, frag: &Shard, fterms: &[String],
                       affected: &mut Vec<(usize, usize, usize)>) {
        let si = self.shard_of(&meta.id);
        if !affected.iter().any(|(s, _, _)| *s == si) {
            affected.push((si, self.shards[si].tiles.len(), self.shards[si].sections.len()));
        }
        let sf = self.fragment_of(meta.clone(), frag, fterms);
        self.apply_fragment(si, &sf);
        self.pending[si].push(sf);
        self.pending_records.push(segment::Record::Doc(meta));
    }

    fn finalize_affected(&mut self, affected: Vec<(usize, usize, usize)>) -> Result<()> {
        for (si, tiles_before, sections_before) in affected {
            self.shards[si].compute_avgdl();
            self.shards[si].compute_norms();
            self.shards[si].add_tiles_to_centroid(tiles_before);
            if self.learned.is_some() {
                self.compute_learned_keys_range(si, sections_before)?;
            }
            self.persist_shard(si)?;
        }
        Ok(())
    }

    fn finish_preps(&mut self, preps: Vec<Prep>, mut results: Vec<Option<DocMeta>>) -> Result<Vec<DocMeta>> {
        if preps.is_empty() {
            return Ok(results.into_iter().map(|r| r.unwrap()).collect());
        }
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        let workers = par_workers(16).min(preps.len());
        let mut affected: Vec<(usize, usize, usize)> = Vec::new();
        let mut failed: Option<String> = None;
        if workers > 1 {
            let groups: Vec<Vec<usize>> = (0..workers).map(|w| {
                (0..preps.len()).filter(|i| i % workers == w).collect::<Vec<usize>>()
            }).filter(|g| !g.is_empty()).collect();
            let (tx, rx) = std::sync::mpsc::channel::<std::result::Result<(usize, DocMeta, Shard, Vec<String>), String>>();
            std::thread::scope(|scope_h| {
                for g in &groups {
                    let txc = tx.clone();
                    let preps_ref = &preps;
                    let docs_dir = self.root.join(DOCS_DIR);
                    scope_h.spawn(move || {
                        for &pi in g {
                            let built: std::result::Result<(usize, DocMeta, Shard, Vec<String>), String> = (|| {
                                let pr = &preps_ref[pi];
                                let dest = docs_dir.join(format!("{}.v{}.bin", pr.id, pr.version));
                                let (len, fp) = match &pr.src {
                                    PrepSource::Path(src) => copy_stream(src, &dest).map_err(|e| e.to_string())?,
                                    PrepSource::Bytes(data) => {
                                        std::fs::write(&dest, data).map_err(|e| e.to_string())?;
                                        (data.len() as u64, fnv_hash(data))
                                    }
                                };
                                let mut meta = DocMeta::new(pr.id.clone(), pr.version, len, fp);
                                meta.collection = sanitize_field(&pr.meta_opts.collection);
                                meta.owner = sanitize_field(&pr.meta_opts.owner);
                                meta.tags = sanitize_tags(&pr.meta_opts.tags);
                                let mut frag = Shard::default();
                                frag.docs.push(meta.clone());
                                let mut lvocab = Vocab::default();
                                let mut f = File::open(&dest).map_err(|e| e.to_string())?;
                                frag.index_stream(0, &mut f, &mut lvocab).map_err(|e| e.to_string())?;
                                Ok((pi, meta, frag, lvocab.terms))
                            })();
                            if txc.send(built).is_err() { break; }
                        }
                    });
                }
                let mut received = 0usize;
                while received < preps.len() {
                    match rx.recv() {
                        Ok(Ok((pi, meta, frag, fterms))) => {
                            received += 1;
                            self.versions.insert((meta.id.clone(), meta.version), meta.clone());
                            self.note_version(&meta.id, meta.version);
                            results[preps[pi].idx] = Some(meta.clone());
                            self.absorb_fragment(meta, &frag, &fterms, &mut affected);
                        }
                        Ok(Err(e)) => {
                            received += 1;
                            if failed.is_none() { failed = Some(e); }
                        }
                        Err(_) => break,
                    }
                }
            });
        } else {
            for pr in preps.iter() {
                let dest = self.doc_path(&pr.id, pr.version);
                let (len, fp) = match &pr.src {
                    PrepSource::Path(src) => copy_stream(src, &dest)?,
                    PrepSource::Bytes(data) => {
                        std::fs::write(&dest, data)?;
                        (data.len() as u64, fnv_hash(data))
                    }
                };
                let mut meta = DocMeta::new(pr.id.clone(), pr.version, len, fp);
                meta.collection = sanitize_field(&pr.meta_opts.collection);
                meta.owner = sanitize_field(&pr.meta_opts.owner);
                meta.tags = sanitize_tags(&pr.meta_opts.tags);
                let mut frag = Shard::default();
                frag.docs.push(meta.clone());
                let mut lvocab = Vocab::default();
                let mut f = File::open(&dest)?;
                frag.index_stream(0, &mut f, &mut lvocab)?;
                self.versions.insert((meta.id.clone(), meta.version), meta.clone());
                self.note_version(&meta.id, meta.version);
                results[pr.idx] = Some(meta.clone());
                self.absorb_fragment(meta, &frag, &lvocab.terms, &mut affected);
            }
        }
        self.finalize_affected(affected)?;
        if let Some(e) = failed { return Err(msg(e)); }
        Ok(results.into_iter().map(|r| r.expect("ingest slot filled")).collect())
    }

    /// Bulk-ingest text files. Brand-new doc ids are indexed in parallel
    /// (per-doc fragments built on worker threads, merged serially in
    /// input order); replacements, duplicate ids in the batch, or a
    /// single item fall back to the serial ingest_with path.
    pub fn ingest_many(&mut self, items: &[IngestItem]) -> Result<Vec<DocMeta>> {
        if items.len() <= 1 {
            let mut out = Vec::new();
            for it in items { out.push(self.ingest_with(&it.path, it.doc_id.as_deref(), &it.opts)?); }
            return Ok(out);
        }
        // Prep defined at module level (shared with ingest_blobs)
        let mut results: Vec<Option<DocMeta>> = vec![None; items.len()];
        // parallel fingerprint pass (dedup needs content hashes; the
        // reads are page-cache hot by the time workers re-read them)
        let fps: Vec<(u64, u64)> = {
            let workers = par_workers(16).min(items.len());
            let mut fps = vec![(0u64, 0u64); items.len()];
            if workers > 1 && items.len() > 8 {
                let groups: Vec<Vec<usize>> = (0..workers).map(|w| {
                    (0..items.len()).filter(|i| i % workers == w).collect::<Vec<usize>>()
                }).filter(|g| !g.is_empty()).collect();
                let mut failed: Option<String> = None;
                std::thread::scope(|scope_h| {
                    let mut handles = Vec::new();
                    for g in &groups {
                        let items_ref = items;
                        handles.push(scope_h.spawn(move || -> std::result::Result<Vec<(usize, u64, u64)>, String> {
                            let mut out = Vec::with_capacity(g.len());
                            for &i in g {
                                let (n, h) = fingerprint_of(&items_ref[i].path).map_err(|e| e.to_string())?;
                                out.push((i, n, h));
                            }
                            Ok(out)
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(Ok(v)) => for (i, n, hh) in v { fps[i] = (n, hh); },
                            Ok(Err(e)) => { if failed.is_none() { failed = Some(e); } }
                            Err(_) => { if failed.is_none() { failed = Some("fingerprint worker panicked".into()); } }
                        }
                    }
                });
                if let Some(e) = failed { return Err(msg(e)); }
            } else {
                for (i, it) in items.iter().enumerate() {
                    fps[i] = fingerprint_of(&it.path)?;
                }
            }
            fps
        };
        let mut preps: Vec<Prep> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut fallback_serial = false;
        for (idx, it) in items.iter().enumerate() {
            let raw = it.doc_id.clone().unwrap_or_else(|| {
                it.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "doc".into())
            });
            let id = slugify(&raw);
            let (n, h) = fps[idx];
            let dedup = self.latest_of(&id)
                .filter(|m| m.len == n && m.fingerprint == h && m.kind == KIND_TEXT
                    && m.collection == sanitize_field(&it.opts.collection)
                    && m.owner == sanitize_field(&it.opts.owner)
                    && m.tags == sanitize_tags(&it.opts.tags))
                .cloned();
            if let Some(meta) = dedup {
                results[idx] = Some(meta);
                continue;
            }
            if self.latest.contains_key(&id) {
                fallback_serial = true;
            }
            if !seen_ids.insert(id.clone()) {
                fallback_serial = true;
            }
            let version = self.next_version(&id);
            preps.push(Prep { idx, id, version, meta_opts: it.opts.clone(), src: PrepSource::Path(it.path.clone()) });
        }
        if fallback_serial {
            let mut out: Vec<DocMeta> = Vec::with_capacity(items.len());
            for it in items { out.push(self.ingest_with(&it.path, it.doc_id.as_deref(), &it.opts)?); }
            return Ok(out);
        }
        self.finish_preps(preps, results)
    }

    /// Bulk-ingest in-memory text blobs (decoded formats from the
    /// Python layer). Same parallel/dedup semantics as ingest_many.
    pub fn ingest_blobs(&mut self, mut items: Vec<IngestBlob>) -> Result<Vec<DocMeta>> {
        let mut results: Vec<Option<DocMeta>> = vec![None; items.len()];
        let mut preps: Vec<Prep> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut fallback_serial = false;
        for (idx, it) in items.iter().enumerate() {
            let id = slugify(&it.doc_id);
            let (n, h) = (it.data.len() as u64, fnv_hash(&it.data));
            let dedup = self.latest_of(&id)
                .filter(|m| m.len == n && m.fingerprint == h && m.kind == KIND_TEXT
                    && m.collection == sanitize_field(&it.opts.collection)
                    && m.owner == sanitize_field(&it.opts.owner)
                    && m.tags == sanitize_tags(&it.opts.tags))
                .cloned();
            if let Some(meta) = dedup {
                results[idx] = Some(meta);
                continue;
            }
            if self.latest.contains_key(&id) {
                fallback_serial = true;
            }
            if !seen_ids.insert(id.clone()) {
                fallback_serial = true;
            }
            let version = self.next_version(&id);
            preps.push(Prep { idx, id, version, meta_opts: it.opts.clone(), src: PrepSource::Bytes(Vec::new()) });
        }
        if fallback_serial || items.len() <= 1 {
            let mut out: Vec<DocMeta> = Vec::with_capacity(items.len());
            let tmpdir = self.root.join(".ingest_tmp");
            std::fs::create_dir_all(&tmpdir)?;
            for it in &items {
                let tmp = tmpdir.join(format!("{}.bin", slugify(&it.doc_id)));
                std::fs::write(&tmp, &it.data)?;
                let m = self.ingest_with(&tmp, Some(&it.doc_id), &it.opts)?;
                let _ = std::fs::remove_file(&tmp);
                out.push(m);
            }
            return Ok(out);
        }
        // move blob data into preps (items consumed by index)
        for (pi, pr) in preps.iter_mut().enumerate() {
            let _ = pi;
            pr.src = PrepSource::Bytes(std::mem::take(&mut items[pr.idx].data));
        }
        self.finish_preps(preps, results)
    }

    /// All sections of latest text documents, as SourceRefs sorted by
    /// (doc_id, start). The unit the Python consumer cites/fetches.
    pub fn sections(&self) -> Vec<SourceRef> {
        let mut out = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                out.push(SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() });
            }
        }
        out.sort_by(|a, b| a.doc_id.cmp(&b.doc_id).then(a.start.cmp(&b.start)));
        out
    }

    /// Generation of the stem map: (vocab epoch, vocab length). Any appended
    /// term changes the length; a vocabulary rewrite changes the epoch.
    fn stem_gen(&self) -> (u64, usize) {
        (self.vocab_epoch.load(std::sync::atomic::Ordering::Relaxed), self.vocab.len())
    }

    /// Sections with their persisted metadata (turn, speaker, date range),
    /// sorted like `sections`. The consumer reads turns from here instead of
    /// re-parsing markdown per query.
    pub fn section_meta(&self) -> Vec<SectionMeta> {
        let mut out = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                out.push(SectionMeta { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone(),
                    turn: sec.turn, speaker: sec.speaker.clone(),
                    date_min: sec.date_min, date_max: sec.date_max });
            }
        }
        out.sort_by(|a, b| a.doc_id.cmp(&b.doc_id).then(a.start.cmp(&b.start)));
        out
    }

    fn py_stem_index(&self) -> std::sync::Arc<StemIndex> {
        let gen = self.stem_gen();
        if let Ok(g) = self.py_stem_index.read() {
            if let Some((cached, m)) = g.as_ref() {
                if *cached == gen {
                    return m.clone();
                }
            }
        }
        let mut m: FastMap<String, Vec<u32>> = FastMap::default();
        for (id, term) in self.vocab.terms.iter().enumerate() {
            let mut stems_here = vec![token::py_token_stem(term)];
            if term.contains('_') {
                for part in term.split('_') {
                    if part.chars().count() >= 2 {
                        stems_here.push(token::py_token_stem(part));
                    }
                }
            }
            for s in stems_here {
                m.entry(s).or_default().push(id as u32);
            }
        }
        let arc = std::sync::Arc::new(m);
        if let Ok(mut g) = self.py_stem_index.write() {
            *g = Some((gen, arc.clone()));
        }
        arc
    }

    /// True when every stem (Python token_stem form) co-occurs in at
    /// least one section: candidate sections from the stem with the
    /// fewest sections, verified by fetching and stemming their text.
    ///
    /// Verification mirrors the Python consumer's span rule
    /// (`consumer_text.join_on_record`): text splits into `JOIN_WINDOW`
    /// chunks, each chunk is scanned for ASCII words of two or more
    /// letters, and a word matches a wanted stem under `token::stem_same`
    /// (the trailing-e rule: `leave`/`leav`). The Python rule runs over
    /// spans that include the synthetic `### file (kind)` header line, so
    /// each section is verified with its own header line prepended: a stem
    /// in the document name joins exactly as it did in the Python scan.
    pub fn join_on_record(&self, stems: &[String]) -> bool {
        self.join_spans(stems, None, None)
    }

    /// The consumer's join rule exactly: each span is the synthetic
    /// `### file (kind)` header line followed by the section bytes, split
    /// into `JOIN_WINDOW` chunks aligned to the span start, and `scope`
    /// limits documents to what the caller may cite. With `headers` supplied
    /// the verdict equals `consumer_text.join_on_record` on the same archive,
    /// so the Python span scan (and its cold 3.6 s stem build on the live
    /// archive) is unnecessary. Without headers it is the body-only rule.
    pub fn join_on_record_spans(&self, stems: &[String], headers: &HashMap<String, String>,
                                scope: Option<&HashSet<String>>) -> bool {
        self.join_spans(stems, Some(headers), scope)
    }

    fn join_spans(&self, stems: &[String], headers: Option<&HashMap<String, String>>,
                  scope: Option<&HashSet<String>>) -> bool {
        if stems.is_empty() { return true; }
        let index = self.py_stem_index();
        // Header stems per doc, when the caller supplied the header lines:
        // a stem attested only in a filename is still attested in the span.
        let hdr: FastMap<&str, HashSet<String>> = match headers {
            None => FastMap::default(),
            Some(h) => {
                let mut m: FastMap<&str, HashSet<String>> = FastMap::default();
                for sh in &self.shards {
                    for d in &sh.docs {
                        if let Some(sc) = scope {
                            if !sc.contains(&d.id) { continue; }
                        }
                        let line = h.get(&d.id).map(|s| s.as_str()).unwrap_or("");
                        let mut hs = HashSet::new();
                        scan_words(line.as_bytes(), |w| { hs.insert(w); });
                        m.insert(d.id.as_str(), hs);
                    }
                }
                m
            }
        };
        // Sections grouped by document, built once: a header match makes every
        // section of that document a candidate, and walking all sections per
        // matching document would make the join O(docs x sections).
        let sec_by_doc: Vec<Vec<Vec<u32>>> = self.shards.iter()
            .map(|sh| {
                let mut by: Vec<Vec<u32>> = vec![Vec::new(); sh.docs.len()];
                for (seci, sec) in sh.sections.iter().enumerate() {
                    if !sh.live(sec.doc) { continue; }
                    by[sec.doc].push(seci as u32);
                }
                by
            })
            .collect();
        // One section set per subject stem, packed (shard << 32 | section).
        // Intersecting them - rather than verifying only the smallest stem's
        // list - is exact and can only shrink the work: a section holding every
        // stem (fuzzily) must appear in every stem's set, because a fuzzy match
        // is by construction one of `stem_variants`.
        let mut sets: Vec<HashSet<u64>> = Vec::with_capacity(stems.len());
        for stem in stems {
            let mut secs: HashSet<u64> = HashSet::new();
            // the trailing-e rule means the section may hold `s + "e"` (or `s`
            // without its e) instead of `s`, so every variant contributes
            // candidates - otherwise a subject written "leaves" is invisible
            // to a question that says "leave" and the join falls back to Python.
            for variant in token::stem_variants(stem) {
                if let Some(tids) = index.get(&variant) {
                    for (si, sh) in self.shards.iter().enumerate() {
                        for tid in tids {
                            if let Some(post) = sh.postings.get(tid) {
                                for &ent in post {
                                    let sec = sh.segs[(ent & SID_MASK) as usize].section;
                                    secs.insert(((si as u64) << 32) | sec as u64);
                                }
                            }
                        }
                    }
                }
                // A stem attested only in the synthetic `### file (kind)`
                // header line has no posting: the header is not indexed.
                // Python's span scan sees it, so every section of a document
                // whose header joins the wanted stem is a candidate too.
                for (si, sh) in self.shards.iter().enumerate() {
                    for (sidx, sec) in sh.sections.iter().enumerate() {
                        let d = &sh.docs[sec.doc];
                        if d.kind != KIND_TEXT { continue; }
                        let header = format!("### {} (text)", d.id);
                        if window_joins(header.as_bytes(), &[stem.as_str()]) {
                            secs.insert(((si as u64) << 32) | sidx as u64);
                        }
                    }
                }
            }
            // Header-only attestation: every section of a doc whose header
            // carries this stem is a candidate (the header is part of the span).
            if headers.is_some() {
                for (si, sh) in self.shards.iter().enumerate() {
                    for (di, d) in sh.docs.iter().enumerate() {
                        if let Some(sc) = scope {
                            if !sc.contains(&d.id) { continue; }
                        }
                        let hit = hdr.get(d.id.as_str())
                            .map(|hs| hs.iter().any(|t| token::stem_same(stem, t)))
                            .unwrap_or(false);
                        if !hit { continue; }
                        for &seci in &sec_by_doc[si][di] {
                            secs.insert(((si as u64) << 32) | seci as u64);
                        }
                    }
                }
            }
            if secs.is_empty() { return false; }
            sets.push(secs);
        }
        sets.sort_by_key(|s| s.len());
        let mut cand = sets.swap_remove(0);
        for s in &sets {
            cand.retain(|x| s.contains(x));
            if cand.is_empty() { return false; }
        }
        let want: Vec<&str> = stems.iter().map(|s| s.as_str()).collect();
        for packed in cand {
            let si = (packed >> 32) as usize;
            let sec_idx = (packed & 0xFFFF_FFFF) as usize;
            let sh = &self.shards[si];
            let sec = &sh.sections[sec_idx];
            let d = &sh.docs[sec.doc];
            if !sh.live(sec.doc) { continue; }
            if let Some(sc) = scope {
                if !sc.contains(&d.id) { continue; }
            }
            let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                start: sec.start, end: sec.end, section: sec.header.clone() };
            let Ok(bytes) = self.fetch(&r) else { continue; };
            let text = match headers {
                Some(h) => format!("{}{}", h.get(&d.id).map(|s| s.as_str()).unwrap_or(""),
                                   String::from_utf8_lossy(&bytes)),
                None => format!("### {} (text)\n{}", d.id,
                                String::from_utf8_lossy(&bytes)),
            };
            if windowed_join(&text, &want) {
                return true;
            }
        }
        false
    }

    /// General cross-document join: every wanted stem must be attested, and
    /// the attesting spans must form one connected chain through selective
    /// bridge stems. Unlike `join_on_record`, the stems need not share one
    /// span: "who owns the launch window for X" joins the owner brief
    /// (owner, X) with the project page (launch, window, X) through X.
    pub fn join_multi(&self, stems: &[String]) -> MultiJoin {
        self.join_multi_spans(stems, None, None)
    }

    /// `join_multi` with the consumer's synthetic header lines and doc scope,
    /// so the span text is exactly what the Python span scan would see.
    pub fn join_multi_spans(&self, stems: &[String], headers: Option<&HashMap<String, String>>,
                            scope: Option<&HashSet<String>>) -> MultiJoin {
        let mut want: Vec<String> = stems.to_vec();
        want.sort();
        want.dedup();
        if want.is_empty() {
            return MultiJoin::verdict(true, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0);
        }
        let index = self.py_stem_index();
        let mut per_stem: Vec<HashSet<u64>> = Vec::with_capacity(want.len());
        for stem in &want {
            let mut secs = self.stem_candidates(stem, &index, scope);
            // A stem attested only in the synthetic `### file (kind)` header
            // has no posting; the header is part of the span, so every
            // section of that document is a candidate (same rule as the
            // single-span join).
            for (si, sh) in self.shards.iter().enumerate() {
                for (sidx, sec) in sh.sections.iter().enumerate() {
                    let d = &sh.docs[sec.doc];
                    if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                    if let Some(sc) = scope {
                        if !sc.contains(&d.id) { continue; }
                    }
                    let header = match headers {
                        Some(h) => h.get(&d.id).map(|s| s.as_str()).unwrap_or(""),
                        None => "",
                    };
                    let line = if header.is_empty() {
                        format!("### {} (text)", d.id)
                    } else { header.to_string() };
                    if window_joins(line.as_bytes(), &[stem.as_str()]) {
                        secs.insert(((si as u64) << 32) | sidx as u64);
                    }
                }
            }
            per_stem.push(secs);
        }
        let mut counts: HashMap<u64, usize> = HashMap::new();
        let mut missing: Vec<String> = Vec::new();
        for (i, secs) in per_stem.iter().enumerate() {
            if secs.is_empty() { missing.push(want[i].clone()); }
            for &p in secs { *counts.entry(p).or_insert(0) += 1; }
        }
        if !missing.is_empty() {
            return MultiJoin::verdict(false, Vec::new(), missing, Vec::new(),
                                      Vec::new(), 0);
        }
        // Verify the sections carrying the most wanted stems first; a common
        // stem can put thousands of sections in every set.
        let mut ranked: Vec<(usize, u64)> =
            counts.into_iter().map(|(p, c)| (c, p)).collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked.truncate(MULTI_JOIN_MAX_SECTIONS);
        let want_ref: Vec<&str> = want.iter().map(|s| s.as_str()).collect();
        let mut spans: Vec<MultiJoinSpan> = Vec::new();
        let mut scanned_bytes = 0u64;
        for (_, packed) in ranked {
            if scanned_bytes >= MULTI_JOIN_SCAN_BYTES { break; }
            let si = (packed >> 32) as usize;
            let sec_idx = (packed & 0xFFFF_FFFF) as usize;
            let sh = &self.shards[si];
            let sec = &sh.sections[sec_idx];
            let d = &sh.docs[sec.doc];
            if let Some(sc) = scope {
                if !sc.contains(&d.id) { continue; }
            }
            let end = sec.end.min(sec.start + MULTI_JOIN_SECTION_BYTES);
            scanned_bytes += end.saturating_sub(sec.start);
            let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                start: sec.start, end, section: sec.header.clone() };
            let Ok(bytes) = self.fetch(&r) else { continue; };
            let body = String::from_utf8_lossy(&bytes);
            let text = match headers {
                Some(h) => format!("{}{}", h.get(&d.id).map(|s| s.as_str()).unwrap_or(""), body),
                None => format!("### {} (text)\n{}", d.id, body),
            };
            let (covered, keys) = scan_span(&text, &want_ref);
            if !covered.iter().any(|c| *c) { continue; }
            let mut attested = Vec::new();
            for (i, c) in covered.iter().enumerate() {
                if *c { attested.push(want[i].clone()); }
            }
            spans.push(MultiJoinSpan { source: r, stems: attested,
                                       bridges: keys.into_iter().collect() });
        }
        // Keep only bridge stems that are selective across the verified
        // spans: a word every span carries connects everything.
        let mut df: HashMap<String, usize> = HashMap::new();
        for sp in &spans {
            for k in &sp.bridges { *df.entry(k.clone()).or_insert(0) += 1; }
        }
        for sp in &mut spans {
            sp.bridges.retain(|k| {
                let n = df.get(k).copied().unwrap_or(0);
                (2..=MULTI_JOIN_MAX_BRIDGE_DF).contains(&n) && !is_bridge_stop(k)
            });
            sp.bridges.sort();
            sp.bridges.dedup();
        }
        // Stem graph: an edge says two wanted stems are related because one
        // span attests each and both spans share a selective bridge. The edge
        // remembers its span pair, so the evidence is the chain itself.
        let pos: HashMap<&str, usize> =
            want.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut by_bridge: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut adj: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); want.len()];
        // Two wanted stems attested by the SAME span are related without a
        // bridge; record that edge too, or a span carrying both would only be
        // reachable through an unrelated section pair.
        for (i, sp) in spans.iter().enumerate() {
            for (x, s) in sp.stems.iter().enumerate() {
                let Some(&si) = pos.get(s.as_str()) else { continue };
                for t in &sp.stems[x + 1..] {
                    let Some(&tj) = pos.get(t.as_str()) else { continue };
                    if adj[si].len() < 64 { adj[si].push((tj, i, i)); }
                    if adj[tj].len() < 64 { adj[tj].push((si, i, i)); }
                }
            }
        }
        for (i, sp) in spans.iter().enumerate() {
            for b in &sp.bridges { by_bridge.entry(b.as_str()).or_default().push(i); }
        }
        for holders in by_bridge.values() {
            // A bridge attested by hundreds of spans is not a link; the
            // document-frequency filter already bounds this, and the pair
            // walk is capped again so the graph stays small.
            let holders = &holders[..holders.len().min(8)];
            for (x, &i) in holders.iter().enumerate() {
                for &j in &holders[x + 1..] {
                    for s in &spans[i].stems {
                        let Some(&si) = pos.get(s.as_str()) else { continue };
                        for t in &spans[j].stems {
                            let Some(&tj) = pos.get(t.as_str()) else { continue };
                            if si == tj { continue; }
                            if adj[si].len() < 64 { adj[si].push((tj, i, j)); }
                            if adj[tj].len() < 64 { adj[tj].push((si, j, i)); }
                        }
                    }
                }
            }
        }
        // Components of the stem graph: wanted stems no bridge chain relates
        // are reported as separate groups, never silently joined.
        let mut seen = vec![false; want.len()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for s in 0..want.len() {
            if seen[s] { continue; }
            seen[s] = true;
            let mut stack = vec![s];
            let mut comp = Vec::new();
            while let Some(x) = stack.pop() {
                comp.push(x);
                for &(t, _, _) in &adj[x] {
                    if !seen[t] { seen[t] = true; stack.push(t); }
                }
            }
            comp.sort_unstable();
            comps.push(comp);
        }
        if comps.len() > 1 {
            let mut disconnected: Vec<String> = comps.iter()
                .map(|c| c.iter().map(|&i| want[i].clone())
                     .collect::<Vec<_>>().join("+"))
                .collect();
            disconnected.sort();
            return MultiJoin::verdict(false, Vec::new(), Vec::new(),
                                      disconnected, Vec::new(), spans.len());
        }
        // Spanning tree over the stem graph from the first stem, keeping the
        // span pair of every tree edge: that is the shortest citation chain.
        let mut seen = vec![false; want.len()];
        seen[0] = true;
        let mut stack = vec![0usize];
        let mut chosen: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        while let Some(x) = stack.pop() {
            for &(t, a, b) in &adj[x] {
                if seen[t] { continue; }
                seen[t] = true;
                chosen.insert(a);
                chosen.insert(b);
                stack.push(t);
            }
        }
        if chosen.is_empty() {
            if let Some(i) = spans.iter().position(|sp| !sp.stems.is_empty()) {
                chosen.insert(i);
            }
        }
        // Prune spans the other chosen ones already cover AND still connect:
        // a span that is the only holder of a stem's bridge is load-bearing
        // even when another span repeats its words.
        let mut chosen: Vec<usize> = chosen.into_iter().collect();
        let mut pruned = true;
        while pruned {
            pruned = false;
            for idx in 0..chosen.len() {
                let rest: Vec<usize> = chosen.iter().copied()
                    .filter(|&x| x != chosen[idx]).collect();
                if want.iter().all(|w| rest.iter().any(|&i| spans[i].stems.contains(w)))
                    && spans_connected(&spans, &rest) {
                    chosen.remove(idx);
                    pruned = true;
                    break;
                }
            }
        }
        if chosen.len() > MULTI_JOIN_MAX_SPANS {
            return MultiJoin::verdict(false, Vec::new(), Vec::new(),
                vec![format!("join chain needs {} spans", chosen.len())],
                Vec::new(), spans.len());
        }
        let ev: Vec<MultiJoinSpan> = chosen.iter().map(|&i| spans[i].clone()).collect();
        let mut by_sec: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
        for sp in &ev {
            if !sp.source.section.is_empty() {
                by_sec.entry((sp.source.doc_id.clone(), sp.source.section.clone()))
                    .or_default().push(sp.source.version);
            }
        }
        let mut conflicts = Vec::new();
        for ((doc, sec), mut versions) in by_sec {
            versions.sort_unstable();
            versions.dedup();
            for i in 0..versions.len() {
                for j in i + 1..versions.len() {
                    conflicts.push(format!("{}#{} versions {} vs {}",
                                           doc, sec, versions[i], versions[j]));
                }
            }
        }
        MultiJoin::verdict(true, ev, Vec::new(), Vec::new(), conflicts, spans.len())
    }

    /// Candidate sections for one stem: every section holding a term whose
    /// Python stem is the stem or a trailing-e variant of it.
    fn stem_candidates(&self, stem: &str, index: &StemIndex,
                       scope: Option<&HashSet<String>>) -> HashSet<u64> {
        let mut secs: HashSet<u64> = HashSet::new();
        for variant in token::stem_variants(stem) {
            if let Some(tids) = index.get(&variant) {
                for (si, sh) in self.shards.iter().enumerate() {
                    for tid in tids {
                        if let Some(post) = sh.postings.get(tid) {
                            for &ent in post {
                                let sec = sh.segs[(ent & SID_MASK) as usize].section;
                                if !sh.live(sh.sections[sec].doc) { continue; }
                                // Scope selects evidence before it is verified:
                                // a doc the caller may not cite is not a
                                // candidate, however well it matches.
                                if let Some(sc) = scope {
                                    if !sc.contains(&sh.docs[sh.sections[sec].doc].id) { continue; }
                                }
                                secs.insert(((si as u64) << 32) | sec as u64);
                            }
                        }
                    }
                }
            }
        }
        secs
    }

    /// Count sections whose words cover every wanted stem, under the Python
    /// consumer's count rule (`consumer_answer._answer_count`): ASCII letter
    /// runs of two or more, lowercased and Python-stemmed (`py_stem5`), over
    /// the span text. A span is the consumer's synthetic header line
    /// (`### file (kind)`) followed by the section bytes, so `headers` maps
    /// doc id to exactly that line; an absent header is the empty string.
    /// Matching is EXACT stem equality (the Python count uses a set), not the
    /// join's trailing-e rule. `scope` limits documents like the consumer's
    /// doc-id scope; empty means every document.
    pub fn count_spans(&self, stems: &[String], headers: &HashMap<String, String>,
                       scope: Option<&HashSet<String>>) -> usize {
        let mut want: Vec<&str> = stems.iter().map(|s| s.as_str()).collect();
        want.sort_unstable();
        want.dedup();
        if want.is_empty() { return 0; }
        let mut n = 0usize;
        for sh in &self.shards {
            // One open handle per document: a count reads every section, and
            // reopening the same file per section dominated the scan.
            let mut cur: Option<(usize, File)> = None;
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                if let Some(scope) = scope {
                    if !scope.contains(&d.id) { continue; }
                }
                let mut found = vec![false; want.len()];
                if let Some(h) = headers.get(&d.id) {
                    scan_stem_cover(h.as_bytes(), &want, &mut found);
                }
                if !found.iter().all(|f| *f) {
                    if cur.as_ref().map(|(i, _)| *i) != Some(sec.doc) {
                        cur = File::open(self.doc_path(&d.id, d.version)).ok().map(|f| (sec.doc, f));
                    }
                    let mut buf = vec![0u8; (sec.end - sec.start) as usize];
                    let read = cur.as_mut().and_then(|(_, f)| {
                        f.seek(SeekFrom::Start(sec.start)).ok()?;
                        f.read_exact(&mut buf).ok()
                    });
                    if read.is_some() {
                        scan_stem_cover(&buf, &want, &mut found);
                    }
                }
                if found.iter().all(|f| *f) { n += 1; }
            }
        }
        n
    }

    pub fn ingest_sheet(&mut self, src: &Path, doc_id: Option<&str>, opts: &IngestOptions) -> Result<DocMeta> {
        let raw_id = doc_id.map(|d| d.to_string()).unwrap_or_else(|| {
            src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "sheet".into())
        });
        let id = slugify(&raw_id);
        const MAX_SHEET_BYTES: u64 = 256 * 1024 * 1024;
        let md = std::fs::metadata(src)?;
        if md.len() > MAX_SHEET_BYTES { return Err(msg(format!("sheet file {} exceeds {} bytes", src.display(), MAX_SHEET_BYTES))); }
        let bytes = std::fs::read(src)?;
        {
            let h = fnv_hash(&bytes);
            if let Some(latest) = self.latest_of(&id) {
                if latest.len == bytes.len() as u64 && latest.fingerprint == h && latest.kind == KIND_SHEET {
                    return Ok(latest.clone());
                }
            }
        }
        let version = self.next_version(&id);
        let mut wb = sheet::parse_workbook_bytes(&bytes, &id, version,
            src.to_string_lossy().as_ref())?;
        wb.id = id.clone();
        wb.version = version;
        // store original bytes as a document version (kind=sheet)
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        let dest = self.doc_path(&id, version);
        std::fs::write(&dest, &bytes)?;
        let fp = fnv_hash(&bytes);
        let mut meta = DocMeta::new(id.clone(), version, bytes.len() as u64, fp);
        meta.kind = KIND_SHEET;
        meta.collection = sanitize_field(&opts.collection);
        meta.owner = sanitize_field(&opts.owner);
        meta.tags = sanitize_tags(&opts.tags);
        self.versions.insert((id.clone(), version), meta.clone());
        self.note_version(&id, version);
        self.pending_records.push(segment::Record::Doc(meta.clone()));
        // persist parsed workbook
        std::fs::create_dir_all(self.root.join(SHEETS_DIR))?;
        let spath = self.root.join(SHEETS_DIR).join(format!("{id}.v{version}.sheet"));
        sheet::save_workbook(&wb, &spath).map_err(msg)?;
        self.sheets.retain(|w| !(w.id == id));
        self.sheets.push(wb);
        let si = self.shard_of(&id);
        self.tombstone_others(si, &id, version);
        // A sheet has no text sections; its fragment is the doc row, so the
        // shard's doc table stays in step with the manifest without a rebuild.
        let frag = segment::Fragment { docs: vec![meta.clone()], ..Default::default() };
        self.apply_fragment(si, &frag);
        self.pending[si].push(frag);
        self.persist_shard(si)?;
        Ok(meta)
    }

    /// Delete all versions of a doc: manifest + shard updated, sheets removed.
    /// Original files remain orphaned on disk but unfetchable (versions gone).
    pub fn delete(&mut self, doc_id: &str) -> Result<usize> {
        let id = if self.versions.keys().any(|(i, _)| i == doc_id) { doc_id.to_string() } else { slugify(doc_id) };
        let removed_versions: Vec<u32> = self.versions.keys()
            .filter(|(i, _)| *i == id).map(|(_, v)| *v).collect();
        if removed_versions.is_empty() {
            return Err(msg(format!("no such document: {doc_id}")));
        }
        self.versions.retain(|(i, _), _| *i != id);
        self.latest.remove(&id);
        // Tombstone rather than rebuild: the rows are skipped by every query
        // and a compaction drops them once enough have accumulated.
        for v in &removed_versions {
            self.pending_records.push(segment::Record::Del { id: id.clone(), version: *v });
            self.pending_records.push(segment::Record::Tomb { id: id.clone(), version: *v });
            self.tombstones.insert((id.clone(), *v));
        }
        self.sheets.retain(|w| w.id != id);
        if let Ok(rd) = std::fs::read_dir(self.root.join(SHEETS_DIR)) {
            for e in rd.flatten() {
                let p = e.path();
                if p.file_name().map(|n| n.to_string_lossy().starts_with(&format!("{id}."))).unwrap_or(false) {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
        let si = self.shard_of(&id);
        for i in 0..self.shards[si].docs.len() {
            if self.shards[si].docs[i].id == id { self.shards[si].dead[i] = true; }
        }
        self.persist_shard(si)?;
        Ok(removed_versions.len())
    }

    fn check_ref(&self, r: &SourceRef) -> Result<&DocMeta> {
        let meta = self.versions.get(&(r.doc_id.clone(), r.version))
            .ok_or_else(|| msg(format!("no such version: {}@v{}", r.doc_id, r.version)))?;
        if r.end > meta.len || r.start > r.end {
            return Err(msg(format!("range {}..{} outside {}@v{} ({} bytes)",
                r.start, r.end, r.doc_id, r.version, meta.len)));
        }
        Ok(meta)
    }

    pub fn fetch(&self, r: &SourceRef) -> Result<Vec<u8>> {
        self.check_ref(r)?;
        let mut f = File::open(self.doc_path(&r.doc_id, r.version))?;
        f.seek(SeekFrom::Start(r.start))?;
        let mut out = vec![0u8; (r.end - r.start) as usize];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    /// Fetch many ranges in one pass: each (doc, version) file is opened
    /// once and its handle is reused for every range from that document.
    /// Results keep the input order; each range is validated like `fetch`.
    pub fn fetch_many(&self, refs: &[SourceRef]) -> Result<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(refs.len());
        let mut open: FastMap<(&str, u32), File> = FastMap::default();
        for r in refs {
            self.check_ref(r)?;
            let f = match open.entry((r.doc_id.as_str(), r.version)) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(File::open(self.doc_path(&r.doc_id, r.version))?)
                }
            };
            f.seek(SeekFrom::Start(r.start))?;
            let mut buf = vec![0u8; (r.end - r.start) as usize];
            f.read_exact(&mut buf)?;
            out.push(buf);
        }
        Ok(out)
    }

    /// Verify a ref: version exists, range in bounds, file fingerprint
    /// matches the manifest, and (for the latest version) the range
    /// corresponds to an indexed section.
    pub fn verify_ref(&self, r: &SourceRef) -> Result<DocMeta> {
        let meta = self.versions.get(&(r.doc_id.clone(), r.version))
            .ok_or_else(|| msg(format!("no such version: {}@v{}", r.doc_id, r.version)))?.clone();
        if r.end > meta.len || r.start > r.end {
            return Err(msg(format!("range {}..{} outside {}@v{}", r.start, r.end, r.doc_id, r.version)));
        }
        let mut f = File::open(self.doc_path(&r.doc_id, r.version))?;
        let mut fp = fnv_init();
        let mut buf = vec![0u8; 65536];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 { break; }
            fnv_update(&mut fp, &buf[..n]);
        }
        if fp != meta.fingerprint {
            return Err(msg(format!("fingerprint mismatch for {}@v{}", r.doc_id, r.version)));
        }
        let is_latest = self.latest_docs().iter().any(|d| d.id == r.doc_id && d.version == r.version);
        if is_latest && meta.kind == KIND_TEXT {
            let si = self.shard_of(&r.doc_id);
            let sh = &self.shards[si];
            let ok = sh.sections.iter().any(|s| {
                let d = &sh.docs[s.doc];
                d.id == r.doc_id && s.start == r.start && s.end == r.end
            });
            if !ok {
                return Err(msg(format!("range {}..{} is not an indexed section of {}@v{}", r.start, r.end, r.doc_id, r.version)));
            }
        }
        Ok(meta)
    }

    pub fn load_sheet(&self, doc_id: &str) -> Option<&sheet::Workbook> {
        let id = slugify(doc_id);
        self.sheets.iter().filter(|w| w.id == id || w.id == doc_id)
            .max_by_key(|w| w.version)
    }

    pub fn find_tables(&self, query: &str, k: usize) -> Vec<TableHit> {
        let qtoks: HashSet<String> = tokenize(query).into_iter().collect();
        if qtoks.is_empty() || k == 0 { return Vec::new(); }
        let mut latest: HashMap<String, &sheet::Workbook> = HashMap::new();
        for w in &self.sheets {
            let e = latest.entry(w.id.clone()).or_insert(w);
            if w.version > e.version { *e = w; }
        }
        let mut out: Vec<TableHit> = Vec::new();
        for wb in latest.values() {
            for sh in &wb.sheets {
                let table = sheet::infer_table(sh, &sh.name);
                let mut bag: HashSet<String> = HashSet::new();
                for t in tokenize(&sh.name) { bag.insert(t); }
                for c in &table.columns { for t in tokenize(&c.name) { bag.insert(t); } }
                for (n, r) in &wb.named_ranges {
                    if r.contains(&sh.name) { for t in tokenize(n) { bag.insert(t); } }
                }
                for cell in sh.cells.values() {
                    for t in tokenize(&cell.value.to_display()) { bag.insert(t); }
                }
                let hits = qtoks.iter().filter(|t| bag.contains(*t)).count();
                if hits > 0 {
                    out.push(TableHit { doc_id: wb.id.clone(), version: wb.version,
                        sheet_name: sh.name.clone(), table_name: table.name.clone(),
                        range: table.range(), score: hits as f64 });
                }
            }
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)).then(a.sheet_name.cmp(&b.sheet_name)));
        out.truncate(k);
        out
    }

    fn expand_query(&self, query: &str) -> Vec<String> {
        expand_terms(&tokenize(query))
    }

    fn router_select(&self, query: &str, max_shards: usize) -> Vec<usize> {
        if max_shards >= self.nshards { return (0..self.nshards).collect(); }
        let sparse = sparse_query(query.as_bytes());
        let expanded: Vec<u32> = self.expand_query(query).iter()
            .filter_map(|s| self.vocab.get(s)).collect();
        let (_, case_toks) = token::tokenize_both(query);
        let case_resolved: Vec<(u32, bool)> = case_toks.iter()
            .filter_map(|s| self.vocab.get(s).map(|id| (id, token_has_upper(s)))).collect();
        let dates: Vec<u32> = if query.bytes().any(|b| b.is_ascii_digit()) {
            extract_dates(query).iter().filter_map(|d| self.vocab.get(d)).collect()
        } else { Vec::new() };
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for (si, sh) in self.shards.iter().enumerate() {
            let cos = sh.centroid_cos(&sparse);
            let mut s = cos as f64 * 2.0;
            if expanded.iter().any(|t| sh.postings.contains_key(t)) { s += 1.0; }
            if case_resolved.iter().any(|(tid, up)| {
                if *up { sh.case_postings.contains_key(tid) }
                else { sh.postings.contains_key(tid) }
            }) { s += 0.5; }
            if expanded.iter().any(|t| sh.field_postings.contains_key(t)) { s += 0.5; }
            if dates.iter().any(|t| sh.date_postings.contains_key(t)) { s += 0.5; }
            if self.learned.is_some() { s += 0.0; }
            scored.push((si, s));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(max_shards.max(1));
        scored.into_iter().map(|(si, _)| si).collect()
    }

    fn lex_stats(&self, shard_ids: &[usize], terms: &[u32]) -> LexStats {
        // Tombstoned rows still count toward the length prior until a
        // compaction drops them: they are a small fraction by policy and
        // walking every section per query cost more than the idf shift.
        let n: f64 = shard_ids.iter().map(|&si| self.shards[si].sections.len() as f64).sum();
        let body_total: u64 = shard_ids.iter()
            .map(|&si| self.shards[si].sec_len.iter().map(|&l| l as u64).sum::<u64>()).sum();
        let head_total: u64 = shard_ids.iter()
            .map(|&si| self.shards[si].sec_hlen.iter().map(|&l| l as u64).sum::<u64>()).sum();
        let mut df: FastMap<u32, usize> = FastMap::default();
        for &t in terms {
            let mut total = 0usize;
            for &si in shard_ids {
                let sh = &self.shards[si];
                if let Some(post) = sh.postings.get(&t) {
                    let mut last = u32::MAX;
                    for &ent in post.iter() {
                        let sec = sh.segs[(ent & SID_MASK) as usize].section as u32;
                        if !sh.live(sh.sections[sec as usize].doc) { continue; }
                        if sec != last { total += 1; last = sec; }
                    }
                }
            }
            df.insert(t, total);
        }
        LexStats {
            n,
            avg_body: if n > 0.0 { (body_total as f64 / n).max(1.0) as f32 } else { 1.0 },
            avg_head: if n > 0.0 { (head_total as f64 / n).max(1.0) as f32 } else { 1.0 },
            df,
        }
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<Hit> {
        self.search_scoped(query, k, &QueryScope::default(), self.nshards)
    }
    pub fn search_query(&self, q: &Query, k: usize) -> Vec<Hit> {
        self.search_scoped(&q.text, k, &q.scope, self.nshards)
    }
    pub fn search_routed(&self, query: &str, k: usize, max_shards: usize) -> Vec<Hit> {
        self.search_scoped(query, k, &QueryScope::default(), max_shards)
    }

    #[allow(clippy::too_many_arguments)]
    fn shard_search(&self, si: usize, expanded: &[u32], expanded_alt: Option<&[u32]>, case_resolved: &[(u32, bool)],
                    dates: &[u32], sparse: &[(usize, u32)],
                    learned_q: &Option<[f32; learned::LDIM]>,
                    mask: Option<&ScopeMask>) -> ShardSearchOut {
        let sh = &self.shards[si];
        let mut out = ShardSearchOut { si, adds: Vec::new(), trigram: Vec::new(),
            lexical_any: false, learned_any: false };
        if sh.tiles.is_empty() && sh.segs.is_empty() && sh.sections.is_empty() { return out; }
        // Calibrated on the disjoint 101-question set: 1000 ties 10000
        // exactly and 100 loses ~0.02 R@5, so 1000 is the saturation knee
        // without the prototype's extreme weight.
        const W_SECTION: f64 = 1000.0;
        macro_rules! matches {
            ($sec:expr) => {
                sh.live(sh.sections[$sec].doc)
                    && mask.map(|m| m.section(si, sh.sections[$sec].doc, &sh.sections[$sec]))
                        .unwrap_or(true)
            };
        }
        macro_rules! add {
            ($sec:expr, $rank:expr, $bit:expr) => {{
                out.adds.push((((si as u64) << 32) | ($sec as u64),
                                1.0 / (60.0 + $rank as f64), $bit));
            }};
        }
        let mut scr = RankScratch::new();
        // BM25: section-level field-weighted score, then max over each
        // document's sections (one RRF entry per document, not one per
        // matching section, so a doc cannot accumulate fusion mass by having
        // many mediocre sections).
        // Shard-local statistics keep the lexical channel consistent with
        // every other channel's shard-local idf; the section score itself is
        // what changed, not the archive's sharding model.
        let lex = self.lex_stats(&[si], expanded);
        let bm = section_bm25_rank(sh, expanded, 10000, &lex, &self.vocab, &mut scr);
        // Per-query expansion fallback: rank the same sections with the
        // unpruned surface+stem expansion and fuse both document rankings
        // with reciprocal rank fusion, so a query that only one expansion
        // mode retrieves still reaches the section channel.
        let bm_alt = expanded_alt.map(|alt| {
            let lex_alt = self.lex_stats(&[si], alt);
            section_bm25_rank(sh, alt, 10000, &lex_alt, &self.vocab, &mut scr)
        }).unwrap_or_default();
        if !bm.is_empty() || !bm_alt.is_empty() {
            if bm_alt.is_empty() {
                let mut seen_doc = vec![false; sh.docs.len()];
                let mut doc_rank = 0usize;
                for sec in bm {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if seen_doc.get(doc).copied().unwrap_or(true) { continue; }
                    seen_doc[doc] = true;
                    out.lexical_any = true;
                    // The section-level lexical channel is the primary signal:
                    // weight it above the auxiliary channels inside the same RRF
                    // fusion instead of replacing the fusion.
                    out.adds.push((((si as u64) << 32) | (sec as u64),
                        W_SECTION / (60.0 + doc_rank as f64), 1u8));
                    doc_rank += 1;
                }
            } else {
                let ndoc = sh.docs.len();
                let mut rank3 = vec![usize::MAX; ndoc];
                let mut rank0 = vec![usize::MAX; ndoc];
                let mut sec_of = vec![0usize; ndoc];
                let mut r = 0usize;
                for &sec in &bm {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc || rank3[doc] != usize::MAX { continue; }
                    rank3[doc] = r; sec_of[doc] = sec; r += 1;
                }
                let mut r = 0usize;
                for &sec in &bm_alt {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc || rank0[doc] != usize::MAX { continue; }
                    rank0[doc] = r;
                    if rank3[doc] == usize::MAX { sec_of[doc] = sec; }
                    r += 1;
                }
                let w0 = fuse_weight0();
                // Calibrated on the disjoint 101-question set: the two modes
                // agree on at most one top-5 document only when the query is
                // genuinely ambiguous between them; there fusion never lost
                // R@5 and gained MRR on both halves. When they agree more,
                // the pruned stem-only ranking is kept untouched.
                let ov5 = (0..ndoc)
                    .filter(|&d| rank3[d] < 5 && rank0[d] < 5).count();
                if ov5 > 1 && std::env::var("ORG_FUSE_GATE").map(|v| v == "1").unwrap_or(false) {
                    let mut keep: Vec<(usize, usize)> = (0..ndoc)
                        .filter(|&d| rank3[d] != usize::MAX)
                        .map(|d| (rank3[d], d)).collect();
                    keep.sort_unstable();
                    for (doc_rank, (_, doc)) in keep.into_iter().enumerate() {
                        out.lexical_any = true;
                        out.adds.push((((si as u64) << 32) | (sec_of[doc] as u64),
                            W_SECTION / (60.0 + doc_rank as f64), 1u8));
                    }
                } else {
                    let mut fused: Vec<(usize, f64)> = (0..ndoc)
                        .filter(|&d| rank3[d] != usize::MAX || rank0[d] != usize::MAX)
                        .map(|d| {
                            let mut s = 0.0;
                            if rank3[d] != usize::MAX { s += 1.0 / (60.0 + rank3[d] as f64); }
                            if rank0[d] != usize::MAX { s += w0 / (60.0 + rank0[d] as f64); }
                            (d, s)
                        })
                        .collect();
                    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    for (doc_rank, (doc, _)) in fused.iter().enumerate() {
                        out.lexical_any = true;
                        out.adds.push((((si as u64) << 32) | (sec_of[*doc] as u64),
                            W_SECTION / (60.0 + doc_rank as f64), 1u8));
                    }
                }
            }
        }
        // trigram (pending; abstention gate applied by caller)
        let th = trigram_rank_scores(sh, sparse, 20);
        for (rank, (tid, dot)) in th.iter().enumerate() {
            let sec = sh.tiles[*tid as usize].section;
            if matches!(sec) { out.trigram.push((((si as u64) << 32) | sec as u64, rank, *dot)); }
        }
        // exact
        if !case_resolved.is_empty() {
            let ex = exact_rank(sh, case_resolved, 20, &mut scr);
            for (rank, sid) in ex.iter().enumerate() {
                let sec = sh.segs[*sid as usize].section;
                if matches!(sec) { out.lexical_any = true; add!(sec, rank, 4u8); }
            }
        }
        // field
        let fr = field_rank(sh, expanded, 20, &mut scr);
        for (rank, sec) in fr.iter().enumerate() {
            if matches!(*sec as usize) { out.lexical_any = true; add!(*sec as usize, rank, 8u8); }
        }
        // dates
        if !dates.is_empty() {
            let dr = date_rank(sh, dates, 20, &mut scr);
            for (rank, sid) in dr.iter().enumerate() {
                let sec = sh.segs[*sid as usize].section;
                if matches!(sec) { out.lexical_any = true; add!(sec, rank, 16u8); }
            }
        }
        // learned
        if let (Some(model), Some(q)) = (&self.learned, learned_q) {
            if sh.learned_keys.len() == sh.sections.len() && !sh.learned_keys.is_empty() {
                let mut sc: Vec<(usize, f32)> = Vec::new();
                for (sec_idx, key) in sh.learned_keys.iter().enumerate() {
                    let s = model.score_vec(q, key);
                    if s >= model.threshold { sc.push((sec_idx, s)); }
                }
                sc.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                sc.truncate(20);
                for (rank, (sec, _)) in sc.iter().enumerate() {
                    if matches!(*sec) { out.learned_any = true; add!(*sec, rank, 32u8); }
                }
            }
        }
        out
    }

    pub fn search_scoped(&self, query: &str, k: usize, scope: &QueryScope, max_shards: usize) -> Vec<Hit> {
        if k == 0 || query.trim().is_empty() { return Vec::new(); }
        let mut shard_ids = self.router_select(query, max_shards);
        // one tokenization pass for the whole query
        let (lower_raw, case_raw) = token::tokenize_both(query);
        let expanded = expand_terms(&lower_raw);
        let expanded_alt_ids: Option<Vec<u32>> = if expand_mode() == 4 {
            Some(expand_terms_mode(&lower_raw, 0).iter().filter_map(|s| self.vocab.get(s)).collect())
        } else { None };
        let case_unique: Vec<String> = {
            let mut seen = FastSet::default();
            let mut v = Vec::new();
            for tok in case_raw {
                if seen.insert(tok.clone()) { v.push(tok); }
            }
            v
        };
        let dates = if query.bytes().any(|b| b.is_ascii_digit()) { extract_dates(query) } else { Vec::new() };
        let sparse = sparse_query(query.as_bytes());
        let learned_q = self.learned.as_ref().map(|m| m.embed(&lower_raw));
        let expanded_ids: Vec<u32> = expanded.iter().filter_map(|s| self.vocab.get(s)).collect();
        let case_resolved: Vec<(u32, bool)> = case_unique.iter()
            .filter_map(|s| self.vocab.get(s).map(|id| (id, token_has_upper(s)))).collect();
        let date_ids: Vec<u32> = dates.iter().filter_map(|d| self.vocab.get(d)).collect();
        // Resolve the scope once and drop shards with no allowed document
        // before any channel runs: a doc-scoped query stops scoring 15 of 16
        // shards, and per-section checks become one array read.
        let mask = if !scope.doc_ids.is_empty() || !scope.collections.is_empty()
            || !scope.owners.is_empty() || !scope.tags_any.is_empty()
            || scope.after.is_some() || scope.before.is_some() {
            let m = ScopeMask::build(self, scope);
            shard_ids.retain(|&si| m.shards_any.get(si).copied().unwrap_or(false));
            Some(m)
        } else {
            None
        };
        if shard_ids.is_empty() { return Vec::new(); }
        // Per-shard channel work, optionally parallel over shards with
        // scoped threads. Small archives stay serial: thread spawn
        // overhead would dominate the ~50us queries there.
        const PAR_MIN_WORK: usize = 3000;
        let work: usize = shard_ids.iter().map(|&si| self.shards[si].tiles.len() + self.shards[si].segs.len()).sum();
        let mut outs: Vec<ShardSearchOut> = Vec::with_capacity(shard_ids.len());
        let workers = par_workers(4);
        if work >= PAR_MIN_WORK && workers > 1 && shard_ids.len() > 1 {
            // stride partition for balance across uneven shards
            let groups: Vec<Vec<usize>> = (0..workers).map(|w: usize| {
                shard_ids.iter().copied().enumerate()
                    .filter(|(i, _)| i % workers == w).map(|(_, si)| si).collect::<Vec<usize>>()
            }).filter(|g: &Vec<usize>| !g.is_empty()).collect();
            std::thread::scope(|scope_h| {
                let mut handles = Vec::with_capacity(groups.len());
                for g in &groups {
                    let expanded = &expanded_ids;
                    let expanded_alt = expanded_alt_ids.as_deref();
                    let case_unique = &case_resolved;
                    let dates = &date_ids;
                    let sparse = &sparse;
                    let learned_q = &learned_q;
                    let mask_ref = mask.as_ref();
                    handles.push(scope_h.spawn(move || {
                        g.iter().map(|&si| self.shard_search(si, expanded, expanded_alt, case_unique, dates, sparse, learned_q, mask_ref)).collect::<Vec<_>>()
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(mut v) => outs.append(&mut v),
                        Err(_) => { /* a failed worker loses its shards; merge rest */ }
                    }
                }
            });
            outs.sort_by_key(|o| o.si);
        } else {
            for &si in &shard_ids {
                outs.push(self.shard_search(si, &expanded_ids, expanded_alt_ids.as_deref(), &case_resolved, &date_ids, &sparse, &learned_q, mask.as_ref()));
            }
        }
        // fusion keys are packed (shard << 32 | section); channel bits:
        // 1 bm25, 2 trigram, 4 exact, 8 field, 16 date, 32 learned
        let mut scores: FastMap<u64, (f64, u8)> = FastMap::default();
        scores.reserve(256);
        // trigram hits are held back until we know whether any lexical
        // (or learned) channel fired: trigram-only results must clear a
        // higher bar, else hash collisions at scale produce false hits.
        let mut pending_trigram: Vec<(u64, usize, u32)> = Vec::new();
        let mut lexical_any = false;
        let mut learned_any = false;
        for out in &outs {
            lexical_any |= out.lexical_any;
            learned_any |= out.learned_any;
            for &(key, delta, bit) in &out.adds {
                let e = scores.entry(key).or_insert((0.0, 0));
                e.0 += delta;
                e.1 |= bit;
            }
            pending_trigram.extend(out.trigram.iter().copied());
        }
        {
            let tri_threshold = (0.35f32 * 127.0 * 127.0).ceil() as u32;
            let max_dot = pending_trigram.iter().map(|x| x.2).max().unwrap_or(0);
            if lexical_any || learned_any || max_dot >= tri_threshold {
                for (key, rank, _) in pending_trigram {
                    let e = scores.entry(key).or_insert((0.0, 0));
                    e.0 += 1.0 / (60.0 + rank as f64);
                    e.1 |= 2u8;
                }
            }
        }
        // cache tie-break keys in the sort vector (no shard/doc chasing
        // or string clones inside the comparator)
        let mut order: Vec<(u64, f64, u8, &str, u64)> = scores.into_iter().map(|(key, (score, bits))| {
            let sec = &self.shards[(key >> 32) as usize].sections[(key & 0xffff_ffff) as usize];
            let doc_id = self.shards[(key >> 32) as usize].docs[sec.doc].id.as_str();
            (key, score, bits, doc_id, sec.start)
        }).collect();
        order.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| (a.3, a.4).cmp(&(b.3, b.4)))
        });
        order.truncate(k);
        const CHAN_NAMES: [(u8, &str); 6] = [(1, "bm25"), (2, "trigram"), (4, "exact"), (8, "field"), (16, "date"), (32, "learned")];
        order.into_iter().map(|(key, score, bits, _doc_id, _start)| {
            let si = (key >> 32) as usize;
            let sec_idx = (key & 0xffff_ffff) as usize;
            let sec = &self.shards[si].sections[sec_idx];
            let doc = &self.shards[si].docs[sec.doc];
            Hit {
                source: SourceRef { doc_id: doc.id.clone(), version: doc.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() },
                score,
                channels: CHAN_NAMES.iter().filter(|(b, _)| bits & b != 0).map(|(_, n)| n.to_string()).collect(),
            }
        }).collect()
    }

    /// Compact every shard: rebuild the live documents into one base
    /// generation and drop tombstoned rows. The archive answers the same
    /// queries afterwards; this reclaims space and bounds replay.
    pub fn compact(&mut self) -> Result<()> {
        for si in 0..self.nshards {
            self.compact_shard(si)?;
        }
        self.checkpoint()?;
        // Fold the vocabulary log into its snapshot: ids keep their order, so
        // nothing that references them changes. A crash between the snapshot
        // and the truncation replays duplicate terms idempotently.
        self.vocab.save(&self.root.join(VOCAB_FILE))?;
        if self.root.join(segment::VOCAB_LOG).exists() {
            segment::truncate_vocab_log(&self.root, 0).map_err(msg)?;
        }
        self.vocab_logged = self.vocab.len();
        Ok(())
    }

    pub fn train_learned(&mut self, pairs_path: &Path, epochs: usize, lr: f32) -> Result<learned::TrainReport> {
        let text = std::fs::read_to_string(pairs_path)?;
        let mut pairs: Vec<learned::Pair> = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 6 {
                return Err(msg(format!("{}:{} expected 6 tab fields (query,pos_doc,pos_section,neg_doc,neg_section,grade)", pairs_path.display(), ln + 1)));
            }
            let grade: i32 = f[5].parse().map_err(|_| msg(format!("{}:{} bad grade", pairs_path.display(), ln + 1)))?;
            let resolve = |doc: &str, sec: &str| -> Result<Vec<String>> {
                if doc == "*" || doc.is_empty() { return Ok(Vec::new()); }
                let toks = self.section_tokens(doc, sec)
                    .ok_or_else(|| msg(format!("{}:{} section {doc}#{sec} not found", pairs_path.display(), ln + 1)))?;
                Ok(toks)
            };
            let pos_tokens = resolve(f[1], f[2])?;
            let neg_tokens = resolve(f[3], f[4])?;
            pairs.push(learned::Pair {
                query: f[0].to_string(), pos_doc: f[1].into(), pos_section: f[2].into(),
                neg_doc: f[3].into(), neg_section: f[4].into(), grade,
                q_tokens: tokenize(f[0]), pos_tokens, neg_tokens,
            });
        }
        if pairs.is_empty() { return Err(msg("no training pairs")); }
        let mut model = self.learned.clone().unwrap_or_else(|| learned::LearnedModel::new_seeded(42));
        let report = learned::train(&mut model, &pairs, epochs, lr);
        self.learned = Some(model);
        if let Some(m) = &self.learned {
            m.save(&self.root.join(LEARNED_FILE)).map_err(msg)?;
        }
        // Learned keys are part of the shard snapshot, not of a segment
        // fragment, so training rewrites each shard's base generation.
        for si in 0..self.nshards {
            self.compute_learned_keys(si)?;
            self.persist_base_file(si)?;
        }
        self.checkpoint()?;
        Ok(report)
    }

    fn section_tokens(&self, doc_id: &str, section: &str) -> Option<Vec<String>> {
        let id = if self.versions.keys().any(|(i, _)| i == doc_id) { doc_id.to_string() } else { slugify(doc_id) };
        for sh in &self.shards {
            for (di, d) in sh.docs.iter().enumerate() {
                if d.id != id || !sh.live(di) { continue; }
                for sec in &sh.sections {
                    if sec.doc != di { continue; }
                    if section == "*" || section.is_empty() || sec.header == section {
                        let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                            start: sec.start, end: sec.end, section: sec.header.clone() };
                        let bytes = self.fetch(&r).ok()?;
                        return Some(tokenize(&String::from_utf8_lossy(&bytes)));
                    }
                }
                // fallback: first section of doc when header given but unmatched handled by caller error;
                // here exact-or-*: no section matched
                return None;
            }
        }
        None
    }

    /// Python-compatible stem vocabulary over all indexed tokens
    /// (postings + case + field keys), for consumer stemvocab checks.
    pub fn stem_vocab_py(&self) -> Vec<String> {
        self.stem_vocab_py_since(0).1
    }

    /// Stem vocabulary added since term index `since`, for callers that
    /// cache the set: the vocabulary only grows, so an ingest can transfer
    /// the new stems instead of the whole list. Returns
    /// `(generation, stems, reset)`; `reset` is true when `since` is past the
    /// current generation (a rebuilt archive) and the full set is returned.
    /// The generation is a term count, so it is only meaningful together
    /// with the archive epoch (`Archive::epoch`).
    pub fn stem_vocab_py_since(&self, since: usize) -> (usize, Vec<String>, bool) {
        let gen = self.vocab.len();
        let (from, reset) = if since > gen { (0usize, true) } else { (since, false) };
        let mut set = std::collections::BTreeSet::new();
        for k in &self.vocab.terms[from..] {
            set.insert(token::py_token_stem(k));
        }
        (gen, set.into_iter().collect(), reset)
    }

    /// Identity of this archive directory (empty for pre-epoch archives).
    pub fn epoch(&self) -> String { read_cfg_epoch(&self.root) }

    fn text_defines(bytes: &[u8], name_lower: &str) -> bool {
        let hay: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
        let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        for kw in [&b"def "[..], &b"class "[..]] {
            let mut start = 0usize;
            while start + kw.len() + name_lower.len() <= hay.len() {
                match hay[start..].windows(kw.len()).position(|w| w == kw) {
                    None => break,
                    Some(pos) => {
                        let i = start + pos;
                        let name_at = i + kw.len();
                        let before_ok = i == 0 || !word(hay[i - 1]);
                        let after_ok = name_at + name_lower.len() >= hay.len()
                            || !word(hay[name_at + name_lower.len()]);
                        if before_ok
                            && hay[name_at..name_at + name_lower.len()].eq(name_lower.as_bytes())
                            && after_ok {
                            return true;
                        }
                        start = i + 1;
                    }
                }
            }
        }
        false
    }

    /// Find a section defining `name` (`def name(` / `class name` in
    /// lowercased text, mirroring consumer_answer._answer_doc).
    /// BM25 candidates first, then a full section scan fallback.
    pub fn find_definition(&self, name: &str) -> Option<(SourceRef, Vec<u8>)> {
        let lname = name.to_lowercase();
        for hit in self.search(name, 20) {
            if let Ok(bytes) = self.fetch(&hit.source) {
                if Self::text_defines(&bytes, &lname) {
                    return Some((hit.source, bytes));
                }
            }
        }
        for sh in &self.shards {
            for sec in &sh.sections {
                let doc = &sh.docs[sec.doc];
                if doc.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                let r = SourceRef { doc_id: doc.id.clone(), version: doc.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() };
                if let Ok(bytes) = self.fetch(&r) {
                    if Self::text_defines(&bytes, &lname) {
                        return Some((r, bytes));
                    }
                }
            }
        }
        None
    }

    pub fn stats(&self) -> (usize, usize, usize, usize) {
        let docs = self.latest_docs().len();
        let sections: usize = self.shards.iter()
            .map(|s| s.sections.iter().filter(|sec| s.live(sec.doc)).count()).sum();
        let tiles: usize = self.shards.iter().map(|s| s.tiles.len()).sum();
        let key_bytes: usize = self.shards.iter().map(|s| s.tile_keys.len()).sum();
        (docs, sections, tiles, key_bytes)
    }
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
const FUSE_MODE_DEFAULT: u32 = 4;
const FUSE_W0_DEFAULT: f64 = 0.5;

fn expand_terms_mode(lower_raw: &[String], mode: u32) -> Vec<String> {
    // Stem-only, stopword-pruned expansion, matching the reference lab's
    // content() tokenization. The index stores both surfaces and stems, so
    // scoring a surface and its stem counts one occurrence twice; stopwords
    // only add posting scans with near-zero idf.
    // ORG_EXPAND selects the mode for calibration only:
    //   0 surface+stem, stopwords kept   1 surface+stem, pruned
    //   2 stem only, stopwords kept      3 stem only, pruned (chosen)
    //   4 fuse the mode-3 ranking with the mode-0 ranking per query
    let prune = mode == 1 || mode == 3;
    let stem_only = mode >= 2;
    let mut seen: FastSet<String> = FastSet::default();
    let mut out = Vec::with_capacity(lower_raw.len() * 2);
    for tok in lower_raw {
        if !stem_only {
            if !(prune && is_bridge_stop(tok)) && seen.insert(tok.clone()) { out.push(tok.clone()); }
            if tok.contains('_') {
                for part in tok.split('_') {
                    if part.chars().count() >= 2 && seen.insert(part.to_string()) { out.push(part.to_string()); }
                }
            }
        }
        let st = stem(tok);
        if prune && is_bridge_stop(&st) { continue; }
        if seen.insert(st.clone()) { out.push(st); }
    }
    out
}

fn expand_mode() -> u32 {
    std::env::var("ORG_EXPAND").ok().and_then(|v| v.parse().ok()).unwrap_or(FUSE_MODE_DEFAULT)
}

fn expand_terms(lower_raw: &[String]) -> Vec<String> {
    let mode = expand_mode();
    // Fused mode scores the pruned stem-only expansion as its primary
    // ranking and the unpruned surface+stem expansion as its fallback.
    expand_terms_mode(lower_raw, if mode == 4 { 3 } else { mode })
}

fn fuse_weight0() -> f64 {
    std::env::var("ORG_FUSE_W0").ok().and_then(|v| v.parse().ok()).unwrap_or(FUSE_W0_DEFAULT)
}

fn top_ranked(scores: &[f64], touched: &[u32], top: usize) -> Vec<u32> {
    let mut v: Vec<(u32, f64)> = touched.iter().map(|&t| (t, scores[t as usize])).collect();
    if v.len() > top.saturating_mul(4).max(64) {
        let nth = v.len() - top;
        v.select_nth_unstable_by(nth, |a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        v.truncate(v.len().saturating_sub(0));
        // keep top `top` by re-sorting the tail segment
        let tail = &mut v[nth..];
        tail.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return tail.iter().take(top).map(|x| x.0).collect();
    }
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(top);
    v.into_iter().map(|x| x.0).collect()
}

pub struct RankScratch {
    scores: Vec<f64>,
    touched: Vec<u32>,
}
impl RankScratch {
    pub fn new() -> Self { RankScratch { scores: Vec::new(), touched: Vec::new() } }
    fn reset(&mut self) {
        for &t in &self.touched { self.scores[t as usize] = 0.0; }
        self.touched.clear();
    }
    fn ensure(&mut self, n: usize) {
        if self.scores.len() < n { self.scores.resize(n, 0.0); }
    }
}
impl Default for RankScratch {
    fn default() -> Self { Self::new() }
}

// Segment-level BM25 is kept as the reference scorer for the sparse channel
// experiments; the live channel is section_bm25_rank below.
#[allow(dead_code)]
fn bm25_rank(sh: &Shard, terms: &[u32], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    const K1: f32 = 1.2;
    let n = sh.segs.len() as f64;
    if n == 0.0 { return Vec::new(); }
    let mut present: Vec<(&Vec<u32>, f64)> = terms.iter().filter_map(|tok| {
        sh.postings.get(tok).map(|post| {
            let df = post.len() as f64;
            (post, (1.0 + (n - df + 0.5) / (df + 0.5)).ln())
        })
    }).collect();
    if present.is_empty() { return Vec::new(); }
    // prune near-universal terms when a rarer term carries the query:
    // their idf is ~0 and their posting scans dominate cost on
    // natural text (stopwords in almost every segment)
    if present.iter().any(|(post, _)| (post.len() as f64) <= 0.5 * n) {
        present.retain(|(post, _)| (post.len() as f64) <= 0.90 * n);
    }
    scr.ensure(sh.segs.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for (post, idf) in present {
            for &ent in post.iter() {
                let (sid, tf) = unpack_entry(ent);
                let norm = if (sid as usize) < sh.seg_norm.len() && sh.seg_norm[sid as usize] > 0.0 {
                    sh.seg_norm[sid as usize]
                } else {
                    1.0 - 0.75 + 0.75 * sh.seg_len[sid as usize] as f32 / sh.avgdl as f32
                };
                let tf_f = tf as f32;
                let s = idf * ((tf_f * (K1 + 1.0)) / (tf_f + K1 * norm)) as f64;
                if scores[sid as usize] == 0.0 { touched.push(sid); }
                scores[sid as usize] += s;
            }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

/// Section-level field-weighted BM25.
///
/// Body tf is folded from the segment postings into its section (a section is
/// one heading-delimited span, a segment one tile-bounded piece of it) and
/// length-normalised by the section's own body token count. Heading and
/// section-path tokens come from `field_postings` with a field boost and their
/// own length norm. The two field scores are summed per section; callers turn
/// the section ranking into a document ranking by max (best section per doc).
fn section_bm25_rank(sh: &Shard, terms: &[u32], top: usize, lex: &LexStats, vocab: &Vocab, scr: &mut RankScratch) -> Vec<u32> {
    // Calibrated on the disjoint 101-question set (odd/even split): the
    // body/head length norms and W_HEAD moved little; W_HEAD stayed at the
    // prototype value because 2..8 were within noise there.
    const K1: f32 = 1.2;
    const B_BODY: f32 = 0.5;
    const B_HEAD: f32 = 0.6;
    const W_HEAD: f64 = 6.0;
    let n = lex.n;
    if n == 0.0 { return Vec::new(); }
    let avg_body = lex.avg_body.max(1.0);
    let avg_head = lex.avg_head.max(1.0);
    // Body terms with the corpus-wide section document frequency: idf is one
    // statistic for the whole query, not one per shard.
    let mut present: Vec<(&Vec<u32>, f64, usize, u32)> = Vec::new();
    for tok in terms {
        if let (Some(post), Some(&df)) = (sh.postings.get(tok), lex.df.get(tok)) {
            if df > 0 {
                let idf = (1.0 + (n - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
                present.push((post, idf, df, *tok));
            }
        }
    }
    if present.is_empty() { return Vec::new(); }
    // same near-universal pruning as bm25_rank, on section df
    if present.iter().any(|(_, _, df, _)| (*df as f64) <= 0.5 * n) {
        present.retain(|(_, _, df, _)| (*df as f64) <= 0.90 * n);
    }
    // Normalized heading tf: count stemmed header-chain tokens per section
    // instead of trusting the raw field tf (header x2, doc-id x3, stem copy).
    // A section whose header does not carry the term gets no heading score,
    // so doc-id-only entries stop inflating every section of the document.
    let normalize = std::env::var("ORG_NORM").map(|v| v != "0").unwrap_or(true);
    let mut head_tf: FastMap<u32, FastMap<u32, u32>> = FastMap::default();
    if normalize {
        for tok in terms {
            let t = vocab.terms.get(*tok as usize).map(|s| s.as_str()).unwrap_or("");
            if t.is_empty() { continue; }
            let mut m: FastMap<u32, u32> = FastMap::default();
            if let Some(post) = sh.field_postings.get(tok) {
                for &(sec, _) in post {
                    if m.contains_key(&sec) { continue; }
                    let c = tokenize(&sh.sections[sec as usize].header).iter()
                        .filter(|x| stem(x) == t).count() as u32;
                    if c > 0 { m.insert(sec, c); }
                }
            }
            head_tf.insert(*tok, m);
        }
    }
    scr.ensure(sh.sections.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    let add = |scores: &mut [f64], touched: &mut Vec<u32>, sec: u32, s: f64| {
        if scores[sec as usize] == 0.0 { touched.push(sec); }
        scores[sec as usize] += s;
    };
    for (post, idf, _, tok) in &present {
        // posting entries are in segment order and sections are monotonic,
        // so one pass sums tf per section.
        let mut cur_sec = u32::MAX;
        let mut cur_tf = 0u32;
        for &ent in post.iter() {
            let (sid, tf) = unpack_entry(ent);
            let sec = sh.segs[sid as usize].section as u32;
            if sec != cur_sec {
                if cur_sec != u32::MAX {
                    let dl = *sh.sec_len.get(cur_sec as usize).unwrap_or(&1) as f32;
                    let norm = 1.0 - B_BODY + B_BODY * dl / avg_body;
                    let hb = head_tf.get(tok).and_then(|m| m.get(&cur_sec)).copied().unwrap_or(0);
                    let tf_f = cur_tf.saturating_sub(hb) as f32;
                    if tf_f > 0.0 {
                        add(scores, touched, cur_sec,
                            idf * ((tf_f * (K1 + 1.0)) / (tf_f + K1 * norm)) as f64);
                    }
                }
                cur_sec = sec;
                cur_tf = tf;
            } else {
                cur_tf += tf;
            }
        }
        if cur_sec != u32::MAX {
            let dl = *sh.sec_len.get(cur_sec as usize).unwrap_or(&1) as f32;
            let norm = 1.0 - B_BODY + B_BODY * dl / avg_body;
            let hb = head_tf.get(tok).and_then(|m| m.get(&cur_sec)).copied().unwrap_or(0);
            let tf_f = cur_tf.saturating_sub(hb) as f32;
            if tf_f > 0.0 {
                add(scores, touched, cur_sec,
                    idf * ((tf_f * (K1 + 1.0)) / (tf_f + K1 * norm)) as f64);
            }
        }
    }
    // Heading / section-path field.
    for tok in terms {
        if let Some(post) = sh.field_postings.get(tok) {
            let df = post.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(sec, raw_tf) in post {
                let tf = if normalize {
                    head_tf.get(tok).and_then(|m| m.get(&sec)).copied().unwrap_or(0)
                } else { raw_tf };
                if tf == 0 { continue; }
                let dl = *sh.sec_hlen.get(sec as usize).unwrap_or(&1) as f32;
                let norm = 1.0 - B_HEAD + B_HEAD * dl / avg_head;
                let tf_f = tf as f32;
                let s = W_HEAD * idf * ((tf_f * (K1 + 1.0)) / (tf_f + K1 * norm)) as f64;
                add(scores, touched, sec, s);
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

fn token_has_upper(tok: &str) -> bool {
    tok.chars().any(|c| c.is_uppercase())
}

fn exact_rank(sh: &Shard, terms: &[(u32, bool)], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    let n = sh.segs.len() as f64;
    if n == 0.0 { return Vec::new(); }
    enum SegList<'a> { Segs(&'a [u32]), Packed(&'a [u32]) }
    let mut present: Vec<(SegList<'_>, f64, usize)> = Vec::new();
    for (tid, has_upper) in terms {
        let found: Option<(usize, SegList<'_>)> = if *has_upper {
            sh.case_postings.get(tid).map(|v| (v.len(), SegList::Segs(v.as_slice())))
        } else {
            sh.postings.get(tid).map(|v| (v.len(), SegList::Packed(v.as_slice())))
        };
        if let Some((len, list)) = found {
            let df = len as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            present.push((list, idf, len));
        }
    }
    if present.is_empty() { return Vec::new(); }
    if present.iter().any(|(_, _, df)| (*df as f64) <= 0.5 * n) {
        present.retain(|(_, _, df)| (*df as f64) <= 0.90 * n);
    }
    scr.ensure(sh.segs.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for (list, idf, _) in present {
        match list {
            SegList::Segs(segs) => {
                for &sid in segs.iter() {
                    if scores[sid as usize] == 0.0 { touched.push(sid); }
                    scores[sid as usize] += idf;
                }
            }
            SegList::Packed(packed) => {
                for &ent in packed.iter() {
                    let sid = ent & SID_MASK;
                    if scores[sid as usize] == 0.0 { touched.push(sid); }
                    scores[sid as usize] += idf;
                }
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

fn field_rank(sh: &Shard, terms: &[u32], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    let n = sh.sections.len() as f64;
    if n == 0.0 { return Vec::new(); }
    let present: Vec<(&Vec<(u32, u32)>, f64)> = terms.iter().filter_map(|tok| {
        // one entry per (term, section) by construction, so df = len
        sh.field_postings.get(tok).map(|post| {
            let df = post.len() as f64;
            (post, (1.0 + (n - df + 0.5) / (df + 0.5)).ln())
        })
    }).collect();
    if present.is_empty() { return Vec::new(); }
    scr.ensure(sh.sections.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for (post, idf) in present {
            for &(sec, tf) in post {
                if scores[sec as usize] == 0.0 { touched.push(sec); }
                scores[sec as usize] += idf * tf as f64;
            }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

fn date_rank(sh: &Shard, dates: &[u32], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    if sh.segs.is_empty() { return Vec::new(); }
    scr.ensure(sh.segs.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for d in dates {
        if let Some(post) = sh.date_postings.get(d) {
            for &sid in post.iter() {
                if scores[sid as usize] == 0.0 { touched.push(sid); }
                scores[sid as usize] += 1.0;
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn trigram_dot_avx2(qd: &[u8; DIM], key: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    // q and key bytes are quantised to <=127, so pairwise products in
    // maddubs fit i16 (2*127*127 = 32258 < 32767).
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut off = 0usize;
    while off < DIM {
        let k = _mm256_loadu_si256(key.as_ptr().add(off).cast());
        let q = _mm256_loadu_si256(qd.as_ptr().add(off).cast());
        let m = _mm256_maddubs_epi16(k, q);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones));
        off += 32;
    }
    let mut tmp = [0i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr().cast(), acc);
    tmp.iter().sum::<i32>() as u32
}

pub fn par_workers(cap: usize) -> usize {
    // cached: available_parallelism() re-reads cgroup files per call
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let total = *W.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    total.min(cap).max(1)
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn trigram_rank_scores(sh: &Shard, sparse: &[(usize, u32)], top: usize) -> Vec<(u32, u32)> {
    if sparse.is_empty() { return Vec::new(); }
    let threshold = (TRIGRAM_MIN * 127.0f32 * 127.0).ceil() as u32;
    let mut cand: Vec<(u32, u32)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let mut qd = [0u8; DIM];
        for &(d, q) in sparse { qd[d] = q.min(127) as u8; }
        for (t, key) in sh.tile_keys.as_chunks::<DIM>().0.iter().enumerate() {
            // SAFETY: avx2 detected at runtime; key is exactly DIM bytes.
            let s = unsafe { trigram_dot_avx2(&qd, key) };
            if s >= threshold { cand.push((t as u32, s)); }
        }
    } else {
        // scalar sparse dot with suffix-max early abandonment
        let mut suffix = vec![0u32; sparse.len() + 1];
        for i in (0..sparse.len()).rev() {
            suffix[i] = suffix[i + 1] + sparse[i].1 * 127;
        }
        for t in 0..sh.tiles.len() {
            let key = &sh.tile_keys[t * DIM..(t + 1) * DIM];
            let mut s: u32 = 0;
            let mut abandoned = false;
            for (i, &(d, q)) in sparse.iter().enumerate() {
                s += q * key[d] as u32;
                if i % 8 == 7 && s + suffix[i + 1] < threshold {
                    abandoned = true;
                    break;
                }
            }
            if !abandoned && s >= threshold { cand.push((t as u32, s)); }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut suffix = vec![0u32; sparse.len() + 1];
        for i in (0..sparse.len()).rev() {
            suffix[i] = suffix[i + 1] + sparse[i].1 * 127;
        }
        for t in 0..sh.tiles.len() {
            let key = &sh.tile_keys[t * DIM..(t + 1) * DIM];
            let mut s: u32 = 0;
            let mut abandoned = false;
            for (i, &(d, q)) in sparse.iter().enumerate() {
                s += q * key[d] as u32;
                if i % 8 == 7 && s + suffix[i + 1] < threshold {
                    abandoned = true;
                    break;
                }
            }
            if !abandoned && s >= threshold { cand.push((t as u32, s)); }
        }
    }
    if cand.len() > top {
        let nth = cand.len() - top;
        cand.select_nth_unstable_by(nth, |a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)));
        let tail = &mut cand[nth..];
        tail.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        return tail.iter().take(top).copied().collect();
    }
    cand.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    cand.into_iter().take(top).collect()
}
// ---------------------------------------------------------------- shard persistence

const SHARD_MAGIC: &[u8; 8] = b"ORGSHARD";
const SHARD_VERSION: u32 = 10; // v10: turn/speaker metadata per section
/// Oldest shard layout this reader accepts. v8 and v9 differ only in heading
/// detection, not in the serialized layout, so both parse as v9.
const SHARD_MIN_VERSION: u32 = 8;

struct BinWriter { buf: Vec<u8> }
impl BinWriter {
    fn u8v(&mut self, v: u8) { self.buf.push(v); }
    fn u32v(&mut self, v: u32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn u64v(&mut self, v: u64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn f32v(&mut self, v: f32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn f64v(&mut self, v: f64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn strv(&mut self, s: &str) { let b = s.as_bytes(); self.u32v(b.len() as u32); self.buf.extend_from_slice(b); }
    fn bytes(&mut self, b: &[u8]) { self.buf.extend_from_slice(b); }
}

struct BinReader<'a> { buf: &'a [u8], pos: usize }
impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() { return Err("shard file truncated".into()); }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8v(&mut self) -> std::result::Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32v(&mut self) -> std::result::Result<u32, String> {
        let b = self.take(4)?; Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64v(&mut self) -> std::result::Result<u64, String> {
        let b = self.take(8)?; Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn f32v(&mut self) -> std::result::Result<f32, String> {
        let b = self.take(4)?; Ok(f32::from_le_bytes(b.try_into().unwrap()))
    }
    fn f64v(&mut self) -> std::result::Result<f64, String> {
        let b = self.take(8)?; Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }
    fn strv(&mut self) -> std::result::Result<String, String> {
        let n = self.u32v()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

fn serialize_shard(sh: &Shard, manifest_fp: u64, docset_fp: u64) -> Vec<u8> {
    serialize_shard_ver(sh, manifest_fp, docset_fp, SHARD_VERSION)
}

/// Serialize at a chosen layout version. Tests use it to produce a genuine
/// v8/v9 snapshot and prove the current reader still opens it.
fn serialize_shard_ver(sh: &Shard, manifest_fp: u64, docset_fp: u64, ver: u32) -> Vec<u8> {
    let mut w = BinWriter { buf: Vec::new() };
    w.bytes(SHARD_MAGIC);
    w.u32v(ver);
    w.u64v(manifest_fp);
    w.u64v(docset_fp);
    w.u64v(sh.docs.len() as u64);
    for d in &sh.docs {
        w.strv(&d.id); w.u32v(d.version); w.u64v(d.len); w.u64v(d.fingerprint);
        w.strv(&d.collection); w.strv(&d.owner); w.strv(&d.tags.join(",")); w.u8v(d.kind);
    }
    w.u64v(sh.sections.len() as u64);
    for s in &sh.sections {
        w.u32v(s.doc as u32); w.u64v(s.start); w.u64v(s.end);
        w.u64v(s.date_min); w.u64v(s.date_max);
        if ver >= 10 {
            w.u32v(s.turn); w.strv(&s.speaker);
        }
        w.strv(&s.header);
    }
    w.u64v(sh.tiles.len() as u64);
    for t in &sh.tiles { w.u32v(t.section as u32); }
    w.u64v(sh.segs.len() as u64);
    for s in &sh.segs { w.u32v(s.section as u32); }
    for l in &sh.seg_len { w.u32v(*l); }
    w.u64v(sh.tile_keys.len() as u64);
    w.bytes(&sh.tile_keys);
    w.f64v(sh.avgdl);
    let write_map = |w: &mut BinWriter, m: &FastMap<u32, Vec<(u32, u32)>>| {
        w.u64v(m.len() as u64);
        let mut keys: Vec<&u32> = m.keys().collect();
        keys.sort();
        for k in keys {
            w.u32v(*k);
            let v = &m[k];
            w.u32v(v.len() as u32);
            for &(a, b) in v { w.u32v(a); w.u32v(b); }
        }
    };
    {
        // u32-list maps (bm25 packed, case/date seg ids): term -> count -> u32s
        let write_segs = |w: &mut BinWriter, m: &FastMap<u32, Vec<u32>>| {
            w.u64v(m.len() as u64);
            let mut keys: Vec<&u32> = m.keys().collect();
            keys.sort();
            for k in keys {
                w.u32v(*k);
                let v = &m[k];
                w.u32v(v.len() as u32);
                for &x in v { w.u32v(x); }
            }
        };
        write_segs(&mut w, &sh.postings);
        write_segs(&mut w, &sh.case_postings);
    }
    write_map(&mut w, &sh.field_postings);
    {
        let write_segs = |w: &mut BinWriter, m: &FastMap<u32, Vec<u32>>| {
            w.u64v(m.len() as u64);
            let mut keys: Vec<&u32> = m.keys().collect();
            keys.sort();
            for k in keys {
                w.u32v(*k);
                let v = &m[k];
                w.u32v(v.len() as u32);
                for &sid in v { w.u32v(sid); }
            }
        };
        write_segs(&mut w, &sh.date_postings);
    }
    w.u64v(sh.learned_keys.len() as u64);
    for key in &sh.learned_keys { for x in key { w.f32v(*x); } }
    for x in &sh.centroid_sum { w.f32v(*x); }
    let checksum = fnv_hash(&w.buf);
    w.u64v(checksum);
    w.buf
}

fn load_shard(root: &Path, si: usize) -> std::result::Result<(Shard, u64, u64), String> {
    let path = root.join(INDEX_DIR).join(format!("shard-{si:02}.bin"));
    let buf = std::fs::read(&path).map_err(|e| format!("{e}"))?;
    load_shard_bytes(&buf)
}

/// Decode one shard snapshot. Accepts v8 and v9 (same layout, older heading
/// detection) as well as the current v10, which adds turn/speaker metadata.
fn load_shard_bytes(buf: &[u8]) -> std::result::Result<(Shard, u64, u64), String> {
    if buf.len() < 8 { return Err("shard file too small".into()); }
    let (body, trailer) = buf.split_at(buf.len() - 8);
    let stored = u64::from_le_bytes(trailer.try_into().unwrap());
    if fnv_hash(body) != stored { return Err("shard checksum mismatch".into()); }
    let mut r = BinReader { buf: body, pos: 0 };
    if r.take(8)? != SHARD_MAGIC { return Err("bad shard magic".into()); }
    let ver = r.u32v()?;
    if !(SHARD_MIN_VERSION..=SHARD_VERSION).contains(&ver) {
        return Err(format!("shard version {ver}"));
    }
    let mfp = r.u64v()?;
    let dfp = r.u64v()?;
    let read_map = |r: &mut BinReader| -> std::result::Result<FastMap<u32, Vec<(u32, u32)>>, String> {
        let n = r.u64v()? as usize;
        let mut m = FastMap::default(); m.reserve(n);
        for _ in 0..n {
            let k = r.u32v()?;
            let cnt = r.u32v()? as usize;
            let raw = r.take(cnt * 8)?;
            let mut v = Vec::with_capacity(cnt);
            v.extend(raw.as_chunks::<8>().0.iter().map(|c| (
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
            )));
            m.insert(k, v);
        }
        Ok(m)
    };
    let ndocs = r.u64v()? as usize;
    let mut docs = Vec::with_capacity(ndocs);
    for _ in 0..ndocs {
        let id = r.strv();
        let version = r.u32v()?;
        let len = r.u64v()?;
        let fingerprint = r.u64v()?;
        let collection = r.strv()?;
        let owner = r.strv()?;
        let tags_s = r.strv()?;
        let kind = r.u8v()?;
        let id = id?;
        let tags = if tags_s.is_empty() { Vec::new() } else { tags_s.split(',').map(|s| s.to_string()).collect() };
        docs.push(DocMeta { id, version, len, fingerprint, collection, owner, tags, kind });
    }
    let nsec = r.u64v()? as usize;
    let mut sections = Vec::with_capacity(nsec);
    for _ in 0..nsec {
        let doc = r.u32v()? as usize;
        let start = r.u64v()?;
        let end = r.u64v()?;
        let date_min = r.u64v()?;
        let date_max = r.u64v()?;
        let (turn, speaker, header) = if ver >= 10 {
            let turn = r.u32v()?;
            let speaker = r.strv()?;
            (turn, speaker, r.strv()?)
        } else {
            (0u32, String::new(), r.strv()?)
        };
        sections.push(Section { doc, start, end, header, date_min, date_max, turn, speaker });
    }
    let ntile = r.u64v()? as usize;
    let mut tiles = Vec::with_capacity(ntile);
    for _ in 0..ntile { tiles.push(TileMeta { section: r.u32v()? as usize }); }
    let nseg = r.u64v()? as usize;
    let mut segs = Vec::with_capacity(nseg);
    for _ in 0..nseg { segs.push(SegMeta { section: r.u32v()? as usize }); }
    let mut seg_len = Vec::with_capacity(nseg);
    for _ in 0..nseg { seg_len.push(r.u32v()?); }
    let nkeys = r.u64v()? as usize;
    let tile_keys = r.take(nkeys)?.to_vec();
    if tile_keys.len() != ntile * DIM { return Err("shard tile_keys length mismatch".into()); }
    let avgdl = r.f64v()?;
    let read_segs = |r: &mut BinReader| -> std::result::Result<FastMap<u32, Vec<u32>>, String> {
        let n = r.u64v()? as usize;
        let mut m = FastMap::default();
        m.reserve(n);
        for _ in 0..n {
            let k = r.u32v()?;
            let cnt = r.u32v()? as usize;
            let raw = r.take(cnt * 4)?;
            let v: Vec<u32> = raw.as_chunks::<4>().0.iter()
                .map(|c| u32::from_le_bytes(*c)).collect();
            m.insert(k, v);
        }
        Ok(m)
    };
    let postings = read_segs(&mut r)?;
    let case_postings = read_segs(&mut r)?;
    let field_postings = read_map(&mut r)?;
    let date_postings = read_segs(&mut r)?;
    let nlearn = r.u64v()? as usize;
    let mut learned_keys = Vec::with_capacity(nlearn);
    for _ in 0..nlearn {
        let mut key = [0f32; learned::LDIM];
        for slot in key.iter_mut() { *slot = r.f32v()?; }
        learned_keys.push(key);
    }
    let mut centroid_sum = [0f32; DIM];
    for slot in centroid_sum.iter_mut() { *slot = r.f32v()?; }
    Ok((Shard { docs, dead: Vec::new(), sections, tiles, segs, seg_len, seg_norm: Vec::new(), tile_keys, postings,
        case_postings, field_postings, date_postings, learned_keys, avgdl,
        sec_len: Vec::new(), sec_hlen: Vec::new(), avg_sec_len: 1.0, avg_hlen: 1.0,
        centroid_sum }, mfp, dfp))
}

/// Turn metadata of one heading chain: (turn number, speaker, date).
///
/// Mirrors the consumer's turn rule (`## [N] Speaker (date)` - a heading with
/// a parenthesized suffix): the last component of the chain is read, an
/// optional leading number is the turn, the next all-alphabetic word the
/// speaker, and the first date inside the parentheses the turn date. A
/// heading without parentheses or with a non-word speaker is not a turn.
fn parse_turn_heading(chain: &str) -> (u32, String, u64) {
    let last = chain.rsplit(" > ").next().unwrap_or(chain).trim();
    let t = last.trim_start_matches('#').trim();
    let Some(open) = t.find('(') else { return (0, String::new(), 0) };
    let Some(close) = t.rfind(')') else { return (0, String::new(), 0) };
    if close <= open { return (0, String::new(), 0); }
    let before = t[..open].trim();
    let inside = &t[open + 1..close];
    let mut words = before.split_whitespace();
    let first = words.next().unwrap_or("");
    let (num, sp) = match first.parse::<u32>() {
        Ok(n) => (n, words.next().unwrap_or("").to_string()),
        Err(_) => (0, first.to_string()),
    };
    if sp.is_empty() || !sp.chars().all(|c| c.is_ascii_alphabetic()) {
        return (0, String::new(), 0);
    }
    let date = extract_dates(inside).first()
        .and_then(|d| d.parse::<u64>().ok()).unwrap_or(0);
    (num, sp, date)
}

/// True when all wanted stems are attested in one join window of text: the
/// whole section when it is small, a `JOIN_WINDOW` chunk when it is long.
fn windowed_join(text: &str, want: &[&str]) -> bool {
    let b = text.as_bytes();
    if b.is_empty() { return want.is_empty(); }
    let window = if b.len() <= JOIN_SECTION_MAX { b.len() } else { JOIN_WINDOW };
    let step = window.saturating_sub(JOIN_OVERLAP).max(1);
    let mut start = 0usize;
    loop {
        let end = (start + window).min(b.len());
        if window_joins(&b[start..end], want) { return true; }
        if end == b.len() { return false; }
        start += step;
    }
}

/// The Python span rule for one window: letter-led alphanumeric tokens of two
/// or more characters, lowercased and stemmed with `py_token_stem`, matched to
/// a wanted stem under `stem_same`. A run split by the window edge is two
/// runs, exactly as the consumer's `[A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z]{2,}`
/// scan sees it.
fn window_joins(win: &[u8], want: &[&str]) -> bool {
    if want.is_empty() { return true; }
    let mut found = vec![false; want.len()];
    let mut left = want.len();
    let mut i = 0usize;
    while i < win.len() {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let t = token::py_token_stem(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && token::stem_same(stem, &t) {
                        found[j] = true;
                        left -= 1;
                        if left == 0 { return true; }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

/// `window_joins` for several wanted stems at once, marking every stem the
/// window attests. One word scan instead of one per stem.
fn window_cover(win: &[u8], want: &[&str], found: &mut [bool]) {
    let mut left = found.iter().filter(|f| !**f).count();
    let mut i = 0usize;
    while i < win.len() && left > 0 {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let t = token::py_token_stem(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && token::stem_same(stem, &t) {
                        found[j] = true;
                        left -= 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Collect the bridge candidates of one window: stems of letter-led runs that
/// are capitalized or carry a digit. Such a run is an entity, a name or a
/// code - the kind of term that can relate two spans - while an ordinary
/// lowercase word is too weak a link without a document-frequency check.
fn window_keys(win: &[u8], keys: &mut HashSet<String>) {
    let mut i = 0usize;
    while i < win.len() {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 3 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let capital = w.as_bytes()[0].is_ascii_uppercase();
                let code = w.bytes().any(|b| b.is_ascii_digit());
                if capital || code {
                    keys.insert(token::py_token_stem(&w.to_ascii_lowercase()));
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Scan one span exactly like `windowed_join`, but report which wanted stems
/// are attested in some window and the bridge candidates of windows that
/// carry a wanted stem. A bridge is only kept when it shares a window with a
/// wanted stem, so a long section cannot link two words it mentions pages
/// apart.
fn scan_span(text: &str, want: &[&str]) -> (Vec<bool>, HashSet<String>) {
    let b = text.as_bytes();
    let mut found = vec![false; want.len()];
    let mut keys: HashSet<String> = HashSet::new();
    if b.is_empty() { return (found, keys); }
    let window = if b.len() <= JOIN_SECTION_MAX { b.len() } else { JOIN_WINDOW };
    let step = window.saturating_sub(JOIN_OVERLAP).max(1);
    let mut start = 0usize;
    loop {
        let end = (start + window).min(b.len());
        let win = &b[start..end];
        let mut local = vec![false; want.len()];
        window_cover(win, want, &mut local);
        if local.iter().any(|f| *f) {
            for (i, f) in local.iter().enumerate() {
                if *f { found[i] = true; }
            }
            window_keys(win, &mut keys);
        }
        if end == b.len() { break; }
        start += step;
    }
    (found, keys)
}

/// True when every span in `set` is in one component of the span graph whose
/// edges are shared bridge stems: the evidence is a chain, not a bag.
fn spans_connected(spans: &[MultiJoinSpan], set: &[usize]) -> bool {
    if set.len() <= 1 { return true; }
    let mut seen = vec![false; set.len()];
    seen[0] = true;
    let mut stack = vec![0usize];
    while let Some(x) = stack.pop() {
        for y in 0..set.len() {
            if seen[y] { continue; }
            if spans[set[x]].bridges.iter().any(|k| spans[set[y]].bridges.contains(k)) {
                seen[y] = true;
                stack.push(y);
            }
        }
    }
    seen.iter().all(|s| *s)
}

/// Common words never bridge two spans, in the stem form `scan_span` sees.
fn is_bridge_stop(stem: &str) -> bool {
    static STOP: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
    const WORDS: &[&str] = &[
        "the", "and", "for", "with", "this", "that", "these", "those", "from",
        "into", "onto", "over", "under", "between", "after", "before",
        "during", "while", "when", "where", "which", "who", "whom", "whose",
        "what", "why", "how", "is", "are", "was", "were", "be", "been",
        "being", "has", "have", "had", "do", "does", "did", "done", "not",
        "no", "yes", "but", "or", "if", "then", "than", "so", "such", "some",
        "any", "all", "each", "every", "both", "more", "most", "other",
        "another", "same", "own", "only", "also", "just", "very", "can",
        "could", "may", "might", "must", "shall", "should", "will", "would",
        "one", "two", "three", "first", "second", "next", "last", "new",
        "old", "per", "via", "its", "it", "he", "she", "they", "them",
        "their", "there", "here", "his", "her", "him", "we", "you", "your",
        "our", "us", "i", "a", "an", "of", "in", "on", "at", "to", "by", "as",
    ];
    let set = STOP.get_or_init(|| WORDS.iter().map(|w| token::py_stem5(w)).collect());
    set.contains(stem)
}

/// Call `f` with every ASCII letter run of two or more, lowercased and
/// `py_stem5`-stemmed: the Python word rule shared by the join and the count.
fn scan_words(buf: &[u8], mut f: impl FnMut(String)) {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i].is_ascii_alphabetic() {
            let s = i;
            while i < buf.len() && buf[i].is_ascii_alphabetic() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&buf[s..i]).unwrap_or("");
                f(token::py_stem5(&w.to_ascii_lowercase()));
            }
        } else {
            i += 1;
        }
    }
}

/// Mark wanted stems found in one buffer under the Python count rule: ASCII
/// letter runs of two or more, lowercased and `py_stem5`-stemmed, matched by
/// EXACT equality (the count uses a set, unlike the join's trailing-e rule).
/// Returns early once every wanted stem is found.
fn scan_stem_cover(buf: &[u8], want: &[&str], found: &mut [bool]) {
    let mut left = found.iter().filter(|f| !**f).count();
    let mut i = 0usize;
    while i < buf.len() && left > 0 {
        if buf[i].is_ascii_alphabetic() {
            let s = i;
            while i < buf.len() && buf[i].is_ascii_alphabetic() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&buf[s..i]).unwrap_or("");
                let t = token::py_stem5(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && t == *stem {
                        found[j] = true;
                        left -= 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-organ-test-{}-{}-{}",
            std::process::id(), name,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }
    fn put(dir: &Path, name: &str, content: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, content).unwrap();
        p
    }
    fn meta_tuples(docs: &[DocMeta]) -> Vec<(String, u32, u64, u64)> {
        docs.iter().map(|m| (m.id.clone(), m.version, m.len, m.fingerprint)).collect()
    }
    // independent of the `latest` index: fold every stored version
    fn brute_latest(arch: &Archive) -> Vec<DocMeta> {
        let mut latest: HashMap<String, DocMeta> = HashMap::new();
        for m in arch.versions.values() {
            match latest.get(&m.id) {
                Some(e) if e.version >= m.version => {}
                _ => { latest.insert(m.id.clone(), m.clone()); }
            }
        }
        let mut docs: Vec<DocMeta> = latest.into_values().collect();
        docs.sort_by(|a, b| a.id.cmp(&b.id));
        docs
    }
    fn blob_items() -> Vec<IngestBlob> {
        (0..40).map(|i| IngestBlob {
            doc_id: format!("doc{i:02}"),
            data: format!("# Doc {i}\nthe shared phrase needle{i} appears here with body {i}\n").into_bytes(),
            opts: IngestOptions::default(),
        }).collect()
    }

    #[test]
    fn tokenize_unicode_and_ids() {
        let t = tokenize("Café_2026 — Привет, мир! invoice-0042");
        assert!(t.iter().any(|x| x == "café_2026"), "{t:?}");
        assert!(t.iter().any(|x| x == "привет"), "{t:?}");
        assert!(t.iter().any(|x| x == "мир"), "{t:?}");
        assert!(t.iter().any(|x| x == "0042"), "{t:?}");
        let c = tokenize_case("Invoice-0042 ACME");
        assert!(c.iter().any(|x| x == "Invoice"), "{c:?}");
        assert!(c.iter().any(|x| x == "ACME"), "{c:?}");
    }
    #[test]
    fn tokenize_cjk_bigrams() {
        let t = tokenize("日本語のテキストです");
        assert!(t.len() > 2, "{t:?}");
        assert!(t.iter().all(|x| x.chars().count() == 2), "{t:?}");
    }
    #[test]
    fn search_then_fetch_exact_span() {
        let base = tmpdir("fetch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest(&src.join("guide.md"), None).unwrap();
        let hits = arch.search("plumber charge dollars", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.section, "Beta", "{hits:?}");
        let bytes = arch.fetch(&hits[0].source).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("plumber charge is 42 dollars"), "{text}");
        let stored = std::fs::read(root.join("documents/guide.v1.bin")).unwrap();
        assert_eq!(&stored[hits[0].source.start as usize..hits[0].source.end as usize], &bytes[..]);
    }
    #[test]
    fn section_bm25_boosts_heading_field() {
        let base = tmpdir("section-field");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // Same body evidence, but only alpha carries the query term in its
        // section path: the heading field must put alpha first.
        put(&src, "alpha.md", "# Widget\nThe procedure is described here for operators.\n");
        put(&src, "beta.md", "# Procedure\nThe widget is described here for operators.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("alpha.md"), None).unwrap();
        arch.ingest(&src.join("beta.md"), None).unwrap();
        let hits = arch.search("widget", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "alpha", "{hits:?}");
    }
    #[test]
    fn section_scores_aggregate_to_doc_by_max() {
        let base = tmpdir("section-max");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // spread has two sections with one needle each; dense has one section
        // with three. Sum aggregation could favour spread, max must not.
        put(&src, "spread.md", "# One\nneedle here\n# Two\nneedle here\n");
        put(&src, "dense.md", "# All\nneedle needle needle here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("spread.md"), None).unwrap();
        arch.ingest(&src.join("dense.md"), None).unwrap();
        let hits = arch.search("needle", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "dense", "{hits:?}");
    }
    #[test]
    fn join_on_record_trailing_e_variant() {
        let base = tmpdir("join-e");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // 'leaves' stems to 'leav'; a question that says 'leave' must still join.
        put(&src, "harbour.md", "# Harbour\nwhen the harbour master leaves, the relief team takes over\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("harbour.md"), None).unwrap();
        assert!(arch.join_on_record(&["harbo".into(), "leave".into()]));
        assert!(!arch.join_on_record(&["harbo".into(), "plumb".into()]));
    }
    #[test]
    fn join_sees_terms_interned_after_the_stem_map_was_built() {
        // The stem map used to be a OnceLock built from the vocabulary at the
        // first join and never invalidated: a daemon that ingested after
        // answering one join could not attest any new word. Warm the map,
        // ingest a document with a term it has never seen, join again.
        let dir = tmpdir("stem-invalidate");
        let mut a = Archive::create(&dir).unwrap();
        a.ingest(&put(&dir, "a.md", "harbor notes about docking\n"), Some("a")).unwrap();
        assert!(a.join_on_record(&["harbo".into()]));
        a.ingest(&put(&dir, "b.md", "quokka sighting near the pier\n"), Some("b")).unwrap();
        assert!(a.join_on_record(&["quokk".into()]),
                "join must see terms interned after the map was built");
    }

    #[test]
    fn join_on_record_needs_one_window() {
        let base = tmpdir("join-window");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut body = String::from("# Long\nharbour ");
        // Past JOIN_SECTION_MAX: a long section is still scanned in strict
        // windows, so two words far apart in a 400 KB log do not join.
        for _ in 0..12000 { body.push_str("dummy "); }
        body.push_str("leave\n");
        put(&src, "long.md", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("long.md"), None).unwrap();
        // both words are in the section, but not in the same join window
        assert!(!arch.join_on_record(&["harbo".into(), "leave".into()]));
    }
    #[test]
    fn join_on_record_window_boundary_does_not_split_a_line() {
        let base = tmpdir("join-boundary");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // 'harbour' ends just past a 4096-byte cut and 'leave' starts after it:
        // two overlapping windows must still see them together.
        let mut body = String::from("# Long\n");
        body.push_str(&"x".repeat(4090 - body.len()));
        body.push_str(" harbour leave ");
        body.push_str(&"y ".repeat(40000));
        put(&src, "log.md", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("log.md"), None).unwrap();
        assert!(arch.join_on_record(&["harbo".into(), "leave".into()]));
    }
    #[test]
    fn join_on_record_small_section_is_one_unit() {
        let base = tmpdir("join-unit");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // A table header and its row are one record even 5 KB apart: the
        // section is small enough to be a unit, so the join holds.
        let mut body = String::from("# Ledger\nrow,item,amount\n");
        for i in 0..200 { body.push_str(&format!("{i},ordinary item,{i}\n")); }
        body.push_str("1150,zircon widget,7341\n");
        put(&src, "ledger.csv", &body);
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("ledger.csv"), None).unwrap();
        assert!(body.len() > JOIN_WINDOW);
        assert!(arch.join_on_record(&["amoun".into(), "widge".into(),
                                      "zirco".into()]));
    }
    /// The Python count rule, transcribed: per span (header line + section
    /// bytes), the set of `[A-Za-z]{2,}` runs stemmed by `py_stem5`, and the
    /// span counts when it covers every wanted stem exactly.
    fn py_count_reference(arch: &Archive, stems: &[String],
                          headers: &HashMap<String, String>,
                          scope: Option<&HashSet<String>>) -> usize {
        let want: HashSet<&str> = stems.iter().map(|s| s.as_str()).collect();
        let mut n = 0;
        for r in arch.sections() {
            if let Some(sc) = scope {
                if !sc.contains(&r.doc_id) { continue; }
            }
            let mut text = headers.get(&r.doc_id).cloned().unwrap_or_default();
            text.push_str(&String::from_utf8_lossy(&arch.fetch(&r).unwrap()));
            let b = text.as_bytes();
            let mut have: HashSet<String> = HashSet::new();
            let mut i = 0;
            while i < b.len() {
                if b[i].is_ascii_alphabetic() {
                    let s = i;
                    while i < b.len() && b[i].is_ascii_alphabetic() { i += 1; }
                    if i - s >= 2 {
                        have.insert(token::py_stem5(
                            &std::str::from_utf8(&b[s..i]).unwrap().to_ascii_lowercase()));
                    }
                } else { i += 1; }
            }
            if want.iter().all(|w| have.contains(*w)) { n += 1; }
        }
        n
    }
    #[test]
    fn join_multi_connects_documents_through_a_bridge() {
        let base = tmpdir("multi-join");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "owner.md", "# Owner brief\nVega is the owner of Halcyon.\n");
        put(&src, "project.md", "# Project page\nThe launch window for Halcyon is 14/03/27.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("owner.md"), None).unwrap();
        arch.ingest(&src.join("project.md"), None).unwrap();
        let stems: Vec<String> = ["vega", "launch", "window"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(mj.joined, "{}", mj.to_json());
        let docs: Vec<&str> = mj.spans.iter()
            .map(|s| s.source.doc_id.as_str()).collect();
        assert!(docs.contains(&"owner") && docs.contains(&"project"), "{docs:?}");
        assert!(mj.spans.iter().all(|s| !s.stems.is_empty()));
        assert!(mj.to_json().contains("\"join\":true"));
    }

    #[test]
    fn join_multi_refuses_spans_without_a_bridge() {
        let base = tmpdir("multi-nobridge");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "plumber.md", "# Job\nThe plumber fixed the sink.\n");
        put(&src, "flight.md", "# Travel\nThe flight leaves at noon.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("plumber.md"), None).unwrap();
        arch.ingest(&src.join("flight.md"), None).unwrap();
        let stems: Vec<String> = ["plumber", "flight"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(!mj.joined, "{}", mj.to_json());
        assert!(mj.disconnected.len() >= 2, "{:?}", mj.disconnected);
    }

    #[test]
    fn join_multi_reports_a_missing_stem() {
        let base = tmpdir("multi-missing");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "note.md", "# Note\nharbour light\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("note.md"), None).unwrap();
        let stems: Vec<String> = ["harbour", "quokka"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(!mj.joined);
        assert!(mj.missing.contains(&token::py_token_stem("quokka")), "{:?}", mj.missing);
    }

    #[test]
    fn join_multi_follows_a_three_document_chain() {
        let base = tmpdir("multi-chain");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# People\nOkafor leads the Meridian programme.\n");
        put(&src, "b.md", "# Programme\nThe Meridian programme uses the Halcyon vault.\n");
        put(&src, "c.md", "# Vault\nThe Halcyon vault inspection is due 14/09/27.\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md", "c.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let stems: Vec<String> = ["okafor", "inspection", "vault"].iter()
            .map(|w| token::py_token_stem(w)).collect();
        let mj = arch.join_multi(&stems);
        assert!(mj.joined, "{}", mj.to_json());
        let docs: Vec<&str> = mj.spans.iter()
            .map(|s| s.source.doc_id.as_str()).collect();
        assert!(docs.contains(&"a") && docs.contains(&"c"), "{docs:?}");
    }

    #[test]
    fn join_spans_sees_headers_scope_and_section_bounds() {
        let base = tmpdir("join-spans");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        // two short sections: "harbour" in the first, "leave" in the second.
        // They are close in the file, but a span is one section, so no join.
        put(&src, "a.md", "# One\nharbour lights\n# Two\nleave the dock\n");
        put(&src, "b.md", "# Three\noak shelves\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("a".into(), "### a.md (text)\n".into());
        headers.insert("b".into(), "### Plumber Notes.md (text)\n".into());
        // cross-section is not a join: the window never spans two sections
        assert!(!arch.join_on_record_spans(&["harbo".into(), "leave".into()], &headers, None));
        // same-section still joins
        assert!(arch.join_on_record_spans(&["harbo".into(), "light".into()], &headers, None));
        // header-only stem: "plumber" is in b's header line, not in its body
        assert!(arch.join_on_record_spans(&["plumb".into(), "dock".into()], &headers, None) == false);
        assert!(arch.join_on_record_spans(&["plumb".into()], &headers, None));
        assert!(!arch.join_on_record(&["plumb".into()]));
        // doc scope: the b-doc stem is out of scope when only a is allowed
        let scope: HashSet<String> = ["a".to_string()].into_iter().collect();
        assert!(!arch.join_on_record_spans(&["plumb".into()], &headers, Some(&scope)));
        assert!(arch.join_on_record_spans(&["harbo".into()], &headers, Some(&scope)));
    }
    #[test]
    fn count_spans_matches_the_python_rule() {
        let base = tmpdir("count-spans");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        put(&src, "other.md", "# Delta\nanother document about oak shelves\n# Epsilon\nclosing section\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["guide.md", "other.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("guide".into(), "### Guide Notes.md (text)\n".into());
        headers.insert("other".into(), "### other.md (code)\n".into());
        let cases: Vec<Vec<String>> = vec![
            vec!["plumb".into(), "charg".into()],
            vec!["cloth".into()],
            vec!["oak".into()],
            vec!["text".into()],
            vec!["guide".into()],          // header-only stem
            vec!["md".into()],             // header-only, both docs
            vec!["zzzzz".into()],
            vec!["shelv".into(), "oak".into()],
        ];
        for stems in &cases {
            assert_eq!(arch.count_spans(stems, &headers, None),
                       py_count_reference(&arch, stems, &headers, None), "{stems:?}");
        }
        let scope: HashSet<String> = ["guide".to_string()].into_iter().collect();
        for stems in &cases {
            assert_eq!(arch.count_spans(stems, &headers, Some(&scope)),
                       py_count_reference(&arch, stems, &headers, Some(&scope)), "{stems:?}");
        }
    }
    #[test]
    fn join_on_record_sees_file_header() {
        let base = tmpdir("join-header");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "orbital.md", "# Notes\nharbour master leaves\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("orbital.md"), None).unwrap();
        // 'orbital' appears only in the synthetic '### orbital (text)' line
        assert!(arch.join_on_record(&["harbo".into(), "orbit".into()]));
    }
    #[test]
    fn exact_number_disambiguates() {
        let base = tmpdir("exact");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# Invoices\ninvoice 0042 total 100 dollars for paper\n");
        put(&src, "b.md", "# Invoices\ninvoice 0043 total 100 dollars for paper\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["a.md", "b.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("invoice 0042", 5);
        assert_eq!(hits[0].source.doc_id, "a");
    }
    #[test]
    fn paraphrase_shared_terms_rank_first() {
        let base = tmpdir("para");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "supplier.md", "# Supplier terms\nwhen a supplier delivers late, the contract penalty applies per day of delay in delivery\n");
        put(&src, "cooking.md", "# Cooking\nsimmer the sauce for twenty minutes and season with thyme\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["supplier.md", "cooking.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("supplier late delivery penalty", 5);
        assert_eq!(hits[0].source.doc_id, "supplier");
    }
    #[test]
    fn versioning_keeps_old_bytes_fetchable() {
        let base = tmpdir("version");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "note.md", "# Note\noriginal walnut shelf plan\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m1 = arch.ingest(&f, None).unwrap();
        assert_eq!(m1.version, 1);
        std::fs::write(&f, "# Note\nrevised oak shelf plan\n").unwrap();
        let m2 = arch.ingest(&f, None).unwrap();
        assert_eq!(m2.version, 2);
        let hits = arch.search("oak shelf", 5);
        assert_eq!(hits[0].source.version, 2);
        let old = SourceRef { doc_id: "note".into(), version: 1, start: 0, end: m1.len, section: String::new() };
        let bytes = arch.fetch(&old).unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("walnut"));
        assert!(arch.fetch(&SourceRef { version: 99, ..old }).is_err());
    }
    #[test]
    fn fetch_many_matches_fetch_in_input_order() {
        let base = tmpdir("fetchmany");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "guide.md", "# Alpha\nplain intro text here\n# Beta\nthe plumber charge is 42 dollars\n# Gamma\nunrelated closing words\n");
        put(&src, "other.md", "# Delta\nanother document about oak shelves\n# Epsilon\nclosing section\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["guide.md", "other.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        // interleave the two documents (so one handle per doc is reused across
        // the other doc's ranges) and repeat a range: order and content must
        // still match fetch one-for-one
        let sections = arch.sections();
        let guide: Vec<SourceRef> = sections.iter().filter(|r| r.doc_id == "guide").cloned().collect();
        let other: Vec<SourceRef> = sections.iter().filter(|r| r.doc_id == "other").cloned().collect();
        assert!(guide.len() > 1 && !other.is_empty());
        let mut refs: Vec<SourceRef> = Vec::new();
        for i in 0..guide.len().max(other.len()) {
            if let Some(r) = guide.get(i) { refs.push(r.clone()); }
            if let Some(r) = other.get(i) { refs.push(r.clone()); }
        }
        refs.push(guide[0].clone());
        // an empty range is valid and reads no bytes
        refs.push(SourceRef { start: guide[0].start, end: guide[0].start, ..guide[0].clone() });
        let many = arch.fetch_many(&refs).unwrap();
        assert_eq!(many.len(), refs.len());
        for (r, got) in refs.iter().zip(&many) {
            assert_eq!(got, &arch.fetch(r).unwrap(), "{r:?}");
        }
        assert!(many.last().unwrap().is_empty());
        assert!(arch.fetch_many(&[]).unwrap().is_empty());
        // identical validation/errors as the single fetch
        let bad = SourceRef { doc_id: "guide".into(), version: 1, start: 0, end: u64::MAX, section: String::new() };
        assert_eq!(arch.fetch_many(std::slice::from_ref(&bad)).unwrap_err().to_string(),
                   arch.fetch(&bad).unwrap_err().to_string());
        let missing = SourceRef { version: 99, ..refs[0].clone() };
        assert_eq!(arch.fetch_many(std::slice::from_ref(&missing)).unwrap_err().to_string(),
                   arch.fetch(&missing).unwrap_err().to_string());
    }
    #[test]
    fn ingest_many_versions_and_latest_index_stay_in_step() {
        let base = tmpdir("ingestmany");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let a = put(&src, "a.md", "# A\nfirst version of alpha\n");
        let b = put(&src, "b.md", "# B\nanother document entirely\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let opts = IngestOptions::default();
        let first = arch.ingest_many(&[
            IngestItem::new(a.clone(), None, opts.clone()),
            IngestItem::new(b.clone(), None, opts.clone()),
        ]).unwrap();
        assert_eq!(first.iter().map(|m| m.version).collect::<Vec<_>>(), vec![1, 1]);
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // one changed file sends the batch down the serial path: the changed
        // doc bumps, the untouched one still dedups to its existing version
        std::fs::write(&a, "# A\nsecond version of alpha changed\n").unwrap();
        let second = arch.ingest_many(&[
            IngestItem::new(a.clone(), None, opts.clone()),
            IngestItem::new(b.clone(), None, opts),
        ]).unwrap();
        assert_eq!(second[0].version, 2);
        assert_eq!(second[1].version, 1);
        assert_eq!(arch.next_version("a"), 3);
        assert_eq!(arch.latest_of("b").map(|m| m.version), Some(1));
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // the rebuilt index on reopen agrees with the manifest fold
        let arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
        assert_eq!(arch2.next_version("a"), 3);
    }
    #[test]
    fn abstains_when_nothing_matches() {
        let base = tmpdir("abstain");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "plain.md", "# Plain\nordinary gardening notes about tomato seedlings\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("plain.md"), None).unwrap();
        assert!(arch.search("zxqwv blorp", 5).is_empty());
        assert!(arch.search("", 5).is_empty());
        assert!(arch.search("gardening", 0).is_empty());
    }
    #[test]
    fn japanese_query_finds_japanese_doc() {
        let base = tmpdir("jp");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "jp.md", "# 手順\n請求書の合計金額は四十二ドルです\n");
        put(&src, "en.md", "# Steps\nthe invoice total is forty two dollars\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["jp.md", "en.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("請求書の合計", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "jp");
    }
    #[test]
    fn segment_tokens_do_not_leak_across_sections_in_one_tile() {
        let base = tmpdir("segment");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "d.md", "# Alpha\ncommon shared words here\n# Beta\nquixotic zebra lantern\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        let hits = arch.search("quixotic zebra lantern", 5);
        assert_eq!(hits[0].source.section, "Beta", "{hits:?}");
        let beta_score = hits[0].score;
        let alpha_score = hits.iter().find(|h| h.source.section == "Alpha").map(|h| h.score);
        assert!(alpha_score.map_or(true, |s| s < beta_score), "{hits:?}");
    }
    #[test]
    fn replaced_version_drops_stale_tokens() {
        let base = tmpdir("stale");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "n.md", "# N\nwalnut shelf plan\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&f, None).unwrap();
        assert!(!arch.search("walnut", 5).is_empty());
        std::fs::write(&f, "# N\noak shelf plan\n").unwrap();
        arch.ingest(&f, None).unwrap();
        assert!(arch.search("walnut", 5).is_empty(), "v1 token leaked");
        assert!(!arch.search("oak", 5).is_empty());
    }
    #[test]
    fn fetch_bounds_are_checked() {
        let base = tmpdir("bounds");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "b.md", "# B\nshort body\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m = arch.ingest(&src.join("b.md"), None).unwrap();
        let r = SourceRef { doc_id: "b".into(), version: 1, start: 0, end: m.len, section: String::new() };
        assert!(arch.fetch(&r).is_ok());
        assert!(arch.fetch(&SourceRef { start: 5, end: 2, ..r.clone() }).is_err());
        assert!(arch.fetch(&SourceRef { end: m.len + 1, ..r.clone() }).is_err());
        assert!(arch.fetch(&SourceRef { doc_id: "nope".into(), ..r }).is_err());
    }
    #[test]
    fn empty_and_headingless_docs() {
        let base = tmpdir("empty");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "empty.md", "");
        put(&src, "plain.md", "just some plain words without headings at all\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let me = arch.ingest(&src.join("empty.md"), None).unwrap();
        assert_eq!(me.len, 0);
        arch.ingest(&src.join("plain.md"), None).unwrap();
        let hits = arch.search("plain words headings", 5);
        assert_eq!(hits[0].source.doc_id, "plain");
        assert_eq!(hits[0].source.section, "");
        assert_eq!(hits[0].source.start, 0);
        let r = SourceRef { doc_id: "empty".into(), version: 1, start: 0, end: 0, section: String::new() };
        assert_eq!(arch.fetch(&r).unwrap().len(), 0);
    }
    #[test]
    fn binary_bytes_survive_and_ascii_still_indexes() {
        let base = tmpdir("binary");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut bytes = vec![0xff, 0xfe, 0x00, 0x01];
        bytes.extend_from_slice(b"# Bin\nneedleword in binary company\n");
        bytes.extend_from_slice(&[0x80, 0x81, 0xff]);
        let p = src.join("bin.md");
        std::fs::write(&p, &bytes).unwrap();
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&p, None).unwrap();
        let hits = arch.search("needleword binary", 5);
        assert_eq!(hits[0].source.doc_id, "bin");
        let fetched = arch.fetch(&hits[0].source).unwrap();
        assert_eq!(&fetched[..], &bytes[hits[0].source.start as usize..hits[0].source.end as usize][..]);
    }
    #[test]
    fn corrupt_manifest_and_missing_file_fail_loudly() {
        let base = tmpdir("corrupt");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "ok.md", "# Ok\nsome words here\n");
        let root = base.join("archive");
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("ok.md"), None).unwrap();
        }
        std::fs::remove_file(root.join("documents/ok.v1.bin")).unwrap();
        let e = Archive::open(&root).err().expect("open must fail");
        assert!(e.to_string().contains("ok.v1.bin"), "{e}");
        std::fs::write(root.join("documents/ok.v1.bin"), b"# Ok\nsome words here\n").unwrap();
        std::fs::write(root.join("manifest.tsv"), "garbage line\n").unwrap();
        assert!(Archive::open(&root).is_err());
    }
    #[test]
    fn duplicate_docs_both_retrievable() {
        let base = tmpdir("dup");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "one.md", "# Same\nidentical lantern harbour text\n");
        put(&src, "two.md", "# Same\nidentical lantern harbour text\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["one.md", "two.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("identical lantern harbour", 5);
        let ids: Vec<&str> = hits.iter().map(|h| h.source.doc_id.as_str()).collect();
        assert!(ids.contains(&"one") && ids.contains(&"two"), "{hits:?}");
    }
    #[test]
    fn decomposed_unicode_unifies() {
        let nfd = "cafe\u{301}";
        assert_eq!(tokenize(nfd), tokenize("café"));
        assert!(tokenize("café").contains(&"café".to_string()));
    }
    #[test]
    fn reopen_rebuilds_indexes_from_disk() {
        let base = tmpdir("reopen");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "keep.md", "# Keep\npersistent harbour ferry timetable\n");
        let root = base.join("archive");
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("keep.md"), None).unwrap();
        }
        let arch = Archive::open(&root).unwrap();
        let hits = arch.search("harbour ferry timetable", 5);
        assert_eq!(hits[0].source.doc_id, "keep");
        let (docs, sections, tiles, key_bytes) = arch.stats();
        assert_eq!(docs, 1);
        assert!(sections >= 1 && tiles >= 1);
        assert_eq!(key_bytes, tiles * DIM);
    }
    #[test]
    fn persisted_sidecar_reopen_and_rebuild_equality() {
        let base = tmpdir("sidecar");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "keep.md", "# Keep\npersistent harbour ferry timetable departs dawn\n");
        let root = base.join("archive");
        let first_top;
        {
            let mut arch = Archive::create(&root).unwrap();
            arch.ingest(&src.join("keep.md"), None).unwrap();
            first_top = arch.search("harbour ferry timetable", 5)[0].source.clone();
            assert!(root.join("index").read_dir().unwrap().count() > 0);
        }
        // sidecar fast path
        let arch2 = Archive::open(&root).unwrap();
        assert_eq!(arch2.search("harbour ferry timetable", 5)[0].source, first_top);
        drop(arch2);
        // delete sidecars: rebuild must reproduce identical hits
        std::fs::remove_dir_all(root.join("index")).unwrap();
        let arch3 = Archive::open(&root).unwrap();
        assert_eq!(arch3.search("harbour ferry timetable", 5)[0].source, first_top);
    }
    #[test]
    fn delete_removes_search_and_fetch() {
        let base = tmpdir("delete");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "gone.md", "# G\nuniquewalnutgone content here\n");
        put(&src, "stay.md", "# S\nother ordinary content here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&src.join("gone.md"), None).unwrap();
        arch.ingest(&src.join("stay.md"), None).unwrap();
        assert!(!arch.search("uniquewalnutgone", 5).is_empty());
        assert_eq!(arch.delete("gone").unwrap(), 1);
        assert!(arch.search("uniquewalnutgone", 5).is_empty());
        let r = SourceRef { doc_id: "gone".into(), version: 1, start: 0, end: 10, section: String::new() };
        assert!(arch.fetch(&r).is_err());
        assert!(arch.delete("gone").is_err());
        // persists across reopen
        let arch2 = Archive::open(arch.root.as_path()).unwrap();
        assert!(arch2.search("uniquewalnutgone", 5).is_empty());
    }
    #[test]
    fn scope_collection_owner_tag_filters() {
        let base = tmpdir("scope");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "a.md", "# A\nshared lantern words everywhere\n");
        put(&src, "b.md", "# B\nshared lantern words everywhere\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest_with(&src.join("a.md"), None, &IngestOptions { collection: "finance".into(), owner: "alice".into(), tags: vec!["q1".into()] }).unwrap();
        arch.ingest_with(&src.join("b.md"), None, &IngestOptions { collection: "ops".into(), owner: "bob".into(), tags: vec!["q2".into()] }).unwrap();
        let q = Query::parse("collection:finance lantern");
        let hits = arch.search_query(&q, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source.doc_id, "a");
        let q2 = Query::parse("owner:bob lantern");
        assert_eq!(arch.search_query(&q2, 5)[0].source.doc_id, "b");
        let q3 = Query::parse("tag:q1 lantern");
        assert_eq!(arch.search_query(&q3, 5)[0].source.doc_id, "a");
        let q4 = Query::parse("collection:nope lantern");
        assert!(arch.search_query(&q4, 5).is_empty());
    }
    #[test]
    fn filename_field_channel_finds_doc() {
        let base = tmpdir("field");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "harbour.md", "# Tides\nferries leave at dawn from north pier\n");
        put(&src, "plain.md", "# Notes\nordinary gardening remarks about seedlings\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["harbour.md", "plain.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("harbour", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source.doc_id, "harbour", "{hits:?}");
        assert!(hits[0].channels.contains(&"field".to_string()), "{hits:?}");
    }
    #[test]
    fn stemming_search_finds_inflection() {
        let base = tmpdir("stemsearch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "fix.md", "# Jobs\npaint the fence and fix the gate hinge\n");
        put(&src, "cook.md", "# Food\nsimmer sauce gently with herbs and thyme\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["fix.md", "cook.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("painting fence", 5);
        assert_eq!(hits[0].source.doc_id, "fix", "{hits:?}");
    }
    #[test]
    fn date_channel_disambiguates() {
        let base = tmpdir("dates");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "old.md", "# Invoice\ninvoice total 100 dollars issued 2025-03-04 for paper\n");
        put(&src, "new.md", "# Invoice\ninvoice total 100 dollars issued 2026-03-04 for paper\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        for n in ["old.md", "new.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        let hits = arch.search("invoice 2026-03-04", 5);
        assert_eq!(hits[0].source.doc_id, "new", "{hits:?}");
        assert!(hits[0].channels.contains(&"date".to_string()), "{hits:?}");
        let q = Query::parse("after:2026-01-01 invoice total");
        let hits2 = arch.search_query(&q, 5);
        assert!(hits2.iter().all(|h| h.source.doc_id == "new"), "{hits2:?}");
    }
    #[test]
    fn router_finds_needle_shard() {
        let base = tmpdir("router");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let mut arch = Archive::create_with_shards(&base.join("archive"), 4).unwrap();
        for i in 0..12 {
            let needle = if i == 7 { "\n# Needle\nthe timetable departs at dawn from pier nine\n" } else { "" };
            let p = put(&src, &format!("doc{i:02}.md"),
                &format!("# Doc {i}\nordinary shared words alpha beta gamma delta epsilon zeta{needle}\n"));
            arch.ingest(&p, None).unwrap();
        }
        let routed = arch.search_routed("timetable dawn pier", 3, 2);
        assert!(!routed.is_empty(), "router missed needle");
        assert_eq!(routed[0].source.doc_id, "doc07", "{routed:?}");
    }
    #[test]
    fn query_parse_prefixes() {
        let q = Query::parse("collection:finance tag:q1 owner:alice after:2026-01-01 supplier penalty");
        assert_eq!(q.text, "supplier penalty");
        assert_eq!(q.scope.collections, vec!["finance".to_string()]);
        assert_eq!(q.scope.tags_any, vec!["q1".to_string()]);
        assert_eq!(q.scope.after.as_deref(), Some("2026-01-01"));
    }
    #[test]
    fn ingest_same_content_dedups_version() {
        let base = tmpdir("dedup");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "d.md", "# D
same content every time here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let m1 = arch.ingest(&f, None).unwrap();
        let m2 = arch.ingest(&f, None).unwrap();
        assert_eq!(m1.version, 1);
        assert_eq!(m2.version, 1, "identical re-ingest must not bump version");
        std::fs::write(&f, "# D\nchanged content now here ok\n").unwrap();
        let m3 = arch.ingest(&f, None).unwrap();
        assert_eq!(m3.version, 2);
    }
    #[test]
    fn sheet_ingest_find_and_ops_via_archive() {
        let base = tmpdir("sheetarch");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "sales.csv", "Region,Revenue\nNorth,100\nSouth,50\nNorth,25\n");
        put(&src, "notes.md", "# Notes\nquarterly sales discussion meeting\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest_sheet(&src.join("sales.csv"), None, &IngestOptions::default()).unwrap();
        arch.ingest(&src.join("notes.md"), None).unwrap();
        let tabs = arch.find_tables("Revenue Region North", 5);
        assert!(!tabs.is_empty(), "find_tables empty");
        assert_eq!(tabs[0].doc_id, "sales");
        let wb = arch.load_sheet("sales").unwrap();
        let table = sheet::infer_table(&wb.sheets[0], "sales");
        let data = sheet::TableData::from_sheet(&wb.sheets[0], &table);
        let (total, meta) = sheet::sum_col(&data, "Revenue");
        assert_eq!(total, 175.0);
        assert!(meta.complete_population);
        assert!(arch.verify_ref(&SourceRef { doc_id: "sales".into(), version: 1, start: 0, end: 10, section: String::new() }).is_ok());
        // reopen: sheets reload from sidecar files
        let arch2 = Archive::open(arch.root.as_path()).unwrap();
        assert!(arch2.load_sheet("sales").is_some());
        assert!(!arch2.find_tables("Revenue", 5).is_empty());
    }
    #[test]
    fn learned_selector_channel_after_training() {
        let base = tmpdir("learned");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "cars.md", "# Vehicles\nthe car cost value is high this year\n");
        put(&src, "bikes.md", "# Cycles\nthe bicycle wheel spokes are thin\n");
        put(&src, "fees.md", "# Billing\nthe charge total sum is due now\n");
        put(&src, "recipes.md", "# Food\nthe recipe flour sugar needs mixing\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        for n in ["cars.md", "bikes.md", "fees.md", "recipes.md"] { arch.ingest(&src.join(n), None).unwrap(); }
        assert!(arch.search("automobile fee", 5).iter().all(|h| !h.channels.contains(&"learned".to_string())));
        let pairs = base.join("pairs.tsv");
        std::fs::write(&pairs,
            "automobile price\tcars\tVehicles\tbikes\tCycles\t2\n\
             automobile rental\tcars\tVehicles\tbikes\tCycles\t2\n\
             fee amount\tfees\tBilling\trecipes\tFood\t2\n\
             fee payment\tfees\tBilling\trecipes\tFood\t2\n\
             car automobile\tcars\tVehicles\tbikes\tCycles\t2\n\
             charge fee\tfees\tBilling\trecipes\tFood\t2\n\
             zxqwv blorp\tbikes\tCycles\t*\t*\t-1\n").unwrap();
        let rep = arch.train_learned(&pairs, 80, 0.08).unwrap();
        assert!(rep.train_acc_after >= 0.99, "{:?}", rep.train_acc_after);
        let hits = arch.search("automobile", 5);
        assert!(hits.iter().any(|h| h.channels.contains(&"learned".to_string())), "{hits:?}");
        assert!(hits.iter().take(2).any(|h| h.source.doc_id == "cars"), "{hits:?}");
        // persists
        let arch2 = Archive::open(&root).unwrap();
        let hits2 = arch2.search("automobile", 5);
        assert!(hits2.iter().any(|h| h.channels.contains(&"learned".to_string())));
        assert!(hits2.iter().any(|h| h.source.doc_id == "cars"));
    }
    #[test]
    fn verify_ref_catches_tampering() {
        let base = tmpdir("verify");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        put(&src, "d.md", "# A\nalpha beta gamma words\n");
        let root = base.join("archive");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        let hit = arch.search("alpha beta", 1)[0].clone();
        assert!(arch.verify_ref(&hit.source).is_ok());
        std::fs::write(root.join("documents/d.v1.bin"), b"# A\ntampered text here!!!\n").unwrap();
        assert!(arch.verify_ref(&hit.source).is_err());
    }

    #[test]
    fn latest_index_matches_bruteforce_across_versions() {
        let base = tmpdir("latestidx");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let f = put(&src, "d.md", "# D\nfirst content version here\n");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        arch.ingest(&f, None).unwrap();
        std::fs::write(&f, "# D\nsecond content version here changed\n").unwrap();
        arch.ingest(&f, None).unwrap();
        arch.ingest(&put(&src, "other.md", "# O\nanother document entirely\n"), None).unwrap();
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));
        assert_eq!(arch.next_version("d"), 3);
        assert_eq!(arch.latest_of("d").map(|m| m.version), Some(2));

        // reopen rebuilds the index from the manifest alone
        let mut arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
        assert_eq!(arch2.next_version("d"), 3);

        // delete drops the id from the index (all its versions go)
        arch2.delete("d").unwrap();
        assert!(arch2.latest_of("d").is_none());
        assert_eq!(arch2.next_version("d"), 1);
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
    }

    #[test]
    fn ingest_blobs_bulk_preserves_order_dedup_and_versions() {
        let base = tmpdir("blobbingest");
        let mut arch = Archive::create(&base.join("archive")).unwrap();
        let expected: Vec<Vec<u8>> = blob_items().into_iter().map(|it| it.data).collect();
        let metas = arch.ingest_blobs(blob_items()).unwrap();
        assert_eq!(metas.len(), expected.len());
        for (i, m) in metas.iter().enumerate() {
            assert_eq!(m.id, format!("doc{i:02}"));
            assert_eq!(m.version, 1);
            let got = arch.fetch(&SourceRef { doc_id: m.id.clone(), version: m.version,
                start: 0, end: m.len, section: String::new() }).unwrap();
            assert_eq!(got, expected[i]);
        }
        assert_eq!(arch.versions.len(), expected.len());
        assert_eq!(arch.latest.len(), expected.len());
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // identical batch: fingerprint dedup returns the same versions
        let again = arch.ingest_blobs(blob_items()).unwrap();
        assert!(again.iter().all(|m| m.version == 1));
        assert_eq!(arch.versions.len(), expected.len());

        // changed content for one id: serial fallback bumps only that doc
        let changed = vec![IngestBlob {
            doc_id: "doc07".into(),
            data: b"# Doc 7\ncompletely different replacement body\n".to_vec(),
            opts: IngestOptions::default(),
        }];
        let bumped = arch.ingest_blobs(changed).unwrap();
        assert_eq!(bumped[0].version, 2);
        assert_eq!(arch.next_version("doc07"), 3);
        assert_eq!(arch.latest_of("doc07").map(|m| m.version), Some(2));
        assert_eq!(meta_tuples(&arch.latest_docs()), meta_tuples(&brute_latest(&arch)));

        // retrieval serves the bulk-indexed content
        let hits = arch.search("needle39", 5);
        assert!(hits.iter().any(|h| h.source.doc_id == "doc39"), "{hits:?}");
        // and the index survives a reopen
        let arch2 = Archive::open(&arch.root).unwrap();
        assert_eq!(meta_tuples(&arch2.latest_docs()), meta_tuples(&brute_latest(&arch2)));
    }
    // ------------------------------------------------ segment log / journal

    fn hit_keys(hits: &[Hit]) -> Vec<(String, u64, u64, String)> {
        hits.iter().map(|h| (h.source.doc_id.clone(), h.source.start,
                            h.source.end, h.source.section.clone())).collect()
    }

    fn run_files(root: &Path, si: usize) -> Vec<String> {
        let dir = segment::segment_dir(root, si);
        let mut out: Vec<String> = std::fs::read_dir(dir).map(|rd| rd.flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        out.sort();
        out
    }

    #[test]
    fn segment_replay_reproduces_the_live_index() {
        let base = tmpdir("segreplay");
        let src = base.join("src"); std::fs::create_dir_all(&src).unwrap();
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        for i in 0..20 {
            let text = format!("# Doc {i}\nalpha beta word{i} shared phrase here\n\n## Section {i}\nmore shared text {i}\n");
            let p = put(&src, &format!("d{i:02}.md"), &text);
            a.ingest(&p, None).unwrap();
        }
        let before_hits = hit_keys(&a.search("shared phrase", 10));
        let before_stats = a.stats();
        let before_sections: Vec<_> = a.section_meta();
        // appended runs, not one rewritten shard snapshot per ingest
        assert!(!run_files(&root, 0).is_empty());
        assert!(run_files(&root, 0).iter().all(|f| f.ends_with(".run")), "{:?}", run_files(&root, 0));
        let b = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&b.search("shared phrase", 10)), before_hits);
        assert_eq!(b.stats(), before_stats);
        assert_eq!(b.section_meta(), before_sections);
        assert_eq!(meta_tuples(&b.latest_docs()), meta_tuples(&brute_latest(&b)));
        // and the replayed archive is byte-stable across another reopen
        let c = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&c.search("shared phrase", 10)), before_hits);
    }

    #[test]
    fn replacement_and_delete_survive_reopen() {
        let base = tmpdir("segreplace");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        let p1 = put(&base, "d.md", "# D\noldtoken value one\n");
        a.ingest(&p1, Some("d")).unwrap();
        let p2 = put(&base, "d2.md", "# D\nnewtoken value two\n");
        a.ingest(&p2, Some("d")).unwrap();
        // the replaced version is still stored, but retrieval serves v2 only:
        // no hit may return the old section bytes (a trigram match on the live
        // section is legitimate, the old text is not)
        let stale = |arch: &Archive| -> bool {
            arch.search("oldtoken", 10).iter().any(|h| {
                arch.fetch(&h.source)
                    .map(|b| String::from_utf8_lossy(&b).contains("oldtoken"))
                    .unwrap_or(false)
            })
        };
        assert_eq!(a.latest_of("d").map(|m| m.version), Some(2));
        assert!(!stale(&a));
        assert!(a.search("newtoken", 10).iter().any(|h| h.source.doc_id == "d"));
        let b = Archive::open(&root).unwrap();
        assert!(!stale(&b));
        assert!(b.search("newtoken", 10).iter().any(|h| h.source.doc_id == "d"));
        assert_eq!(b.section_meta().len(), b.sections().len());
        // delete removes every version from retrieval and fetch
        let mut c = b;
        assert_eq!(c.delete("d").unwrap(), 2);
        assert!(c.search("newtoken", 10).iter().all(|h| h.source.doc_id != "d"));
        assert!(c.section_meta().is_empty());
        let d = Archive::open(&root).unwrap();
        assert!(d.search("newtoken", 10).iter().all(|h| h.source.doc_id != "d"));
        assert!(d.sections().is_empty());
        assert!(d.fetch(&SourceRef { doc_id: "d".into(), version: 2, start: 0, end: 1,
            section: String::new() }).is_err());
    }

    #[test]
    fn compaction_reclaims_tombstones_and_keeps_results() {
        let base = tmpdir("segcompact");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        for i in 0..12 {
            let p = put(&base, &format!("d{i}.md"), &format!("# D{i}\nkeep{i} shared word\n"));
            a.ingest(&p, Some(&format!("d{i}"))).unwrap();
            let p2 = put(&base, &format!("d{i}b.md"), &format!("# D{i}\nreplaced{i} shared word\n"));
            a.ingest(&p2, Some(&format!("d{i}"))).unwrap();
        }
        let before = hit_keys(&a.search("shared word", 8));
        a.compact().unwrap();
        assert!(a.shards.iter().all(|sh| sh.dead_count() == 0));
        assert!(!run_files(&root, 0).iter().any(|f| f.ends_with(".run")),
                "{:?}", run_files(&root, 0));
        assert!(run_files(&root, 0).iter().any(|f| f.starts_with("base-")));
        let b = Archive::open(&root).unwrap();
        assert_eq!(hit_keys(&b.search("shared word", 8)), before);
        assert!(b.search("keep3", 10).iter().all(|h| h.source.doc_id != "d3"));
        assert!(b.search("replaced3", 10).iter().any(|h| h.source.doc_id == "d3"));
    }

    #[test]
    fn older_shard_layout_still_reads() {
        // Genuine v8/v9 snapshots (same layout, no turn/speaker fields) are
        // what archives written before this change hold. Write one of each
        // and open it.
        for ver in [8u32, 9] {
            let base = tmpdir(&format!("legacyv{ver}"));
            let root = base.join("archive");
            let mut a = Archive::create(&root).unwrap();
            for i in 0..3 {
                let p = put(&base, &format!("d{i}.md"), &format!("# D{i}\nalpha unique{i} shared\n"));
                a.ingest(&p, Some(&format!("d{i}"))).unwrap();
            }
            let expected = hit_keys(&a.search("alpha shared", 5));
            // A legacy archive has its doc rows in manifest.tsv: checkpoint
            // first, because the journal is what carries them in the new layout.
            a.write_manifest().unwrap();
            let mfp = a.manifest_fp();
            for si in 0..a.shard_count() {
                let sh = &a.shards[si];
                let buf = serialize_shard_ver(sh, mfp, docset_fp(&sh.docs), ver);
                std::fs::write(a.shard_path(si), buf).unwrap();
                let _ = std::fs::remove_dir_all(segment::segment_dir(&root, si));
            }
            let _ = std::fs::remove_file(root.join(segment::JOURNAL_FILE));
            // vocab.log stays: term ids are only meaningful with the vocabulary
            let b = Archive::open(&root).unwrap();
            assert_eq!(hit_keys(&b.search("alpha shared", 5)), expected, "v{ver}");
            assert_eq!(b.stats().0, 3);
            // v10 metadata is absent from an older file, not garbage
            assert!(b.section_meta().iter().all(|m| m.turn == 0 && m.speaker.is_empty()));
        }
    }

    #[test]
    fn torn_journal_tail_is_recovered_on_open() {
        let base = tmpdir("segtorn");
        let root = base.join("archive");
        let mut a = Archive::create(&root).unwrap();
        a.ingest(&put(&base, "a.md", "# A\nalpha text\n"), None).unwrap();
        drop(a);
        let jpath = root.join(segment::JOURNAL_FILE);
        let good = std::fs::metadata(&jpath).unwrap().len();
        {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new().append(true).open(&jpath).unwrap();
            f.write_all(b"DOC\ttorn\t1\t10\t000").unwrap();
        }
        let b = Archive::open(&root).unwrap();
        assert_eq!(b.docs().len(), 1);
        assert_eq!(std::fs::metadata(&jpath).unwrap().len(), good);
        assert!(b.search("alpha", 5).iter().any(|h| h.source.doc_id == "a"));
    }

    #[test]
    fn scoped_search_matches_the_manual_filter() {
        let dir = tmpdir("scopemask");
        let mut a = Archive::create_with_shards(&dir.join("archive"), 8).unwrap();
        for i in 0..12 {
            let opts = IngestOptions { collection: format!("c{}", i % 3),
                owner: format!("o{}", i % 2), tags: vec!["t".into()] };
            let p = put(&dir, &format!("d{i:02}.md"),
                &format!("# D{i}\ncommon topic token{i} dated 2023/0{}/15\n", i % 9 + 1));
            a.ingest_with(&p, Some(&format!("d{i:02}")), &opts).unwrap();
        }
        let coll = QueryScope { collections: vec!["c1".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &coll, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| a.versions[&(h.source.doc_id.clone(), h.source.version)]
            .collection == "c1"), "{hits:?}");
        let owner = QueryScope { owners: vec!["o1".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &owner, a.shard_count());
        assert!(hits.iter().all(|h| a.versions[&(h.source.doc_id.clone(), h.source.version)]
            .owner == "o1"), "{hits:?}");
        // one doc id selects one shard, and nothing else is scored
        let one = QueryScope { doc_ids: vec!["d03".into()], ..Default::default() };
        let hits = a.search_scoped("common topic", 20, &one, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| h.source.doc_id == "d03"), "{hits:?}");
        // a date window keeps only sections whose stored range overlaps it
        let dated = QueryScope { after: Some("2023/05/01".into()),
            before: Some("2023/05/31".into()), ..Default::default() };
        let hits = a.search_scoped("common topic", 40, &dated, a.shard_count());
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| {
            let p = a.doc_path(&h.source.doc_id, h.source.version);
            let b = std::fs::read_to_string(p).unwrap();
            b.contains("2023/05/")
        }), "{hits:?}");
        // no doc in scope: no shard is scored at all
        let none = QueryScope { doc_ids: vec!["absent".into()], ..Default::default() };
        assert!(a.search_scoped("common topic", 20, &none, a.shard_count()).is_empty());
    }

    #[test]
    fn join_respects_doc_scope_before_verification() {
        let dir = tmpdir("joinscope");
        let mut a = Archive::create(&dir.join("archive")).unwrap();
        a.ingest(&put(&dir, "a.md", "harbor notes\n"), Some("a")).unwrap();
        a.ingest(&put(&dir, "b.md", "quokka sighting\n"), Some("b")).unwrap();
        let headers = HashMap::new();
        let only_a: HashSet<String> = ["a".to_string()].into_iter().collect();
        let only_b: HashSet<String> = ["b".to_string()].into_iter().collect();
        assert!(a.join_on_record_spans(&["harbo".into()], &headers, Some(&only_a)));
        assert!(!a.join_on_record_spans(&["harbo".into()], &headers, Some(&only_b)));
        assert!(!a.join_on_record_spans(&["quokk".into()], &headers, Some(&only_a)));
        assert!(a.join_on_record_spans(&["quokk".into()], &headers, Some(&only_b)));
    }

}
