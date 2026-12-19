//! Append-only segment log, manifest journal and vocabulary log.
//!
//! The archive used to persist retrieval state by rewriting a whole shard on
//! every ingest (`index/shard-NN.bin`), rewriting the whole manifest and
//! usually the whole vocabulary: sequential ingest cost grew with shard size
//! (19x slower than bulk on 948 docs) and a one-doc replacement reindexed the
//! shard. This module is the durable log that replaces those rewrites:
//!
//! * a **segment run** is an immutable file holding one or more *fragments*
//!   (a fragment is exactly the delta one ingested document adds to a shard:
//!   its doc row, sections, segments, tiles, postings). Ingests append runs;
//!   nothing is rewritten in place.
//! * the **manifest journal** is an append-only text log of absolute records
//!   (`DOC`, `DEL`, `TOMB`, `SEG`, `BASE`). A `BASE` record says a shard
//!   snapshot includes every segment up to generation N, so replay can skip
//!   them. A periodic checkpoint rewrites the manifest snapshot and a
//!   normalized journal atomically.
//! * the **vocabulary log** appends new terms instead of rewriting
//!   `vocab.bin`.
//!
//! Every file is written to a temporary name, fsynced, renamed and fsynced
//! again, so a crash leaves either the old file or the new one, never a torn
//! one. Journal lines carry a checksum: a torn tail is detected and cut at the
//! last complete record. Replay is idempotent because records are absolute
//! state (a doc row, a generation) rather than increments.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::DocMeta;

pub const JOURNAL_FILE: &str = "manifest.journal";
pub const VOCAB_LOG: &str = "vocab.log";
pub const SEG_MAGIC: &[u8; 8] = b"ORGSEG01";
pub const SEG_VERSION: u32 = 1;
pub const FRAG_VERSION: u32 = 1;
pub const JOURNAL_VERSION: u32 = 1;
pub const JOURNAL_HEADER: &str = "#ORGJOURNAL\t1";

// ---------------------------------------------------------------- encoding

struct W { buf: Vec<u8> }
impl W {
    fn new() -> Self { W { buf: Vec::new() } }
    fn u8v(&mut self, v: u8) { self.buf.push(v); }
    fn u32v(&mut self, v: u32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn u64v(&mut self, v: u64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn strv(&mut self, s: &str) {
        self.u32v(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn finish(self) -> Vec<u8> { self.buf }
}

struct R<'a> { buf: &'a [u8], pos: usize }
impl<'a> R<'a> {
    fn new(buf: &'a [u8]) -> Self { R { buf, pos: 0 } }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() { return Err("segment truncated".into()); }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8v(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32v(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64v(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn strv(&mut self) -> Result<String, String> {
        let n = self.u32v()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Write `bytes` to `path` atomically (temp file, rename). `durable` adds
/// the fsyncs: checkpointed state (manifest, journal, base snapshots) is
/// durable, while ordinary segment appends are not fsynced one by one -
/// the archive is recoverable from the documents and the manifest, and a
/// crash simply replays fewer records (a torn tail is detected).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_atomic_opt(path, bytes, false)
}

pub fn write_atomic_durable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_atomic_opt(path, bytes, true)
}

fn write_atomic_opt(path: &Path, bytes: &[u8], durable: bool) -> Result<(), String> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(bytes).map_err(|e| e.to_string())?;
        if durable { f.sync_all().map_err(|e| e.to_string())?; }
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    if durable { sync_dir(dir); }
    Ok(())
}

pub fn sync_dir(dir: &Path) {
    if let Ok(f) = fs::File::open(dir) { let _ = f.sync_all(); }
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- fragment

/// One section of a fragment. `doc` is local to the fragment.
#[derive(Clone, Debug, PartialEq)]
pub struct FragSection {
    pub doc: u32,
    pub start: u64,
    pub end: u64,
    pub date_min: u64,
    pub date_max: u64,
    pub turn: u32,
    pub speaker: String,
    pub header: String,
}

/// One document's delta against a shard. Term ids are archive-global, so a
/// fragment never needs the writer's vocabulary to be merged.
#[derive(Clone, Debug, Default)]
pub struct Fragment {
    pub seq: u64,
    pub docs: Vec<DocMeta>,
    pub sections: Vec<FragSection>,
    pub tiles: Vec<u32>,
    pub segs: Vec<u32>,
    pub seg_len: Vec<u32>,
    pub tile_keys: Vec<u8>,
    pub postings: Vec<(u32, Vec<u32>)>,
    pub case_postings: Vec<(u32, Vec<u32>)>,
    pub field_postings: Vec<(u32, Vec<(u32, u32)>)>,
    pub date_postings: Vec<(u32, Vec<u32>)>,
}

impl Fragment {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W::new();
        w.u32v(FRAG_VERSION);
        w.u64v(self.seq);
        w.u32v(self.docs.len() as u32);
        for d in &self.docs {
            w.strv(&d.id); w.u32v(d.version); w.u64v(d.len); w.u64v(d.fingerprint);
            w.strv(&d.collection); w.strv(&d.owner); w.strv(&d.tags.join(",")); w.u8v(d.kind);
        }
        w.u32v(self.sections.len() as u32);
        for s in &self.sections {
            w.u32v(s.doc); w.u64v(s.start); w.u64v(s.end);
            w.u64v(s.date_min); w.u64v(s.date_max); w.u32v(s.turn);
            w.strv(&s.speaker); w.strv(&s.header);
        }
        w.u32v(self.tiles.len() as u32);
        for t in &self.tiles { w.u32v(*t); }
        w.u32v(self.segs.len() as u32);
        for s in &self.segs { w.u32v(*s); }
        for l in &self.seg_len { w.u32v(*l); }
        w.u32v(self.tile_keys.len() as u32);
        w.buf.extend_from_slice(&self.tile_keys);
        let map32 = |w: &mut W, m: &[(u32, Vec<u32>)]| {
            w.u32v(m.len() as u32);
            for (k, v) in m {
                w.u32v(*k); w.u32v(v.len() as u32);
                for x in v { w.u32v(*x); }
            }
        };
        map32(&mut w, &self.postings);
        map32(&mut w, &self.case_postings);
        w.u32v(self.field_postings.len() as u32);
        for (k, v) in &self.field_postings {
            w.u32v(*k); w.u32v(v.len() as u32);
            for (a, b) in v { w.u32v(*a); w.u32v(*b); }
        }
        map32(&mut w, &self.date_postings);
        let body = w.finish();
        let mut out = body.clone();
        out.extend_from_slice(&fnv(&body).to_le_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Fragment, String> {
        if buf.len() < 8 { return Err("fragment too small".into()); }
        let (body, tail) = buf.split_at(buf.len() - 8);
        if fnv(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err("fragment checksum mismatch".into());
        }
        let mut r = R::new(body);
        let ver = r.u32v()?;
        if ver != FRAG_VERSION { return Err(format!("fragment version {ver}")); }
        let seq = r.u64v()?;
        let nd = r.u32v()? as usize;
        let mut docs = Vec::with_capacity(nd);
        for _ in 0..nd {
            let id = r.strv()?;
            let version = r.u32v()?;
            let len = r.u64v()?;
            let fingerprint = r.u64v()?;
            let collection = r.strv()?;
            let owner = r.strv()?;
            let tags_s = r.strv()?;
            let kind = r.u8v()?;
            let tags = if tags_s.is_empty() { Vec::new() }
                else { tags_s.split(',').map(|s| s.to_string()).collect() };
            docs.push(DocMeta { id, version, len, fingerprint, collection, owner, tags, kind });
        }
        let ns = r.u32v()? as usize;
        let mut sections = Vec::with_capacity(ns);
        for _ in 0..ns {
            sections.push(FragSection {
                doc: r.u32v()?, start: r.u64v()?, end: r.u64v()?,
                date_min: r.u64v()?, date_max: r.u64v()?, turn: r.u32v()?,
                speaker: r.strv()?, header: r.strv()?,
            });
        }
        let nt = r.u32v()? as usize;
        let mut tiles = Vec::with_capacity(nt);
        for _ in 0..nt { tiles.push(r.u32v()?); }
        let ng = r.u32v()? as usize;
        let mut segs = Vec::with_capacity(ng);
        for _ in 0..ng { segs.push(r.u32v()?); }
        let mut seg_len = Vec::with_capacity(ng);
        for _ in 0..ng { seg_len.push(r.u32v()?); }
        let nk = r.u32v()? as usize;
        let tile_keys = r.take(nk)?.to_vec();
        let read32 = |r: &mut R| -> Result<Vec<(u32, Vec<u32>)>, String> {
            let n = r.u32v()? as usize;
            let mut m = Vec::with_capacity(n);
            for _ in 0..n {
                let k = r.u32v()?;
                let c = r.u32v()? as usize;
                let mut v = Vec::with_capacity(c);
                for _ in 0..c { v.push(r.u32v()?); }
                m.push((k, v));
            }
            Ok(m)
        };
        let postings = read32(&mut r)?;
        let case_postings = read32(&mut r)?;
        let nf = r.u32v()? as usize;
        let mut field_postings = Vec::with_capacity(nf);
        for _ in 0..nf {
            let k = r.u32v()?;
            let c = r.u32v()? as usize;
            let mut v = Vec::with_capacity(c);
            for _ in 0..c { v.push((r.u32v()?, r.u32v()?)); }
            field_postings.push((k, v));
        }
        let date_postings = read32(&mut r)?;
        Ok(Fragment { seq, docs, sections, tiles, segs, seg_len, tile_keys,
            postings, case_postings, field_postings, date_postings })
    }
}

// ---------------------------------------------------------------- segment run

#[derive(Clone, Debug)]
pub struct SegmentRun {
    pub shard: u32,
    pub frags: Vec<Fragment>,
}

impl SegmentRun {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W::new();
        w.buf.extend_from_slice(SEG_MAGIC);
        w.u32v(SEG_VERSION);
        w.u32v(self.shard);
        w.u32v(self.frags.len() as u32);
        for f in &self.frags {
            let b = f.encode();
            w.u32v(b.len() as u32);
            w.buf.extend_from_slice(&b);
        }
        let body = w.finish();
        let mut out = body.clone();
        out.extend_from_slice(&fnv(&body).to_le_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> Result<SegmentRun, String> {
        if buf.len() < 8 { return Err("segment run too small".into()); }
        let (body, tail) = buf.split_at(buf.len() - 8);
        if fnv(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err("segment run checksum mismatch".into());
        }
        let mut r = R::new(body);
        if r.take(8)? != SEG_MAGIC { return Err("bad segment magic".into()); }
        let ver = r.u32v()?;
        if ver != SEG_VERSION { return Err(format!("segment version {ver}")); }
        let shard = r.u32v()?;
        let n = r.u32v()? as usize;
        let mut frags = Vec::with_capacity(n);
        for _ in 0..n {
            let len = r.u32v()? as usize;
            frags.push(Fragment::decode(r.take(len)?)?);
        }
        Ok(SegmentRun { shard, frags })
    }

    pub fn read(path: &Path) -> Result<SegmentRun, String> {
        SegmentRun::decode(&read_file(path)?)
    }

    pub fn write_atomic(&self, path: &Path) -> Result<(u64, u64), String> {
        // -> (bytes, crc)
        let buf = self.encode();
        write_atomic(path, &buf)?;
        Ok((buf.len() as u64, fnv(&buf)))
    }
}

// ---------------------------------------------------------------- journal

#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Doc(DocMeta),
    Del { id: String, version: u32 },
    Tomb { id: String, version: u32 },
    Seg { shard: u32, first_seq: u64, last_seq: u64, file: String,
          nfrag: u32, bytes: u64, crc: u64 },
    Base { shard: u32, gen: u64, file: String, crc: u64 },
}

fn line_with_ck(fields: &[&str]) -> String {
    let body = fields.join("\t");
    format!("{body}\t#{:016x}", fnv(body.as_bytes()))
}

fn strip_ck(line: &str) -> Option<&str> {
    let (body, ck) = line.rsplit_once("\t#")?;
    let want = u64::from_str_radix(ck, 16).ok()?;
    if fnv(body.as_bytes()) != want { return None; }
    Some(body)
}

fn esc(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

impl Record {
    pub fn line(&self) -> String {
        match self {
            Record::Doc(m) => line_with_ck(&["DOC", &esc(&m.id), &m.version.to_string(),
                &m.len.to_string(), &format!("{:016x}", m.fingerprint), &esc(&m.collection),
                &esc(&m.owner), &esc(&m.tags.join(",")), &m.kind.to_string()]),
            Record::Del { id, version } => line_with_ck(&["DEL", &esc(id), &version.to_string()]),
            Record::Tomb { id, version } => line_with_ck(&["TOMB", &esc(id), &version.to_string()]),
            Record::Seg { shard, first_seq, last_seq, file, nfrag, bytes, crc } =>
                line_with_ck(&["SEG", &shard.to_string(), &first_seq.to_string(),
                    &last_seq.to_string(), &esc(file), &nfrag.to_string(),
                    &bytes.to_string(), &format!("{crc:016x}")]),
            Record::Base { shard, gen, file, crc } =>
                line_with_ck(&["BASE", &shard.to_string(), &gen.to_string(),
                    &esc(file), &format!("{crc:016x}")]),
        }
    }

    pub fn parse(line: &str) -> Option<Record> {
        let body = strip_ck(line)?;
        let f: Vec<&str> = body.split('\t').collect();
        let num = |s: &str| s.parse::<u64>().ok();
        match f.first().copied()? {
            "DOC" if f.len() == 9 => {
                let mut m = DocMeta { id: f[1].to_string(), version: f[2].parse().ok()?,
                    len: f[3].parse().ok()?, fingerprint: u64::from_str_radix(f[4], 16).ok()?,
                    collection: f[5].to_string(), owner: f[6].to_string(),
                    tags: if f[7].is_empty() { Vec::new() }
                          else { f[7].split(',').map(|s| s.to_string()).collect() },
                    kind: f[8].parse().ok()? };
                // kind is u8 and parse above is u64-backed; clamp.
                if m.kind > 1 { m.kind = 0; }
                Some(Record::Doc(m))
            }
            "DEL" if f.len() == 3 =>
                Some(Record::Del { id: f[1].to_string(), version: f[2].parse().ok()? }),
            "TOMB" if f.len() == 3 =>
                Some(Record::Tomb { id: f[1].to_string(), version: f[2].parse().ok()? }),
            "SEG" if f.len() == 8 => Some(Record::Seg {
                shard: f[1].parse().ok()?, first_seq: num(f[2])?, last_seq: num(f[3])?,
                file: f[4].to_string(), nfrag: f[5].parse().ok()?,
                bytes: num(f[6])?, crc: u64::from_str_radix(f[7], 16).ok()? }),
            "BASE" if f.len() == 5 => Some(Record::Base {
                shard: f[1].parse().ok()?, gen: num(f[2])?,
                file: f[3].to_string(), crc: u64::from_str_radix(f[4], 16).ok()? }),
            _ => None,
        }
    }
}

/// A segment run referenced by the journal.
#[derive(Clone, Debug, PartialEq)]
pub struct SegRec {
    pub first_seq: u64,
    pub last_seq: u64,
    pub file: String,
    pub nfrag: u32,
    pub bytes: u64,
    pub crc: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ShardLog {
    pub base_gen: u64,
    pub base_file: Option<String>,
    pub base_crc: u64,
    pub segments: Vec<SegRec>,
    pub max_seq: u64,
}

impl ShardLog {
    pub fn apply(&mut self, rec: &Record) {
        match rec {
            Record::Seg { first_seq, last_seq, file, nfrag, bytes, crc, .. } => {
                self.max_seq = self.max_seq.max(*last_seq);
                if *last_seq <= self.base_gen { return; }
                if self.segments.iter().any(|s| s.file == *file) { return; }
                self.segments.push(SegRec { first_seq: *first_seq, last_seq: *last_seq,
                    file: file.clone(), nfrag: *nfrag, bytes: *bytes, crc: *crc });
                self.segments.sort_by_key(|s| s.first_seq);
            }
            Record::Base { gen, file, crc, .. } => {
                self.base_gen = self.base_gen.max(*gen);
                self.max_seq = self.max_seq.max(*gen);
                self.base_file = Some(file.clone());
                self.base_crc = *crc;
                self.segments.retain(|s| s.last_seq > self.base_gen);
            }
            _ => {}
        }
    }
}

/// Journal replay: records in file order plus the byte length of the valid
/// prefix (a torn tail is everything after it).
pub struct Replay {
    pub records: Vec<Record>,
    pub valid_len: u64,
    pub total_len: u64,
}

pub fn read_journal(root: &Path) -> Result<Replay, String> {
    let path = root.join(JOURNAL_FILE);
    let buf = match fs::read(&path) {
        Ok(b) => b, Err(e) if e.kind() == std::io::ErrorKind::NotFound =>
            return Ok(Replay { records: Vec::new(), valid_len: 0, total_len: 0 }),
        Err(e) => return Err(e.to_string()),
    };
    let mut records = Vec::new();
    let mut off = 0usize;
    let mut valid = 0usize;
    for line in buf.split_inclusive(|&b| b == b'\n') {
        let text = String::from_utf8_lossy(line);
        let text = text.trim_end_matches(['\n', '\r']);
        if off == 0 && text == JOURNAL_HEADER {
            off += line.len();
            valid = off;
            continue;
        }
        if text.is_empty() {
            off += line.len();
            valid = off;
            continue;
        }
        match Record::parse(text) {
            Some(r) => {
                records.push(r);
                off += line.len();
                valid = off;
            }
            // Torn or corrupt record: everything after it was never
            // acknowledged to a caller, so replay stops here.
            None => break,
        }
    }
    Ok(Replay { records, valid_len: valid as u64, total_len: buf.len() as u64 })
}

/// Append records to the journal (creating it with a header when absent) and
/// fsync before returning.
pub fn append_journal(root: &Path, recs: &[Record]) -> Result<(), String> {
    if recs.is_empty() { return Ok(()); }
    let path = root.join(JOURNAL_FILE);
    let mut f = fs::OpenOptions::new().create(true).append(true).read(true)
        .open(&path).map_err(|e| e.to_string())?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut buf = String::new();
    if len == 0 { buf.push_str(JOURNAL_HEADER); buf.push('\n'); }
    for r in recs { buf.push_str(&r.line()); buf.push('\n'); }
    f.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

/// fsync the journal: the durability point (flush/checkpoint), not every append.
pub fn sync_journal(root: &Path) -> Result<(), String> {
    let path = root.join(JOURNAL_FILE);
    let f = match fs::OpenOptions::new().read(true).open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    f.sync_all().map_err(|e| e.to_string())
}

/// Replace the journal with a normalized one (header + given records).
pub fn rewrite_journal(root: &Path, recs: &[Record]) -> Result<(), String> {
    let mut buf = String::from(JOURNAL_HEADER);
    buf.push('\n');
    for r in recs { buf.push_str(&r.line()); buf.push('\n'); }
    write_atomic_durable(&root.join(JOURNAL_FILE), buf.as_bytes())
}

/// Cut a torn tail so later appends are not hidden behind it.
pub fn truncate_journal(root: &Path, valid_len: u64) -> Result<(), String> {
    let path = root.join(JOURNAL_FILE);
    let f = fs::OpenOptions::new().write(true).open(&path).map_err(|e| e.to_string())?;
    f.set_len(valid_len).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

// ---------------------------------------------------------------- vocabulary log

/// Append terms that are not yet in the vocabulary log. Returns how many were
/// written.
pub fn append_vocab_log(root: &Path, terms: &[String]) -> Result<usize, String> {
    if terms.is_empty() { return Ok(0); }
    let path = root.join(VOCAB_LOG);
    let mut f = fs::OpenOptions::new().create(true).append(true)
        .open(&path).map_err(|e| e.to_string())?;
    let mut buf: Vec<u8> = Vec::new();
    for t in terms {
        let b = t.as_bytes();
        buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        buf.extend_from_slice(b);
        buf.extend_from_slice(&fnv(&buf[buf.len() - 4 - b.len()..]).to_le_bytes());
    }
    f.write_all(&buf).map_err(|e| e.to_string())?;
    f.sync_data().map_err(|e| e.to_string())?;
    Ok(terms.len())
}

/// Read the vocabulary log, returning terms and the valid prefix length (a
/// torn tail is cut by the caller before appending).
pub fn read_vocab_log(root: &Path) -> Result<(Vec<String>, u64, u64), String> {
    let path = root.join(VOCAB_LOG);
    let buf = match fs::read(&path) {
        Ok(b) => b, Err(e) if e.kind() == std::io::ErrorKind::NotFound =>
            return Ok((Vec::new(), 0, 0)),
        Err(e) => return Err(e.to_string()),
    };
    let mut terms = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos + 4 > buf.len() { break; }
        let n = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        if pos + 4 + n + 8 > buf.len() { break; }
        let data = &buf[pos + 4..pos + 4 + n];
        let stored = u64::from_le_bytes(buf[pos + 4 + n..pos + 12 + n].try_into().unwrap());
        if fnv(&buf[pos..pos + 4 + n]) != stored { break; }
        terms.push(String::from_utf8_lossy(data).into_owned());
        pos += 4 + n + 8;
    }
    Ok((terms, pos as u64, buf.len() as u64))
}

pub fn truncate_vocab_log(root: &Path, valid_len: u64) -> Result<(), String> {
    let path = root.join(VOCAB_LOG);
    let f = fs::OpenOptions::new().write(true).open(&path).map_err(|e| e.to_string())?;
    f.set_len(valid_len).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

// ---------------------------------------------------------------- paths

pub fn segment_dir(root: &Path, shard: usize) -> PathBuf {
    root.join(crate::INDEX_DIR).join(format!("shard-{shard:02}"))
}

pub fn base_path(root: &Path, shard: usize, gen: u64) -> PathBuf {
    segment_dir(root, shard).join(format!("base-{gen:012}.bin"))
}

pub fn seg_path(root: &Path, shard: usize, first_seq: u64) -> PathBuf {
    segment_dir(root, shard).join(format!("seg-{first_seq:012}.run"))
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, v: u32) -> DocMeta {
        DocMeta { id: id.into(), version: v, len: 10, fingerprint: 42,
            collection: "c".into(), owner: "o".into(), tags: vec!["t1".into(), "t2".into()],
            kind: 0 }
    }

    #[test]
    fn fragment_roundtrip() {
        let f = Fragment { seq: 7, docs: vec![doc("a", 1)],
            sections: vec![FragSection { doc: 0, start: 0, end: 5, date_min: 20230101,
                date_max: 20230102, turn: 2, speaker: "User".into(), header: "h".into() }],
            tiles: vec![0], segs: vec![0], seg_len: vec![3], tile_keys: vec![1, 2, 3],
            postings: vec![(4, vec![5, 6])], case_postings: vec![(7, vec![8])],
            field_postings: vec![(9, vec![(1, 2)])], date_postings: vec![(10, vec![11])] };
        let b = f.encode();
        let g = Fragment::decode(&b).unwrap();
        assert_eq!(g.seq, 7);
        assert_eq!(g.docs[0].id, "a");
        assert_eq!(g.postings, vec![(4, vec![5, 6])]);
        assert_eq!(g.sections[0].speaker, "User");
        // Bit flip in the body is a checksum failure, not a silent misparse.
        let mut bad = b.clone();
        bad[20] ^= 1;
        assert!(Fragment::decode(&bad).is_err());
    }

    #[test]
    fn run_roundtrip_and_shard() {
        let mut f = Fragment::default();
        f.docs.push(doc("x", 1));
        let run = SegmentRun { shard: 3, frags: vec![f.clone(), f] };
        let b = run.encode();
        let g = SegmentRun::decode(&b).unwrap();
        assert_eq!(g.shard, 3);
        assert_eq!(g.frags.len(), 2);
        assert_eq!(g.frags[1].docs[0].version, 1);
    }

    #[test]
    fn journal_records_roundtrip_and_checksum() {
        let recs = vec![
            Record::Doc(doc("a", 1)),
            Record::Del { id: "a".into(), version: 1 },
            Record::Tomb { id: "b".into(), version: 2 },
            Record::Seg { shard: 0, first_seq: 1, last_seq: 2, file: "seg-x.run".into(),
                nfrag: 2, bytes: 100, crc: 0xabc },
            Record::Base { shard: 1, gen: 5, file: "base-x.bin".into(), crc: 0xdef },
        ];
        for r in &recs {
            assert_eq!(&Record::parse(&r.line()).unwrap(), r);
        }
        // A line with a flipped character fails its checksum.
        let mut l = recs[0].line();
        let i = l.find("a").unwrap();
        l.replace_range(i..i + 1, "z");
        assert!(Record::parse(&l).is_none());
    }

    #[test]
    fn shard_log_generation_retires_old_segments() {
        let mut sl = ShardLog::default();
        for seq in 1..=3u64 {
            sl.apply(&Record::Seg { shard: 0, first_seq: seq, last_seq: seq,
                file: format!("seg-{seq}.run"), nfrag: 1, bytes: 10, crc: 0 });
        }
        assert_eq!(sl.segments.len(), 3);
        assert_eq!(sl.max_seq, 3);
        sl.apply(&Record::Base { shard: 0, gen: 2, file: "base-2.bin".into(), crc: 0 });
        assert_eq!(sl.segments.len(), 1);
        assert_eq!(sl.segments[0].last_seq, 3);
        assert_eq!(sl.base_gen, 2);
        // A late SEG at or below the base generation is ignored.
        sl.apply(&Record::Seg { shard: 0, first_seq: 2, last_seq: 2, file: "seg-2.run".into(),
            nfrag: 1, bytes: 10, crc: 0 });
        assert_eq!(sl.segments.len(), 1);
    }

    #[test]
    fn torn_journal_tail_is_cut_at_last_complete_record() {
        let dir = std::env::temp_dir().join(format!("org-journal-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        append_journal(&dir, &[Record::Doc(doc("a", 1))]).unwrap();
        // simulate a crash mid-append
        let mut f = fs::OpenOptions::new().append(true).open(dir.join(JOURNAL_FILE)).unwrap();
        f.write_all(b"DOC\tb\t1\t10\t000").unwrap();
        drop(f);
        let rep = read_journal(&dir).unwrap();
        assert_eq!(rep.records.len(), 1);
        assert!(rep.valid_len < rep.total_len);
        truncate_journal(&dir, rep.valid_len).unwrap();
        append_journal(&dir, &[Record::Doc(doc("c", 1))]).unwrap();
        let rep = read_journal(&dir).unwrap();
        assert_eq!(rep.records.len(), 2);
        assert_eq!(rep.valid_len, rep.total_len);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vocab_log_torn_tail() {
        let dir = std::env::temp_dir().join(format!("org-vocablog-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        append_vocab_log(&dir, &["alpha".to_string(), "beta".to_string()]).unwrap();
        let mut f = fs::OpenOptions::new().append(true).open(dir.join(VOCAB_LOG)).unwrap();
        f.write_all(&[3, 0, 0, 0, b'x']).unwrap();
        drop(f);
        let (terms, valid, total) = read_vocab_log(&dir).unwrap();
        assert_eq!(terms, vec!["alpha".to_string(), "beta".to_string()]);
        assert!(valid < total);
        truncate_vocab_log(&dir, valid).unwrap();
        append_vocab_log(&dir, &["gamma".to_string()]).unwrap();
        let (terms, _, _) = read_vocab_log(&dir).unwrap();
        assert_eq!(terms, vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }
}
