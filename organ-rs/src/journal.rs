//! Deterministic append-only memory journal (LongMemOS-compatible).
//!
//! The archive's manifest journal ([`crate::segment`]) is a replay log for
//! retrieval state: records are absolute state, checked with a 64-bit FNV
//! checksum, and a checkpoint rewrites it. This module is the complementary
//! *memory* log: a hash-chained, append-only record of what the memory came
//! to believe, written with no model in the loop.
//!
//! Properties, each with its own test below:
//!
//! * **append-only**: a record is never rewritten in place; a later append
//!   links to the previous head and the file only grows.
//! * **monotonic sequence numbers + SHA-256**: every logical entry gets the
//!   next `seq`, and every physical record carries
//!   `sha256(prev_chain || payload)`. Replaying the chain detects an edited,
//!   reordered or removed record at the first bad offset instead of silently
//!   trusting the tail.
//! * **UTF-8 boundaries**: a value larger than [`CHUNK`] (32 KiB) is split
//!   across records, and a split never falls inside a multi-byte character:
//!   the chunker backs off to the nearest char boundary.
//! * **explicit supersedes chains**: an entry names the entries it replaces,
//!   so a history is a chain and the current view is "not superseded"; two
//!   current entries for one key are reported as a conflict, never resolved
//!   by picking one.
//! * **deterministic**: the record bytes are a pure function of the inputs
//!   (`seq`, kind, key, value, date, supersedes); no clock, no randomness, no
//!   LLM. Two journals fed the same appends are byte-identical.
//!
//! The file layout is a text header followed by framed binary records:
//!
//! ```text
//! RBJOURNAL\t1\n
//! "RBJ1" | u32 payload_len | payload | 32-byte chain
//! ...
//! ```
//!
//! A torn tail (a crash mid-append) is detected by the frame length or the
//! chain and cut back to the last complete record on open, exactly like the
//! manifest journal.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Bytes per value chunk. A record's value is split at this size, never
/// inside a UTF-8 character.
pub const CHUNK: usize = 32 * 1024;
pub const MAGIC: &[u8; 4] = b"RBJ1";
pub const HEADER: &str = "RBJOURNAL\t1";
pub const FILE: &str = "memory.journal";

pub const KIND_INGEST: u8 = 1;
pub const KIND_CLAIM: u8 = 2;
pub const KIND_PREFERENCE: u8 = 3;
pub const KIND_SESSION: u8 = 4;

fn kind_name(k: u8) -> &'static str {
    match k {
        KIND_INGEST => "ingest",
        KIND_CLAIM => "claim",
        KIND_PREFERENCE => "preference",
        KIND_SESSION => "session",
        _ => "other",
    }
}

// ----------------------------------------------------------------- sha256

/// SHA-256 (FIPS 180-4), implemented here so the organ keeps its "no crate
/// beyond serde_json" dependency rule.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18)
                ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19)
                ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ----------------------------------------------------------------- chunking

/// Split `value` into pieces of at most [`CHUNK`] bytes, each boundary on a
/// UTF-8 character boundary. Returns one empty slice for an empty value.
pub fn chunks(value: &str) -> Vec<&str> {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return vec![""];
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < bytes.len() {
        let mut end = (start + CHUNK).min(bytes.len());
        // A continuation byte (0b10xxxxxx) means `end` is inside a char:
        // walk back to the character's first byte.
        while end < bytes.len() && (bytes[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        // `end` is now the first byte of the next char (or the value end).
        // A char is at most 4 bytes, so at most three steps back.
        out.push(&value[start..end]);
        start = end;
    }
    out
}

// ----------------------------------------------------------------- records

#[derive(Clone)]
struct Payload {
    seq: u64,
    kind: u8,
    at: u64,
    part: u32,
    parts: u32,
    key: String,
    value: String,
    supersedes: Vec<u64>,
}

fn encode(p: &Payload) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(&p.seq.to_le_bytes());
    w.push(p.kind);
    w.extend_from_slice(&p.at.to_le_bytes());
    w.extend_from_slice(&p.part.to_le_bytes());
    w.extend_from_slice(&p.parts.to_le_bytes());
    w.extend_from_slice(&(p.key.len() as u32).to_le_bytes());
    w.extend_from_slice(p.key.as_bytes());
    w.extend_from_slice(&(p.value.len() as u32).to_le_bytes());
    w.extend_from_slice(p.value.as_bytes());
    w.extend_from_slice(&(p.supersedes.len() as u32).to_le_bytes());
    for s in &p.supersedes {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

fn decode(buf: &[u8]) -> Option<Payload> {
    fn take<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Option<&'a [u8]> {
        let out = buf.get(*pos..*pos + n)?;
        *pos += n;
        Some(out)
    }
    let mut pos = 0usize;
    let seq = u64::from_le_bytes(take(buf, &mut pos, 8)?.try_into().ok()?);
    let kind = take(buf, &mut pos, 1)?[0];
    let at = u64::from_le_bytes(take(buf, &mut pos, 8)?.try_into().ok()?);
    let part = u32::from_le_bytes(take(buf, &mut pos, 4)?.try_into().ok()?);
    let parts = u32::from_le_bytes(take(buf, &mut pos, 4)?.try_into().ok()?);
    let klen = u32::from_le_bytes(take(buf, &mut pos, 4)?.try_into().ok()?) as usize;
    let key = std::str::from_utf8(take(buf, &mut pos, klen)?).ok()?.to_string();
    let vlen = u32::from_le_bytes(take(buf, &mut pos, 4)?.try_into().ok()?) as usize;
    let value = std::str::from_utf8(take(buf, &mut pos, vlen)?).ok()?.to_string();
    let n = u32::from_le_bytes(take(buf, &mut pos, 4)?.try_into().ok()?) as usize;
    let mut supersedes = Vec::with_capacity(n);
    for _ in 0..n {
        supersedes.push(u64::from_le_bytes(
            take(buf, &mut pos, 8)?.try_into().ok()?));
    }
    Some(Payload { seq, kind, at, part, parts, key, value, supersedes })
}

// ----------------------------------------------------------------- journal

/// One logical memory entry, reassembled from its chunk records.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub seq: u64,
    pub kind: u8,
    pub at: u64,
    pub key: String,
    pub value: String,
    pub supersedes: Vec<u64>,
    /// Set when a later entry names this one in its supersedes list.
    pub superseded_by: Option<u64>,
}

impl Entry {
    pub fn kind_name(&self) -> &'static str { kind_name(self.kind) }
    pub fn is_current(&self) -> bool { self.superseded_by.is_none() }
}

#[derive(Clone, Debug, Default)]
pub struct Verify {
    pub ok: bool,
    pub records: usize,
    pub entries: usize,
    pub head: String,
    pub first_bad: Option<usize>,
    pub reason: String,
}

pub struct Journal {
    root: PathBuf,
    entries: Vec<Entry>,
    head: [u8; 32],
    next_seq: u64,
    records: usize,
}

impl Journal {
    pub fn path(root: &Path) -> PathBuf {
        root.join("index").join(FILE)
    }

    /// Open (or create) the journal under `root`, replaying the chain.
    ///
    /// A torn tail is cut at the last complete record: the same recovery the
    /// manifest journal uses, because a crash between write and fsync must
    /// not make the memory unreadable.
    pub fn open(root: &Path) -> Result<Journal, String> {
        let path = Self::path(root);
        let mut entries: Vec<Entry> = Vec::new();
        let mut head = [0u8; 32];
        let mut next_seq = 1u64;
        let mut records = 0usize;
        if path.exists() {
            let raw = fs::read(&path).map_err(|e| e.to_string())?;
            let mut pos = 0usize;
            if raw.starts_with(HEADER.as_bytes()) {
                pos = HEADER.len();
                if raw.get(pos) == Some(&b'\n') { pos += 1; }
            }
            let mut valid = pos;
            let mut parts: Vec<Payload> = Vec::new();
            while pos + 4 + 4 + 32 <= raw.len() {
                if &raw[pos..pos + 4] != MAGIC { break; }
                let len = u32::from_le_bytes(
                    raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
                let body = pos + 8;
                if body + len + 32 > raw.len() { break; }
                let payload = &raw[body..body + len];
                let chain = &raw[body + len..body + len + 32];
                let mut h = Vec::with_capacity(32 + payload.len());
                h.extend_from_slice(&head);
                h.extend_from_slice(payload);
                if sha256(&h) != chain { break; }
                let Some(p) = decode(payload) else { break };
                head = chain.try_into().unwrap();
                records += 1;
                next_seq = next_seq.max(p.seq + 1);
                if p.part == 0 { parts.clear(); }
                if p.part as usize != parts.len() {
                    // a chunk out of order is not a value we can trust
                    break;
                }
                parts.push(p.clone());
                if p.part + 1 == p.parts {
                    let mut value = String::new();
                    for x in &parts { value.push_str(&x.value); }
                    let first = &parts[0];
                    entries.push(Entry {
                        seq: first.seq, kind: first.kind, at: first.at,
                        key: first.key.clone(), value,
                        supersedes: first.supersedes.clone(),
                        superseded_by: None,
                    });
                }
                pos = body + len + 32;
                valid = pos;
            }
            if valid < raw.len() {
                // torn or tampered tail: keep the prefix that verified
                let f = fs::OpenOptions::new().write(true).open(&path)
                    .map_err(|e| e.to_string())?;
                f.set_len(valid as u64).map_err(|e| e.to_string())?;
            }
        } else {
            if let Some(dir) = path.parent() {
                fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            fs::write(&path, format!("{HEADER}\n")).map_err(|e| e.to_string())?;
        }
        let mut j = Journal { root: root.to_path_buf(), entries, head,
                             next_seq, records };
        j.rebuild_supersedes();
        Ok(j)
    }

    fn rebuild_supersedes(&mut self) {
        for e in &mut self.entries { e.superseded_by = None; }
        let mut edges: Vec<(u64, u64)> = Vec::new();
        for e in &self.entries {
            for s in &e.supersedes {
                edges.push((*s, e.seq));
            }
        }
        for (target, source) in edges {
            if let Some(t) = self.entries.iter_mut().find(|x| x.seq == target) {
                t.superseded_by = Some(source);
            }
        }
    }

    /// Append one logical entry. Returns its sequence number.
    ///
    /// The value is split on UTF-8 boundaries; every record chains to the
    /// previous one, and the file is fsynced once at the end so a returned
    /// sequence number is durable.
    pub fn append(&mut self, kind: u8, key: &str, value: &str, at: u64,
                  supersedes: &[u64]) -> Result<u64, String> {
        let seq = self.next_seq;
        let parts = chunks(value);
        let path = Self::path(&self.root);
        let mut file = fs::OpenOptions::new().append(true).open(&path)
            .map_err(|e| e.to_string())?;
        let mut head = self.head;
        for (i, chunk) in parts.iter().enumerate() {
            let p = Payload { seq, kind, at, part: i as u32,
                              parts: parts.len() as u32, key: key.to_string(),
                              value: chunk.to_string(),
                              supersedes: supersedes.to_vec() };
            let payload = encode(&p);
            let mut h = Vec::with_capacity(32 + payload.len());
            h.extend_from_slice(&head);
            h.extend_from_slice(&payload);
            head = sha256(&h);
            file.write_all(MAGIC).map_err(|e| e.to_string())?;
            file.write_all(&(payload.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            file.write_all(&payload).map_err(|e| e.to_string())?;
            file.write_all(&head).map_err(|e| e.to_string())?;
            self.records += 1;
        }
        file.sync_all().map_err(|e| e.to_string())?;
        self.head = head;
        self.next_seq = seq + 1;
        self.entries.push(Entry {
            seq, kind, at, key: key.to_string(), value: value.to_string(),
            supersedes: supersedes.to_vec(), superseded_by: None,
        });
        self.rebuild_supersedes();
        Ok(seq)
    }

    /// Re-read the file and check every frame's chain, without trusting the
    /// in-memory state. Reports the first record that does not verify.
    pub fn verify(&self) -> Verify {
        let path = Self::path(&self.root);
        let mut out = Verify::default();
        let raw = match fs::read(&path) {
            Ok(r) => r, Err(e) => { out.reason = e.to_string(); return out; }
        };
        let mut pos = if raw.starts_with(HEADER.as_bytes()) {
            HEADER.len() + 1
        } else { 0 };
        let mut head = [0u8; 32];
        let mut seen_seq = 0u64;
        let mut seqs: Vec<u64> = Vec::new();
        while pos < raw.len() {
            if pos + 8 + 32 > raw.len() || &raw[pos..pos + 4] != MAGIC {
                out.first_bad = Some(out.records);
                out.reason = "bad frame magic or truncated header".into();
                return out;
            }
            let len = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap())
                as usize;
            let body = pos + 8;
            if body + len + 32 > raw.len() {
                out.first_bad = Some(out.records);
                out.reason = "truncated frame".into();
                return out;
            }
            let payload = &raw[body..body + len];
            let chain = &raw[body + len..body + len + 32];
            let mut h = Vec::with_capacity(32 + payload.len());
            h.extend_from_slice(&head);
            h.extend_from_slice(payload);
            if sha256(&h) != chain {
                out.first_bad = Some(out.records);
                out.reason = "hash chain mismatch".into();
                return out;
            }
            let Some(p) = decode(payload) else {
                out.first_bad = Some(out.records);
                out.reason = "undecodable payload".into();
                return out;
            };
            if p.seq < seen_seq {
                out.first_bad = Some(out.records);
                out.reason = "sequence went backwards".into();
                return out;
            }
            if !seqs.contains(&p.seq) { seqs.push(p.seq); }
            seen_seq = p.seq;
            head = chain.try_into().unwrap();
            out.records += 1;
            pos = body + len + 32;
        }
        out.entries = seqs.len();
        out.head = hex(&head);
        out.ok = true;
        out
    }

    pub fn entries(&self) -> &[Entry] { &self.entries }
    pub fn head(&self) -> [u8; 32] { self.head }
    pub fn records(&self) -> usize { self.records }
    pub fn next_seq(&self) -> u64 { self.next_seq }

    /// Every entry for `key`, oldest first, with the supersedes links set.
    pub fn history(&self, key: &str) -> Vec<&Entry> {
        self.entries.iter().filter(|e| e.key == key).collect()
    }

    /// The entries for `key` no later entry superseded. More than one is a
    /// conflict: the caller is told, and no value is picked.
    pub fn current(&self, key: &str) -> (Vec<&Entry>, bool) {
        let cur: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.key == key && e.is_current())
            .collect();
        let conflict = cur.len() > 1;
        (cur, conflict)
    }

    pub fn info(&self) -> String {
        format!(
            "{{\"file\":{},\"entries\":{},\"records\":{},\"next_seq\":{},\"head\":{}}}",
            json_str(&Self::path(&self.root).display().to_string()),
            self.entries.len(), self.records, self.next_seq,
            json_str(&hex(&self.head))
        )
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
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

// -------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-journal-test-{}-{}", std::process::id(), name));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn chunking_never_splits_a_character() {
        // 3-byte chars (euro sign is 3 bytes): a blind 32 KiB cut would land
        // inside one for many lengths.
        for n in [CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK + 2] {
            let value: String = std::iter::repeat('€').take(n).collect();
            let parts = chunks(&value);
            assert_eq!(parts.concat(), value);
            assert!(parts.iter().all(|p| p.len() <= CHUNK));
            assert!(parts.iter().all(|p| std::str::from_utf8(p.as_bytes()).is_ok()));
        }
        // A 4-byte char straddling the boundary backs off, never panics.
        let mut v = String::new();
        while v.len() < CHUNK - 2 { v.push('a'); }
        v.push('😀'); // 4 bytes, starts at CHUNK-2
        let parts = chunks(&v);
        assert_eq!(parts.concat(), v);
    }

    #[test]
    fn append_replay_is_identical() {
        let root = tmp("replay");
        let mut j = Journal::open(&root).unwrap();
        let s1 = j.append(KIND_CLAIM, "city", "Berlin", 20230410, &[]).unwrap();
        let s2 = j.append(KIND_CLAIM, "city", "Lisbon", 20230601, &[s1]).unwrap();
        assert_eq!((s1, s2), (1, 2));
        drop(j);
        let j2 = Journal::open(&root).unwrap();
        assert_eq!(j2.entries().len(), 2);
        let (cur, conflict) = j2.current("city");
        assert_eq!(cur.len(), 1);
        assert_eq!(cur[0].value, "Lisbon");
        assert!(!conflict);
        assert_eq!(j2.history("city")[0].superseded_by, Some(2));
        assert!(j2.verify().ok);
    }

    #[test]
    fn deterministic_bytes() {
        let a = tmp("det-a");
        let b = tmp("det-b");
        for root in [&a, &b] {
            let mut j = Journal::open(root).unwrap();
            j.append(KIND_SESSION, "s1", "the user said hi", 20230101, &[]).unwrap();
            j.append(KIND_PREFERENCE, "coffee", "likes oat milk", 20230102, &[1]).unwrap();
        }
        assert_eq!(fs::read(Journal::path(&a)).unwrap(),
                   fs::read(Journal::path(&b)).unwrap());
    }

    #[test]
    fn tampering_is_detected_at_the_first_bad_record() {
        let root = tmp("tamper");
        let mut j = Journal::open(&root).unwrap();
        j.append(KIND_CLAIM, "a", "one", 1, &[]).unwrap();
        j.append(KIND_CLAIM, "b", "two", 2, &[]).unwrap();
        drop(j);
        let path = Journal::path(&root);
        let mut raw = fs::read(&path).unwrap();
        // flip one payload byte of the first record (after header+magic+len)
        let at = HEADER.len() + 1 + 8 + 4;
        raw[at] ^= 0x01;
        fs::write(&path, &raw).unwrap();
        let j = Journal::open(&root).unwrap();
        // open cuts the torn tail at the first bad record
        assert_eq!(j.entries().len(), 0);
        let v = j.verify();
        assert!(v.ok); // the prefix is intact after the cut
        // a fresh journal, then tamper without reopening: verify catches it
        let root2 = tmp("tamper2");
        let mut j2 = Journal::open(&root2).unwrap();
        j2.append(KIND_CLAIM, "a", "one", 1, &[]).unwrap();
        drop(j2);
        let path2 = Journal::path(&root2);
        let mut raw2 = fs::read(&path2).unwrap();
        let at2 = HEADER.len() + 1 + 8 + 4;
        raw2[at2] ^= 0x01;
        fs::write(&path2, &raw2).unwrap();
        // verify re-reads the file, so tampering after open is caught even
        // though open itself would have healed the prefix.
        let mut j3 = Journal::open(&root2).unwrap();
        j3.append(KIND_CLAIM, "b", "two", 2, &[]).unwrap();
        let mut raw3 = fs::read(&path2).unwrap();
        raw3[HEADER.len() + 1 + 8 + 4] ^= 0x01;
        fs::write(&path2, &raw3).unwrap();
        assert!(!j3.verify().ok);
        let _ = at2;
    }

    #[test]
    fn two_current_values_are_a_conflict_not_a_pick() {
        let root = tmp("conflict");
        let mut j = Journal::open(&root).unwrap();
        j.append(KIND_CLAIM, "size", "M", 20230101, &[]).unwrap();
        j.append(KIND_CLAIM, "size", "L", 20230101, &[]).unwrap();
        let (cur, conflict) = j.current("size");
        assert_eq!(cur.len(), 2);
        assert!(conflict);
    }

    #[test]
    fn large_value_roundtrips_through_chunks() {
        let root = tmp("large");
        let value: String = std::iter::repeat("donnée-").take(9000).collect();
        assert!(value.len() > CHUNK);
        let mut j = Journal::open(&root).unwrap();
        j.append(KIND_SESSION, "big", &value, 20230101, &[]).unwrap();
        drop(j);
        let j2 = Journal::open(&root).unwrap();
        assert_eq!(j2.entries()[0].value, value);
        assert!(j2.records() > 1);
        assert!(j2.verify().ok);
    }

    #[test]
    fn sequence_is_monotonic_across_reopen() {
        let root = tmp("seq");
        let mut j = Journal::open(&root).unwrap();
        j.append(KIND_CLAIM, "a", "1", 0, &[]).unwrap();
        drop(j);
        let mut j = Journal::open(&root).unwrap();
        let s = j.append(KIND_CLAIM, "a", "2", 0, &[1]).unwrap();
        assert_eq!(s, 2);
        assert_eq!(j.next_seq(), 3);
    }
}
