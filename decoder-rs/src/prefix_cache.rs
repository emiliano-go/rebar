//! Tenant-scoped, content-addressed cache of decoder prefix snapshots.
//!
//! A prefix snapshot is the whole carried state after a known token prefix.
//! Restoring one skips the prefill that produced it, which is the expensive
//! part of answering a second prompt that starts the same way as the first.
//!
//! The cache is built so that the dangerous parts are explicit:
//!
//! - **Tenant scoping.** Every entry and every page is keyed by a tag hashed
//!   from `(org, owner, scope)`. Two tenants with byte-identical snapshots
//!   store two copies: dedup never crosses a tenant boundary. Purging one
//!   tenant cannot touch another's bytes.
//! - **Content addressing.** A snapshot is encoded deterministically, split
//!   into fixed-size pages and each page is named by its SHA-256. Entries
//!   reference pages, pages carry a refcount, and evicting a leaf entry only
//!   frees pages no other entry still names - shared ancestors survive.
//! - **Validation on restore.** An entry records the prefix hash and length,
//!   the stream position, and a geometry tag. A hit must match all of them,
//!   and the decoded snapshot must put the handle at the recorded position.
//!   The window is position dependent, so restoring the wrong position would
//!   be silently wrong rather than merely stale.
//! - **Bounded storage.** In-memory page bytes and on-disk bytes both have a
//!   cap; entries are evicted least-recently-used first.
//! - **Corruption is a miss.** Pages and manifests carry checksums. A broken
//!   file is counted, dropped and treated as a miss: the caller re-prefills
//!   instead of restoring garbage.
//!
//! Disk layout (one directory per model fingerprint, then per tenant):
//!
//! ```text
//! <root>/<fingerprint>/<tenant>/pages/<page sha256>.kvpg
//! <root>/<fingerprint>/<tenant>/manifests/<prefix sha256>.man
//! ```

use crate::model::{Decoder, SpecSnapshot};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// Default page size. A snapshot here is single-digit MiB, so this is tens to
/// a few hundred pages: small enough that branches share most of them, large
/// enough that the per-page bookkeeping is noise.
pub const DEFAULT_PAGE_SIZE: usize = 4 * 1024;
/// Refuse an absurd page size rather than allocate a page nobody can use.
pub const MAX_PAGE_SIZE: usize = 16 * 1024 * 1024;

const PAGE_MAGIC: &[u8; 4] = b"RBPG";
const MANIFEST_MAGIC: &[u8; 4] = b"RBPM";
const FORMAT_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// SHA-256: content addresses and checksums with no dependency.
// ---------------------------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0]);
        }
        // `update` counted the padding; the length is the message's, not the
        // padded stream's.
        self.total = bits / 8;
        // The buffer holds exactly 56 bytes here, so the 8-byte length fills
        // it and compresses. Feeding a whole 64-byte block instead would
        // leave its tail buffered and never compress the length at all.
        let saved = self.total;
        self.update(&bits.to_be_bytes());
        self.total = saved;
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(v);
        }
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Sha256::new()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 15) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// The cache identity of one tenant: a hash of org, owner and scope. Keeping
/// only the hash means a cache directory does not spell out who used it, and
/// two spellings of the same identity are the same tag.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TenantTag([u8; 16]);

impl TenantTag {
    pub fn of(org: &str, owner: &str, scope: &str) -> TenantTag {
        let mut h = Sha256::new();
        h.update(b"rebar-prefix-tenant-v1\0");
        h.update(org.as_bytes());
        h.update(&[0]);
        h.update(owner.as_bytes());
        h.update(&[0]);
        h.update(scope.as_bytes());
        let digest = h.finish();
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&digest[..16]);
        TenantTag(tag)
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn hex(&self) -> String {
        hex(&self.0)
    }
}

fn prefix_hash(tokens: &[u16]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"rebar-prefix-tokens-v1\0");
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.finish()
}

fn fingerprint_hash(fingerprint: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"rebar-model-fingerprint-v1\0");
    h.update(fingerprint.as_bytes());
    h.finish()
}

/// A tag for every piece of geometry a restore must agree on. Two handles with
/// the same ring but a different carry split would pass a naive size check and
/// then interpret the restored bytes differently, so the tag covers the
/// fields that shape interpretation, not just the sizes.
pub fn geometry_tag(d: &Decoder) -> u64 {
    let c = &d.cfg;
    let (key_order, ways, val, width) = d.index_geometry();
    let mut h = Sha256::new();
    h.update(b"rebar-prefix-geometry-v1\0");
    for v in [
        c.d,
        c.layers,
        c.heads,
        c.hd,
        c.cap,
        c.tile,
        c.band,
        c.window,
        c.win_kv,
        c.summary_tiles,
        c.summary_rate,
        c.sink_tiles,
        d.index_table_size(),
        key_order,
        ways,
        width,
    ] {
        h.update(&(v as u64).to_le_bytes());
    }
    let val = match val {
        crate::model::IndexVal::Tile => 0u8,
        crate::model::IndexVal::Byte => 1,
        crate::model::IndexVal::Logit => 2,
        crate::model::IndexVal::Next => 3,
    };
    h.update(&[val]);
    // Cross-fusion changes the KV later blocks write. A snapshot taken under
    // one injector configuration must not be restored under another, so the
    // identity joins the geometry. Zero is the baseline and contributes no
    // bytes, which keeps every existing cache key exactly as it was.
    let cross = d.cross_fusion_identity();
    if cross != 0 {
        h.update(b"cross-fusion-v1\0");
        h.update(&cross.to_le_bytes());
    }
    // The general injection changes the KV the same way, so its identity
    // joins the geometry beside it. Zero is the baseline and contributes no
    // bytes, which keeps every existing cache key exactly as it was.
    let inject = d.injection_identity();
    if inject != 0 {
        h.update(b"injection-v1\0");
        h.update(&inject.to_le_bytes());
    }
    // Deep fusion changes the input residual (and so the KV) at the
    // positions it targets. A page taken under one memory must not be
    // served to another or to the baseline; zero contributes no bytes, so
    // an unfused cache key is exactly what it was.
    let fusion = d.fusion_identity();
    if fusion != 0 {
        h.update(b"deep-fusion-v1\0");
        h.update(&fusion.to_le_bytes());
    }
    let digest = h.finish();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// Stats and outcomes
// ---------------------------------------------------------------------------

/// Counters for one cache. `bytes` is unique in-memory page payload,
/// `dedup_saved` is how much the sharing avoids (summed entry sizes minus
/// unique bytes), and `disk_bytes` is every file this cache owns on disk.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RbPrefixStats {
    pub puts: u64,
    pub hits: u64,
    pub misses: u64,
    pub disk_hits: u64,
    pub evictions: u64,
    pub corruption: u64,
    pub refused: u64,
    pub entries: u64,
    pub pages: u64,
    pub bytes: u64,
    pub dedup_saved: u64,
    pub disk_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GetOutcome {
    /// Restored. The handle is at the entry's recorded position.
    Hit,
    /// Nothing usable for this key: absent, evicted, corrupt or from another
    /// model/geometry.
    Miss,
    /// An entry exists but this request does not match it: wrong prefix
    /// length, wrong position, or a different geometry. Never restored.
    Refused,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PutError {
    /// The handle's position is not the end of the token prefix, so a
    /// snapshot now would not correspond to those tokens.
    PositionMismatch,
    /// The cache could not write its disk copy.
    Storage,
    /// The in-memory encoding could not be decoded back (a bug, not a miss).
    Decode,
}

// ---------------------------------------------------------------------------
// Internal bookkeeping
// ---------------------------------------------------------------------------

type PageHash = [u8; 32];
type PageKey = (TenantTag, PageHash);
type EntryKey = (TenantTag, PageHash);

struct Page {
    data: Arc<[u8]>,
    refs: usize,
    last_used: u64,
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct EntryMeta {
    tenant: TenantTag,
    prefix: PageHash,
    prefix_len: u64,
    position: u64,
    geometry: u64,
    total_len: u64,
    pages: Vec<PageHash>,
}

struct Entry {
    meta: EntryMeta,
    last_used: u64,
}

#[derive(Default)]
struct Inner {
    pages: HashMap<PageKey, Page>,
    entries: HashMap<EntryKey, Entry>,
    bytes: usize,
    disk_bytes: u64,
    clock: u64,
    stats: RbPrefixStats,
}

impl Inner {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn release(&mut self, entry: &Entry) {
        for hash in &entry.meta.pages {
            let key = (entry.meta.tenant, *hash);
            if let Some(page) = self.pages.get_mut(&key) {
                page.refs -= 1;
                if page.refs == 0 {
                    self.bytes -= page.data.len();
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Insert an entry and its pages, replacing any entry with the same key.
    /// `page_data` is parallel to `meta.pages`.
    fn install(&mut self, meta: EntryMeta, page_data: Vec<Arc<[u8]>>) {
        assert_eq!(meta.pages.len(), page_data.len());
        let key = (meta.tenant, meta.prefix);
        if let Some(old) = self.entries.remove(&key) {
            self.release(&old);
        }
        let now = self.tick();
        for (hash, data) in meta.pages.iter().zip(page_data) {
            let pk = (meta.tenant, *hash);
            match self.pages.get_mut(&pk) {
                Some(page) => {
                    page.refs += 1;
                    page.last_used = now;
                }
                None => {
                    self.bytes += data.len();
                    self.pages.insert(
                        pk,
                        Page {
                            data,
                            refs: 1,
                            last_used: now,
                        },
                    );
                }
            }
        }
        self.entries.insert(
            key,
            Entry {
                meta,
                last_used: now,
            },
        );
    }

    /// Evict least-recently-used entries until memory fits. The entry just
    /// installed is the newest, so it is evicted last; a cap smaller than one
    /// snapshot therefore stores nothing rather than exceeding the bound.
    fn enforce_memory(&mut self, max_bytes: usize) {
        if max_bytes == 0 {
            return;
        }
        while self.bytes > max_bytes && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
                .unwrap();
            if let Some(entry) = self.entries.remove(&victim) {
                self.release(&entry);
                self.stats.evictions += 1;
            }
        }
    }

    fn stats(&self) -> RbPrefixStats {
        let mut s = self.stats;
        s.entries = self.entries.len() as u64;
        s.pages = self.pages.len() as u64;
        s.bytes = self.bytes as u64;
        s.disk_bytes = self.disk_bytes;
        let logical: u64 = self.entries.values().map(|e| e.meta.total_len).sum();
        s.dedup_saved = logical.saturating_sub(self.bytes as u64);
        s
    }
}

// ---------------------------------------------------------------------------
// The cache
// ---------------------------------------------------------------------------

pub struct PrefixCache {
    inner: Mutex<Inner>,
    fingerprint: [u8; 32],
    disk_root: Option<PathBuf>,
    max_bytes: usize,
    max_disk_bytes: u64,
    page_size: usize,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl PrefixCache {
    /// A cache with an optional disk root. `fingerprint` names the model
    /// weights; two different models can never share a disk directory or a
    /// page, even under the same tenant.
    pub fn open(
        disk_root: Option<&Path>,
        fingerprint: &str,
        max_bytes: usize,
        max_disk_bytes: u64,
        page_size: usize,
    ) -> Result<PrefixCache, String> {
        if page_size == 0 || page_size > MAX_PAGE_SIZE {
            return Err(format!("page size {page_size} outside 1..={MAX_PAGE_SIZE}"));
        }
        let disk_root = match disk_root {
            None => None,
            Some(p) => {
                fs::create_dir_all(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?;
                Some(p.to_path_buf())
            }
        };
        let fingerprint = fingerprint_hash(fingerprint);
        let mut disk_bytes = 0u64;
        if let Some(root) = &disk_root {
            disk_bytes = dir_bytes(root);
        }
        let cache = PrefixCache {
            inner: Mutex::new(Inner {
                disk_bytes,
                ..Inner::default()
            }),
            fingerprint,
            disk_root,
            max_bytes,
            max_disk_bytes,
            page_size,
        };
        if cache.disk_root.is_some() && max_disk_bytes > 0 {
            let mut inner = cache.inner.lock().unwrap();
            cache.enforce_disk(&mut inner);
        }
        Ok(cache)
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    fn fp_hex(&self) -> String {
        hex(&self.fingerprint)
    }

    fn tenant_dir(&self, tenant: TenantTag) -> Option<PathBuf> {
        self.disk_root
            .as_ref()
            .map(|r| r.join(self.fp_hex()).join(tenant.hex()))
    }

    /// Snapshot the handle's current state under `tokens` for one tenant.
    ///
    /// The handle must be exactly at the end of the prefix: a snapshot taken
    /// one byte later would restore a state the tokens do not describe. The
    /// entry replaces any earlier one for the same tenant and prefix.
    pub fn put(&self, dec: &Decoder, tenant: TenantTag, tokens: &[u16]) -> Result<(), PutError> {
        if dec.position() != tokens.len() {
            return Err(PutError::PositionMismatch);
        }
        let position = dec.position() as u64;
        let geometry = geometry_tag(dec);
        let snap = dec.snapshot_full();
        let bytes = snap.encode();
        // Verify the encoding before it can ever be served back: a cache that
        // stores an undecodable page turns a miss into a crash later.
        if SpecSnapshot::decode(&bytes).is_none() {
            return Err(PutError::Decode);
        }
        let prefix = prefix_hash(tokens);
        let pages: Vec<&[u8]> = bytes.chunks(self.page_size).collect();
        let hashes: Vec<PageHash> = pages.iter().map(|p| sha256(p)).collect();
        let meta = EntryMeta {
            tenant,
            prefix,
            prefix_len: tokens.len() as u64,
            position,
            geometry,
            total_len: bytes.len() as u64,
            pages: hashes.clone(),
        };

        let mut inner = self.inner.lock().unwrap();
        inner.stats.puts += 1;
        let page_data: Vec<Arc<[u8]>> = pages
            .iter()
            .map(|p| Arc::<[u8]>::from(p.to_vec()))
            .collect();
        inner.install(meta.clone(), page_data);
        inner.enforce_memory(self.max_bytes);
        if self.disk_root.is_some() {
            self.write_disk(&mut inner, &meta, &pages)?;
            self.enforce_disk(&mut inner);
        }
        Ok(())
    }

    /// Restore the state cached for exactly this token prefix and tenant.
    ///
    /// A hit requires the prefix hash and length, the geometry tag and a
    /// position that is either fresh (0) or already the entry's position. The
    /// handle is left untouched on anything else.
    pub fn get(&self, dec: &mut Decoder, tenant: TenantTag, tokens: &[u16]) -> GetOutcome {
        let prefix = prefix_hash(tokens);
        let key: EntryKey = (tenant, prefix);
        let geometry = geometry_tag(dec);
        let position = dec.position();

        let mut inner = self.inner.lock().unwrap();
        let meta = match inner.entries.get(&key) {
            Some(e) => e.meta.clone(),
            None => {
                // Not in memory: a disk copy may still exist.
                match self.read_disk_meta(tenant, prefix) {
                    Some(m) => {
                        inner.stats.disk_hits += 1;
                        m
                    }
                    None => {
                        inner.stats.misses += 1;
                        return GetOutcome::Miss;
                    }
                }
            }
        };

        if meta.prefix_len != tokens.len() as u64
            || meta.geometry != geometry
            || (position != 0 && position as u64 != meta.position)
        {
            inner.stats.refused += 1;
            return GetOutcome::Refused;
        }

        // Collect the pages, loading from disk when memory has been evicted.
        let mut bufs: Vec<Arc<[u8]>> = Vec::with_capacity(meta.pages.len());
        for hash in &meta.pages {
            match inner.pages.get(&(tenant, *hash)) {
                Some(p) => bufs.push(p.data.clone()),
                None => match self.read_disk_page(tenant, *hash) {
                    Some(data) => bufs.push(data),
                    None => {
                        if self
                            .page_path(tenant, *hash)
                            .map(|p| p.exists())
                            .unwrap_or(false)
                        {
                            inner.stats.corruption += 1;
                            self.drop_disk_manifest(&mut inner, tenant, prefix);
                        }
                        inner.stats.misses += 1;
                        return GetOutcome::Miss;
                    }
                },
            }
        }
        let mut bytes = Vec::with_capacity(meta.total_len as usize);
        for b in &bufs {
            bytes.extend_from_slice(b);
        }
        if bytes.len() as u64 != meta.total_len {
            inner.stats.corruption += 1;
            inner.stats.misses += 1;
            self.drop_disk_manifest(&mut inner, tenant, prefix);
            return GetOutcome::Miss;
        }
        let Some(snap) = SpecSnapshot::decode(&bytes) else {
            inner.stats.corruption += 1;
            inner.stats.misses += 1;
            self.drop_disk_manifest(&mut inner, tenant, prefix);
            return GetOutcome::Miss;
        };
        // The encoded state must itself agree with the manifest: a page set
        // that decodes but names another position is a splice, not a hit.
        if snap.position() as u64 != meta.position {
            inner.stats.refused += 1;
            return GetOutcome::Refused;
        }

        // Keep the loaded copy for the next caller, then restore.
        let want_position = meta.position as usize;
        if !inner.entries.contains_key(&key) {
            inner.install(meta, bufs);
            inner.enforce_memory(self.max_bytes);
        }
        let now = inner.tick();
        if let Some(e) = inner.entries.get_mut(&key) {
            e.last_used = now;
        }
        dec.restore(snap);
        if dec.position() != want_position {
            inner.stats.refused += 1;
            return GetOutcome::Refused;
        }
        inner.stats.hits += 1;
        GetOutcome::Hit
    }

    pub fn stats(&self) -> RbPrefixStats {
        self.inner.lock().unwrap().stats()
    }

    /// Forget every entry of one tenant in memory and on disk. Other tenants
    /// keep their pages even when the content is identical.
    pub fn purge_tenant(&self, tenant: TenantTag) -> u64 {
        let mut inner = self.inner.lock().unwrap();
        let keys: Vec<EntryKey> = inner
            .entries
            .keys()
            .filter(|(t, _)| *t == tenant)
            .copied()
            .collect();
        let mut purged = 0u64;
        for k in keys {
            if let Some(e) = inner.entries.remove(&k) {
                inner.release(&e);
                purged += 1;
            }
        }
        if let Some(dir) = self.tenant_dir(tenant) {
            let removed = dir_bytes(&dir);
            if fs::remove_dir_all(&dir).is_ok() {
                inner.disk_bytes = inner.disk_bytes.saturating_sub(removed);
            }
        }
        purged
    }

    // -- disk ------------------------------------------------------------

    fn page_path(&self, tenant: TenantTag, hash: PageHash) -> Option<PathBuf> {
        Some(
            self.tenant_dir(tenant)?
                .join("pages")
                .join(format!("{}.kvpg", hex(&hash))),
        )
    }

    fn manifest_path(&self, tenant: TenantTag, prefix: PageHash) -> Option<PathBuf> {
        Some(
            self.tenant_dir(tenant)?
                .join("manifests")
                .join(format!("{}.man", hex(&prefix))),
        )
    }

    fn write_disk(
        &self,
        inner: &mut Inner,
        meta: &EntryMeta,
        pages: &[&[u8]],
    ) -> Result<(), PutError> {
        let Some(dir) = self.tenant_dir(meta.tenant) else {
            return Ok(());
        };
        let page_dir = dir.join("pages");
        let man_dir = dir.join("manifests");
        fs::create_dir_all(&page_dir).map_err(|_| PutError::Storage)?;
        fs::create_dir_all(&man_dir).map_err(|_| PutError::Storage)?;
        for (hash, payload) in meta.pages.iter().zip(pages) {
            let path = page_dir.join(format!("{}.kvpg", hex(hash)));
            if path.exists() {
                continue;
            }
            let mut body = Vec::with_capacity(48 + payload.len());
            body.extend_from_slice(PAGE_MAGIC);
            body.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
            body.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            body.extend_from_slice(&sha256(payload));
            body.extend_from_slice(payload);
            let written = write_atomic(&path, &body).map_err(|_| PutError::Storage)?;
            inner.disk_bytes += written;
        }
        let manifest = encode_manifest(&self.fingerprint, meta);
        let path = man_dir.join(format!("{}.man", hex(&meta.prefix)));
        let old = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let written = write_atomic(&path, &manifest).map_err(|_| PutError::Storage)?;
        inner.disk_bytes = inner.disk_bytes.saturating_sub(old) + written;
        Ok(())
    }

    fn read_disk_meta(&self, tenant: TenantTag, prefix: PageHash) -> Option<EntryMeta> {
        let path = self.manifest_path(tenant, prefix)?;
        let raw = fs::read(&path).ok()?;
        match decode_manifest(&raw, &self.fingerprint, tenant, prefix) {
            Some(meta) => Some(meta),
            None => {
                // A manifest that cannot be trusted is deleted, not retried.
                let _ = fs::remove_file(&path);
                None
            }
        }
    }

    fn read_disk_page(&self, tenant: TenantTag, hash: PageHash) -> Option<Arc<[u8]>> {
        let path = self.page_path(tenant, hash)?;
        let raw = fs::read(&path).ok()?;
        if raw.len() < 48 || &raw[..4] != PAGE_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().ok()?);
        if version != FORMAT_VERSION {
            return None;
        }
        let len = u64::from_le_bytes(raw[8..16].try_into().ok()?) as usize;
        let want = &raw[16..48];
        let payload = raw.get(48..48usize.checked_add(len)?)?;
        if sha256(payload) != *want {
            return None;
        }
        Some(Arc::from(payload.to_vec()))
    }

    fn drop_disk_manifest(&self, inner: &mut Inner, tenant: TenantTag, prefix: PageHash) {
        if let Some(path) = self.manifest_path(tenant, prefix) {
            if let Ok(m) = fs::metadata(&path) {
                inner.disk_bytes = inner.disk_bytes.saturating_sub(m.len());
            }
            let _ = fs::remove_file(path);
        }
    }

    /// Keep the disk copy under its cap by dropping the oldest manifests and
    /// then the pages no remaining manifest names.
    fn enforce_disk(&self, inner: &mut Inner) {
        if self.max_disk_bytes == 0 || inner.disk_bytes <= self.max_disk_bytes {
            return;
        }
        let Some(root) = &self.disk_root else { return };
        let fp_dir = root.join(self.fp_hex());
        loop {
            if inner.disk_bytes <= self.max_disk_bytes {
                break;
            }
            let mut oldest: Option<(SystemTime, PathBuf, u64)> = None;
            let tenants = match fs::read_dir(&fp_dir) {
                Ok(t) => t,
                Err(_) => break,
            };
            for entry in tenants.flatten() {
                let man_dir = entry.path().join("manifests");
                let Ok(files) = fs::read_dir(&man_dir) else {
                    continue;
                };
                for f in files.flatten() {
                    let Ok(md) = f.metadata() else { continue };
                    let when = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                    if oldest.as_ref().map(|(w, _, _)| when < *w).unwrap_or(true) {
                        oldest = Some((when, f.path(), md.len()));
                    }
                }
            }
            let Some((_, path, len)) = oldest else { break };
            let tenant_dir = path.parent().and_then(|p| p.parent());
            let _ = fs::remove_file(&path);
            inner.disk_bytes = inner.disk_bytes.saturating_sub(len);
            if let Some(dir) = tenant_dir {
                self.gc_pages(dir, &mut inner.disk_bytes);
            }
        }
    }

    /// Delete page files in `tenant_dir` that no remaining manifest names.
    fn gc_pages(&self, tenant_dir: &Path, disk_bytes: &mut u64) {
        let man_dir = tenant_dir.join("manifests");
        let mut referenced: std::collections::HashSet<String> = std::collections::HashSet::new();
        if let Ok(files) = fs::read_dir(&man_dir) {
            for f in files.flatten() {
                if let Ok(raw) = fs::read(&f.path()) {
                    // Parse without the tenant check: every manifest in this
                    // directory names pages that must not be collected.
                    if let Some(meta) = decode_manifest_body(&raw) {
                        for h in meta.pages {
                            referenced.insert(format!("{}.kvpg", hex(&h)));
                        }
                    }
                }
            }
        }
        if let Ok(files) = fs::read_dir(tenant_dir.join("pages")) {
            for f in files.flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if !referenced.contains(&name) {
                    if let Ok(md) = f.metadata() {
                        if fs::remove_file(f.path()).is_ok() {
                            *disk_bytes = disk_bytes.saturating_sub(md.len());
                        }
                    }
                }
            }
        }
    }
}

fn dir_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for e in entries.flatten() {
        let Ok(md) = e.metadata() else { continue };
        if md.is_dir() {
            total += dir_bytes(&e.path());
        } else {
            total += md.len();
        }
    }
    total
}

fn write_atomic(path: &Path, body: &[u8]) -> std::io::Result<u64> {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{}", std::process::id(), n));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(body)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(body.len() as u64)
}

fn encode_manifest(fingerprint: &[u8; 32], meta: &EntryMeta) -> Vec<u8> {
    let mut body = Vec::with_capacity(32 + 8 * 6 + 16 + 32 + meta.pages.len() * 32);
    body.extend_from_slice(fingerprint);
    body.extend_from_slice(&meta.geometry.to_le_bytes());
    body.extend_from_slice(meta.tenant.as_bytes());
    body.extend_from_slice(&meta.prefix);
    body.extend_from_slice(&meta.prefix_len.to_le_bytes());
    body.extend_from_slice(&meta.position.to_le_bytes());
    body.extend_from_slice(&meta.total_len.to_le_bytes());
    body.extend_from_slice(&(meta.pages.len() as u64).to_le_bytes());
    for h in &meta.pages {
        body.extend_from_slice(h);
    }
    let mut out = Vec::with_capacity(16 + body.len());
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&sha256(&body));
    out.extend_from_slice(&body);
    out
}

fn decode_manifest(
    raw: &[u8],
    fingerprint: &[u8; 32],
    tenant: TenantTag,
    prefix: PageHash,
) -> Option<EntryMeta> {
    let meta = decode_manifest_body(raw)?;
    if meta.tenant != tenant || meta.prefix != prefix {
        return None;
    }
    // The fingerprint lives at the head of the body.
    let body_at = 16 + 32;
    if raw.get(body_at..body_at + 32)? != fingerprint {
        return None;
    }
    Some(meta)
}

/// Parse a manifest without the tenant/fingerprint checks, for garbage
/// collection (which must see every tenant's references).
fn decode_manifest_body(raw: &[u8]) -> Option<EntryMeta> {
    if raw.len() < 48 || &raw[..4] != MANIFEST_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().ok()?);
    if version != FORMAT_VERSION {
        return None;
    }
    let len = u64::from_le_bytes(raw[8..16].try_into().ok()?) as usize;
    let want = &raw[16..48];
    let body = raw.get(48..48usize.checked_add(len)?)?;
    if sha256(body) != *want {
        return None;
    }
    let mut r = crate::codec::Reader::new(body);
    let mut fp = [0u8; 32];
    fp.copy_from_slice(r.raw(32)?);
    let geometry = r.u64()?;
    let mut t = [0u8; 16];
    t.copy_from_slice(r.raw(16)?);
    let mut p = [0u8; 32];
    p.copy_from_slice(r.raw(32)?);
    let prefix_len = r.u64()?;
    let position = r.u64()?;
    let total_len = r.u64()?;
    let n = r.usize()?;
    if n > r.remaining() / 32 {
        return None;
    }
    let mut pages = Vec::with_capacity(n);
    for _ in 0..n {
        let mut h = [0u8; 32];
        h.copy_from_slice(r.raw(32)?);
        pages.push(h);
    }
    if !r.done() {
        return None;
    }
    Some(EntryMeta {
        tenant: TenantTag(t),
        prefix: p,
        prefix_len,
        position,
        geometry,
        total_len,
        pages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump() -> Option<&'static str> {
        let p = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/rebar-intent-v3d.pt.rs.bin"
        );
        std::path::Path::new(p).exists().then_some(p)
    }

    fn load() -> Option<Decoder> {
        Some(Decoder::load(dump()?).unwrap())
    }

    fn tokens(n: usize, salt: u16) -> Vec<u16> {
        (0..n)
            .map(|i| ((i as u16).wrapping_mul(7).wrapping_add(salt)) % 256)
            .collect()
    }

    fn feed(dec: &mut Decoder, toks: &[u16]) {
        dec.prefill(toks);
    }

    fn temp_root(tag: &str) -> PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rebar-prefix-test-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn t() -> TenantTag {
        TenantTag::of("acme", "alice", "decode")
    }

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // A multi-block message crosses the buffered path.
        let long = vec![b'a'; 1000];
        assert_eq!(
            hex(&sha256(&long)),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
        // The padding boundary: up to 55 bytes the length word fits in the
        // same block, from 56 on it needs a block of its own. A finish() that
        // buffers the length instead of compressing it passes no vector here.
        for (n, want) in [
            (55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"),
            (56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"),
            (63, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"),
            (64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"),
            (65, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"),
        ] {
            assert_eq!(hex(&sha256(&vec![b'a'; n])), want, "length {n}");
        }
    }

    #[test]
    fn put_then_get_restores_the_same_row() {
        let Some(mut dec) = load() else { return };
        let cache = PrefixCache::open(None, "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        let prefix = tokens(300, 1);
        feed(&mut dec, &prefix);
        let before = dec.snapshot_full();
        let fresh = dec.step_all(&[65]);
        dec.restore(before);
        // Put at position 300, then rewind and restore.
        cache.put(&dec, t(), &prefix).unwrap();
        dec.reset();
        assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Hit);
        assert_eq!(dec.position(), prefix.len());
        let restored = dec.step_all(&[65]);
        assert_eq!(restored, fresh, "restored state did not replay");
        let s = cache.stats();
        assert_eq!(s.hits, 1);
        assert_eq!(s.puts, 1);
        assert!(s.pages > 1);
        assert_eq!(s.disk_bytes, 0);
    }

    #[test]
    fn tenants_never_share_pages() {
        let Some(mut dec) = load() else { return };
        let cache = PrefixCache::open(None, "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        let prefix = tokens(128, 2);
        feed(&mut dec, &prefix);
        cache.put(&dec, t(), &prefix).unwrap();
        let one = cache.stats().pages;
        let other = TenantTag::of("globex", "bob", "decode");
        cache.put(&dec, other, &prefix).unwrap();
        let two = cache.stats().pages;
        assert_eq!(two, one * 2, "identical content was shared across tenants");
        // Each tenant only sees its own entry.
        dec.reset();
        assert_eq!(cache.get(&mut dec, other, &prefix), GetOutcome::Hit);
        assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Hit);
        let third = TenantTag::of("acme", "alice", "train");
        assert_eq!(cache.get(&mut dec, third, &prefix), GetOutcome::Miss);
    }

    #[test]
    fn wrong_prefix_or_position_is_refused() {
        let Some(mut dec) = load() else { return };
        let cache = PrefixCache::open(None, "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        let prefix = tokens(96, 3);
        feed(&mut dec, &prefix);
        cache.put(&dec, t(), &prefix).unwrap();
        // A different token prefix of the same length is a miss.
        let mut other = prefix.clone();
        other[0] ^= 1;
        dec.reset();
        assert_eq!(cache.get(&mut dec, t(), &other), GetOutcome::Miss);
        // A truncated prefix is refused, not restored: the entry's length
        // does not match the request.
        assert_eq!(
            cache.get(&mut dec, t(), &prefix[..prefix.len() - 1]),
            GetOutcome::Miss
        );
        // A handle in the middle of another stream is refused: restoring
        // there would splice a prefix into a different position.
        feed(&mut dec, &tokens(40, 9));
        assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Refused);
        // The refused restore did not move the handle.
        assert_eq!(dec.position(), 40);
    }

    #[test]
    fn put_requires_the_handle_at_the_end_of_the_prefix() {
        let Some(mut dec) = load() else { return };
        let cache = PrefixCache::open(None, "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        feed(&mut dec, &tokens(50, 4));
        assert_eq!(
            cache.put(&dec, t(), &tokens(49, 4)),
            Err(PutError::PositionMismatch)
        );
        assert_eq!(cache.stats().puts, 0);
    }

    #[test]
    fn shared_pages_survive_leaf_eviction() {
        let Some(mut dec) = load() else { return };
        let big = PrefixCache::open(None, "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        let a = tokens(192, 5);
        feed(&mut dec, &a);
        big.put(&dec, t(), &a).unwrap();
        let mut ab = a.clone();
        ab.extend(tokens(96, 6));
        feed(&mut dec, &tokens(96, 6));
        big.put(&dec, t(), &ab).unwrap();
        let s = big.stats();
        assert_eq!(s.entries, 2);
        assert!(s.dedup_saved > 0, "branches shared no pages: {s:?}");
        let b_pages = {
            // The pages of the second entry alone.
            let inner = big.inner.lock().unwrap();
            inner
                .entries
                .get(&(t(), prefix_hash(&ab)))
                .unwrap()
                .meta
                .pages
                .len() as u64
        };
        let b_bytes = {
            let inner = big.inner.lock().unwrap();
            inner
                .entries
                .get(&(t(), prefix_hash(&ab)))
                .unwrap()
                .meta
                .total_len
        };

        // A cap that fits the newer branch but not both must evict the leaf
        // and keep every page the newer branch still names.
        let tight = PrefixCache::open(
            None,
            "model-a",
            b_bytes as usize + 4096,
            0,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        dec.reset();
        feed(&mut dec, &a);
        tight.put(&dec, t(), &a).unwrap();
        feed(&mut dec, &tokens(96, 6));
        tight.put(&dec, t(), &ab).unwrap();
        let s = tight.stats();
        assert_eq!(s.entries, 1, "the older leaf was not evicted: {s:?}");
        assert!(s.bytes as u64 <= b_bytes + 4096, "{s:?}");
        assert!(s.pages <= b_pages, "{s:?}");
        dec.reset();
        assert_eq!(tight.get(&mut dec, t(), &a), GetOutcome::Miss);
        assert_eq!(tight.get(&mut dec, t(), &ab), GetOutcome::Hit);
    }

    #[test]
    fn memory_cap_is_a_bound_and_a_tiny_cap_stores_nothing() {
        let Some(mut dec) = load() else { return };
        let cache = PrefixCache::open(None, "model-a", 1024, 0, DEFAULT_PAGE_SIZE).unwrap();
        feed(&mut dec, &tokens(64, 7));
        cache.put(&dec, t(), &tokens(64, 7)).unwrap();
        let s = cache.stats();
        assert_eq!(s.entries, 0);
        assert_eq!(s.bytes, 0);
        assert!(s.bytes as usize <= 1024);
    }

    #[test]
    fn disk_persists_across_instances_and_respects_its_cap() {
        let Some(mut dec) = load() else { return };
        let root = temp_root("disk");
        let prefix = tokens(160, 8);
        feed(&mut dec, &prefix);
        let before = dec.snapshot_full();
        let fresh = dec.step_all(&[66]);
        dec.restore(before);
        {
            let cache =
                PrefixCache::open(Some(&root), "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
            cache.put(&dec, t(), &prefix).unwrap();
            assert!(cache.stats().disk_bytes > 0);
        }
        // A new process would see the same files: a new instance must hit.
        {
            let cache =
                PrefixCache::open(Some(&root), "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
            dec.reset();
            assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Hit);
            assert!(cache.stats().disk_hits >= 1);
            assert_eq!(dec.step_all(&[66]), fresh);
        }
        // A different model fingerprint must not read those files.
        {
            let cache =
                PrefixCache::open(Some(&root), "model-b", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
            dec.reset();
            assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Miss);
        }
        // A one-byte disk cap evicts everything this cache just wrote.
        {
            let cache =
                PrefixCache::open(Some(&root), "model-a", 64 << 20, 1, DEFAULT_PAGE_SIZE).unwrap();
            let s = cache.stats();
            assert!(s.disk_bytes <= 1, "{s:?}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_corrupt_page_is_a_miss_not_a_crash() {
        let Some(mut dec) = load() else { return };
        let root = temp_root("corrupt");
        let prefix = tokens(128, 10);
        feed(&mut dec, &prefix);
        {
            let cache =
                PrefixCache::open(Some(&root), "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
            cache.put(&dec, t(), &prefix).unwrap();
        }
        // Flip one byte of one page, the way a torn write or bad sector would.
        let tenant_dir = root
            .join(hex(&fingerprint_hash("model-a")))
            .join(t().hex())
            .join("pages");
        let victim = fs::read_dir(&tenant_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .next()
            .unwrap();
        let mut raw = fs::read(&victim).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&victim, &raw).unwrap();

        let cache =
            PrefixCache::open(Some(&root), "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        dec.reset();
        assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Miss);
        assert!(cache.stats().corruption >= 1, "{:?}", cache.stats());
        assert_eq!(dec.position(), 0, "a corrupt page moved the handle");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn purge_tenant_leaves_the_others() {
        let Some(mut dec) = load() else { return };
        let root = temp_root("purge");
        let cache =
            PrefixCache::open(Some(&root), "model-a", 64 << 20, 0, DEFAULT_PAGE_SIZE).unwrap();
        let prefix = tokens(96, 11);
        feed(&mut dec, &prefix);
        let other = TenantTag::of("globex", "bob", "decode");
        cache.put(&dec, t(), &prefix).unwrap();
        cache.put(&dec, other, &prefix).unwrap();
        assert!(cache.stats().disk_bytes > 0);
        assert_eq!(cache.purge_tenant(t()), 1);
        let s = cache.stats();
        assert_eq!(s.entries, 1);
        dec.reset();
        assert_eq!(cache.get(&mut dec, t(), &prefix), GetOutcome::Miss);
        assert_eq!(cache.get(&mut dec, other, &prefix), GetOutcome::Hit);
        let _ = fs::remove_dir_all(&root);
    }
}
