//! Owner-scoped salience metadata for archive sections.
//!
//! What it remembers, per `(owner, document, section start)`:
//!
//! * `last_access` - the newest instant a retrieval returned the section;
//! * `accesses` - a saturating hit count;
//! * `strength` - bounded evidence in `[0, 1]`, raised by hits with a
//!   diminishing gain and lowered by Ebbinghaus half-life decay;
//! * `importance` - a kind prior: a user fact outranks assistant filler and a
//!   correction is pinned. Prior updates only ever raise the value (max), so
//!   repeated hits cannot inflate filler past a fact;
//! * `pinned` - correction/owner-explicit sections never decay.
//!
//! The fusion multiplier is deliberately small and bounded:
//! `1 + beta * strength * (0.5 + 0.5 * importance)`, beta clamped to
//! `[0, 0.1]`. It can break a near-tie inside the RRF ranking but cannot
//! outvote a lexical channel, because it only multiplies keys that a channel
//! already produced and its maximum lift is `1 + beta`.
//!
//! Persistence is a versioned JSON sidecar beside the archive. A missing,
//! corrupt, stale or future-version sidecar is an empty store, never an error:
//! the data is rebuildable from the archive plus accesses. Records carry their
//! owner in the key, every read filters by owner, and each owner is capped, so
//! one archive serving many owners cannot leak one owner's salience into
//! another's ranking.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// Sidecar file name inside the archive root.
pub const FILE: &str = "salience.json";
/// On-disk format version. v0 was the prototype row without `pinned`.
pub const VERSION: u32 = 1;

/// Importance priors. A correction is pinned because it is the owner saying
/// the earlier value was wrong; filler is the assistant's own prose.
pub const IMP_USER: f32 = 0.75;
pub const IMP_ASSISTANT: f32 = 0.40;
pub const IMP_UNKNOWN: f32 = 0.50;
pub const IMP_PINNED: f32 = 1.0;

/// Per-hit evidence gain and its floor, so a long tail of hits keeps moving
/// the number by a bounded amount instead of stalling at float precision.
const ACCESS_GAIN: f32 = 0.12;
const MIN_GAIN: f32 = 0.01;
const MAX_ACCESSES: u32 = 10_000;
/// Base half-life in days; importance scales it from 0.5x to 1.5x.
const HALF_LIFE_DAYS: f64 = 30.0;
/// A record below this strength and older than the retention window is gone.
const PRUNE_FLOOR: f32 = 0.02;
const PRUNE_DAYS: f64 = 180.0;
/// Default per-owner record cap (a 500-question benchmark touches far less).
pub const MAX_PER_OWNER: usize = 4096;

fn env_usize(name: &str, default: usize, lo: usize, hi: usize) -> usize {
    std::env::var(name).ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default).clamp(lo, hi)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(default)
}

/// Ranking salience is a switch, not a default: an archive that has never been
/// touched must rank exactly as it did before this module existed.
pub fn enabled() -> bool {
    matches!(std::env::var("ORG_SALIENCE").as_deref(), Ok("1") | Ok("true"))
}

/// Access recording is separate from ranking so a read-only replica can rank
/// with salience without writing the sidecar.
pub fn touch_enabled() -> bool {
    enabled() && !matches!(std::env::var("ORG_SALIENCE_TOUCH").as_deref(), Ok("0") | Ok("false"))
}

/// The fusion multiplier's bound. Clamped: a typo cannot turn a tie-break into
/// a lexical override.
pub fn beta() -> f64 {
    env_f64("ORG_SALIENCE_BETA", 0.02).clamp(0.0, 0.1)
}

/// Minimum seconds between sidecar saves from a long-lived daemon. Zero means
/// save every change (the CLI default: one search per process).
pub fn save_secs() -> i64 {
    env_f64("ORG_SALIENCE_SAVE_SECS", 0.0).max(0.0) as i64
}

pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// The kind prior one section contributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    pub importance: f32,
    pub pinned: bool,
}

impl Prior {
    pub fn new(importance: f32, pinned: bool) -> Self {
        Prior { importance: importance.clamp(0.0, 1.0), pinned }
    }
    /// Speaker + heading are the only signals the archive itself carries; a
    /// correction marker in the heading pins the section.
    pub fn from_section(speaker: &str, header: &str) -> Self {
        let head = header.to_ascii_lowercase();
        let pinned = ["correction", "actually", "instead", "is now", "no longer"]
            .iter().any(|m| head.contains(m));
        if pinned {
            return Prior::new(IMP_PINNED, true);
        }
        let sp = speaker.trim().to_ascii_lowercase();
        let importance = match sp.as_str() {
            "user" | "human" | "owner" => IMP_USER,
            "assistant" | "ai" | "model" => IMP_ASSISTANT,
            _ => IMP_UNKNOWN,
        };
        Prior::new(importance, false)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub owner: String,
    pub doc_id: String,
    pub start: u64,
    pub last_access: i64,
    pub accesses: u32,
    pub strength: f32,
    pub importance: f32,
    pub pinned: bool,
}

type Key = (String, String, u64);

impl Record {
    fn key(&self) -> Key {
        (self.owner.clone(), self.doc_id.clone(), self.start)
    }
    /// What the ranker sees in `[0, 1]`. A pinned correction is maximal; the
    /// rest is evidence tempered by how much the section matters.
    pub fn salience(&self) -> f32 {
        if self.pinned {
            return 1.0;
        }
        (self.strength * (0.5 + 0.5 * self.importance)).clamp(0.0, 1.0)
    }
}

/// A deterministic, owner-partitioned salience table.
#[derive(Clone, Debug, Default)]
pub struct SalienceStore {
    records: BTreeMap<Key, Record>,
    max_per_owner: usize,
}

impl SalienceStore {
    pub fn new() -> Self {
        Self { records: BTreeMap::new(), max_per_owner: MAX_PER_OWNER }
    }
    pub fn with_cap(max_per_owner: usize) -> Self {
        Self { records: BTreeMap::new(), max_per_owner: max_per_owner.max(1) }
    }
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn owner_len(&self, owner: &str) -> usize {
        self.records.keys().filter(|k| k.0 == owner).count()
    }
    pub fn get(&self, owner: &str, doc_id: &str, start: u64) -> Option<&Record> {
        self.records.get(&(owner.to_string(), doc_id.to_string(), start))
    }
    /// Every record in key order (owner, doc, start): deterministic ops output.
    pub fn records_sorted(&self) -> Vec<&Record> {
        self.records.values().collect()
    }

    /// One bounded hit: saturating count, diminishing strength, prior-max
    /// importance, and a per-owner cap enforced by evicting the weakest rows.
    pub fn observe(&mut self, owner: &str, doc_id: &str, start: u64, prior: Prior, ts: i64) {
        let key = (owner.to_string(), doc_id.to_string(), start);
        let rec = self.records.entry(key).or_insert_with(|| Record {
            owner: owner.to_string(), doc_id: doc_id.to_string(), start,
            last_access: ts, accesses: 0, strength: 0.0,
            importance: prior.importance, pinned: prior.pinned,
        });
        rec.accesses = rec.accesses.saturating_add(1).min(MAX_ACCESSES);
        rec.last_access = rec.last_access.max(ts);
        let gain = (ACCESS_GAIN * (1.0 - rec.strength)).max(MIN_GAIN);
        rec.strength = (rec.strength + gain).min(1.0);
        // max only: a later filler hit can never lower a user fact's prior
        rec.importance = rec.importance.max(prior.importance).min(1.0);
        rec.pinned |= prior.pinned;
        if rec.pinned {
            rec.importance = IMP_PINNED;
        }
        self.enforce_cap(owner);
    }

    fn enforce_cap(&mut self, owner: &str) {
        let over = self.owner_len(owner).saturating_sub(self.max_per_owner);
        if over == 0 {
            return;
        }
        let mut mine: Vec<(f32, i64, Key)> = self.records.iter()
            .filter(|(k, _)| k.0 == owner)
            .map(|(k, r)| (r.salience(), r.last_access, k.clone()))
            .collect();
        // weakest first, then oldest, then key: deterministic eviction
        mine.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (_, _, key) in mine.into_iter().take(over) {
            self.records.remove(&key);
        }
    }

    /// The RRF multiplier for one key. Bounded by `1 + beta` by construction.
    pub fn factor(&self, owner: &str, doc_id: &str, start: u64, beta: f64) -> f64 {
        if beta <= 0.0 {
            return 1.0;
        }
        match self.get(owner, doc_id, start) {
            Some(r) => 1.0 + beta.clamp(0.0, 0.1) * r.salience() as f64,
            None => 1.0,
        }
    }

    /// Ebbinghaus decay for one owner (a sleep-time pass, never a query).
    /// Pinned records are exempt; fully decayed records are pruned. Returns
    /// `(decayed, pruned)`.
    pub fn decay(&mut self, owner: &str, now: i64) -> (usize, usize) {
        let mut drop: Vec<Key> = Vec::new();
        let mut decayed = 0;
        let today = now as f64 / 86400.0;
        for (key, rec) in self.records.iter_mut() {
            if key.0 != owner || rec.pinned {
                continue;
            }
            // A rebuilt row has no access evidence yet; it is not 1970-old.
            if rec.accesses == 0 {
                continue;
            }
            let age_days = (today - rec.last_access as f64 / 86400.0).max(0.0);
            if age_days <= 0.0 {
                continue;
            }
            let half = HALF_LIFE_DAYS * (0.5 + rec.importance as f64);
            let keep = 0.5f64.powf(age_days / half);
            let before = rec.strength;
            rec.strength = (rec.strength as f64 * keep) as f32;
            if rec.strength != before {
                decayed += 1;
            }
            if rec.strength < PRUNE_FLOOR && age_days > PRUNE_DAYS {
                drop.push(key.clone());
            }
        }
        for key in &drop {
            self.records.remove(key);
        }
        (decayed, drop.len())
    }

    /// Drop records whose document left the archive (rebuild, not migration).
    pub fn retain_docs(&mut self, live: &HashSet<String>) -> usize {
        let before = self.records.len();
        self.records.retain(|k, _| live.contains(&k.1));
        before - self.records.len()
    }

    /// Recreate a record for every section, keeping the access evidence of
    /// records that still exist. Deterministic and idempotent.
    pub fn rebuild(&mut self, sections: &[(String, String, u64, Prior)], _ts: i64) -> usize {
        let mut live: HashSet<String> = HashSet::new();
        for (_, doc, _, _) in sections {
            live.insert(doc.clone());
        }
        self.retain_docs(&live);
        let mut seen: HashSet<Key> = HashSet::new();
        for (owner, doc, start, prior) in sections {
            let key = (owner.clone(), doc.clone(), *start);
            seen.insert(key.clone());
            match self.records.get_mut(&key) {
                Some(rec) => {
                    rec.importance = rec.importance.max(prior.importance);
                    rec.pinned |= prior.pinned;
                }
                None => {
                    self.records.insert(key.clone(), Record {
                        owner: owner.clone(), doc_id: doc.clone(), start: *start,
                        last_access: 0, accesses: 0, strength: 0.0,
                        importance: prior.importance, pinned: prior.pinned,
                    });
                }
            }
            if let Some(rec) = self.records.get(&key) {
                let owner = rec.owner.clone();
                self.enforce_cap(&owner);
            }
        }
        let before = self.records.len();
        self.records.retain(|k, _| seen.contains(k));
        before.saturating_sub(self.records.len())
    }

    /// Versioned JSON. Records are emitted in key order, so the same store
    /// always writes the same bytes.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(64 + self.records.len() * 128);
        out.push_str("{\"version\":");
        out.push_str(&VERSION.to_string());
        out.push_str(",\"records\":[");
        for (i, rec) in self.records.values().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"owner\":{},\"doc_id\":{},\"start\":{},\"last_access\":{},\"accesses\":{},\"strength\":{:?},\"importance\":{:?},\"pinned\":{}}}",
                json_str(&rec.owner), json_str(&rec.doc_id), rec.start,
                rec.last_access, rec.accesses, rec.strength, rec.importance,
                rec.pinned));
        }
        out.push_str("]}");
        out
    }

    /// Parse a sidecar. v0 (the prototype: no `pinned`, no `importance`) is
    /// migrated with a neutral kind prior; a future version returns `None` so
    /// the caller can refuse to overwrite it.
    pub fn from_json(text: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let obj = value.as_object()?;
        let version = obj.get("version").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        if version > VERSION {
            return None;
        }
        let rows = obj.get("records")?.as_array()?;
        let mut store = Self::new();
        for row in rows {
            let row = row.as_object()?;
            let owner = row.get("owner").and_then(|v| v.as_str())?.to_string();
            let doc_id = row.get("doc_id").and_then(|v| v.as_str())?.to_string();
            let start = row.get("start").and_then(|v| v.as_u64()).unwrap_or(0);
            let last_access = row.get("last_access").and_then(|v| v.as_i64()).unwrap_or(0);
            let accesses = row.get("accesses").and_then(|v| v.as_u64())
                .unwrap_or(1).min(MAX_ACCESSES as u64) as u32;
            let strength = row.get("strength").and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let importance = row.get("importance").and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(if version == 0 { IMP_UNKNOWN } else { IMP_UNKNOWN });
            let pinned = row.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false);
            let rec = Record {
                owner: owner.clone(), doc_id, start, last_access, accesses,
                strength: strength.clamp(0.0, 1.0),
                importance: importance.clamp(0.0, 1.0), pinned,
            };
            store.records.insert(rec.key(), rec);
        }
        for owner in store.records.keys().map(|k| k.0.clone()).collect::<HashSet<_>>() {
            store.enforce_cap(&owner);
        }
        Some(store)
    }

    pub fn load(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        Self::from_json(&text)
    }

    /// Atomic write (temp file + rename): a crash leaves the old sidecar.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        std::fs::write(&tmp, self.to_json().as_bytes())?;
        std::fs::rename(&tmp, path)
    }
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

/// The store plus its sidecar: what `Archive` holds behind one mutex.
#[derive(Debug, Default)]
pub struct Salience {
    store: SalienceStore,
    path: PathBuf,
    dirty: bool,
    last_save: i64,
    /// False when the sidecar is a newer format: read it, never overwrite it.
    writable: bool,
    last_error: Option<String>,
}

impl Salience {
    pub fn store(&self) -> &SalienceStore {
        &self.store
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    /// False when the sidecar is a newer format: readable, never overwritable.
    pub fn writable(&self) -> bool {
        self.writable
    }

    /// Open the sidecar beside an archive. Missing is empty; corrupt is empty
    /// and preserved under `.corrupt`; stale document rows are dropped and the
    /// cleaned sidecar written back (a rebuild, not a migration).
    pub fn open(root: &Path, live_docs: &HashSet<String>) -> Self {
        let path = root.join(FILE);
        let mut me = Salience {
            store: SalienceStore::with_cap(env_usize(
                "ORG_SALIENCE_MAX", MAX_PER_OWNER, 1, 1_000_000)),
            path: path.clone(), dirty: false, last_save: 0,
            writable: true, last_error: None,
        };
        if !path.exists() {
            return me;
        }
        match std::fs::read_to_string(&path) {
            Ok(text) => match SalienceStore::from_json(&text) {
                Some(store) => {
                    me.store = SalienceStore { max_per_owner: me.store.max_per_owner, ..store };
                    let dropped = me.store.retain_docs(live_docs);
                    if dropped > 0 {
                        me.dirty = true;
                        me.maybe_save(now_unix(), 0);
                    }
                }
                None => {
                    // A future version stays untouched; a corrupt one is kept
                    // aside so the next save cannot silently destroy evidence.
                    let version_future = text.contains("\"version\":")
                        && text.split("\"version\":").nth(1)
                            .and_then(|s| s.trim_start().split(|c: char| !c.is_ascii_digit()).next())
                            .and_then(|s| s.parse::<u32>().ok())
                            .map(|v| v > VERSION).unwrap_or(false);
                    if version_future {
                        me.writable = false;
                        me.last_error = Some(format!(
                            "{}: newer sidecar version, read-only", path.display()));
                    } else {
                        let bad = path.with_extension(format!("corrupt-{}", now_unix()));
                        let _ = std::fs::rename(&path, &bad);
                        me.last_error = Some(format!(
                            "{}: corrupt, moved to {}", path.display(), bad.display()));
                    }
                }
            },
            Err(e) => {
                me.last_error = Some(format!("{}: {e}", path.display()));
            }
        }
        me
    }

    pub fn factor(&self, owner: &str, doc_id: &str, start: u64, beta: f64) -> f64 {
        self.store.factor(owner, doc_id, start, beta)
    }

    pub fn touch(&mut self, owner: &str, doc_id: &str, start: u64, prior: Prior, ts: i64) {
        self.store.observe(owner, doc_id, start, prior, ts);
        self.dirty = true;
    }

    /// Save at most once per `min_secs`; returns whether it wrote.
    pub fn maybe_save(&mut self, now: i64, min_secs: i64) -> bool {
        if !self.dirty || !self.writable || self.path.as_os_str().is_empty() {
            return false;
        }
        if now.saturating_sub(self.last_save) < min_secs.max(0) {
            return false;
        }
        match self.store.save(&self.path) {
            Ok(()) => {
                self.dirty = false;
                self.last_save = now;
                self.last_error = None;
                true
            }
            Err(e) => {
                self.last_error = Some(format!("{}: {e}", self.path.display()));
                false
            }
        }
    }

    pub fn flush(&mut self) -> bool {
        self.maybe_save(now_unix(), 0)
    }

    pub fn decay_all(&mut self, now: i64) -> (usize, usize) {
        let owners: Vec<String> = self.store.records.keys().map(|k| k.0.clone())
            .collect::<HashSet<_>>().into_iter().collect();
        let mut decayed = 0;
        let mut pruned = 0;
        for owner in owners {
            let (d, p) = self.store.decay(&owner, now);
            decayed += d;
            pruned += p;
        }
        if decayed > 0 || pruned > 0 {
            self.dirty = true;
        }
        (decayed, pruned)
    }

    pub fn rebuild(&mut self, sections: &[(String, String, u64, Prior)], ts: i64) -> usize {
        let changed = self.store.rebuild(sections, ts);
        self.dirty = true;
        changed
    }
}

impl Drop for Salience {
    /// A daemon that exits with unsaved evidence must not lose it; the save is
    /// best-effort because a Drop cannot report an error.
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-salience-{}-{}-{}", std::process::id(), name,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().subsec_nanos()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn priors_rank_user_above_filler_and_pin_corrections() {
        let user = Prior::from_section("user", "## user: my wifi is net9");
        let filler = Prior::from_section("assistant", "## assistant: sure!");
        let fix = Prior::from_section("user", "actually the wifi is net7");
        assert!(user.importance > filler.importance);
        assert!(fix.pinned && fix.importance == IMP_PINNED);
        assert!(!user.pinned);
    }

    #[test]
    fn updates_are_bounded_and_saturating() {
        let mut s = SalienceStore::new();
        let prior = Prior::from_section("assistant", "");
        for i in 0..100_000 {
            s.observe("u", "d", 0, prior, i);
        }
        let r = s.get("u", "d", 0).unwrap();
        assert_eq!(r.accesses, MAX_ACCESSES);
        assert!(r.strength <= 1.0 && r.strength > 0.99);
        // importance never exceeded the kind prior
        assert!(r.importance <= prior.importance + f32::EPSILON);
        // and the composite stays in [0,1]
        assert!(r.salience() <= 1.0);
    }

    #[test]
    fn a_correction_pins_and_never_decays() {
        let mut s = SalienceStore::new();
        s.observe("u", "d", 0, Prior::from_section("user", "correction: it is net7"), 0);
        let before = s.get("u", "d", 0).unwrap().salience();
        let (decayed, _) = s.decay("u", 365 * 86_400);
        let after = s.get("u", "d", 0).unwrap();
        assert_eq!(decayed, 0);
        assert_eq!(after.salience(), before);
        assert!(after.pinned);
    }

    #[test]
    fn decay_is_monotone_and_prunes_only_past_retention() {
        let mut s = SalienceStore::new();
        s.observe("u", "d", 1, Prior::from_section("assistant", ""), 0);
        let start = s.get("u", "d", 1).unwrap().strength;
        s.decay("u", 10 * 86_400);
        let mid = s.get("u", "d", 1).unwrap().strength;
        assert!(mid < start && mid > 0.0);
        let (_, pruned) = s.decay("u", 400 * 86_400);
        assert_eq!(pruned, 1);
        assert!(s.get("u", "d", 1).is_none());
    }

    #[test]
    fn owners_are_isolated_in_reads_and_eviction() {
        let mut s = SalienceStore::with_cap(2);
        s.observe("alice", "d", 0, Prior::from_section("user", ""), 1);
        s.observe("bob", "d", 0, Prior::from_section("assistant", ""), 1);
        s.observe("bob", "d", 1, Prior::from_section("assistant", ""), 2);
        s.observe("bob", "d", 2, Prior::from_section("assistant", ""), 3);
        assert_eq!(s.owner_len("alice"), 1);
        assert_eq!(s.owner_len("bob"), 2);
        assert!(s.get("alice", "d", 0).is_some());
        assert!(s.get("bob", "d", 0).is_none(), "weakest bob row evicted");
        assert_eq!(s.factor("carol", "d", 0, 0.05), 1.0);
    }

    #[test]
    fn factor_is_bounded_by_beta_and_never_overrides_absence() {
        let mut s = SalienceStore::new();
        s.observe("u", "d", 0, Prior::new(1.0, true), 0);
        let f = s.factor("u", "d", 0, 0.02);
        assert!(f > 1.0 && f <= 1.02 + 1e-12);
        // an absurd beta is clamped, not honored
        assert!(s.factor("u", "d", 0, 100.0) <= 1.1);
        // no record: identity, even for a huge beta
        assert_eq!(s.factor("u", "other", 0, 100.0), 1.0);
        // zero/negative beta is off
        assert_eq!(s.factor("u", "d", 0, 0.0), 1.0);
    }

    #[test]
    fn json_roundtrip_is_exact_and_deterministic() {
        let mut s = SalienceStore::new();
        let vals = [(0.1f32, 0.2f32), (1.0 / 3.0, 0.75), (0.0, 1.0), (0.999999, 0.4)];
        for (i, (st, im)) in vals.iter().enumerate() {
            s.observe("u", "d", i as u64, Prior::new(*im, false), i as i64);
            let rec = s.records.get_mut(&("u".to_string(), "d".to_string(), i as u64)).unwrap();
            rec.strength = *st;
            rec.importance = *im;
        }
        let a = s.to_json();
        let back = SalienceStore::from_json(&a).unwrap();
        assert_eq!(back.to_json(), a);
        for r in s.records.values() {
            assert_eq!(back.get(&r.owner, &r.doc_id, r.start).unwrap(), r);
        }
    }

    #[test]
    fn v0_sidecar_migrates_and_future_version_is_refused() {
        let v0 = r#"{"version":0,"records":[{"owner":"u","doc_id":"d","start":5,"last_access":10,"accesses":2,"strength":0.5}]}"#;
        let s = SalienceStore::from_json(v0).unwrap();
        let r = s.get("u", "d", 5).unwrap();
        assert_eq!(r.importance, IMP_UNKNOWN);
        assert!(!r.pinned);
        assert_eq!(r.strength, 0.5);
        let future = r#"{"version":99,"records":[]}"#;
        assert!(SalienceStore::from_json(future).is_none());
    }

    #[test]
    fn rebuild_drops_stale_docs_keeps_evidence_and_is_idempotent() {
        let mut s = SalienceStore::new();
        s.observe("u", "keep", 0, Prior::from_section("user", ""), 7);
        s.observe("u", "gone", 0, Prior::from_section("user", ""), 7);
        let sections = vec![
            ("u".to_string(), "keep".to_string(), 0u64, Prior::from_section("assistant", "")),
            ("u".to_string(), "new".to_string(), 3u64, Prior::from_section("user", "")),
        ];
        s.rebuild(&sections, 8);
        assert!(s.get("u", "gone", 0).is_none());
        let keep = s.get("u", "keep", 0).unwrap();
        assert_eq!(keep.accesses, 1, "access evidence survives a rebuild");
        assert_eq!(keep.importance, IMP_USER, "prior maxes, never lowers");
        assert!(s.get("u", "new", 3).is_some());
        let once = s.to_json();
        s.rebuild(&sections, 9);
        assert_eq!(s.to_json(), once);
    }

    #[test]
    fn sidecar_roundtrips_and_corrupt_is_quarantined() {
        let dir = tmp("sidecar");
        let path = dir.join(FILE);
        let mut sal = Salience::open(&dir, &HashSet::new());
        assert!(sal.store().is_empty());
        sal.touch("u", "d", 1, Prior::from_section("user", ""), 5);
        assert!(sal.flush());
        assert!(path.exists());
        let mut again = Salience::open(&dir, &["d".to_string()].into_iter().collect());
        assert_eq!(again.store().len(), 1);
        assert!(again.factor("u", "d", 1, 0.02) > 1.0);
        // corrupt: empty store, file moved aside, a save rebuilds cleanly
        std::fs::write(&path, b"{not json").unwrap();
        let mut bad = Salience::open(&dir, &HashSet::new());
        assert!(bad.store().is_empty());
        assert!(bad.last_error().is_some());
        assert!(!dir.join(FILE).exists());
        bad.touch("u", "d", 1, Prior::from_section("user", ""), 6);
        assert!(bad.flush());
        assert!(path.exists());
    }

    #[test]
    fn future_sidecar_is_read_only() {
        let dir = tmp("future");
        std::fs::write(dir.join(FILE), r#"{"version":99,"records":[]}"#).unwrap();
        let mut sal = Salience::open(&dir, &HashSet::new());
        sal.touch("u", "d", 1, Prior::from_section("user", ""), 6);
        assert!(!sal.flush());
        let kept = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert!(kept.contains("\"version\":99"));
    }

    #[test]
    fn stale_sidecar_rows_are_rebuilt_away_on_open() {
        let dir = tmp("stale");
        let mut s = SalienceStore::new();
        s.observe("u", "gone", 0, Prior::from_section("user", ""), 1);
        s.observe("u", "live", 0, Prior::from_section("user", ""), 2);
        s.save(&dir.join(FILE)).unwrap();
        let sal = Salience::open(&dir, &["live".to_string()].into_iter().collect());
        assert_eq!(sal.store().len(), 1);
        let disk = SalienceStore::load(&dir.join(FILE)).unwrap();
        assert_eq!(disk.len(), 1, "the cleaned sidecar was written back");
    }

    #[test]
    fn lookup_cost_stays_bounded() {
        let mut s = SalienceStore::new();
        for i in 0..4096u64 {
            s.observe("u", &format!("d{i:04}"), i, Prior::from_section("user", ""), i as i64);
        }
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for i in 0..10_000u64 {
            acc += s.factor("u", &format!("d{:04}", i % 4096), i % 4096, 0.02);
        }
        let dt = t.elapsed();
        assert!(acc > 10_000.0);
        assert!(dt.as_millis() < 2000, "10k lookups took {dt:?}");
    }
}
