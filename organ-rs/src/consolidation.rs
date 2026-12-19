//! Sleep-time extractive consolidation of archive sections into community
//! cards.
//!
//! The pass is deliberately boring and auditable:
//!
//! 1. **Merge duplicate keys.** Two sections with the same owner and the same
//!    normalized text are one memory, not two. The survivor keeps every
//!    `SourceRef` of the merged rows, so merging removes double counting
//!    without removing provenance.
//! 2. **Rebuild entity clusters.** Each section contributes entity terms
//!    (capitalized names and code-like runs). Sections that share entities are
//!    weighted by Jaccard similarity and clustered by label propagation, a
//!    deterministic, allocation-light pass that needs no embedding model.
//! 3. **Extract dated cards.** A community becomes one card: a date range, the
//!    community's top entity labels, and verbatim excerpts from its members,
//!    each tagged with its date and `doc#start`. Nothing is rewritten by a
//!    model; every line is a bounded slice of stored text.
//!
//! Persistence is a versioned JSON sidecar beside the archive, owner-scoped
//! and atomic (temp file + rename). A missing, corrupt, stale or future-version
//! sidecar is an empty/read-only store, never an error. Cards are rebuildable
//! from the archive, so consolidation is idempotent: the same archive always
//! produces the same bytes, and a crash leaves the previous sidecar intact.
//!
//! Per-owner caps bound the sidecar (`ORG_CONSOLIDATE_MAX`, default 2000
//! cards), each card is bounded (`ORG_CONSOLIDATE_BYTES`, default 2048 bytes),
//! and the item scan is bounded per owner (`ORG_CONSOLIDATE_ITEMS`). The pass
//! runs only when asked (`rebar-organ consolidate`, the daemon `consolidate`
//! op, or an explicit call), never inside a query.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::{fnv_hash, json_str, stem, SourceRef};

/// Sidecar file name inside the archive root.
pub const FILE: &str = "consolidation.json";
/// On-disk format version.
pub const VERSION: u32 = 1;
/// Default cards kept per owner (the "2k" cap).
pub const MAX_CARDS_PER_OWNER: usize = 2000;
/// Default byte budget of one card's text.
pub const CARD_BYTES: usize = 2048;
/// Default sections analysed per owner.
pub const MAX_ITEMS_PER_OWNER: usize = 100_000;
/// Excerpts per card and their size.
pub const MAX_EXCERPTS: usize = 8;
pub const EXCERPT_CHARS: usize = 220;
/// SourceRefs carried by one card; the rest are counted, not silently lost.
pub const MAX_SOURCES: usize = 64;
/// Bytes of one section read for analysis (a card never needs more).
pub const TEXT_MAX: usize = 16 * 1024;

const JACCARD_MIN: f32 = 0.2;
const MAX_NEIGHBORS: usize = 32;
const MAX_ITERS: usize = 12;
const MIN_COMMUNITY: usize = 2;
/// An entity in more than `max(n / 10, 4)` sections is too common to cluster.
const MAX_DF_DIV: usize = 10;
const MAX_DF_FLOOR: usize = 4;
/// Hard cap on an entity's posting length used for pairwise Jaccard: even
/// when `n` is large, pair generation stays bounded.
const MAX_CLUSTER_DF: usize = 64;

fn env_usize(name: &str, default: usize, lo: usize, hi: usize) -> usize {
    std::env::var(name).ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default).clamp(lo, hi)
}

fn env_f32(name: &str, default: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name).ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(default).clamp(lo, hi)
}

/// The pass is a switch, not a default: an archive that was never consolidated
/// behaves exactly as before this module existed.
pub fn enabled() -> bool {
    matches!(std::env::var("ORG_CONSOLIDATE").as_deref(), Ok("1") | Ok("true"))
}

pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Tunables, resolved once per pass from the environment.
#[derive(Clone, Debug)]
pub struct Config {
    pub max_cards_per_owner: usize,
    pub card_bytes: usize,
    pub max_items_per_owner: usize,
    pub jaccard_min: f32,
    pub max_excerpts: usize,
    pub max_sources: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            max_cards_per_owner: MAX_CARDS_PER_OWNER,
            card_bytes: CARD_BYTES,
            max_items_per_owner: MAX_ITEMS_PER_OWNER,
            jaccard_min: JACCARD_MIN,
            max_excerpts: MAX_EXCERPTS,
            max_sources: MAX_SOURCES,
        }
    }
}

impl Config {
    pub fn from_env() -> Self {
        let d = Config::default();
        Config {
            max_cards_per_owner: env_usize("ORG_CONSOLIDATE_MAX", d.max_cards_per_owner, 1, 1_000_000),
            card_bytes: env_usize("ORG_CONSOLIDATE_BYTES", d.card_bytes, 128, 64 * 1024),
            max_items_per_owner: env_usize("ORG_CONSOLIDATE_ITEMS", d.max_items_per_owner, 64, 10_000_000),
            jaccard_min: env_f32("ORG_CONSOLIDATE_JACCARD", d.jaccard_min, 0.01, 1.0),
            max_excerpts: env_usize("ORG_CONSOLIDATE_EXCERPTS", d.max_excerpts, 1, 64),
            max_sources: env_usize("ORG_CONSOLIDATE_SOURCES", d.max_sources, 1, 4096),
        }
    }
}

/// One live section as the consolidator sees it. `text` is bounded; the ref
/// keeps the exact byte range of the whole section.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub owner: String,
    pub doc_id: String,
    pub version: u32,
    pub start: u64,
    pub end: u64,
    pub section: String,
    pub turn: u32,
    pub speaker: String,
    pub date_min: u64,
    pub date_max: u64,
    pub text: String,
}

impl Item {
    pub fn source(&self) -> SourceRef {
        SourceRef {
            doc_id: self.doc_id.clone(),
            version: self.version,
            start: self.start,
            end: self.end,
            section: self.section.clone(),
        }
    }

    /// Whitespace-collapsed, lowercased text: the duplicate key.
    fn norm_key(&self) -> (u64, u64) {
        let mut out = String::with_capacity(self.text.len());
        let mut space = false;
        for ch in self.text.chars() {
            if ch.is_whitespace() {
                space = true;
                continue;
            }
            if space && !out.is_empty() {
                out.push(' ');
            }
            space = false;
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
        let bytes = out.as_bytes();
        (fnv_hash(bytes), bytes.len() as u64)
    }
}

/// One consolidated card. `text` is extractive; `sources` is the provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub owner: String,
    pub key: String,
    pub date_min: u64,
    pub date_max: u64,
    pub members: u32,
    /// Sections folded into members because their text was a duplicate.
    pub merged: u32,
    pub entities: Vec<String>,
    pub text: String,
    pub sources: Vec<SourceRef>,
    pub sources_truncated: u32,
}

impl Card {
    fn strength(&self) -> (u32, u64, &str) {
        (self.members, self.date_max, &self.key)
    }
}

/// What one pass did, for the CLI/daemon reply.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub owners: usize,
    pub sections: usize,
    pub duplicates: usize,
    pub items_skipped: usize,
    pub communities: usize,
    pub cards: usize,
    pub kept: usize,
    pub evicted: usize,
    pub bytes: usize,
    pub ms: u128,
}

impl Report {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"owners\":{},\"sections\":{},\"duplicates\":{},\"items_skipped\":{},\"communities\":{},\"cards\":{},\"kept\":{},\"evicted\":{},\"bytes\":{},\"ms\":{}}}",
            self.owners, self.sections, self.duplicates, self.items_skipped,
            self.communities, self.cards, self.kept, self.evicted, self.bytes, self.ms)
    }
}

fn date_str(yyyymmdd: u64) -> String {
    if yyyymmdd < 10_000_000 || yyyymmdd > 99_999_999 {
        return "undated".to_string();
    }
    format!("{:04}-{:02}-{:02}",
        yyyymmdd / 10_000, (yyyymmdd / 100) % 100, yyyymmdd % 100)
}

/// Entity terms of one section: capitalized names and code-like runs. Lowercase
/// prose is not an entity, and neither are the pronouns/openers every turn has.
fn entity_terms(text: &str, header: &str) -> BTreeSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "but", "for", "with", "from", "have", "has", "had", "was",
        "were", "are", "is", "it", "its", "this", "that", "these", "those",
        "you", "your", "yours", "i", "me", "my", "we", "our", "us", "they",
        "them", "their", "he", "she", "his", "her", "him", "what", "when",
        "where", "which", "who", "how", "why", "there", "here", "then", "than",
        "just", "like", "can", "could", "would", "should", "will", "shall",
        "may", "might", "must", "not", "all", "any", "one", "two", "also",
        "really", "actually", "yes", "yeah", "okay", "ok", "sure", "hi",
        "hello", "thanks", "thank", "please", "today", "yesterday",
        "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "january", "february", "march", "april", "may",
        "june", "july", "august", "september", "october", "november",
        "december", "user", "assistant", "system", "turn",
    ];
    let mut out = BTreeSet::new();
    let mut scan = |s: &str| {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let word = &s[start..i];
                let capital = word.as_bytes()[0].is_ascii_uppercase();
                let code = word.bytes().any(|b| b.is_ascii_digit());
                let lower = word.to_ascii_lowercase();
                if word.len() >= 3 && (capital || code) && !STOP.contains(&lower.as_str()) {
                    let st = stem(&lower);
                    if st.len() >= 2 {
                        out.insert(st);
                    }
                }
            } else {
                i += 1;
            }
        }
    };
    scan(text);
    scan(header);
    out
}

/// Human-readable entity labels for a card: the same capitalized/code-like
/// runs, lowercased with a possessive stripped, so a card says "atlas" rather
/// than the stem "atla" while clustering still matches on stems.
fn entity_labels(text: &str, header: &str) -> BTreeSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "but", "for", "with", "from", "have", "has", "had", "was",
        "were", "are", "is", "it", "its", "this", "that", "these", "those",
        "you", "your", "i", "me", "my", "we", "our", "us", "they", "them",
        "their", "he", "she", "his", "her", "him", "what", "when", "where",
        "which", "who", "how", "why", "there", "here", "then", "than", "just",
        "like", "can", "could", "would", "should", "will", "shall", "may",
        "might", "must", "not", "all", "any", "one", "two", "also", "really",
        "actually", "yes", "yeah", "okay", "ok", "sure", "hi", "hello",
        "thanks", "thank", "please", "today", "yesterday", "tomorrow",
        "user", "assistant", "system", "turn",
    ];
    let mut out = BTreeSet::new();
    let mut scan = |s: &str| {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let word = s[start..i].to_ascii_lowercase();
                let capital = s.as_bytes()[start].is_ascii_uppercase();
                let code = s[start..i].bytes().any(|b| b.is_ascii_digit());
                let word = word.strip_suffix("'s").unwrap_or(&word).to_string();
                if word.len() >= 3 && (capital || code) && !STOP.contains(&word.as_str()) {
                    out.insert(word);
                }
            } else {
                i += 1;
            }
        }
    };
    scan(text);
    scan(header);
    out
}

/// Jaccard-weighted neighbours of every item: at most `MAX_NEIGHBORS` per item,
/// strongest first, ties broken by index so the graph is deterministic.
fn neighbours(items: &[Item]) -> (Vec<Vec<(u32, f32)>>, Vec<Vec<u32>>) {
    let n = items.len();
    let mut sets: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut names: Vec<String> = Vec::new();
    let mut ids: HashMap<String, u32> = HashMap::new();
    for it in items {
        let mut s: Vec<u32> = Vec::new();
        for term in entity_terms(&it.text, &it.section) {
            let id = match ids.get(&term) {
                Some(&id) => id,
                None => {
                    let id = names.len() as u32;
                    names.push(term.clone());
                    ids.insert(term, id);
                    id
                }
            };
            s.push(id);
        }
        s.sort_unstable();
        s.dedup();
        sets.push(s);
    }
    let mut df: HashMap<u32, u32> = HashMap::new();
    for s in &sets {
        for &e in s {
            *df.entry(e).or_default() += 1;
        }
    }
    let max_df = (n / MAX_DF_DIV).max(MAX_DF_FLOOR) as u32;
    let mut postings: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (i, s) in sets.iter().enumerate() {
        for &e in s {
            let d = df.get(&e).copied().unwrap_or(0);
            if d <= max_df && d <= MAX_CLUSTER_DF as u32 {
                postings.entry(e).or_default().push(i as u32);
            }
        }
    }
    let mut shared: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for rows in postings.values() {
        if rows.len() < 2 {
            continue;
        }
        for a in 0..rows.len() {
            for b in (a + 1)..rows.len() {
                *shared.entry((rows[a], rows[b])).or_default() += 1;
            }
        }
    }
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for ((i, j), inter) in shared {
        let (i, j) = (i as usize, j as usize);
        let union = sets[i].len() + sets[j].len() - inter as usize;
        if union == 0 {
            continue;
        }
        let jac = inter as f32 / union as f32;
        if jac >= JACCARD_MIN {
            adj[i].push((j as u32, jac));
            adj[j].push((i as u32, jac));
        }
    }
    for list in adj.iter_mut() {
        list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        list.truncate(MAX_NEIGHBORS);
    }
    (adj, sets)
}

/// Label propagation: every item starts as its own community and adopts the
/// heaviest label among its Jaccard neighbours until nothing changes. In-place
/// updates in index order make it deterministic; ties go to the smaller label.
pub fn cluster(items: &[Item]) -> Vec<Vec<usize>> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let (adj, _) = neighbours(items);
    let mut label: Vec<u32> = (0..n as u32).collect();
    for _ in 0..MAX_ITERS {
        let mut changed = 0usize;
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mut votes: BTreeMap<u32, f32> = BTreeMap::new();
            for &(j, w) in &adj[i] {
                *votes.entry(label[j as usize]).or_default() += w;
            }
            let best = votes.iter()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
                .map(|(&l, _)| l);
            if let Some(best) = best {
                if best != label[i] {
                    label[i] = best;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, &l) in label.iter().enumerate() {
        groups.entry(l).or_default().push(i);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().collect();
    // Stable order independent of the label ids: by first member.
    out.sort_by_key(|g| g[0]);
    out
}

/// Collapse whitespace and cut on a char boundary at most `max` chars.
fn collapse(s: &str, max: usize) -> String {
    let mut out = String::with_capacity(s.len().min(max + 16));
    let mut space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            if out.chars().count() >= max {
                break;
            }
            out.push(' ');
        }
        space = false;
        if out.chars().count() >= max {
            break;
        }
        out.push(ch);
    }
    if out.chars().count() >= max && out.chars().count() < s.trim().chars().count() {
        out.push('…');
    }
    out
}

/// One bounded excerpt: the first sentence-ish slice of a section, verbatim.
fn excerpt(text: &str) -> String {
    let flat = collapse(text, EXCERPT_CHARS);
    if flat.chars().count() < 40 {
        return flat;
    }
    // Prefer a sentence end in the last half of the slice.
    let chars: Vec<char> = flat.chars().collect();
    let floor = chars.len() / 2;
    for i in (floor..chars.len()).rev() {
        if matches!(chars[i], '.' | '!' | '?') {
            return chars[..=i].iter().collect();
        }
    }
    flat
}

fn card_key(owner: &str, refs: &[SourceRef]) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let prime = 0x100_0000_01b3u64;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
    };
    feed(owner.as_bytes());
    feed(b"\x1f");
    for r in refs {
        feed(r.doc_id.as_bytes());
        feed(b"\x1e");
        feed(&r.version.to_le_bytes());
        feed(&r.start.to_le_bytes());
        feed(b"\x1d");
    }
    format!("{h:016x}")
}

/// Counters of one pass, so the CLI/daemon reply is measured, not guessed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Consolidated {
    pub cards: Vec<Card>,
    pub owners: usize,
    pub sections: usize,
    pub duplicates: usize,
    pub items_skipped: usize,
    pub communities: usize,
}

/// The whole pass over already-collected items. Pure: no I/O, no clock beyond
/// the dates carried by the items, so a test can assert exact idempotence.
pub fn consolidate(items: &[Item], cfg: &Config) -> Vec<Card> {
    consolidate_report(items, cfg).cards
}

/// The pass with its counters (the card extractor itself).
pub fn consolidate_report(items: &[Item], cfg: &Config) -> Consolidated {
    let mut by_owner: BTreeMap<&str, Vec<&Item>> = BTreeMap::new();
    for it in items {
        by_owner.entry(it.owner.as_str()).or_default().push(it);
    }
    let mut cards: Vec<Card> = Vec::new();
    let (n_owners, n_sections) = (by_owner.len(), items.len());
    let mut duplicates = 0usize;
    let mut skipped_total = 0usize;
    let mut communities_total = 0usize;
    for (owner, mut mine) in by_owner {
        // Deterministic input order regardless of scan order.
        mine.sort_by(|a, b| (a.doc_id.as_str(), a.start).cmp(&(b.doc_id.as_str(), b.start)));
        // 1. merge duplicate keys (owner + normalized text)
        let mut seen: BTreeMap<(u64, u64), usize> = BTreeMap::new();
        let mut canon: Vec<&Item> = Vec::new();
        let mut extra: Vec<Vec<SourceRef>> = Vec::new();
        for it in mine {
            let key = it.norm_key();
            match seen.get(&key) {
                Some(&i) => {
                    extra[i].push(it.source());
                    duplicates += 1;
                }
                None => {
                    seen.insert(key, canon.len());
                    canon.push(it);
                    extra.push(Vec::new());
                }
            }
        }
        // 2. bound the scan per owner: newest first, then key order.
        let mut skipped = 0usize;
        if canon.len() > cfg.max_items_per_owner {
            let mut order: Vec<usize> = (0..canon.len()).collect();
            order.sort_by(|&a, &b| {
                (canon[b].date_max, canon[b].doc_id.as_str(), canon[b].start)
                    .cmp(&(canon[a].date_max, canon[a].doc_id.as_str(), canon[a].start))
            });
            let keep: HashSet<usize> = order.into_iter().take(cfg.max_items_per_owner).collect();
            skipped = canon.len() - keep.len();
            let mut i = 0usize;
            canon.retain(|_| { let k = keep.contains(&i); i += 1; k });
            let mut j = 0usize;
            extra.retain(|_| { let k = keep.contains(&j); j += 1; k });
        }
        // 3. cluster the deduplicated items
        let owned: Vec<Item> = canon.iter().map(|it| (*it).clone()).collect();
        let communities = cluster(&owned);
        // 4. extract one card per non-trivial community
        for group in communities {
            if group.len() < MIN_COMMUNITY {
                continue;
            }
            communities_total += 1;
            // Split a community that would overflow the source cap instead of
            // truncating provenance: each card cites at most `max_sources`
            // refs and every member is cited by exactly one of them.
            let mut chunk: Vec<usize> = Vec::new();
            let mut chunk_refs = 0usize;
            for &m in &group {
                let r = 1 + extra[m].len();
                if !chunk.is_empty() && chunk_refs + r > cfg.max_sources {
                    if let Some(card) = build_card(owner, &owned, &extra, &chunk, cfg) {
                        cards.push(card);
                    }
                    chunk.clear();
                    chunk_refs = 0;
                }
                chunk.push(m);
                chunk_refs += r;
            }
            if !chunk.is_empty() {
                if let Some(card) = build_card(owner, &owned, &extra, &chunk, cfg) {
                    cards.push(card);
                }
            }
        }
        skipped_total += skipped;
    }
    // 5. deterministic global order and per-owner cap
    cards.sort_by(|a, b| {
        a.owner.cmp(&b.owner)
            .then(b.strength().cmp(&a.strength()))
            .then(a.key.cmp(&b.key))
    });
    let mut per_owner: BTreeMap<String, usize> = BTreeMap::new();
    cards.retain(|c| {
        let n = per_owner.entry(c.owner.clone()).or_default();
        *n += 1;
        *n <= cfg.max_cards_per_owner
    });
    Consolidated {
        cards, owners: n_owners, sections: n_sections, duplicates,
        items_skipped: skipped_total, communities: communities_total,
    }
}

fn build_card(
    owner: &str,
    items: &[Item],
    extra: &[Vec<SourceRef>],
    group: &[usize],
    cfg: &Config,
) -> Option<Card> {
    let mut members: Vec<usize> = group.to_vec();
    members.sort_by(|&a, &b| {
        (items[a].date_min == 0, items[a].date_min, items[a].doc_id.as_str(), items[a].start)
            .cmp(&(items[b].date_min == 0, items[b].date_min, items[b].doc_id.as_str(), items[b].start))
    });
    let mut date_min = 0u64;
    let mut date_max = 0u64;
    for &i in &members {
        let it = &items[i];
        if it.date_min > 0 {
            date_min = if date_min == 0 { it.date_min } else { date_min.min(it.date_min) };
        }
        if it.date_max > 0 {
            date_max = date_max.max(it.date_max);
        }
    }
    if date_min == 0 { date_min = date_max; }
    // Entity labels: most frequent in the community, ties alphabetical.
    let mut freq: BTreeMap<String, usize> = BTreeMap::new();
    for &i in &members {
        for e in entity_labels(&items[i].text, &items[i].section) {
            *freq.entry(e).or_default() += 1;
        }
    }
    let mut entities: Vec<(usize, String)> = freq.into_iter().map(|(e, n)| (n, e)).collect();
    entities.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    entities.truncate(8);
    let entities: Vec<String> = entities.into_iter().map(|(_, e)| e).collect();
    // Provenance: every member ref plus the merged duplicates, bounded.
    let mut all_refs: Vec<SourceRef> = Vec::new();
    for &i in &members {
        all_refs.push(items[i].source());
        all_refs.extend(extra[i].iter().cloned());
    }
    all_refs.sort_by(|a, b| {
        (a.doc_id.as_str(), a.version, a.start, a.end)
            .cmp(&(b.doc_id.as_str(), b.version, b.start, b.end))
    });
    all_refs.dedup_by(|a, b| a.doc_id == b.doc_id && a.version == b.version && a.start == b.start);
    let total_refs = all_refs.len();
    all_refs.truncate(cfg.max_sources);
    let sources_truncated = (total_refs - all_refs.len()) as u32;
    let key = card_key(owner, &all_refs);
    // Extractive text: header plus verbatim dated excerpts, hard byte cap.
    let mut text = format!(
        "## community card · owner={} · {}..{} · {} memories · entities: {}\n",
        owner, date_str(date_min), date_str(date_max), members.len(),
        if entities.is_empty() { "-".to_string() } else { entities.join(", ") });
    let mut shown = 0usize;
    for &i in &members {
        if shown >= cfg.max_excerpts || text.len() >= cfg.card_bytes {
            break;
        }
        let ex = excerpt(&items[i].text);
        if ex.is_empty() {
            continue;
        }
        let line = format!(
            "- [{}] {}: {} [{}#{}]\n",
            date_str(items[i].date_min.max(items[i].date_max)),
            if items[i].speaker.is_empty() { "section" } else { items[i].speaker.as_str() },
            ex, items[i].doc_id, items[i].start);
        if text.len() + line.len() > cfg.card_bytes {
            break;
        }
        text.push_str(&line);
        shown += 1;
    }
    if shown == 0 && members.is_empty() {
        return None;
    }
    // A card with no extractable line still carries provenance, but an empty
    // body is noise: keep only cards that quote something.
    if shown == 0 {
        return None;
    }
    let merged: u32 = members.iter().map(|&i| extra[i].len() as u32).sum();
    Some(Card {
        owner: owner.to_string(),
        key,
        date_min,
        date_max,
        members: members.len() as u32,
        merged,
        entities,
        text,
        sources: all_refs,
        sources_truncated,
    })
}

// ---------------------------------------------------------------- store ----

fn source_json(r: &SourceRef) -> String {
    format!(
        "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{}}}",
        json_str(&r.doc_id), r.version, r.start, r.end, json_str(&r.section))
}

fn source_from(v: &serde_json::Value) -> Option<SourceRef> {
    let o = v.as_object()?;
    Some(SourceRef {
        doc_id: o.get("doc_id")?.as_str()?.to_string(),
        version: o.get("version")?.as_u64().unwrap_or(1) as u32,
        start: o.get("start")?.as_u64().unwrap_or(0),
        end: o.get("end")?.as_u64().unwrap_or(0),
        section: o.get("section").and_then(|v| v.as_str()).unwrap_or("").to_string(),
    })
}

fn card_json(c: &Card) -> String {
    let ents: Vec<String> = c.entities.iter().map(|e| json_str(e)).collect();
    let srcs: Vec<String> = c.sources.iter().map(source_json).collect();
    format!(
        "{{\"owner\":{},\"key\":{},\"date_min\":{},\"date_max\":{},\"members\":{},\"merged\":{},\"entities\":[{}],\"text\":{},\"sources\":[{}],\"sources_truncated\":{}}}",
        json_str(&c.owner), json_str(&c.key), c.date_min, c.date_max,
        c.members, c.merged, ents.join(","), json_str(&c.text),
        srcs.join(","), c.sources_truncated)
}

/// Owner-partitioned, capped card table. Key order makes the bytes stable.
#[derive(Clone, Debug, Default)]
pub struct ConsolidationStore {
    records: BTreeMap<(String, String), Card>,
    max_per_owner: usize,
}

impl ConsolidationStore {
    pub fn new() -> Self {
        Self { records: BTreeMap::new(), max_per_owner: MAX_CARDS_PER_OWNER }
    }
    pub fn with_cap(max_per_owner: usize) -> Self {
        Self { records: BTreeMap::new(), max_per_owner: max_per_owner.max(1) }
    }
    pub fn len(&self) -> usize { self.records.len() }
    pub fn is_empty(&self) -> bool { self.records.is_empty() }
    pub fn owner_len(&self, owner: &str) -> usize {
        self.records.keys().filter(|k| k.0 == owner).count()
    }
    pub fn get(&self, owner: &str, key: &str) -> Option<&Card> {
        self.records.get(&(owner.to_string(), key.to_string()))
    }
    /// Cards of one owner, strongest first; `owner == ""` means every owner.
    pub fn cards(&self, owner: &str, limit: usize) -> Vec<&Card> {
        let mut out: Vec<&Card> = self.records.values()
            .filter(|c| owner.is_empty() || c.owner == owner)
            .collect();
        out.sort_by(|a, b| b.strength().cmp(&a.strength()));
        out.truncate(limit);
        out
    }
    pub fn insert(&mut self, card: Card) {
        let owner = card.owner.clone();
        self.records.insert((card.owner.clone(), card.key.clone()), card);
        self.enforce_cap(&owner);
    }
    fn enforce_cap(&mut self, owner: &str) {
        let over = self.owner_len(owner).saturating_sub(self.max_per_owner);
        if over == 0 { return; }
        let mut mine: Vec<((u32, u64, String), (String, String))> = self.records.iter()
            .filter(|(k, _)| k.0 == owner)
            .map(|(k, c)| {
                let st = c.strength();
                ((st.0, st.1, st.2.to_string()), k.clone())
            })
            .collect();
        // weakest first: fewest members, oldest, then key
        mine.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, key) in mine.into_iter().take(over) {
            self.records.remove(&key);
        }
    }
    /// Drop cards citing a document that left the archive.
    pub fn retain_docs(&mut self, live: &HashSet<String>) -> usize {
        let before = self.records.len();
        self.records.retain(|_, c| c.sources.iter().all(|r| live.contains(&r.doc_id)));
        before - self.records.len()
    }
    pub fn clear(&mut self) { self.records.clear(); }

    pub fn to_json(&self) -> String {
        let rows: Vec<String> = self.records.values().map(card_json).collect();
        format!("{{\"version\":{},\"records\":[{}]}}", VERSION, rows.join(","))
    }

    pub fn from_json(text: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let obj = value.as_object()?;
        let version = obj.get("version").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        if version > VERSION { return None; }
        let rows = obj.get("records")?.as_array()?;
        let mut store = Self::new();
        let mut bad = 0usize;
        for row in rows {
            let Some(o) = row.as_object() else { bad += 1; continue };
            let (Some(owner), Some(key)) = (
                o.get("owner").and_then(|v| v.as_str()),
                o.get("key").and_then(|v| v.as_str()),
            ) else { bad += 1; continue };
            let owner = owner.to_string();
            let sources: Vec<SourceRef> = o.get("sources").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(source_from).collect()).unwrap_or_default();
            let card = Card {
                owner: owner.clone(),
                key: key.to_string(),
                date_min: o.get("date_min").and_then(|v| v.as_u64()).unwrap_or(0),
                date_max: o.get("date_max").and_then(|v| v.as_u64()).unwrap_or(0),
                members: o.get("members").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                merged: o.get("merged").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                entities: o.get("entities").and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default(),
                text: o.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                sources,
                sources_truncated: o.get("sources_truncated").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            };
            store.records.insert((owner.clone(), card.key.clone()), card);
            store.enforce_cap(&owner);
        }
        // Some rows salvage into a store; a sidecar where nothing parses is
        // corrupt and must be quarantined rather than silently emptied.
        if store.is_empty() && bad > 0 {
            return None;
        }
        Some(store)
    }

    pub fn load(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        Self::from_json(&text)
    }

    /// Atomic write: a crash leaves the previous sidecar, never a torn one.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        std::fs::write(&tmp, self.to_json().as_bytes())?;
        std::fs::rename(&tmp, path)
    }
}

/// Store plus sidecar, held behind one mutex by the archive.
#[derive(Debug, Default)]
pub struct Consolidation {
    store: ConsolidationStore,
    path: PathBuf,
    dirty: bool,
    last_save: i64,
    writable: bool,
    last_error: Option<String>,
}

impl Consolidation {
    pub fn store(&self) -> &ConsolidationStore { &self.store }
    pub fn path(&self) -> &Path { &self.path }
    pub fn last_error(&self) -> Option<&str> { self.last_error.as_deref() }
    pub fn writable(&self) -> bool { self.writable }

    /// Missing is empty; corrupt is quarantined; future version is read-only;
    /// rows citing documents that left the archive are dropped and rewritten.
    pub fn open(root: &Path, live_docs: &HashSet<String>) -> Self {
        let path = root.join(FILE);
        let mut me = Consolidation {
            store: ConsolidationStore::with_cap(
                env_usize("ORG_CONSOLIDATE_MAX", MAX_CARDS_PER_OWNER, 1, 1_000_000)),
            path: path.clone(), dirty: false, last_save: 0,
            writable: true, last_error: None,
        };
        if !path.exists() { return me; }
        match std::fs::read_to_string(&path) {
            Ok(text) => match ConsolidationStore::from_json(&text) {
                Some(store) => {
                    me.store = ConsolidationStore { max_per_owner: me.store.max_per_owner, ..store };
                    let dropped = me.store.retain_docs(live_docs);
                    if dropped > 0 {
                        me.dirty = true;
                        me.maybe_save(now_unix(), 0);
                    }
                }
                None => {
                    let future = text.split("\"version\":").nth(1)
                        .and_then(|s| s.trim_start().split(|c: char| !c.is_ascii_digit()).next())
                        .and_then(|s| s.parse::<u32>().ok())
                        .map(|v| v > VERSION).unwrap_or(false);
                    if future {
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
            Err(e) => me.last_error = Some(format!("{}: {e}", path.display())),
        }
        me
    }

    pub fn replace(&mut self, cards: Vec<Card>) -> usize {
        self.store.clear();
        for c in cards { self.store.insert(c); }
        self.dirty = true;
        self.store.len()
    }

    pub fn maybe_save(&mut self, now: i64, min_secs: i64) -> bool {
        if !self.dirty || !self.writable || self.path.as_os_str().is_empty() {
            return false;
        }
        if now.saturating_sub(self.last_save) < min_secs.max(0) { return false; }
        match self.store.save(&self.path) {
            Ok(()) => { self.dirty = false; self.last_save = now; self.last_error = None; true }
            Err(e) => { self.last_error = Some(format!("{}: {e}", self.path.display())); false }
        }
    }

    pub fn flush(&mut self) -> bool { self.maybe_save(now_unix(), 0) }

    pub fn stats_json(&self) -> String {
        let mut owners: BTreeMap<&str, usize> = BTreeMap::new();
        let mut bytes = 0usize;
        for c in self.store.records.values() {
            *owners.entry(c.owner.as_str()).or_default() += 1;
            bytes += c.text.len();
        }
        let owners_json: Vec<String> = owners.iter()
            .map(|(o, n)| format!("{}:{}", json_str(o), n)).collect();
        format!(
            "{{\"path\":{},\"cards\":{},\"owners\":{{{}}},\"bytes\":{},\"writable\":{},\"error\":{}}}",
            json_str(&self.path.display().to_string()), self.store.len(),
            owners_json.join(","), bytes, self.writable,
            match self.last_error() {
                Some(e) => json_str(e),
                None => "null".to_string(),
            })
    }

    pub fn cards_json(&self, owner: &str, limit: usize) -> String {
        let rows: Vec<String> = self.store.cards(owner, limit).into_iter()
            .map(|c| format!(
                "{{\"owner\":{},\"key\":{},\"date_min\":{},\"date_max\":{},\"members\":{},\"merged\":{},\"entities\":{},\"text\":{},\"sources\":{},\"sources_truncated\":{}}}",
                json_str(&c.owner), json_str(&c.key), c.date_min, c.date_max,
                c.members, c.merged,
                {
                    let e: Vec<String> = c.entities.iter().map(|x| json_str(x)).collect();
                    format!("[{}]", e.join(","))
                },
                json_str(&c.text),
                {
                    let s: Vec<String> = c.sources.iter().map(source_json).collect();
                    format!("[{}]", s.join(","))
                },
                c.sources_truncated))
            .collect();
        format!("{{\"ok\":true,\"cards\":[{}]}}", rows.join(","))
    }
}

impl Drop for Consolidation {
    /// Best-effort save of pending cards when the handle goes away.
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

// ---------------------------------------------------------------- tests ----

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-consolidate-{}-{}-{}", std::process::id(), name,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().subsec_nanos()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn item(owner: &str, doc: &str, start: u64, date: u64, speaker: &str, text: &str) -> Item {
        Item {
            owner: owner.to_string(), doc_id: doc.to_string(), version: 1,
            start, end: start + text.len() as u64, section: format!("## {speaker}"),
            turn: start as u32, speaker: speaker.to_string(),
            date_min: date, date_max: date, text: text.to_string(),
        }
    }

    fn cfg() -> Config { Config::default() }

    #[test]
    fn duplicate_keys_merge_and_keep_every_source() {
        let items = vec![
            item("u", "a", 0, 20240101, "user", "My wifi password is Net9."),
            item("u", "b", 0, 20240102, "assistant", "my   WIFI password is NET9."),
            item("u", "c", 0, 20240103, "user", "The Net9 router needs a reboot."),
        ];
        let cards = consolidate(&items, &cfg());
        let wifi = cards.iter().find(|c| c.text.contains("wifi")).unwrap();
        assert_eq!(wifi.members, 2, "duplicate text is one memory, the Net9 row is another");
        assert_eq!(wifi.merged, 1);
        assert!(wifi.sources.iter().any(|s| s.doc_id == "a"));
        assert!(wifi.sources.iter().any(|s| s.doc_id == "b"));
    }

    #[test]
    fn shared_entities_cluster_and_unrelated_sections_do_not() {
        let items = vec![
            item("u", "a", 0, 20240101, "user", "Project Atlas budget review with Dana."),
            item("u", "b", 0, 20240102, "assistant", "Atlas budget looks fine, Dana agreed."),
            item("u", "c", 0, 20240103, "user", "Sourdough Starter smells strange, asked Baker."),
            item("u", "d", 0, 20240104, "assistant", "Baker said feed the Sourdough Starter rye."),
        ];
        let cards = consolidate(&items, &cfg());
        assert_eq!(cards.len(), 2, "two coherent communities");
        let atlas = cards.iter().find(|c| c.sources.iter().any(|s| s.doc_id == "a")).unwrap();
        assert_eq!(atlas.members, 2);
        assert!(atlas.sources.iter().all(|s| s.doc_id == "a" || s.doc_id == "b"));
    }

    #[test]
    fn owners_never_share_a_card() {
        let items = vec![
            item("alice", "a", 0, 20240101, "user", "Atlas budget for Alice."),
            item("alice", "b", 0, 20240102, "user", "Atlas budget again."),
            item("bob", "c", 0, 20240101, "user", "Atlas budget for Bob."),
            item("bob", "d", 0, 20240102, "user", "Atlas budget again."),
        ];
        let cards = consolidate(&items, &cfg());
        assert_eq!(cards.len(), 2);
        for c in &cards {
            assert!(c.sources.iter().all(|s| s.doc_id == "a" || s.doc_id == "b"
                || c.owner == "bob" && (s.doc_id == "c" || s.doc_id == "d")),
                "card {} leaked another owner's source", c.owner);
            let owner = &c.owner;
            let docs: HashSet<&str> = c.sources.iter().map(|s| s.doc_id.as_str()).collect();
            assert!(docs.iter().all(|d| {
                items.iter().any(|i| i.doc_id == *d && i.owner == *owner)
            }));
        }
    }

    #[test]
    fn output_is_deterministic_under_input_permutation() {
        let mut items = vec![
            item("u", "a", 0, 20240105, "user", "Atlas budget with Dana."),
            item("u", "b", 0, 20240103, "user", "Atlas plan with Dana."),
            item("u", "c", 0, 20240104, "assistant", "Dana sent the Atlas invoice."),
            item("u", "d", 0, 20240101, "user", "Unrelated bakery order."),
            item("u", "e", 0, 20240102, "user", "Bakery order for Friday."),
        ];
        let a = consolidate(&items, &cfg());
        items.reverse();
        let b = consolidate(&items, &cfg());
        assert_eq!(a, b, "the same archive always writes the same cards");
    }

    #[test]
    fn per_owner_cap_keeps_the_strongest_deterministically() {
        let mut items = Vec::new();
        // Five 3-member communities, each with its own entity.
        for g in 0..5 {
            for m in 0..3 {
                items.push(item("u", &format!("g{g}m{m}"), 0, 20240101 + g,
                    "user", &format!("Widget{g} number {m} discussed.")));
            }
        }
        let c = Config { max_cards_per_owner: 2, ..cfg() };
        let cards = consolidate(&items, &c);
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].owner, "u");
        // Equal members: newest date wins, then key order.
        assert!(cards.iter().all(|x| x.members == 3));
        let again = consolidate(&items, &c);
        assert_eq!(cards, again);
    }

    #[test]
    fn every_excerpt_is_traceable_to_a_source() {
        let items = vec![
            item("u", "a", 10, 20240101, "user", "Atlas budget was 40 dollars."),
            item("u", "b", 20, 20240102, "assistant", "Atlas budget is now 50 dollars."),
            item("u", "c", 30, 20240103, "user", "Atlas budget approved by Dana."),
        ];
        let cards = consolidate(&items, &cfg());
        assert_eq!(cards.len(), 1);
        let card = &cards[0];
        for line in card.text.lines().filter(|l| l.starts_with("- [")) {
            let marker = line.rsplit('[').next().unwrap().trim_end_matches(']');
            let (doc, start) = marker.split_once('#').unwrap();
            assert!(card.sources.iter().any(|s| s.doc_id == doc
                && s.start == start.parse::<u64>().unwrap()),
                "excerpt {line:?} has no SourceRef");
        }
        for s in &card.sources {
            assert!(items.iter().any(|i| i.doc_id == s.doc_id && i.start == s.start
                && s.end <= i.end), "invented source {s:?}");
        }
    }

    #[test]
    fn card_is_bounded_and_never_rewrites_text() {
        let items: Vec<Item> = (0..4).map(|i| item("u", &format!("d{i}"), 0,
            20240101 + i, "user",
            &format!("Atlas budget detail {i} {}", "more detail ".repeat(500)))).collect();
        let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let c = Config { card_bytes: 512, ..cfg() };
        let cards = consolidate(&items, &c);
        assert!(!cards.is_empty());
        for card in &cards {
            assert!(card.text.len() <= 512, "card {} bytes", card.text.len());
            for line in card.text.lines().filter(|l| l.starts_with("- [")) {
                let ex = line.split(": ").nth(1).unwrap()
                    .split(" [").next().unwrap_or("")
                    .trim_end_matches(|ch| ch == '…' || ch == '\n').trim();
                assert!(items.iter().any(|it| flat(&it.text).contains(ex)),
                    "excerpt {ex:?} is not a slice of the stored text");
            }
        }
    }

    #[test]
    fn sidecar_roundtrip_is_exact_and_owner_scoped() {
        let items = vec![
            item("u", "a", 0, 20240101, "user", "Atlas budget."),
            item("u", "b", 0, 20240102, "user", "Atlas plan."),
        ];
        let cards = consolidate(&items, &cfg());
        let mut store = ConsolidationStore::new();
        for c in cards { store.insert(c); }
        let text = store.to_json();
        let back = ConsolidationStore::from_json(&text).unwrap();
        assert_eq!(back.to_json(), text);
        assert_eq!(back.owner_len("u"), 1);
        assert_eq!(back.owner_len("v"), 0);
        assert_eq!(back.cards("v", 10).len(), 0);
    }

    #[test]
    fn future_version_is_read_only_and_corrupt_is_quarantined() {
        let dir = tmp("sidecar");
        std::fs::write(dir.join(FILE), r#"{"version":99,"records":[]}"#).unwrap();
        let mut c = Consolidation::open(&dir, &HashSet::new());
        assert!(!c.writable());
        c.replace(Vec::new());
        assert!(!c.flush());
        assert!(std::fs::read_to_string(dir.join(FILE)).unwrap().contains("\"version\":99"));
        // corrupt
        let dir = tmp("corrupt");
        std::fs::write(dir.join(FILE), b"{not json").unwrap();
        let c = Consolidation::open(&dir, &HashSet::new());
        assert!(c.store().is_empty());
        assert!(c.last_error().is_some());
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn stale_sources_are_rebuilt_away_on_open() {
        let dir = tmp("stale");
        let items = vec![
            item("u", "live", 0, 20240101, "user", "Atlas budget."),
            item("u", "live2", 0, 20240102, "user", "Atlas plan."),
        ];
        let cards = consolidate(&items, &cfg());
        let mut store = ConsolidationStore::new();
        for c in cards { store.insert(c); }
        store.save(&dir.join(FILE)).unwrap();
        let live: HashSet<String> = ["live".to_string(), "live2".to_string()].into_iter().collect();
        let c = Consolidation::open(&dir, &live);
        assert_eq!(c.store().len(), 1);
        // one source left the archive: the card is dropped, not half-cited
        let live: HashSet<String> = ["live".to_string()].into_iter().collect();
        let c = Consolidation::open(&dir, &live);
        assert_eq!(c.store().len(), 0);
    }

    #[test]
    fn replace_is_idempotent_and_flushes_atomically() {
        let dir = tmp("flush");
        let mut c = Consolidation::open(&dir, &HashSet::new());
        let items = vec![
            item("u", "a", 0, 20240101, "user", "Atlas budget."),
            item("u", "b", 0, 20240102, "user", "Atlas plan."),
        ];
        let cards = consolidate(&items, &cfg());
        c.replace(cards.clone());
        assert!(c.flush());
        let first = std::fs::read_to_string(dir.join(FILE)).unwrap();
        c.replace(cards);
        assert!(c.flush());
        let second = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert_eq!(first, second, "a second pass writes identical bytes");
        let leftovers: Vec<_> = std::fs::read_dir(&dir).unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains("tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "no temp file survives a save");
    }

    #[test]
    fn large_communities_split_without_losing_provenance() {
        let items: Vec<Item> = (0..4).map(|i| item("u", &format!("d{i}"), i,
            20240101 + i, "user", &format!("Atlas plan number {i} with Dana."))).collect();
        let c = Config { max_sources: 2, ..cfg() };
        let cards = consolidate(&items, &c);
        assert_eq!(cards.len(), 2, "one community split across two cards");
        let mut seen: HashSet<String> = HashSet::new();
        for card in &cards {
            assert_eq!(card.sources_truncated, 0, "no provenance is dropped");
            for s in &card.sources { seen.insert(s.doc_id.clone()); }
        }
        assert_eq!(seen.len(), 4, "every member is cited by some card");
    }

    #[test]
    fn empty_and_tiny_inputs_are_safe() {
        assert!(consolidate(&[], &cfg()).is_empty());
        let one = vec![item("u", "a", 0, 20240101, "user", "Atlas.")];
        assert!(consolidate(&one, &cfg()).is_empty(), "a singleton is not a community");
        let blank = vec![
            item("u", "a", 0, 0, "user", ""),
            item("u", "b", 0, 0, "user", ""),
        ];
        assert!(consolidate(&blank, &cfg()).is_empty(), "no text, no card");
    }
}
