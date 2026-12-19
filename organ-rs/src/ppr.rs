//! Entity-passage personalized PageRank as a seventh retrieval channel.
//!
//! The organ already fuses six channels (BM25, exact case, field, date, byte
//! trigram, learned selector). Each of them matches the query's *surface*
//! against one section at a time; none of them can return a session that
//! shares no query term with the question but is tied to it through an
//! entity (the "Assistant" of an earlier session, a project name, a city).
//! This module adds that missing walk:
//!
//! 1. At index time (lazily, from the real archive sections) each section is
//!    reduced to a deterministic set of entity keys. A key is the folded,
//!    stemmed spelling of a content token or of a capitalised span, so
//!    `München`/`Munchen`, `running`/`run` and `New York`/`new-york` meet in
//!    the same node, and scripts without case (CJK bigrams) still produce
//!    nodes. No language-specific NER model is involved.
//! 2. Sections and entities form a bipartite graph stored as two CSR
//!    arrays (entity -> sections, section -> entities), so one power
//!    iteration is two linear scans with no hash lookups.
//! 3. A query seeds the entities it mentions (capped, most specific first),
//!    each seed weighted by HippoRAG's node specificity `1 / degree`, and
//!    personalized PageRank with damping 0.85 spreads that mass to the
//!    sections. Section mass is L1-normalised before it is turned into a
//!    reciprocal-rank-fusion contribution.
//!
//! Entity nodes are owner-scoped: two tenants that both mention "Alice"
//! get two nodes, so mass can never cross an owner boundary even when the
//! query is not scoped. Section output is filtered through the same
//! [`ScopeMask`] as every other channel, and seeds are only taken from
//! entities that have at least one in-scope section.
//!
//! The graph is derived state: it persists in a per-shard sidecar
//! (`index/ppr-<nn>.bin`) with its own magic, version, document-set
//! fingerprint, section count and FNV checksum. A missing, stale, corrupt
//! or older-version sidecar is rebuilt from that shard's documents; a
//! failed rebuild disables the channel for the shard instead of failing
//! the query. Opening is lazy (first PPR use) and bounded by explicit caps
//! on entities, edges, iterations and file size.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Fusion bit of the PPR channel (the six existing channels use 1..=32).
pub const PPR_CHANNEL_BIT: u8 = 64;
/// Sidecar layout version. Bump whenever extraction or the graph layout
/// changes: an older sidecar is then rebuilt, never misread.
pub const PPR_VERSION: u32 = 1;
pub const PPR_MAGIC: &[u8; 8] = b"ORGPPR01";
/// Default for the feature gate. Flipped only by a verified benchmark win.
pub const PPR_DEFAULT_ENABLED: bool = false;

const PPR_MAX_FILE_BYTES: u64 = 512 << 20;
const PPR_MAX_ITERS: usize = 100;
pub(crate) const PPR_HARD_MAX_ENTITIES: usize = 1 << 20;
const PPR_HARD_MAX_EDGES: usize = 4 << 20;
/// Ceiling for the merged cross-shard graph (the per-shard ceiling is
/// `PPR_HARD_MAX_EDGES`).
const PPR_HARD_MAX_TOTAL_EDGES: usize = 16 << 20;
const PPR_HARD_MAX_OWNERS: usize = 1 << 16;
const PPR_MAX_ALIAS_BYTES: usize = 4096;
const PPR_ALIAS_FORMS_MAX: usize = 6;
const PPR_MAX_ENTITIES_PER_SECTION: usize = 256;
const PPR_MAX_SECTIONS_PER_ENTITY_SCAN: usize = 4096;

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name).ok()
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off" | ""))
}
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}
fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
        .filter(|v: &f32| v.is_finite()).unwrap_or(default)
}
fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
        .filter(|v: &f64| v.is_finite()).unwrap_or(default)
}

/// Runtime knobs. Everything has a bounded default; the environment only
/// moves within hard caps so a bad value cannot make a query unbounded.
#[derive(Clone, Debug)]
pub struct PprConfig {
    pub enabled: bool,
    pub damping: f32,
    pub iters: usize,
    pub tol: f32,
    pub max_seeds: usize,
    pub top: usize,
    pub weight: f64,
    pub max_entities_per_section: usize,
    pub max_edges: usize,
    /// Edge budget of the merged cross-shard view built at query time.
    pub max_global_edges: usize,
    pub persist: bool,
}

impl Default for PprConfig {
    fn default() -> Self {
        PprConfig {
            enabled: PPR_DEFAULT_ENABLED,
            damping: 0.85,
            iters: 20,
            tol: 1e-6,
            max_seeds: 32,
            top: 50,
            // Auxiliary RRF weight: the lexical section channel uses 1000,
            // so 100 lets PPR reorder near-ties without overriding BM25.
            // LME oracle runs at 100 and 1000 were neutral (no EM change).
            weight: 100.0,
            max_entities_per_section: 48,
            max_edges: 2_000_000,
            max_global_edges: 8_000_000,
            persist: true,
        }
    }
}

impl PprConfig {
    pub fn from_env() -> PprConfig {
        let d = PprConfig::default();
        PprConfig {
            enabled: env_flag("REBAR_PPR").unwrap_or(d.enabled),
            damping: env_f32("REBAR_PPR_DAMPING", d.damping).clamp(0.0, 0.99),
            iters: env_usize("REBAR_PPR_ITERS", d.iters).clamp(1, PPR_MAX_ITERS),
            tol: env_f32("REBAR_PPR_TOL", d.tol).max(0.0),
            max_seeds: env_usize("REBAR_PPR_SEEDS", d.max_seeds).clamp(1, 4096),
            top: env_usize("REBAR_PPR_TOP", d.top).clamp(1, 10_000),
            weight: env_f64("REBAR_PPR_W", d.weight).max(0.0),
            max_entities_per_section: env_usize("REBAR_PPR_MAX_ENTITIES",
                d.max_entities_per_section).clamp(1, 512),
            max_edges: env_usize("REBAR_PPR_MAX_EDGES", d.max_edges)
                .min(PPR_HARD_MAX_EDGES),
            max_global_edges: env_usize("REBAR_PPR_MAX_GLOBAL_EDGES", d.max_global_edges)
                .clamp(1, PPR_HARD_MAX_TOTAL_EDGES),
            persist: env_flag("REBAR_PPR_PERSIST").unwrap_or(d.persist),
        }
    }
}

// ------------------------------------------------------------ extraction --

fn upper_start(tok: &str) -> bool {
    tok.chars().find(|c| c.is_alphabetic()).map(|c| c.is_uppercase()).unwrap_or(false)
}

/// Function words that may sit inside a multi-word name ("Bank of America",
/// "Universidad de la República"). They never start or end a span.
fn connector(tok: &str) -> bool {
    matches!(lang::fold(tok).as_str(),
        "de" | "del" | "la" | "le" | "les" | "van" | "von" | "der" | "den"
        | "da" | "di" | "du" | "of" | "the" | "and" | "y" | "e" | "et" | "und")
}

/// Whether one token can carry an entity by itself: content-bearing (not a
/// stopword), at least two characters, and not a bare number/date.
fn entity_token(tok: &str) -> bool {
    if tok.chars().count() < 2 || !tok.chars().any(|c| c.is_alphabetic()) { return false; }
    let folded = lang::fold(tok);
    if folded.is_empty() || lang::is_stop_word(&folded) { return false; }
    if is_bridge_stop(&stem(&folded)) { return false; }
    if tok.len() == 8 && tok.bytes().all(|b| b.is_ascii_digit()) { return false; }
    true
}

/// Canonical entity key: folded and stemmed per token, tokens joined.
/// Language-agnostic by construction: the folding table handles accents and
/// scripts, the stemmer is a light suffix stripper and a no-op on CJK.
pub fn canon_phrase(phrase: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    for tok in phrase.split_whitespace().take(4) {
        // Case is span evidence at extraction time only: the key itself is
        // case-folded so a query "munchen" meets a section written "München".
        let folded = lang::fold(tok).to_lowercase();
        if folded.is_empty() { continue; }
        let st = stem(&folded);
        parts.push(if st.is_empty() { folded } else { st });
    }
    parts.join(" ")
}

/// Every spelling a canonical entity may be queried by: the canonical key,
/// the folded phrase, per-token stems and the multilingual variants the
/// archive tokenizer already uses (folded spelling, cognate key, Romance
/// stem). Bounded and deduplicated.
pub fn alias_forms(phrase: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    {
        let mut push = |s: String| {
            if s.is_empty() || out.len() >= PPR_ALIAS_FORMS_MAX || out.contains(&s) {
                return;
            }
            out.push(s);
        };
        push(canon_phrase(phrase));
        let folded: Vec<String> = phrase.split_whitespace()
            .map(|t| lang::fold(t).to_lowercase()).collect();
        push(folded.join(" "));
        for tok in phrase.split_whitespace() {
            for v in lang::variants(tok) {
                push(canon_phrase(&v));
                push(lang::fold(&v));
            }
            push(stem(&lang::fold(tok).to_lowercase()));
        }
    }
    out
}

/// Deterministic entity keys of one section: content unigrams plus
/// capitalised spans of up to four tokens. First occurrence wins, at most
/// `max` keys, so the result depends only on the text.
pub fn extract_entities(text: &str, max: usize) -> Vec<String> {
    let max = max.clamp(1, PPR_MAX_ENTITIES_PER_SECTION);
    let (_lower, case) = token::tokenize_both(text);
    let mut out: Vec<String> = Vec::new();
    let mut seen: FastSet<String> = FastSet::default();
    let mut i = 0usize;
    while i < case.len() {
        if !entity_token(&case[i]) {
            i += 1;
            continue;
        }
        push_entity(&mut out, &mut seen, max, &case[i]);
        if !upper_start(&case[i]) {
            i += 1;
            continue;
        }
        // A capitalised run is one candidate name. A connector ("Bank of
        // America", "Universidad de la República") may sit inside it but
        // never ends it: only a capitalised content token extends the
        // span and only then is the span indexed.
        let mut span = case[i].clone();
        let mut j = i + 1;
        while j < case.len() && j < i + 5 {
            if upper_start(&case[j]) && entity_token(&case[j]) {
                span.push(' ');
                span.push_str(&case[j]);
                push_entity(&mut out, &mut seen, max, &span);
                j += 1;
            } else if connector(&case[j]) {
                // A run of connectors belongs to the name only when a
                // capitalised content token closes it ("Universidad de la
                // República"); otherwise the span ends before them.
                let mut t = j;
                while t < case.len() && connector(&case[t]) { t += 1; }
                if t < case.len() && upper_start(&case[t]) && entity_token(&case[t]) {
                    for c in &case[j..t] {
                        span.push(' ');
                        span.push_str(c);
                    }
                    j = t;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        // Advance by one, not to the end of the span: "München and New
        // York" must also yield "new york" as its own key.
        i += 1;
    }
    // Link targets are entities too: a URL host/path or a markdown
    // destination names the same thing a prose mention does, and its
    // lowercase segments never form a capitalised span.
    for target in link_targets(text) {
        push_link_entities(&mut out, &mut seen, max, target);
    }
    out
}

fn push_entity(out: &mut Vec<String>, seen: &mut FastSet<String>, max: usize, span: &str) {
    if out.len() >= max { return; }
    if !span.split_whitespace().any(entity_token) { return; }
    let key = canon_phrase(span);
    if key.is_empty() || !seen.insert(key.clone()) { return; }
    out.push(key);
}

/// Link destinations in the text: markdown `](target)`, bare `http(s)://`
/// and `www.` URLs. Bounded and deterministic (first appearances, in order).
fn link_targets(text: &str) -> Vec<&str> {
    const MARKS: [&str; 4] = ["https://", "http://", "www.", "]("];
    const MAX_LINKS: usize = 16;
    let mut out: Vec<&str> = Vec::new();
    let mut from = 0usize;
    while from < text.len() && out.len() < MAX_LINKS {
        let hay = &text[from..];
        let mut best: Option<(usize, usize)> = None;
        for m in MARKS {
            if let Some(p) = hay.find(m) {
                if best.map(|(bp, _)| p < bp).unwrap_or(true) { best = Some((p, m.len())); }
            }
        }
        let (pos, mark_len) = match best { Some(x) => x, None => break };
        let start = from + pos + mark_len;
        let tail = &text[start..];
        let end_rel = tail.find(|c: char| {
            c.is_whitespace() || matches!(c, ')' | ']' | '"' | '\'' | '<' | '>' | '`' | '|')
        }).unwrap_or(tail.len());
        if end_rel > 0 { out.push(&tail[..end_rel]); }
        from = start + end_rel.max(1);
    }
    out
}

/// Entity keys from one link destination: each alphanumeric segment and the
/// windows of two/three adjacent segments, so `.../Acme_Corp/team` yields
/// `acme`, `corp`, `team` and `acme corp`. Scheme words, common host/file
/// tokens, stop words and pure numbers are skipped.
fn push_link_entities(out: &mut Vec<String>, seen: &mut FastSet<String>, max: usize, target: &str) {
    const SKIP: [&str; 10] = ["http", "https", "www", "com", "org", "net",
                             "html", "htm", "index", "php"];
    const MAX_SEGMENTS: usize = 8;
    let segs: Vec<&str> = target
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .filter(|s| {
            let low = s.to_lowercase();
            if SKIP.contains(&low.as_str()) { return false; }
            if s.chars().count() < 3 && s.is_ascii() { return false; }
            if s.chars().all(|c| c.is_ascii_digit()) { return false; }
            !lang::is_stop_word(&lang::fold(s))
        })
        .take(MAX_SEGMENTS)
        .collect();
    for s in &segs {
        push_entity(out, seen, max, s);
    }
    for w in 2..=3usize {
        for win in segs.windows(w) {
            push_entity(out, seen, max, &win.join(" "));
        }
    }
}

// ---------------------------------------------------------------- graph --

/// Merged cross-shard PPR view: one graph over every shard with a dense
/// section id that maps back to `(shard, section)`.
pub struct GlobalPpr {
    graph: PprGraph,
    sections: Vec<(u32, u32)>,
}

impl GlobalPpr {
    pub fn new(graph: PprGraph, sections: Vec<(u32, u32)>) -> GlobalPpr {
        GlobalPpr { graph, sections }
    }
    pub fn graph(&self) -> &PprGraph { &self.graph }
    pub fn n_sections(&self) -> usize { self.sections.len() }
    pub fn section(&self, gid: u32) -> Option<(usize, usize)> {
        self.sections.get(gid as usize).map(|&(si, sec)| (si as usize, sec as usize))
    }
}

/// One section's entity mentions, in section order.
#[derive(Clone, Debug)]
pub struct PprMention {
    pub section: u32,
    pub owner: u32,
    pub entities: Vec<String>,
}

/// Section/entity bipartite graph in CSR form, owner-scoped and immutable.
#[derive(Clone, Debug)]
pub struct PprGraph {
    n_ent: usize,
    n_sec: usize,
    ent_off: Vec<u32>,
    ent_sec: Vec<u32>,
    sec_off: Vec<u32>,
    sec_ent: Vec<u32>,
    /// HippoRAG node specificity: `1 / number of sections holding the entity`.
    spec: Vec<f32>,
    ent_alias: Vec<String>,
    ent_owner: Vec<u32>,
    owners: Vec<String>,
    alias_ids: FastMap<String, Vec<u32>>,
}

impl PprGraph {
    pub fn n_entities(&self) -> usize { self.n_ent }
    pub fn n_sections(&self) -> usize { self.n_sec }
    pub fn n_edges(&self) -> usize { self.sec_ent.len() }
    pub fn owners(&self) -> &[String] { &self.owners }

    /// Deterministic byte footprint of the graph (CSR arrays, scores, names
    /// and the alias lookup). Ops reports it so memory is a number, not a
    /// guess; it counts owned allocations, not allocator overhead.
    pub fn graph_bytes(&self) -> usize {
        let csr = (self.ent_off.len() + self.ent_sec.len()
            + self.sec_off.len() + self.sec_ent.len() + self.spec.len())
            * std::mem::size_of::<u32>();
        let names: usize = self.ent_alias.iter().map(|s| s.capacity()).sum::<usize>()
            + self.owners.iter().map(|s| s.capacity()).sum::<usize>()
            + self.ent_owner.len() * std::mem::size_of::<u32>();
        let alias: usize = self.alias_ids.iter()
            .map(|(k, v)| k.capacity() + v.len() * std::mem::size_of::<u32>())
            .sum();
        csr + names + alias
    }
    pub fn entity_alias(&self, e: u32) -> &str {
        self.ent_alias.get(e as usize).map(|s| s.as_str()).unwrap_or("")
    }
    pub fn entity_owner(&self, e: u32) -> u32 {
        self.ent_owner.get(e as usize).copied().unwrap_or(u32::MAX)
    }
    pub fn entity_sections(&self, e: u32) -> &[u32] {
        let e = e as usize;
        if e + 1 >= self.ent_off.len() { return &[]; }
        &self.ent_sec[self.ent_off[e] as usize..self.ent_off[e + 1] as usize]
    }
    pub fn specificity(&self, e: u32) -> f32 {
        self.spec.get(e as usize).copied().unwrap_or(0.0)
    }

    /// Build the CSR graph from section mentions. Entity ids are assigned by
    /// first mention (sections in order, entities in extraction order), so a
    /// rebuild of the same corpus reproduces the same graph byte for byte.
    /// Stops adding edges at `max_edges`; later sections then contribute
    /// nothing rather than making the graph unbounded.
    pub fn build(n_sec: usize, mentions: &[PprMention], owners: Vec<String>, max_edges: usize) -> PprGraph {
        let max_edges = max_edges.min(PPR_HARD_MAX_EDGES);
        let mut key_ids: FastMap<(u32, String), u32> = FastMap::default();
        let mut ent_alias: Vec<String> = Vec::new();
        let mut ent_owner: Vec<u32> = Vec::new();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for m in mentions {
            if m.section as usize >= n_sec { continue; }
            let mut ids: Vec<u32> = Vec::new();
            let mut seen: FastSet<u32> = FastSet::default();
            for e in &m.entities {
                let key = (m.owner, e.clone());
                let id = match key_ids.get(&key).copied() {
                    Some(id) => id,
                    None => {
                        if ent_alias.len() >= PPR_HARD_MAX_ENTITIES { continue; }
                        let id = ent_alias.len() as u32;
                        ent_alias.push(e.clone());
                        ent_owner.push(m.owner);
                        key_ids.insert(key, id);
                        id
                    }
                };
                if seen.insert(id) { ids.push(id); }
            }
            ids.sort_unstable();
            for id in ids {
                if pairs.len() >= max_edges { break; }
                pairs.push((m.section, id));
            }
            if pairs.len() >= max_edges { break; }
        }
        PprGraph::from_parts(n_sec, ent_alias, ent_owner, owners, pairs, max_edges)
    }

    /// Assemble the immutable CSR graph from already-interned nodes and
    /// `(section, entity)` pairs. Pairs are sorted and deduplicated first, so
    /// callers (a shard rebuild, a cross-shard merge) need no ordering
    /// discipline of their own and the result depends only on the inputs.
    pub fn from_parts(n_sec: usize, ent_alias: Vec<String>, ent_owner: Vec<u32>,
                      owners: Vec<String>, mut pairs: Vec<(u32, u32)>,
                      max_edges: usize) -> PprGraph {
        let max_edges = max_edges.min(PPR_HARD_MAX_TOTAL_EDGES);
        pairs.retain(|&(s, e)| (s as usize) < n_sec && (e as usize) < ent_alias.len());
        pairs.sort_unstable();
        pairs.dedup();
        pairs.truncate(max_edges);
        let n_ent = ent_alias.len();
        let mut ent_deg = vec![0u32; n_ent];
        let mut sec_deg = vec![0u32; n_sec];
        for &(s, e) in &pairs {
            ent_deg[e as usize] += 1;
            sec_deg[s as usize] += 1;
        }
        let mut ent_off = vec![0u32; n_ent + 1];
        for i in 0..n_ent { ent_off[i + 1] = ent_off[i] + ent_deg[i]; }
        let mut sec_off = vec![0u32; n_sec + 1];
        for i in 0..n_sec { sec_off[i + 1] = sec_off[i] + sec_deg[i]; }
        let mut ent_sec = vec![0u32; pairs.len()];
        let mut sec_ent = vec![0u32; pairs.len()];
        let mut ef = ent_off.clone();
        let mut sf = sec_off.clone();
        for &(s, e) in &pairs {
            ent_sec[ef[e as usize] as usize] = s;
            ef[e as usize] += 1;
            sec_ent[sf[s as usize] as usize] = e;
            sf[s as usize] += 1;
        }
        let spec = ent_deg.iter()
            .map(|&d| if d == 0 { 0.0 } else { 1.0 / d as f32 })
            .collect();
        let mut alias_ids: FastMap<String, Vec<u32>> = FastMap::default();
        for (id, alias) in ent_alias.iter().enumerate() {
            for f in alias_forms(alias) {
                let list = alias_ids.entry(f).or_default();
                if list.len() < 64 { list.push(id as u32); }
            }
        }
        PprGraph { n_ent, n_sec, ent_off, ent_sec, sec_off, sec_ent, spec,
            ent_alias, ent_owner, owners, alias_ids }
    }

    /// Personalized PageRank over the bipartite graph, returning L1-normalised
    /// section mass.
    ///
    /// `seeds` are `(entity, weight)`; the weight is multiplied by node
    /// specificity before the seed vector is normalised, which is HippoRAG's
    /// query-node modulation. Damping, iteration cap and tolerance are the
    /// caller's (documented defaults: 0.85, 20, 1e-6). The iteration is a
    /// fixed-order f32 accumulation, so the result is bit-identical for the
    /// same graph and seeds.
    pub fn ppr(&self, seeds: &[(u32, f32)], damping: f32, iters: usize, tol: f32) -> Vec<f32> {
        self.ppr_masked(seeds, damping, iters, tol, None)
    }

    /// Personalized PageRank restricted to `allowed` sections (when given):
    /// mass neither enters nor leaves a disallowed section, so a scoped walk
    /// cannot be influenced by content the caller may not cite. Neighbour
    /// degrees are counted inside the allowed subgraph, keeping the walk a
    /// proper random walk there instead of leaking mass to filtered edges.
    pub fn ppr_masked(&self, seeds: &[(u32, f32)], damping: f32, iters: usize,
                      tol: f32, allowed: Option<&[bool]>) -> Vec<f32> {
        let mut s_mass = vec![0.0f32; self.n_sec];
        if self.n_ent == 0 || self.n_sec == 0 || seeds.is_empty() { return s_mass; }
        let ok = |s: u32| -> bool {
            allowed.map(|a| a.get(s as usize).copied().unwrap_or(false)).unwrap_or(true)
        };
        // Allowed degree per entity, so an entity's mass is shared only
        // among sections the caller may see.
        let ent_deg_ok: Option<Vec<u32>> = allowed.map(|_| {
            let mut d = vec![0u32; self.n_ent];
            for e in 0..self.n_ent {
                let (lo, hi) = (self.ent_off[e] as usize, self.ent_off[e + 1] as usize);
                d[e] = self.ent_sec[lo..hi].iter().filter(|&&s| ok(s)).count() as u32;
            }
            d
        });
        let mut e_mass = vec![0.0f32; self.n_ent];
        let mut e_next = vec![0.0f32; self.n_ent];
        let mut s_next = vec![0.0f32; self.n_sec];
        let mut seed = vec![0.0f32; self.n_ent];
        for &(e, w) in seeds {
            if (e as usize) < self.n_ent && w > 0.0 {
                seed[e as usize] += w * self.spec[e as usize];
            }
        }
        let total: f32 = seed.iter().sum();
        if total <= 0.0 { return s_mass; }
        for e in 0..self.n_ent { e_mass[e] = seed[e] / total; }
        let damping = damping.clamp(0.0, 0.99);
        let iters = iters.clamp(1, PPR_MAX_ITERS);
        let tol = tol.max(0.0);
        let teleport = 1.0 - damping;
        for _ in 0..iters {
            s_next.fill(0.0);
            for e in 0..self.n_ent {
                let m = e_mass[e];
                if m == 0.0 { continue; }
                let (lo, hi) = (self.ent_off[e] as usize, self.ent_off[e + 1] as usize);
                if hi == lo { continue; }
                let deg = match &ent_deg_ok {
                    Some(d) => d[e],
                    None => (hi - lo) as u32,
                };
                if deg == 0 { continue; }
                let share = damping * m / deg as f32;
                for &s in &self.ent_sec[lo..hi] {
                    if ok(s) { s_next[s as usize] += share; }
                }
            }
            e_next.fill(0.0);
            for e in 0..self.n_ent { e_next[e] = teleport * seed[e] / total; }
            for s in 0..self.n_sec {
                let m = s_mass[s];
                if m == 0.0 || !ok(s as u32) { continue; }
                let (lo, hi) = (self.sec_off[s] as usize, self.sec_off[s + 1] as usize);
                if hi == lo { continue; }
                let share = damping * m / (hi - lo) as f32;
                for &e in &self.sec_ent[lo..hi] { e_next[e as usize] += share; }
            }
            let mut delta = 0.0f32;
            for i in 0..self.n_ent {
                delta += (e_next[i] - e_mass[i]).abs();
                e_mass[i] = e_next[i];
            }
            for i in 0..self.n_sec {
                delta += (s_next[i] - s_mass[i]).abs();
                s_mass[i] = s_next[i];
            }
            if delta < tol { break; }
        }
        let sum: f32 = s_mass.iter().sum();
        if sum > 0.0 {
            for m in &mut s_mass { *m /= sum; }
        }
        s_mass
    }

    /// Resolve query entity keys to seed nodes. Every alias spelling of the
    /// query entity is looked up, so the same node is seeded once. Entities
    /// with no in-scope section are dropped (scope-aware seeds), then the
    /// most specific (rarest) seeds are kept, capped at `max`.
    pub fn seed_entities(&self, query_entities: &[String],
                         allowed: Option<&dyn Fn(u32) -> bool>, max: usize) -> Vec<(u32, f32)> {
        let mut weights: FastMap<u32, f32> = FastMap::default();
        for q in query_entities {
            for f in alias_forms(q) {
                if let Some(ids) = self.alias_ids.get(&f) {
                    for &id in ids { weights.entry(id).or_insert(1.0); }
                }
            }
        }
        let mut seeds: Vec<(u32, f32)> = weights.keys().copied()
            .filter(|&e| allowed.map(|a| self.entity_allowed(e, a)).unwrap_or(true))
            .map(|e| (e, 1.0f32))
            .collect();
        seeds.sort_by(|a, b| self.spec[b.0 as usize].total_cmp(&self.spec[a.0 as usize])
            .then(a.0.cmp(&b.0)));
        seeds.truncate(max.max(1));
        seeds
    }

    fn entity_allowed(&self, e: u32, allowed: &dyn Fn(u32) -> bool) -> bool {
        let secs = self.entity_sections(e);
        // Bounded scan: a hub that is not reachable in the first few thousand
        // of its sections is not a useful seed for this scope anyway.
        for &s in secs.iter().take(PPR_MAX_SECTIONS_PER_ENTITY_SCAN) {
            if allowed(s) { return true; }
        }
        false
    }

    // -- sidecar encoding ---------------------------------------------------

    fn to_bytes(&self, docset_fp: u64) -> Vec<u8> {
        let mut w = PprWriter { buf: Vec::new() };
        w.bytes(PPR_MAGIC);
        w.u32v(PPR_VERSION);
        w.u64v(docset_fp);
        w.u64v(self.n_sec as u64);
        w.u64v(self.n_ent as u64);
        w.u32v(self.owners.len() as u32);
        for o in &self.owners { w.strv(o); }
        for i in 0..self.n_ent {
            w.strv(&self.ent_alias[i]);
            w.u32v(self.ent_owner[i]);
        }
        for &v in &self.ent_off { w.u32v(v); }
        for &v in &self.ent_sec { w.u32v(v); }
        for &v in &self.sec_off { w.u32v(v); }
        for &v in &self.sec_ent { w.u32v(v); }
        for &v in &self.spec { w.f32v(v); }
        let checksum = fnv_hash(&w.buf);
        w.u64v(checksum);
        w.buf
    }

    fn from_bytes(buf: &[u8], docset_fp: u64, expected_sections: usize) -> std::result::Result<PprGraph, String> {
        if buf.len() < 8 + 4 + 8 * 4 + 8 { return Err("ppr sidecar too small".into()); }
        let (body, trailer) = buf.split_at(buf.len() - 8);
        let stored = u64::from_le_bytes(trailer.try_into().unwrap());
        if fnv_hash(body) != stored { return Err("ppr sidecar checksum mismatch".into()); }
        let mut r = PprReader { buf: body, pos: 0 };
        if r.take(8)? != PPR_MAGIC { return Err("bad ppr magic".into()); }
        let version = r.u32v()?;
        if version != PPR_VERSION { return Err(format!("ppr sidecar version {version}")); }
        let dfp = r.u64v()?;
        if dfp != docset_fp { return Err("ppr sidecar document-set mismatch".into()); }
        let n_sec = r.u64v()? as usize;
        if n_sec != expected_sections { return Err("ppr sidecar section-count mismatch".into()); }
        let n_ent = r.u64v()? as usize;
        if n_ent > PPR_HARD_MAX_ENTITIES { return Err("ppr sidecar entity count".into()); }
        let n_owners = r.u32v()? as usize;
        if n_owners > PPR_HARD_MAX_OWNERS { return Err("ppr sidecar owner count".into()); }
        let mut owners = Vec::with_capacity(n_owners);
        for _ in 0..n_owners {
            let o = r.strv()?;
            if o.len() > PPR_MAX_ALIAS_BYTES { return Err("ppr sidecar owner too long".into()); }
            owners.push(o);
        }
        let mut ent_alias = Vec::with_capacity(n_ent);
        let mut ent_owner = Vec::with_capacity(n_ent);
        for _ in 0..n_ent {
            let a = r.strv()?;
            if a.len() > PPR_MAX_ALIAS_BYTES { return Err("ppr sidecar alias too long".into()); }
            ent_alias.push(a);
            let o = r.u32v()?;
            if o as usize >= n_owners.max(1) && !owners.is_empty() {
                return Err("ppr sidecar owner id".into());
            }
            ent_owner.push(o);
        }
        let read_u32s = |r: &mut PprReader, n: usize| -> std::result::Result<Vec<u32>, String> {
            let raw = r.take(n.checked_mul(4).ok_or("ppr sidecar overflow")?)?;
            Ok(raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
        };
        let ent_off = read_u32s(&mut r, n_ent + 1)?;
        let n_edges = *ent_off.last().unwrap_or(&0) as usize;
        if n_edges > PPR_HARD_MAX_EDGES { return Err("ppr sidecar edge count".into()); }
        let ent_sec = read_u32s(&mut r, n_edges)?;
        let sec_off = read_u32s(&mut r, n_sec + 1)?;
        let n_edges2 = *sec_off.last().unwrap_or(&0) as usize;
        if n_edges2 != n_edges { return Err("ppr sidecar edge mismatch".into()); }
        let sec_ent = read_u32s(&mut r, n_edges)?;
        let raw_spec = r.take(n_ent * 4)?;
        let spec: Vec<f32> = raw_spec.as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes(*c)).collect();
        if spec.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("ppr sidecar bad specificity".into());
        }
        if r.pos != body.len() { return Err("ppr sidecar trailing bytes".into()); }
        if ent_off.first() != Some(&0) || sec_off.first() != Some(&0) {
            return Err("ppr sidecar offsets".into());
        }
        if ent_off.windows(2).any(|w| w[0] > w[1])
            || sec_off.windows(2).any(|w| w[0] > w[1]) {
            return Err("ppr sidecar offsets not monotone".into());
        }
        if ent_sec.iter().any(|&s| s as usize >= n_sec)
            || sec_ent.iter().any(|&e| e as usize >= n_ent) {
            return Err("ppr sidecar node id out of range".into());
        }
        let mut alias_ids: FastMap<String, Vec<u32>> = FastMap::default();
        for (id, alias) in ent_alias.iter().enumerate() {
            for f in alias_forms(alias) {
                let list = alias_ids.entry(f).or_default();
                if list.len() < 64 { list.push(id as u32); }
            }
        }
        Ok(PprGraph { n_ent, n_sec, ent_off, ent_sec, sec_off, sec_ent, spec,
            ent_alias, ent_owner, owners, alias_ids })
    }

    /// Persist atomically (write a sibling temp file, then rename).
    pub fn write(&self, path: &Path, docset_fp: u64) -> std::io::Result<()> {
        if let Some(dir) = path.parent() { std::fs::create_dir_all(dir)?; }
        let bytes = self.to_bytes(docset_fp);
        // Two shards are built in parallel and a retry can race the first
        // writer: a per-writer temp name keeps the atomic rename the only
        // shared step (the bytes are deterministic, so either winner is
        // correct).
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
        std::fs::write(&tmp, &bytes)?;
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) => { let _ = std::fs::remove_file(&tmp); Err(e) }
        }
    }

    /// Read and validate a sidecar. Every failure is a named error; the
    /// caller rebuilds from documents instead of trusting partial data.
    pub fn read(path: &Path, docset_fp: u64, expected_sections: usize) -> std::result::Result<PprGraph, String> {
        let md = std::fs::metadata(path).map_err(|e| format!("ppr sidecar: {e}"))?;
        if md.len() > PPR_MAX_FILE_BYTES { return Err("ppr sidecar too large".into()); }
        let buf = std::fs::read(path).map_err(|e| format!("ppr sidecar: {e}"))?;
        PprGraph::from_bytes(&buf, docset_fp, expected_sections)
    }
}

struct PprWriter { buf: Vec<u8> }
impl PprWriter {
    fn u32v(&mut self, v: u32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn u64v(&mut self, v: u64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn f32v(&mut self, v: f32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn strv(&mut self, s: &str) {
        self.u32v(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn bytes(&mut self, b: &[u8]) { self.buf.extend_from_slice(b); }
}

struct PprReader<'a> { buf: &'a [u8], pos: usize }
impl<'a> PprReader<'a> {
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() { return Err("ppr sidecar truncated".into()); }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32v(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64v(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn strv(&mut self) -> std::result::Result<String, String> {
        let n = self.u32v()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

// ------------------------------------------------------------ per archive --

/// Sidecar path for one shard: `index/ppr-<nn>.bin` next to `shard-<nn>.bin`.
pub fn sidecar_path(root: &Path, si: usize) -> PathBuf {
    root.join(INDEX_DIR).join(format!("ppr-{si:02}.bin"))
}

/// Counters exposed by `ppr-info`/the daemon so ops can see whether a sidecar
/// was reused, rebuilt or rejected.
#[derive(Default)]
pub struct PprStats {
    pub loads: AtomicU64,
    pub builds: AtomicU64,
    pub corrupt: AtomicU64,
    pub queries: AtomicU64,
    pub seeded: AtomicU64,
    /// Wall time of the last successful walk, in microseconds.
    pub last_query_us: AtomicU64,
}

impl PprStats {
    pub fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
        (self.loads.load(Ordering::Relaxed), self.builds.load(Ordering::Relaxed),
         self.corrupt.load(Ordering::Relaxed), self.queries.load(Ordering::Relaxed),
         self.seeded.load(Ordering::Relaxed))
    }
    pub fn last_query_us(&self) -> u64 { self.last_query_us.load(Ordering::Relaxed) }
}

/// Lazy, per-shard graph slots. A slot is `None` until the first PPR use of
/// that shard, then holds the loaded or rebuilt graph; any archive mutation
/// invalidates it (the sidecar stays on disk and is revalidated by its
/// document-set fingerprint if it is still current).
pub struct PprStore {
    pub cfg: PprConfig,
    slots: Vec<RwLock<Option<Arc<PprGraph>>>>,
    /// Merged cross-shard view keyed by the shard set it was built from
    /// (scope can exclude whole shards); cleared by any archive mutation.
    global: RwLock<Option<(u64, Arc<GlobalPpr>)>>,
    pub stats: PprStats,
}

impl PprStore {
    pub fn new(cfg: PprConfig, nshards: usize) -> PprStore {
        PprStore {
            cfg,
            slots: (0..nshards).map(|_| RwLock::new(None)).collect(),
            global: RwLock::new(None),
            stats: PprStats::default(),
        }
    }

    pub fn invalidate(&self, si: usize) {
        if let Some(slot) = self.slots.get(si) {
            *slot.write().unwrap_or_else(|e| e.into_inner()) = None;
        }
        *self.global.write().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn global_cached(&self) -> Option<(u64, Arc<GlobalPpr>)> {
        self.global.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Store the merged view for `key` if no other thread won the race;
    /// return the entry that is actually in the slot.
    pub fn store_global(&self, key: u64, g: Arc<GlobalPpr>) -> Arc<GlobalPpr> {
        let mut w = self.global.write().unwrap_or_else(|e| e.into_inner());
        if w.as_ref().map(|(k, _)| *k) != Some(key) { *w = Some((key, g)); }
        w.as_ref().map(|(_, g)| g.clone()).unwrap()
    }

    pub fn invalidate_all(&self) {
        for si in 0..self.slots.len() { self.invalidate(si); }
    }

    pub fn cached(&self, si: usize) -> Option<Arc<PprGraph>> {
        self.slots.get(si)
            .and_then(|s| s.read().unwrap_or_else(|e| e.into_inner()).clone())
    }

    pub fn store(&self, si: usize, g: Option<Arc<PprGraph>>) -> Option<Arc<PprGraph>> {
        let slot = self.slots.get(si)?;
        let mut w = slot.write().unwrap_or_else(|e| e.into_inner());
        if w.is_none() { *w = g; }
        w.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(n: usize, ents: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let mut out = ents.to_vec();
        out.resize(n, Vec::new());
        out
    }

    #[test]
    fn extraction_is_deterministic_and_multilingual() {
        let text = "München and New York: the Universität de la República. \
                    日本語のテキストです。 Alice met Bob in Zürich.";
        let a = extract_entities(text, 256);
        let b = extract_entities(text, 256);
        assert_eq!(a, b, "same text must give the same keys");
        assert!(a.iter().any(|k| k == "munchen"), "folded accent: {a:?}");
        assert!(a.iter().any(|k| k == "new york"), "capitalised span: {a:?}");
        assert!(a.iter().any(|k| k.contains("universi")), "connector span: {a:?}");
        assert!(a.iter().any(|k| k.chars().count() == 2
            && k.chars().all(|c| ('\u{3040}'..='\u{9fff}').contains(&c))),
            "CJK bigram keys: {a:?}");
        assert!(a.iter().any(|k| k == "zurich"), "folded ü: {a:?}");
    }

    #[test]
    fn link_targets_contribute_segments_and_adjacent_windows() {
        let text = "See [the notes](https://Example.org/team/Acme_Corp/report) \
                    and https://en.wikipedia.org/wiki/PageRank for context.";
        let a = extract_entities(text, 256);
        let b = extract_entities(text, 256);
        assert_eq!(a, b, "link extraction is deterministic");
        // Windows over adjacent path segments are link-only keys: the token
        // pass sees the segments separately, never joined.
        assert!(a.iter().any(|k| k == "acme corp"), "adjacent segment window: {a:?}");
        assert!(a.iter().any(|k| k == "team acme corp"), "three-segment window: {a:?}");
        // The cap still holds with links in the text.
        assert!(extract_entities(text, 8).len() <= 8);
    }

    #[test]
    fn ppr_bridges_sections_through_shared_entities() {
        // s0: q-bridge, s1: bridge-x, s2: x-answer, s3: unrelated
        let sections = secs(4, &[vec![0, 1], vec![1, 2], vec![2, 3], vec![9, 10]]);
        let g = PprGraph::build(4, &mentions(&sections), vec![String::new()], 100);
        let scores = g.ppr(&[(0, 1.0)], 0.85, 30, 1e-7);
        assert!(scores[0] > scores[1], "direct hit ranks first: {scores:?}");
        assert!(scores[1] > scores[2], "two hops beat three: {scores:?}");
        assert!(scores[2] > scores[3], "reached beats unrelated: {scores:?}");
        assert_eq!(scores[3], 0.0);
    }

    #[test]
    fn node_specificity_downweights_a_hub_entity() {
        let mut sections = vec![vec![0, 1]];
        for _ in 1..10 { sections.push(vec![1]); }
        let g = PprGraph::build(10, &mentions(&sections), vec![String::new()], 1000);
        let scores = g.ppr(&[(0, 1.0), (1, 1.0)], 0.85, 30, 1e-7);
        let best = scores.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        assert_eq!(best, 0, "section with the rare entity wins: {scores:?}");
    }

    #[test]
    fn masked_walk_cannot_cross_a_hidden_section() {
        // a-s2-b-s3-c-s1: without a mask s1 is reachable; hiding s2/s3 cuts it.
        let sections = secs(4, &[vec![0], vec![2], vec![0, 1], vec![1, 2]]);
        let g = PprGraph::build(4, &mentions(&sections), vec![String::new()], 100);
        let open = g.ppr(&[(0, 1.0)], 0.85, 30, 1e-7);
        assert!(open[1] > 0.0, "unmasked reaches across the chain: {open:?}");
        let allowed = [true, true, false, false];
        let masked = g.ppr_masked(&[(0, 1.0)], 0.85, 30, 1e-7, Some(&allowed));
        assert!(masked[0] > 0.0);
        assert_eq!(masked[1], 0.0, "hidden sections do not conduct mass: {masked:?}");
        assert_eq!(masked[2], 0.0);
        assert_eq!(masked[3], 0.0);
    }

    #[test]
    fn empty_graph_and_empty_seeds_are_zero() {
        let g = PprGraph::build(0, &[], Vec::new(), 10);
        assert!(g.ppr(&[(0, 1.0)], 0.85, 20, 1e-8).is_empty());
        let g = PprGraph::build(3, &[], vec![String::new()], 10);
        assert_eq!(g.n_entities(), 0);
        assert!(g.ppr(&[], 0.85, 20, 1e-8).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn owner_isolation_in_nodes_seeds_and_mass() {
        // Same alias "alice" under two owners: two nodes, no shared edge.
        let ms = vec![
            PprMention { section: 0, owner: 0, entities: vec!["alice".into(), "acme".into()] },
            PprMention { section: 1, owner: 0, entities: vec!["acme".into()] },
            PprMention { section: 2, owner: 1, entities: vec!["alice".into(), "globex".into()] },
            PprMention { section: 3, owner: 1, entities: vec!["globex".into()] },
        ];
        let g = PprGraph::build(4, &ms, vec!["a".into(), "b".into()], 100);
        let allowed = |s: u32| s < 2; // owner 0's sections only
        let seeds = g.seed_entities(&["alice".into()], Some(&allowed), 32);
        assert_eq!(seeds.len(), 1, "only the owner-0 alice is a seed: {seeds:?}");
        assert_eq!(g.entity_owner(seeds[0].0), 0);
        let mass = g.ppr(&seeds, 0.85, 30, 1e-7);
        assert!(mass[0] > 0.0 && mass[1] > 0.0);
        assert_eq!(mass[2], 0.0, "no mass crosses an owner boundary: {mass:?}");
        assert_eq!(mass[3], 0.0);
        // Unscoped query seeds both owners, but mass still stays in each.
        let all = g.seed_entities(&["alice".into()], None, 32);
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn sidecar_roundtrip_rejects_corruption_staleness_and_version() {
        let sections = secs(5, &[vec![0, 1], vec![1, 2], vec![2, 3], vec![3, 4], vec![4, 0]]);
        let g = PprGraph::build(5, &mentions(&sections), vec!["o".into()], 100);
        let dir = std::env::temp_dir().join(format!("ppr-sidecar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ppr-00.bin");
        let fp = 0x1234_5678_9abc_def0u64;
        g.write(&path, fp).unwrap();
        let back = PprGraph::read(&path, fp, 5).expect("valid sidecar loads");
        assert_eq!(back.to_bytes(fp), g.to_bytes(fp), "byte-identical roundtrip");
        assert!(PprGraph::read(&path, fp ^ 1, 5).is_err(), "stale docset");
        assert!(PprGraph::read(&path, fp, 6).is_err(), "section count");
        let mut bad = std::fs::read(&path).unwrap();
        let n = bad.len();
        bad[n / 2] ^= 0xff;
        std::fs::write(&path, &bad).unwrap();
        assert!(PprGraph::read(&path, fp, 5).is_err(), "checksum");
        let mut old = g.to_bytes(fp);
        old[8..12].copy_from_slice(&999u32.to_le_bytes()); // version field
        let body = old.len() - 8;
        let sum = fnv_hash(&old[..body]);
        old[body..].copy_from_slice(&sum.to_le_bytes());
        std::fs::write(&path, &old).unwrap();
        assert!(PprGraph::read(&path, fp, 5).is_err(), "older version rebuilds");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ppr_is_deterministic_and_bounded_on_a_large_graph() {
        let mut sections = Vec::with_capacity(20_000);
        let mut x: u64 = 12345;
        for _ in 0..20_000 {
            let mut ents = Vec::with_capacity(8);
            for _ in 0..8 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                ents.push(((x >> 33) % 5_000) as u32);
            }
            sections.push(ents);
        }
        let g = PprGraph::build(20_000, &mentions(&sections), vec![String::new()], 4 << 20);
        let seeds: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0)).collect();
        let t = std::time::Instant::now();
        let a = g.ppr(&seeds, 0.85, 20, 1e-6);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let b = g.ppr(&seeds, 0.85, 20, 1e-6);
        assert_eq!(a, b, "bit-identical for the same graph and seeds");
        assert_eq!(a.len(), 20_000);
        println!("PPR 20k sections / {} edges / 100 seeds / 20 iters: {ms:.2} ms, {} bytes",
            g.n_edges(), g.graph_bytes());
        // Structural memory is deterministic: at least the two CSR
        // directions and no more than a small constant per edge plus names.
        assert!(g.graph_bytes() >= g.n_edges() * 2 * 4, "CSR directions counted");
        assert!(g.graph_bytes() < g.n_edges() * 64 + (1 << 20), "bounded per edge");
        assert!(ms < 2_000.0, "PPR too slow: {ms:.2} ms");
        let sum: f32 = a.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "L1-normalised: {sum}");
    }

    fn mentions(sections: &[Vec<u32>]) -> Vec<PprMention> {
        sections.iter().enumerate().map(|(i, ents)| PprMention {
            section: i as u32, owner: 0, entities: ents.iter().map(|e| format!("e{e}")).collect(),
        }).collect()
    }
}
