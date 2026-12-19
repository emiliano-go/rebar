//! Round-level memory organ: conversation rounds, deterministic key/fact
//! expansion postings, time-aware query expansion and neighbour expansion,
//! persisted in a versioned sidecar (`index/rounds.bin`).
//!
//! * A **round** is one exchange of a conversation: a user turn and the
//!   turns that answer it, grouped from the section metadata the shard
//!   already stores (speaker runs; turn pairs when no speaker is known;
//!   one round per section for documents that are not transcripts). Every
//!   round keeps `turn_range`, `date_min/date_max` and its byte span, so a
//!   hit can be cited at round granularity with the turns it covers.
//! * **Expansion postings** are derived deterministically from the round
//!   text, never from the benchmark: content n-grams, proper-noun runs,
//!   quoted spans, number/date keys and user facts (`my X is Y`,
//!   `I live in Z`, ...). Stop words come from the language packs, so the
//!   same rules work for every loaded language; the fact copulas cover the
//!   shipped possessive pattern of each pack's language.
//! * **Query expansion** resolves a query the same way: its keyphrases and
//!   fact keys/values look up rounds, and a resolved time window (the same
//!   expressions the consumer's interval helpers understand) adds the
//!   rounds whose date range overlaps it.
//! * The sidecar is validated against the archive epoch, a doc-set
//!   fingerprint, a rules version and its own format version. A mismatch
//!   (new ingest, changed rules, old sidecar) rebuilds only the affected
//!   documents from their stored bytes; an incompatible version is a full
//!   migration rebuild. Nothing here changes the shard format: rounds are a
//!   derived layer, so an archive without a sidecar behaves exactly as
//!   before.
//!
//! Everything is gated: [`RoundCfg::from_env`] is off by default, and the
//! `context`/`search` paths only use rounds when the caller asks for them.

use super::*;
use crate::segment;
use crate::token;

pub const ROUNDS_FILE: &str = "rounds.bin";
pub const ROUNDS_MAGIC: &[u8; 8] = b"ORGRND01";
/// Sidecar format version. A file with another version is not decoded: the
/// layer rebuilds from the archive documents (the migration path).
pub const ROUNDS_VERSION: u32 = 1;
/// Bumped whenever the grouping/expansion rules change, so a sidecar built
/// by older rules is rebuilt instead of silently reused.
pub const ROUNDS_RULES_VERSION: u32 = 1;

/// A round reads at most this many bytes of its turns when building keys.
const MAX_ROUND_TEXT: usize = 64 * 1024;
const MAX_KEYS_PER_ROUND: usize = 32;
const MAX_FACTS_PER_ROUND: usize = 16;
const MAX_KEY_LEN: usize = 80;
/// Refuse a corrupt sidecar that claims more documents than this.
const MAX_SIDECAR_DOCS: u32 = 1 << 20;

// ---------------------------------------------------------------- config

/// Runtime knobs for the round layer. Off by default: a flag turns it on,
/// and every number is an environment override so a deployment can tune it
/// without a rebuild.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundCfg {
    pub enabled: bool,
    /// Key/fact expansion postings.
    pub expand: bool,
    /// Resolve time expressions in the query to a date window.
    pub time: bool,
    /// Neighbour rounds added on each side of a selected round.
    pub neighbors: u32,
    /// Byte budget for neighbour rounds.
    pub neighbor_budget: usize,
    /// Cap on rounds in one result.
    pub max_rounds: usize,
    /// Section hits read before the round ranking.
    pub pool: usize,
}

impl Default for RoundCfg {
    fn default() -> Self {
        RoundCfg { enabled: false, expand: true, time: true, neighbors: 1,
            neighbor_budget: 16 * 1024, max_rounds: 32, pool: 64 }
    }
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            !(v == "0" || v == "off" || v == "false" || v == "no")
        }
        Err(_) => default,
    }
}

fn env_num<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

impl RoundCfg {
    pub fn from_env() -> Self {
        let d = RoundCfg::default();
        RoundCfg {
            enabled: env_flag("REBAR_ROUNDS", d.enabled),
            expand: env_flag("REBAR_ROUNDS_EXPAND", d.expand),
            time: env_flag("REBAR_ROUNDS_TIME", d.time),
            neighbors: env_num("REBAR_ROUNDS_NEIGHBORS", d.neighbors),
            neighbor_budget: env_num("REBAR_ROUNDS_NEIGHBOR_BUDGET", d.neighbor_budget),
            max_rounds: env_num("REBAR_ROUNDS_MAX", d.max_rounds).max(1),
            pool: env_num("REBAR_ROUNDS_POOL", d.pool).max(1),
        }
    }
}

// ---------------------------------------------------------------- types

/// Provenance of one round: which document, which round of it, the turns it
/// covers and the dates it mentions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundRef {
    pub doc_id: String,
    pub version: u32,
    pub round: u32,
    pub turn_start: u32,
    pub turn_end: u32,
    pub date_min: u64,
    pub date_max: u64,
    pub start: u64,
    pub end: u64,
}

impl RoundRef {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"doc_id\":{},\"version\":{},\"round\":{},\"turn_start\":{},\"turn_end\":{},\"date_min\":{},\"date_max\":{},\"start\":{},\"end\":{}}}",
            json_str(&self.doc_id), self.version, self.round, self.turn_start,
            self.turn_end, self.date_min, self.date_max, self.start, self.end)
    }
    pub fn bytes(&self) -> u64 { self.end.saturating_sub(self.start) }
}

/// One round hit: the round span (what a caller cites), its provenance, the
/// member turn refs, and the channels that selected it.
#[derive(Clone, Debug)]
pub struct RoundHit {
    pub source: SourceRef,
    pub round: RoundRef,
    pub score: f64,
    pub channels: Vec<String>,
    pub turns: Vec<SourceRef>,
    pub neighbor: bool,
}

/// Result of a round search, with the counters that make the mechanism
/// observable (expansion matches, neighbour bytes, budget drops).
#[derive(Clone, Debug, Default)]
pub struct RoundSearch {
    pub hits: Vec<RoundHit>,
    pub base_rounds: usize,
    pub expanded_rounds: usize,
    pub neighbors_added: usize,
    pub neighbor_bytes: u64,
    pub dropped_by_budget: usize,
    pub matched_keys: usize,
    pub matched_facts: usize,
    pub window: Option<(u64, u64)>,
}

/// The sidecar's own description, for `rounds-info`.
#[derive(Clone, Debug, Default)]
pub struct RoundInfo {
    pub version: u32,
    pub rules_version: u32,
    pub docs: usize,
    pub rounds: usize,
    pub keys: usize,
    pub facts: usize,
    pub bytes: u64,
    /// True when the answer came from the sidecar, false when it was rebuilt.
    pub loaded: bool,
    /// Documents rebuilt in this call (changed fingerprint or new).
    pub rebuilt: usize,
}

// ---------------------------------------------------------------- records

#[derive(Clone, Debug, Default)]
struct RoundRec {
    round: u32,
    turn_start: u32,
    turn_end: u32,
    date_min: u64,
    date_max: u64,
    start: u64,
    end: u64,
    ntok: u32,
}

#[derive(Clone, Debug, Default)]
struct FactRec {
    round: u32,
    key: String,
    value: String,
}

/// One document's rounds and expansion postings. `keys` maps a keyphrase to
/// the local round ids that carry it.
#[derive(Clone, Debug, Default)]
struct DocRounds {
    doc_id: String,
    version: u32,
    fingerprint: u64,
    rounds: Vec<RoundRec>,
    keys: Vec<(String, Vec<u32>)>,
    facts: Vec<FactRec>,
    /// First global round id, assigned when the index is assembled.
    base: u32,
}

#[derive(Clone, Debug)]
struct GlobalRound {
    doc: (String, u32),
    local: u32,
}

/// In-memory round index over the archive's live text documents.
pub struct RoundIndex {
    docs: FastMap<(String, u32), DocRounds>,
    order: Vec<(String, u32)>,
    rounds: Vec<GlobalRound>,
    key_postings: FastMap<String, Vec<u32>>,
    fact_index: FastMap<String, Vec<u32>>,
    /// (key, value, global round) per fact.
    facts: Vec<(String, String, u32)>,
    fp: u64,
    /// Archive epoch the sidecar was built against (a re-ingest changes it).
    epoch: String,
    info: RoundInfo,
}

/// Query-side expansion: the rounds it touched and the terms it resolved to.
#[derive(Clone, Debug, Default)]
pub struct QueryExpansion {
    pub round_scores: FastMap<u32, f64>,
    pub terms: Vec<String>,
    pub matched_keys: usize,
    pub matched_facts: usize,
    pub window: Option<(u64, u64)>,
}

// ---------------------------------------------------------------- sidecar codec

fn put_u32(b: &mut Vec<u8>, v: u32) { b.extend_from_slice(&v.to_le_bytes()); }
fn put_u64(b: &mut Vec<u8>, v: u64) { b.extend_from_slice(&v.to_le_bytes()); }
fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u32(b, s.len() as u32);
    b.extend_from_slice(s.as_bytes());
}

struct Rd<'a> { b: &'a [u8], i: usize }
impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self { Rd { b, i: 0 } }
    fn left(&self) -> usize { self.b.len().saturating_sub(self.i) }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.left() { return Err(msg("rounds sidecar truncated")); }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// A count that must be backed by at least `min_bytes` per element.
    fn count(&mut self, min_bytes: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_bytes) > self.left() {
            return Err(msg("rounds sidecar count exceeds payload"));
        }
        Ok(n)
    }
}

impl DocRounds {
    fn encode(&self, b: &mut Vec<u8>) {
        put_str(b, &self.doc_id);
        put_u32(b, self.version);
        put_u64(b, self.fingerprint);
        put_u32(b, self.rounds.len() as u32);
        for r in &self.rounds {
            put_u32(b, r.round); put_u32(b, r.turn_start); put_u32(b, r.turn_end);
            put_u64(b, r.date_min); put_u64(b, r.date_max);
            put_u64(b, r.start); put_u64(b, r.end); put_u32(b, r.ntok);
        }
        put_u32(b, self.keys.len() as u32);
        for (k, ids) in &self.keys {
            put_str(b, k);
            put_u32(b, ids.len() as u32);
            for &id in ids { put_u32(b, id); }
        }
        put_u32(b, self.facts.len() as u32);
        for f in &self.facts {
            put_u32(b, f.round); put_str(b, &f.key); put_str(b, &f.value);
        }
    }

    fn decode(r: &mut Rd<'_>) -> Result<DocRounds> {
        let doc_id = r.string()?;
        let version = r.u32()?;
        let fingerprint = r.u64()?;
        let nr = r.count(4 + 4 + 4 + 8 + 8 + 8 + 8 + 4)?;
        let mut rounds = Vec::with_capacity(nr.min(1 << 16));
        for _ in 0..nr {
            rounds.push(RoundRec { round: r.u32()?, turn_start: r.u32()?,
                turn_end: r.u32()?, date_min: r.u64()?, date_max: r.u64()?,
                start: r.u64()?, end: r.u64()?, ntok: r.u32()? });
        }
        let nk = r.count(4 + 4)?;
        let mut keys = Vec::with_capacity(nk.min(1 << 16));
        for _ in 0..nk {
            let k = r.string()?;
            let n = r.count(4)?;
            let mut ids = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n { ids.push(r.u32()?); }
            keys.push((k, ids));
        }
        let nf = r.count(4 + 4 + 4)?;
        let mut facts = Vec::with_capacity(nf.min(1 << 16));
        for _ in 0..nf {
            facts.push(FactRec { round: r.u32()?, key: r.string()?, value: r.string()? });
        }
        Ok(DocRounds { doc_id, version, fingerprint, rounds, keys, facts, base: 0 })
    }
}

// ---------------------------------------------------------------- document build

/// Turn number as written in the heading chain ("... > 04 User (date)").
fn heading_turn(header: &str) -> Option<u32> {
    let last = header.rsplit(" > ").next().unwrap_or(header);
    last.split_whitespace().next()?.parse().ok()
}

fn speaker_is_user(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    l == "user" || l == "human" || l.starts_with("user")
}

/// Group the sections of one document into rounds. Returns index ranges into
/// `secs` (`secs` is in document order).
///
/// A round starts at a user turn and holds the turns answering it. When no
/// speaker is known, turns are paired by ordinal (`turn / 2`), and a document
/// without turn headings keeps one round per section: the layer is additive,
/// so a plain document behaves as before.
fn group_rounds(sections: &[Section]) -> Vec<(usize, usize)> {
    if sections.is_empty() { return Vec::new(); }
    let turn_key = |s: &Section| heading_turn(&s.header)
        .or(if s.turn > 0 { Some(s.turn - 1) } else { None });
    // A document is a transcript when a heading carries a turn number or a
    // speaker; otherwise every section stays its own round (plain docs).
    let turnish = sections.iter().any(|s| !s.speaker.is_empty() || turn_key(s).is_some());
    if !turnish {
        return (0..sections.len()).map(|i| (i, i)).collect();
    }
    let any_user = sections.iter().any(|s| speaker_is_user(&s.speaker));
    let any_turn = sections.iter().any(|s| turn_key(s).is_some());
    let pair_key = |i: usize| -> u32 { turn_key(&sections[i]).unwrap_or(0) / 2 };
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut last_pair = pair_key(0);
    let mut last_speaker = sections[0].speaker.clone();
    for i in 1..sections.len() {
        let s = &sections[i];
        let boundary = if any_user {
            !s.speaker.is_empty() && speaker_is_user(&s.speaker)
        } else if any_turn {
            match turn_key(s) {
                Some(_) => { let p = pair_key(i); let b = p != last_pair; last_pair = p; b }
                // An unnumbered section (a header) stays with the round it
                // follows instead of opening one of its own.
                None => false,
            }
        } else {
            // Speaker runs: a change of speaker starts a new round.
            let b = !s.speaker.is_empty() && s.speaker != last_speaker;
            if !s.speaker.is_empty() { last_speaker = s.speaker.clone(); }
            b
        };
        if boundary {
            out.push((start, i - 1));
            start = i;
        }
    }
    out.push((start, sections.len() - 1));
    out.retain(|(a, b)| a <= b);
    // The document preamble (header sections before the first real turn)
    // belongs to the first round, not to a round of its own.
    if out.len() > 1 {
        let (a, b) = out[0];
        let preamble = sections[a..=b].iter()
            .all(|s| !speaker_is_user(&s.speaker) && heading_turn(&s.header).is_none());
        if preamble {
            let (_, nb) = out.remove(1);
            out[0] = (a, nb);
        }
    }
    out
}

fn build_doc(arch: &Archive, meta: &DocMeta) -> Result<DocRounds> {
    let mut dr = DocRounds { doc_id: meta.id.clone(), version: meta.version,
        fingerprint: meta.fingerprint, ..Default::default() };
    let si = arch.shard_of(&meta.id);
    let Some(sh) = arch.shards.get(si) else { return Ok(dr) };
    let Some(di) = sh.docs.iter().position(|d| d.id == meta.id && d.version == meta.version) else {
        return Ok(dr);
    };
    let mut sec_idx: Vec<usize> = (0..sh.sections.len())
        .filter(|&i| sh.sections[i].doc == di).collect();
    sec_idx.sort_by_key(|&i| (sh.sections[i].start, sh.sections[i].end));
    let secs: Vec<Section> = sec_idx.iter().map(|&i| sh.sections[i].clone()).collect();
    let groups = group_rounds(&secs);
    let mut ntok_total = 0u64;
    for (ri, (a, b)) in groups.iter().enumerate() {
        let members = &secs[*a..=*b];
        let start = members.first().map(|s| s.start).unwrap_or(0);
        let end = members.iter().map(|s| s.end).max().unwrap_or(0);
        let mut date_min = 0u64;
        let mut date_max = 0u64;
        let mut turn_start = u32::MAX;
        let mut turn_end = 0u32;
        let mut any_turn = false;
        let mut text = String::new();
        for s in members {
            if s.date_min > 0 && (date_min == 0 || s.date_min < date_min) { date_min = s.date_min; }
            if s.date_max > date_max { date_max = s.date_max; }
            if let Some(t) = heading_turn(&s.header).or(if s.turn > 0 { Some(s.turn - 1) } else { None }) {
                turn_start = turn_start.min(t);
                turn_end = turn_end.max(t);
                any_turn = true;
            }
            if text.len() < MAX_ROUND_TEXT {
                if let Ok(bytes) = arch.fetch(&SourceRef { doc_id: meta.id.clone(),
                    version: meta.version, start: s.start, end: s.end,
                    section: s.header.clone() }) {
                    let room = MAX_ROUND_TEXT - text.len();
                    let take = bytes.len().min(room);
                    text.push_str(&String::from_utf8_lossy(&bytes[..take]));
                }
            }
        }
        // A round with no turn heading still gets a monotone range so
        // provenance is never empty.
        if !any_turn {
            turn_start = ri as u32;
            turn_end = ri as u32;
        } else if turn_start == u32::MAX {
            turn_start = 0;
        }
        let ntok = token::tokenize(&text).len() as u32;
        ntok_total += ntok as u64;
        let (mut keys, mut facts) = extract_expansion(&text);
        // Fold text dates into the round's range: the date channel and the
        // time-aware expansion both read this, and a turn often states the
        // date its heading does not carry.
        for d in token::extract_dates(&text) {
            if let Ok(v) = d.parse::<u64>() {
                if date_min == 0 || v < date_min { date_min = v; }
                if v > date_max { date_max = v; }
            }
        }
        keys.sort();
        keys.dedup();
        let mut kid: FastMap<String, Vec<u32>> = FastMap::default();
        for k in keys {
            if k.len() > MAX_KEY_LEN { continue; }
            kid.entry(k).or_default().push(ri as u32);
        }
        for (k, ids) in kid {
            dr.keys.push((k, ids));
        }
        facts.sort(); facts.dedup();
        for (k, v) in facts.into_iter().take(MAX_FACTS_PER_ROUND) {
            dr.facts.push(FactRec { round: ri as u32, key: k, value: v });
        }
        dr.rounds.push(RoundRec { round: ri as u32, turn_start, turn_end,
            date_min, date_max, start, end, ntok });
    }
    dr.keys.sort_by(|a, b| a.0.cmp(&b.0));
    let _ = ntok_total;
    Ok(dr)
}

// ---------------------------------------------------------------- expansion rules

/// Function words of the detected language (folded), plus the language-neutral
/// list so a short or mixed text still prunes the obvious fillers.
fn stop_set(tokens: &[String]) -> FastSet<String> {
    let lang = crate::lang::detect(tokens);
    let mut set: FastSet<String> = FastSet::default();
    for w in crate::lang::stop_words(lang) { set.insert(w); }
    for w in ["a", "an", "the", "and", "or", "of", "to", "in", "on", "at",
              "is", "are", "was", "were", "i", "my", "me", "you", "your",
              "it", "this", "that", "with", "for", "by", "as", "be", "not"] {
        set.insert(w.to_string());
    }
    set
}

fn is_content(tok: &str, stops: &FastSet<String>) -> bool {
    tok.chars().count() >= 2
        && tok.chars().any(|c| c.is_alphanumeric())
        && !stops.contains(&crate::lang::fold(tok))
        && !crate::lang::is_stop_word(tok)
}

/// Deterministic expansion terms of one round: keyphrases (content n-grams,
/// proper-noun runs, quoted spans, number/date keys) and user facts.
fn extract_expansion(text: &str) -> (Vec<String>, Vec<(String, String)>) {
    let (lower, case) = token::tokenize_both(text);
    let stops = stop_set(&lower);
    let mut keys: FastMap<String, u32> = FastMap::default();
    let add = |k: String, keys: &mut FastMap<String, u32>| {
        if !k.is_empty() && k.len() <= MAX_KEY_LEN { *keys.entry(k).or_default() += 1; }
    };
    // Unigrams and adjacent content n-grams (2..=3), surface and stem.
    let content: Vec<bool> = lower.iter().map(|t| is_content(t, &stops)).collect();
    for i in 0..lower.len() {
        if !content[i] { continue; }
        add(lower[i].clone(), &mut keys);
        let st = token::stem(&lower[i]);
        if st != lower[i] { add(st, &mut keys); }
        for n in 2..=3usize {
            if i + n > lower.len() || !(i..i + n).all(|j| content[j]) { continue; }
            let phrase = lower[i..i + n].join(" ");
            let stemmed = lower[i..i + n].iter().map(|t| token::stem(t)).collect::<Vec<_>>().join(" ");
            add(phrase, &mut keys);
            if stemmed != lower[i..i + n].join(" ") { add(stemmed, &mut keys); }
        }
    }
    // Proper-noun runs: consecutive capitalized tokens, as one phrase.
    let mut run: Vec<String> = Vec::new();
    let flush = |run: &mut Vec<String>, keys: &mut FastMap<String, u32>| {
        if run.len() >= 2 { add(run.join(" ").to_lowercase(), keys); }
        run.clear();
    };
    for (i, c) in case.iter().enumerate() {
        let cap = c.chars().next().map(|ch| ch.is_uppercase()).unwrap_or(false);
        if cap && content.get(i).copied().unwrap_or(false) {
            run.push(lower.get(i).cloned().unwrap_or_default());
        } else {
            flush(&mut run, &mut keys);
        }
    }
    flush(&mut run, &mut keys);
    // Quoted spans are what a person says a name/term is.
    for quote in quoted_spans(text) {
        let toks = token::tokenize(&quote);
        let keep: Vec<String> = toks.into_iter().filter(|t| is_content(t, &stops)).collect();
        if !keep.is_empty() { add(keep.join(" "), &mut keys); }
    }
    // Numbers, currencies and dates get their locale-independent keys; the
    // date keys double as the time-aware expansion vocabulary.
    for k in crate::lang::numeric_keys(text) { add(k, &mut keys); }
    for d in token::extract_dates(text) { add(format!("@d:{d}"), &mut keys); }

    let mut ranked: Vec<(String, u32)> = keys.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(MAX_KEYS_PER_ROUND);
    let facts = extract_facts(&lower, &stops);
    (ranked.into_iter().map(|(k, _)| k).collect(), facts)
}

fn quoted_spans(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (open, close) in [('"', '"'), ('\u{201c}', '\u{201d}'), ('`', '`')] {
        let mut rest = text;
        while let Some(a) = rest.find(open) {
            let after = &rest[a + open.len_utf8()..];
            let Some(b) = after.find(close) else { break };
            let span = after[..b].trim();
            if !span.is_empty() && span.len() <= 120 { out.push(span.to_string()); }
            rest = &after[b + close.len_utf8()..];
        }
    }
    out
}

/// Copulas that separate a fact key from its value (one set, every shipped
/// language's possessive pattern).
fn is_copula(w: &str) -> bool {
    matches!(w, "is" | "are" | "was" | "were" | "es" | "son" | "era" | "est"
        | "sont" | "ist" | "sind" | "war" | "é" | "são" | "è" | "sono"
        | "zijn")
}

/// Possessive determiners: `my X is Y` and its shipped-language equivalents.
fn is_possessive(w: &str) -> bool {
    matches!(w, "my" | "mi" | "mis" | "mon" | "ma" | "mes" | "mein" | "meine"
        | "meinen" | "meu" | "minha" | "meus" | "minhas" | "mio" | "mia"
        | "mijn" | "mijne")
}

/// Verb + preposition pairs that introduce a typed user fact, in the shipped
/// languages. The label is the fact key that a question can name.
const VERB_FACTS: &[(&str, &str, &str)] = &[
    ("live", "in", "city"), ("lives", "in", "city"), ("moved", "to", "city"),
    ("relocated", "to", "city"), ("vivo", "en", "city"), ("vive", "en", "city"),
    ("habito", "en", "city"), ("habite", "à", "city"), ("habite", "a", "city"),
    ("wohne", "in", "city"), ("moro", "em", "city"), ("vivo", "a", "city"),
    ("woon", "in", "city"),
    ("work", "at", "workplace"), ("work", "for", "workplace"),
    ("working", "at", "workplace"), ("trabajo", "en", "workplace"),
    ("trabajo", "para", "workplace"), ("travaille", "à", "workplace"),
    ("travaille", "chez", "workplace"), ("arbeite", "bei", "workplace"),
    ("arbeite", "in", "workplace"), ("trabalho", "em", "workplace"),
    ("lavoro", "a", "workplace"), ("werk", "bij", "workplace"),
    ("allergic", "to", "allergy"), ("alérgico", "a", "allergy"),
    ("alergico", "a", "allergy"), ("allergique", "à", "allergy"),
    ("allergisch", "gegen", "allergy"), ("allergico", "a", "allergy"),
];

fn value_run(lower: &[String], from: usize, stops: &FastSet<String>, max: usize) -> String {
    let mut out: Vec<String> = Vec::new();
    for t in lower.iter().skip(from).take(max * 2) {
        if !is_content(t, stops) {
            if out.is_empty() { continue; } else { break; }
        }
        out.push(t.clone());
        if out.len() >= max { break; }
    }
    out.join(" ")
}

/// Deterministic user-fact extraction. No model and no benchmark knowledge:
/// the patterns are the possessive copula and a small multilingual verb list.
fn extract_facts(lower: &[String], stops: &FastSet<String>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    while i < lower.len() {
        let t = lower[i].as_str();
        if is_possessive(t) {
            // my <key...> is <value...>
            let mut j = i + 1;
            let mut key: Vec<String> = Vec::new();
            while j < lower.len() && !is_copula(&lower[j]) && key.len() < 5 {
                if is_content(&lower[j], stops) { key.push(lower[j].clone()); }
                j += 1;
            }
            if j < lower.len() && is_copula(&lower[j]) && !key.is_empty() {
                let value = value_run(lower, j + 1, stops, 6);
                if !value.is_empty() { out.push((key.join(" "), value)); }
                i = j;
            }
        } else if i + 1 < lower.len() {
            if let Some((_, _, label)) = VERB_FACTS.iter().find(|(v, p, _)| {
                *v == t && *p == lower[i + 1].as_str()
            }) {
                let value = value_run(lower, i + 2, stops, 6);
                if !value.is_empty() { out.push((label.to_string(), value)); }
            }
        }
        i += 1;
    }
    out
}

fn fact_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    for t in token::tokenize(s) {
        out.push(t.clone());
        let st = token::stem(&t);
        if st != t { out.push(st); }
        for v in crate::lang::variants(&t) { out.push(v); }
    }
    out.sort();
    out.dedup();
    out
}

// ---------------------------------------------------------------- time windows

fn is_leap(y: i64) -> bool { (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 }
fn month_days(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap(y) { 29 } else { 28 },
        _ => 30,
    }
}
fn ymd(y: i64, m: i64, d: i64) -> u64 { (y * 10000 + m * 100 + d).max(0) as u64 }
fn split_date(v: u64) -> (i64, i64, i64) { ((v / 10000) as i64, ((v / 100) % 100) as i64, (v % 100) as i64) }
fn valid_date(v: u64) -> bool {
    let (y, m, d) = split_date(v);
    y >= 1000 && (1..=12).contains(&m) && d >= 1 && d <= month_days(y, m)
}
/// Days since 1970-01-01 (Howard Hinnant's civil calendar).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}
fn add_days(v: u64, n: i64) -> u64 {
    let (y, m, d) = split_date(v);
    let (y2, m2, d2) = civil_from_days(days_from_civil(y, m, d) + n);
    ymd(y2, m2, d2)
}
fn add_months(v: u64, n: i64) -> u64 {
    let (y, m, d) = split_date(v);
    let total = y * 12 + (m - 1) + n;
    let (y2, m2) = (total.div_euclid(12), total.rem_euclid(12) + 1);
    ymd(y2, m2, d.min(month_days(y2, m2)))
}
fn month_range(y: i64, m: i64) -> (u64, u64) {
    let m = m.clamp(1, 12);
    (ymd(y, m, 1), ymd(y, m, month_days(y, m)))
}
fn year_range(y: i64) -> (u64, u64) { (ymd(y, 1, 1), ymd(y, 12, 31)) }

fn base_date_from_env() -> u64 {
    std::env::var("REBAR_BASE_DATE").ok().as_deref()
        .and_then(|s| token::extract_dates(s).into_iter().next().and_then(|d| d.parse::<u64>().ok()))
        .filter(|v| valid_date(*v))
        .unwrap_or_else(|| {
            let (y, m, d) = civil_from_days(
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                    .map(|x| (x.as_secs() / 86400) as i64).unwrap_or(0));
            ymd(y, m, d)
        })
}

fn month_in_query(q: &str) -> Option<(i64, i64)> {
    for pack in crate::lang::packs() {
        for (m, names) in pack.months() {
            for name in names {
                let n = crate::lang::fold(name).to_lowercase();
                if n.chars().count() < 3 { continue; }
                let Some(pos) = q.find(&n) else { continue };
                // A 4-digit year near the month name resolves it; a month
                // without a year is ambiguous, so it stays unresolved.
                let around = &q[pos.saturating_sub(16)..(pos + n.len() + 24).min(q.len())];
                let year = around.split(|c: char| !c.is_ascii_digit())
                    .filter(|w| w.len() == 4)
                    .filter_map(|w| w.parse::<i64>().ok())
                    .find(|y| (1900..=2100).contains(y));
                if let Some(y) = year { return Some((y, *m as i64)); }
            }
        }
    }
    None
}

fn num_word(w: &str) -> Option<i64> {
    Some(match w {
        "one" | "a" | "an" | "un" | "una" | "uno" | "eine" | "ein" | "um" | "une" => 1,
        "two" | "dos" | "deux" | "zwei" | "dois" | "due" => 2,
        "three" | "tres" | "trois" | "drei" | "três" => 3,
        "four" | "cuatro" | "quatre" | "vier" | "quatro" => 4,
        "five" | "cinco" | "cinq" | "fünf" => 5,
        "six" | "seis" | "sechs" => 6,
        "seven" | "siete" | "sept" | "sieben" | "sete" => 7,
        "eight" | "ocho" | "huit" | "acht" | "oito" => 8,
        "nine" | "nueve" | "neuf" | "neun" | "nove" => 9,
        "ten" | "diez" | "dix" | "zehn" | "dez" => 10,
        "eleven" | "once" | "onze" | "elf" => 11,
        "twelve" | "doce" | "douze" | "zwölf" | "doze" => 12,
        _ => return w.parse::<i64>().ok(),
    })
}

/// Resolve the time expression of a query into an inclusive date window
/// (YYYYMMDD). This mirrors the consumer's interval helpers for the
/// expressions they share: explicit dates, years, month names, `N units ago`,
/// `last/this/next week|month|year`, yesterday/today/tomorrow.
pub fn parse_time_window(query: &str, base_date: u64) -> Option<(u64, u64)> {
    let base = if valid_date(base_date) { base_date } else { base_date_from_env() };
    let q = query.to_lowercase();
    // Explicit dates win, then year and month-name forms.
    let mut ds: Vec<u64> = token::extract_dates(query).iter()
        .filter_map(|d| d.parse::<u64>().ok()).filter(|d| valid_date(*d)).collect();
    ds.extend(crate::lang::month_dates(query).iter().filter_map(|d| d.parse::<u64>().ok())
        .filter(|d| valid_date(*d)));
    ds.sort();
    ds.dedup();
    if ds.len() >= 2 { return Some((ds[0], ds[ds.len() - 1])); }
    if ds.len() == 1 { return Some((ds[0], ds[0])); }
    if let Some((y, m)) = month_in_query(&q) { return Some(month_range(y, m)); }
    let words: Vec<&str> = q.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    // A bare four-digit year.
    if let Some(y) = words.iter().find(|w| w.len() == 4 && w.chars().all(|c| c.is_ascii_digit()))
        .and_then(|w| w.parse::<i64>().ok()).filter(|y| (1900..=2100).contains(y)) {
        return Some(year_range(y));
    }
    let has = |w: &str| words.iter().any(|x| *x == w);
    let (by, bm) = { let (y, m, _) = split_date(base); (y, m) };
    if has("today") { return Some((base, base)); }
    if has("yesterday") { let d = add_days(base, -1); return Some((d, d)); }
    if has("tomorrow") { let d = add_days(base, 1); return Some((d, d)); }
    // last/this/next week|month|year
    for (dir, off) in [("last", -1i64), ("this", 0), ("next", 1)] {
        if !has(dir) { continue; }
        if has("week") {
            let anchor = add_days(base, off * 7);
            return Some((add_days(anchor, -3), add_days(anchor, 3)));
        }
        if has("month") { return Some(month_range_of(add_months(ymd(by, bm, 1), off))); }
        if has("year") { return Some(year_range(by + off)); }
    }
    // N days/weeks/months/years ago (or "the past N ...").
    for (i, w) in words.iter().enumerate() {
        let unit = match *w {
            "day" | "days" | "día" | "días" | "dia" | "dias" | "jour" | "jours"
            | "tag" | "tage" | "tagen" | "giorno" | "giorni" | "dag" | "dagen" => "day",
            "week" | "weeks" | "semana" | "semanas" | "semaine" | "semaines"
            | "woche" | "wochen" | "settimana" | "settimane" | "weken" => "week",
            "month" | "months" | "mes" | "meses" | "mois" | "monat" | "monate"
            | "mês" | "mese" | "mesi" | "maand" | "maanden" => "month",
            "year" | "years" | "año" | "años" | "an" | "ans" | "jahr" | "jahre"
            | "ano" | "anos" | "anno" | "anni" | "jaar" | "jaren" => "year",
            _ => continue,
        };
        let n = words[..i].iter().rev().find_map(|x| num_word(x));
        let Some(n) = n else { continue };
        let ago = words[i + 1..].iter().take(4).any(|x| *x == "ago" || *x == "atrás"
            || *x == "hace" || *x == "vor" || *x == "il y a" || *x == "fa");
        let past = words[..i].iter().any(|x| *x == "past" || *x == "last" || *x == "últimos");
        if !ago && !past { continue; }
        return Some(match unit {
            "day" => { let d = add_days(base, -n); (d, d) }
            "week" => { let d = add_days(base, -n * 7); (add_days(d, -6), d) }
            "month" => { let d = add_months(base, -n); month_range_of(d) }
            _ => year_range(by - n),
        });
    }
    None
}

fn month_range_of(day: u64) -> (u64, u64) {
    let (y, m, _) = split_date(day);
    month_range(y, m)
}

fn overlap(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> bool {
    let (a_lo, a_hi) = if a_lo == 0 { (a_hi, a_hi) } else { (a_lo, a_hi.max(a_lo)) };
    let (b_lo, b_hi) = if b_lo == 0 { (b_hi, b_hi) } else { (b_lo, b_hi.max(b_lo)) };
    if a_hi == 0 || b_hi == 0 { return false; }
    a_lo <= b_hi && b_lo <= a_hi
}

// ---------------------------------------------------------------- index assembly

impl RoundIndex {
    fn assemble(docs: FastMap<(String, u32), DocRounds>, fp: u64) -> RoundIndex {
        let mut order: Vec<(String, u32)> = docs.keys().cloned().collect();
        order.sort();
        let mut rounds: Vec<GlobalRound> = Vec::new();
        let mut key_postings: FastMap<String, Vec<u32>> = FastMap::default();
        let mut facts: Vec<(String, String, u32)> = Vec::new();
        let mut fact_index: FastMap<String, Vec<u32>> = FastMap::default();
        let mut docs = docs;
        for key in &order {
            let d = docs.get_mut(key).expect("order from keys");
            let base = rounds.len() as u32;
            d.base = base;
            for (ri, _) in d.rounds.iter().enumerate() {
                rounds.push(GlobalRound { doc: key.clone(), local: ri as u32 });
            }
            for (k, ids) in &d.keys {
                let post = key_postings.entry(k.clone()).or_default();
                for &l in ids { post.push(base + l); }
            }
            for f in &d.facts {
                let fid = facts.len() as u32;
                facts.push((f.key.clone(), f.value.clone(), base + f.round));
                for t in fact_tokens(&f.key).into_iter().chain(fact_tokens(&f.value)) {
                    let list = fact_index.entry(t).or_default();
                    if list.last().copied() != Some(fid) { list.push(fid); }
                }
            }
        }
        for list in key_postings.values_mut() { list.sort_unstable(); list.dedup(); }
        for list in fact_index.values_mut() { list.sort_unstable(); list.dedup(); }
        let info = RoundInfo {
            version: ROUNDS_VERSION, rules_version: ROUNDS_RULES_VERSION,
            docs: docs.len(), rounds: rounds.len(), keys: key_postings.len(),
            facts: facts.len(), bytes: 0, loaded: false, rebuilt: 0,
        };
        RoundIndex { docs, order, rounds, key_postings, fact_index, facts, fp, epoch: String::new(), info }
    }

    pub fn fingerprint(&self) -> u64 { self.fp }
    pub fn info(&self) -> &RoundInfo { &self.info }
    pub fn n_rounds(&self) -> usize { self.rounds.len() }

    pub fn round_ref(&self, gid: u32) -> Option<RoundRef> {
        let gr = self.rounds.get(gid as usize)?;
        let d = self.docs.get(&gr.doc)?;
        let r = d.rounds.get(gr.local as usize)?;
        Some(RoundRef { doc_id: gr.doc.0.clone(), version: gr.doc.1,
            round: r.round, turn_start: r.turn_start, turn_end: r.turn_end,
            date_min: r.date_min, date_max: r.date_max, start: r.start, end: r.end })
    }

    /// The round of a document that contains the given section span.
    pub fn round_at(&self, doc_id: &str, version: u32, start: u64, end: u64) -> Option<u32> {
        let d = self.docs.get(&(doc_id.to_string(), version))?;
        for (i, r) in d.rounds.iter().enumerate() {
            if start >= r.start && end <= r.end {
                return Some(d.base + i as u32);
            }
        }
        // A section that straddles two rounds (a header whose span covers
        // children) belongs to the round it overlaps most.
        d.rounds.iter().enumerate()
            .map(|(i, r)| {
                let lo = start.max(r.start);
                let hi = end.min(r.end);
                (i, hi.saturating_sub(lo))
            })
            .filter(|(_, ov)| *ov > 0)
            .max_by_key(|(i, ov)| (*ov, std::cmp::Reverse(*i)))
            .map(|(i, _)| d.base + i as u32)
    }

    fn n_doc_rounds(&self, doc_id: &str, version: u32) -> u32 {
        self.docs.get(&(doc_id.to_string(), version)).map(|d| d.rounds.len() as u32).unwrap_or(0)
    }

    // ------------------------------------------------------------ sidecar

    fn sidecar_path(root: &Path) -> PathBuf { root.join(INDEX_DIR).join(ROUNDS_FILE) }

    fn encode(&self) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(ROUNDS_MAGIC);
        put_u32(&mut b, ROUNDS_VERSION);
        put_u32(&mut b, ROUNDS_RULES_VERSION);
        put_str(&mut b, &self.epoch);
        put_u64(&mut b, self.fp);
        put_u32(&mut b, self.order.len() as u32);
        for key in &self.order {
            if let Some(d) = self.docs.get(key) { d.encode(&mut b); }
        }
        let sum = fnv_hash(&b);
        b.extend_from_slice(&sum.to_le_bytes());
        b
    }

    fn decode(buf: &[u8]) -> Result<RoundIndex> {
        if buf.len() < 8 + 8 + 4 { return Err(msg("rounds sidecar too small")); }
        let (body, tail) = buf.split_at(buf.len() - 8);
        if fnv_hash(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err(msg("rounds sidecar checksum mismatch"));
        }
        let mut r = Rd::new(body);
        if r.take(8)? != ROUNDS_MAGIC { return Err(msg("bad rounds magic")); }
        let version = r.u32()?;
        if version != ROUNDS_VERSION { return Err(msg(format!("rounds version {version} needs migration"))); }
        let rules = r.u32()?;
        if rules != ROUNDS_RULES_VERSION { return Err(msg(format!("rounds rules {rules} need rebuild"))); }
        let epoch = r.string()?;
        let fp = r.u64()?;
        let nd = r.u32()?;
        if nd > MAX_SIDECAR_DOCS { return Err(msg("rounds sidecar doc count out of range")); }
        let mut docs: FastMap<(String, u32), DocRounds> = FastMap::default();
        for _ in 0..nd {
            let d = DocRounds::decode(&mut r)?;
            docs.insert((d.doc_id.clone(), d.version), d);
        }
        if r.left() != 0 { return Err(msg("rounds sidecar trailing bytes")); }
        let mut idx = RoundIndex::assemble(docs, fp);
        idx.epoch = epoch;
        idx.info.loaded = true;
        Ok(idx)
    }

    fn load(root: &Path) -> Result<Option<RoundIndex>> {
        let path = Self::sidecar_path(root);
        let buf = match std::fs::read(&path) {
            Ok(b) => b, Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        // A sidecar from another format/rules version is not an error: the
        // layer migrates by rebuilding from the archive documents.
        Ok(RoundIndex::decode(&buf).ok())
    }

    fn save(&self, root: &Path) -> Result<u64> {
        let buf = self.encode();
        segment::write_atomic_durable(&Self::sidecar_path(root), &buf).map_err(msg)?;
        Ok(buf.len() as u64)
    }

    /// Load the sidecar when it matches the archive and the rules, rebuild
    /// only the documents whose fingerprint changed, and persist the result.
    /// `force` ignores the sidecar (the `rounds-rebuild` path).
    pub fn from_archive(arch: &Archive, docs: &[DocMeta], fp: u64, force: bool) -> Result<RoundIndex> {
        let old = if force { None } else { RoundIndex::load(&arch.root)? };
        // The epoch certifies the archive; the doc-set fingerprint only says
        // which documents exist, so a new ingest must not throw away the
        // rounds of unchanged documents.
        let old = old.filter(|o| o.epoch == arch.epoch());
        let reusable = old.is_some();
        let old = old.unwrap_or_else(|| RoundIndex::assemble(FastMap::default(), fp));
        let mut out: FastMap<(String, u32), DocRounds> = FastMap::default();
        let mut rebuilt = 0usize;
        for meta in docs {
            let key = (meta.id.clone(), meta.version);
            if let Some(d) = old.docs.get(&key) {
                if d.fingerprint == meta.fingerprint { out.insert(key, d.clone()); continue; }
            }
            out.insert(key, build_doc(arch, meta)?);
            rebuilt += 1;
        }
        let live: FastSet<(&str, u32)> = docs.iter().map(|m| (m.id.as_str(), m.version)).collect();
        let dropped = old.docs.keys().filter(|(id, v)| !live.contains(&(id.as_str(), *v))).count();
        let mut idx = RoundIndex::assemble(out, fp);
        idx.epoch = arch.epoch();
        idx.info.loaded = reusable && rebuilt == 0 && dropped == 0;
        idx.info.rebuilt = rebuilt;
        // Persist when the sidecar was absent/stale or documents changed;
        // a read-only archive still answers, it just cannot cache.
        if !reusable || rebuilt > 0 || dropped > 0 {
            match idx.save(&arch.root) {
                Ok(bytes) => idx.info.bytes = bytes,
                Err(e) => {
                    if force { return Err(e); }
                }
            }
        } else if let Ok(md) = std::fs::metadata(Self::sidecar_path(&arch.root)) {
            idx.info.bytes = md.len();
        }
        Ok(idx)
    }
}

// ---------------------------------------------------------------- query expansion

fn query_content(query: &str) -> (Vec<String>, Vec<String>, FastSet<String>) {
    let (lower, case) = token::tokenize_both(query);
    let stops = stop_set(&lower);
    (lower, case, stops)
}

impl RoundIndex {
    /// Deterministic query expansion: keyphrase postings, the fact dictionary
    /// (K=V plus fact terms) and a resolved time window.
    pub fn expand_query(&self, query: &str, base_date: u64) -> QueryExpansion {
        let mut out = QueryExpansion::default();
        let (lower, case, stops) = query_content(query);
        if lower.is_empty() { return out; }
        let content: Vec<bool> = lower.iter().map(|t| is_content(t, &stops)).collect();
        let mut keys: FastSet<String> = FastSet::default();
        let push_key = |k: String, keys: &mut FastSet<String>| { if !k.is_empty() { keys.insert(k); } };
        for i in 0..lower.len() {
            if !content[i] { continue; }
            push_key(lower[i].clone(), &mut keys);
            push_key(token::stem(&lower[i]), &mut keys);
            for n in 2..=3usize {
                if i + n > lower.len() || !(i..i + n).all(|j| content[j]) { continue; }
                let phrase = lower[i..i + n].join(" ");
                push_key(phrase.clone(), &mut keys);
                push_key(lower[i..i + n].iter().map(|t| token::stem(t)).collect::<Vec<_>>().join(" "), &mut keys);
            }
        }
        // Capitalized runs of the query are name-like keys too.
        let mut run: Vec<String> = Vec::new();
        for (i, c) in case.iter().enumerate() {
            let cap = c.chars().next().map(|ch| ch.is_uppercase()).unwrap_or(false);
            if cap && content.get(i).copied().unwrap_or(false) {
                run.push(lower[i].clone());
            } else if run.len() >= 2 {
                push_key(run.join(" "), &mut keys);
                run.clear();
            } else { run.clear(); }
        }
        if run.len() >= 2 { push_key(run.join(" "), &mut keys); }
        for k in crate::lang::numeric_keys(query) { push_key(k, &mut keys); }
        for d in token::extract_dates(query) { push_key(format!("@d:{d}"), &mut keys); }

        let n = self.rounds.len() as f64;
        for k in keys {
            let Some(post) = self.key_postings.get(&k) else { continue };
            let words = k.split_whitespace().count() as f64;
            let idf = 1.0 + (n / (post.len() as f64 + 1.0)).ln();
            let w = (1.0 + 0.5 * (words - 1.0).max(0.0)) * idf;
            out.matched_keys += 1;
            for &gid in post { *out.round_scores.entry(gid).or_default() += w; }
        }
        // Fact dictionary: a token of the query that appears in a stored fact
        // pulls in the other side of that fact (value for a key, key for a
        // value) and the round that stated it.
        let mut seen_fact: FastSet<u32> = FastSet::default();
        for t in &lower {
            let mut forms = vec![t.clone(), token::stem(t)];
            forms.extend(crate::lang::variants(t));
            for f in forms {
                let Some(ids) = self.fact_index.get(&f) else { continue };
                for &fid in ids {
                    if !seen_fact.insert(fid) { continue; }
                    let Some((k, v, gid)) = self.facts.get(fid as usize) else { continue };
                    *out.round_scores.entry(*gid).or_default() += 1.5;
                    for side in [k, v] {
                        for tok in token::tokenize(side) {
                            if !lower.contains(&tok) && !out.terms.contains(&tok) {
                                out.terms.push(tok);
                            }
                        }
                    }
                    out.matched_facts += 1;
                }
            }
        }
        out.window = parse_time_window(query, base_date);
        if let Some((lo, hi)) = out.window {
            // Time-aware expansion: a round whose date range overlaps the
            // resolved window is a candidate; it is weighted below a lexical
            // match so a date alone cannot outrank the words.
            for gid in 0..self.rounds.len() as u32 {
                if let Some(r) = self.round_ref(gid) {
                    if overlap(r.date_min, r.date_max, lo, hi) {
                        *out.round_scores.entry(gid).or_default() += 0.6;
                    }
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------- archive integration

impl Archive {
    /// Live text documents, the round layer's population.
    pub(crate) fn live_text_docs(&self) -> Vec<DocMeta> {
        let mut docs: Vec<DocMeta> = self.latest_docs().into_iter()
            .filter(|d| d.kind == KIND_TEXT).collect();
        docs.sort_by(|a, b| a.id.cmp(&b.id).then(a.version.cmp(&b.version)));
        docs
    }

    /// The round index, built lazily and cached until the doc set changes.
    pub fn rounds_index(&self) -> Result<std::sync::Arc<RoundIndex>> {
        let docs = self.live_text_docs();
        let fp = docset_fp(&docs);
        if let Ok(g) = self.rounds.read() {
            if let Some((cached_fp, idx)) = g.as_ref() {
                if *cached_fp == fp { return Ok(idx.clone()); }
            }
        }
        let mut g = self.rounds.write().map_err(|_| msg("rounds cache poisoned"))?;
        if let Some((cached_fp, idx)) = g.as_ref() {
            if *cached_fp == fp { return Ok(idx.clone()); }
        }
        let idx = std::sync::Arc::new(RoundIndex::from_archive(self, &docs, fp, false)?);
        *g = Some((fp, idx.clone()));
        Ok(idx)
    }

    /// Force a rebuild of the round sidecar from the archive documents.
    pub fn rounds_rebuild(&self) -> Result<RoundInfo> {
        let docs = self.live_text_docs();
        let fp = docset_fp(&docs);
        let idx = std::sync::Arc::new(RoundIndex::from_archive(self, &docs, fp, true)?);
        let info = idx.info.clone();
        if let Ok(mut g) = self.rounds.write() { *g = Some((fp, idx)); }
        Ok(info)
    }

    pub fn rounds_info(&self) -> Result<RoundInfo> {
        Ok(self.rounds_index()?.info.clone())
    }

    /// Round-level search: section hits are folded into rounds, expansion and
    /// neighbour rounds are added under their budgets, and the result keeps
    /// round provenance for every hit.
    pub fn search_rounds(&self, query: &str, scope: &QueryScope, cfg: &RoundCfg) -> Result<RoundSearch> {
        // `enabled` is the product flag: off means round granularity without
        // the derived extras (expansion, time window, neighbour rounds).
        let cfg = if cfg.enabled { *cfg } else {
            RoundCfg { expand: false, time: false, neighbors: 0, ..*cfg }
        };
        let cfg = &cfg;
        let idx = self.rounds_index()?;
        // Owner/tenant/space isolation: the same scope mask the section
        // search uses is applied to every round the expansion and neighbour
        // paths add, so a derived posting can never widen a caller's view.
        let mask = if !scope.doc_ids.is_empty() || !scope.collections.is_empty()
            || !scope.owners.is_empty() || !scope.tags_any.is_empty()
            || scope.after.is_some() || scope.before.is_some() {
            Some(ScopeMask::build(self, scope))
        } else { None };
        let q = Query { text: query.to_string(), scope: scope.clone() };
        let base_hits = self.search_query(&q, cfg.pool);
        let mut out = RoundSearch::default();
        let mut scores: FastMap<u32, (f64, u32)> = FastMap::default();
        for h in &base_hits {
            if let Some(gid) = idx.round_at(&h.source.doc_id, h.source.version, h.source.start, h.source.end) {
                let e = scores.entry(gid).or_insert((0.0, 0));
                e.0 = e.0.max(h.score);
                e.1 += 1;
            }
        }
        let base_top = scores.values().map(|(s, _)| *s).fold(0.0, f64::max);
        out.base_rounds = scores.len();
        for (_, (s, n)) in scores.iter_mut() {
            *s += 0.15 * (*n as f64).ln_1p();
        }
        if cfg.expand || cfg.time {
            let base_date = scope.after.as_deref().and_then(|a| token::extract_dates(a).into_iter().next())
                .and_then(|d| d.parse().ok()).unwrap_or(0);
            let exp = idx.expand_query(query, base_date);
            out.matched_keys = exp.matched_keys;
            out.matched_facts = exp.matched_facts;
            out.window = exp.window;
            let max_exp = exp.round_scores.values().cloned().fold(0.0, f64::max);
            if max_exp > 0.0 {
                let target = if base_top > 0.0 { base_top * 0.35 } else { 1.0 };
                let scale = target / max_exp;
                for (gid, s) in exp.round_scores {
                    if !self.round_in_scope(&idx, mask.as_ref(), gid) { continue; }
                    let e = scores.entry(gid).or_insert((0.0, 0));
                    e.0 += s * scale;
                    out.expanded_rounds += 1;
                }
            }
        }
        let mut ranked: Vec<(u32, f64)> = scores.into_iter().map(|(g, (s, _))| (g, s)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(cfg.max_rounds);
        let selected: FastSet<u32> = ranked.iter().map(|(g, _)| *g).collect();
        let mut hits: Vec<RoundHit> = Vec::new();
        for (gid, score) in &ranked {
            if let Some(h) = self.round_hit(&idx, *gid, *score, vec!["round".to_string()], false) {
                hits.push(h);
            }
        }
        // Neighbour expansion under a byte budget: adjacent rounds of the same
        // document are admitted in rank order until the budget is spent.
        if cfg.neighbors > 0 && cfg.neighbor_budget > 0 {
            let mut budget = cfg.neighbor_budget;
            let mut seen: FastSet<u32> = selected.clone();
            for (gid, score) in &ranked {
                let Some(r) = idx.round_ref(*gid) else { continue };
                let n = idx.n_doc_rounds(&r.doc_id, r.version);
                if n <= 1 { continue; }
                for dist in 1..=cfg.neighbors {
                    for cand in [r.round.checked_sub(dist), Some(r.round + dist)] {
                        let Some(c) = cand.filter(|c| *c < n) else { continue };
                        let cg = idx.docs.get(&(r.doc_id.clone(), r.version))
                            .map(|d| d.base + c).unwrap_or(u32::MAX);
                        if cg == u32::MAX || !seen.insert(cg) { continue; }
                        if !self.round_in_scope(&idx, mask.as_ref(), cg) { continue; }
                        let Some(cr) = idx.round_ref(cg) else { continue };
                        if cr.bytes() > budget as u64 {
                            out.dropped_by_budget += 1;
                            continue;
                        }
                        budget -= cr.bytes() as usize;
                        out.neighbor_bytes += cr.bytes();
                        out.neighbors_added += 1;
                        let decay = 0.5f64.powi(dist as i32);
                        if let Some(h) = self.round_hit(&idx, cg, score * decay,
                            vec!["neighbor".to_string()], true) {
                            hits.push(h);
                        }
                    }
                }
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score)
            .then(a.round.doc_id.cmp(&b.round.doc_id))
            .then(a.round.round.cmp(&b.round.round)));
        out.hits = hits;
        Ok(out)
    }

    /// Whether a round's document (and date range) is inside the caller's
    /// scope. `None` means an unscoped query, which sees everything.
    fn round_in_scope(&self, idx: &RoundIndex, mask: Option<&ScopeMask>, gid: u32) -> bool {
        let Some(mask) = mask else { return true };
        let Some(r) = idx.round_ref(gid) else { return false };
        let si = self.shard_of(&r.doc_id);
        let Some(sh) = self.shards.get(si) else { return false };
        let Some(di) = sh.docs.iter().position(|d| d.id == r.doc_id && d.version == r.version)
            else { return false };
        if !mask.doc(si, di) { return false; }
        if let Some(av) = mask.after {
            if r.date_max == 0 || r.date_max < av { return false; }
        }
        if let Some(bv) = mask.before {
            if r.date_min == 0 || r.date_min > bv { return false; }
        }
        true
    }

    fn round_hit(&self, idx: &RoundIndex, gid: u32, score: f64,
                 channels: Vec<String>, neighbor: bool) -> Option<RoundHit> {
        let r = idx.round_ref(gid)?;
        let turns = self.round_turns(&r);
        let source = SourceRef {
            doc_id: r.doc_id.clone(), version: r.version,
            start: r.start, end: r.end,
            section: turns.first().map(|t| t.section.clone()).unwrap_or_default(),
        };
        Some(RoundHit { source, round: r, score, channels, turns, neighbor })
    }

    fn round_turns(&self, r: &RoundRef) -> Vec<SourceRef> {
        let si = self.shard_of(&r.doc_id);
        let Some(sh) = self.shards.get(si) else { return Vec::new() };
        let Some(di) = sh.docs.iter().position(|d| d.id == r.doc_id && d.version == r.version) else {
            return Vec::new();
        };
        let mut out: Vec<SourceRef> = sh.sections.iter().filter(|s| {
            s.doc == di && s.start >= r.start && s.end <= r.end
        }).map(|s| SourceRef { doc_id: r.doc_id.clone(), version: r.version,
            start: s.start, end: s.end, section: s.header.clone() }).collect();
        out.sort_by_key(|s| s.start);
        out
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IngestOptions;

    fn tmpdir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("rebar-rounds-{}-{}-{}", std::process::id(),
            name, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().subsec_nanos()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn session_md(id: &str, date: &str, turns: &[(&str, &str)]) -> String {
        let mut s = format!("# Session {id} {date}\n\n");
        for (n, (role, text)) in turns.iter().enumerate() {
            s.push_str(&format!("## {n:02} {role} ({date})\n\n{text}\n\n"));
        }
        s
    }

    fn ingest_session(arch: &mut Archive, id: &str, date: &str, turns: &[(&str, &str)],
                      opts: &IngestOptions) -> DocMeta {
        let md = session_md(id, date, turns);
        arch.ingest_blobs(vec![IngestBlob { doc_id: id.to_string(),
            data: md.into_bytes(), opts: opts.clone() }]).unwrap().pop().unwrap()
    }

    #[test]
    fn rounds_group_user_turns_with_replies() {
        let mk = |sp: &str, hdr: &str| Section { doc: 0, start: 0, end: 1, header: hdr.into(),
            date_min: 0, date_max: 0, turn: 0, speaker: sp.into() };
        let secs = vec![
            mk("", "# Session s1"),
            mk("User", "s1 > 00 User (d)"),
            mk("Assistant", "s1 > 01 Assistant (d)"),
            mk("User", "s1 > 02 User (d)"),
            mk("Assistant", "s1 > 03 Assistant (d)"),
            mk("Assistant", "s1 > 04 Assistant (d)"),
        ];
        let groups = group_rounds(&secs);
        assert_eq!(groups, vec![(0, 2), (3, 5)]);
    }

    #[test]
    fn rounds_pair_turns_without_speakers() {
        let mk = |hdr: &str| Section { doc: 0, start: 0, end: 1, header: hdr.into(),
            date_min: 0, date_max: 0, turn: 0, speaker: String::new() };
        let secs = vec![mk("h > 0"), mk("h > 1"), mk("h > 2"), mk("h > 3")];
        assert_eq!(group_rounds(&secs), vec![(0, 1), (2, 3)]);
    }

    #[test]
    fn plain_documents_keep_one_round_per_section() {
        let mk = |hdr: &str| Section { doc: 0, start: 0, end: 1, header: hdr.into(),
            date_min: 0, date_max: 0, turn: 0, speaker: String::new() };
        let secs = vec![mk("# a"), mk("# b"), mk("# c")];
        assert_eq!(group_rounds(&secs), vec![(0, 0), (1, 1), (2, 2)]);
    }

    #[test]
    fn expansion_is_deterministic_and_multilingual() {
        let (a, fa) = extract_expansion("I live in Berlin and my favourite ice cream flavour is mint chip.");
        let (b, fb) = extract_expansion("I live in Berlin and my favourite ice cream flavour is mint chip.");
        assert_eq!(a, b);
        assert_eq!(fa, fb);
        assert!(a.iter().any(|k| k == "berlin"), "{a:?}");
        assert!(fa.iter().any(|(k, v)| k == "city" && v == "berlin"), "{fa:?}");
        assert!(fa.iter().any(|(k, v)| k.contains("ice cream") && v == "mint chip"), "{fa:?}");
        // Spanish: stopwords come from the pack, the possessive fact rule is
        // shared, so the same mechanism works without English.
        let (_, f) = extract_expansion("Vivo en Madrid y mi color favorito es azul.");
        assert!(f.iter().any(|(k, v)| k == "city" && v == "madrid"), "{f:?}");
        assert!(f.iter().any(|(k, v)| k.contains("color") && v == "azul"), "{f:?}");
    }

    #[test]
    fn time_window_absolute_and_relative() {
        assert_eq!(parse_time_window("what happened on 2023-04-10", 0), Some((20230410, 20230410)));
        assert_eq!(parse_time_window("in April 2023", 0), Some((20230401, 20230430)));
        assert_eq!(parse_time_window("in 2023", 0), Some((20230101, 20231231)));
        let base = 20260410u64;
        assert_eq!(parse_time_window("what did I do yesterday", base), Some((20260409, 20260409)));
        assert_eq!(parse_time_window("3 days ago", base), Some((20260407, 20260407)));
        assert_eq!(parse_time_window("last month", base), Some((20260301, 20260331)));
        assert_eq!(parse_time_window("no time here", base), None);
    }

    #[test]
    fn sidecar_roundtrip_and_incremental_rebuild() {
        let dir = tmpdir("sidecar");
        let mut arch = Archive::create(&dir).unwrap();
        let o = IngestOptions::default();
        ingest_session(&mut arch, "s1", "2023-04-10", &[
            ("User", "I live in Berlin and I like mint ice cream."),
            ("Assistant", "Berlin is a lovely city."),
            ("User", "My cat is named Whiskers."),
            ("Assistant", "Whiskers is a good name."),
        ], &o);
        let idx = arch.rounds_index().unwrap();
        assert_eq!(idx.info().docs, 1);
        assert_eq!(idx.info().rounds, 2, "{:?}", idx.info());
        assert!(rounds_path(&dir).exists());
        // A fresh archive open loads the sidecar instead of rebuilding.
        let arch2 = Archive::open(&dir).unwrap();
        let idx2 = arch2.rounds_index().unwrap();
        assert!(idx2.info().loaded, "sidecar not reused: {:?}", idx2.info());
        assert_eq!(idx2.info().rounds, 2);
        // New ingest -> only the new document is built; old rounds survive.
        let mut arch3 = Archive::open(&dir).unwrap();
        ingest_session(&mut arch3, "s2", "2023-04-11", &[
            ("User", "I work at Acme."), ("Assistant", "Noted."),
        ], &o);
        let idx3 = arch3.rounds_index().unwrap();
        assert_eq!(idx3.info().docs, 2);
        assert_eq!(idx3.info().rounds, 3);
        assert!(!idx3.info().loaded);
        assert_eq!(idx3.info().rebuilt, 1, "only the new document rebuilds: {:?}", idx3.info());
    }

    fn rounds_path(root: &Path) -> PathBuf { root.join(INDEX_DIR).join(ROUNDS_FILE) }

    #[test]
    fn incompatible_sidecar_version_is_rebuilt() {
        let dir = tmpdir("migrate");
        let mut arch = Archive::create(&dir).unwrap();
        ingest_session(&mut arch, "s1", "2023-04-10", &[
            ("User", "I live in Berlin."), ("Assistant", "Ok."),
        ], &IngestOptions::default());
        let _ = arch.rounds_index().unwrap();
        // Rewrite the sidecar header with an unknown version: the layer must
        // fall back to a rebuild from the documents, not decode garbage.
        let p = rounds_path(&dir);
        let mut b = std::fs::read(&p).unwrap();
        b[8..12].copy_from_slice(&999u32.to_le_bytes());
        let body_len = b.len() - 8;
        let sum = fnv_hash(&b[..body_len]);
        b[body_len..].copy_from_slice(&sum.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        let arch2 = Archive::open(&dir).unwrap();
        let idx = arch2.rounds_index().unwrap();
        assert_eq!(idx.info().rounds, 1);
        assert!(!idx.info().loaded);
        // and the rebuilt sidecar is current again
        let idx2 = Archive::open(&dir).unwrap().rounds_index().unwrap();
        assert!(idx2.info().loaded);
    }

    #[test]
    fn search_returns_round_granularity_with_provenance() {
        let dir = tmpdir("search");
        let mut arch = Archive::create(&dir).unwrap();
        ingest_session(&mut arch, "s1", "2023-04-10", &[
            ("User", "I adopted a dog named Rex in April."),
            ("Assistant", "Lovely choice."),
            ("User", "Bananas are yellow."),
            ("Assistant", "Indeed."),
        ], &IngestOptions::default());
        let cfg = RoundCfg { enabled: true, ..RoundCfg::default() };
        let res = arch.search_rounds("what is my dog named", &QueryScope::default(), &cfg).unwrap();
        assert!(!res.hits.is_empty(), "{res:?}");
        let h = &res.hits[0];
        assert_eq!(h.round.turn_start, 0);
        assert_eq!(h.round.turn_end, 1);
        assert!(h.turns.len() >= 2, "turn refs missing: {:?}", h.turns);
        assert!(h.source.end > h.source.start);
        // Neighbour expansion: round 1 is adjacent to round 0.
        assert!(res.hits.iter().any(|x| x.neighbor && x.round.round == 1), "{:?}",
            res.hits.iter().map(|h| (h.round.round, h.neighbor, h.score)).collect::<Vec<_>>());
    }

    #[test]
    fn neighbour_budget_is_bounded() {
        let dir = tmpdir("budget");
        let mut arch = Archive::create(&dir).unwrap();
        let owned: Vec<(String, String)> = (0..6).map(|i| if i == 0 {
            ("User".to_string(), "the shared needle fact number is repeated".to_string())
        } else if i % 2 == 0 {
            ("User".to_string(), format!("filler question number {i}"))
        } else {
            ("Assistant".to_string(), format!("filler reply number {i}"))
        }).collect();
        let turns: Vec<(&str, &str)> = owned.iter()
            .map(|(a, b)| (a.as_str(), b.as_str())).collect();
        ingest_session(&mut arch, "s1", "2023-04-10", &turns, &IngestOptions::default());
        let cfg = RoundCfg { enabled: true, neighbors: 3, neighbor_budget: 1, ..RoundCfg::default() };
        let res = arch.search_rounds("shared needle", &QueryScope::default(), &cfg).unwrap();
        assert_eq!(res.neighbor_bytes, 0);
        assert!(res.dropped_by_budget > 0, "{res:?}");
    }

    #[test]
    fn expansion_respects_document_scope() {
        let dir = tmpdir("scope");
        let mut arch = Archive::create(&dir).unwrap();
        let mut o1 = IngestOptions::default(); o1.owner = "alice".into();
        let mut o2 = IngestOptions::default(); o2.owner = "bob".into();
        ingest_session(&mut arch, "alice_doc", "2023-04-10", &[
            ("User", "My secret project is ORBITAL."), ("Assistant", "Ok."),
        ], &o1);
        ingest_session(&mut arch, "bob_doc", "2023-04-11", &[
            ("User", "My secret project is SUBMARINE."), ("Assistant", "Ok."),
        ], &o2);
        let mut scope = QueryScope::default(); scope.owners = vec!["alice".into()];
        let cfg = RoundCfg { enabled: true, ..RoundCfg::default() };
        let res = arch.search_rounds("secret project", &scope, &cfg).unwrap();
        assert!(!res.hits.is_empty());
        assert!(res.hits.iter().all(|h| h.round.doc_id == "alice_doc"),
            "{:?}", res.hits.iter().map(|h| &h.round.doc_id).collect::<Vec<_>>());
    }

    #[test]
    fn date_scope_excludes_expanded_rounds() {
        let dir = tmpdir("datescope");
        let mut arch = Archive::create(&dir).unwrap();
        ingest_session(&mut arch, "old", "2023-04-10", &[
            ("User", "My secret project is ORBITAL."), ("Assistant", "Ok."),
        ], &IngestOptions::default());
        ingest_session(&mut arch, "new", "2023-05-10", &[
            ("User", "My secret project is SUBMARINE."), ("Assistant", "Ok."),
        ], &IngestOptions::default());
        let mut scope = QueryScope::default();
        scope.after = Some("2023-05-01".into());
        let cfg = RoundCfg { enabled: true, time: false, ..RoundCfg::default() };
        // "ORBITAL" is a key posting of the old round: the expansion must not
        // re-introduce it past the date bound the caller set.
        let res = arch.search_rounds("ORBITAL", &scope, &cfg).unwrap();
        assert!(res.hits.iter().all(|h| h.round.doc_id == "new"),
            "{:?}", res.hits.iter().map(|h| &h.round.doc_id).collect::<Vec<_>>());
        // and a collection scope is honoured through the same mask
        let mut scope = QueryScope::default();
        scope.collections = vec!["nope".into()];
        let res = arch.search_rounds("secret project", &scope, &cfg).unwrap();
        assert!(res.hits.is_empty(), "{:?}", res.hits.len());
    }

    #[test]
    fn disabled_config_keeps_rounds_but_drops_extras() {
        let dir = tmpdir("gate");
        let mut arch = Archive::create(&dir).unwrap();
        ingest_session(&mut arch, "s1", "2023-04-10", &[
            ("User", "My favourite ice cream flavour is mint chip."),
            ("Assistant", "Mint chip it is."),
        ], &IngestOptions::default());
        let off = RoundCfg { enabled: false, ..RoundCfg::default() };
        let res = arch.search_rounds("which ice cream do I like", &QueryScope::default(), &off).unwrap();
        assert!(!res.hits.is_empty());
        assert_eq!(res.matched_facts, 0);
        assert_eq!(res.matched_keys, 0);
        assert_eq!(res.neighbors_added, 0);
        assert_eq!(res.window, None);
        let on = RoundCfg { enabled: true, ..RoundCfg::default() };
        let res = arch.search_rounds("which ice cream do I like", &QueryScope::default(), &on).unwrap();
        assert!(res.matched_facts >= 1 || res.matched_keys >= 1, "{res:?}");
    }

    #[test]
    fn query_expansion_uses_fact_dictionary() {
        let dir = tmpdir("facts");
        let mut arch = Archive::create(&dir).unwrap();
        ingest_session(&mut arch, "s1", "2023-04-10", &[
            ("User", "My favourite ice cream flavour is mint chip."),
            ("Assistant", "Mint chip it is."),
        ], &IngestOptions::default());
        let idx = arch.rounds_index().unwrap();
        let exp = idx.expand_query("which ice cream do I like", 0);
        assert!(exp.matched_facts >= 1, "{exp:?}");
        assert!(exp.terms.iter().any(|t| t == "mint" || t == "chip"), "{exp:?}");
        assert!(exp.round_scores.values().any(|s| *s > 0.0));
    }
}
