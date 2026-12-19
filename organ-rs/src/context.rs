//! Typed context package (§9): a bounded working set with provenance,
//! computed values kept separate from evidence, and explicit verification.
//! Unverified computed values are labelled, never silently promoted to facts.
//!
//! Assembly is Rust's job: it is a loop over retrieved hits with exact byte
//! fetches, identity dedup, a byte budget and version-conflict detection.
//! The excerpt keeps the archive's byte-per-character convention (latin-1,
//! one char per stored byte), so a consumer that slices the package by
//! character offsets gets the same characters it would get from the stored
//! document - a lossy UTF-8 decode would turn an accented byte into U+FFFD
//! and break the offset identity the package exists to preserve.

use crate::{Archive, Hit, Query, QueryScope, SourceRef};
use std::collections::{BTreeMap, HashSet};

/// How many hits share the budget before any one of them may take it all.
/// A package is a working set, not a single document: with 20 hits and a
/// 16 KiB budget, letting the first hit read 16 KiB leaves nothing for the
/// doc that actually carries the other half of a multi-hop answer.
const FAIR_SHARE: u64 = 2048;
/// Bytes read per fetch while looking for the matching region of a long
/// section. Bounded so scanning a 5 MB section never allocates 5 MB.
const SCAN_CHUNK: u64 = 256 * 1024;
/// A single section's match scan is bounded: past this the excerpt falls
/// back to the section prefix (still marked truncated), rather than paying
/// an unbounded read for one hit.
const SCAN_CAP_PER_SECTION: u64 = 32 * 1024 * 1024;
/// Whole-package scan budget, so twenty huge hits cannot each scan 32 MB.
const SCAN_CAP_PER_PACKAGE: u64 = 64 * 1024 * 1024;
/// Recorded matching lines per section; beyond this the earliest lines win
/// and the scan stops (a pathological query matching everywhere).
const MAX_MATCH_LINES: usize = 8192;

#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceRole {
    Input,
    Output,
    Evidence,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub intent: String,
    pub scope: String,
}

#[derive(Clone, Debug)]
pub struct EvidenceItem {
    pub source: SourceRef,
    pub excerpt: String,
    pub role: EvidenceRole,
    pub score: f64,
    /// Offset of `excerpt` inside `source` (0 for a prefix). The source ref
    /// still names the whole section, so a citation stays exact even when the
    /// excerpt is a window around the matching region rather than the head.
    pub excerpt_start: u64,
    /// The excerpt is only part of the section (the section is longer than the
    /// per-item read cap). `source` still names the whole section,
    /// `excerpt_start` says where the excerpt begins inside it, and
    /// `excerpt.len()` bytes were read.
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct ComputedValue {
    pub name: String,
    pub value: String,
    pub complete_population: bool,
    pub refs: Vec<SourceRef>,
    pub arithmetic_verified: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Verification {
    pub complete_population: bool,
    pub source_versions_valid: bool,
    pub arithmetic_reconciled: bool,
    pub conflicts: Vec<String>,
    pub abstained: bool,
    pub dropped_by_budget: usize,
}

#[derive(Clone, Debug)]
pub struct ContextPackage {
    pub task: Task,
    pub evidence: Vec<EvidenceItem>,
    pub computed: Vec<ComputedValue>,
    pub verification: Verification,
}

/// The archive's one-byte-per-character text form: byte 0xE9 is 'é', not a
/// UTF-8 replacement. Offsets stay character offsets, matching the consumer.
fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

/// Content stems of the query, for centring an excerpt inside a long section.
/// Function words are dropped: they match every line and would make the
/// densest window the one with the most filler rather than the most answer.
fn focus_stems(focus: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
        "did", "do", "does", "ever", "for", "from", "had", "has", "have", "how",
        "i", "if", "in", "into", "is", "it", "its", "me", "much", "many", "my",
        "of", "on", "or", "please", "say", "said", "she", "so", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "to", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "you", "your",
    ];
    let mut out: Vec<String> = crate::token::tokenize(focus)
        .into_iter()
        .filter(|t| !STOP.contains(&t.as_str()))
        .map(|t| crate::token::stem(&t))
        .filter(|t| t.chars().count() >= 2)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Which speaker a transcript turn heading names, if it names one.
///
/// The heading shape is the one the consumer's transcript writer emits
/// ("... > 04 User (2023/04/10 (Mon) 17:15)"), so this reads the last
/// heading segment only and stays None for ordinary document headings.
fn section_speaker(section: &str) -> Option<bool> {
    let last = section.rsplit(" > ").next().unwrap_or(section);
    let mut it = last.split_whitespace();
    let _ordinal = it.next();
    match it.next() {
        Some(w) if w.eq_ignore_ascii_case("user") => Some(true),
        Some(w) if w.eq_ignore_ascii_case("assistant") => Some(false),
        _ => None,
    }
}

/// The speaker a question is about: +1 when it is about the user's own
/// turns ("I", "my"), -1 when it addresses the assistant ("you", "your"),
/// 0 when it names neither.
///
/// In a conversation the person asking a first-person question is asking
/// about what they said; a second-person question is asking about what the
/// assistant said. Retrieval otherwise ranks both speakers by the same
/// bag of words, and the assistant's long, topic-echoing replies crowd the
/// user's short turns out of the working set.
fn person_of(query: &str) -> i8 {
    let mut first = false;
    let mut second = false;
    // raw words, not tokenize(): the one-letter pronoun "I" is a token the
    // archive tokenizer deliberately drops, and it is the whole signal here
    for word in query.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        match word.to_ascii_lowercase().as_str() {
            "i" | "me" | "my" | "mine" | "we" | "us" | "our" | "ours" => first = true,
            "you" | "your" | "yours" | "yourself" => second = true,
            _ => {}
        }
    }
    match (first, second) {
        (true, false) => 1,
        (false, true) => -1,
        _ => 0,
    }
}

/// Reorder hits so the turns of the speaker the question is about come
/// first, within a bounded oversampled window.
///
/// The score keeps its ranking weight (a preferred turn is promoted, never
/// invented), and the original order breaks ties, so a query with no
/// transcript turns or no person is returned unchanged.
fn prefer_speaker(hits: Vec<Hit>, person: i8, k: usize) -> Vec<Hit> {
    if person == 0 || hits.len() <= k {
        return hits.into_iter().take(k).collect();
    }
    // A stable partition, not a score multiplier: the turns of the speaker
    // the question is about are the population it asks about, and a mere
    // boost still lets long replies of the other speaker crowd them out.
    // Relevance order is kept inside each group.
    let (want, rest): (Vec<Hit>, Vec<Hit>) = hits.into_iter()
        .partition(|h| matches!(section_speaker(&h.source.section),
                                Some(is_user) if (person > 0) == is_user));
    want.into_iter().chain(rest).take(k).collect()
}

/// Absolute range of the excerpt to read for one hit.
///
/// A section shorter than the cap is read whole. A longer one is scanned for
/// lines carrying query stems, and the window is placed over the densest
/// stretch of them: a needle at 90% of a 5 MB section is unreachable from a
/// prefix, and that is the difference between "the archive has it" and "the
/// answer can cite it". Stems are weighted by how many scanned lines carry
/// them, so a ubiquitous word cannot outvote a rare one. When no stem matches,
/// or the scan budget is gone, the prefix is returned unchanged.
fn excerpt_range(arch: &Archive, src: &SourceRef, cap: u64, stems: &[String],
                 scan_left: &mut u64) -> Result<(u64, u64), crate::Error> {
    let section_len = src.end - src.start;
    if stems.is_empty() || cap >= section_len || *scan_left == 0 {
        return Ok((src.start, src.start + section_len.min(cap)));
    }
    let scan_end = src.end.min(
        src.start + SCAN_CAP_PER_SECTION.min(*scan_left));
    // (line start, indices of focus stems on that line)
    let mut lines: Vec<(u64, Vec<u16>)> = Vec::new();
    let lookup: crate::FastMap<&str, u16> = stems.iter().enumerate()
        .map(|(i, s)| (s.as_str(), i as u16)).collect();
    // First-byte filter: a word can only match a wanted stem that starts
    // with its first letter, so most words are skipped without lowercasing,
    // stemming or hashing.
    let mut first = [false; 256];
    for s in stems {
        if let Some(&b) = s.as_bytes().first() { first[b as usize] = true; }
    }
    // Two-byte prefix filter: stemming only touches a word's tail, so a word
    // whose first two letters match no stem cannot produce one. Empty means
    // "no filter" (some stem is shorter than two bytes).
    let mut prefixes: Vec<u16> = Vec::with_capacity(stems.len());
    for s in stems {
        let b = s.as_bytes();
        if b.len() < 2 { prefixes.clear(); break; }
        let p = ((b[0] as u16) << 8) | b[1] as u16;
        if !prefixes.contains(&p) { prefixes.push(p); }
    }
    let mut carry: Vec<u8> = Vec::new();
    let mut carry_at = src.start;
    // Reused across every line of the scan: record_line used to allocate
    // two Strings and a hits Vec per line, which dominated the profile.
    let mut low = String::with_capacity(32);
    let mut stem = String::with_capacity(8);
    let mut hits: Vec<u16> = Vec::with_capacity(8);
    let mut at = src.start;
    while at < scan_end && lines.len() < MAX_MATCH_LINES {
        let end = scan_end.min(at + SCAN_CHUNK);
        let chunk = arch.fetch(&SourceRef {
            doc_id: src.doc_id.clone(), version: src.version,
            start: at, end, section: String::new(),
        })?;
        let mut blob = std::mem::take(&mut carry);
        blob.extend_from_slice(&chunk);
        let mut pos = 0usize;
        while pos < blob.len() && lines.len() < MAX_MATCH_LINES {
            let nl = match blob[pos..].iter().position(|&b| b == b'\n') {
                Some(i) => pos + i + 1,
                None => {
                    // No newline in the whole chunk: a single huge line. Emit
                    // it instead of carrying it forward, so the carry can
                    // never grow to the section's size.
                    if blob.len() - pos >= SCAN_CHUNK as usize {
                        record_line(&blob[pos..], carry_at + pos as u64, &lookup, &first, &prefixes,
                                    &mut lines, &mut low, &mut stem, &mut hits);
                        pos = blob.len();
                    }
                    break;
                }
            };
            record_line(&blob[pos..nl], carry_at + pos as u64, &lookup, &first, &prefixes,
                        &mut lines, &mut low, &mut stem, &mut hits);
            pos = nl;
        }
        carry = blob[pos..].to_vec();
        carry_at += pos as u64;
        at = end;
    }
    if !carry.is_empty() && lines.len() < MAX_MATCH_LINES {
        record_line(&carry, carry_at, &lookup, &first, &prefixes, &mut lines,
                    &mut low, &mut stem, &mut hits);
    }
    *scan_left = scan_left.saturating_sub(at - src.start);
    if lines.is_empty() {
        return Ok((src.start, src.start + cap));
    }
    // Weight each stem by inverse line frequency across the scan.
    let n = stems.len();
    let mut df = vec![0u32; n];
    for (_, hits) in &lines { for &s in hits { df[s as usize] += 1; } }
    let weight: Vec<f64> = df.iter()
        .map(|&d| 1.0 / (1.0 + (d as f64).ln()))
        .collect();
    let mut weights: Vec<f64> = Vec::with_capacity(lines.len());
    for (_, hits) in &lines {
        weights.push(hits.iter().map(|&s| weight[s as usize]).sum());
    }
    // Sliding window: the optimal window starts at some matching line, so
    // trying every matching line as the start is exact.
    let mut best = (0usize, -1.0f64);
    let mut sum = 0.0f64;
    let mut j = 0usize;
    for i in 0..lines.len() {
        while j < lines.len() && lines[j].0 < lines[i].0 + cap {
            sum += weights[j];
            j += 1;
        }
        if sum > best.1 { best = (i, sum); }
        sum -= weights[i];
    }
    let start = lines[best.0].0;
    Ok((start, (start + cap).min(src.end)))
}

/// Append one line's focus-stem indices when it carries any.
///
/// The scan is the latency of a long-section excerpt, so the common all-ASCII
/// line avoids `tokenize`/`stem`'s per-word allocations: a byte scanner over
/// the same alphanumeric runs, one reused lowercase buffer and `stem_into`.
/// Non-ASCII lines keep the exact Unicode tokenizer path - archive text is
/// latin-1, and dropping an accented word would change which line matched.
fn record_line(line: &[u8], at: u64, lookup: &crate::FastMap<&str, u16>,
               first: &[bool; 256], prefixes: &[u16],
               out: &mut Vec<(u64, Vec<u16>)>, low: &mut String, stem: &mut String,
               hits: &mut Vec<u16>) {
    hits.clear();
    if line.iter().any(|b| !b.is_ascii()) {
        let text = String::from_utf8_lossy(line);
        for t in crate::token::tokenize(&text) {
            if let Some(&i) = lookup.get(crate::token::stem(&t).as_str()) {
                hits.push(i);
            }
        }
    } else {
        let mut i = 0usize;
        while i < line.len() {
            if line[i].is_ascii_alphanumeric() || line[i] == b'_' {
                let s = i;
                while i < line.len()
                    && (line[i].is_ascii_alphanumeric() || line[i] == b'_') { i += 1; }
                if i - s >= 2 {
                    if !first[line[s].to_ascii_lowercase() as usize] { continue; }
                    if !prefixes.is_empty() {
                        let p = ((line[s].to_ascii_lowercase() as u16) << 8)
                            | line[s + 1].to_ascii_lowercase() as u16;
                        if !prefixes.contains(&p) { continue; }
                    }
                    // Most words are already lowercase: stem the slice
                    // directly instead of rebuilding it char by char.
                    let raw = &line[s..i];
                    let lower: &str = if raw.iter().any(|b| b.is_ascii_uppercase()) {
                        low.clear();
                        for &c in raw { low.push(c.to_ascii_lowercase() as char); }
                        low
                    } else {
                        // SAFETY: the loop above admits only ASCII
                        // alphanumerics and '_' into the word.
                        unsafe { std::str::from_utf8_unchecked(raw) }
                    };
                    let st = crate::token::stem_into(lower, stem);
                    if let Some(&idx) = lookup.get(st) { hits.push(idx); }
                }
            } else {
                i += 1;
            }
        }
    }
    if hits.is_empty() { return; }
    hits.sort_unstable();
    hits.dedup();
    out.push((at, hits.clone()));
}

/// The hits a context package is assembled from: search, then the speaker
/// prior when the question names one.
///
/// Oversampling is what makes the prior effective: the k-th hit may be the
/// last of one speaker, and a working set of only the other speaker cannot
/// answer "what did I say". The window is bounded (4x k, at most 200) so a
/// large k never turns into an unbounded search.
pub fn context_hits(arch: &Archive, q: &Query, k: usize) -> Vec<Hit> {
    let person = person_of(&q.text);
    let want = if person == 0 { k } else { k.saturating_mul(4).min(200) };
    let pool = arch.search_query(q, want);
    let selected = prefer_speaker(pool.clone(), person, k);
    pair_exchanges(selected, &pool, k + k / 2)
}

/// The ordinal of a transcript turn heading ("... > 04 User (date)" -> 4).
fn section_ordinal(section: &str) -> Option<u32> {
    let last = section.rsplit(" > ").next().unwrap_or(section);
    last.split_whitespace().next()?.parse().ok()
}

/// Keep an assistant reply together with the user turn that prompted it.
///
/// A reply is long and echoes the question's words, so it outranks the short
/// turn it answers; the fact the person stated lives in that turn. When the
/// prompting turn was retrieved (it is in `pool`) but did not make the cut,
/// the pair is admitted together, bounded by `cap` and by the byte budget
/// downstream. Identity dedup keeps a turn that was selected on its own.
fn pair_exchanges(selected: Vec<Hit>, pool: &[Hit], cap: usize) -> Vec<Hit> {
    let mut seen: HashSet<(String, u64, u64)> = selected.iter()
        .map(|h| (h.source.doc_id.clone(), h.source.start, h.source.end))
        .collect();
    let mut out: Vec<Hit> = Vec::with_capacity(cap);
    for h in selected {
        let reply = section_speaker(&h.source.section) == Some(false);
        let ord = section_ordinal(&h.source.section);
        out.push(h.clone());
        if out.len() >= cap || !reply {
            continue;
        }
        let Some(ord) = ord else { continue };
        let prompt = pool.iter().find(|c| {
            c.source.doc_id == h.source.doc_id
                && section_speaker(&c.source.section) == Some(true)
                && section_ordinal(&c.source.section) == Some(ord.saturating_sub(1))
                && seen.insert((c.source.doc_id.clone(), c.source.start, c.source.end))
        });
        if let Some(p) = prompt {
            out.push(p.clone());
        }
        if out.len() >= cap { break; }
    }
    out
}

impl ContextPackage {
    /// Assemble a package for one query under a scope, the same way the
    /// `context` CLI and daemon op do: search, then build over the hits.
    pub fn from_query(arch: &Archive, intent: &str, query: &str, k: usize,
                      budget_bytes: usize, scope: &QueryScope) -> Result<Self, crate::Error> {
        let q = Query { text: query.to_string(), scope: scope.clone() };
        let hits = context_hits(arch, &q, k);
        if hits.is_empty() {
            return Ok(Self::abstain(intent, query));
        }
        Self::build_focused(arch, intent, query, &hits, budget_bytes,
                            budget_bytes.max(4096) as u64, Vec::new(), query)
    }

    pub fn build(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                 budget_bytes: usize, computed: Vec<ComputedValue>) -> Result<Self, crate::Error> {
        // Each item is read under the same cap as one whole document-context
        // budget (never unbounded): a 60 MB single-section document must not
        // become a 60 MB excerpt just because it is the first hit. The floor
        // keeps a useful prefix when the caller's budget is tiny.
        Self::build_capped(arch, intent, scope, hits, budget_bytes,
                          budget_bytes.max(4096) as u64, computed)
    }

    /// `build` with the query text kept, so an excerpt from a section longer
    /// than the cap is a window around the matching region instead of a
    /// prefix. Callers that only have refs (no query) keep `build`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_focused(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                         budget_bytes: usize, max_item_bytes: u64,
                         computed: Vec<ComputedValue>, focus: &str) -> Result<Self, crate::Error> {
        Self::assemble(arch, intent, scope, hits, budget_bytes, max_item_bytes,
                       computed, &focus_stems(focus))
    }

    /// `build` with an explicit per-item read cap: at most `max_item_bytes` of
    /// each section are fetched, and the item is marked `truncated` when the
    /// section continues past it.
    pub fn build_capped(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                        budget_bytes: usize, max_item_bytes: u64,
                        computed: Vec<ComputedValue>) -> Result<Self, crate::Error> {
        Self::assemble(arch, intent, scope, hits, budget_bytes, max_item_bytes,
                       computed, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                budget_bytes: usize, max_item_bytes: u64,
                computed: Vec<ComputedValue>, stems: &[String]) -> Result<Self, crate::Error> {
        let mut evidence: Vec<EvidenceItem> = Vec::new();
        let mut used = 0usize;
        let mut dropped = 0usize;
        // Fair share first; whatever the small hits leave unspent is then
        // handed back to the truncated ones in score order (below).
        // A fixed first-pass share, not budget/slots: a larger budget must
        // never admit FEWER hits than a smaller one (32 KiB once kept 9 hits
        // while 16 KiB kept 14, and a multi-hop source fell out at the larger
        // budget). The leftover is redistributed evenly afterwards.
        let share = (budget_bytes as u64).clamp(1, FAIR_SHARE);
        let item_cap = max_item_bytes.min(share).max(1);
        let mut scan_left = SCAN_CAP_PER_PACKAGE;
        // Identity dedup in a set: the same span can arrive from two channels,
        // and a linear `seen.contains` turns a k-hit package quadratic.
        let mut seen: HashSet<(String, u32, u64, u64)> = HashSet::new();
        for h in hits {
            let key = (h.source.doc_id.clone(), h.source.version, h.source.start, h.source.end);
            if !seen.insert(key) { continue; }
            let (read_start, read_end) =
                excerpt_range(arch, &h.source, item_cap, stems, &mut scan_left)?;
            let read_ref = SourceRef {
                doc_id: h.source.doc_id.clone(), version: h.source.version,
                start: read_start, end: read_end, section: h.source.section.clone(),
            };
            let truncated = read_start > h.source.start || read_end < h.source.end;
            let bytes = arch.fetch(&read_ref)?;
            // Budget with a floor: the first item is always admitted, so an
            // oversized only hit still yields a package whose drop is visible.
            if used + bytes.len() > budget_bytes && !evidence.is_empty() {
                dropped += 1;
                continue;
            }
            used += bytes.len();
            evidence.push(EvidenceItem {
                source: h.source.clone(),
                excerpt: latin1(&bytes),
                role: EvidenceRole::Evidence,
                score: h.score,
                excerpt_start: read_start - h.source.start,
                truncated,
            });
        }
        // Hand the unspent budget back to truncated items, evenly: the fixed
        // share protects the tail, and equal growth keeps the head from
        // swallowing the leftover (one 1 MB excerpt is worse evidence than
        // twenty balanced ones, measured as first-match answer bias).
        loop {
            if used >= budget_bytes { break; }
            let tails = evidence.iter().filter(|e| e.truncated).count();
            if tails == 0 { break; }
            let slice = (((budget_bytes - used) / tails) as u64).max(1);
            let mut grew = false;
            for ev in evidence.iter_mut() {
                if !ev.truncated || used >= budget_bytes { continue; }
                let read_end = ev.source.start + ev.excerpt_start
                    + ev.excerpt.len() as u64;
                let held = ev.excerpt.len() as u64;
                let extra = slice
                    .min(max_item_bytes.saturating_sub(held))
                    .min(ev.source.end.saturating_sub(read_end))
                    .min((budget_bytes - used) as u64);
                if extra == 0 { continue; }
                let more = arch.fetch(&SourceRef {
                    doc_id: ev.source.doc_id.clone(), version: ev.source.version,
                    start: read_end, end: read_end + extra,
                    section: ev.source.section.clone(),
                })?;
                used += more.len();
                ev.excerpt.push_str(&latin1(&more));
                ev.truncated = read_end + (more.len() as u64) < ev.source.end;
                grew = true;
            }
            if !grew { break; }
        }
        // Conflicts: same document + same section heading from different
        // versions. A query hit only ever carries the latest version, so
        // every stored version of an evidence document joins the
        // comparison, not only the ones in the package: an older version is
        // otherwise unobservable, and silently dropping it would turn
        // "latest" into "only". Collected per section and reported in sorted
        // order, so the package's conflict list does not depend on
        // retrieval order.
        let mut by_section: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
        for ev in &evidence {
            if !ev.source.section.is_empty() {
                by_section
                    .entry((ev.source.doc_id.clone(), ev.source.section.clone()))
                    .or_default()
                    .push(ev.source.version);
            }
        }
        let mut conflicts: Vec<String> = Vec::new();
        for ((doc_id, section), mut versions) in by_section {
            versions.sort_unstable();
            versions.dedup();
            let stored: Vec<u32> = arch.versions_of(&doc_id)
                .iter().map(|m| m.version).collect();
            let latest = stored.first().copied()
                .unwrap_or_else(|| versions.last().copied().unwrap_or(1));
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for &v in &stored {
                if v != latest { pairs.push((v.min(latest), v.max(latest))); }
            }
            for &v in &versions {
                if v != latest { pairs.push((v.min(latest), v.max(latest))); }
            }
            for i in 0..versions.len() {
                for j in i + 1..versions.len() {
                    pairs.push((versions[i], versions[j]));
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            for (a, b) in pairs {
                let s = format!("{}#{} versions {} vs {}", doc_id, section, a, b);
                if !conflicts.contains(&s) { conflicts.push(s); }
            }
        }
        // verification
        let mut versions_valid = true;
        for ev in &evidence {
            if arch.verify_ref(&ev.source).is_err() { versions_valid = false; }
        }
        let mut complete = !computed.is_empty();
        let mut arith = true;
        for c in &computed {
            if !c.complete_population { complete = false; }
            if !c.arithmetic_verified { arith = false; }
            for r in &c.refs {
                if arch.verify_ref(r).is_err() { versions_valid = false; }
            }
        }
        if computed.is_empty() { complete = false; arith = true; }
        Ok(ContextPackage {
            task: Task { intent: intent.into(), scope: scope.into() },
            evidence,
            computed,
            verification: Verification {
                complete_population: complete,
                source_versions_valid: versions_valid,
                arithmetic_reconciled: arith,
                conflicts,
                abstained: false,
                dropped_by_budget: dropped,
            },
        })
    }

    /// Add the older versions of evidence documents as extra evidence: the
    /// query-visible half of version discovery. The retrieval index holds the
    /// latest version only, so without this a query can never read what the
    /// previous version said. Each older version is read with the same
    /// focused window as a hit, capped by `max_item_bytes`, and keeps its own
    /// version in the provenance - nothing is overwritten. A version whose
    /// bytes do not fit is still named in `verification.conflicts`.
    pub fn add_older_versions(&mut self, arch: &Archive, focus: &str,
                              max_item_bytes: u64) -> Result<(), crate::Error> {
        let stems = focus_stems(focus);
        let mut seen: HashSet<(String, u32)> = self.evidence.iter()
            .map(|e| (e.source.doc_id.clone(), e.source.version)).collect();
        let mut scan_left = SCAN_CAP_PER_PACKAGE;
        let mut docs: Vec<String> = self.evidence.iter()
            .map(|e| e.source.doc_id.clone()).collect();
        docs.sort();
        docs.dedup();
        for doc in docs {
            let latest = self.evidence.iter()
                .filter(|e| e.source.doc_id == doc)
                .map(|e| e.source.version).max().unwrap_or(0);
            for meta in arch.versions_of(&doc) {
                if meta.version >= latest || !seen.insert((doc.clone(), meta.version)) {
                    continue;
                }
                let src = SourceRef { doc_id: doc.clone(), version: meta.version,
                    start: 0, end: meta.len, section: String::new() };
                let (start, end) =
                    excerpt_range(arch, &src, max_item_bytes, &stems, &mut scan_left)?;
                let read = SourceRef { start, end, ..src.clone() };
                let bytes = arch.fetch(&read)?;
                if bytes.is_empty() { continue; }
                self.evidence.push(EvidenceItem {
                    source: src,
                    excerpt: latin1(&bytes),
                    role: EvidenceRole::Evidence,
                    score: 0.0,
                    excerpt_start: start,
                    truncated: start > 0 || end < meta.len,
                });
            }
        }
        Ok(())
    }

    pub fn abstain(intent: &str, scope: &str) -> Self {
        ContextPackage {
            task: Task { intent: intent.into(), scope: scope.into() },
            evidence: Vec::new(),
            computed: Vec::new(),
            verification: Verification {
                complete_population: false,
                source_versions_valid: true,
                arithmetic_reconciled: true,
                conflicts: Vec::new(),
                abstained: true,
                dropped_by_budget: 0,
            },
        }
    }

    pub fn to_json(&self) -> String {
        let mut o = String::new();
        o.push_str("{\"task\":{\"intent\":");
        o.push_str(&crate::json_str(&self.task.intent));
        o.push_str(",\"scope\":");
        o.push_str(&crate::json_str(&self.task.scope));
        o.push_str("},\"evidence\":[");
        for (i, ev) in self.evidence.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!(
                "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"role\":{},\"score\":{:.6},\"excerpt_start\":{},\"excerpt\":{},\"truncated\":{}}}",
                crate::json_str(&ev.source.doc_id), ev.source.version, ev.source.start, ev.source.end,
                crate::json_str(&ev.source.section),
                crate::json_str(match ev.role { EvidenceRole::Input => "input", EvidenceRole::Output => "output", EvidenceRole::Evidence => "evidence" }),
                ev.score, ev.excerpt_start, crate::json_str(&ev.excerpt), ev.truncated));
        }
        o.push_str("],\"computed\":[");
        for (i, c) in self.computed.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!(
                "{{\"name\":{},\"value\":{},\"complete_population\":{},\"arithmetic_verified\":{},\"refs\":[",
                crate::json_str(&c.name), crate::json_str(&c.value),
                c.complete_population, c.arithmetic_verified));
            for (j, r) in c.refs.iter().enumerate() {
                if j > 0 { o.push(','); }
                o.push_str(&format!("{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{}}}",
                    crate::json_str(&r.doc_id), r.version, r.start, r.end, crate::json_str(&r.section)));
            }
            o.push_str("]}");
        }
        o.push_str(&format!(
            "],\"verification\":{{\"complete_population\":{},\"source_versions_valid\":{},\"arithmetic_reconciled\":{},\"abstained\":{},\"dropped_by_budget\":{},\"conflicts\":[{}]}}}}",
            self.verification.complete_population, self.verification.source_versions_valid,
            self.verification.arithmetic_reconciled, self.verification.abstained,
            self.verification.dropped_by_budget,
            self.verification.conflicts.iter().map(|c| crate::json_str(c)).collect::<Vec<_>>().join(",")));
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Archive as A;
    use std::path::PathBuf;
    fn setup() -> (A, PathBuf) {
        let base = std::env::temp_dir().join(format!("rebar-ctx-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("d.md"), "# A\nfirst evidence span text\n# B\nsecond evidence span text padding padding padding\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        (arch, base)
    }
    #[test]
    fn budget_dedup_and_json() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        assert!(!hits.is_empty());
        let dup = hits.clone();
        let mut all = hits.clone(); all.extend(dup.clone());
        let pkg = ContextPackage::build(&arch, "compare", "scope1", &all, 40, vec![]).unwrap();
        // deduped and at least first kept; extras dropped or deduped
        assert!(!pkg.evidence.is_empty());
        assert!(pkg.verification.source_versions_valid);
        let json = pkg.to_json();
        assert!(json.contains("\"intent\":\"compare\""));
        assert!(json.contains("\"evidence\""));
        assert!(json.contains("\"verification\""));
    }
    #[test]
    fn speaker_prior_prefers_the_turns_the_question_is_about() {
        // first-person question: the user's turns come first, order kept
        let hit = |section: &str, score: f64| Hit {
            source: SourceRef { doc_id: "d".into(), version: 1, start: 0, end: 1,
                                section: section.into() },
            score, channels: Vec::new() };
        let hits = vec![
            hit("S - 2023/04/10 > 00 Assistant (2023/04/10)", 0.9),
            hit("S - 2023/04/10 > 01 User (2023/04/10)", 0.8),
            hit("S - 2023/04/10 > 02 Assistant (2023/04/10)", 0.7),
            hit("S - 2023/04/10 > 03 User (2023/04/10)", 0.6),
        ];
        let out = prefer_speaker(hits.clone(), 1, 2);
        assert_eq!(out[0].source.section, hits[1].source.section);
        assert_eq!(out[1].source.section, hits[3].source.section);
        // second-person question flips the preference
        let out = prefer_speaker(hits.clone(), -1, 2);
        assert_eq!(out[0].source.section, hits[0].source.section);
        assert_eq!(out[1].source.section, hits[2].source.section);
        // no person: unchanged order
        let out = prefer_speaker(hits.clone(), 0, 2);
        assert_eq!(out[0].source.section, hits[0].source.section);
        assert_eq!(out[1].source.section, hits[1].source.section);
        // ordinary document headings name no speaker and are never demoted
        assert_eq!(section_speaker("# A > Budget"), None);
        assert_eq!(person_of("How many items did I return?"), 1);
        assert_eq!(person_of("What did you recommend?"), -1);
        assert_eq!(person_of("How many items were returned?"), 0);
    }
    #[test]
    fn exchange_pairing_keeps_the_prompt_with_its_reply() {
        let hit = |section: &str, score: f64| {
            let start = section.len() as u64 * 100;
            Hit { source: SourceRef { doc_id: "d".into(), version: 1, start,
                                      end: start + 50, section: section.into() },
                  score, channels: Vec::new() }
        };
        let pool = vec![
            hit("S > 02 User (d1)", 0.4),
            hit("S > 03 Assistant (d1)", 0.9),
            hit("S > 04 User (d1)", 0.3),
            hit("T > 07 Assistant (d2)", 0.8),
        ];
        // the reply is selected, its prompting turn is not: both come out,
        // the prompt right after the reply
        let out = pair_exchanges(vec![pool[1].clone()], &pool, 4);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].source.section, "S > 03 Assistant (d1)");
        assert_eq!(out[1].source.section, "S > 02 User (d1)");
        // a prompt already selected is not admitted twice
        let out = pair_exchanges(vec![pool[0].clone(), pool[1].clone()], &pool, 4);
        assert_eq!(out.len(), 2);
        // a reply with no retrieved prompt stays alone, and the cap holds
        let out = pair_exchanges(vec![pool[3].clone()], &pool, 4);
        assert_eq!(out.len(), 1);
        let out = pair_exchanges(vec![pool[1].clone()], &pool, 1);
        assert_eq!(out.len(), 1);
        // ordinary document headings are not transcript turns: nothing pairs
        let plain = vec![hit("# Notes > Budget", 1.0)];
        assert_eq!(pair_exchanges(plain.clone(), &plain, 4).len(), 1);
    }
    #[test]
    fn first_person_query_keeps_user_turns_in_the_package() {
        let base = std::env::temp_dir().join(format!("rebar-ctx-role-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let mut text = String::from("# Session s1 - 2023/04/10\n\n");
        text.push_str("## 00 User (2023/04/10)\nI returned the boots to Zara and picked up the navy blazer.\n\n");
        for i in 0..12 {
            text.push_str(&format!("## {:02} Assistant (2023/04/10)\nHere is general advice number {} about returns, exchanges, stores and picking up items.\n\n", i + 1, i));
        }
        std::fs::write(src.join("t.md"), text).unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&src.join("t.md"), None).unwrap();
        let q = Query { text: "How many items did I return or pick up?".into(),
                        scope: QueryScope::default() };
        let hits = context_hits(&arch, &q, 8);
        assert!(hits.iter().any(|h| h.source.section.contains("User")),
                "user turn is not in {:?}", hits.iter().map(|h| &h.source.section).collect::<Vec<_>>());
        let pkg = ContextPackage::build_focused(&arch, "answer", "q", &hits,
                                                32768, 32768, Vec::new(), &q.text).unwrap();
        assert!(pkg.evidence.iter().any(|e| e.excerpt.contains("navy blazer")),
                "the user's own turn is not in the package");
    }
    #[test]
    fn unverified_computed_not_promoted() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let comp = vec![ComputedValue { name: "total".into(), value: "999".into(),
            complete_population: false, refs: vec![hits[0].source.clone()], arithmetic_verified: false }];
        let pkg = ContextPackage::build(&arch, "sum", "", &hits, 100000, comp).unwrap();
        assert!(!pkg.verification.complete_population);
        assert!(!pkg.verification.arithmetic_reconciled);
        // computed stays in its own field, not in evidence
        assert_eq!(pkg.computed[0].value, "999");
        assert!(pkg.evidence.iter().all(|e| e.excerpt.contains("evidence")));
    }
    #[test]
    fn abstain_package() {
        let pkg = ContextPackage::abstain("q", "s");
        assert!(pkg.verification.abstained);
        assert!(pkg.evidence.is_empty());
    }

    /// The hand-rolled emitter must stay balanced JSON: the package is
    /// consumed by the Python adapter and the CLI, and an extra closing
    /// brace is invisible to `contains` assertions but fatal to a parser.
    #[test]
    fn to_json_is_balanced() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let comp = vec![ComputedValue { name: "n".into(), value: "1".into(),
            complete_population: true, refs: vec![hits[0].source.clone()],
            arithmetic_verified: true }];
        for pkg in [ContextPackage::abstain("q", "s"),
                    ContextPackage::build(&arch, "q", "s", &hits, 100000, comp).unwrap()] {
            let json = pkg.to_json();
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escape = false;
            for c in json.chars() {
                if in_str {
                    if escape { escape = false; }
                    else if c == '\\' { escape = true; }
                    else if c == '"' { in_str = false; }
                    continue;
                }
                match c {
                    '"' => in_str = true,
                    '{' | '[' => depth += 1,
                    '}' | ']' => depth -= 1,
                    _ => {}
                }
                assert!(depth >= 0, "unbalanced at {c}: {json}");
            }
            assert_eq!(depth, 0, "unbalanced package: {json}");
            assert!(!in_str);
        }
    }

    fn versioned_setup() -> (A, PathBuf, SourceRef, SourceRef) {
        let base = std::env::temp_dir().join(format!("rebar-ctxv-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("ledger.md");
        std::fs::write(&path, "# Finance > Q3\nsales 30\n# Other\nunrelated\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&path, None).unwrap();
        let v1 = arch.sections().into_iter().find(|s| s.section.contains("Q3")).unwrap();
        std::fs::write(&path, "# Finance > Q3\nsales 30 and 12\n# Other\nunrelated\n").unwrap();
        arch.ingest(&path, None).unwrap();
        let v2 = arch.sections().into_iter().find(|s| s.section.contains("Q3")).unwrap();
        assert_eq!(v1.doc_id, v2.doc_id);
        assert_eq!(v1.section, v2.section);
        assert_ne!(v1.version, v2.version);
        (arch, base, v1, v2)
    }

    fn hit(src: &SourceRef, score: f64) -> Hit {
        Hit { source: src.clone(), score, channels: vec!["bm25".into()] }
    }

    #[test]
    fn versions_of_lists_older_versions_newest_first() {
        let (arch, _b, v1, v2) = versioned_setup();
        let vs = arch.versions_of(&v1.doc_id);
        assert_eq!(vs.len(), 2, "{vs:?}");
        assert_eq!(vs[0].version, v2.version);
        assert_eq!(vs[1].version, v1.version);
        assert!(arch.versions_of("no-such-doc").is_empty());
    }

    #[test]
    fn query_hit_reports_an_older_version_without_explicit_refs() {
        let (arch, _b, v1, v2) = versioned_setup();
        let hits = vec![hit(&v2, 0.9)];
        let pkg = ContextPackage::build(&arch, "q", "s", &hits, 100000, vec![]).unwrap();
        // the query can only see the latest version, but the package says the
        // older one is on record instead of presenting latest as the only one
        assert_eq!(pkg.evidence.len(), 1);
        assert_eq!(pkg.evidence[0].source.version, v2.version);
        assert_eq!(pkg.verification.conflicts.len(), 1, "{:?}", pkg.verification.conflicts);
        assert!(pkg.verification.conflicts[0].contains(
            &format!("versions {} vs {}", v1.version, v2.version)),
            "{}", pkg.verification.conflicts[0]);
    }

    #[test]
    fn older_versions_can_be_added_as_evidence() {
        let (arch, _b, v1, v2) = versioned_setup();
        let hits = vec![hit(&v2, 0.9)];
        let mut pkg = ContextPackage::build(&arch, "q", "s", &hits, 100000, vec![]).unwrap();
        pkg.add_older_versions(&arch, "sales", 4096).unwrap();
        assert!(pkg.evidence.len() >= 2, "{:?}", pkg.evidence
            .iter().map(|e| (e.source.version, e.excerpt.len())).collect::<Vec<_>>());
        let old = pkg.evidence.iter().find(|e| e.source.version == v1.version)
            .expect("older version in the package");
        assert!(!old.excerpt.is_empty());
        assert!(old.excerpt.contains("sales 30"), "{:?}", old.excerpt);
        // provenance stays per version: nothing was overwritten by the latest
        assert!(pkg.evidence.iter().any(|e| e.source.version == v2.version));
        assert!(pkg.verification.conflicts.len() == 1);
    }

    #[test]
    fn multi_version_conflict_is_reported_not_resolved() {
        let (arch, _b, v1, v2) = versioned_setup();
        let hits = vec![hit(&v1, 0.9), hit(&v2, 0.8)];
        let pkg = ContextPackage::build(&arch, "diff", "scope", &hits, 100000, vec![]).unwrap();
        assert_eq!(pkg.evidence.len(), 2);
        assert!(pkg.verification.source_versions_valid);
        assert_eq!(pkg.verification.conflicts.len(), 1);
        assert!(pkg.verification.conflicts[0].contains("versions 1 vs 2"),
                "{}", pkg.verification.conflicts[0]);
        // both versions stay in the package: nothing silently picks the newer one
        let vers: Vec<u32> = pkg.evidence.iter().map(|e| e.source.version).collect();
        assert!(vers.contains(&v1.version) && vers.contains(&v2.version));
    }

    #[test]
    fn distinct_documents_do_not_conflict() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let pkg = ContextPackage::build(&arch, "compare", "scope", &hits, 100000, vec![]).unwrap();
        assert!(pkg.verification.conflicts.is_empty());
        assert!(pkg.verification.source_versions_valid);
    }

    #[test]
    fn budget_drop_is_counted_and_floor_keeps_one() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        assert!(hits.len() >= 2);
        let pkg = ContextPackage::build(&arch, "q", "s", &hits, 1, vec![]).unwrap();
        assert_eq!(pkg.evidence.len(), 1);        // the floor admits one
        assert!(pkg.verification.dropped_by_budget >= 1);
    }

    #[test]
    fn per_item_cap_bounds_the_read_and_marks_truncation() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let pkg = ContextPackage::build_capped(
            &arch, "q", "s", &hits, 100000, 8, vec![]).unwrap();
        assert_eq!(pkg.evidence[0].excerpt.len(), 8);   // latin-1: chars == bytes
        assert!(pkg.evidence[0].truncated);
        // provenance still names the whole section, not the prefix
        assert_eq!(pkg.evidence[0].source.end, hits[0].source.end);
        assert!(pkg.verification.source_versions_valid);
        // a section shorter than the cap is not marked truncated
        let pkg2 = ContextPackage::build(&arch, "q", "s", &hits, 1 << 20, vec![]).unwrap();
        assert!(pkg2.evidence.iter().all(|e| !e.truncated));
    }

    fn scratch(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "rebar-ctx-{}-{}-{}", name, std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().subsec_nanos()));
        std::fs::create_dir_all(base.join("src")).unwrap();
        base
    }

    /// A long single-section document: no headings, so the whole file is one
    /// section and the only way to reach its tail is a window.
    #[test]
    fn long_section_window_reaches_the_tail() {
        let base = scratch("tail");
        let src = base.join("src");
        let mut body = String::new();
        for i in 0..3000 {
            body.push_str(&format!("log line {} records ordinary maintenance about the site\n", i));
        }
        body.push_str("the launch token is ORBITAL-77\n");
        std::fs::write(src.join("big.md"), &body).unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&src.join("big.md"), None).unwrap();
        let hits = arch.search("ORBITAL-77 launch token", 5);
        assert!(!hits.is_empty());
        assert!(hits[0].source.end > 16 * 1024, "section is not long");
        let pkg = ContextPackage::build_focused(
            &arch, "q", "s", &hits, 16 * 1024, 16 * 1024, vec![],
            "ORBITAL-77 launch token").unwrap();
        let ev = pkg.evidence.iter().find(|e| e.excerpt.contains("ORBITAL-77"))
            .expect("tail is inside some excerpt");
        assert!(ev.truncated);
        assert!(ev.excerpt_start > 0, "window must not be the prefix");
        assert!(ev.excerpt_start + ev.excerpt.len() as u64 <= ev.source.end);
        // the ref still names the whole section, not the window
        assert_eq!(ev.source.end, hits[0].source.end);
    }

    /// With more hits than budget slots, the fair share admits many instead of
    /// letting the first section consume the whole budget.
    #[test]
    fn fair_share_admits_more_than_the_first_hit() {
        let base = scratch("fair");
        let src = base.join("src");
        for i in 0..8 {
            let mut body = format!("# Topic {}\n", i);
            for j in 0..120 {
                body.push_str(&format!(
                    "shared paragraph {} of topic {} with ordinary filler words\n", j, i));
            }
            std::fs::write(src.join(format!("t{}.md", i)), &body).unwrap();
        }
        let mut arch = A::create(&base.join("arch")).unwrap();
        for i in 0..8 {
            arch.ingest(&src.join(format!("t{}.md", i)), None).unwrap();
        }
        let hits = arch.search("shared", 20);
        assert!(hits.len() >= 8);
        let pkg = ContextPackage::build(
            &arch, "q", "s", &hits, 16 * 1024, vec![]).unwrap();
        assert!(pkg.evidence.len() >= 6,
                "only {} hits admitted", pkg.evidence.len());
        assert!(pkg.verification.dropped_by_budget + pkg.evidence.len() >= 8);
    }

    #[test]
    fn excerpt_preserves_latin1_bytes() {
        let base = std::env::temp_dir().join(format!("rebar-ctxl-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("accent.md");
        // archive text is latin-1: 0xE9 is 'é'
        std::fs::write(&path, b"# Cafe\ncaf\xe9 note\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&path, None).unwrap();
        let hits = arch.search("cafe", 3);
        let pkg = ContextPackage::build(&arch, "q", "s", &hits, 100000, vec![]).unwrap();
        assert!(pkg.evidence[0].excerpt.contains('é'),
                "{:?}", pkg.evidence[0].excerpt);
        assert!(!pkg.evidence[0].excerpt.contains('\u{fffd}'));
    }
}
