//! Reasoning-context scoring kernel (core_py/reason_context.py `select`).
//!
//! `select` tokenizes and stems every candidate, builds an idf over the
//! question's tokens and scores each item by lexical coverage, phrase and key
//! hit. That loop is O(items x query tokens) of Python string work - measured
//! at 40 ms for 600 items - and it is the hot path of the reasoning lane.
//!
//! This module is the same arithmetic over the same data, compiled: the
//! Python side keeps freshness resolution, the relevance gate, recency/prior
//! terms and budget packing, and asks here only for the part that scales with
//! the candidate count. `REBAR_FASTPATH=0` (or a missing library) keeps the
//! pure-Python loop, and `tool_system/reason_context_rs_test.py` requires the
//! two to agree.
//!
//! The lexicon (concept groups, stop words, ask words) is passed as one blob
//! rather than duplicated here: it is data owned by the Python module, and a
//! second copy in Rust would be a second thing to keep in sync. Blob layout:
//!
//!     concepts (groups separated by '\0', words by spaces)
//!     '\x01' stop words (spaces)
//!     '\x01' ask words (spaces)
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[A-Za-z0-9](?:[A-Za-z0-9_'-]*[A-Za-z0-9])?").unwrap()
    })
}

/// The stem rule of reason_context._stem, byte for byte.
fn stem(word: &str) -> String {
    let mut w = word.to_lowercase();
    if w.len() > 2 && w.ends_with("'s") {
        w.truncate(w.len() - 2);
    }
    if w.len() > 4 && w.ends_with("ies") {
        w.truncate(w.len() - 3);
        w.push('y');
        return w;
    }
    if w.len() > 5
        && (w.ends_with("ches") || w.ends_with("shes")
            || w.ends_with("sses") || w.ends_with("xes"))
    {
        w.truncate(w.len() - 2);
        return w;
    }
    if w.len() > 3 && w.ends_with('s')
        && !(w.ends_with("ss") || w.ends_with("us") || w.ends_with("is"))
    {
        w.truncate(w.len() - 1);
    }
    w
}

fn tokens(text: &str) -> Vec<String> {
    token_re().find_iter(text).map(|m| stem(m.as_str())).collect()
}

struct Lexicon {
    groups: Vec<HashSet<String>>,
    index: HashMap<String, Vec<usize>>,
    stop: HashSet<String>,
    ask: HashSet<String>,
}

fn parse_lexicon(blob: &str) -> Lexicon {
    let mut section = blob.split('\u{1}');
    let concepts = section.next().unwrap_or("");
    let stop = section.next().unwrap_or("");
    let ask = section.next().unwrap_or("");
    let mut groups = Vec::new();
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for group in concepts.split('\0') {
        let words: HashSet<String> =
            group.split_whitespace().map(stem).collect();
        if words.is_empty() {
            continue;
        }
        let gid = groups.len();
        for word in &words {
            index.entry(word.clone()).or_default().push(gid);
        }
        groups.push(words);
    }
    Lexicon {
        groups,
        index,
        // Not stemmed: the Python compares stemmed tokens against these
        // words as written, and stemming them here would filter more.
        stop: stop.split_whitespace().map(str::to_string).collect(),
        ask: ask.split_whitespace().map(str::to_string).collect(),
    }
}

/// reason_context._hit: exact stem, concept group, or a long shared prefix.
fn hit(token: &str, vocab: &HashSet<String>, lex: &Lexicon) -> bool {
    if vocab.contains(token) {
        return true;
    }
    if let Some(groups) = lex.index.get(token) {
        for &gid in groups {
            if !lex.groups[gid].is_disjoint(vocab) {
                return true;
            }
        }
    }
    if token.len() < 4 {
        return false;
    }
    vocab.iter().any(|v| {
        v.len() >= 4 && (v.starts_with(token) || token.starts_with(v.as_str()))
    })
}

fn norm(text: &str) -> String {
    text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn u32s<'a>(ptr: *const u32, len: usize) -> &'a [u32] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

/// Score `n` candidate items against one question.
///
/// Inputs: the question, the lexicon blob, `n+1` offsets into a concatenated
/// UTF-8 text buffer and the same for keys (`off[i]..off[i+1]`, an empty span
/// for no key). Outputs, one entry per item: the base score
/// (`coverage + phrase + key_hit`, before recency/prior/stale terms) and a
/// relevance flag. Returns 0 on success, non-zero on malformed input.
#[no_mangle]
pub unsafe extern "C" fn rb_reason_score(
    query: *const u8,
    query_len: usize,
    lexicon: *const u8,
    lexicon_len: usize,
    texts: *const u8,
    text_off: *const u32,
    text_len: usize,
    keys: *const u8,
    key_off: *const u32,
    key_len: usize,
    n: usize,
    out_score: *mut f64,
    out_relevant: *mut u8,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if out_score.is_null() || out_relevant.is_null() {
        return 1;
    }
    let query = match std::str::from_utf8(bytes(query, query_len)) {
        Ok(v) => v,
        Err(_) => return 1,
    };
    let lexicon = match std::str::from_utf8(bytes(lexicon, lexicon_len)) {
        Ok(v) => v,
        Err(_) => return 1,
    };
    let texts = bytes(texts, text_len);
    let keys = bytes(keys, key_len);
    let text_off = u32s(text_off, n + 1);
    let key_off = u32s(key_off, n + 1);
    if text_off.len() != n + 1 || key_off.len() != n + 1 {
        return 1;
    }
    let lex = parse_lexicon(lexicon);

    let mut query_tokens: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for token in tokens(query) {
        if lex.stop.contains(&token) || lex.ask.contains(&token) {
            continue;
        }
        if seen.insert(token.clone()) {
            query_tokens.push(token);
        }
    }
    let qset: HashSet<String> = query_tokens.iter().cloned().collect();
    let query_norm = norm(query);

    let mut vocabularies: Vec<HashSet<String>> = Vec::with_capacity(n);
    for i in 0..n {
        let (lo, hi) = (text_off[i] as usize, text_off[i + 1] as usize);
        let (klo, khi) = (key_off[i] as usize, key_off[i + 1] as usize);
        if hi < lo || hi > texts.len() || khi < klo || khi > keys.len() {
            return 1;
        }
        let text = match std::str::from_utf8(&texts[lo..hi]) {
            Ok(v) => v,
            Err(_) => return 1,
        };
        let key = match std::str::from_utf8(&keys[klo..khi]) {
            Ok(v) => v,
            Err(_) => return 1,
        };
        let mut vocab: HashSet<String> = tokens(text).into_iter().collect();
        vocab.extend(tokens(key));
        vocabularies.push(vocab);
    }

    // idf over the question's own tokens, exactly as the Python does: the
    // document frequency is the number of items whose token set holds it.
    let total = n.max(1) as f64;
    let mut idf: HashMap<&str, f64> = HashMap::new();
    for token in &query_tokens {
        let df = vocabularies.iter().filter(|v| v.contains(token)).count();
        let value = ((total + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
        idf.insert(token.as_str(), value);
    }
    let query_idf: f64 = query_tokens.iter().map(|t| idf[t.as_str()]).sum();
    let query_idf = if query_idf == 0.0 { 1.0 } else { query_idf };

    for (i, vocab) in vocabularies.iter().enumerate() {
        let overlap: f64 = query_tokens
            .iter()
            .filter(|t| hit(t, vocab, &lex))
            .map(|t| idf[t.as_str()])
            .sum();
        let coverage = overlap / query_idf;
        let (lo, hi) = (text_off[i] as usize, text_off[i + 1] as usize);
        let text = std::str::from_utf8(&texts[lo..hi]).unwrap_or("");
        let phrase = if !query_norm.is_empty()
            && query_norm.chars().count() > 3
            && norm(text).contains(&query_norm)
        {
            0.4
        } else {
            0.0
        };
        let key_hit = if key_off[i] < key_off[i + 1] {
            let key_text =
                std::str::from_utf8(&keys[key_off[i] as usize..key_off[i + 1] as usize])
                    .unwrap_or("");
            let key_words: HashSet<String> = tokens(key_text).into_iter().collect();
            if query_tokens.iter().any(|t| hit(t, &key_words, &lex)) {
                0.3
            } else {
                0.0
            }
        } else {
            0.0
        };
        let relevant = qset.is_empty() || overlap > 0.0 || phrase > 0.0 || key_hit > 0.0;
        *out_score.add(i) = coverage + phrase + key_hit;
        *out_relevant.add(i) = u8::from(relevant);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_match_the_python_rule() {
        assert_eq!(stem("companies"), "company");
        assert_eq!(stem("matches"), "match");
        assert_eq!(stem("status"), "status");
        assert_eq!(stem("solar's"), "solar");
        assert_eq!(stem("glass"), "glass");
        assert_eq!(stem("wifi"), "wifi");
    }

    #[test]
    fn tokens_drop_punctuation_and_keep_inner_marks() {
        assert_eq!(tokens("Solar's provider, e-mail: a1!"),
                   vec!["solar", "provider", "e-mail", "a1"]);
    }

    #[test]
    fn concept_widening_reaches_a_paraphrase() {
        let lex = parse_lexicon(
            "wifi internet network\u{1}the a\u{1}what is");
        let vocab: HashSet<String> =
            ["internet".to_string()].into_iter().collect();
        assert!(hit("wifi", &vocab, &lex));
        assert!(!hit("wifi", &HashSet::new(), &lex));
    }
}
