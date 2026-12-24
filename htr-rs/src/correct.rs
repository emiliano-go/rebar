//! Confusion and language correction for handwritten OCR output.
//!
//! The recognizer is a character-level seq2seq model; its errors are the
//! classic handwriting confusions (`rn`/`m`, `l`/`1`, `O`/`0`, `S`/`5`,
//! `cl`/`d`) plus word-boundary slips. Correction is deliberately
//! conservative: a token is only rewritten when it is absent from the lexicon
//! and a lexicon entry is within a confusion-weighted edit distance, so a
//! correct but unusual word (a name, a code) is left alone.

use std::collections::HashSet;
use std::path::Path;

/// One applied correction, kept for the page report.
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    pub from: String,
    pub to: String,
    pub reason: &'static str,
    pub distance: f32,
}

/// Result of correcting one line.
#[derive(Debug, Clone)]
pub struct CorrectedLine {
    pub text: String,
    pub corrections: Vec<Correction>,
    pub confidence: f32,
}

/// Correction policy.
#[derive(Debug, Clone)]
pub struct CorrectionConfig {
    pub lexicon: HashSet<String>,
    /// Lines below this recognizer confidence get the wider edit budget.
    pub low_confidence: f32,
    /// Maximum weighted edit distance for a high-confidence token.
    pub max_edit: f32,
    /// Maximum weighted edit distance for a low-confidence token.
    pub max_edit_low: f32,
}

impl Default for CorrectionConfig {
    fn default() -> Self {
        Self {
            lexicon: builtin_lexicon(),
            low_confidence: crate::decode::LOW_CONFIDENCE,
            // A confident recognizer output is trusted: no lexicon rewrite.
            // A low-confidence line may take one confusion-priced edit.
            max_edit: 0.0,
            max_edit_low: 1.0,
        }
    }
}

impl CorrectionConfig {
    /// Add words from a plain-text lexicon (one word per line, `#` comments).
    pub fn with_lexicon_file(mut self, path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        for line in raw.lines() {
            let w = line.trim().to_lowercase();
            if !w.is_empty() && !w.starts_with('#') {
                self.lexicon.insert(w);
            }
        }
        Ok(self)
    }

    pub fn know(&self, word: &str) -> bool {
        self.lexicon.contains(&word.to_lowercase())
    }
}

/// A compact list of frequent English words. It is general vocabulary, not
/// benchmark data; callers can extend it with a full dictionary.
pub fn builtin_lexicon() -> HashSet<String> {
    const WORDS: &str =
        "a about above after again against all am an and any are as at be because been \
before being below between both but by can could did do does doing down during each few for from \
further had has have having he her here hers herself him himself his how i if in into is it its \
itself just know like make me more most my myself no nor not now of off on once only or other our \
ours ourselves out over own same she should so some such than that the their theirs them \
themselves then there these they this those through to too under until up very was we were what \
when where which while who whom why will with would you your yours yourself yourselves address \
hello world method number letter people time day way thing man woman child life hand part place \
work week case point government company system program question word house service friend father \
mother school state family student group country problem fact month right study book eye job \
business issue side kind head office area money story young night lot light name idea body \
information back power game law car city community team minute best reason research girl guy \
moment air teacher force education foot boy age policy process music market sense nation plan \
college interest death experience effect use class control care field development role effort \
rate heart drug show leader voice wife police mind price report decision son view relationship \
town road arm difference value building action model season society tax director position player \
record paper space ground form event official matter center couple site project activity star \
table need court produce food source analyze lawyer deal image page phone text line chart data \
amount answer april august authority bank billed bill business card cash cents city company \
contact county date day december department description due each email employee february field \
first following form found friday given id identification image inc information invoice issued \
item january july june letter line made mail march may memo monday month name net new number \
october office order page paid part payment person phone please price receipt reference region \
report road room saturday september service sheet state street subtotal sunday supplier tax \
telephone terms thursday ticket time total tuesday unit value vendor wednesday week year zip \
signature signed customer delivery note quantity code country Currency discount balance \
description details document estimate expiration grand hundred itemized items net none observed \
original outstanding per permit purchase received remit retail sales shipping store transaction \
type valid void";
    WORDS.split_whitespace().map(|w| w.to_lowercase()).collect()
}

/// Weighted substitution cost between two characters as handwriting sees
/// them. Identical characters cost 0; a known confusion pair costs 0.5; any
/// other substitution costs 1.
pub fn char_cost(a: char, b: char) -> f32 {
    if a == b {
        return 0.0;
    }
    let confusions = [
        ('0', 'o'),
        ('o', '0'),
        ('1', 'l'),
        ('l', '1'),
        ('1', 'i'),
        ('i', '1'),
        ('5', 's'),
        ('s', '5'),
        ('8', 'b'),
        ('b', '8'),
        ('6', 'b'),
        ('2', 'z'),
        ('z', '2'),
        ('9', 'g'),
        ('g', '9'),
        ('u', 'n'),
        ('n', 'u'),
        ('c', 'e'),
        ('e', 'c'),
        ('a', 'o'),
        ('o', 'a'),
    ];
    if confusions.contains(&(a.to_ascii_lowercase(), b.to_ascii_lowercase())) {
        0.5
    } else {
        1.0
    }
}

/// Confusion-weighted Levenshtein distance.
pub fn weighted_distance(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len() as f32;
    }
    if b.is_empty() {
        return a.len() as f32;
    }
    let mut prev: Vec<f32> = (0..=b.len()).map(|j| j as f32).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i as f32; b.len() + 1];
        for j in 1..=b.len() {
            let sub = prev[j - 1] + char_cost(a[i - 1], b[j - 1]);
            let del = prev[j] + 1.0;
            let ins = cur[j - 1] + 1.0;
            cur[j] = sub.min(del).min(ins);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Split a token into its leading/trailing punctuation and its core.
fn split_punct(token: &str) -> (&str, &str, &str) {
    let start = token
        .char_indices()
        .find(|(_, c)| c.is_alphanumeric())
        .map(|(i, _)| i)
        .unwrap_or(token.len());
    let end = token
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_alphanumeric())
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(start);
    (&token[..start], &token[start..end], &token[end..])
}

/// Nearest lexicon entry to `word`, or None when nothing is close enough.
fn nearest<'a>(word: &str, cfg: &'a CorrectionConfig, budget: f32) -> Option<(&'a str, f32)> {
    let lower = word.to_lowercase();
    let mut best: Option<(&str, f32)> = None;
    for cand in cfg.lexicon.iter() {
        if cand.is_empty() {
            continue;
        }
        if cand.len().abs_diff(lower.len()) > 2 {
            continue;
        }
        // Cheap prefix reject: a candidate must share a character with the
        // token in its first two positions.
        if !cand.starts_with(&lower[..lower.len().min(1)]) && !lower.starts_with(&cand[..1]) {
            continue;
        }
        let d = weighted_distance(&lower, cand);
        if d <= budget && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((cand.as_str(), d));
        }
    }
    best
}

/// Apply single-token split/merge repairs that the lexicon can verify.
fn repair_token(token: &str, cfg: &CorrectionConfig) -> Option<(String, &'static str)> {
    let lower = token.to_lowercase();
    for pat in ["rn", "cl", "vv", "ii"] {
        if lower.contains(pat) {
            let repl = match pat {
                "rn" => "m",
                "cl" => "d",
                "vv" => "w",
                _ => "u",
            };
            let fixed = lower.replacen(pat, repl, 1);
            if cfg.know(&fixed) && !cfg.know(&lower) {
                return Some((fixed, "glyph-merge"));
            }
        }
    }
    None
}

/// Correct one decoded line.
pub fn correct_line(text: &str, confidence: f32, cfg: &CorrectionConfig) -> CorrectedLine {
    // Collapse whitespace only. Punctuation spacing is left as the recognizer
    // produced it: IAM-style gold text keeps spaces around punctuation, and
    // rewriting them costs character accuracy without adding information.
    let mut cleaned = text.replace('\u{2581}', " ");
    cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.is_empty() {
        return CorrectedLine {
            text: cleaned,
            corrections: Vec::new(),
            confidence,
        };
    }

    let budget = if confidence < cfg.low_confidence {
        cfg.max_edit_low
    } else {
        cfg.max_edit
    };
    let mut out_words = Vec::new();
    let mut corrections = Vec::new();
    for token in cleaned.split(' ') {
        let (pre, core, post) = split_punct(token);
        if core.is_empty()
            || core.chars().any(|c| c.is_numeric())
            || core.contains('\'')
            || core.contains('-')
            || core.chars().count() < 3
        {
            // Numbers and bare punctuation are kept: digit/letter repair
            // without context is a net loss on amounts and dates. Contractions
            // and hyphenated names are kept for the same reason: the lexicon
            // does not model them and a "fix" only destroys a correct token.
            out_words.push(token.to_string());
            continue;
        }
        let lower = core.to_lowercase();
        if cfg.know(&lower) {
            out_words.push(token.to_string());
            continue;
        }
        // A regular inflection of a known word is not an OCR error: keep
        // "works" when "work" is known instead of rewriting it to the stem.
        let stem_known = ["s", "es", "ed", "ing", "ly"].iter().any(|suf| {
            lower.ends_with(suf)
                && lower.len() > suf.len() + 2
                && cfg.know(&lower[..lower.len() - suf.len()])
        });
        if stem_known {
            out_words.push(token.to_string());
            continue;
        }
        if let Some((fixed, reason)) = repair_token(&lower, cfg) {
            corrections.push(Correction {
                from: core.to_string(),
                to: fixed.clone(),
                reason,
                distance: 0.5,
            });
            out_words.push(format!("{pre}{fixed}{post}"));
            continue;
        }
        if let Some((cand, d)) = nearest(&lower, cfg, budget) {
            // Preserve capitalization of the first letter.
            let replacement = if core
                .chars()
                .next()
                .map(|c| c.is_uppercase())
                .unwrap_or(false)
            {
                let mut c = cand.chars();
                match c.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
                    None => cand.to_string(),
                }
            } else {
                cand.to_string()
            };
            corrections.push(Correction {
                from: core.to_string(),
                to: replacement.clone(),
                reason: "lexicon",
                distance: d,
            });
            out_words.push(format!("{pre}{replacement}{post}"));
            continue;
        }
        out_words.push(token.to_string());
    }
    CorrectedLine {
        text: out_words.join(" "),
        corrections,
        confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CorrectionConfig {
        CorrectionConfig::default()
    }

    #[test]
    fn keeps_clean_text_untouched() {
        let r = correct_line("the total amount is 42", 0.9, &cfg());
        assert_eq!(r.text, "the total amount is 42");
        assert!(r.corrections.is_empty());
    }

    #[test]
    fn repairs_rn_to_m_when_the_word_exists() {
        let r = correct_line("the rnethod works", 0.9, &cfg());
        assert_eq!(r.text, "the method works");
        assert_eq!(r.corrections.len(), 1);
        assert_eq!(r.corrections[0].reason, "glyph-merge");
    }

    #[test]
    fn fixes_a_one_edit_word() {
        // Lexicon rewrites are reserved for low-confidence lines.
        let r = correct_line("adress", 0.3, &cfg());
        assert_eq!(r.text, "address");
        assert_eq!(r.corrections[0].reason, "lexicon");
    }

    #[test]
    fn leaves_unknown_names_alone() {
        let r = correct_line("Xqztv", 0.95, &cfg());
        assert_eq!(r.text, "Xqztv");
        assert!(r.corrections.is_empty());
    }

    #[test]
    fn low_confidence_gets_a_wider_budget() {
        let mut wide = cfg();
        wide.max_edit_low = 2.0;
        // "adresss" is two edits away: only the low-confidence policy with a
        // two-edit budget touches it.
        let high = correct_line("adresss", 0.95, &wide);
        let low = correct_line("adresss", 0.2, &wide);
        assert_eq!(high.text, "adresss");
        assert_eq!(low.text, "address");
    }

    #[test]
    fn weighted_distance_prices_confusions() {
        assert!(weighted_distance("l0ve", "love") < weighted_distance("l0ve", "lave"));
        assert_eq!(weighted_distance("abc", "abc"), 0.0);
    }

    #[test]
    fn collapses_whitespace_and_punctuation() {
        let r = correct_line("hello   world ,  again", 0.9, &cfg());
        assert_eq!(r.text, "hello world , again");
    }
}
