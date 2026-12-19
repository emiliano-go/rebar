//! Structured event/timeline memory over the archive's turn sections.
//!
//! The archive already stores the shape of a conversation: one section per
//! turn, with the speaker, the turn number and the turn date parsed at index
//! time. Retrieval answers "which window shares words with the question", but
//! a memory question is a computation over statements spread across turns:
//! the latest value of an attribute, the sum of the amounts, the number of
//! events, the interval between two dates.
//!
//! This module is the Rust-native event store for that computation:
//!
//! * extraction: each turn is read once into typed events (said date, event
//!   date, speaker, subject, attribute, value, unit, number, polarity,
//!   entities, provenance);
//! * indexing: events are indexed by document and by stem, under the
//!   document's owner/collection/tags, so a query only sees the spaces it is
//!   allowed to cite;
//! * query: search, profile (latest value, history, conflicts), aggregate
//!   (count, sum, difference, average) and timeline (order, interval);
//! * persistence: the index is saved under `index/events.bin` keyed by the
//!   archive identity, so it is rebuilt only when the documents change.
//!
//! Everything here is general: closed-class English shapes (plus the language
//! packs' month names for absolute dates) and calendar arithmetic. Nothing
//! knows a benchmark, a question id or an answer text.

use std::sync::Arc;

use crate::memory_organs::{Edge, TemporalLedger};
use crate::token::{extract_dates, stem, tokenize};
use crate::{json_str, lang, Archive, FastMap, FastSet, QueryScope, Result,
            SectionMeta, SourceRef};

/// Canonical kind names; the numeric kind is an index into this table.
pub const EVENT_KINDS: [&str; 10] = [
    "attribute", "preference", "event", "update", "count", "money",
    "duration", "date", "recurrence", "state",
];

pub const KIND_ATTRIBUTE: u8 = 0;
pub const KIND_PREFERENCE: u8 = 1;
pub const KIND_EVENT: u8 = 2;
pub const KIND_UPDATE: u8 = 3;
pub const KIND_COUNT: u8 = 4;
pub const KIND_MONEY: u8 = 5;
pub const KIND_DURATION: u8 = 6;
pub const KIND_DATE: u8 = 7;
pub const KIND_RECURRENCE: u8 = 8;
pub const KIND_STATE: u8 = 9;

pub const SPEAKER_UNKNOWN: u8 = 0;
pub const SPEAKER_USER: u8 = 1;
pub const SPEAKER_ASSISTANT: u8 = 2;

/// One document's share of the index is bounded: a dump is not a conversation.
pub const MAX_EVENTS_PER_DOC: usize = 4000;
/// Whole-archive event budget, so one build cannot grow without limit.
pub const MAX_EVENTS: usize = 500_000;
/// Sections fetched per batch while building (bounded memory over a big archive).
const BUILD_BATCH: usize = 256;
/// Bytes fetched per batch while building.
const BUILD_BATCH_BYTES: u64 = 8 << 20;
/// A value/attribute longer than this is prose, not a remembered value.
const MAX_VALUE: usize = 160;
const MAX_ATTRIBUTE: usize = 96;
const MAX_SUBJECT: usize = 64;
const MAX_TEXT: usize = 480;
const MAX_ENTITIES: usize = 12;
/// Stems per event in the inverted index (a long sentence is not a term bag).
const MAX_INDEX_TERMS: usize = 24;

const EVENTS_MAGIC: &[u8; 8] = b"RBEVENT1";
const EVENTS_VERSION: u32 = 1;
const EVENTS_FILE: &str = "events.bin";

// ---------------------------------------------------------------- dates

/// `YYYYMMDD` as the archive's date channel stores it (0 = undated).
pub fn ymd_int(y: i64, m: u32, d: u32) -> u64 {
    if y <= 0 || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return 0;
    }
    (y as u64) * 10_000 + (m as u64) * 100 + d as u64
}

pub fn split_ymd(v: u64) -> (i64, u32, u32) {
    ((v / 10_000) as i64, ((v / 100) % 100) as u32, (v % 100) as u32)
}

/// Days since 1970-01-01 (Howard Hinnant's civil calendar algorithm).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = ((m as i64) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + (d as i64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn date_days(v: u64) -> Option<i64> {
    let (y, m, d) = split_ymd(v);
    if y == 0 || m == 0 || d == 0 {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

pub fn days_between(a: u64, b: u64) -> Option<i64> {
    Some(date_days(b)? - date_days(a)?)
}

pub fn add_days(v: u64, n: i64) -> u64 {
    match date_days(v) {
        Some(d) => {
            let (y, m, dd) = civil_from_days(d + n);
            ymd_int(y, m, dd)
        }
        None => 0,
    }
}

fn add_months(v: u64, n: i64) -> u64 {
    let (y, m, d) = split_ymd(v);
    if y == 0 {
        return 0;
    }
    let total = (y * 12 + m as i64 - 1) + n;
    let ny = total.div_euclid(12);
    let nm = (total.rem_euclid(12) + 1) as u32;
    let last = days_in_month(ny, nm);
    ymd_int(ny, nm, d.min(last))
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        _ => 30,
    }
}

/// 0 = Sunday, as the calendar's own week starts.
fn weekday(v: u64) -> u32 {
    match date_days(v) {
        // 1970-01-01 was a Thursday (4 in this numbering).
        Some(d) => ((d % 7 + 7 + 4) % 7) as u32,
        None => 0,
    }
}

fn weekday_number(w: &str) -> Option<u32> {
    let w = w.trim_end_matches('.');
    Some(match w {
        "sunday" | "sun" => 0,
        "monday" | "mon" => 1,
        "tuesday" | "tue" | "tues" => 2,
        "wednesday" | "wed" => 3,
        "thursday" | "thu" | "thur" | "thurs" => 4,
        "friday" | "fri" => 5,
        "saturday" | "sat" => 6,
        _ => return None,
    })
}

// ---------------------------------------------------------------- words

/// Word spans of `s` with byte offsets into `s`: (lowercased word, start, end).
/// A token keeps inner apostrophes, dots and commas so `don't` and `3.5` stay
/// one word, and drops trailing punctuation so `Sunday.` is `sunday`.
fn spans(s: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut prev: Option<(usize, char)> = None;
    for (i, c) in s.char_indices() {
        let keep = c.is_alphanumeric()
            || ((c == '\'' || c == '.' || c == ',' || c == '-' || c == '$'
                || c == '%' || c == '@' || c == ':' || c == '/' || c == '&')
                && start.is_some());
        if keep {
            if start.is_none() {
                // A leading separator is only part of a token when it is a
                // currency/percent mark attached to a number.
                if c == '$' || c == '%' || c == '@' {
                    start = Some(i);
                } else if c.is_alphanumeric() {
                    start = Some(i);
                }
            }
            prev = Some((i, c));
        } else if let (Some(st), Some((pi, pc))) = (start, prev) {
            let mut end = pi + pc.len_utf8();
            // trim trailing punctuation that a sentence boundary left on the
            // token (but keep a closing digit or letter)
            while end > st {
                let ch = s[st..end].chars().next_back().unwrap_or(' ');
                if matches!(ch, '.' | ',' | ':' | '/' | '-' | '\'') {
                    end -= ch.len_utf8();
                } else {
                    break;
                }
            }
            if end > st {
                out.push((s[st..end].to_lowercase(), st, end));
            }
            start = None;
            prev = None;
        }
    }
    if let (Some(st), Some((pi, pc))) = (start, prev) {
        let mut end = pi + pc.len_utf8();
        while end > st {
            let ch = s[st..end].chars().next_back().unwrap_or(' ');
            if matches!(ch, '.' | ',' | ':' | '/' | '-' | '\'') {
                end -= ch.len_utf8();
            } else {
                break;
            }
        }
        if end > st {
            out.push((s[st..end].to_lowercase(), st, end));
        }
    }
    out
}

fn words_of(s: &str) -> Vec<String> {
    spans(s).into_iter().map(|w| w.0).collect()
}

fn find_word(ws: &[(String, usize, usize)], w: &str) -> Option<usize> {
    ws.iter().position(|x| x.0 == w)
}

fn find_all(ws: &[(String, usize, usize)], w: &str) -> Vec<usize> {
    ws.iter().enumerate().filter(|(_, x)| x.0 == w).map(|(i, _)| i).collect()
}

fn find_seq(ws: &[(String, usize, usize)], seq: &[&str]) -> Option<usize> {
    if seq.is_empty() || ws.len() < seq.len() {
        return None;
    }
    (0..=ws.len() - seq.len())
        .find(|&i| seq.iter().enumerate().all(|(j, w)| ws[i + j].0 == *w))
}

fn any_word(ws: &[(String, usize, usize)], list: &[&str]) -> bool {
    ws.iter().any(|w| list.contains(&w.0.as_str()))
}

fn first_word(ws: &[(String, usize, usize)], list: &[&str]) -> Option<usize> {
    ws.iter().position(|w| list.contains(&w.0.as_str()))
}

/// Trim a clause to its first strong boundary, so a value does not swallow
/// the next thought of the turn.
fn cut_clause(s: &str) -> &str {
    let low = s.to_lowercase();
    let mut end = s.len();
    for m in [
        ", and ", " and then ", " because ", " but ", " so ", " which ",
        " while ", " when ", " although ", " though ", " whereas ", ";",
        "\n", "?", "!",
    ] {
        if let Some(p) = low.find(m) {
            end = end.min(p);
        }
    }
    // A coordinated clause that starts with a subject ("and my favorite ...",
    // "and I moved ...") is a new statement, not part of this value; "salt and
    // pepper" stays one value because no subject follows the conjunction.
    for conj in [" and ", " but ", " so "] {
        let mut from = 0;
        while let Some(p) = low[from..].find(conj) {
            let at = from + p;
            let rest = &low[at + conj.len()..];
            let first = rest.split(|c: char| !c.is_alphanumeric() && c != '\'')
                .next().unwrap_or("");
            if matches!(first, "i" | "i'm" | "my" | "your" | "his" | "her"
                | "our" | "their" | "we" | "they" | "he" | "she" | "you"
                | "it" | "this" | "that" | "there") {
                end = end.min(at);
                break;
            }
            from = at + conj.len();
        }
    }
    s[..end].trim()
}

fn clause_after(s: &str, at: usize) -> &str {
    if at >= s.len() {
        return "";
    }
    cut_clause(&s[at..])
}

/// Byte offset of an ASCII `needle` in `hay`, ignoring ASCII case.
///
/// The match runs on the original bytes, so the offset indexes the original
/// string: a lowercase copy can change byte length (non-ASCII case folding)
/// and an offset taken from it may land past the end or inside a char.
fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    let h = hay.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return Some(0);
    }
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| h[i..i + n.len()].eq_ignore_ascii_case(n))
}

/// The clause ending at `at`, with a leading conjunction removed.
fn clause_before(s: &str, at: usize) -> &str {
    let low = s[..at].to_lowercase();
    let mut start = 0;
    for m in [". ", "! ", "? ", "; ", " - "] {
        if let Some(p) = low.rfind(m) {
            start = start.max(p + m.len());
        }
    }
    let mut out = s[start.min(at)..at].trim();
    // "I live in Berlin and my favorite ice cream flavor is ..." -> the
    // attribute is the clause after the last subject-initial conjunction.
    // Every offset here is an offset of `out` itself (find_ci), never of a
    // lowercase copy whose byte length can differ from it.
    for conj in [" and ", " but ", " so "] {
        let mut from = 0;
        while let Some(p) = find_ci(&out[from..], conj) {
            let cand = from + p;
            let rest = &out[cand + conj.len()..];
            let first = rest.split(|c: char| !c.is_alphanumeric() && c != '\'')
                .next().unwrap_or("");
            if matches!(first, "i" | "my" | "your" | "his" | "her" | "our"
                | "their" | "we" | "they" | "he" | "she" | "you" | "it"
                | "this" | "that") {
                out = rest.trim();
                break;
            }
            from = cand + conj.len();
        }
    }
    for lead in ["and ", "but ", "so ", "also ", "then ", "now ", "currently ",
                 "however ", "actually "] {
        // A case-insensitive prefix of an ASCII lead is a byte prefix of the
        // same length, so the slice below is always on a char boundary.
        if out.len() >= lead.len()
            && out.as_bytes()[..lead.len()].eq_ignore_ascii_case(lead.as_bytes())
        {
            return out[lead.len()..].trim();
        }
    }
    out
}

fn trim_value(v: &str) -> String {
    let mut t = v.trim().trim_matches(|c: char| {
        matches!(c, ',' | ';' | ':' | '-' | '.' | '!' | '?' | '"' | '\'' | ')' | '(')
    });
    // "is now 1300" states the value 1300; the cue is the event's update
    // kind, not part of the value.
    loop {
        let low = t.to_lowercase();
        let mut cut = false;
        for lead in ["now ", "currently ", "actually ", "still ", "also ",
                     "currently at ", "about ", "around ", "roughly ",
                     "approximately ", "just "] {
            if low.starts_with(lead) {
                t = t[lead.len()..].trim_start();
                cut = true;
                break;
            }
        }
        if !cut { break; }
    }
    // a dangling connective carries no value
    loop {
        let low = t.to_lowercase();
        let mut cut = false;
        for tail in [" and", " or", " but", " with", " at", " in", " on", " of",
                     " to", " for", " from", " that", " which", " so"] {
            if low.ends_with(tail) {
                t = t[..t.len() - tail.len()].trim_end();
                cut = true;
                break;
            }
        }
        if !cut {
            break;
        }
    }
    let mut out: String = t.chars().take(MAX_VALUE).collect();
    if t.chars().count() > MAX_VALUE {
        out.push('…');
    }
    out
}

// ---------------------------------------------------------------- numbers

const NUM_WORDS: [(&str, f64); 24] = [
    ("zero", 0.0), ("one", 1.0), ("two", 2.0), ("three", 3.0), ("four", 4.0),
    ("five", 5.0), ("six", 6.0), ("seven", 7.0), ("eight", 8.0),
    ("nine", 9.0), ("ten", 10.0), ("eleven", 11.0), ("twelve", 12.0),
    ("thirteen", 13.0), ("fourteen", 14.0), ("fifteen", 15.0),
    ("sixteen", 16.0), ("seventeen", 17.0), ("eighteen", 18.0),
    ("nineteen", 19.0), ("twenty", 20.0), ("thirty", 30.0),
    ("forty", 40.0), ("fifty", 50.0),
];

/// Every number a text states, in order (`$1,200`, `3.5`, `twenty`).
fn ws_numbers(s: &str) -> Vec<f64> {
    spans(s).into_iter()
        .filter_map(|(w, _, _)| parse_num(&w).or_else(|| num_word(&w)))
        .collect()
}

fn num_word(w: &str) -> Option<f64> {
    NUM_WORDS.iter().find(|(k, _)| *k == w).map(|(_, v)| *v)
        .or_else(|| match w {
            "couple" => Some(2.0),
            "dozen" => Some(12.0),
            "half" => Some(0.5),
            _ => None,
        })
}

fn parse_num(raw: &str) -> Option<f64> {
    let cleaned: String = raw.chars()
        .filter(|c| c.is_ascii_digit() || *c == '.' || *c == ',')
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    // last separator is decimal when it has 1-2 trailing digits, else thousands
    let mut s = cleaned.clone();
    if let Some(p) = s.rfind(|c| c == '.' || c == ',') {
        let tail = s.len() - p - 1;
        if tail == 3 && s[..p].chars().any(|c| c == '.' || c == ',') {
            s.remove(p);
        } else if tail == 3 {
            s.remove(p);
        } else {
            s.replace_range(p..=p, ".");
        }
    }
    s.replace(',', "").parse::<f64>().ok()
}

/// Canonical unit of a word, with its dimension.
fn unit_of(w: &str) -> Option<&'static str> {
    Some(match w.trim_end_matches('s') {
        "dollar" | "usd" | "buck" | "bucks" => "usd",
        "euro" => "eur",
        "pound" | "gbp" => "gbp",
        _ => match w {
            "day" | "days" => "day",
            "week" | "weeks" => "week",
            "month" | "months" => "month",
            "year" | "years" => "year",
            "hour" | "hours" | "hr" | "hrs" => "hour",
            "minute" | "minutes" | "min" | "mins" => "minute",
            "second" | "seconds" | "sec" | "secs" => "second",
            "percent" | "%" => "percent",
            "time" | "times" => "times",
            "mile" | "miles" => "mile",
            "km" => "km",
            "kg" => "kg",
            "page" | "pages" => "page",
            _ => return None,
        },
    })
}

const MONEY_UNITS: [&str; 3] = ["usd", "eur", "gbp"];
const TIME_UNITS: [&str; 8] =
    ["day", "week", "month", "year", "hour", "minute", "second", "times"];

/// First (number, unit, surface) in a sentence: `$750`, `20%`, `3.5 weeks`,
/// `two months`. The surface is what the text said, so an answer can quote it.
fn number_info(s: &str) -> Option<(f64, String, String)> {
    let ws = spans(s);
    for i in 0..ws.len() {
        let (w, st, en) = (&ws[i].0, ws[i].1, ws[i].2);
        let raw = &s[st..en];
        let num = parse_num(raw).or_else(|| num_word(w));
        let Some(n) = num else { continue };
        let mut unit = String::new();
        let mut surface = raw.to_string();
        if raw.starts_with('$') || raw.ends_with('%') {
            unit = if raw.starts_with('$') { "usd" } else { "percent" }.into();
        } else if let Some(next) = ws.get(i + 1) {
            if let Some(u) = unit_of(&next.0) {
                unit = u.to_string();
                surface = format!("{} {}", raw, &s[next.1..next.2]);
            }
        }
        if unit.is_empty() {
            if let Some(prev) = i.checked_sub(1).and_then(|j| ws.get(j)) {
                if prev.0 == "$" {
                    unit = "usd".into();
                    surface = format!("${raw}");
                }
            }
        }
        if unit.is_empty() {
            // spans() drops punctuation, so read the symbol from the source.
            match s[..st].trim_end().chars().last() {
                Some('$') => { unit = "usd".into(); surface = format!("${raw}"); }
                Some('€') => { unit = "eur".into(); surface = format!("€{raw}"); }
                Some('£') => { unit = "gbp".into(); surface = format!("£{raw}"); }
                _ => {}
            }
        }
        return Some((n, unit, surface));
    }
    None
}

// ---------------------------------------------------------------- subjects

fn norm_attr(raw: &str) -> String {
    let mut t = raw.trim().to_lowercase();
    loop {
        let before = t.clone();
        for lead in ["my ", "our ", "your ", "the ", "a ", "an ", "his ", "her ",
                     "their ", "its ", "i'm ", "i am ", "i've ", "i have ",
                     "we're ", "we are ", "you're ", "you are ", "and ", "but ",
                     "so ", "that ", "this ", "these ", "those ",
                     "currently ", "now ", "also ", "still ", "actually ",
                     "previously ", "originally "] {
            if let Some(rest) = t.strip_prefix(lead) {
                t = rest.trim().to_string();
                break;
            }
        }
        if t == before {
            break;
        }
    }
    // a pronoun-only left side names the speaker, not an attribute
    if matches!(t.as_str(), "it" | "he" | "she" | "they" | "there" | "who"
                | "which" | "what" | "this" | "that" | "") {
        return String::new();
    }
    t = t.trim_matches(|c: char| !c.is_alphanumeric()).to_string();    // A clause is not an attribute: keep the noun phrase a question can name.
    // "I'm happy to say that my best time" -> "best time"; "as for your car
    // service experience on march 15th, i'm glad" -> "car service experience".
    for split in [" that ", " which ", " because ", " so that "]
    {
        if let Some(p) = t.rfind(split) {
            let tail = t[p + split.len()..].trim();
            if !tail.is_empty() {
                t = tail.to_string();
            }
        }
    }
    let mut cut = t.len();
    for m in [", ", ": ", "; ", " - ", " but ", " and ", " while ", " when ",
              " where ", " who "] {
        if let Some(p) = t.find(m) {
            cut = cut.min(p);
        }
    }
    t.truncate(cut);
    t = t.trim().to_string();
    // discourse openers carry no subject
    for lead in ["as for ", "by the way ", "congratulations ", "thanks ",
                 "sure ", "okay ", "ok ", "great ", "here's ", "here is ",
                 "let me ", "i hope ", "i think ", "i'd ", "i would "] {
        if let Some(rest) = t.strip_prefix(lead) {
            t = rest.trim().to_string();
            break;
        }
    }
    if t.split_whitespace().count() > 8 {
        t = t.split_whitespace().take(8).collect::<Vec<_>>().join(" ");
    }
    if t.is_empty() || t.chars().all(|c| !c.is_alphanumeric()) {
        return String::new();
    }
    let mut out: String = t.chars().take(MAX_ATTRIBUTE).collect();
    if t.chars().count() > MAX_ATTRIBUTE {
        out.push('…');
    }
    out
}

fn speaker_code(s: &str) -> u8 {
    let l = s.to_lowercase();
    if l.contains("user") || l.contains("human") || l.contains("customer") {
        SPEAKER_USER
    } else if l.contains("assistant") || l.contains("ai") || l.contains("bot")
        || l.contains("system") || l.contains("agent")
    {
        SPEAKER_ASSISTANT
    } else {
        SPEAKER_UNKNOWN
    }
}

fn subject_of(ws: &[(String, usize, usize)], speaker: u8) -> String {
    let first = any_word(ws, &["i", "i'm", "i've", "i'd", "i'll", "me", "my",
                               "mine", "we", "our", "us", "myself"]);
    let second = any_word(ws, &["you", "your", "yours", "yourself"]);
    if first || (speaker == SPEAKER_ASSISTANT && second) {
        return "user".into();
    }
    // otherwise the leading noun phrase up to the first verb-ish word
    let mut np = Vec::new();
    for w in ws {
        if matches!(w.0.as_str(),
                    "is" | "are" | "was" | "were" | "has" | "have" | "had"
                    | "said" | "says" | "will" | "would" | "can" | "could"
                    | "should" | "may" | "might" | "must") {
            break;
        }
        np.push(w.0.clone());
        if np.len() >= 5 {
            break;
        }
    }
    let t = norm_attr(&np.join(" "));
    if t.is_empty() { "user".into() } else { t.chars().take(MAX_SUBJECT).collect() }
}

// ---------------------------------------------------------------- entities

fn entities(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |v: &str| {
        let t = v.trim().trim_matches(|c: char| !c.is_alphanumeric());
        if t.len() >= 2 && out.len() < MAX_ENTITIES
            && !out.iter().any(|x| x.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
        }
    };
    // quoted names are entities by construction
    let mut in_quote = false;
    let mut qstart = 0usize;
    for (i, c) in s.char_indices() {
        if c == '"' || c == '“' || c == '”' || c == '`' {
            if in_quote {
                push(&s[qstart..i]);
            } else {
                qstart = i + c.len_utf8();
            }
            in_quote = !in_quote;
        }
    }
    // capitalized runs, skipping the sentence-initial word
    let ws = spans(s);
    let mut run: Vec<&str> = Vec::new();
    let mut first = true;
    for (_w, st, en) in &ws {
        let orig = &s[*st..*en];
        let cap = orig.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
        if cap && !first {
            run.push(orig);
        } else {
            if !run.is_empty() {
                push(&run.join(" "));
                run.clear();
            }
        }
        first = false;
    }
    if !run.is_empty() {
        push(&run.join(" "));
    }
    out
}

// ---------------------------------------------------------------- events

/// One typed statement with its provenance. Empty fields are empty strings /
/// zero, never absent, so a reader never has to ask whether a field exists.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub doc_id: String,
    pub version: u32,
    pub start: u64,
    pub end: u64,
    pub section: String,
    pub turn: u32,
    pub speaker: u8,
    /// Date the turn was said (`YYYYMMDD`, 0 when the heading had none).
    pub said: u64,
    /// Date the statement is about (`YYYYMMDD`, 0 when it has none).
    pub date: u64,
    pub kind: u8,
    pub subject: String,
    pub attribute: String,
    pub value: String,
    pub unit: String,
    pub number: f64,
    pub polarity: i8,
    pub entities: Vec<String>,
    pub text: String,
}

impl Event {
    fn blank(speaker: u8, said: u64) -> Event {
        Event {
            doc_id: String::new(), version: 0, start: 0, end: 0,
            section: String::new(), turn: 0, speaker, said, date: 0,
            kind: KIND_ATTRIBUTE, subject: "user".into(), attribute: String::new(),
            value: String::new(), unit: String::new(), number: 0.0,
            polarity: 1, entities: Vec::new(), text: String::new(),
        }
    }

    pub fn kind_name(&self) -> &'static str {
        EVENT_KINDS.get(self.kind as usize).copied().unwrap_or("attribute")
    }

    pub fn speaker_name(&self) -> &'static str {
        match self.speaker {
            SPEAKER_USER => "user",
            SPEAKER_ASSISTANT => "assistant",
            _ => "unknown",
        }
    }

    /// The event's effective date: when it is about a date, that date; else
    /// when it was said.
    pub fn when(&self) -> u64 {
        if self.date != 0 { self.date } else { self.said }
    }

    pub fn to_json(&self) -> String {
        let ents: Vec<String> = self.entities.iter().map(|e| json_str(e)).collect();
        format!(
            "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"turn\":{},\"speaker\":{},\"said\":{},\"date\":{},\"kind\":{},\"subject\":{},\"attribute\":{},\"value\":{},\"unit\":{},\"number\":{},\"polarity\":{},\"entities\":[{}],\"text\":{}}}",
            json_str(&self.doc_id), self.version, self.start, self.end,
            json_str(&self.section), self.turn, json_str(self.speaker_name()),
            self.said, self.date, json_str(self.kind_name()),
            json_str(&self.subject), json_str(&self.attribute),
            json_str(&self.value), json_str(&self.unit), self.number,
            self.polarity, ents.join(","), json_str(&self.text))
    }
}

/// Per-document isolation fields copied from the manifest at build time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocScope {
    pub owner: String,
    pub collection: String,
    pub tags: Vec<String>,
}

/// The event store: events plus the two access paths a query needs.
pub struct EventIndex {
    pub events: Vec<Event>,
    pub docs: FastMap<String, DocScope>,
    by_doc: FastMap<String, Vec<u32>>,
    by_term: FastMap<String, Vec<u32>>,
    /// Archive identity this index was built for (see `archive_key`).
    pub key: u64,
    pub source_bytes: u64,
}

impl EventIndex {
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn doc_events(&self, doc_id: &str) -> &[u32] {
        self.by_doc.get(doc_id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn term_events(&self, term: &str) -> &[u32] {
        self.by_term.get(term).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Build the index by reading every live turn section once.
    ///
    /// Bounded three ways: sections are fetched in batches (bytes and count),
    /// a document contributes at most `MAX_EVENTS_PER_DOC`, and the whole
    /// archive at most `MAX_EVENTS`. A document that cannot be read is an
    /// error, not a silently missing memory.
    pub fn build(arch: &Archive) -> Result<EventIndex> {
        let mut docs: FastMap<String, DocScope> = FastMap::default();
        for d in arch.latest_docs() {
            docs.insert(d.id.clone(), DocScope {
                owner: d.owner.clone(), collection: d.collection.clone(),
                tags: d.tags.clone(),
            });
        }
        let sections = arch.section_meta();
        let mut events: Vec<Event> = Vec::new();
        let mut per_doc: FastMap<String, usize> = FastMap::default();
        let mut source_bytes = 0u64;
        let mut at = 0usize;
        while at < sections.len() && events.len() < MAX_EVENTS {
            // one batch: up to BUILD_BATCH sections and BUILD_BATCH_BYTES bytes
            let mut batch: Vec<&SectionMeta> = Vec::new();
            let mut bytes = 0u64;
            while at < sections.len() && batch.len() < BUILD_BATCH {
                let sec = &sections[at];
                let len = sec.end.saturating_sub(sec.start);
                if !batch.is_empty() && bytes + len > BUILD_BATCH_BYTES {
                    break;
                }
                bytes += len;
                batch.push(sec);
                at += 1;
            }
            let refs: Vec<SourceRef> = batch.iter().map(|s| SourceRef {
                doc_id: s.doc_id.clone(), version: s.version,
                start: s.start, end: s.end, section: s.section.clone(),
            }).collect();
            let fetched = arch.fetch_many(&refs)?;
            for (sec, raw) in batch.iter().zip(fetched) {
                source_bytes += raw.len() as u64;
                let n = per_doc.entry(sec.doc_id.clone()).or_insert(0);
                if *n >= MAX_EVENTS_PER_DOC {
                    continue;
                }
                let text = String::from_utf8_lossy(&raw).into_owned();
                let budget = MAX_EVENTS_PER_DOC - *n;
                let before = events.len();
                extract_turn(sec, &text, &mut events, budget);
                *n += events.len() - before;
            }
        }
        events.truncate(MAX_EVENTS);
        let mut by_doc: FastMap<String, Vec<u32>> = FastMap::default();
        let mut by_term: FastMap<String, Vec<u32>> = FastMap::default();
        for (i, e) in events.iter().enumerate() {
            let i = i as u32;
            by_doc.entry(e.doc_id.clone()).or_default().push(i);
            let mut terms: FastSet<String> = FastSet::default();
            for part in [&e.subject, &e.attribute, &e.value, &e.text] {
                for w in tokenize(part) {
                    if terms.len() < MAX_INDEX_TERMS {
                        terms.insert(stem(&w));
                    }
                }
            }
            for ent in &e.entities {
                for w in tokenize(ent) {
                    if terms.len() < MAX_INDEX_TERMS {
                        terms.insert(stem(&w));
                    }
                }
            }
            for t in terms {
                by_term.entry(t).or_default().push(i);
            }
        }
        Ok(EventIndex {
            events, docs, by_doc, by_term,
            key: archive_key(arch), source_bytes,
        })
    }

    /// Documents a scope allows: the intersection of doc id, collection,
    /// owner and tag filters. An empty list means every document.
    fn scope_docs(&self, scope: &QueryScope) -> Option<FastSet<String>> {
        let mut out: Option<FastSet<String>> = None;
        for (id, d) in &self.docs {
            let ok = (scope.doc_ids.is_empty()
                      || scope.doc_ids.iter().any(|x| x == id))
                && (scope.collections.is_empty()
                    || scope.collections.iter().any(|c| c == &d.collection))
                && (scope.owners.is_empty()
                    || scope.owners.iter().any(|o| o == &d.owner))
                && (scope.tags_any.is_empty()
                    || scope.tags_any.iter().any(|t| d.tags.iter().any(|x| x == t)));
            if ok {
                out.get_or_insert_with(FastSet::default).insert(id.clone());
            }
        }
        out
    }

    fn allowed(&self, ev: &Event, docs: &Option<FastSet<String>>,
               after: Option<u64>, before: Option<u64>) -> bool {
        if let Some(set) = docs {
            if !set.contains(&ev.doc_id) {
                return false;
            }
        }
        let when = ev.when();
        if let Some(a) = after {
            if when == 0 || when < a {
                return false;
            }
        }
        if let Some(b) = before {
            if when == 0 || when > b {
                return false;
            }
        }
        true
    }

    /// Rank events against a question. The score is a weighted stem overlap
    /// (attribute and subject are what a memory question names; the sentence
    /// is only context), with a speaker and a date-direction preference.
    pub fn search(&self, qa: &Question, scope: &QueryScope, k: usize) -> Vec<(f64, u32)> {
        let docs = self.scope_docs(scope);
        let after = scope.after.as_deref().and_then(parse_date_bound);
        let before = scope.before.as_deref().and_then(parse_date_bound);
        let mut out: Vec<(f64, u32)> = Vec::new();
        let mut seen: FastSet<u32> = FastSet::default();
        for t in &qa.stems {
            for &id in self.term_events(t) {
                if !seen.insert(id) {
                    continue;
                }
                let ev = &self.events[id as usize];
                if qa.as_of != 0 && ev.when() != 0 && ev.when() > qa.as_of {
                    continue;
                }
                if !self.allowed(ev, &docs, after, before) {
                    continue;
                }
                let score = score_event(ev, qa);
                if score > 0.0 {
                    out.push((score, id));
                }
            }
        }
        out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1)));
        out.truncate(k.max(1));
        out
    }

    /// Group the best matching events by attribute, newest value first.
    pub fn profile(&self, qa: &Question, scope: &QueryScope, k: usize)
        -> Vec<Group>
    {
        let hits = self.search(qa, scope, k.max(24));
        let mut groups: Vec<Group> = Vec::new();
        for (score, id) in hits {
            let ev = &self.events[id as usize];
            if ev.attribute.is_empty() {
                continue;
            }
            let key = attribute_key(&ev.attribute);
            if key.is_empty() {
                continue;
            }
            let gi = match groups.iter().position(|g| g.key == key) {
                Some(i) => i,
                None => {
                    groups.push(Group { key: key.clone(),
                        attribute: ev.attribute.clone(), ..Group::default() });
                    groups.len() - 1
                }
            };
            let g = &mut groups[gi];
            g.best = g.best.max(score);
            g.count += 1;
            g.event_ids.push(id);
            let value = ev.value.clone();
            let when = ev.when();
            g.entries.push((when, ev.polarity, value.clone(), id));
            if !g.values.iter().any(|v| same_value(v, &value)) {
                g.values.push(value);
            }
        }
        for g in &mut groups {
            // chronological, speaker-order tie break (turn is monotonic in a doc)
            g.entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.3.cmp(&b.3)));
            g.history = g.entries.iter().map(|e| e.2.clone()).collect();
            g.dates = g.entries.iter().map(|e| e.0).filter(|d| *d != 0).collect();
            if let Some(last) = g.entries.last() {
                g.latest = last.2.clone();
            }
            let mut distinct: Vec<String> = Vec::new();
            for e in &g.entries {
                if !e.2.is_empty() && !distinct.iter().any(|v| same_value(v, &e.2)) {
                    distinct.push(e.2.clone());
                }
            }
            if distinct.len() > 1 {
                g.conflicts = distinct;
            }
            // Validity comes from the shared bi-temporal ledger, not from a
            // second copy of the invalidation rule: a later value closes the
            // older edge at its own start, an older fact inserted late stays
            // as history, and two values at the same instant stay contested
            // instead of one silently winning.
            let mut ledger = TemporalLedger::new();
            let mut interned: Vec<String> = Vec::new();
            for (when, _pol, value, id) in &g.entries {
                if value.is_empty() {
                    continue;
                }
                let vid = match interned.iter().position(|v| same_value(v, value)) {
                    Some(i) => i as u64,
                    None => {
                        interned.push(value.clone());
                        (interned.len() - 1) as u64
                    }
                };
                ledger.assert(Edge {
                    owner: 0, subject: 0, relation: 0, value: vid,
                    valid_from: *when as i64, valid_to: None,
                    observed_at: *when as i64, superseded_by: None,
                    revoked: false, source: id.to_string(), lang: String::new(),
                });
            }
            for e in ledger.history(&0u64, &0u64, &0u64) {
                g.intervals.push((
                    interned[e.value as usize].clone(),
                    e.valid_from as u64,
                    e.valid_to.map(|t| t as u64).unwrap_or(0),
                ));
            }
            let mut contested: Vec<String> = Vec::new();
            for e in ledger.current(&0u64, &0u64, &0u64) {
                let v = &interned[e.value as usize];
                if !contested.iter().any(|x| same_value(x, v)) {
                    contested.push(v.clone());
                }
            }
            if contested.len() > 1 {
                g.contested = contested;
            }
        }
        groups.sort_by(|a, b| b.best.partial_cmp(&a.best)
            .unwrap_or(std::cmp::Ordering::Equal));
        groups
    }

    /// The computed answer for an aggregate-shaped question, when the events
    /// actually support one.
    pub fn aggregate(&self, qa: &Question, scope: &QueryScope) -> Option<AnswerHint> {
        let groups = self.profile(qa, scope, 40);
        let ids: Vec<u32> = groups.iter().flat_map(|g| g.event_ids.iter().copied())
            .collect();
        let evs: Vec<&Event> = ids.iter().map(|&i| &self.events[i as usize]).collect();
        if evs.is_empty() {
            return None;
        }
        let unit = if qa.unit.is_empty() {
            most_common_unit(&evs)
        } else {
            qa.unit.clone()
        };
        let nums: Vec<f64> = evs.iter()
            .filter(|e| e.number != 0.0 && (unit.is_empty() || e.unit == unit))
            .map(|e| e.number).collect();
        if groups.is_empty() {
            return None;
        }
        match qa.wants {
            Wants::Count => {
                // A count question counts the things it names, not the
                // sentences that mention them: distinct values when the
                // group has them, else the grouped events.
                let n = groups.iter().map(|g| g.values.len().max(1)).sum::<usize>()
                    .max(1);
                Some(AnswerHint { kind: "count".into(), value: n.to_string(),
                    unit: String::new(), confidence: 0.5 })
            }
            Wants::Sum if !nums.is_empty() => {
                let total: f64 = nums.iter().sum();
                Some(AnswerHint { kind: "sum".into(),
                    value: fmt_number(total), unit: unit.clone(),
                    confidence: 0.5 })
            }
            Wants::Diff if nums.len() >= 2 => {
                let hi = nums.iter().cloned().fold(f64::MIN, f64::max);
                let lo = nums.iter().cloned().fold(f64::MAX, f64::min);
                Some(AnswerHint { kind: "difference".into(),
                    value: fmt_number(hi - lo), unit: unit.clone(),
                    confidence: 0.5 })
            }
            Wants::Avg if !nums.is_empty() => {
                let avg = nums.iter().sum::<f64>() / nums.len() as f64;
                Some(AnswerHint { kind: "average".into(),
                    value: fmt_number(avg), unit: unit.clone(),
                    confidence: 0.4 })
            }
            Wants::Interval => {
                let dates: Vec<u64> = evs.iter().map(|e| e.when())
                    .filter(|d| *d != 0).collect();
                let (lo, hi) = (dates.iter().min()?, dates.iter().max()?);
                let days = days_between(*lo, *hi)?.abs();
                Some(AnswerHint { kind: "interval".into(),
                    value: fmt_interval(days, &qa.unit), unit: qa.unit.clone(),
                    confidence: 0.4 })
            }
            Wants::Latest => groups.iter().find(|g| !g.latest.is_empty())
                .map(|g| AnswerHint { kind: "latest".into(),
                    value: g.latest.clone(), unit: String::new(),
                    confidence: 0.5 }),
            _ => None,
        }
    }
}

/// One attribute's chronological entries, as a profile query returns them.
#[derive(Clone, Debug, Default)]
pub struct Group {
    pub attribute: String,
    pub key: String,
    pub latest: String,
    pub values: Vec<String>,
    pub history: Vec<String>,
    pub conflicts: Vec<String>,
    /// Values still believed at the same instant: a real disagreement the
    /// read side must not resolve by picking one.
    pub contested: Vec<String>,
    pub dates: Vec<u64>,
    /// Bi-temporal validity per value: (value, valid_from, valid_to). A value
    /// holds from the first statement that asserts it until a later different
    /// value supersedes it (0 = open end, 0 date = undated).
    pub intervals: Vec<(String, u64, u64)>,
    pub count: usize,
    pub best: f64,
    pub event_ids: Vec<u32>,
    entries: Vec<(u64, i8, String, u32)>,
}

impl Group {
    pub fn to_json(&self) -> String {
        let vals: Vec<String> = self.values.iter().map(|v| json_str(v)).collect();
        let hist: Vec<String> = self.history.iter().map(|v| json_str(v)).collect();
        let conf: Vec<String> = self.conflicts.iter().map(|v| json_str(v)).collect();
        let cont: Vec<String> = self.contested.iter().map(|v| json_str(v)).collect();
        let dates: Vec<String> = self.dates.iter().map(|d| d.to_string()).collect();
        let ints: Vec<String> = self.intervals.iter().map(|(v, a, b)| format!(
            "{{\"value\":{},\"from\":{},\"to\":{}}}",
            json_str(v), a, b)).collect();
        format!(
            "{{\"attribute\":{},\"key\":{},\"latest\":{},\"values\":[{}],\"history\":[{}],\"conflicts\":[{}],\"contested\":[{}],\"dates\":[{}],\"intervals\":[{}],\"count\":{},\"score\":{:.4}}}",
            json_str(&self.attribute), json_str(&self.key), json_str(&self.latest),
            vals.join(","), hist.join(","), conf.join(","), cont.join(","), dates.join(","), ints.join(","),
            self.count, self.best)
    }
}

/// A computed answer candidate with the confidence the shape earned.
#[derive(Clone, Debug, Default)]
pub struct AnswerHint {
    pub kind: String,
    pub value: String,
    pub unit: String,
    pub confidence: f64,
}

impl AnswerHint {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"kind\":{},\"value\":{},\"unit\":{},\"confidence\":{:.3}}}",
            json_str(&self.kind), json_str(&self.value), json_str(&self.unit),
            self.confidence)
    }
}

/// A verdict on a candidate answer: is it admissible, and does the store
/// hold a newer or recomputed value that should replace it?
#[derive(Clone, Debug, Default)]
pub struct Check {
    pub ok: bool,
    pub reason: String,
    pub better: Option<AnswerHint>,
    pub refs: Vec<SourceRef>,
}

impl Check {
    pub fn to_json(&self) -> String {
        let better = self.better.as_ref().map(|b| b.to_json())
            .unwrap_or_else(|| "null".into());
        let refs: Vec<String> = self.refs.iter().map(|r| format!(
            "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{}}}",
            json_str(&r.doc_id), r.version, r.start, r.end,
            json_str(&r.section))).collect();
        format!("{{\"ok\":{},\"reason\":{},\"better\":{},\"refs\":[{}]}}",
            self.ok, json_str(&self.reason), better, refs.join(","))
    }
}

/// The reply of one event query.
#[derive(Clone, Debug, Default)]
pub struct EventReply {
    pub events: Vec<Event>,
    pub groups: Vec<Group>,
    pub hint: Option<AnswerHint>,
    pub check: Option<Check>,
    pub matched: usize,
}

impl EventReply {
    pub fn to_json(&self) -> String {
        let evs: Vec<String> = self.events.iter().map(|e| e.to_json()).collect();
        let grs: Vec<String> = self.groups.iter().map(|g| g.to_json()).collect();
        let hint = self.hint.as_ref().map(|h| h.to_json())
            .unwrap_or_else(|| "null".into());
        let check = self.check.as_ref().map(|c| c.to_json())
            .unwrap_or_else(|| "null".into());
        format!(
            "{{\"events\":[{}],\"groups\":[{}],\"answer\":{},\"check\":{},\"matched\":{}}}",
            evs.join(","), grs.join(","), hint, check, self.matched)
    }
}

impl EventIndex {
    /// One query: search always; profile for profile/aggregate ops; the hint
    /// only when the question's shape asks for a computation.
    pub fn query(&self, text: &str, op: &str, k: usize, scope: &QueryScope,
                 as_of: u64) -> EventReply {
        let mut qa = Question::parse(text);
        qa.as_of = as_of;
        let hits = self.search(&qa, scope, k.max(10));
        let events: Vec<Event> = if op == "claims" {
            self.claims(scope, k.max(10), as_of)
        } else {
            hits.iter().map(|(_, id)| self.events[*id as usize].clone())
                .collect()
        };
        let groups = match op {
            "profile" | "aggregate" | "timeline" => self.profile(&qa, scope, k * 2),
            // Only attributes whose believed values still disagree at one
            // instant: the read side must ask, never pick.
            "conflicts" => self.profile(&qa, scope, k * 2)
                .into_iter().filter(|g| !g.contested.is_empty()).collect(),
            _ => Vec::new(),
        };
        if op == "check" {
            // `text` carries "<question>\u{1}<candidate answer>": one request,
            // no extra protocol field, and a question can contain anything.
            let (qtext, answer) = text.split_once('\u{1}')
                .unwrap_or((text, ""));
            let mut qa = Question::parse(qtext);
            qa.as_of = as_of;
            return EventReply { events: Vec::new(), groups: Vec::new(),
                hint: None, check: Some(self.check(&qa, answer, scope)),
                matched: 0 };
        }
        let hint = match op {
            "aggregate" => self.aggregate(&qa, scope),
            "profile" => {
                // A profile question that asks for the current state gets the
                // newest value; a previously/now pair gets both.
                let mut h = None;
                if let Some(g) = groups.first() {
                    if qa.wants == Wants::Latest || qa.now || qa.past {
                        let mut value = g.latest.clone();
                        if qa.now && qa.past && g.conflicts.len() > 1 {
                            value = format!(
                                "Previously, {}. Currently, {}.",
                                g.conflicts.first().cloned().unwrap_or_default(),
                                g.conflicts.last().cloned().unwrap_or_default());
                        }
                        h = Some(AnswerHint { kind: "latest".into(), value,
                            unit: String::new(), confidence: 0.5 });
                    }
                }
                h
            }
            _ => None,
        };
        let matched = if op == "claims" { events.len() } else { hits.len() };
        EventReply { events, groups, hint, check: None, matched }
    }

    /// The person's own claims, newest first, deduped: the profile the
    /// preference stage synthesizes an answer from. Only the user's turns
    /// (and the assistant's second-person restatements are not claims about
    /// the person), and only events that carry both an attribute and a value.
    pub fn claims(&self, scope: &QueryScope, k: usize, as_of: u64) -> Vec<Event> {
        let docs = self.scope_docs(scope);
        let after = scope.after.as_deref().and_then(parse_date_bound);
        let before = scope.before.as_deref().and_then(parse_date_bound);
        let mut items: Vec<(u64, u32, &Event)> = Vec::new();
        for (i, e) in self.events.iter().enumerate() {
            if e.value.is_empty() || e.attribute.is_empty() {
                continue;
            }
            if e.speaker != SPEAKER_USER {
                continue;
            }
            if !matches!(e.kind, KIND_PREFERENCE | KIND_ATTRIBUTE | KIND_STATE
                         | KIND_UPDATE | KIND_MONEY | KIND_DURATION
                         | KIND_COUNT | KIND_EVENT) {
                continue;
            }
            if as_of != 0 && e.when() != 0 && e.when() > as_of {
                continue;
            }
            if !self.allowed(e, &docs, after, before) {
                continue;
            }
            items.push((e.when(), i as u32, e));
        }
        items.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut out: Vec<Event> = Vec::new();
        let mut seen: FastSet<String> = FastSet::default();
        for (_, _, e) in items {
            let key = format!("{}|{}", tokens_key(&e.attribute),
                              e.value.to_lowercase());
            if !seen.insert(key) {
                continue;
            }
            out.push(e.clone());
            if out.len() >= k {
                break;
            }
        }
        out
    }

    /// Judge a candidate answer against the event store.
    ///
    /// Conservative by construction: it only reports a replacement when the
    /// store carries a newer value for the same attribute or a number the
    /// question's own aggregation recomputes. Anything else is `ok`.
    pub fn check(&self, qa: &Question, answer: &str, scope: &QueryScope) -> Check {
        let answer = answer.trim();
        let mut out = Check { ok: true, reason: "admissible".into(),
                              ..Check::default() };
        if answer.is_empty() {
            out.ok = false;
            out.reason = "empty answer".into();
            return out;
        }
        if answer.ends_with('?') {
            out.ok = false;
            out.reason = "answer is a question".into();
            return out;
        }
        let groups = self.profile(qa, scope, 40);
        let a_low = answer.to_lowercase();
        // 1) recency: the answer repeats an older value of an attribute whose
        // newer value is on record.
        for g in &groups {
            if g.conflicts.len() < 2 || g.latest.is_empty() {
                continue;
            }
            let says_old = g.conflicts.iter().any(|v| v != &g.latest
                && !v.is_empty() && a_low.contains(&v.to_lowercase()));
            let says_new = a_low.contains(&g.latest.to_lowercase());
            if says_old && !says_new {
                out.better = Some(AnswerHint { kind: "latest".into(),
                    value: g.latest.clone(), unit: String::new(),
                    confidence: 0.7 });
                out.ok = false;
                out.reason = format!("newer {} on record", g.attribute);
                out.refs = self.group_refs(g);
                return out;
            }
        }
        // 2) arithmetic: a count/sum/difference the question asks for is
        // recomputed and compared with the number the answer states.
        if matches!(qa.wants, Wants::Count | Wants::Sum | Wants::Diff
                    | Wants::Avg) {
            if let Some(h) = self.aggregate(qa, scope) {
                if h.confidence >= 0.5 {
                    let said = ws_numbers(answer).into_iter().next();
                    let want = h.value.parse::<f64>().ok();
                    if let (Some(said), Some(want)) = (said, want) {
                        if (said - want).abs() > 1e-6 {
                            out.ok = false;
                            out.better = Some(h.clone());
                            out.reason = format!("recomputed {} = {}", h.kind, h.value);
                            return out;
                        }
                    }
                }
            }
        }
        // 3) a stated number that matches no remembered value, while the
        // best-matching attribute has one unambiguous latest number. This is
        // narrower than it looks: the group must be about a word the question
        // names, must not be contested, and its newest value must be open.
        if let Some(g) = groups.first() {
            let related = tokenize(&g.attribute).iter()
                .any(|w| qa.stems.contains(&stem(w)));
            if related && !g.latest.is_empty() && g.contested.is_empty()
                && g.intervals.last().map(|i| i.2 == 0).unwrap_or(false) {
                if let Some(said) = ws_numbers(answer).into_iter().next() {
                    let known = g.values.iter()
                        .filter_map(|v| ws_numbers(v).into_iter().next())
                        .any(|n| (n - said).abs() < 1e-6);
                    let want = ws_numbers(&g.latest).into_iter().next();
                    if !known {
                        if let Some(want) = want {
                            if (want - said).abs() > 1e-6 {
                                out.ok = false;
                                out.better = Some(AnswerHint {
                                    kind: "latest".into(),
                                    value: g.latest.clone(),
                                    unit: String::new(), confidence: 0.7 });
                                out.reason = format!(
                                    "remembered {} is {}", g.attribute, g.latest);
                                out.refs = self.group_refs(g);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn group_refs(&self, g: &Group) -> Vec<SourceRef> {
        let mut out: Vec<SourceRef> = Vec::new();
        for id in &g.event_ids {
            let e = &self.events[*id as usize];
            if out.iter().any(|r| r.doc_id == e.doc_id && r.start == e.start) {
                continue;
            }
            out.push(SourceRef { doc_id: e.doc_id.clone(), version: e.version,
                start: e.start, end: e.end, section: e.section.clone() });
        }
        out
    }

    /// Serialize the index for `index/events.bin`.
    pub fn serialize(&self) -> Vec<u8> {
        let mut w = W::new();
        w.bytes(EVENTS_MAGIC);
        w.u32v(EVENTS_VERSION);
        w.u64v(self.key);
        w.u64v(self.events.len() as u64);
        for e in &self.events {
            w.strv(&e.doc_id);
            w.u32v(e.version);
            w.u64v(e.start);
            w.u64v(e.end);
            w.strv(&e.section);
            w.u32v(e.turn);
            w.u8v(e.speaker);
            w.u64v(e.said);
            w.u64v(e.date);
            w.u8v(e.kind);
            w.strv(&e.subject);
            w.strv(&e.attribute);
            w.strv(&e.value);
            w.strv(&e.unit);
            w.f64v(e.number);
            w.u8v(e.polarity as u8);
            w.u32v(e.entities.len() as u32);
            for ent in &e.entities {
                w.strv(ent);
            }
            w.strv(&e.text);
        }
        w.u32v(self.docs.len() as u32);
        let mut ids: Vec<&String> = self.docs.keys().collect();
        ids.sort();
        for id in ids {
            let d = &self.docs[id];
            w.strv(id);
            w.strv(&d.owner);
            w.strv(&d.collection);
            w.strv(&d.tags.join(","));
        }
        w.buf
    }

    /// Load a saved index, or None when the key does not match this archive.
    pub fn deserialize(buf: &[u8], key: u64) -> Option<EventIndex> {
        let mut r = R::new(buf);
        if r.bytes(8).ok()? != &EVENTS_MAGIC[..] {
            return None;
        }
        if r.u32v().ok()? != EVENTS_VERSION {
            return None;
        }
        if r.u64v().ok()? != key {
            return None;
        }
        let n = r.u64v().ok()? as usize;
        if n > MAX_EVENTS {
            return None;
        }
        let mut events = Vec::with_capacity(n);
        for _ in 0..n {
            let doc_id = r.strv().ok()?;
            let version = r.u32v().ok()?;
            let start = r.u64v().ok()?;
            let end = r.u64v().ok()?;
            let section = r.strv().ok()?;
            let turn = r.u32v().ok()?;
            let speaker = r.u8v().ok()?;
            let said = r.u64v().ok()?;
            let date = r.u64v().ok()?;
            let kind = r.u8v().ok()?;
            let subject = r.strv().ok()?;
            let attribute = r.strv().ok()?;
            let value = r.strv().ok()?;
            let unit = r.strv().ok()?;
            let number = r.f64v().ok()?;
            let polarity = r.u8v().ok()? as i8;
            let ne = r.u32v().ok()? as usize;
            if ne > MAX_ENTITIES {
                return None;
            }
            let mut ents = Vec::with_capacity(ne);
            for _ in 0..ne {
                ents.push(r.strv().ok()?);
            }
            let text = r.strv().ok()?;
            events.push(Event { doc_id, version, start, end, section, turn,
                speaker, said, date, kind, subject, attribute, value, unit,
                number, polarity, entities: ents, text });
        }
        let nd = r.u32v().ok()? as usize;
        let mut docs: FastMap<String, DocScope> = FastMap::default();
        for _ in 0..nd {
            let id = r.strv().ok()?;
            let owner = r.strv().ok()?;
            let collection = r.strv().ok()?;
            let tags = r.strv().ok()?;
            docs.insert(id, DocScope { owner, collection,
                tags: tags.split(',').filter(|t| !t.is_empty())
                    .map(|t| t.to_string()).collect() });
        }
        let mut by_doc: FastMap<String, Vec<u32>> = FastMap::default();
        let mut by_term: FastMap<String, Vec<u32>> = FastMap::default();
        for (i, e) in events.iter().enumerate() {
            let i = i as u32;
            by_doc.entry(e.doc_id.clone()).or_default().push(i);
            let mut terms: FastSet<String> = FastSet::default();
            for part in [&e.subject, &e.attribute, &e.value, &e.text] {
                for w in tokenize(part) {
                    if terms.len() < MAX_INDEX_TERMS {
                        terms.insert(stem(&w));
                    }
                }
            }
            for ent in &e.entities {
                for w in tokenize(ent) {
                    if terms.len() < MAX_INDEX_TERMS {
                        terms.insert(stem(&w));
                    }
                }
            }
            for t in terms {
                by_term.entry(t).or_default().push(i);
            }
        }
        Some(EventIndex { events, docs, by_doc, by_term, key, source_bytes: 0 })
    }
}

// ---------------------------------------------------------------- question

/// What a question asks for, in the terms the aggregate arm can compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Wants {
    #[default]
    None,
    Count,
    Sum,
    Diff,
    Avg,
    Interval,
    Order,
    Latest,
    History,
    When,
}

/// A question parsed once: stems, shape, unit and the words that name a time
/// direction.
#[derive(Clone, Debug, Default)]
pub struct Question {
    pub text: String,
    pub stems: Vec<String>,
    pub wants: Wants,
    pub unit: String,
    pub now: bool,
    pub past: bool,
    pub first_person: bool,
    pub as_of: u64,
}

impl Question {
    pub fn parse(text: &str) -> Question {
        let low = text.to_lowercase();
        let ws: Vec<String> = words_of(&low);
        let stems: Vec<String> = tokenize(&low).into_iter()
            .filter(|w| !qa_stop(w))
            .map(|w| stem(&w))
            .collect();
        let has = |p: &str| low.contains(p);
        let wants = if has("how many") || has("how often") || has("number of")
            || has("how much time") || has("count") {
            Wants::Count
        } else if has("difference") || has("how much more") || has("compared to")
            || has("more expensive") || has("cheaper") {
            Wants::Diff
        } else if has("total") || has("altogether") || has("combined")
            || has("in all") {
            Wants::Sum
        } else if has("average") || has("mean") {
            Wants::Avg
        } else if has("how long") || has("days between") || has("weeks between")
            || has("time between") || has("apart") || has("how many days")
            || has("how many weeks") || has("how many months")
            || has("how many years") {
            Wants::Interval
        } else if has("first") || has("order") || has("earlier") && has("later") {
            Wants::Order
        } else if has("when did") || has("what date") || has("which day") {
            Wants::When
        } else if has("previously") || has("history") || has("before") {
            Wants::History
        } else if has("current") || has("now") || has("latest")
            || has("these days") {
            Wants::Latest
        } else {
            Wants::None
        };
        let unit = TIME_UNITS.iter().chain(MONEY_UNITS.iter())
            .chain(["percent"].iter())
            .find(|u| ws.iter().any(|w| unit_of(w) == Some(**u)))
            .map(|u| u.to_string()).unwrap_or_default();
        Question {
            text: text.to_string(), stems, wants, unit,
            now: ws.iter().any(|w| matches!(w.as_str(),
                "now" | "current" | "currently" | "latest" | "today" | "still")),
            past: ws.iter().any(|w| matches!(w.as_str(),
                "previously" | "before" | "earlier" | "originally" | "used")),
            first_person: ws.iter().any(|w| matches!(w.as_str(),
                "i" | "my" | "me" | "mine" | "we" | "our")),
            as_of: 0,
        }
    }
}

fn qa_stop(w: &str) -> bool {
    matches!(w, "the" | "a" | "an" | "and" | "or" | "of" | "to" | "in" | "on"
        | "at" | "for" | "with" | "is" | "are" | "was" | "were" | "do" | "did"
        | "does" | "have" | "has" | "had" | "i" | "my" | "me" | "you" | "your"
        | "we" | "our" | "it" | "its" | "this" | "that" | "these" | "those"
        | "what" | "which" | "who" | "whom" | "when" | "where" | "how" | "many"
        | "much" | "often" | "long" | "there" | "any" | "some" | "from" | "by"
        | "as" | "about" | "be" | "been" | "being" | "can" | "could" | "would"
        | "should" | "will" | "just" | "also" | "so" | "if" | "then" | "than")
}

/// Group key for an attribute: its head, not its whole clause.
///
/// "my phone number", "changed my phone number" and "phone number is now"
/// name the same remembered thing; grouping them separately hides the
/// supersession that a profile has to report. Leading event verbs are
/// dropped, then the last few content tokens are the head.
fn attribute_key(a: &str) -> String {
    let toks: Vec<String> = tokenize(a).into_iter()
        .filter(|w| !qa_stop(w)).collect();
    let mut at = 0;
    while at < toks.len() && matches!(toks[at].as_str(),
        "changed" | "updated" | "switched" | "got" | "bought" | "moved"
        | "started" | "stopped" | "quit" | "sold" | "returned" | "replaced"
        | "upgraded" | "cancelled" | "canceled" | "joined" | "left"
        | "visited" | "set" | "have" | "had" | "is" | "was") {
        at += 1;
    }
    let rest = &toks[at.min(toks.len())..];
    let n = rest.len().min(3);
    if n == 0 { return tokens_key(a); }
    rest[rest.len() - n..].join(" ")
}

fn tokens_key(s: &str) -> String {
    tokenize(s).into_iter().map(|w| stem(&w)).collect::<Vec<_>>().join(" ")
}

fn same_value(a: &str, b: &str) -> bool {
    let na: Vec<String> = tokenize(&a.to_lowercase()).into_iter()
        .filter(|w| !qa_stop(w)).map(|w| stem(&w)).collect();
    let nb: Vec<String> = tokenize(&b.to_lowercase()).into_iter()
        .filter(|w| !qa_stop(w)).map(|w| stem(&w)).collect();
    !na.is_empty() && na == nb
}

fn score_event(ev: &Event, qa: &Question) -> f64 {
    let mut score = 0.0;
    let attr: Vec<String> = tokenize(&ev.attribute).into_iter()
        .map(|w| stem(&w)).collect();
    let subj: Vec<String> = tokenize(&ev.subject).into_iter()
        .map(|w| stem(&w)).collect();
    let val: Vec<String> = tokenize(&ev.value).into_iter()
        .map(|w| stem(&w)).collect();
    let text: Vec<String> = tokenize(&ev.text).into_iter()
        .map(|w| stem(&w)).collect();
    let ents: Vec<String> = ev.entities.iter().flat_map(|e| tokenize(e))
        .map(|w| stem(&w)).collect();
    for q in &qa.stems {
        if attr.contains(q) {
            score += 3.0;
        }
        if subj.contains(q) {
            score += 2.0;
        }
        if val.contains(q) {
            score += 1.5;
        }
        if ents.contains(q) {
            score += 2.0;
        }
        if text.contains(q) {
            score += 1.0;
        }
    }
    if qa.first_person && ev.speaker == SPEAKER_USER {
        score += 0.5;
    }
    // time direction: "now" prefers the newest statement, "before" the oldest
    if qa.now && !qa.past {
        score += (ev.when() as f64 / 1e10).min(0.2);
    } else if qa.past && !qa.now {
        score -= (ev.when() as f64 / 1e10).min(0.2);
    }
    score
}

fn most_common_unit(evs: &[&Event]) -> String {
    let mut counts: FastMap<String, usize> = FastMap::default();
    for e in evs {
        if !e.unit.is_empty() {
            *counts.entry(e.unit.clone()).or_insert(0) += 1;
        }
    }
    counts.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|(u, _)| u).unwrap_or_default()
}

fn fmt_number(n: f64) -> String {
    if (n.fract()).abs() < 1e-9 {
        format!("{}", n as i64)
    } else {
        let s = format!("{:.2}", n);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn fmt_interval(days: i64, unit: &str) -> String {
    match unit {
        "week" => {
            if days % 7 == 0 {
                format!("{} weeks", days / 7)
            } else {
                format!("{:.1} weeks", days as f64 / 7.0)
            }
        }
        "month" => format!("{} months", (days as f64 / 30.0).round() as i64),
        "year" => format!("{} years", (days as f64 / 365.0).round() as i64),
        _ => format!("{} days", days),
    }
}

fn parse_date_bound(s: &str) -> Option<u64> {
    let ds = extract_dates(s);
    ds.first().and_then(|d| d.parse().ok())
        .or_else(|| lang::month_dates(s).first().and_then(|d| d.parse().ok()))
}

// ---------------------------------------------------------------- extract

/// Read one turn section into events.
///
/// The section heading already carries the speaker and the turn date; the
/// body is read sentence by sentence. A question is not a fact, so
/// interrogative sentences are skipped, and a hypothetical is kept but
/// marked by its own kind rather than dropped (a plan is a memory too).
pub fn extract_turn(sec: &SectionMeta, text: &str, out: &mut Vec<Event>,
                    budget: usize) {
    if budget == 0 {
        return;
    }
    let speaker = speaker_code(&sec.speaker);
    let mut said = sec.date_min;
    // body: skip the heading line(s); the first non-heading line starts it
    let mut body_at = 0usize;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with('#') {
            body_at += line.len();
        } else if line.trim().is_empty() && body_at == 0 {
            body_at += line.len();
        } else {
            break;
        }
    }
    if said == 0 {
        if let Some(d) = extract_dates(&text[..body_at.min(text.len())]).first() {
            said = d.parse().unwrap_or(0);
        }
    }
    let body = &text[body_at.min(text.len())..];
    let mut seen: FastSet<(u8, String, String)> = FastSet::default();
    for (off, sent) in sentences(body) {
        if out.len() >= budget {
            break;
        }
        let trimmed = sent.trim();
        if trimmed.is_empty() || is_question(trimmed) {
            continue;
        }
        let start = sec.start + body_at as u64 + off as u64;
        let mut drafts: Vec<Event> = Vec::new();
        extract_sentence(trimmed, said, speaker, &mut drafts);
        for mut ev in drafts {
            if out.len() >= budget {
                break;
            }
            let key = (ev.kind, tokens_key(&ev.attribute), tokens_key(&ev.value));
            if !seen.insert(key) {
                continue;
            }
            ev.doc_id = sec.doc_id.clone();
            ev.version = sec.version;
            ev.start = start;
            ev.end = start + trimmed.len() as u64;
            ev.section = sec.section.clone();
            ev.turn = sec.turn;
            ev.speaker = speaker;
            ev.said = said;
            ev.text = trimmed.chars().take(MAX_TEXT).collect();
            out.push(ev);
        }
    }
}

/// Sentence spans of a body: (byte offset, sentence). Splits on terminal
/// punctuation followed by space/end, and on blank lines.
fn sentences(s: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == '.' || c == '!' || c == '?' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] as char) == ' ' {
                j += 1;
            }
            let boundary = j >= bytes.len()
                || (bytes[j] as char).is_uppercase()
                || (bytes[j] as char) == '"' || (bytes[j] as char) == '#'
                || (bytes[j] as char) == '-';
            // an abbreviation or a decimal does not end a sentence
            let prev: String = s[start..=i].chars().rev().take(6).collect();
            let abbrev = matches!(prev.to_lowercase().as_str(),
                "mr." | "mrs." | "ms." | "dr." | "prof." | "st." | "vs."
                | "e.g." | "i.e." | "etc." | "jr." | "sr.");
            if boundary && !abbrev {
                if let Some(sent) = s.get(start..j) {
                    if !sent.trim().is_empty() {
                        out.push((start, sent));
                    }
                }
                start = j;
                i = j;
                continue;
            }
        }
        if c == '\n' && i + 1 < bytes.len() && (bytes[i + 1] as char) == '\n' {
            if let Some(sent) = s.get(start..i) {
                if sent.trim().len() > 3 {
                    out.push((start, sent));
                }
            }
            start = i + 2;
        }
        i += 1;
    }
    if let Some(sent) = s.get(start..) {
        if sent.trim().len() > 3 {
            out.push((start, sent));
        }
    }
    out
}

fn is_question(s: &str) -> bool {
    let t = s.trim();
    if t.ends_with('?') {
        return true;
    }
    let first = words_of(t).into_iter().next().unwrap_or_default();
    matches!(first.as_str(), "what" | "who" | "when" | "where" | "why" | "how"
             | "which" | "can" | "could" | "would" | "should" | "do" | "did"
             | "does" | "is" | "are" | "was" | "were" | "will")
        && !t.ends_with('.')
        && words_of(t).len() <= 3
}

fn extract_sentence(sent: &str, said: u64, speaker: u8, out: &mut Vec<Event>) {
    let ws = spans(sent);
    if ws.is_empty() {
        return;
    }
    // Where this sentence starts in the output: a later generic branch stays
    // quiet when an earlier, more specific one already read the sentence
    // ("I changed my phone number, it is now X" is one fact, not two).
    let pushed_at = out.len();
    let date = resolve_date(sent, said);
    let ents = entities(sent);
    let subject = subject_of(&ws, speaker);
    let update_cue = any_word(&ws, &["now", "currently", "nowadays", "anymore",
        "instead", "changed", "switched", "updated", "used", "new"]);
    let negated = any_word(&ws, &["no", "not", "never", "nobody", "none"])
        || find_seq(&ws, &["no", "longer"]).is_some()
        || find_seq(&ws, &["don't"]).is_some()
        || find_seq(&ws, &["dont"]).is_some()
        || find_seq(&ws, &["didn't"]).is_some()
        || find_seq(&ws, &["stopped"]).is_some();
    let mut base = Event::blank(speaker, said);
    base.date = date;
    base.subject = subject.clone();
    base.entities = ents.clone();
    let push = |mut ev: Event, out: &mut Vec<Event>| {
        ev.date = date;
        ev.subject = subject.clone();
        ev.entities = ents.clone();
        if update_cue {
            ev.kind = KIND_UPDATE;
        }
        out.push(ev);
    };

    // -- copular attribute: "my X is Y", "the rent was $1200"
    for cop in ["is", "are", "was", "were", "has", "have", "had"] {
        for i in find_all(&ws, cop) {
            // "there is/are" has no attribute on the left
            if i > 0 && ws[i - 1].0 == "there" {
                continue;
            }
            let attr = norm_attr(clause_before(sent, ws[i].1));
            if attr.is_empty() {
                continue;
            }
            let value = trim_value(clause_after(sent, ws[i].2));
            if value.is_empty() {
                continue;
            }
            let mut ev = base.clone();
            ev.attribute = attr.clone();
            ev.value = value.clone();
            ev.kind = if attr.contains("favorite") || attr.contains("prefer") {
                KIND_PREFERENCE
            } else {
                KIND_ATTRIBUTE
            };
            if negated {
                ev.polarity = -1;
            }
            if let Some((n, unit, _)) = number_info(&value) {
                ev.number = n;
                ev.unit = unit;
            }
            push(ev, out);
        }
    }

    // -- preferences: like / love / prefer / enjoy / hate / dislike
    //
    // A preference is someone's, so the verb only counts when the clause has
    // a subject who can hold it: first person in the user's own turn, second
    // person in the assistant's reply (the assistant talking about the user).
    // "plugins like Video Copilot's Orb" is a comparison, not a preference,
    // and would otherwise fill the profile with advice prose.
    for verb in ["like", "love", "prefer", "enjoy", "adore", "hate",
                 "dislike", "fancy"] {
        for i in find_all(&ws, verb) {
            if i > 0 && matches!(ws[i - 1].0.as_str(), "looks" | "feels"
                | "sounds" | "seems" | "things" | "something" | "anything"
                | "nothing" | "just" | "such" | "more") {
                continue;
            }
            let before = &ws[..i];
            let first = any_word(before, &["i", "i'd", "i've", "i'm", "my",
                                           "we", "our", "me", "mine"]);
            let second = any_word(before, &["you", "your", "yours"]);
            let ok = match speaker {
                SPEAKER_ASSISTANT => second,
                _ => first,
            };
            // "Adobe Premiere Pro, which I enjoy to use": the relative clause
            // describes the noun phrase before it, so that phrase is the value.
            let rel = before.iter().rposition(|w| matches!(w.0.as_str(),
                                                        "which" | "that"))
                .filter(|&w| i - w <= 3)
                .map(|w| {
                    let mut at = w;
                    while at > 0 && matches!(ws[at - 1].0.as_str(),
                        "the" | "a" | "an" | "my" | "our" | "your" | "and"
                        | "but" | "with" | "in" | "on" | "of" | "to") {
                        at -= 1;
                    }
                    let from = at.saturating_sub(5);
                    trim_value(&ws[from..at].iter().map(|w| w.0.clone())
                        .collect::<Vec<_>>().join(" "))
                })
                .filter(|v| !v.is_empty());
            if !ok && rel.is_none() {
                continue;
            }
            let value = rel.unwrap_or_else(
                || trim_value(clause_after(sent, ws[i].2)));
            if value.is_empty() {
                continue;
            }
            let mut ev = base.clone();
            ev.kind = KIND_PREFERENCE;
            ev.attribute = if matches!(verb, "hate" | "dislike") {
                "dislike".into()
            } else {
                "preference".into()
            };
            ev.value = value;
            ev.polarity = if matches!(verb, "hate" | "dislike") || negated {
                -1
            } else {
                1
            };
            push(ev, out);
        }
    }

    // -- states: live in, work at, allergic to, ...
    for (seq, attr) in [
        (&["live", "in"][..], "city"),
        (&["lives", "in"][..], "city"),
        (&["moved", "to"][..], "city"),
        (&["moving", "to"][..], "city"),
        (&["work", "at"][..], "workplace"),
        (&["works", "at"][..], "workplace"),
        (&["work", "for"][..], "employer"),
        (&["works", "for"][..], "employer"),
        (&["allergic", "to"][..], "allergy"),
        (&["born", "in"][..], "birthplace"),
        (&["based", "in"][..], "city"),
        (&["study", "at"][..], "school"),
        (&["studies", "at"][..], "school"),
        (&["going", "to"][..], "destination"),
        (&["went", "to"][..], "destination"),
        (&["travel", "to"][..], "destination"),
    ] {
        if let Some(i) = find_seq(&ws, seq) {
            let value = trim_value(clause_after(sent, ws[i + seq.len() - 1].2));
            if value.is_empty() {
                continue;
            }
            let mut ev = base.clone();
            ev.kind = KIND_STATE;
            ev.attribute = attr.into();
            ev.value = value;
            if negated {
                ev.polarity = -1;
            }
            push(ev, out);
        }
    }

    // -- possession with a name: "I have a cat named Whiskers"
    if let Some(i) = find_word(&ws, "named") {
        let mut j = i;
        while j > 0 && !matches!(ws[j - 1].0.as_str(), "a" | "an" | "the" | "my") {
            j -= 1;
        }
        let thing = norm_attr(&ws[j..i].iter().map(|w| w.0.clone())
            .collect::<Vec<_>>().join(" "));
        let value = trim_value(clause_after(sent, ws[i].2));
        if !thing.is_empty() && !value.is_empty() {
            let mut ev = base.clone();
            ev.kind = KIND_ATTRIBUTE;
            ev.attribute = thing;
            ev.value = value;
            push(ev, out);
        }
    }

    // -- recurrence: "every Sunday", "every other week", "twice a week"
    let recurrence = find_word(&ws, "every").or_else(|| find_word(&ws, "each"))
        .map(|i| (i, trim_value(clause_after(sent, ws[i].1))))
        .or_else(|| find_word(&ws, "twice").map(|i| (i, format!(
            "twice {}", trim_value(clause_after(sent, ws[i].2))))))
        .or_else(|| find_word(&ws, "once").map(|i| (i, format!(
            "once {}", trim_value(clause_after(sent, ws[i].2))))))
        .or_else(|| first_word(&ws, &["daily", "weekly", "monthly", "yearly"])
            .map(|i| (i, ws[i].0.clone())));
    if let Some((i, value)) = recurrence {
        if !value.is_empty() && !value.contains('?') {
            let before = clause_before(sent, ws[i].1);
            // drop the subject and its verb: "I play tennis with friends"
            // keeps "play tennis with friends" as the attribute
            let mut ev = base.clone();
            ev.kind = KIND_RECURRENCE;
            ev.attribute = norm_attr(before);
            if ev.attribute.is_empty() {
                ev.attribute = "routine".into();
            }
            ev.value = value;
            push(ev, out);
        }
    }

    // -- numeric facts: money, duration, count
    if let Some((n, unit, surface)) = number_info(sent) {
        let kind = if MONEY_UNITS.contains(&unit.as_str()) {
            KIND_MONEY
        } else if TIME_UNITS.contains(&unit.as_str()) {
            KIND_DURATION
        } else if !unit.is_empty() {
            KIND_COUNT
        } else {
            KIND_COUNT
        };
        // The attribute of a number is what the sentence says it belongs to:
        // the nearest copula's attribute, else the noun right before it, else
        // the sentence subject.
        let mut attr = String::new();
        // "I spent $30 on dinner", "a bicycle for $450": the object after the
        // amount names what the number belongs to better than any word before.
        let npos = ws.iter().position(|w| {
            parse_num(&w.0).is_some() || num_word(&w.0).is_some()
        });
        if let Some(np) = npos {
            for j in np + 1..ws.len().min(np + 5) {
                if matches!(ws[j].0.as_str(), "on" | "for" | "at" | "in"
                    | "of" | "toward" | "towards" | "into")
                {
                    let obj = norm_attr(&ws[j + 1..ws.len().min(j + 5)]
                        .iter().map(|w| w.0.clone())
                        .take_while(|w| !matches!(w.as_str(),
                            "and" | "but" | "last" | "next" | "this" | "yesterday"
                            | "today" | "tomorrow" | "ago" | "later"))
                        .collect::<Vec<_>>().join(" "));
                    if !obj.is_empty() {
                        attr = obj;
                    }
                    break;
                }
            }
        }
        for cop in ["is", "are", "was", "were", "cost", "costs", "took", "takes"] {
            if attr.is_empty() {
                if let Some(i) = find_word(&ws, cop) {
                    attr = norm_attr(clause_before(sent, ws[i].1));
                    if !attr.is_empty() {
                        break;
                    }
                }
            }
        }
        if attr.is_empty() {
            let nw = ws.iter().position(|w| {
                parse_num(&w.0).is_some() || num_word(&w.0).is_some()
            }).unwrap_or(0);
            let mut j = nw;
            while j > 0 && matches!(ws[j - 1].0.as_str(),
                "for" | "of" | "at" | "on" | "in" | "with" | "to" | "by"
                | "about" | "around" | "under" | "over" | "cost" | "costs"
                | "paid" | "spent" | "spend" | "worth" | "only" | "just") {
                j -= 1;
            }
            if j > 0 {
                attr = norm_attr(&ws[j - 1].0);
            }
        }
        if attr.is_empty() {
            attr = base.subject.clone();
        }
        if !attr.is_empty() {
            let mut ev = base.clone();
            ev.kind = kind;
            ev.attribute = attr;
            ev.value = surface;
            ev.number = n;
            ev.unit = unit;
            push(ev, out);
        }
    }

    // -- first-person past events: "I visited Boston", "I attended a wedding"
    if out.len() > pushed_at {
        return;
    }
    if let Some(i) = find_word(&ws, "i") {
        for j in i + 1..ws.len() {
            let w = ws[j].0.as_str();
            if matches!(w, "am" | "was" | "have" | "had" | "has" | "will"
                        | "would" | "can" | "could" | "should" | "may"
                        | "might" | "must" | "do" | "did" | "does" | "just"
                        | "also" | "really" | "actually" | "finally"
                        | "recently" | "then" | "still" | "already") {
                continue;
            }
            if let Some(lemma) = past_verb(w) {
                let obj = trim_value(clause_after(sent, ws[j].2));
                if obj.is_empty() {
                    break;
                }
                let head = head_noun(&obj);
                let mut ev = base.clone();
                ev.kind = KIND_EVENT;
                ev.attribute = if head.is_empty() {
                    lemma
                } else {
                    format!("{lemma} {head}")
                };
                ev.value = obj;
                push(ev, out);
                break;
            }
            // a non-verb word right after "I" means this is not a verb phrase
            if j > i + 1 {
                break;
            }
        }
    }
}

fn head_noun(obj: &str) -> String {
    let ws = words_of(obj);
    let mut out = Vec::new();
    for w in ws {
        if qa_stop(&w) || matches!(w.as_str(), "that" | "about" | "from") {
            if out.is_empty() {
                continue;
            }
            break;
        }
        if !w.chars().next().map(|c| c.is_alphanumeric()).unwrap_or(false) {
            continue;
        }
        out.push(w);
        if out.len() >= 2 {
            break;
        }
    }
    out.join(" ")
}

fn past_verb(w: &str) -> Option<String> {
    const IRREGULAR: &[(&str, &str)] = &[
        ("went", "go"), ("got", "get"), ("bought", "buy"), ("ran", "run"),
        ("saw", "see"), ("made", "make"), ("took", "take"), ("ate", "eat"),
        ("met", "meet"), ("read", "read"), ("paid", "pay"), ("sold", "sell"),
        ("won", "win"), ("lost", "lose"), ("left", "leave"), ("moved", "move"),
        ("visited", "visit"), ("attended", "attend"), ("traveled", "travel"),
        ("travelled", "travel"), ("started", "start"), ("finished", "finish"),
        ("joined", "join"), ("adopted", "adopt"), ("booked", "book"),
        ("cancelled", "cancel"), ("canceled", "cancel"), ("changed", "change"),
        ("switched", "switch"), ("upgraded", "upgrade"), ("ordered", "order"),
        ("returned", "return"), ("spent", "spend"), ("saved", "save"),
        ("earned", "earn"), ("found", "find"), ("gave", "give"),
        ("told", "tell"), ("felt", "feel"),
    ];
    if let Some((_, lemma)) = IRREGULAR.iter().find(|(k, _)| *k == w) {
        return Some((*lemma).to_string());
    }
    if w.len() > 3 && w.ends_with("ed") && w.chars().all(|c| c.is_alphabetic()) {
        // "played" -> "play", "visited" -> "visit"
        let base = w.trim_end_matches("ed");
        if base.ends_with('i') {
            return Some(match base {
                "stud" => "study".to_string(),
                "tri" => "try".to_string(),
                _ => "do".to_string(),
            });
        }
        if base.len() >= 2 {
            return Some(base.to_string());
        }
    }
    None
}

fn resolve_date(sent: &str, said: u64) -> u64 {
    if let Some(d) = extract_dates(sent).first() {
        if let Ok(v) = d.parse::<u64>() {
            return v;
        }
    }
    if let Some(d) = lang::month_dates(sent).first() {
        if let Ok(v) = d.parse::<u64>() {
            return v;
        }
    }
    if said == 0 {
        return 0;
    }
    let ws = spans(&sent.to_lowercase());
    // yesterday / today / tomorrow
    for (w, _, _) in &ws {
        match w.as_str() {
            "yesterday" => return add_days(said, -1),
            "today" | "tonight" => return said,
            "tomorrow" => return add_days(said, 1),
            _ => {}
        }
    }
    // N days/weeks/months/years ago | in N days | N days later
    for i in 0..ws.len() {
        let Some(n) = parse_num(&ws[i].0).or_else(|| num_word(&ws[i].0)) else {
            continue;
        };
        if let Some(next) = ws.get(i + 1) {
            if let Some(unit) = unit_of(&next.0) {
                let ago = ws.get(i + 2).map(|w| w.0 == "ago").unwrap_or(false)
                    || ws.get(i + 2).map(|w| w.0 == "earlier").unwrap_or(false);
                let later = ws.get(i + 2).map(|w| w.0 == "later").unwrap_or(false)
                    || (i > 0 && ws[i - 1].0 == "in");
                if ago || later {
                    let n = n as i64;
                    let signed = if ago { -n } else { n };
                    return match unit {
                        "week" => add_days(said, signed * 7),
                        "month" => add_months(said, signed),
                        "year" => add_months(said, signed * 12),
                        "day" => add_days(said, signed),
                        _ => said,
                    };
                }
            }
        }
    }
    // last/next/this <weekday|week|month|year>
    for i in 0..ws.len() {
        let dir = match ws[i].0.as_str() {
            "last" => -1i64,
            "next" => 1,
            "this" => 0,
            _ => continue,
        };
        let Some(target) = ws.get(i + 1) else { continue };
        if let Some(wd) = weekday_number(&target.0) {
            let cur = weekday(said);
            let delta = match dir {
                -1 => -(if cur == wd { 7 } else { ((cur + 7 - wd) % 7) as i64 }),
                1 => {
                    let d = ((wd + 7 - cur) % 7) as i64;
                    if d == 0 { 7 } else { d }
                }
                _ => ((wd + 7 - cur) % 7) as i64,
            };
            return add_days(said, delta);
        }
        match target.0.as_str() {
            "week" => return add_days(said, dir * 7),
            "month" => return add_months(said, dir),
            "year" => return add_months(said, dir * 12),
            _ => {}
        }
    }
    // bare weekday: the next one at or after the turn date
    for w in &ws {
        if let Some(wd) = weekday_number(&w.0) {
            let cur = weekday(said);
            let d = ((wd + 7 - cur) % 7) as i64;
            return add_days(said, d);
        }
    }
    said
}

// ---------------------------------------------------------------- binary

struct W {
    buf: Vec<u8>,
}

impl W {
    fn new() -> W {
        W { buf: Vec::new() }
    }
    fn u8v(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u32v(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64v(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f64v(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn strv(&mut self, s: &str) {
        self.u32v(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
}

struct R<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> R<'a> {
    fn new(buf: &'a [u8]) -> R<'a> {
        R { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err("events file truncated".into());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn bytes(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        self.take(n)
    }
    fn u8v(&mut self) -> std::result::Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32v(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64v(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64v(&mut self) -> std::result::Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn strv(&mut self) -> std::result::Result<String, String> {
        let n = self.u32v()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

// ---------------------------------------------------------------- archive

/// Identity of the archive contents an event index was built from: every
/// latest document's id/version/len/fingerprint/isolation fields plus the
/// archive epoch. An ingest changes it, so a saved index can never answer
/// for documents it did not read.
fn archive_key(arch: &Archive) -> u64 {
    let mut docs = arch.latest_docs();
    docs.sort_by(|a, b| a.id.cmp(&b.id).then(a.version.cmp(&b.version)));
    let mut h = crate::fnv_hash(archive_epoch(arch).as_bytes());
    for d in &docs {
        crate::fnv_update(&mut h, d.id.as_bytes());
        crate::fnv_update(&mut h, &d.version.to_le_bytes());
        crate::fnv_update(&mut h, &d.len.to_le_bytes());
        crate::fnv_update(&mut h, &d.fingerprint.to_le_bytes());
        crate::fnv_update(&mut h, d.collection.as_bytes());
        crate::fnv_update(&mut h, d.owner.as_bytes());
        crate::fnv_update(&mut h, d.tags.join(",").as_bytes());
        crate::fnv_update(&mut h, &[d.kind]);
    }
    h
}

fn archive_epoch(arch: &Archive) -> String {
    crate::read_cfg_epoch(&arch.root)
}

impl Archive {
    /// In-memory event index for this archive, built once and invalidated by
    /// an ingest (the archive key changes). The saved copy under
    /// `index/events.bin` is reused only when it was built for exactly these
    /// documents.
    pub fn events_index(&self) -> Result<Arc<EventIndex>> {
        let key = archive_key(self);
        if let Ok(guard) = self.events_cache.lock() {
            if let Some((k, idx)) = guard.as_ref() {
                if *k == key {
                    return Ok(idx.clone());
                }
            }
        }
        let path = self.root.join(crate::INDEX_DIR).join(EVENTS_FILE);
        if let Ok(buf) = std::fs::read(&path) {
            if let Some(idx) = EventIndex::deserialize(&buf, key) {
                let idx = Arc::new(idx);
                if let Ok(mut guard) = self.events_cache.lock() {
                    *guard = Some((key, idx.clone()));
                }
                return Ok(idx);
            }
        }
        let idx = Arc::new(EventIndex::build(self)?);
        let _ = std::fs::create_dir_all(self.root.join(crate::INDEX_DIR));
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, idx.serialize()).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
        if let Ok(mut guard) = self.events_cache.lock() {
            *guard = Some((key, idx.clone()));
        }
        Ok(idx)
    }

    /// Event-memory verdict on a candidate answer (see `EventIndex::check`).
    pub fn check_answer(&self, text: &str, answer: &str, scope: &QueryScope,
                        as_of: u64) -> Result<Check> {
        let idx = self.events_index()?;
        let mut qa = Question::parse(text);
        qa.as_of = as_of;
        Ok(idx.check(&qa, answer, scope))
    }

    /// Event-memory query: `op` is search/profile/aggregate/timeline.
    pub fn events(&self, op: &str, text: &str, k: usize, scope: &QueryScope,
                  as_of: u64) -> Result<EventReply> {
        let idx = self.events_index()?;
        Ok(idx.query(text, op, k.max(1), scope, as_of))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IngestBlob, IngestOptions};

    fn tmpdir(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rebar-events-test-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn archive_with(docs: &[(&str, &str)]) -> Archive {
        let root = tmpdir(&docs.iter().map(|d| d.0).collect::<Vec<_>>().join("-"));
        let mut arch = Archive::create(&root).unwrap();
        let items: Vec<IngestBlob> = docs.iter().map(|(id, text)| IngestBlob {
            doc_id: (*id).to_string(), data: text.as_bytes().to_vec(),
            opts: IngestOptions::default(),
        }).collect();
        arch.ingest_blobs(items).unwrap();
        arch
    }

    const SESSION: &str = "# Session s1 - 2023/04/10 (Mon) 23:07\n\n\
## 00 User (2023/04/10 (Mon) 23:07)\n\n\
I live in Berlin and my favorite ice cream flavor is mint chip.\n\n\
## 01 Assistant (2023/04/10 (Mon) 23:07)\n\n\
Noted - you live in Berlin. Your commute is 30 minutes.\n\n\
## 02 User (2023/04/10 (Mon) 23:07)\n\n\
I bought a bicycle for $450 last week.\n\n";

    #[test]
    fn clause_before_survives_case_folding_that_changes_byte_length() {
        // 'İ' is two bytes but lowercases to three ("i" + combining dot), so
        // an offset taken from a stale lowercase copy runs past the original
        // string after the first cut. This exact shape panicked before the
        // lowercase copy was rebuilt per cut.
        let s = "İİİİİİİİİİ and my a but my b";
        assert_eq!(clause_before(s, s.len()), "my b");
    }

    #[test]
    fn extracts_attributes_preferences_and_money() {
        let arch = archive_with(&[("s1", SESSION)]);
        let idx = arch.events_index().unwrap();
        assert!(idx.len() >= 4, "{:?}", idx.events);
        let attr = |name: &str| idx.events.iter()
            .find(|e| e.attribute.contains(name)).cloned();
        let city = attr("city").expect("city event");
        assert_eq!(city.value, "Berlin");
        assert_eq!(city.said, 20230410);
        assert_eq!(city.speaker, SPEAKER_USER);
        let fav = attr("favorite ice cream flavor").expect("preference event");
        assert_eq!(fav.value, "mint chip");
        assert_eq!(fav.kind, KIND_PREFERENCE);
        let money = idx.events.iter().find(|e| e.unit == "usd")
            .expect("money event");
        assert_eq!(money.number, 450.0);
        // "last week" resolved against the turn date
        assert_eq!(money.date, add_days(20230410, -7));
    }

    #[test]
    fn latest_value_wins_a_profile() {
        let text = "# Session s2 - 2023/05/01 (Mon) 10:00\n\n\
## 00 User (2023/05/01 (Mon) 10:00)\n\n\
My phone number is 555-0100.\n\n\
## 01 User (2023/05/02 (Tue) 10:00)\n\n\
I changed my phone number, it is now 555-0199.\n\n";
        let arch = archive_with(&[("s2", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("what is my phone number now");
        let groups = idx.profile(&q, &QueryScope::default(), 20);
        let g = groups.iter().find(|g| g.attribute.contains("phone"))
            .expect("phone group");
        assert!(g.latest.contains("555-0199"), "{:?}", g.latest);
    }

    #[test]
    fn scope_isolates_owners_and_documents() {
        let root = tmpdir("scope");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest_blobs(vec![
            IngestBlob { doc_id: "alice".into(),
                data: b"# S - 2023/01/01\n\n## 00 User (2023/01/01)\n\nMy car is a Volvo.\n".to_vec(),
                opts: IngestOptions { owner: "alice".into(), ..Default::default() } },
            IngestBlob { doc_id: "bob".into(),
                data: b"# S - 2023/01/01\n\n## 00 User (2023/01/01)\n\nMy car is a Saab.\n".to_vec(),
                opts: IngestOptions { owner: "bob".into(), ..Default::default() } },
        ]).unwrap();
        let idx = arch.events_index().unwrap();
        let q = Question::parse("what is my car");
        let mut scope = QueryScope::default();
        scope.owners = vec!["alice".into()];
        let hits = idx.search(&q, &scope, 10);
        assert!(!hits.is_empty());
        for (_, id) in hits {
            assert_eq!(idx.events[id as usize].doc_id, "alice");
        }
        scope.owners = vec!["bob".into()];
        for (_, id) in idx.search(&q, &scope, 10) {
            assert_eq!(idx.events[id as usize].doc_id, "bob");
        }
    }

    #[test]
    fn persisted_index_survives_reopen_and_invalidates_on_ingest() {
        let root = tmpdir("persist");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest_blobs(vec![IngestBlob { doc_id: "p".into(),
            data: b"# S - 2023/01/01\n\n## 00 User (2023/01/01)\n\nMy dog is Rex.\n".to_vec(),
            opts: IngestOptions::default() }]).unwrap();
        let first = arch.events_index().unwrap();
        drop(arch);
        let arch = Archive::open(&root).unwrap();
        let again = arch.events_index().unwrap();
        assert_eq!(first.key, again.key);
        assert_eq!(first.len(), again.len());
        // an ingest changes the key, so the saved index is not reused
        let mut arch = Archive::open(&root).unwrap();
        arch.ingest_blobs(vec![IngestBlob { doc_id: "q".into(),
            data: b"# S - 2023/01/01\n\n## 00 User (2023/01/01)\n\nMy cat is Mia.\n".to_vec(),
            opts: IngestOptions::default() }]).unwrap();
        let third = arch.events_index().unwrap();
        assert_ne!(first.key, third.key);
        assert!(third.len() > first.len());
    }

    #[test]
    fn a_sidecar_from_another_version_is_rebuilt_not_trusted() {
        let root = tmpdir("version");
        let mut arch = Archive::create(&root).unwrap();
        arch.ingest_blobs(vec![IngestBlob { doc_id: "v".into(),
            data: b"# S - 2023/01/01\n\n## 00 User (2023/01/01)\n\nMy dog is Rex.\n".to_vec(),
            opts: IngestOptions::default() }]).unwrap();
        let first = arch.events_index().unwrap();
        drop(arch);
        let path = root.join(crate::INDEX_DIR).join(EVENTS_FILE);
        // Same magic, a future schema version: decode must refuse, and the
        // caller must rebuild from the archive instead of half-reading it.
        let mut bad = b"RBEVENT1".to_vec();
        bad.extend_from_slice(&999u32.to_le_bytes());
        bad.extend_from_slice(&first.key.to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        let arch = Archive::open(&root).unwrap();
        let again = arch.events_index().unwrap();
        assert_eq!(again.key, first.key);
        assert_eq!(again.len(), first.len());
        assert!(again.len() > 0);
    }

    #[test]
    fn conflicts_op_reports_only_same_instant_disagreement() {
        let text = "# Session s10 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
My phone number is 555-0100.\n\n\
## 01 User (2023/06/01 (Thu))\n\n\
My phone number is 555-0199.\n\n";
        let arch = archive_with(&[("s10", text)]);
        let idx = arch.events_index().unwrap();
        // A clean supersession is not a conflict.
        let rep = idx.query("my phone number", "conflicts", 10,
                            &QueryScope::default(), 0);
        assert!(rep.groups.is_empty(), "{:?}", rep.groups);
        // Two values at one instant are.
        let text = "# Session s11 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
My rent is 1200.\n\n\
## 01 User (2023/05/01 (Mon))\n\n\
My rent is 1300.\n\n";
        let arch = archive_with(&[("s11", text)]);
        let idx = arch.events_index().unwrap();
        let rep = idx.query("my rent", "conflicts", 10,
                            &QueryScope::default(), 0);
        assert_eq!(rep.groups.len(), 1, "{:?}", rep.groups);
        assert_eq!(rep.groups[0].contested.len(), 2);
    }

    #[test]
    fn check_prefers_the_newer_value() {
        let text = "# Session s4 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
My rent is 1200.\n\n\
## 01 User (2023/06/01 (Thu))\n\n\
My rent is now 1300.\n\n";
        let arch = archive_with(&[("s4", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("what is my rent now");
        let scope = QueryScope::default();
        let c = idx.check(&q, "1200", &scope);
        assert!(!c.ok, "{c:?}");
        assert_eq!(c.better.as_ref().map(|b| b.value.as_str()), Some("1300"));
        assert!(!c.refs.is_empty());
        let c = idx.check(&q, "1300", &scope);
        assert!(c.ok, "{c:?}");
    }

    #[test]
    fn check_rejects_a_question_as_an_answer() {
        let arch = archive_with(&[("s5", SESSION)]);
        let idx = arch.events_index().unwrap();
        let c = idx.check(&Question::parse("where do I live"), 
                          "Do you have any suggestions?", &QueryScope::default());
        assert!(!c.ok);
        assert_eq!(c.reason, "answer is a question");
    }

    #[test]
    fn check_recomputes_an_aggregate() {
        let text = "# Session s6 - 2023/06/01 (Thu)\n\n\
## 00 User (2023/06/01 (Thu))\n\n\
I spent $30 on dinner.\n\n\
## 01 User (2023/06/02 (Fri))\n\n\
I spent $45 on dinner.\n\n";
        let arch = archive_with(&[("s6", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("how much did I spend in total on dinner");
        let c = idx.check(&q, "60", &QueryScope::default());
        assert!(!c.ok, "{c:?}");
        assert_eq!(c.better.as_ref().map(|b| b.value.as_str()), Some("75"));
    }

    #[test]
    fn check_reconciles_a_number_with_the_remembered_latest() {
        let text = "# Session s12 - 2023/05/21 (Sun)\n\n\
## 00 User (2023/05/21 (Sun))\n\n\
I've lost 10 pounds since I started going to the gym.\n\n";
        let arch = archive_with(&[("s12", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("how much weight have I lost");
        let c = idx.check(&q, "15 pounds", &QueryScope::default());
        assert!(!c.ok, "{c:?}");
        assert!(c.better.as_ref().map(|b| b.value.contains("10")).unwrap_or(false),
                "{c:?}");
    }

    #[test]
    fn claims_are_newest_first_and_deduped() {
        let text = "# Session s7 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
I love hiking.\n\n\
## 01 User (2023/06/01 (Thu))\n\n\
I love hiking.\n\n\
## 02 User (2023/06/02 (Fri))\n\n\
My car is a Volvo.\n\n";
        let arch = archive_with(&[("s7", text)]);
        let idx = arch.events_index().unwrap();
        let claims = idx.claims(&QueryScope::default(), 10, 0);
        assert_eq!(claims.iter().filter(|e| e.value == "hiking").count(), 1,
                   "{claims:?}");
        assert_eq!(claims.first().map(|e| e.value.as_str()), Some("a Volvo"),
                   "{claims:?}");
        // as-of before the car statement sees only the older claim
        let claims = idx.claims(&QueryScope::default(), 10, 20230515);
        assert!(claims.iter().all(|e| e.when() <= 20230515), "{claims:?}");
    }

    #[test]
    fn intervals_close_when_a_value_is_superseded() {
        let text = "# Session s8 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
My phone number is 555-0100.\n\n\
## 01 User (2023/06/01 (Thu))\n\n\
I changed my phone number, it is now 555-0199.\n\n";
        let arch = archive_with(&[("s8", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("my phone number");
        let groups = idx.profile(&q, &QueryScope::default(), 20);
        let g = groups.iter().find(|g| g.attribute.contains("phone"))
            .expect("phone group");
        assert!(g.intervals.len() >= 2, "{:?}", g.intervals);
        let old = &g.intervals[0];
        assert!(old.0.contains("555-0100"));
        assert_eq!(old.2, 20230601);
        assert_eq!(g.intervals.last().unwrap().2, 0);
    }

    #[test]
    fn same_instant_values_are_contested_not_silently_ordered() {
        let text = "# Session s9 - 2023/05/01 (Mon)\n\n\
## 00 User (2023/05/01 (Mon))\n\n\
My rent is 1200.\n\n\
## 01 User (2023/05/01 (Mon))\n\n\
My rent is 1300.\n\n";
        let arch = archive_with(&[("s9", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("my rent");
        let groups = idx.profile(&q, &QueryScope::default(), 20);
        let g = groups.iter().find(|g| g.attribute.contains("rent"))
            .expect("rent group");
        // The ledge keeps both values open at one instant: the read side gets
        // a contested pair, never a coin-flip "latest".
        assert_eq!(g.contested.len(), 2, "{g:?}");
        assert!(g.intervals.iter().filter(|i| i.2 == 0).count() >= 2,
                "{:?}", g.intervals);
    }

    #[test]
    fn date_arithmetic_crosses_month_and_year() {
        assert_eq!(days_between(20230101, 20230201), Some(31));
        assert_eq!(days_between(20231231, 20240101), Some(1));
        assert_eq!(add_days(20231231, 1), 20240101);
        assert_eq!(add_months(20240131, 1), 20240229);
        assert_eq!(weekday(20230410), 1); // Monday
        assert_eq!(ymd_int(2023, 4, 10), 20230410);
        assert_eq!(split_ymd(20230410), (2023, 4, 10));
    }

    #[test]
    fn aggregate_counts_and_sums() {
        let text = "# Session s3 - 2023/06/01 (Thu)\n\n\
## 00 User (2023/06/01 (Thu))\n\n\
I spent $30 on dinner.\n\n\
## 01 User (2023/06/02 (Fri))\n\n\
I spent $45 on dinner.\n\n";
        let arch = archive_with(&[("s3", text)]);
        let idx = arch.events_index().unwrap();
        let q = Question::parse("how much did I spend in total on dinner");
        let hint = idx.aggregate(&q, &QueryScope::default()).expect("sum");
        assert_eq!(hint.kind, "sum");
        assert_eq!(hint.value, "75");
        let q = Question::parse("how many times did I spend on dinner");
        let hint = idx.aggregate(&q, &QueryScope::default()).expect("count");
        assert_eq!(hint.kind, "count");
    }
}
