//! Span/token extraction helpers for the binder: tokenisation,
//! ctl-compatible date/time parsing, and text-span strategies.
//! Split from bind.rs (see docs/phase2-rust-binding-plan.md).
use super::Ctx;
use serde_json::Value;
use std::sync::OnceLock;

// ---------- token helpers (mirror mcp_client._split_words/_stem) ----------

pub(super) fn split_words(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let boundary = |i: usize, chars: &[char]| -> bool {
        if i == 0 || i >= chars.len() {
            return false;
        }
        let (prev, c) = (chars[i - 1], chars[i]);
        (prev.is_ascii_lowercase() || prev.is_ascii_digit()) && c.is_ascii_uppercase()
            || prev.is_ascii_uppercase()
                && c.is_ascii_uppercase()
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_lowercase()
    };
    for (i, &c) in chars.iter().enumerate() {
        if boundary(i, &chars) && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        if c.is_ascii_alphanumeric() {
            cur.push(c.to_ascii_lowercase());
        } else if c == '.'
            && !cur.is_empty()
            && chars.get(i + 1).is_some_and(|n| n.is_ascii_alphanumeric())
        {
            // A dot between alphanumerics belongs to the token: "cs.AI",
            // "v1.2.3" and "example.com" are one identifier, not a prefix
            // plus a second word that another argument can steal.
            cur.push('.');
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

pub(super) fn stem(w: &str) -> String {
    if w.len() >= 5 && w.ends_with("ies") {
        let mut s = w[..w.len() - 3].to_string();
        s.push('y');
        return s;
    }
    if w.len() >= 5 && w.ends_with('s') && !w.ends_with("ss") {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

pub(super) const STOP: &[&str] = &[
    "a", "an", "the", "and", "or", "of", "to", "for", "with", "about", "on", "in",
    "at", "by", "from", "is", "are", "be", "been", "was", "were", "do", "does",
    "did", "please", "can", "could", "would", "should", "will", "you", "your",
    "my", "me", "i", "it", "its", "this", "that", "these", "those", "there",
    "here", "what", "which", "who", "whom", "when", "where", "why", "how",
    "some", "any", "all", "just", "also", "very",
];

pub(super) fn ascii_lower(s: &str) -> String {
    // ASCII-only case folding: multibyte sequences pass through
    // untouched, so byte positions stay aligned with the original
    // text. (Unicode to_lowercase can change byte lengths and would
    // misalign every span computed on the lowered copy.)
    let bytes: Vec<u8> = s.bytes().map(|b| b.to_ascii_lowercase()).collect();
    String::from_utf8(bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

pub(super) fn stem_tokens(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in split_words(s) {
        if w.len() >= 3 && !STOP.contains(&w.as_str()) {
            let st = stem(&w);
            if !out.contains(&st) {
                out.push(st);
            }
        }
    }
    out
}

pub(super) fn trigrams<'a>(s: &'a str) -> Vec<&'a str> {
    if s.len() < 3 {
        return vec![s];
    }
    s.as_bytes()
        .windows(3)
        .map(|w| std::str::from_utf8(w).unwrap_or(""))
        .collect()
}

pub(super) fn dice(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let (ta, tb) = (trigrams(a), trigrams(b));
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let mut inter = 0usize;
    for x in &ta {
        if tb.contains(x) {
            inter += 1;
        }
    }
    2.0 * inter as f32 / (ta.len() + tb.len()) as f32
}

/// Word-boundary occurrences of `word` (already lowercase) in `lower`.
///
/// A dot between alphanumerics counts as part of the word, so "cs" no longer
/// matches inside "cs.AI", "1" inside "v1.2" or "example" inside
/// "example.com": a dotted identifier is matched whole or not at all.
pub(super) fn find_word(lower: &str, word: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if word.is_empty() {
        return out;
    }
    let bytes = lower.as_bytes();
    let wb = word.as_bytes();
    let word_char = |i: usize| -> bool {
        let b = bytes[i];
        b.is_ascii_alphanumeric()
            || b == b'_'
            || (b == b'.'
                && i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_alphanumeric()
                && bytes[i + 1].is_ascii_alphanumeric())
    };
    let mut i = 0usize;
    while i + wb.len() <= bytes.len() {
        if &bytes[i..i + wb.len()] == wb {
            let before_ok = i == 0 || !word_char(i - 1);
            let j = i + wb.len();
            let after_ok = j >= bytes.len() || !word_char(j);
            if before_ok && after_ok {
                out.push((i, j));
            }
        }
        i += 1;
    }
    out
}

/// Whether a byte span sits inside a `[ ... ]` literal.
pub(super) fn in_brackets(text: &str, span: (usize, usize)) -> bool {
    let head = &text[..span.0.min(text.len())];
    let Some(open) = head.rfind('[') else {
        return false;
    };
    if head[open..].rfind(']').is_some() {
        return false;
    }
    text[span.1.min(text.len())..].contains(']')
}

pub(super) fn edit_le1(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let (la, lb) = (a.len() as i64, b.len() as i64);
    if (la - lb).abs() > 1 {
        return false;
    }
    let mut prev: Vec<i64> = (0..=lb).collect();
    for i in 1..=la {
        let mut cur = vec![i];
        for j in 1..=lb {
            let cost = if a[(i - 1) as usize] == b[(j - 1) as usize] { 0 } else { 1 };
            cur.push((prev[j as usize] + 1)
                .min(cur[(j - 1) as usize] + 1)
                .min(prev[(j - 1) as usize] + cost));
        }
        if *cur.iter().min().unwrap() > 1 {
            return false;
        }
        prev = cur;
    }
    prev[lb as usize] <= 1
}

// ---------- date/time (mirror core_py/extraction ex_date/ex_time) ----------

pub(super) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let ya = if m <= 2 { y - 1 } else { y };
    let era = if ya >= 0 { ya } else { ya - 399 } / 400;
    let yoe = ya - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub(super) fn civil_from_days(z: i64) -> (i64, i64, i64) {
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

pub(super) fn valid_date(y: i64, m: i64, d: i64) -> bool {
    if !(1..=12).contains(&m) || d < 1 {
        return false;
    }
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let dim = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    d <= dim[(m - 1) as usize]
}

pub(super) fn weekday_mon0(y: i64, m: i64, d: i64) -> i64 {
    (days_from_civil(y, m, d) + 3).rem_euclid(7)
}

pub(super) fn fmt_date(y: i64, m: i64, d: i64) -> String {
    format!("{:04}-{:02}-{:02}", y, m, d)
}

pub(super) const WEEKDAYS: [&str; 7] = [
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
];

macro_rules! re_accessor {
    ($name:ident, $pat:expr) => {
        pub(super) fn $name() -> &'static regex::Regex {
            static CELL: OnceLock<regex::Regex> = OnceLock::new();
            CELL.get_or_init(|| regex::Regex::new($pat).unwrap())
        }
    };
}

re_accessor!(re_num, r"-?\b\d+(?:\.\d+)?\b");
re_accessor!(re_money, r"(?i)\$\s*(\d+(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks)\b");
re_accessor!(re_email, r"[\w.+-]+@[\w-]+\.[\w.]+");
re_accessor!(re_url, r#"https?://[^\s'"<>]+"#);
re_accessor!(re_iso, r"\b(20\d{2}-\d{2}-\d{2})\b");
re_accessor!(re_numdate, r"\b(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\b");
re_accessor!(re_time, r"(?i)\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}|noon)\b");
re_accessor!(re_quoted, r#"["'“”`]([^"'“”`]{1,80})["'“”`]"#);
re_accessor!(re_pathish, r#"(?:^|[\s"'(])([~./][\w./-]{2,})"#);
re_accessor!(re_glob, r#"(?:^|[\s"'(])((?:\*\*/)?[^\s,;'"]*[*?][^\s,;'"]*)"#);
re_accessor!(re_repoish, r"\b([\w.-]+/[\w.-]+)\b");
re_accessor!(re_between, r"(?i)between\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)");
re_accessor!(re_expr, r"\d[\d\s+\-*/().]*\d|\d");
re_accessor!(re_proper, r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)?");
re_accessor!(re_item_sep, r"(?i)\s*(?:,|;|\band\b|\bor\b)\s*");
re_accessor!(re_paren_group, r"\(([^()]*)\)");
re_accessor!(re_bracket_group, r"\[([^\[\]]*)\]");
re_accessor!(
    re_range_frame,
    // The filler between the frame word and the figure must not eat a
    // minus sign: "between x = -1 and x = 2" is [-1, 2], not [1, 2].
    r"(?i)(?:from|between)\s+[^0-9-]{0,12}(-?\d+(?:\.\d+)?)\s*(?:to|and)\s+[^0-9-]{0,12}(-?\d+(?:\.\d+)?)"
);

pub(super) fn parse_time_str(t: &str) -> Option<String> {
    let t = ascii_lower(t.trim()).replace('.', "");
    if t == "noon" {
        return Some("12:00".to_string());
    }
    let re = regex::Regex::new(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$").unwrap();
    let caps = re.captures(&t)?;
    let mut h: i64 = caps[1].parse().ok()?;
    let mi: i64 = caps.get(2).map(|g| g.as_str()).unwrap_or("00").parse().ok()?;
    if !(0..=59).contains(&mi) {
        return None;
    }
    match caps.get(3).map(|g| g.as_str()) {
        Some(ap) => {
            if !(1..=12).contains(&h) {
                return None;
            }
            if ap == "pm" && h < 12 {
                h += 12;
            }
            if ap == "am" && h == 12 {
                h = 0;
            }
        }
        None => {
            if !(0..=23).contains(&h) {
                return None;
            }
        }
    }
    Some(format!("{:02}:{:02}", h, mi))
}

pub(super) fn date_span(text: &str, today: (i64, i64, i64)) -> Option<(String, (usize, usize))> {
    if let Some(m) = re_iso().find(text) {
        let s = m.as_str();
        let y: i64 = s[0..4].parse().ok()?;
        let mo: i64 = s[5..7].parse().ok()?;
        let d: i64 = s[8..10].parse().ok()?;
        if valid_date(y, mo, d) {
            return Some((s.to_string(), (m.start(), m.end())));
        }
        return None;
    }
    if let Some(caps) = re_numdate().captures(text) {
        let dd: i64 = caps[1].parse().ok()?;
        let mm: i64 = caps[2].parse().ok()?;
        let mut yy: i64 = caps[3].parse().ok()?;
        if yy < 100 {
            yy += 2000;
        }
        if valid_date(yy, mm, dd) {
            let m = caps.get(0).unwrap();
            return Some((fmt_date(yy, mm, dd), (m.start(), m.end())));
        }
        return None;
    }
    let low = ascii_lower(text);
    let (ty, tm, td) = today;
    let base_wd = weekday_mon0(ty, tm, td);
    // next <weekday>: strictly in the future
    {
        let re_next = regex::Regex::new(
            r"\bnext\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        )
        .unwrap();
        if let Some(caps) = re_next.captures(&low) {
            let name = caps.get(1).unwrap().as_str();
            let idx = WEEKDAYS.iter().position(|w| *w == name).unwrap() as i64;
            let mut delta = (idx - base_wd).rem_euclid(7);
            if delta == 0 {
                delta = 7;
            }
            let m = caps.get(0).unwrap();
            let (y, mo, d) = civil_from_days(days_from_civil(ty, tm, td) + delta);
            return Some((fmt_date(y, mo, d), (m.start(), m.end())));
        }
    }
    // plain weekday: this week's occurrence (Mon-Sun containing today)
    for (idx, w) in WEEKDAYS.iter().enumerate() {
        if let Some(sp) = find_word(&low, w).first() {
            let monday = days_from_civil(ty, tm, td) - base_wd;
            let (y, mo, d) = civil_from_days(monday + idx as i64);
            return Some((fmt_date(y, mo, d), *sp));
        }
    }
    for (w, off) in [("today", 0i64), ("tomorrow", 1i64)] {
        if let Some(sp) = find_word(&low, w).first() {
            let (y, mo, d) = civil_from_days(days_from_civil(ty, tm, td) + off);
            return Some((fmt_date(y, mo, d), *sp));
        }
    }
    // slipped weekday: exactly one name within edit distance 1
    for tok_with_span in split_words_with_spans(&low) {
        let tok = &tok_with_span.2;
        if tok.len() >= 4 {
            let near: Vec<&str> = WEEKDAYS
                .iter()
                .filter(|w| edit_le1(tok, w))
                .copied()
                .collect();
            if near.len() == 1 {
                let idx = WEEKDAYS.iter().position(|w| *w == near[0]).unwrap() as i64;
                let monday = days_from_civil(ty, tm, td) - base_wd;
                let (y, mo, d) = civil_from_days(monday + idx);
                return Some((fmt_date(y, mo, d), (tok_with_span.0, tok_with_span.1)));
            }
        }
    }
    None
}

pub(super) fn split_words_with_spans(s: &str) -> Vec<(usize, usize, String)> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut byte_pos = 0usize;
    let starts: Vec<usize> = {
        let mut v = Vec::new();
        let mut p = 0usize;
        for c in s.chars() {
            v.push(p);
            p += c.len_utf8();
        }
        v.push(p);
        v
    };
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() && !cur.is_empty() {
            out.push((byte_pos, starts[i], std::mem::take(&mut cur)));
        }
        if c.is_ascii_alphanumeric() {
            if cur.is_empty() {
                byte_pos = starts[i];
            }
            cur.push(c.to_ascii_lowercase());
        }
    }
    if !cur.is_empty() {
        out.push((byte_pos, s.len(), cur));
    }
    out
}

pub(super) fn time_span(text: &str) -> Option<(String, (usize, usize))> {
    let m = re_time().captures(text)?;
    let whole = m.get(0).unwrap();
    let parsed = parse_time_str(whole.as_str())?;
    Some((parsed, (whole.start(), whole.end())))
}

// ---------- span extraction helpers ----------

pub(super) fn trail_cut(s: &str) -> &str {
    // Mirror _phrase's TRAIL: cut at a clause-edge preposition.
    let low = ascii_lower(s);
    let mut cut: Option<usize> = None;
    for w in [" on ", " in ", " at ", " from ", " to ", " for ", " with ",
              " about ", " by ", " please", " thanks", " and "] {
        if let Some(pos) = low.find(w) {
            if pos >= 2 {
                // The earliest boundary wins, not the first word in this
                // list: "X and Y to Z" ends at "and", even though "to"
                // is tested first and appears later.
                cut = Some(cut.map_or(pos, |c: usize| c.min(pos)));
            }
        }
    }
    if let Some(pos) = cut {
        return s[..pos].trim_end();
    }
    s
}

pub(super) fn span_end(text: &str, from: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        match bytes[i] {
            // A dot ends a sentence, but not a dotted identifier: cs.AI,
            // v1.2.3 and example.com stay in the span as one token.
            b'.' if !(i > from
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_alphanumeric()
                && bytes[i + 1].is_ascii_alphanumeric()) => break,
            b',' | b';' | b'!' | b'?' => break,
            _ => i += 1,
        }
        if i - from >= 70 {
            break;
        }
    }
    // The cap is a byte budget, but a span must end on a char boundary:
    // a multibyte character cut by the cap is backed off whole instead of
    // panicking the caller's slice.
    while i > from && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

pub(super) fn span_after(
    low: &str,
    text: &str,
    mut pos: usize,
    ctx: &Ctx,
    text_id: usize,
) -> Option<(String, (usize, usize))> {
    // Skip separators and filler words ("code is ZX42" -> "ZX42").
    loop {
        while pos < low.len() && matches!(low.as_bytes()[pos], b' ' | b':' | b',') {
            pos += 1;
        }
        let mut skipped = false;
        for filler in ["is", "are", "was", "were", "be", "been", "to", "for",
                       "at", "named", "called", "titled", "labeled",
                       "labelled", "equals", "equal"] {
            if low[pos..].starts_with(filler) {
                let after = pos + filler.len();
                if after >= low.len()
                    || !low.as_bytes()[after].is_ascii_alphanumeric()
                {
                    pos = after;
                    skipped = true;
                    break;
                }
            }
        }
        if !skipped {
            break;
        }
    }
    if pos >= text.len() {
        return None;
    }
    // An explicitly quoted value is the value: "controller `mapController`"
    // is mapController, not the rest of the clause. A quote that opens right
    // where the value would start is the speaker delimiting it.
    if let Some((v, span)) = quoted_span(text, pos) {
        if !ctx.is_used(text_id, span) {
            return Some((v, span));
        }
    }
    let e = span_end(text, pos);
    let raw = &text[pos..e];
    let trimmed = trail_cut(raw).trim();
    if trimmed.len() < 2 {
        return None;
    }
    let ts = pos + (raw.len() - raw.trim_start().len());
    let te = ts + trimmed.len();
    if ctx.is_used(text_id, (ts, te)) {
        return None;
    }
    Some((trimmed.to_string(), (ts, te)))
}

/// The quoted span opening at `pos` (single, double, curly or backtick),
/// with the inner text and its byte span.
///
/// An apostrophe inside a single-quoted value is not its closing quote:
/// `` 'SELECT * FROM t WHERE s = 'active'' `` is one value, and the close is
/// the quote that ends a word rather than one that continues it.
pub(super) fn quoted_span(text: &str, pos: usize) -> Option<(String, (usize, usize))> {
    let rest = text.get(pos..)?;
    let q = rest.chars().next()?;
    if !matches!(q, '\'' | '"' | '`' | '\u{201c}' | '\u{201d}') {
        return None;
    }
    let close = if q == '\u{201c}' { '\u{201d}' } else { q };
    let body = &rest[q.len_utf8()..];
    let mut end = body.find(close)?;
    while close == '\'' {
        let after = body[end + 1..].chars().next();
        if after.map_or(true, |c| c.is_whitespace() || ".,;:!?".contains(c)) {
            break;
        }
        end = end + 1 + body[end + 1..].find(close)?;
    }
    let v = body[..end].trim();
    if v.is_empty() {
        return None;
    }
    let start = pos + q.len_utf8();
    Some((v.to_string(), (start, start + end)))
}

/// The first quoted span in the text that no argument has claimed yet.
pub(super) fn first_unused_quoted(
    text: &str,
    text_id: usize,
    ctx: &Ctx,
) -> Option<(String, (usize, usize))> {
    let mut i = 0usize;
    while i < text.len() {
        if !text.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let c = text[i..].chars().next()?;
        if matches!(c, '\'' | '"' | '`' | '\u{201c}') {
            if let Some((v, span)) = quoted_span(text, i) {
                if !ctx.is_used(text_id, span) {
                    return Some((v, span));
                }
                i = span.1 + 1;
                continue;
            }
        }
        i += c.len_utf8();
    }
    None
}

pub(super) fn cue_span(
    text: &str,
    cues: &[String],
    ctx: &Ctx,
    text_id: usize,
) -> Option<(String, (usize, usize))> {
    let low = ascii_lower(text);
    for cue in cues {
        for (_cs, ce) in find_word(&low, cue) {
            if let Some(v) = span_after(&low, text, ce, ctx, text_id) {
                return Some(v);
            }
        }
    }
    None
}

/// Span after the property's own name token (exact or close spelling)
/// in the text: "titled login bug" anchors title, "assign to sam"
/// anchors assignee - derived from the property name, not a cue table.
pub(super) fn prop_proximity_span(
    text: &str,
    prop_name: &str,
    ctx: &Ctx,
    text_id: usize,
) -> Option<(String, (usize, usize))> {
    let parts: Vec<String> = split_words(prop_name).into_iter().map(|w| stem(&w)).collect();
    if parts.is_empty() {
        return None;
    }
    let low = ascii_lower(text);
    let spans = split_words_with_spans(&low);
    let word_is = |tok: &str, part: &str| -> bool {
        let st = stem(tok);
        st == *part || (tok.len() >= 5 && dice(part, &st) >= 0.6)
    };
    // The whole property name first: "drink id", "special instructions".
    // Adjacent in order, allowing a few filler tokens between parts.
    for i in 0..spans.len() {
        let mut j = i;
        let mut ok = true;
        for (k, part) in parts.iter().enumerate() {
            let mut found = None;
            while j < spans.len() && j <= i + 2 * k + 2 {
                if word_is(&spans[j].2, part) {
                    found = Some(j);
                    break;
                }
                j += 1;
            }
            match found {
                Some(fj) => j = fj + 1,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let e = spans[j - 1].1;
            if let Some(v) = span_after(&low, text, e, ctx, text_id) {
                return Some(v);
            }
        }
    }
    // Then the head noun alone: it names the argument's category, while a
    // modifier alone ("special" in "special request") names something else.
    if let Some(head) = parts.last() {
        for (s, e, tok) in &spans {
            if word_is(tok, head) {
                if let Some(v) = span_after(&low, text, *e, ctx, text_id) {
                    return Some(v);
                }
                // A suffix-style name puts the value before its head:
                // "master branch" is the master branch.  Take the short
                // adjacent run of preceding content words.
                if let Some((start, v)) = words_before(text, *s, 2) {
                    if !ctx.is_used(text_id, (start, *s)) {
                        return Some((v, (start, *s)));
                    }
                }
            }
        }
    }
    None
}

/// Up to `n` adjacent content words ending at `end`, as (start, phrase).
fn words_before(text: &str, end: usize, n: usize) -> Option<(usize, String)> {
    let spans = split_words_with_spans(&ascii_lower(&text[..end]));
    let mut picked: Vec<(usize, usize, String)> = Vec::new();
    let mut edge = end;
    for (s, e, tok) in spans.iter().rev() {
        if *e > edge || picked.len() >= n {
            break;
        }
        if !text[*e..edge].trim().is_empty() {
            break;
        }
        if STOP.contains(&tok.as_str()) || stem_tokens(tok).is_empty() {
            break;
        }
        picked.push((*s, *e, tok.clone()));
        edge = *s;
    }
    if picked.is_empty() {
        return None;
    }
    picked.reverse();
    let start = picked[0].0;
    Some((start, text[start..end].trim().to_string()))
}

pub(super) fn prep_tail(text: &str, ctx: &Ctx, text_id: usize) -> Option<(String, (usize, usize))> {
    // Ordered prepositions, first usable span wins ("in Berlin" beats
    // a later "for 3 days" for a city property).
    let low = ascii_lower(text);
    for prep in ["in", "to", "at", "for", "from", "with", "on", "by", "of"] {
        for (_s, e) in find_word(&low, prep) {
            let mut pos = e;
            while pos < low.len() && low.as_bytes()[pos] == b' ' {
                pos += 1;
            }
            if pos >= text.len() {
                continue;
            }
            let end = span_end(text, pos);
            let raw = trail_cut(text[pos..end].trim_end_matches(['?', '.', '!', ',', ';']));
            let trimmed = raw.trim();
            let words: Vec<&str> = trimmed.split_whitespace().collect();
            if words.is_empty() || words.len() > 5 {
                continue;
            }
            let ts = pos + (text[pos..end].len() - text[pos..end].trim_start().len());
            let te = ts + trimmed.len();
            if ctx.is_used(text_id, (ts, te)) {
                continue;
            }
            return Some((trimmed.to_string(), (ts, te)));
        }
    }
    None
}

pub(super) fn hint_contains(hint: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hint.contains(n))
}

pub(super) fn num_candidates(
    text: &str,
    ctx: &Ctx,
    text_id: usize,
) -> Vec<(f64, (usize, usize), String)> {
    let mut out = Vec::new();
    for m in re_num().find_iter(text) {
        let span = (m.start(), m.end());
        if ctx.is_used(text_id, span) {
            continue;
        }
        if let Ok(v) = m.as_str().parse::<f64>() {
            out.push((v, span, m.as_str().to_string()));
        }
    }
    out
}

pub(super) fn pick_number(
    text: &str,
    text_id: usize,
    ctx: &Ctx,
    prop_name: &str,
    schema: &Value,
    desc: &str,
) -> Option<(f64, (usize, usize))> {
    let hint = ascii_lower(&format!("{} {}", prop_name, desc));
    // Money-shaped candidates win when the property hints money.
    if hint_contains(&hint, &["amount", "price", "cost", "total", "budget", "value", "salary", "fee", "spend"]) {
        for caps in re_money().captures_iter(text) {
            let m = caps.get(0).unwrap();
            if ctx.is_used(text_id, (m.start(), m.end())) {
                continue;
            }
            let raw = caps.get(1).or_else(|| caps.get(2)).unwrap().as_str();
            if let Ok(v) = raw.parse::<f64>() {
                return Some((v, (m.start(), m.end())));
            }
        }
    }
    // A figure inside a bracketed list is an array argument, not a scalar:
    // "alpha equals to 0.05" must not lose to the 10 in "[10, 15, ...]".
    let cands: Vec<_> = num_candidates(text, ctx, text_id)
        .into_iter()
        .filter(|(_, span, _)| !in_brackets(text, *span))
        .collect();
    if cands.is_empty() {
        return None;
    }
    let low = ascii_lower(text);
    let mut cue_positions: Vec<usize> = Vec::new();
    for cue in stem_tokens(prop_name).into_iter().chain(stem_tokens(desc)) {
        for (s, _e) in find_word(&low, &cue) {
            cue_positions.push(s);
        }
    }
    let minv = schema.get("minimum").and_then(|v| v.as_f64());
    let maxv = schema.get("maximum").and_then(|v| v.as_f64());
    let mut best: Option<(bool, usize, usize, usize, f64, (usize, usize))> = None;
    for (i, (v, span, _raw)) in cands.iter().enumerate() {
        let in_range = minv.map_or(true, |mn| *v >= mn) && maxv.map_or(true, |mx| *v <= mx);
        // A label precedes its value ("alpha equals to 0.05"): a number
        // after the cue is a better reading than one just before it, so a
        // preceding number pays a fixed penalty instead of winning on raw
        // distance.
        let dist = if cue_positions.is_empty() {
            usize::MAX / 2
        } else {
            cue_positions
                .iter()
                .map(|p| {
                    if span.0 >= *p {
                        span.0 - *p
                    } else {
                        p - span.0 + 20
                    }
                })
                .min()
                .unwrap()
        };
        let key = (!in_range, dist, span.0, i, *v, *span);
        if best.as_ref().map_or(true, |b| (key.0, key.1, key.2) < (b.0, b.1, b.2)) {
            best = Some(key);
        }
    }
    best.map(|b| (b.4, b.5))
}

pub(super) fn split_clauses(text: &str) -> Vec<(String, (usize, usize))> {
    let bytes = text.as_bytes();
    let mut segs = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let flush = |segs: &mut Vec<(String, (usize, usize))>, s: usize, e: usize, text: &str| {
        let raw = &text[s..e];
        let t = raw.trim();
        if !t.is_empty() {
            let ts = s + (raw.len() - raw.trim_start().len());
            segs.push((t.to_string(), (ts, ts + t.len())));
        }
    };
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == ',' || c == ';' {
            flush(&mut segs, start, i, text);
            start = i + 1;
            i += 1;
        } else if text.is_char_boundary(i) && text[i..].starts_with(" and ") {
            // " and " carries its own word boundaries: the letter before
            // it is the end of a word, which is exactly where a list
            // coordinator sits ("Santa Barbara and Monterey").
            flush(&mut segs, start, i, text);
            start = i + 5;
            i += 5;
        } else {
            // Advance by one char, not one byte: slicing at a
            // non-boundary byte index panics on multibyte text.
            i += text[i..].chars().next().map(|ch| ch.len_utf8()).unwrap_or(1);
        }
    }
    flush(&mut segs, start, text.len(), text);
    segs
}
