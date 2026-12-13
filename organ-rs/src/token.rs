//! Unicode tokenization: normalization (Latin combining-mark composition),
//! lowercase + case-preserved tokens in one pass, CJK/kana char bigrams,
//! light stemming, and ISO-date extraction.

fn compose(base: char, mark: u32) -> Option<char> {
    // Combining class shortcuts for common Latin letters (NFD -> NFC).
    let c = match (base, mark) {
        ('a', 0x300) => 'à', ('a', 0x301) => 'á', ('a', 0x302) => 'â', ('a', 0x303) => 'ã',
        ('a', 0x308) => 'ä', ('a', 0x30A) => 'å', ('a', 0x304) => 'ā',
        ('A', 0x300) => 'À', ('A', 0x301) => 'Á', ('A', 0x302) => 'Â', ('A', 0x303) => 'Ã',
        ('A', 0x308) => 'Ä', ('A', 0x30A) => 'Å', ('A', 0x304) => 'Ā',
        ('c', 0x327) => 'ç', ('C', 0x327) => 'Ç', ('c', 0x30C) => 'č', ('C', 0x30C) => 'Č',
        ('e', 0x300) => 'è', ('e', 0x301) => 'é', ('e', 0x302) => 'ê', ('e', 0x308) => 'ë',
        ('e', 0x304) => 'ē', ('E', 0x300) => 'È', ('E', 0x301) => 'É', ('E', 0x302) => 'Ê',
        ('E', 0x308) => 'Ë', ('E', 0x304) => 'Ē',
        ('i', 0x300) => 'ì', ('i', 0x301) => 'í', ('i', 0x302) => 'î', ('i', 0x308) => 'ï',
        ('i', 0x304) => 'ī', ('I', 0x300) => 'Ì', ('I', 0x301) => 'Í', ('I', 0x302) => 'Î',
        ('I', 0x308) => 'Ï',
        ('n', 0x303) => 'ñ', ('N', 0x303) => 'Ñ',
        ('o', 0x300) => 'ò', ('o', 0x301) => 'ó', ('o', 0x302) => 'ô', ('o', 0x303) => 'õ',
        ('o', 0x308) => 'ö', ('o', 0x304) => 'ō', ('O', 0x300) => 'Ò', ('O', 0x301) => 'Ó',
        ('O', 0x302) => 'Ô', ('O', 0x303) => 'Õ', ('O', 0x308) => 'Ö',
        ('s', 0x30C) => 'š', ('S', 0x30C) => 'Š', ('s', 0x301) => 'ś', ('z', 0x30C) => 'ž',
        ('Z', 0x30C) => 'Ž', ('y', 0x301) => 'ý', ('y', 0x308) => 'ÿ', ('Y', 0x301) => 'Ý',
        ('u', 0x300) => 'ù', ('u', 0x301) => 'ú', ('u', 0x302) => 'û', ('u', 0x308) => 'ü',
        ('u', 0x304) => 'ū', ('U', 0x300) => 'Ù', ('U', 0x301) => 'Ú', ('U', 0x302) => 'Û',
        ('U', 0x308) => 'Ü',
        ('l', 0x301) => 'ĺ', ('r', 0x301) => 'ŕ', ('g', 0x30C) => 'ǧ',
        _ => return None,
    };
    Some(c)
}

pub fn normalize_chars(text: &str, out: &mut Vec<char>) {
    out.clear();
    for c in text.chars() {
        let u = c as u32;
        if (0x300..=0x36F).contains(&u) {
            if let Some(last) = out.last().copied() {
                if let Some(comp) = compose(last, u) {
                    *out.last_mut().unwrap() = comp;
                    continue;
                }
            }
            continue; // uncomposable combining mark: dropped (token boundary not forced)
        }
        out.push(c);
    }
}

fn is_bigram_script(c: char) -> bool {
    let u = c as u32;
    (0x3400..=0x4DBF).contains(&u)
        || (0x4E00..=0x9FFF).contains(&u)
        || (0x3040..=0x30FF).contains(&u)
        || (0x31F0..=0x31FF).contains(&u)
}

fn flush(cur_lower: &mut String, cur_case: &mut String, chars: &mut Vec<char>,
         low: &mut Vec<String>, case: &mut Vec<String>) {
    if chars.len() < 2 {
        cur_lower.clear(); cur_case.clear(); chars.clear();
        return;
    }
    if chars.len() > 2 && chars.iter().all(|&c| is_bigram_script(c)) {
        for w in chars.windows(2) {
            low.push(w.iter().collect());
            case.push(w.iter().collect());
        }
    } else {
        low.push(std::mem::take(cur_lower));
        case.push(std::mem::take(cur_case));
        chars.clear();
        return;
    }
    cur_lower.clear(); cur_case.clear(); chars.clear();
}

/// One-pass (lower, case-preserved) tokenization.
pub fn tokenize_both(text: &str) -> (Vec<String>, Vec<String>) {
    let mut chars_all = Vec::with_capacity(text.len());
    normalize_chars(text, &mut chars_all);
    let mut low = Vec::new();
    let mut case = Vec::new();
    let mut cur_lower = String::new();
    let mut cur_case = String::new();
    let mut cur_chars: Vec<char> = Vec::new();
    for c in chars_all {
        if c.is_alphanumeric() || c == '_' {
            for lc in c.to_lowercase() { cur_lower.push(lc); }
            cur_case.push(c);
            cur_chars.push(c);
        } else {
            flush(&mut cur_lower, &mut cur_case, &mut cur_chars, &mut low, &mut case);
        }
    }
    flush(&mut cur_lower, &mut cur_case, &mut cur_chars, &mut low, &mut case);
    (low, case)
}

pub fn tokenize(text: &str) -> Vec<String> { tokenize_both(text).0 }
pub fn tokenize_case(text: &str) -> Vec<String> { tokenize_both(text).1 }

/// Light suffix stemmer (ASCII words; deterministic both sides, so
/// query `painting` and doc `paint` share stem `paint`).
pub fn stem(word: &str) -> String {
    if word.len() < 4 || !word.is_ascii() || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
        return word.to_string();
    }
    let w = word;
    let strip_double = |s: &str| -> String {
        let b = s.as_bytes();
        if b.len() >= 2 && b[b.len()-1] == b[b.len()-2] && !matches!(b[b.len()-1], b'a'|b'e'|b'i'|b'o'|b'u') {
            s[..s.len()-1].to_string()
        } else { s.to_string() }
    };
    if let Some(s) = w.strip_suffix("ies") {
        if s.len() >= 2 { return format!("{s}y"); }
    }
    if let Some(s) = w.strip_suffix("ing") {
        if s.len() >= 3 { return strip_double(s); }
    }
    if let Some(s) = w.strip_suffix("ed") {
        if s.len() >= 3 { return strip_double(s); }
    }
    for suf in ["sses", "xes", "zes", "ches", "shes"] {
        if let Some(s) = w.strip_suffix(suf) { return s.to_string(); }
    }
    if let Some(s) = w.strip_suffix("es") {
        if s.len() >= 3 && !w.ends_with("ss") { return s.to_string(); }
    }
    if let Some(s) = w.strip_suffix('s') {
        if s.len() >= 3 && !w.ends_with("ss") && !w.ends_with("us") { return s.to_string(); }
    }
    w.to_string()
}

/// Extract dates as normalized `YYYYMMDD` strings:
/// `YYYY-MM-DD`, `YYYY/MM/DD`, `DD.MM.YYYY`, compact `YYYYMMDD`.
pub fn extract_dates(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let dig = |i: usize| cs.get(i).map(|c| c.is_ascii_digit()).unwrap_or(false);
    let num = |a: usize, b: usize| -> String { cs[a..b].iter().collect() };
    let valid = |m: u32, d: u32| (1..=12).contains(&m) && (1..=31).contains(&d);
    let mut i = 0;
    while i < cs.len() {
        // YYYY s MM s DD
        if i + 10 <= cs.len() && (0..4).all(|k| dig(i+k)) && matches!(cs[i+4], '-'|'/')
            && dig(i+5) && dig(i+6) && matches!(cs[i+7], '-'|'/') && dig(i+8) && dig(i+9) {
            let y: u32 = num(i, i+4).parse().unwrap_or(0);
            let m: u32 = num(i+5, i+7).parse().unwrap_or(0);
            let d: u32 = num(i+8, i+10).parse().unwrap_or(0);
            if (1900..=2999).contains(&y) && valid(m, d) {
                out.push(format!("{y:04}{m:02}{d:02}"));
                i += 10; continue;
            }
        }
        // DD.MM.YYYY
        if i + 10 <= cs.len() && dig(i) && dig(i+1) && cs[i+2] == '.' && dig(i+3) && dig(i+4)
            && cs[i+5] == '.' && (0..4).all(|k| dig(i+6+k)) {
            let d: u32 = num(i, i+2).parse().unwrap_or(0);
            let m: u32 = num(i+3, i+5).parse().unwrap_or(0);
            let y: u32 = num(i+6, i+10).parse().unwrap_or(0);
            if (1900..=2999).contains(&y) && valid(m, d) {
                out.push(format!("{y:04}{m:02}{d:02}"));
                i += 10; continue;
            }
        }
        // compact YYYYMMDD as standalone token
        if i + 8 <= cs.len() && (0..8).all(|k| dig(i+k))
            && (i == 0 || !cs[i-1].is_ascii_digit()) && (i+8 == cs.len() || !cs[i+8].is_ascii_digit()) {
            let y: u32 = num(i, i+4).parse().unwrap_or(0);
            let m: u32 = num(i+4, i+6).parse().unwrap_or(0);
            let d: u32 = num(i+6, i+8).parse().unwrap_or(0);
            if (1900..=2999).contains(&y) && valid(m, d) {
                out.push(format!("{y:04}{m:02}{d:02}"));
                i += 8; continue;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stem_inflections() {
        assert_eq!(stem("painting"), "paint");
        assert_eq!(stem("painted"), "paint");
        assert_eq!(stem("paints"), "paint");
        assert_eq!(stem("ponies"), "pony");
        assert_eq!(stem("running"), "run");
        assert_eq!(stem("runs"), "run");
        assert_eq!(stem("café"), "café");
        assert_eq!(stem("gas"), "gas");
    }
    #[test]
    fn nfd_equals_nfc() {
        let nfd = tokenize("cafe\u{301}");
        let nfc = tokenize("café");
        assert_eq!(nfd, nfc);
        assert_eq!(nfd, vec!["café".to_string()]);
    }
    #[test]
    fn dates_extracted() {
        let d = extract_dates("paid 2026-01-15 and 15.01.2026 and 20260115 x13.13.2026");
        assert_eq!(d, vec!["20260115".to_string(), "20260115".to_string(), "20260115".to_string()]);
    }
}
