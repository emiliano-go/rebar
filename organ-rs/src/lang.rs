//! Multilingual lexical analysis for the organ.
//!
//! The archive is shared across languages, so every rule here is applied
//! symmetrically to documents and queries and only ever adds matching forms:
//! the surface token is always kept, so an over-stem can add a false match
//! but can never hide an exact one.
//!
//! * `fold` - Latin diacritic folding ("café" and "cafe" share a term).
//!   Non-Latin scripts pass through unchanged.
//! * `detect` - script- and function-word-based language guess. It only
//!   chooses which stopword list prunes a query; no ranking decision
//!   depends on it being right.
//! * `variants` - extra index/query forms of one token: folded form,
//!   Latinate cognate key (English/Romance suffix unification), light
//!   Romance stem and currency alias.
//! * `numeric_keys` - locale-number canonicalization: "1.234,56" and
//!   "1234.56" both become "@n:1234.56"; a currency next to a number
//!   adds "@c:eur" and friends.
//! * `month_dates` - `YYYYMMDD` from month-name dates in EN/ES/FR/DE/PT,
//!   so "15 de enero de 2026" and "15 January 2026" meet.
//!
//! Nothing is translated and no model is learned: cross-language matching
//! comes from shared cognate stems, folded spellings and shared
//! numbers/dates, and stops where those stop.

use std::collections::HashSet;
use std::sync::OnceLock;

/// Language guess used to choose a query stopword list. `Other` means "no
/// evidence": the language-agnostic rules still run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    En,
    Es,
    Fr,
    De,
    Pt,
    It,
    Other,
}

const LANGS: [Lang; 6] = [Lang::En, Lang::Es, Lang::Fr, Lang::De, Lang::Pt, Lang::It];

fn function_words(l: Lang) -> &'static [&'static str] {
    match l {
        Lang::En => &["the", "and", "of", "to", "is", "in", "for", "with", "on", "that", "this", "was", "are", "from"],
        Lang::Es => &["el", "la", "de", "que", "en", "un", "una", "por", "con", "para", "los", "las", "del", "es", "y"],
        Lang::Fr => &["le", "la", "de", "et", "un", "une", "des", "du", "pour", "dans", "les", "est", "au", "avec"],
        Lang::De => &["der", "die", "das", "und", "ist", "ein", "eine", "mit", "fur", "von", "den", "dem", "zu", "im"],
        Lang::Pt => &["o", "a", "de", "que", "e", "um", "uma", "para", "com", "os", "as", "nao", "do", "da", "em"],
        Lang::It => &["il", "lo", "la", "di", "che", "e", "un", "una", "per", "con", "dei", "della", "nel", "e"],
        Lang::Other => &[],
    }
}

/// Guess the language of a token stream by function-word hits.
///
/// Two independent hits are required: a one-word query ("de") is not
/// evidence, and a mixed document falls back to whichever language its
/// function words favour. Ties return `Other`.
pub fn detect(tokens: &[String]) -> Lang {
    let mut best = (Lang::Other, 0usize);
    let mut tie = false;
    for l in LANGS {
        let words = function_words(l);
        let n = tokens.iter().filter(|t| {
            let f = fold(t);
            words.contains(&f.as_str())
        }).count();
        if n > best.1 {
            best = (l, n);
            tie = false;
        } else if n == best.1 && n > 0 {
            tie = true;
        }
    }
    if best.1 < 2 || tie { Lang::Other } else { best.0 }
}

/// Fold Latin diacritics to their base letter.
///
/// The tokenizer already composes the common NFD sequences; this is the
/// matching-side normalization: "Café" and "cafe" must share a term.
/// Characters outside the Latin ranges are kept, so CJK/Cyrillic/Greek
/// tokens are unchanged.
pub fn fold(w: &str) -> String {
    let mut out = String::with_capacity(w.len());
    for c in w.chars() {
        let u = c as u32;
        if (0x300..=0x36F).contains(&u) {
            continue; // leftover combining mark
        }
        match c {
            'ß' => out.push_str("ss"),
            'æ' | 'Æ' => out.push_str("ae"),
            'œ' | 'Œ' => out.push_str("oe"),
            'ø' | 'Ø' => out.push('o'),
            'đ' | 'Đ' | 'ð' | 'Ð' => out.push('d'),
            'ł' | 'Ł' => out.push('l'),
            'þ' | 'Þ' => out.push_str("th"),
            'ı' => out.push('i'),
            c => out.push(fold_char(c)),
        }
    }
    out
}

fn fold_char(c: char) -> char {
    match c {
        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'ą' | 'ă' => 'a',
        'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' | 'Ā' | 'Ą' | 'Ă' => 'A',
        'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' | 'ĕ' => 'e',
        'É' | 'È' | 'Ê' | 'Ë' | 'Ē' | 'Ę' | 'Ě' => 'E',
        'í' | 'ì' | 'î' | 'ï' | 'ī' | 'į' => 'i',
        'Í' | 'Ì' | 'Î' | 'Ï' | 'Ī' | 'İ' => 'I',
        'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ō' | 'ő' | 'ơ' => 'o',
        'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' | 'Ō' | 'Ő' => 'O',
        'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' | 'ư' => 'u',
        'Ú' | 'Ù' | 'Û' | 'Ü' | 'Ū' | 'Ů' | 'Ű' => 'U',
        'ñ' | 'ń' | 'ň' => 'n',
        'Ñ' | 'Ń' | 'Ň' => 'N',
        'ç' | 'ć' | 'č' => 'c',
        'Ç' | 'Ć' | 'Č' => 'C',
        'ý' | 'ÿ' => 'y',
        'Ý' | 'Ÿ' => 'Y',
        'ž' | 'ź' | 'ż' => 'z',
        'Ž' | 'Ź' | 'Ż' => 'Z',
        'š' | 'ś' | 'ş' => 's',
        'Š' | 'Ś' | 'Ş' => 'S',
        'ř' | 'ŕ' => 'r',
        'Ř' | 'Ŕ' => 'R',
        'ď' => 'd',
        'Ď' => 'D',
        'ť' => 't',
        'Ť' => 'T',
        'ğ' => 'g',
        'Ğ' => 'G',
        other => other,
    }
}

/// Multilingual function words, folded.
///
/// Deliberately conservative: articles, pronouns, prepositions,
/// conjunctions and auxiliaries, never content words.
const STOP_EXTRA: &[&str] = &[
    // Spanish
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "que", "en", "por", "con", "para", "sin", "sobre", "entre", "hasta",
    "desde", "como", "cuando", "donde", "porque", "pero", "sino", "tambien",
    "es", "son", "era", "fue", "ser", "esta", "estan", "hay", "ha", "han",
    "se", "su", "sus", "mi", "mis", "tu", "tus", "lo", "le", "les", "nos",
    "y", "o", "si", "no", "muy", "mas", "menos", "este", "estos",
    "estas", "ese", "esa", "esos", "esas", "aquel", "cada", "todo", "toda",
    "todos", "todas", "otro", "otra",
    // French
    "le", "les", "des", "du", "et", "est", "une", "aux", "avec", "dans",
    "sur", "sous", "par", "pour", "pas", "plus", "ce", "cet", "cette", "ces",
    "qui", "quoi", "dont", "au", "sa", "son", "ses",
    // German
    "der", "die", "das", "und", "ist", "ein", "eine", "einen", "einem",
    "einer", "mit", "fur", "von", "den", "dem", "zu", "im", "auf", "aus",
    "bei", "nach", "nicht", "auch", "aber", "oder", "wenn", "wie", "wer",
    "was", "wo", "sich", "sind", "war", "wird", "werden",
    // Portuguese
    "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "sem", "ao",
    "aos", "sua", "seu", "suas", "seus", "nao", "e",
    // Italian
    "il", "gli", "di", "che", "ed", "per", "dei", "della", "nel", "nella",
    "sono", "non", "piu", "anche", "ma",
];

fn stop_set() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| STOP_EXTRA.iter().map(|w| fold(w)).collect())
}

/// True when `w` is a function word in any supported language.
pub fn is_stop_word(w: &str) -> bool {
    stop_set().contains(&fold(w))
}

/// Stopwords of one detected language, folded. `Other` is empty: with no
/// evidence the caller keeps every token.
pub fn stop_words(l: Lang) -> Vec<String> {
    function_words(l).iter().map(|w| fold(w)).collect()
}

/// Light Romance suffix stripping on the folded form.
///
/// Symmetric by construction and only ever an extra form. The rules unify
/// inflection inside a language ("factura"/"facturas",
/// "información"/"informaciones") and some shared Latinate morphology
/// across languages; they are not a dictionary.
pub fn romance_stem(w: &str) -> String {
    if w.chars().count() < 5 || !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return w.to_string();
    }
    let mut s = w.to_string();
    for (suf, rep) in [
        ("aciones", "acion"), ("iciones", "icion"), ("uciones", "ucion"),
        ("ciones", "cion"), ("dades", "dad"), ("idades", "idad"),
        ("mente", ""), ("mientos", "miento"), ("imiento", "imiento"),
        ("ancias", "ancia"), ("encias", "encia"), ("ancia", "ancia"),
        ("encia", "encia"), ("ando", ""), ("iendo", ""), ("ados", ""),
        ("adas", ""), ("idos", ""), ("idas", ""), ("ado", ""), ("ada", ""),
        ("ido", ""), ("ida", ""), ("osos", "oso"), ("osas", "osa"),
    ] {
        if s.len() >= suf.len() + 3 && s.ends_with(suf) {
            s.truncate(s.len() - suf.len());
            s.push_str(rep);
            break;
        }
    }
    // shared plural rule: a final -s after a vowel or a consonant cluster
    // that Spanish/Portuguese/French plurals produce.
    if s.len() > 4 && s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us") && !s.ends_with("is") {
        s.pop();
    }
    // Romance nouns and adjectives end in a vowel where English often drops
    // it: "electrodo"/"electrode", "producto"/"product", "modelo"/"model",
    // "importante"/"important". Only for words long enough that the stem
    // stays distinctive ("gato"/"gate" is untouched at four letters).
    if s.len() >= 6 && matches!(s.chars().last(), Some('o' | 'a' | 'e')) {
        s.pop();
    }
    s
}

/// Latinate cognate key: unify English and Romance suffixes so
/// "information"/"información"/"informação" share a key.
///
/// Applied only to folded ASCII alphabetic words of length >= 6 and only as
/// an extra form. The rules are suffix substitutions, not a dictionary:
/// they generalize to any word carrying the suffix.
pub fn cognate_key(w: &str) -> String {
    let lower = w.to_lowercase();
    if lower.chars().count() < 6 || !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
        return lower;
    }
    // "qu" and "cu" are the same sound written two ways across English and
    // Romance ("frequency"/"frecuencia", "question"/"cuestión"); unify them
    // before the suffix rules so both sides land on one key.
    let w = lower.replace("qu", "cu");
    let w = w.as_str();
    // Longest suffix first.
    const RULES: &[(&str, &str)] = &[
        ("aciones", "acion"), ("iciones", "icion"), ("uciones", "ucion"),
        ("ation", "acion"), ("ition", "icion"), ("ution", "ucion"),
        ("tions", "cion"), ("tion", "cion"), ("ciones", "cion"), ("sion", "sion"),
        ("idades", "id"), ("idades", "id"), ("ities", "id"),
        ("idad", "id"), ("ity", "id"), ("mento", "ment"), ("mente", "ment"),
        ("ment", "ment"), ("ancias", "anc"), ("ancia", "anc"),
        ("ance", "anc"), ("encias", "enc"), ("encia", "enc"),
        ("ency", "enc"), ("ence", "enc"), ("ismos", "ism"), ("ismo", "ism"),
        ("ism", "ism"), ("istas", "ist"), ("ista", "ist"), ("logia", "log"),
        ("logy", "log"), ("grafia", "graf"), ("graphy", "graf"),
        ("icos", "ic"), ("icas", "ic"), ("ico", "ic"), ("ica", "ic"),
        ("ics", "ic"), ("ic", "ic"), ("osos", "os"), ("oso", "os"),
        ("ous", "os"),
    ];
    for (suf, rep) in RULES {
        if w.len() >= suf.len() + 2 && w.ends_with(suf) {
            let base = &w[..w.len() - suf.len()];
            return format!("{base}{rep}");
        }
    }
    w.to_string()
}

/// Currency alias, canonical tag per folded surface.
fn currency(w: &str) -> Option<&'static str> {
    Some(match w {
        "eur" | "euro" | "euros" | "€" => "@c:eur",
        "usd" | "dollar" | "dollars" | "dolar" | "dolares" | "$" => "@c:usd",
        "gbp" | "pound" | "pounds" | "libra" | "libras" | "£" => "@c:gbp",
        "brl" | "reais" | "r$" => "@c:brl",
        "jpy" | "yen" | "¥" => "@c:jpy",
        "ars" => "@c:ars",
        "mxn" => "@c:mxn",
        _ => return None,
    })
}

/// Extra index/query forms for one token: folded, cognate key, Romance stem
/// and currency alias. Never includes `w` itself and never repeats.
pub fn variants(w: &str) -> Vec<String> {
    let folded = fold(w);
    let mut out: Vec<String> = Vec::new();
    let push = |v: String, out: &mut Vec<String>| {
        if v != w && !out.contains(&v) {
            out.push(v);
        }
    };
    if folded != w {
        out.push(folded.clone());
    }
    for base in [w, folded.as_str()] {
        push(cognate_key(base), &mut out);
        push(romance_stem(base), &mut out);
        if let Some(c) = currency(base) {
            push(c.to_string(), &mut out);
        }
    }
    // Shared-prefix cognate key: related languages often agree on the first
    // four letters even when no suffix rule unifies them
    // ("electrodo"/"electrode", "presión"/"pressure"). Long words only, so a
    // short function word cannot collide with a content word.
    for base in [w, folded.as_str()] {
        if base.chars().count() >= 7 && base.bytes().all(|b| b.is_ascii_alphabetic()) {
            push(format!("@p:{}", &base[..4]), &mut out);
        }
    }
    out
}

/// Month names per language, folded.
fn months() -> &'static [(u32, &'static [&'static str])] {
    &[
        (1, &["january", "enero", "janvier", "januar", "janeiro", "gennaio", "jan"]),
        (2, &["february", "febrero", "fevrier", "februar", "fevereiro", "febbraio", "feb"]),
        (3, &["march", "marzo", "mars", "marz", "marco", "mar"]),
        (4, &["april", "abril", "avril", "abr"]),
        (5, &["may", "mayo", "mai", "maio", "maggio", "mag"]),
        (6, &["june", "junio", "juin", "juni", "junho", "giugno", "jun"]),
        (7, &["july", "julio", "juillet", "juli", "julho", "luglio", "jul"]),
        (8, &["august", "agosto", "aout", "ago"]),
        (9, &["september", "septiembre", "setiembre", "septembre", "setembro", "settembre", "sep", "set"]),
        (10, &["october", "octubre", "octobre", "outubro", "ottobre", "oct"]),
        (11, &["november", "noviembre", "novembre", "novembro", "nov", "nico"]),
        (12, &["december", "diciembre", "decembre", "dezember", "dezembro", "dicembre", "dic", "dez"]),
    ]
}

fn month_of(w: &str) -> Option<u32> {
    let f = fold(w).to_lowercase();
    for (n, names) in months() {
        if names.contains(&f.as_str()) {
            return Some(*n);
        }
    }
    None
}

fn clean_num(s: &str) -> Option<u32> {
    let t = s.trim_matches(|c: char| !c.is_ascii_digit());
    if t.is_empty() { None } else { t.parse().ok() }
}

/// `YYYYMMDD` keys for month-name dates: "15 de enero de 2026",
/// "January 15, 2026", "15 janvier 2026", "15. Januar 2026",
/// "15 de janeiro de 2026". Day and year may be on either side of the month
/// name, and small connecting words are ignored.
pub fn month_dates(text: &str) -> Vec<String> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let Some(m) = month_of(t.trim_matches(|c: char| !c.is_alphanumeric())) else { continue };
        let day = toks[..i].iter().rev()
            .filter_map(|s| clean_num(s))
            .find(|n| (1..=31).contains(n))
            .or_else(|| toks[i + 1..].iter().filter_map(|s| clean_num(s))
                .find(|n| (1..=31).contains(n)));
        let year = toks[i + 1..].iter().chain(toks[..i].iter())
            .filter_map(|s| clean_num(s))
            .find(|n| (1900..=2999).contains(n));
        if let (Some(d), Some(y)) = (day, year) {
            let key = format!("{y:04}{m:02}{d:02}");
            if !out.contains(&key) { out.push(key); }
        }
    }
    out
}

/// Canonical numeric keys of every number-like run in `text`, plus one
/// currency tag per number that has a currency word or symbol nearby.
///
/// Separators are disambiguated by shape, not by locale: the last separator
/// is read as the decimal point ("1.234,56" and "1,234.56" both give
/// "1234.56") and a 3-digit tail also yields the thousands reading
/// ("1.234" gives both "1.234" and "1234"). Emitting both readings keeps the
/// rule symmetric when the locale is unknown. Keys are prefixed (`@n:`,
/// `@c:`) so they can never collide with an ordinary word.
pub fn numeric_keys(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_digit() || matches!(chars[i], '.' | ',')) {
            i += 1;
        }
        let mut end = i;
        while end > start && matches!(chars[end - 1], '.' | ',') {
            end -= 1;
        }
        let run: String = chars[start..end].iter().collect();
        let mut keys = number_readings(&run);
        if let Some(c) = nearby_currency(&chars, start, end) {
            keys.push(c.to_string());
        }
        for k in keys {
            if !out.contains(&k) {
                out.push(k);
            }
        }
        if end <= start {
            i = start + 1;
        }
    }
    out
}

/// All canonical readings of one digit/separator run, prefixed `@n:`.
fn number_readings(run: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let push = |s: String, out: &mut Vec<String>| {
        let s = trim_decimal(s);
        if !s.is_empty() {
            let k = format!("@n:{s}");
            if !out.contains(&k) { out.push(k); }
        }
    };
    let has_dot = run.contains('.');
    let has_comma = run.contains(',');
    if has_dot && has_comma {
        let last_sep = run.chars().rev().find(|c| *c == '.' || *c == ',').unwrap();
        let mut s = String::new();
        for c in run.chars() {
            if c.is_ascii_digit() {
                s.push(c);
            } else if c == last_sep {
                s.push('.');
            }
        }
        push(s, &mut out);
        return out;
    }
    if !has_dot && !has_comma {
        push(run.to_string(), &mut out);
        return out;
    }
    let sep = if has_dot { '.' } else { ',' };
    let groups: Vec<&str> = run.split(sep).collect();
    // decimal reading: everything after the first separator is a fraction
    if groups.len() >= 2 {
        let (head, rest) = groups.split_first().unwrap();
        push(format!("{}.{}", head, rest.concat()), &mut out);
    }
    // thousands reading: every group after the first is exactly 3 digits
    if groups.len() >= 2 && groups.iter().skip(1).all(|g| g.len() == 3) {
        push(groups.concat(), &mut out);
    }
    out
}

fn trim_decimal(mut s: String) -> String {
    if s.contains('.') {
        while s.ends_with('0') { s.pop(); }
        if s.ends_with('.') { s.pop(); }
    }
    s
}

/// Currency word or symbol in a small window around a number run.
fn nearby_currency(chars: &[char], start: usize, end: usize) -> Option<&'static str> {
    let lo = start.saturating_sub(16);
    let hi = (end + 16).min(chars.len());
    let window: String = chars[lo..hi].iter().collect();
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in window.chars() {
        if c.is_alphanumeric() || matches!(c, '€' | '$' | '£' | '¥') {
            cur.push(c);
        } else if !cur.is_empty() {
            words.push(fold(&cur).to_lowercase());
            cur.clear();
        }
    }
    if !cur.is_empty() { words.push(fold(&cur).to_lowercase()); }
    for w in &words {
        if let Some(c) = currency(w) {
            return Some(c);
        }
    }
    // A bare "real" is a common word; only the plural is a currency here.
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_accents() {
        assert_eq!(fold("Café"), "Cafe");
        assert_eq!(fold("Müller"), "Muller");
        assert_eq!(fold("São Paulo"), "Sao Paulo");
        assert_eq!(fold("niño"), "nino");
        assert_eq!(fold("東京"), "東京");
        assert_eq!(fold("cafe"), "cafe");
    }

    #[test]
    fn detect_languages() {
        let t = |s: &str| crate::token::tokenize(s);
        assert_eq!(detect(&t("the invoice is due and the payment is late")), Lang::En);
        assert_eq!(detect(&t("la factura vence el quince de enero y el pago esta atrasado")), Lang::Es);
        assert_eq!(detect(&t("le potager et les tomates sont dans le jardin")), Lang::Fr);
        assert_eq!(detect(&t("der Wasserfilter ist mit Aktivkohle und das Wasser ist hart")), Lang::De);
        assert_eq!(detect(&t("a horta e os tomates sao para o verao")), Lang::Pt);
        assert_eq!(detect(&t("xyz abc")), Lang::Other);
    }

    #[test]
    fn cognates_meet() {
        for (a, b) in [
            ("information", "información"),
            ("nation", "nación"),
            ("activity", "actividad"),
            ("importance", "importancia"),
            ("frequency", "frecuencia"),
            ("biology", "biología"),
        ] {
            let ka = cognate_key(&fold(a));
            let kb = cognate_key(&fold(b));
            assert_eq!(ka, kb, "{a} vs {b}");
        }
    }

    #[test]
    fn cognate_key_keeps_unrelated_words_apart() {
        assert_ne!(cognate_key("water"), cognate_key("agua"));
        assert_ne!(cognate_key("house"), cognate_key("casa"));
    }

    #[test]
    fn month_dates_span_languages() {
        assert_eq!(month_dates("15 de enero de 2026"), vec!["20260115"]);
        assert_eq!(month_dates("15 January 2026"), vec!["20260115"]);
        assert_eq!(month_dates("January 15, 2026"), vec!["20260115"]);
        assert_eq!(month_dates("15 janvier 2026"), vec!["20260115"]);
        assert_eq!(month_dates("15. Januar 2026"), vec!["20260115"]);
        assert_eq!(month_dates("15 de janeiro de 2026"), vec!["20260115"]);
    }

    #[test]
    fn numbers_canonicalize_across_locales() {
        let has = |text: &str, key: &str| numeric_keys(text).contains(&key.to_string());
        assert!(has("1.234,56 €", "@n:1234.56"));
        assert!(has("EUR 1,234.56", "@n:1234.56"));
        assert!(has("980.50", "@n:980.5"));
        assert!(has("250,00", "@n:250"));
        assert!(has("1.234", "@n:1234"));
        assert!(has("1.234", "@n:1.234"));
    }

    #[test]
    fn currency_tags() {
        assert!(numeric_keys("1.234,56 €").contains(&"@c:eur".to_string()));
        assert!(numeric_keys("USD 980.50").contains(&"@c:usd".to_string()));
        assert!(numeric_keys("75 dólares").contains(&"@c:usd".to_string()));
        assert!(numeric_keys("no number here").is_empty());
    }

    #[test]
    fn variants_are_symmetric_and_exclude_self() {
        let v = variants("información");
        assert!(v.contains(&"informacion".to_string()), "{v:?}");
        for x in &v {
            assert_ne!(x, "información");
        }
        let v = variants("information");
        assert!(v.contains(&"informacion".to_string()), "{v:?}");
        let v = variants("euros");
        assert!(v.contains(&"@c:eur".to_string()), "{v:?}");
    }
}
