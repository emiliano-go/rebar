//! Data-driven multilingual lexical analysis for the organ.
//!
//! The archive is shared across languages, so every rule is applied
//! symmetrically to documents and queries and only ever adds matching forms:
//! the surface token is always kept, so an over-stem can add a false match but
//! can never hide an exact one.
//!
//! Language knowledge lives in `data/languages/*.json` (schema
//! `rebar-language-pack/v1`), not in this file. One pack describes one
//! language: function words for detection, stopwords, stem and cognate suffix
//! rules, currency aliases, month names, date order and sentence punctuation.
//! A pack with no code (`_base.json`) carries the language-independent
//! defaults. Packs are embedded at build time and can also be loaded from
//! `REBAR_LANGUAGE_PACKS` (a platform path list of files or directories), so a
//! new language is data, not an engine edit.
//!
//! The engine stays generic:
//!
//! * `fold` - Latin diacritic folding. Characters outside the Latin ranges
//!   are kept, so CJK/Cyrillic/Greek tokens are unchanged.
//! * `detect` - function-word scoring over the loaded packs. It only chooses
//!   which stopword list prunes a query; no ranking decision depends on it.
//! * `variants` - extra index/query forms of one token: folded form, cognate
//!   key, stem and currency alias. All rules are symmetric and only additive.
//! * `numeric_keys` - locale-number canonicalization from the pack's
//!   separators and currency aliases.
//! * `month_dates` - `YYYYMMDD` from month-name dates in every loaded pack.
//!
//! Unknown or malformed packs never break retrieval: an unknown language has
//! no stopwords and the generic Unicode analyzer, while an invalid external
//! pack is reported through [`diagnostics`] instead of being trusted.

use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Version of the JSON language-pack schema in `data/languages/schema.json`.
pub const SCHEMA: &str = "rebar-language-pack/v1";

/// Tokenization family a pack declares.
///
/// The archive tokenizer is Unicode-first, so every kind is a description of
/// how a consumer should read the text, never a switch that can hide a token:
/// `Unicode` and `Latin` keep the generic tokenizer, `Space` splits on
/// whitespace for languages written without punctuation, and `Cjk` keeps the
/// generic tokenizer's CJK/kana bigrams.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AnalyzerKind {
    Unicode,
    Latin,
    Space,
    Cjk,
}

impl AnalyzerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            AnalyzerKind::Unicode => "unicode",
            AnalyzerKind::Latin => "latin",
            AnalyzerKind::Space => "space",
            AnalyzerKind::Cjk => "cjk",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "unicode" => Some(AnalyzerKind::Unicode),
            "latin" => Some(AnalyzerKind::Latin),
            "space" => Some(AnalyzerKind::Space),
            "cjk" => Some(AnalyzerKind::Cjk),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuffixRule {
    pub suffix: String,
    pub replacement: String,
}

#[derive(Clone, Debug)]
pub struct StemConfig {
    pub mode: String,
    pub min_len: usize,
    pub ascii_alphabetic: bool,
    pub suffixes: Vec<SuffixRule>,
    pub plural_min_len: Option<usize>,
    pub plural_keep_suffixes: Vec<String>,
    pub final_vowel_min_len: Option<usize>,
    pub final_vowels: Vec<char>,
}

#[derive(Clone, Debug)]
pub struct CognateConfig {
    pub mode: String,
    pub min_len: usize,
    pub ascii_alphabetic: bool,
    pub normalizers: Vec<(String, String)>,
    pub suffixes: Vec<SuffixRule>,
    pub shared_prefix_min_len: Option<usize>,
    pub shared_prefix_len: usize,
}

#[derive(Clone, Debug, Default)]
pub struct SentenceConfig {
    pub terminators: Vec<char>,
    pub start_ranges: Vec<String>,
    pub abbreviations: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct LanguagePack {
    code: Option<String>,
    name: String,
    aliases: Vec<String>,
    script: String,
    analyzer: AnalyzerKind,
    default: bool,
    function_words: Vec<String>,
    stopwords: Vec<String>,
    stem: Option<StemConfig>,
    cognate: Option<CognateConfig>,
    currency: Vec<(String, String)>,
    decimal_separators: Vec<char>,
    thousands_separators: Vec<char>,
    months: Vec<(u32, Vec<String>)>,
    date_order: Vec<String>,
    sentence: SentenceConfig,
    locale_supported: bool,
    answer_templates: bool,
}

impl LanguagePack {
    pub fn code(&self) -> Option<&str> {
        self.code.as_deref()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn script(&self) -> &str {
        &self.script
    }

    pub fn analyzer(&self) -> AnalyzerKind {
        self.analyzer
    }

    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    pub fn function_words(&self) -> &[String] {
        &self.function_words
    }

    pub fn stopwords(&self) -> &[String] {
        &self.stopwords
    }

    pub fn months(&self) -> &[(u32, Vec<String>)] {
        &self.months
    }

    pub fn date_order(&self) -> &[String] {
        &self.date_order
    }

    pub fn sentence(&self) -> &SentenceConfig {
        &self.sentence
    }

    pub fn locale_supported(&self) -> bool {
        self.locale_supported
    }

    pub fn answer_templates(&self) -> bool {
        self.answer_templates
    }

    pub fn is_default(&self) -> bool {
        self.default
    }

    fn from_json(text: &str, origin: &str) -> Result<Self, String> {
        let value: Value =
            serde_json::from_str(text).map_err(|e| format!("{origin}: invalid JSON: {e}"))?;
        let obj = value
            .as_object()
            .ok_or_else(|| format!("{origin}: the pack must be a JSON object"))?;

        let schema = obj
            .get("schema")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{origin}: missing string field `schema`"))?;
        if schema != SCHEMA {
            return Err(format!(
                "{origin}: unsupported schema {schema:?} (this engine reads {SCHEMA})"
            ));
        }

        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("language");
        let code = obj.get("code").and_then(Value::as_str).map(str::to_string);
        if role != "base" && code.as_deref().unwrap_or("").is_empty() {
            return Err(format!(
                "{origin}: a language pack needs a non-empty `code`"
            ));
        }

        let analyzer_name = obj
            .get("analyzer")
            .and_then(Value::as_str)
            .unwrap_or("unicode");
        let analyzer = AnalyzerKind::parse(analyzer_name).ok_or_else(|| {
            format!("{origin}: unknown analyzer {analyzer_name:?} (unicode, latin, space, cjk)")
        })?;

        let mut months = Vec::new();
        if let Some(Value::Object(map)) = obj.get("months") {
            for (key, val) in map {
                let number: u32 = key
                    .parse()
                    .map_err(|_| format!("{origin}: month key {key:?} is not a number"))?;
                if !(1..=12).contains(&number) {
                    return Err(format!("{origin}: month {number} is outside 1..=12"));
                }
                let names = strings(Some(val), "months", origin)?;
                months.push((number, names));
            }
        }

        let mut currency = Vec::new();
        if let Some(Value::Object(map)) = obj.get("currency") {
            for (tag, aliases) in map {
                if !tag.starts_with("@c:") {
                    return Err(format!(
                        "{origin}: currency tag {tag:?} must start with `@c:`"
                    ));
                }
                for alias in strings(Some(aliases), "currency", origin)? {
                    currency.push((alias, tag.clone()));
                }
            }
        }

        let numbers = obj.get("numbers");
        let decimal_separators = nested_chars(numbers, "decimal_separators", origin)?;
        let thousands_separators = nested_chars(numbers, "thousands_separators", origin)?;

        let sentence = match obj.get("sentence") {
            Some(Value::Object(s)) => SentenceConfig {
                terminators: chars(s.get("terminators"), "terminators", origin)?,
                start_ranges: strings(s.get("start_ranges"), "start_ranges", origin)?,
                abbreviations: strings(s.get("abbreviations"), "abbreviations", origin)?,
            },
            Some(_) => return Err(format!("{origin}: `sentence` must be an object")),
            None => SentenceConfig::default(),
        };

        let locale = obj.get("locale");
        let locale_supported = locale
            .and_then(|v| v.get("supported"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let answer_templates = locale
            .and_then(|v| v.get("answer_templates"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        Ok(LanguagePack {
            code,
            name: obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Unnamed language")
                .to_string(),
            aliases: strings(obj.get("aliases"), "aliases", origin)?,
            script: obj
                .get("script")
                .and_then(Value::as_str)
                .unwrap_or("any")
                .to_string(),
            analyzer,
            default: obj.get("default").and_then(Value::as_bool).unwrap_or(false),
            function_words: strings(obj.get("function_words"), "function_words", origin)?,
            stopwords: strings(obj.get("stopwords"), "stopwords", origin)?,
            stem: match obj.get("stem") {
                Some(v) => Some(parse_stem(v, origin)?),
                None => None,
            },
            cognate: match obj.get("cognate") {
                Some(v) => Some(parse_cognate(v, origin)?),
                None => None,
            },
            currency,
            decimal_separators,
            thousands_separators,
            months,
            date_order: match obj.get("date") {
                Some(d) => strings(d.get("order"), "date.order", origin)?,
                None => Vec::new(),
            },
            sentence,
            locale_supported,
            answer_templates,
        })
    }
}

fn parse_stem(value: &Value, origin: &str) -> Result<StemConfig, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("{origin}: `stem` must be an object"))?;
    let plural = obj.get("plural");
    let final_vowel = obj.get("final_vowel");
    Ok(StemConfig {
        mode: obj
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("suffix")
            .to_string(),
        min_len: obj.get("min_len").and_then(Value::as_u64).unwrap_or(5) as usize,
        ascii_alphabetic: obj
            .get("ascii_alphabetic")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        suffixes: suffix_rules(value, "suffixes", origin)?,
        plural_min_len: plural
            .and_then(|v| v.get("min_len"))
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        plural_keep_suffixes: strings(
            plural.and_then(|v| v.get("keep_suffixes")),
            "plural.keep_suffixes",
            origin,
        )?,
        final_vowel_min_len: final_vowel
            .and_then(|v| v.get("min_len"))
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        final_vowels: chars(
            final_vowel.and_then(|v| v.get("vowels")),
            "final_vowel.vowels",
            origin,
        )?,
    })
}

fn parse_cognate(value: &Value, origin: &str) -> Result<CognateConfig, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| format!("{origin}: `cognate` must be an object"))?;
    let prefix = obj.get("shared_prefix");
    let mut normalizers = Vec::new();
    if let Some(pairs) = obj.get("normalizers") {
        for pair in pairs
            .as_array()
            .ok_or_else(|| format!("{origin}: `normalizers` must be an array"))?
        {
            let pair = pair
                .as_array()
                .filter(|p| p.len() == 2)
                .ok_or_else(|| format!("{origin}: a normalizer must be a [from, to] pair"))?;
            let from = pair[0]
                .as_str()
                .ok_or_else(|| format!("{origin}: normalizer source must be a string"))?;
            let to = pair[1]
                .as_str()
                .ok_or_else(|| format!("{origin}: normalizer target must be a string"))?;
            normalizers.push((from.to_string(), to.to_string()));
        }
    }
    Ok(CognateConfig {
        mode: obj
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("suffix")
            .to_string(),
        min_len: obj.get("min_len").and_then(Value::as_u64).unwrap_or(6) as usize,
        ascii_alphabetic: obj
            .get("ascii_alphabetic")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        normalizers,
        suffixes: suffix_rules(value, "suffixes", origin)?,
        shared_prefix_min_len: prefix
            .and_then(|v| v.get("min_len"))
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        shared_prefix_len: prefix
            .and_then(|v| v.get("prefix_len"))
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize,
    })
}

fn strings(value: Option<&Value>, field: &str, origin: &str) -> Result<Vec<String>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let arr = value
        .as_array()
        .ok_or_else(|| format!("{origin}: `{field}` must be an array of strings"))?;
    arr.iter()
        .map(|item| {
            item.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{origin}: `{field}` must contain only strings"))
        })
        .collect()
}

fn chars(value: Option<&Value>, field: &str, origin: &str) -> Result<Vec<char>, String> {
    let mut out = Vec::new();
    for item in strings(value, field, origin)? {
        let mut it = item.chars();
        match (it.next(), it.next()) {
            (Some(c), None) => out.push(c),
            _ => return Err(format!("{origin}: `{field}` entries must be one character")),
        }
    }
    Ok(out)
}

fn nested_chars(value: Option<&Value>, field: &str, origin: &str) -> Result<Vec<char>, String> {
    chars(value.and_then(|v| v.get(field)), field, origin)
}

fn suffix_rules(value: &Value, field: &str, origin: &str) -> Result<Vec<SuffixRule>, String> {
    let Some(rules) = value.get(field) else {
        return Ok(Vec::new());
    };
    let arr = rules
        .as_array()
        .ok_or_else(|| format!("{origin}: `{field}` must be an array of [suffix, replacement]"))?;
    arr.iter()
        .map(|rule| {
            let pair = rule.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
                format!("{origin}: `{field}` entries must be [suffix, replacement]")
            })?;
            let suffix = pair[0]
                .as_str()
                .ok_or_else(|| format!("{origin}: `{field}` suffix must be a string"))?;
            let replacement = pair[1]
                .as_str()
                .ok_or_else(|| format!("{origin}: `{field}` replacement must be a string"))?;
            Ok(SuffixRule {
                suffix: suffix.to_string(),
                replacement: replacement.to_string(),
            })
        })
        .collect()
}

struct Registry {
    packs: Vec<LanguagePack>,
    by_code: HashMap<String, usize>,
    diagnostics: Vec<String>,
    stem: Option<StemConfig>,
    cognate: Option<CognateConfig>,
    currency: HashMap<String, String>,
    currency_symbols: HashSet<char>,
    number_separators: HashSet<char>,
}

impl Registry {
    fn pack(&self, code: Option<&str>) -> Option<&LanguagePack> {
        let code = code?;
        let key = normalize_code(code);
        if let Some(p) = self.by_code.get(&key) {
            return self.packs.get(*p);
        }
        let primary = key.split('-').next().unwrap_or("");
        self.by_code.get(primary).and_then(|i| self.packs.get(*i))
    }
}

fn normalize_code(code: &str) -> String {
    code.trim().to_lowercase().replace('_', "-")
}

const BUILTIN_PACKS: &[(&str, &str)] = &[
    (
        "data/languages/_base.json",
        include_str!("../../data/languages/_base.json"),
    ),
    (
        "data/languages/en.json",
        include_str!("../../data/languages/en.json"),
    ),
    (
        "data/languages/es.json",
        include_str!("../../data/languages/es.json"),
    ),
    (
        "data/languages/fr.json",
        include_str!("../../data/languages/fr.json"),
    ),
    (
        "data/languages/de.json",
        include_str!("../../data/languages/de.json"),
    ),
    (
        "data/languages/pt.json",
        include_str!("../../data/languages/pt.json"),
    ),
    (
        "data/languages/it.json",
        include_str!("../../data/languages/it.json"),
    ),
    (
        "data/languages/nl.json",
        include_str!("../../data/languages/nl.json"),
    ),
];

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut packs = Vec::new();
        let mut diagnostics = Vec::new();
        for (origin, text) in BUILTIN_PACKS {
            match LanguagePack::from_json(text, origin) {
                Ok(pack) => packs.push(pack),
                Err(err) => panic!("invalid built-in language pack: {err}"),
            }
        }
        for path in external_pack_paths() {
            let text = match fs::read_to_string(&path) {
                Ok(text) => text,
                Err(err) => {
                    diagnostics.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };
            match LanguagePack::from_json(&text, &path.display().to_string()) {
                Ok(pack) => packs.push(pack),
                Err(err) => diagnostics.push(err),
            }
        }

        let mut by_code = HashMap::new();
        for (index, pack) in packs.iter().enumerate() {
            let Some(code) = pack.code() else { continue };
            let mut keys = vec![normalize_code(code)];
            keys.extend(pack.aliases().iter().map(|a| normalize_code(a)));
            for key in keys {
                if let Some(previous) = by_code.insert(key.clone(), index) {
                    diagnostics.push(format!(
                        "language code {key:?} is declared by packs {} and {}; keeping the first",
                        packs[previous].code().unwrap_or("?"),
                        code
                    ));
                    by_code.insert(key, previous);
                }
            }
        }

        let stem = merge_stem(&packs);
        let cognate = merge_cognate(&packs);
        let mut currency = HashMap::new();
        let mut number_separators = HashSet::new();
        for pack in &packs {
            for (alias, tag) in &pack.currency {
                currency.entry(alias.clone()).or_insert_with(|| tag.clone());
            }
            number_separators.extend(pack.decimal_separators.iter().copied());
            number_separators.extend(pack.thousands_separators.iter().copied());
        }
        let currency_symbols = currency
            .keys()
            .filter_map(|alias| {
                let mut chars = alias.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) if !c.is_alphanumeric() => Some(c),
                    _ => None,
                }
            })
            .collect();

        Registry {
            packs,
            by_code,
            diagnostics,
            stem,
            cognate,
            currency,
            currency_symbols,
            number_separators,
        }
    })
}

fn external_pack_paths() -> Vec<PathBuf> {
    let Some(raw) = env::var_os("REBAR_LANGUAGE_PACKS") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in env::split_paths(&raw) {
        if entry.is_dir() {
            let Ok(read) = fs::read_dir(&entry) else {
                continue;
            };
            let mut files: Vec<PathBuf> = read
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.extension().and_then(|e| e.to_str()) == Some("json")
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| !n.starts_with('_') && n != "schema.json")
                            .unwrap_or(false)
                })
                .collect();
            files.sort();
            out.extend(files);
        } else if entry.extension().and_then(|e| e.to_str()) == Some("json") {
            out.push(entry);
        }
    }
    out
}

fn merge_stem(packs: &[LanguagePack]) -> Option<StemConfig> {
    let mut out: Option<StemConfig> = None;
    for pack in packs {
        let Some(cfg) = &pack.stem else { continue };
        match &mut out {
            None => out = Some(cfg.clone()),
            Some(base) => {
                // The first pack owns the gate and post-processing parameters;
                // later packs may only add suffix rules. This is what keeps a
                // new language from loosening an existing language's stem gate.
                base.suffixes.extend(cfg.suffixes.iter().cloned());
                if base.plural_min_len.is_none() {
                    base.plural_min_len = cfg.plural_min_len;
                    base.plural_keep_suffixes = cfg.plural_keep_suffixes.clone();
                }
                if base.final_vowel_min_len.is_none() {
                    base.final_vowel_min_len = cfg.final_vowel_min_len;
                    base.final_vowels = cfg.final_vowels.clone();
                }
            }
        }
    }
    out
}

fn merge_cognate(packs: &[LanguagePack]) -> Option<CognateConfig> {
    let mut out: Option<CognateConfig> = None;
    for pack in packs {
        let Some(cfg) = &pack.cognate else { continue };
        match &mut out {
            None => out = Some(cfg.clone()),
            Some(base) => {
                base.suffixes.extend(cfg.suffixes.iter().cloned());
                base.normalizers.extend(cfg.normalizers.iter().cloned());
                if base.shared_prefix_min_len.is_none() {
                    base.shared_prefix_min_len = cfg.shared_prefix_min_len;
                }
            }
        }
    }
    out
}

/// Every loaded language pack, base first.
pub fn packs() -> &'static [LanguagePack] {
    &registry().packs
}

/// Canonical codes of every loaded language, in detection order.
pub fn codes() -> Vec<&'static str> {
    registry()
        .packs
        .iter()
        .filter_map(|p| p.code.as_deref())
        .collect()
}

/// Non-fatal problems found while loading external packs.
pub fn diagnostics() -> &'static [String] {
    &registry().diagnostics
}

/// The pack for a code or alias, primary subtag only (`es-UY` -> `es`).
pub fn pack(code: Option<&str>) -> Option<&'static LanguagePack> {
    registry().pack(code)
}

/// Analyzer family declared by a pack; unknown codes use generic Unicode.
pub fn analyzer(code: Option<&str>) -> AnalyzerKind {
    registry()
        .pack(code)
        .map(LanguagePack::analyzer)
        .unwrap_or(AnalyzerKind::Unicode)
}

/// Tokenize text with the analyzer family a pack declares.
///
/// Every shipped analyzer keeps the generic Unicode tokenizer except `space`,
/// which is an explicit whitespace split for scripts written without word
/// punctuation. CJK bigrams already live in the generic tokenizer.
pub fn tokenize_for(code: Option<&str>, text: &str) -> Vec<String> {
    match analyzer(code) {
        AnalyzerKind::Space => text.split_whitespace().map(str::to_string).collect(),
        _ => crate::token::tokenize(text),
    }
}

/// Date order declared by a pack (`dmy`, `mdy`, `ymd`), most likely first.
pub fn date_order(code: Option<&str>) -> Vec<String> {
    registry()
        .pack(code)
        .map(|p| p.date_order.clone())
        .unwrap_or_default()
}

/// Guess the language of a token stream by function-word hits.
///
/// Two independent hits are required: a one-word query ("de") is not
/// evidence, and a mixed document falls back to whichever language its
/// function words favour. Ties return `None` (no evidence).
pub fn detect(tokens: &[String]) -> Option<&'static str> {
    let mut best: Option<&'static str> = None;
    let mut best_n = 0usize;
    let mut tie = false;
    for pack in registry().packs.iter().filter(|p| p.code.is_some()) {
        let words = &pack.function_words;
        if words.is_empty() {
            continue;
        }
        let n = tokens
            .iter()
            .filter(|t| {
                let f = fold(t);
                words.iter().any(|w| fold(w) == f)
            })
            .count();
        if n > best_n {
            best = pack.code.as_deref();
            best_n = n;
            tie = false;
        } else if n == best_n && n > 0 {
            tie = true;
        }
    }
    if best_n < 2 || tie {
        None
    } else {
        best
    }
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

fn stop_set() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        registry()
            .packs
            .iter()
            .flat_map(|p| p.stopwords.iter())
            .map(|w| fold(w))
            .collect()
    })
}

/// True when `w` is a function word in any loaded language.
pub fn is_stop_word(w: &str) -> bool {
    stop_set().contains(&fold(w))
}

/// Stopwords of one detected language, folded. Unknown is empty: with no
/// evidence the caller keeps every token.
pub fn stop_words(code: Option<&str>) -> Vec<String> {
    registry()
        .pack(code)
        .map(|p| p.function_words.iter().map(|w| fold(w)).collect())
        .unwrap_or_default()
}

/// Light Romance suffix stripping on the folded form.
///
/// Symmetric by construction and only ever an extra form. The suffix list is
/// pack data; the gate and post-processing belong to the first pack that
/// declares a stem config (`_base.json` for the shipped languages).
pub fn romance_stem(w: &str) -> String {
    let Some(cfg) = &registry().stem else {
        return w.to_string();
    };
    if w.chars().count() < cfg.min_len
        || (cfg.ascii_alphabetic && !w.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return w.to_string();
    }
    let mut s = w.to_string();
    for rule in &cfg.suffixes {
        if s.len() >= rule.suffix.len() + 3 && s.ends_with(&rule.suffix) {
            s.truncate(s.len() - rule.suffix.len());
            s.push_str(&rule.replacement);
            break;
        }
    }
    if let Some(min) = cfg.plural_min_len {
        if s.len() >= min
            && s.ends_with('s')
            && !cfg.plural_keep_suffixes.iter().any(|k| s.ends_with(k))
        {
            s.pop();
        }
    }
    if let Some(min) = cfg.final_vowel_min_len {
        if s.len() >= min
            && s.chars()
                .last()
                .map(|c| cfg.final_vowels.contains(&c))
                .unwrap_or(false)
        {
            s.pop();
        }
    }
    s
}

/// Latinate cognate key: unify English and Romance suffixes so
/// "information"/"información"/"informação" share a key.
///
/// Applied only to folded ASCII alphabetic words of the configured minimum
/// length and only as an extra form. The substitutions are pack data, not a
/// dictionary: they generalize to any word carrying the suffix.
pub fn cognate_key(w: &str) -> String {
    let Some(cfg) = &registry().cognate else {
        return w.to_lowercase();
    };
    let mut lower = w.to_lowercase();
    if lower.chars().count() < cfg.min_len
        || (cfg.ascii_alphabetic && !lower.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return lower;
    }
    for (from, to) in &cfg.normalizers {
        lower = lower.replace(from, to);
    }
    for rule in &cfg.suffixes {
        if lower.len() >= rule.suffix.len() + 2 && lower.ends_with(&rule.suffix) {
            let base = &lower[..lower.len() - rule.suffix.len()];
            return format!("{base}{}", rule.replacement);
        }
    }
    lower
}

fn currency(w: &str) -> Option<&'static str> {
    registry().currency.get(w).map(String::as_str)
}

/// Extra index/query forms for one token: folded, cognate key, stem and
/// currency alias. Never includes `w` itself and never repeats.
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
    // few letters even when no suffix rule unifies them
    // ("electrodo"/"electrode", "presión"/"pressure"). Long words only, so a
    // short function word cannot collide with a content word.
    if let Some(cfg) = &registry().cognate {
        if let Some(min) = cfg.shared_prefix_min_len {
            for base in [w, folded.as_str()] {
                if base.chars().count() >= min
                    && base.bytes().all(|b| b.is_ascii_alphabetic())
                    && base.len() >= cfg.shared_prefix_len
                {
                    push(format!("@p:{}", &base[..cfg.shared_prefix_len]), &mut out);
                }
            }
        }
    }
    out
}

fn month_of(w: &str) -> Option<u32> {
    let f = fold(w).to_lowercase();
    for pack in &registry().packs {
        for (n, names) in &pack.months {
            if names.iter().any(|name| fold(name).to_lowercase() == f) {
                return Some(*n);
            }
        }
    }
    None
}

fn clean_num(s: &str) -> Option<u32> {
    let t = s.trim_matches(|c: char| !c.is_ascii_digit());
    if t.is_empty() {
        None
    } else {
        t.parse().ok()
    }
}

/// `YYYYMMDD` keys for month-name dates: "15 de enero de 2026",
/// "January 15, 2026", "15 janvier 2026", "15. Januar 2026",
/// "15 de janeiro de 2026". Day and year may be on either side of the month
/// name, and small connecting words are ignored.
pub fn month_dates(text: &str) -> Vec<String> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let Some(m) = month_of(t.trim_matches(|c: char| !c.is_alphanumeric())) else {
            continue;
        };
        let day = toks[..i]
            .iter()
            .rev()
            .filter_map(|s| clean_num(s))
            .find(|n| (1..=31).contains(n))
            .or_else(|| {
                toks[i + 1..]
                    .iter()
                    .filter_map(|s| clean_num(s))
                    .find(|n| (1..=31).contains(n))
            });
        let year = toks[i + 1..]
            .iter()
            .chain(toks[..i].iter())
            .filter_map(|s| clean_num(s))
            .find(|n| (1900..=2999).contains(n));
        if let (Some(d), Some(y)) = (day, year) {
            let key = format!("{y:04}{m:02}{d:02}");
            if !out.contains(&key) {
                out.push(key);
            }
        }
    }
    out
}

fn is_number_separator(c: char) -> bool {
    registry().number_separators.contains(&c)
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
        while i < chars.len() && (chars[i].is_ascii_digit() || is_number_separator(chars[i])) {
            i += 1;
        }
        let mut end = i;
        while end > start && is_number_separator(chars[end - 1]) {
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
            if !out.contains(&k) {
                out.push(k);
            }
        }
    };
    let mut seps: Vec<char> = run.chars().filter(|c| is_number_separator(*c)).collect();
    seps.dedup();
    if seps.len() >= 2 {
        let last_sep = run.chars().rev().find(|c| is_number_separator(*c)).unwrap();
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
    if seps.is_empty() {
        push(run.to_string(), &mut out);
        return out;
    }
    let sep = seps[0];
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
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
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
        if c.is_alphanumeric() || registry().currency_symbols.contains(&c) {
            cur.push(c);
        } else if !cur.is_empty() {
            words.push(fold(&cur).to_lowercase());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        words.push(fold(&cur).to_lowercase());
    }
    for w in &words {
        if let Some(c) = currency(w) {
            return Some(c);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_load_without_diagnostics() {
        assert!(diagnostics().is_empty(), "{:?}", diagnostics());
        let codes = codes();
        for expected in ["en", "es", "fr", "de", "pt", "it", "nl"] {
            assert!(
                codes.contains(&expected),
                "{expected} missing from {codes:?}"
            );
        }
    }

    #[test]
    fn invalid_pack_names_the_bad_field() {
        let text = r#"{
          "schema": "rebar-language-pack/v1",
          "code": "xx",
          "name": "Broken",
          "script": "latin",
          "analyzer": "not-a-tokenizer"
        }"#;
        let err = match LanguagePack::from_json(text, "memory") {
            Ok(_) => panic!("invalid analyzer was accepted"),
            Err(err) => err,
        };
        assert!(err.contains("unknown analyzer"), "{err}");
        assert!(err.contains("memory"), "{err}");
    }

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
        assert_eq!(
            detect(&t("the invoice is due and the payment is late")),
            Some("en")
        );
        assert_eq!(
            detect(&t(
                "la factura vence el quince de enero y el pago esta atrasado"
            )),
            Some("es")
        );
        assert_eq!(
            detect(&t("le potager et les tomates sont dans le jardin")),
            Some("fr")
        );
        assert_eq!(
            detect(&t(
                "der Wasserfilter ist mit Aktivkohle und das Wasser ist hart"
            )),
            Some("de")
        );
        assert_eq!(
            detect(&t("a horta e os tomates sao para o verao")),
            Some("pt")
        );
        assert_eq!(
            detect(&t("il pomodoro e maturo e la pianta ha bisogno di acqua")),
            Some("it")
        );
        assert_eq!(
            detect(&t("de factuur is voor het onderhoud en de betaling")),
            Some("nl")
        );
        assert_eq!(detect(&t("xyz abc")), None);
    }

    #[test]
    fn analyzer_kinds_are_declarative() {
        assert_eq!(analyzer(Some("en")), AnalyzerKind::Latin);
        assert_eq!(analyzer(None), AnalyzerKind::Unicode);
        assert_eq!(analyzer(Some("zz")), AnalyzerKind::Unicode);
        assert_eq!(AnalyzerKind::parse("cjk"), Some(AnalyzerKind::Cjk));
        assert_eq!(AnalyzerKind::parse("space"), Some(AnalyzerKind::Space));
        assert_eq!(AnalyzerKind::parse("nope"), None);
        assert_eq!(
            tokenize_for(Some("en"), "Café au lait"),
            vec!["café", "au", "lait"]
        );
    }

    #[test]
    fn unknown_language_keeps_generic_retrieval() {
        assert!(pack(Some("zz")).is_none());
        assert!(stop_words(Some("zz")).is_empty());
        assert!(!variants("café").is_empty());
        assert_eq!(month_dates("15 enero 2026"), vec!["20260115"]);
        assert_eq!(date_order(Some("es"))[0], "dmy");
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
        assert_eq!(month_dates("15 marzo 2026"), vec!["20260315"]);
        assert_eq!(month_dates("15 maart 2026"), vec!["20260315"]);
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

    #[test]
    fn golden_corpus_per_language() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/languages/golden");
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        files.sort();
        assert!(!files.is_empty(), "no golden files in {}", dir.display());

        for path in files {
            let text = fs::read_to_string(&path).unwrap();
            let golden: Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let code = golden["code"].as_str().unwrap();
            assert!(pack(Some(code)).is_some(), "no pack for golden {code}");

            for case in golden["detect"].as_array().unwrap() {
                let input = case[0].as_str().unwrap();
                let expected = case[1].as_str();
                assert_eq!(
                    detect(&crate::token::tokenize(input)),
                    expected,
                    "{code} detect {input:?}"
                );
            }
            for case in golden["fold"].as_array().unwrap() {
                assert_eq!(
                    fold(case[0].as_str().unwrap()),
                    case[1].as_str().unwrap(),
                    "{code} fold"
                );
            }
            for case in golden["stem"].as_array().unwrap() {
                assert_eq!(
                    romance_stem(case[0].as_str().unwrap()),
                    case[1].as_str().unwrap(),
                    "{code} stem"
                );
            }
            for case in golden["cognate_pairs"].as_array().unwrap() {
                let a = cognate_key(&fold(case[0].as_str().unwrap()));
                let b = cognate_key(&fold(case[1].as_str().unwrap()));
                assert_eq!(a, b, "{code} cognate {:?}", case);
            }
            for case in golden["month_dates"].as_array().unwrap() {
                let expected: Vec<String> = case[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                assert_eq!(
                    month_dates(case[0].as_str().unwrap()),
                    expected,
                    "{code} month date"
                );
            }
            for case in golden["numeric_keys"].as_array().unwrap() {
                let expected: Vec<String> = case[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                assert_eq!(
                    numeric_keys(case[0].as_str().unwrap()),
                    expected,
                    "{code} numeric"
                );
            }
            for case in golden["variants_include"].as_array().unwrap() {
                let got = variants(case[0].as_str().unwrap());
                assert!(
                    got.contains(&case[1].as_str().unwrap().to_string()),
                    "{code} variants {:?}",
                    case
                );
            }

            let pack = pack(Some(code)).unwrap();
            let meta = &golden["pack"];
            assert_eq!(pack.analyzer().as_str(), meta["analyzer"].as_str().unwrap());
            assert_eq!(
                pack.locale_supported(),
                meta["locale_supported"].as_bool().unwrap()
            );
            assert_eq!(
                pack.answer_templates(),
                meta["answer_templates"].as_bool().unwrap()
            );
            let month = meta["month"].as_array().unwrap();
            let month_number = month[0].as_u64().unwrap() as u32;
            let month_name = month[1].as_str().unwrap();
            assert!(
                pack.months()
                    .iter()
                    .any(|(n, names)| *n == month_number
                        && names.iter().any(|name| name == month_name)),
                "{code} month {month_name}"
            );
        }
    }
}
