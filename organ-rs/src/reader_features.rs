//! Structured reader features: the part of the reranker that is not a bag of
//! hashed words.
//!
//! The hashed cross-encoder in [`crate::reader`] can learn that a passage
//! shares words with a question; it cannot, from one example, learn that a
//! turn dated two years after the question is usually the wrong turn, that a
//! question in the first person is about the user's turns, or that a dollar
//! amount cannot answer a question about days. Those are deterministic facts
//! about the pair, so they are computed here, once, and the learned part only
//! has to weight forty-eight buckets instead of rediscovering them.
//!
//! This module is a contract with `training/reader_features.py`: the feature
//! names, the bucket counts, every bucket function and the stop list are
//! duplicated there, and `training/reader_feature_fixtures.json` is read by
//! both test suites. Editing one side alone changes the meaning of an
//! exported model silently, which is exactly what the fixtures exist to
//! catch.
//!
//! Six features, forty-eight buckets:
//!
//! ```text
//! date      9  distance between the question's date and the passage's
//! speaker   4  question's wanted speaker vs the turn's speaker
//! qtype    16  question shape x whether the passage can support it
//! unit      7  units asked for vs units present
//! validity  6  current/past/update/conflict cues and recency
//! coverage  6  share of the question's content words present
//! ```
//!
//! Nothing here reads an archive or allocates per hit beyond the token
//! vectors the hashed side already builds; one call is linear in the two
//! texts and bounded by them.

use crate::token::tokenize;

pub const FEATURE_NAMES: [&str; 6] =
    ["date", "speaker", "qtype", "unit", "validity", "coverage"];
pub const FEATURE_BUCKETS: [usize; 6] = [9, 4, 16, 7, 6, 6];
pub const FEATURE_TOTAL: usize = 48;

/// One (question, passage) pair, with the metadata the caller may know.
///
/// Every field but the two texts is optional: the CLI has only text, while
/// the daemon op carries the turn's date and speaker because the archive
/// already parsed them. A missing date is not "today"; it is unknown, and the
/// date feature says so in bucket 0 instead of guessing.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReaderInput<'a> {
    pub question: &'a str,
    pub doc: &'a str,
    pub question_date: Option<&'a str>,
    pub doc_date: Option<&'a str>,
    pub speaker: Option<&'a str>,
}

impl<'a> ReaderInput<'a> {
    pub fn new(question: &'a str, doc: &'a str) -> Self {
        Self { question, doc, ..Self::default() }
    }

    pub fn with_dates(mut self, question_date: Option<&'a str>,
                      doc_date: Option<&'a str>) -> Self {
        self.question_date = question_date;
        self.doc_date = doc_date;
        self
    }

    pub fn with_speaker(mut self, speaker: Option<&'a str>) -> Self {
        self.speaker = speaker;
        self
    }
}

/// The bucket of every feature, in [`FEATURE_NAMES`] order.
pub fn feature_buckets(input: &ReaderInput<'_>) -> [usize; 6] {
    [
        date_bucket(input),
        speaker_bucket(input),
        qtype_bucket(input),
        unit_bucket(input),
        validity_bucket(input),
        coverage_bucket(input),
    ]
}

/// The weight offset of a feature inside the flat feature vector.
pub fn feature_offset(index: usize) -> usize {
    FEATURE_BUCKETS[..index].iter().sum()
}

/// A deterministic, model-free ranking score for the same pair.
///
/// Used when no learned artifact is configured: the daemon still answers a
/// rerank request, with the hand weights below and `"mode":"heuristic"` in
/// the reply, so a deployment without a model degrades to an explainable
/// order instead of an error. The weights only encode the sign a bucket was
/// designed with (a matching date helps, a future passage hurts, ...); they
/// are not fitted and are not a substitute for the learned model.
pub fn heuristic_score(input: &ReaderInput<'_>) -> f32 {
    const W: [&[f32]; 6] = [
        // date: none, same day, week, month, year past, far past, future,
        // explicit target, unparsable
        &[0.0, 0.60, 0.45, 0.30, 0.15, 0.05, -0.20, 0.80, 0.0],
        // speaker: none, match, mismatch, doc speaker but no target
        &[0.0, 0.35, -0.45, 0.0],
        // qtype: supported 0..7, unsupported 8..15
        &[0.35, 0.35, 0.25, 0.25, 0.20, 0.15, 0.25, 0.10,
          -0.10, -0.10, -0.15, -0.15, -0.10, -0.05, -0.10, -0.05],
        // unit: none, same, compatible, incompatible, asked/no unit,
        // no ask/doc unit, many
        &[0.0, 0.45, 0.25, -0.40, -0.10, 0.0, -0.05],
        // validity: none, current, past, update, conflict, mixed
        &[0.0, 0.30, -0.15, 0.35, -0.20, 0.0],
        // coverage: none, <1/3, <2/3, <1, all, exact phrase
        &[0.0, 0.10, 0.20, 0.35, 0.45, 0.60],
    ];
    let buckets = feature_buckets(input);
    let mut score = 0.0;
    for (i, bucket) in buckets.iter().enumerate() {
        score += W[i][*bucket];
    }
    score
}

// ---------------------------------------------------------------- dates

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Date {
    pub year: i32,
    pub month: u32,
    pub day: u32,
}

/// Days since 1970-01-01 (Howard Hinnant's civil calendar algorithm).
pub fn days_from_civil(date: Date) -> i64 {
    let y = if date.month <= 2 { date.year - 1 } else { date.year } as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = date.month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5
        + date.day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_date_bytes(text: &str, start: usize) -> Option<(Date, usize)> {
    let bytes = text.as_bytes();
    let digits = |from: usize, n: usize| -> Option<u32> {
        if from + n > bytes.len() {
            return None;
        }
        let mut value = 0u32;
        for i in 0..n {
            let b = bytes[from + i];
            if !b.is_ascii_digit() {
                return None;
            }
            value = value * 10 + (b - b'0') as u32;
        }
        Some(value)
    };
    let year = digits(start, 4)?;
    let sep = *bytes.get(start + 4)?;
    if sep != b'-' && sep != b'/' {
        return None;
    }
    let month = digits(start + 5, 2)
        .or_else(|| digits(start + 5, 1))?;
    let consumed_month = if digits(start + 5, 2).is_some() { 2 } else { 1 };
    let at = start + 5 + consumed_month;
    if *bytes.get(at)? != sep {
        return None;
    }
    let day = digits(at + 1, 2).or_else(|| digits(at + 1, 1))?;
    let consumed_day = if digits(at + 1, 2).is_some() { 2 } else { 1 };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some((Date { year: year as i32, month, day }, at + 1 + consumed_day))
}

/// The first YYYY-MM-DD or YYYY/MM/DD date in the text.
pub fn find_date(text: &str) -> Option<Date> {
    let bytes = text.as_bytes();
    for start in 0..bytes.len().saturating_sub(9) {
        if start > 0 && bytes[start - 1].is_ascii_digit() {
            continue;
        }
        if let Some((date, _)) = parse_date_bytes(text, start) {
            return Some(date);
        }
    }
    None
}

pub fn parse_date(text: &str) -> Option<Date> {
    let text = text.trim();
    let (date, used) = parse_date_bytes(text, 0)?;
    if text[used..].trim().is_empty() { Some(date) } else { None }
}

fn date_of(explicit: Option<&str>, text: &str) -> Option<Date> {
    explicit.and_then(parse_date).or_else(|| find_date(text))
}

fn date_bucket(input: &ReaderInput<'_>) -> usize {
    let question = date_of(input.question_date, input.question);
    let doc = date_of(input.doc_date, input.doc);
    let (q, d) = match (question, doc) {
        (Some(q), Some(d)) => (q, d),
        (Some(_), None) | (None, Some(_)) => return 0,
        (None, None) => {
            return if input.question_date.is_some() || input.doc_date.is_some() {
                8
            } else {
                0
            }
        }
    };
    // A date written in the question is a target, not merely a reference
    // point: "what did I do on 2023-04-10" wants the passage dated that day.
    if let Some(target) = find_date(input.question) {
        if target == d {
            return 7;
        }
    }
    let diff = days_from_civil(d) - days_from_civil(q);
    if diff > 0 {
        return 6; // the passage is dated after the question
    }
    match -diff {
        0..=1 => 1,
        2..=7 => 2,
        8..=31 => 3,
        32..=365 => 4,
        _ => 5,
    }
}

// -------------------------------------------------------------- speaker

fn speaker_target(question: &str) -> u8 {
    let q = question.to_lowercase();
    let assistant = ["you said", "you told", "you mentioned", "your advice",
                     "you recommend", "did you", "have you"]
        .iter().any(|cue| q.contains(cue));
    let user = ["i said", "i told", "i mentioned", "my ", " i ", "did i",
                "have i", "i've", "i'm"]
        .iter().any(|cue| q.contains(cue));
    match (assistant, user) {
        (true, false) => 2,
        (false, true) => 1,
        _ => 0,
    }
}

fn doc_speaker(input: &ReaderInput<'_>) -> u8 {
    if let Some(raw) = input.speaker {
        let low = raw.to_lowercase();
        if low.contains("user") || low == "human" {
            return 1;
        }
        if low.contains("assistant") || low == "ai" || low == "bot" {
            return 2;
        }
    }
    // The rendered transcript heading carries the speaker: the last heading
    // that names one wins, because a section starts at its heading.
    let mut found = 0;
    for line in input.doc.lines().take(40) {
        let low = line.trim().to_lowercase();
        if !low.starts_with('#') {
            continue;
        }
        if low.contains("assistant") {
            found = 2;
        } else if low.contains("user") || low.contains("human") {
            found = 1;
        }
    }
    found
}

fn speaker_bucket(input: &ReaderInput<'_>) -> usize {
    let want = speaker_target(input.question);
    let got = doc_speaker(input);
    match (want, got) {
        (0, _) => 0,
        (_, 0) => 0,
        (w, g) if w == g => 1,
        _ => 2,
    }
}

// ---------------------------------------------------------------- qtype

/// Question shape: 0 date, 1 number, 2 person, 3 place, 4 preference,
/// 5 yes/no, 6 duration, 7 other.
pub fn qtype(question: &str) -> usize {
    let q = question.to_lowercase();
    let starts = |words: &[&str]| words.iter().any(|w| q.starts_with(w));
    if q.contains("how long") || q.contains("how many days between")
        || q.contains("duration") || q.contains("how old") {
        return 6;
    }
    if starts(&["when", "what date", "which year", "what day", "what time"])
        || q.contains(" what date") || q.contains(" which year") {
        return 0;
    }
    if starts(&["how many", "how much"]) || q.contains(" total ")
        || q.starts_with("total ") || q.contains(" average ") {
        return 1;
    }
    if starts(&["who", "whose", "whom"]) {
        return 2;
    }
    if starts(&["where"]) {
        return 3;
    }
    if q.contains("prefer") || q.contains("favorite") || q.contains("favourite")
        || q.contains("like better") {
        return 4;
    }
    if starts(&["did", "do", "does", "is", "are", "was", "were", "have", "has",
                "can", "could", "should", "would", "will", "am"]) {
        return 5;
    }
    7
}

fn has_digit(text: &str) -> bool {
    text.bytes().any(|b| b.is_ascii_digit())
}

fn has_time_unit(text: &str) -> bool {
    let t = text.to_lowercase();
    ["day", "week", "month", "year", "hour"]
        .iter().any(|u| t.contains(u))
}

fn has_proper_noun(text: &str) -> bool {
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.len() < 2 {
            continue;
        }
        let mut chars = word.chars();
        if let (Some(first), Some(second)) = (chars.next(), chars.next()) {
            if first.is_uppercase() && second.is_lowercase() {
                return true;
            }
        }
    }
    false
}

fn qtype_supported(kind: usize, doc: &str) -> bool {
    match kind {
        0 => find_date(doc).is_some() || has_time_unit(doc),
        1 => has_digit(doc),
        2 => has_proper_noun(doc),
        3 => has_proper_noun(doc),
        4 => {
            let d = doc.to_lowercase();
            ["prefer", "favorite", "favourite", "like", "love", "enjoy"]
                .iter().any(|w| d.contains(w))
        }
        5 => {
            let d = doc.to_lowercase();
            ["yes", "no", "did", "not", "never", "always"]
                .iter().any(|w| d.contains(w))
        }
        6 => has_time_unit(doc),
        _ => !tokenize(doc).is_empty() || has_digit(doc) || has_proper_noun(doc),
    }
}

fn qtype_bucket(input: &ReaderInput<'_>) -> usize {
    let kind = qtype(input.question);
    if qtype_supported(kind, input.doc) {
        kind
    } else {
        8 + kind
    }
}

// ----------------------------------------------------------------- unit

const UNIT_DAY: u16 = 1 << 0;
const UNIT_WEEK: u16 = 1 << 1;
const UNIT_MONTH: u16 = 1 << 2;
const UNIT_YEAR: u16 = 1 << 3;
const UNIT_HOUR: u16 = 1 << 4;
const UNIT_MONEY: u16 = 1 << 5;
const UNIT_PERCENT: u16 = 1 << 6;
const UNIT_DISTANCE: u16 = 1 << 7;
const UNIT_MASS: u16 = 1 << 8;
const UNIT_COUNT: u16 = 1 << 9;
const UNIT_TIME: u16 = UNIT_DAY | UNIT_WEEK | UNIT_MONTH | UNIT_YEAR | UNIT_HOUR;

fn unit_mask(text: &str) -> u16 {
    let low = text.to_lowercase();
    let mut mask = 0;
    let has = |words: &[&str]| words.iter().any(|w| low.contains(w));
    if has(&[" day", " days", "daily"]) { mask |= UNIT_DAY; }
    if has(&[" week", " weeks", "weekly"]) { mask |= UNIT_WEEK; }
    if has(&[" month", " months", "monthly"]) { mask |= UNIT_MONTH; }
    if has(&[" year", " years", "annual", "yearly"]) { mask |= UNIT_YEAR; }
    if has(&[" hour", " hours", "hrs"]) { mask |= UNIT_HOUR; }
    if has(&["$", " dollar", " usd", "eur", "€", "£", "how much"]) {
        mask |= UNIT_MONEY;
    }
    if has(&["%", " percent"]) { mask |= UNIT_PERCENT; }
    if has(&[" km", " kilometer", " kilometre", " mile", " meter", " metre"]) {
        mask |= UNIT_DISTANCE;
    }
    if has(&[" kg", " kilogram", " pound", " lbs", " grams"]) { mask |= UNIT_MASS; }
    if has_digit(&low) { mask |= UNIT_COUNT; }
    mask
}

fn unit_bucket(input: &ReaderInput<'_>) -> usize {
    let q = unit_mask(input.question);
    let d = unit_mask(input.doc);
    // COUNT is "a number is present", not a unit; it only matters when the
    // other side named a real unit.
    let q_real = q & !UNIT_COUNT;
    let d_real = d & !UNIT_COUNT;
    if d_real.count_ones() > 1 {
        return 6;
    }
    if q_real != 0 && q_real & d_real != 0 {
        return 1;
    }
    if q_real != 0 && d_real != 0 {
        if q_real & UNIT_TIME != 0 && d_real & UNIT_TIME != 0 {
            return 2;
        }
        return 3;
    }
    if q_real != 0 && d & UNIT_COUNT != 0 {
        return 4;
    }
    if q_real == 0 && d_real != 0 {
        return 5;
    }
    0
}

// ------------------------------------------------------------- validity

fn validity_bucket(input: &ReaderInput<'_>) -> usize {
    let doc = input.doc.to_lowercase();
    let has = |cues: &[&str]| cues.iter().any(|c| doc.contains(c));
    let current = has(&["currently", " now ", "still", "these days",
                        "at present", "right now", " as of "]);
    let past = has(&["used to", "previously", "no longer", "back then",
                     "at the time", " in the past", "before "]);
    let update = has(&["changed to", "moved to", "switched to", "updated",
                       "is now", "turned into", "instead of"]);
    let conflict = has(&["however", "actually", "instead", "but "]);
    let recent = match (date_of(input.doc_date, input.doc),
                        date_of(input.question_date, input.question)) {
        (Some(d), Some(q)) => (days_from_civil(q) - days_from_civil(d)).abs() <= 31,
        _ => false,
    };
    if current && past {
        5
    } else if update {
        3
    } else if current || recent {
        1
    } else if past {
        2
    } else if conflict {
        4
    } else {
        0
    }
}

// ------------------------------------------------------------- coverage

const STOP: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "whom", "how", "why", "when", "where", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "and", "or", "not", "do", "does", "did",
    "i", "my", "me", "you", "your", "it", "its", "this", "that", "these",
    "those", "there", "have", "has", "had", "be", "been", "can", "could",
    "would", "should", "will", "about", "as", "if", "than", "then", "so",
];

fn content_tokens(text: &str) -> Vec<String> {
    tokenize(text).into_iter()
        .filter(|t| !STOP.contains(&t.as_str()))
        .collect()
}

fn coverage_bucket(input: &ReaderInput<'_>) -> usize {
    let wanted = content_tokens(input.question);
    if wanted.is_empty() {
        return 0;
    }
    let doc_tokens = tokenize(input.doc);
    let matched = wanted.iter()
        .filter(|w| doc_tokens.iter().any(|t| t == *w))
        .count();
    let ratio = matched as f32 / wanted.len() as f32;
    let question = input.question.to_lowercase()
        .split_whitespace().collect::<Vec<_>>().join(" ");
    let doc = input.doc.to_lowercase()
        .split_whitespace().collect::<Vec<_>>().join(" ");
    if !question.is_empty() && doc.contains(&question) {
        return 5;
    }
    if matched == 0 {
        0
    } else if ratio < 1.0 / 3.0 {
        1
    } else if ratio < 2.0 / 3.0 {
        2
    } else if ratio < 1.0 {
        3
    } else {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shared with training/reader_features_test.py.
    const FIXTURES: &str = include_str!("../../training/reader_feature_fixtures.json");

    fn fixture_cases() -> Vec<serde_json::Value> {
        let parsed: serde_json::Value = serde_json::from_str(FIXTURES).unwrap();
        parsed.as_array().unwrap().clone()
    }

    #[test]
    fn fixtures_match_the_python_side() {
        for case in fixture_cases() {
            let input = ReaderInput {
                question: case["question"].as_str().unwrap_or(""),
                doc: case["doc"].as_str().unwrap_or(""),
                question_date: case["question_date"].as_str(),
                doc_date: case["doc_date"].as_str(),
                speaker: case["speaker"].as_str(),
            };
            let got: Vec<usize> = feature_buckets(&input).to_vec();
            let want: Vec<usize> = case["buckets"].as_array().unwrap().iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(got, want, "case {}", case["name"]);
        }
    }

    #[test]
    fn bucket_counts_sum_to_the_contract() {
        assert_eq!(FEATURE_BUCKETS.iter().sum::<usize>(), FEATURE_TOTAL);
        assert_eq!(feature_offset(0), 0);
        assert_eq!(feature_offset(6), FEATURE_TOTAL);
        for (i, name) in FEATURE_NAMES.iter().enumerate() {
            assert!(!name.is_empty(), "{i}");
        }
    }

    #[test]
    fn dates_round_trip_and_order() {
        let d = parse_date("2023-04-10").unwrap();
        assert_eq!(d, Date { year: 2023, month: 4, day: 10 });
        assert_eq!(days_from_civil(d) - days_from_civil(parse_date("2023-04-03").unwrap()), 7);
        assert_eq!(find_date("Session s1 - 2023/04/10 (Mon) 23:07"),
                   Some(Date { year: 2023, month: 4, day: 10 }));
        assert_eq!(find_date("no date here"), None);
        assert_eq!(parse_date("2023-4-1"), Some(Date { year: 2023, month: 4, day: 1 }));
    }

    #[test]
    fn a_passage_after_the_question_is_bucketed_as_future() {
        let input = ReaderInput::new("what did I buy?", "receipt")
            .with_dates(Some("2023-04-10"), Some("2023-05-10"));
        assert_eq!(date_bucket(&input), 6);
        let same = ReaderInput::new("what did I buy?", "receipt")
            .with_dates(Some("2023-04-10"), Some("2023-04-10"));
        assert_eq!(date_bucket(&same), 1);
    }

    #[test]
    fn speaker_is_read_from_metadata_or_the_heading_chain() {
        let user = ReaderInput::new("what did I say about the car?",
                                    "### User: 2023-04-10\nthe car needs tyres");
        assert_eq!(speaker_target(user.question), 1);
        assert_eq!(doc_speaker(&user), 1);
        assert_eq!(speaker_bucket(&user), 1);
        let wrong = ReaderInput::new(
            "what did I say about the car?",
            "### Assistant: 2023-04-10\nyou should check the tyres");
        assert_eq!(speaker_bucket(&wrong), 2);
        let meta = ReaderInput::new("what did you recommend?",
                                    "anything").with_speaker(Some("Assistant"));
        assert_eq!(speaker_bucket(&meta), 1);
    }

    #[test]
    fn unit_feature_separates_money_from_time() {
        let money = ReaderInput::new("how much did it cost?", "it cost $40");
        assert_eq!(unit_bucket(&money), 1);
        let wrong = ReaderInput::new("how many days was the trip?", "it cost $40");
        assert_eq!(unit_bucket(&wrong), 3);
        let compatible = ReaderInput::new("how many weeks?", "14 days");
        assert_eq!(unit_bucket(&compatible), 2);
    }

    #[test]
    fn validity_prefers_current_and_flags_mixed_cues() {
        let current = ReaderInput::new("where do I live now?",
                                       "I currently live in Montevideo");
        assert_eq!(validity_bucket(&current), 1);
        let past = ReaderInput::new("where do I live?",
                                    "I used to live in Buenos Aires");
        assert_eq!(validity_bucket(&past), 2);
        let mixed = ReaderInput::new(
            "where do I live?",
            "I used to live there but I currently live in Montevideo");
        assert_eq!(validity_bucket(&mixed), 5);
    }

    #[test]
    fn coverage_counts_content_words_not_stop_words() {
        let all = ReaderInput::new(
            "what is the tide clock setting?",
            "the tide clock setting is high");
        assert_eq!(coverage_bucket(&all), 4);
        let exact = ReaderInput::new("tide clock", "the tide clock shows it");
        assert_eq!(coverage_bucket(&exact), 5);
        let none = ReaderInput::new("what is the tide clock setting?",
                                    "turn the compost heap");
        assert_eq!(coverage_bucket(&none), 0);
    }

    #[test]
    fn features_are_deterministic() {
        let input = ReaderInput::new("when did I move to Montevideo?",
                                     "### User: 2022-01-03\nI moved to Montevideo in January")
            .with_dates(Some("2023-04-10"), Some("2022-01-03"))
            .with_speaker(Some("User"));
        assert_eq!(feature_buckets(&input), feature_buckets(&input));
        assert_eq!(heuristic_score(&input), heuristic_score(&input));
    }

    #[test]
    fn every_feature_stays_inside_its_bucket_count() {
        let texts = ["", "hello", "2023-04-10 $40 3 weeks User: I said",
                     "when did I pay 40 dollars? use the km and kg values"];
        for q in texts {
            for d in texts {
                let input = ReaderInput::new(q, d);
                for (i, bucket) in feature_buckets(&input).iter().enumerate() {
                    assert!(*bucket < FEATURE_BUCKETS[i], "{i}: {bucket}");
                }
            }
        }
    }
}
