//! Tiny hashed cross-encoder for the reader reranker (CPU serving).
//!
//! The Python student in `training/reader_student.py` is the training half;
//! this is the serving half, and the two are one contract:
//!
//! * tokens are [`crate::token::tokenize`] output (word runs, lowercased,
//!   length >= 2), capped at `token_cap` per side;
//! * hashes are [`crate::learned::fnv1a`];
//! * the interaction bucket is `((h_q * FNV_PRIME) ^ h_d) % i_buckets`,
//!   written as a mix rather than a hash of the concatenation so the training
//!   batch can build it by broadcasting two hash vectors;
//! * the score is `dot(mean(q_emb), mean(d_emb)) + mean(i_w) + bias`, plus the
//!   structured feature terms in version 2.
//!
//! The artifact is deliberately boring: magic, a JSON header a human can
//! read, then little-endian f32 arrays in a fixed order. Version 1 carries
//! only the hashed tables; version 2 appends one weight per structured
//! feature bucket ([`crate::reader_features`]). A v1 artifact still loads and
//! scores exactly as it did, and an unknown feature name in a v2 header is
//! skipped by name while its weights are still consumed, so an older binary
//! reads a newer artifact without misaligning the array.
//!
//! The parity fixtures in the test module are duplicated in
//! `training/reader_student_test.py`; editing one side alone breaks the
//! exported model silently, which is exactly what those gates exist for.

use std::path::Path;

use crate::learned::fnv1a;
use crate::reader_features::{feature_buckets, ReaderInput, FEATURE_NAMES};
use crate::token::tokenize;

pub const MAGIC: &[u8; 8] = b"ORGRDR1\0";
pub const FEATURE_SPEC: &str = "hash-ce-v2";
/// The version 1 header string, still accepted so an old artifact loads.
pub const LEGACY_FEATURE_SPEC: &str = "hash-ce-v1";
pub const FNV_PRIME: u64 = 0x100_0000_01b3;
/// Upper bound on the structured feature table. The shipped spec is 48
/// buckets; the cap keeps a malformed header from turning the artifact into
/// an unbounded allocation.
pub const FEATURE_BUCKET_CAP: usize = 4096;

#[derive(Clone, Debug, Default)]
pub struct ReaderModel {
    pub dim: usize,
    pub q_buckets: usize,
    pub d_buckets: usize,
    pub i_buckets: usize,
    pub token_cap: usize,
    pub q_emb: Vec<f32>,
    pub d_emb: Vec<f32>,
    pub i_w: Vec<f32>,
    /// Structured features this artifact carries, in weight order. A name the
    /// binary does not know is kept here (its weights are positional) but is
    /// skipped when scoring.
    pub features: Vec<String>,
    /// Bucket count per entry of `features`.
    pub feature_buckets: Vec<usize>,
    /// Flat feature weights, concatenated in `features` order.
    pub f_w: Vec<f32>,
    pub bias: f32,
}

fn header_int(header: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\":", key);
    let start = header.find(&needle)? + needle.len();
    let rest = header[start..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// The integers of a JSON array field, e.g. `"feature_buckets":[9,4,16]`.
fn header_int_array(header: &str, key: &str) -> Option<Vec<usize>> {
    let needle = format!("\"{}\":", key);
    let start = header.find(&needle)? + needle.len();
    let rest = header[start..].trim_start();
    let rest = rest.strip_prefix('[')?;
    let end = rest.find(']')?;
    let mut out = Vec::new();
    for part in rest[..end].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        out.push(part.parse().ok()?);
    }
    Some(out)
}

/// The strings of a JSON array field, e.g. `"features":["date","speaker"]`.
fn header_str_array(header: &str, key: &str) -> Option<Vec<String>> {
    let needle = format!("\"{}\":", key);
    let start = header.find(&needle)? + needle.len();
    let rest = header[start..].trim_start();
    let rest = rest.strip_prefix('[')?;
    let end = rest.find(']')?;
    let mut out = Vec::new();
    for part in rest[..end].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let part = part.strip_prefix('"')?.strip_suffix('"')?;
        out.push(part.to_string());
    }
    Some(out)
}

fn json_str_array(values: &[String]) -> String {
    let parts: Vec<String> = values.iter()
        .map(|v| format!("\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    format!("[{}]", parts.join(","))
}

fn json_usize_array(values: &[usize]) -> String {
    let parts: Vec<String> = values.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(","))
}

impl ReaderModel {
    pub fn params(&self) -> usize {
        self.dim * (self.q_buckets + self.d_buckets) + self.i_buckets
            + self.f_w.len() + 1
    }

    /// The index of a feature in the shared contract, or None when this
    /// binary does not know it.
    pub fn known_feature(name: &str) -> Option<usize> {
        FEATURE_NAMES.iter().position(|n| *n == name)
    }

    /// Names this artifact carries that this binary cannot compute.
    pub fn unknown_features(&self) -> Vec<&str> {
        self.features.iter().map(String::as_str)
            .filter(|n| Self::known_feature(n).is_none()).collect()
    }

    /// The artifact's feature names this binary can compute, in weight order.
    pub fn known_features(&self) -> Vec<&str> {
        self.features.iter().map(String::as_str)
            .filter(|n| Self::known_feature(n).is_some()).collect()
    }

    /// Feature negotiation: what a caller asked for, kept only when the
    /// artifact carries it and this binary knows it.
    ///
    /// An empty request means "everything the artifact has"; a request whose
    /// names are all absent returns an empty list, and the caller decides
    /// whether that is a fallback or an error. The order is always the
    /// artifact's, never the request's, so two callers that ask for the same
    /// set in a different order score identically.
    pub fn negotiate(&self, requested: &[String]) -> Vec<String> {
        self.features.iter()
            .filter(|name| requested.is_empty()
                    || requested.iter().any(|r| r == *name))
            .filter(|name| Self::known_feature(name).is_some())
            .cloned()
            .collect()
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 12 || &buf[0..8] != MAGIC {
            return Err("bad reader model magic".into());
        }
        let header_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        if buf.len() < 12 + header_len {
            return Err("truncated reader model header".into());
        }
        let header = std::str::from_utf8(&buf[12..12 + header_len])
            .map_err(|_| "reader header is not utf-8")?;
        if !header.contains(FEATURE_SPEC) && !header.contains(LEGACY_FEATURE_SPEC) {
            return Err(format!(
                "reader feature spec is neither {FEATURE_SPEC} nor {LEGACY_FEATURE_SPEC}"));
        }
        let get = |key: &str| header_int(header, key)
            .ok_or_else(|| format!("reader header misses {key}"));
        let dim = get("dim")?;
        let q_buckets = get("q_buckets")?;
        let d_buckets = get("d_buckets")?;
        let i_buckets = get("i_buckets")?;
        let token_cap = get("token_cap")?;
        if dim == 0 || q_buckets == 0 || d_buckets == 0 || i_buckets == 0 {
            return Err("reader header has a zero dimension".into());
        }
        // A v1 header has neither field: no structured features, and the
        // artifact is exactly the hashed cross-encoder it always was.
        let features = header_str_array(header, "features").unwrap_or_default();
        let feature_buckets = header_int_array(header, "feature_buckets")
            .unwrap_or_default();
        if features.len() != feature_buckets.len() {
            return Err("reader header features and feature_buckets differ in length".into());
        }
        let feature_total: usize = feature_buckets.iter().sum();
        if feature_total > FEATURE_BUCKET_CAP {
            return Err(format!("reader feature table exceeds {FEATURE_BUCKET_CAP} buckets"));
        }
        if feature_buckets.iter().any(|n| *n == 0) {
            return Err("reader header has a zero-width feature".into());
        }
        let mut off = 12 + header_len;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            if buf.len() < off + n * 4 {
                return Err("truncated reader weights".into());
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let at = off + i * 4;
                out.push(f32::from_le_bytes(buf[at..at + 4].try_into().unwrap()));
            }
            off += n * 4;
            Ok(out)
        };
        let q_emb = take(q_buckets * dim)?;
        let d_emb = take(d_buckets * dim)?;
        let i_w = take(i_buckets)?;
        let f_w = take(feature_total)?;
        let bias = take(1)?[0];
        Ok(Self { dim, q_buckets, d_buckets, i_buckets, token_cap,
                  q_emb, d_emb, i_w, features, feature_buckets, f_w, bias })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let header = format!(
            "{{\"d_buckets\":{},\"dim\":{},\"feature_buckets\":{},\
             \"feature_spec\":\"{}\",\"features\":{},\"hash_prime\":{},\
             \"i_buckets\":{},\"params\":{},\"q_buckets\":{},\"token_cap\":{},\
             \"version\":2}}",
            self.d_buckets, self.dim, json_usize_array(&self.feature_buckets),
            FEATURE_SPEC, json_str_array(&self.features), FNV_PRIME,
            self.i_buckets, self.params(), self.q_buckets, self.token_cap);
        let mut out = Vec::with_capacity(12 + header.len() + self.params() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for value in self.q_emb.iter().chain(self.d_emb.iter())
            .chain(self.i_w.iter()).chain(self.f_w.iter())
            .chain(std::iter::once(&self.bias)) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// One (question, passage) score. The positive passage of a pair is the
    /// one this must rank first; nothing here reads the archive.
    pub fn score(&self, question: &str, doc: &str) -> f32 {
        self.score_input(ReaderInput::new(question, doc))
    }

    /// The same score with the metadata the caller may know (dates, speaker).
    ///
    /// The hashed part reads only the two texts; the structured part reads
    /// the metadata through [`crate::reader_features`]. Feature weights are
    /// indexed positionally inside `f_w`, so an unknown feature is skipped by
    /// name but its slice is still advanced over.
    pub fn score_input(&self, input: ReaderInput<'_>) -> f32 {
        self.score_input_with(input, None)
    }

    /// The score with a negotiated feature subset.
    ///
    /// `enabled` is a list of feature names from [`Self::negotiate`]; None
    /// means every feature the artifact carries and Some(empty) means none.
    /// Weights are positional, so a disabled feature still advances the
    /// offset: turning a feature off is exactly zeroing its contribution,
    /// never shifting another one.
    pub fn score_input_with(&self, input: ReaderInput<'_>,
                            enabled: Option<&[String]>) -> f32 {
        let q_all = tokenize(input.question);
        let d_all = tokenize(input.doc);
        let q = &q_all[..q_all.len().min(self.token_cap)];
        let d = &d_all[..d_all.len().min(self.token_cap)];
        let dim = self.dim;
        let mut qv = vec![0f32; dim];
        for token in q {
            let base = (fnv1a(token.as_bytes()) as usize % self.q_buckets) * dim;
            for i in 0..dim {
                qv[i] += self.q_emb[base + i];
            }
        }
        if !q.is_empty() {
            let n = q.len() as f32;
            for x in &mut qv { *x /= n; }
        }
        let mut dv = vec![0f32; dim];
        for token in d {
            let base = (fnv1a(token.as_bytes()) as usize % self.d_buckets) * dim;
            for i in 0..dim {
                dv[i] += self.d_emb[base + i];
            }
        }
        if !d.is_empty() {
            let n = d.len() as f32;
            for x in &mut dv { *x /= n; }
        }
        let mut score = self.bias;
        for i in 0..dim {
            score += qv[i] * dv[i];
        }
        let mut inter = 0f32;
        let mut count = 0usize;
        for qt in q {
            let hq = fnv1a(qt.as_bytes());
            for dt in d {
                let hd = fnv1a(dt.as_bytes());
                let idx = (hq.wrapping_mul(FNV_PRIME) ^ hd) as usize % self.i_buckets;
                inter += self.i_w[idx];
                count += 1;
            }
        }
        if count > 0 {
            score += inter / count as f32;
        }
        if !self.f_w.is_empty() {
            let buckets = feature_buckets(&input);
            let mut offset = 0usize;
            for (i, name) in self.features.iter().enumerate() {
                let width = self.feature_buckets[i];
                let on = match enabled {
                    None => true,
                    Some(list) => list.iter().any(|wanted| wanted == name),
                };
                if on {
                    if let Some(slot) = Self::known_feature(name) {
                        let bucket = buckets[slot];
                        if bucket < width {
                            score += self.f_w[offset + bucket];
                        }
                    }
                }
                offset += width;
            }
        }
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader_features::{FEATURE_BUCKETS, FEATURE_TOTAL};

    /// Shared with training/reader_student_test.py: do not edit one side alone.
    const TOKEN_FIXTURES: &[(&str, &[&str])] = &[
        ("Hello, World!", &["hello", "world"]),
        ("a bb _cc 123", &["bb", "_cc", "123"]),
        ("Tide_clock v2", &["tide_clock", "v2"]),
    ];
    const HASH_FIXTURES: &[(&str, u64)] = &[
        ("", 0xCBF2_9CE4_8422_2325),
        ("a", 0xAF63_DC4C_8601_EC8C),
        ("foobar", 0x8594_4171_F739_67E8),
    ];

    fn tiny() -> ReaderModel {
        let dim = 4;
        let q_buckets = 8;
        let d_buckets = 8;
        let i_buckets = 16;
        ReaderModel {
            dim, q_buckets, d_buckets, i_buckets, token_cap: 8,
            q_emb: (0..q_buckets * dim).map(|i| (i % 7) as f32 * 0.1).collect(),
            d_emb: (0..d_buckets * dim).map(|i| (i % 5) as f32 * 0.2).collect(),
            i_w: (0..i_buckets).map(|i| (i % 3) as f32 * 0.05).collect(),
            features: Vec::new(), feature_buckets: Vec::new(), f_w: Vec::new(),
            bias: 0.25,
        }
    }

    fn tiny_v2() -> ReaderModel {
        let mut model = tiny();
        model.features = FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
        model.feature_buckets = FEATURE_BUCKETS.to_vec();
        model.f_w = (0..FEATURE_TOTAL).map(|i| (i % 11) as f32 * 0.01).collect();
        model
    }

    /// A version 1 artifact: base tables only, old header, no feature fields.
    fn tiny_v1_bytes() -> Vec<u8> {
        let m = tiny();
        let header = format!(
            "{{\"d_buckets\":{},\"dim\":{},\"feature_spec\":\"{}\",\"hash_prime\":{},\
             \"i_buckets\":{},\"params\":{},\"q_buckets\":{},\"token_cap\":{},\"version\":1}}",
            m.d_buckets, m.dim, LEGACY_FEATURE_SPEC, FNV_PRIME, m.i_buckets,
            4 * (8 + 8) + 16 + 1, m.q_buckets, m.token_cap);
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for value in m.q_emb.iter().chain(m.d_emb.iter())
            .chain(m.i_w.iter()).chain(std::iter::once(&m.bias)) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    #[test]
    fn tokenizer_matches_the_python_fixtures() {
        for (text, expected) in TOKEN_FIXTURES {
            assert_eq!(tokenize(text), expected.to_vec(), "{text}");
        }
    }

    #[test]
    fn hashes_match_the_python_fixtures() {
        for (text, expected) in HASH_FIXTURES {
            assert_eq!(fnv1a(text.as_bytes()), *expected, "{text}");
        }
    }

    #[test]
    fn parameter_count_is_the_documented_formula() {
        let m = tiny();
        assert_eq!(m.params(), 4 * (8 + 8) + 16 + 1);
        let v2 = tiny_v2();
        assert_eq!(v2.params(), m.params() + FEATURE_TOTAL);
    }

    #[test]
    fn score_is_deterministic_and_discriminating() {
        let m = tiny();
        let a = m.score("tide clock", "the tide clock shows the water level");
        let b = m.score("tide clock", "turn the compost heap every week");
        assert_eq!(a, m.score("tide clock", "the tide clock shows the water level"));
        assert_ne!(a, b);
    }

    #[test]
    fn empty_text_still_scores() {
        let m = tiny();
        let s = m.score("", "");
        assert!(s.is_finite());
        assert_eq!(s, m.bias);
    }

    #[test]
    fn bytes_round_trip() {
        let m = tiny_v2();
        let back = ReaderModel::from_bytes(&m.to_bytes()).unwrap();
        assert_eq!(back.params(), m.params());
        assert_eq!(back.bias, m.bias);
        assert_eq!(back.features, m.features);
        assert_eq!(back.feature_buckets, m.feature_buckets);
        assert_eq!(back.score("tide clock", "the tide clock"),
                   m.score("tide clock", "the tide clock"));
    }

    #[test]
    fn version_one_artifacts_still_load_and_score() {
        let bytes = tiny_v1_bytes();
        let model = ReaderModel::from_bytes(&bytes).unwrap();
        assert!(model.features.is_empty());
        assert!(model.f_w.is_empty());
        assert_eq!(model.params(), 4 * (8 + 8) + 16 + 1);
        assert_eq!(model.score("tide clock", "the tide clock"),
                   tiny().score("tide clock", "the tide clock"));
    }

    #[test]
    fn unknown_features_are_skipped_by_name_but_weights_are_consumed() {
        let mut model = tiny();
        model.features = vec!["date".to_string(), "from_the_future".to_string()];
        model.feature_buckets = vec![FEATURE_BUCKETS[0], 5];
        model.f_w = (0..14).map(|i| i as f32).collect();
        let bytes = model.to_bytes();
        let back = ReaderInput::new("when?", "2023-04-10");
        let before = model.score_input(back);
        let mut edited = model.clone();
        // The unknown feature's slice starts after date's 9 buckets.
        for w in &mut edited.f_w[9..] { *w += 100.0; }
        assert_eq!(edited.score_input(back), before,
                   "an unknown feature must not change the score");
        assert_eq!(edited.unknown_features(), vec!["from_the_future"]);
        // ... and the positional layout survives a round trip.
        let reloaded = ReaderModel::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.features, model.features);
        assert_eq!(reloaded.f_w.len(), 14);
    }

    #[test]
    fn feature_weights_move_a_matching_date_above_a_far_one() {
        let mut model = tiny();
        model.features = vec!["date".to_string()];
        model.feature_buckets = vec![FEATURE_BUCKETS[0]];
        let mut weights = [0f32; 9];
        weights[1] = 1.0;  // same day
        weights[5] = -1.0; // far past
        model.f_w = weights.to_vec();
        let near = ReaderInput::new("q", "d")
            .with_dates(Some("2023-04-10"), Some("2023-04-10"));
        let far = ReaderInput::new("q", "d")
            .with_dates(Some("2023-04-10"), Some("2019-04-10"));
        assert!(model.score_input(near) > model.score_input(far));
    }

    #[test]
    fn negotiation_keeps_the_artifact_order_and_never_invents_a_feature() {
        let model = tiny_v2();
        assert_eq!(model.negotiate(&[]), model.features);
        let asked = vec!["coverage".to_string(), "date".to_string(),
                         "not_a_feature".to_string()];
        assert_eq!(model.negotiate(&asked), vec!["date", "coverage"]);
        // The same set in a different order is the same request.
        let reversed = vec!["date".to_string(), "coverage".to_string()];
        assert_eq!(model.negotiate(&asked), model.negotiate(&reversed));
        // Asking for nothing known is empty, not "everything".
        assert!(model.negotiate(&["not_a_feature".to_string()]).is_empty());
    }

    #[test]
    fn disabling_a_feature_zeroes_exactly_its_contribution() {
        let model = tiny_v2();
        let input = ReaderInput::new("when did I pay $40?", "### User: 2023-04-10\nI paid $40")
            .with_dates(Some("2023-04-10"), Some("2023-04-10"))
            .with_speaker(Some("User"));
        let all = model.score_input(input);
        let no_date = model.score_input_with(input, Some(&[
            "speaker".to_string(), "qtype".to_string(), "unit".to_string(),
            "validity".to_string(), "coverage".to_string()]));
        assert!(all.is_finite() && no_date.is_finite());
        assert_ne!(all, no_date, "date carries weight in this fixture");
        let date_only = model.score_input_with(input, Some(&["date".to_string()]));
        assert_eq!(date_only, model.score_input_with(
            input, Some(&["date".to_string()])));
        // An empty negotiated list is "no features", not "all of them".
        let bare = tiny_v2();
        assert_eq!(bare.score_input_with(input, Some(&[])),
                   ReaderModel { features: bare.features.clone(),
                                 feature_buckets: bare.feature_buckets.clone(),
                                 f_w: Vec::new(), ..bare.clone() }
                       .score_input_with(input, None));
    }

    #[test]
    fn bad_magic_is_refused() {
        assert!(ReaderModel::from_bytes(b"not a model at all").is_err());
    }

    #[test]
    fn truncated_weights_are_refused() {
        let m = tiny_v2();
        let mut bytes = m.to_bytes();
        bytes.truncate(bytes.len() - 8);
        assert!(ReaderModel::from_bytes(&bytes).is_err());
    }

    #[test]
    fn mismatched_feature_header_is_refused() {
        let mut m = tiny_v2();
        m.feature_buckets.pop();
        assert!(ReaderModel::from_bytes(&m.to_bytes()).is_err());
    }
}
