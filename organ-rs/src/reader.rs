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
//! * the score is `dot(mean(q_emb), mean(d_emb)) + mean(i_w) + bias`.
//!
//! The artifact is deliberately boring: magic, a JSON header a human can
//! read, then four little-endian f32 arrays in a fixed order. The parameter
//! count is `dim * (q_buckets + d_buckets) + i_buckets + 1`, about 1.1M for
//! the default spec, which is what keeps the top-20 rerank cheap on one CPU
//! core.
//!
//! The parity fixtures in the test module are duplicated in
//! `training/reader_student_test.py`; editing one side alone breaks the
//! exported model silently, which is exactly what those gates exist for.

use std::path::Path;

use crate::learned::fnv1a;
use crate::token::tokenize;

pub const MAGIC: &[u8; 8] = b"ORGRDR1\0";
pub const FEATURE_SPEC: &str = "hash-ce-v1";
pub const FNV_PRIME: u64 = 0x100_0000_01b3;

#[derive(Clone, Debug)]
pub struct ReaderModel {
    pub dim: usize,
    pub q_buckets: usize,
    pub d_buckets: usize,
    pub i_buckets: usize,
    pub token_cap: usize,
    pub q_emb: Vec<f32>,
    pub d_emb: Vec<f32>,
    pub i_w: Vec<f32>,
    pub bias: f32,
}

fn header_int(header: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\":", key);
    let start = header.find(&needle)? + needle.len();
    let rest = header[start..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

impl ReaderModel {
    pub fn params(&self) -> usize {
        self.dim * (self.q_buckets + self.d_buckets) + self.i_buckets + 1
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
        if !header.contains(FEATURE_SPEC) {
            return Err(format!("reader feature spec is not {FEATURE_SPEC}"));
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
        let bias = take(1)?[0];
        Ok(Self { dim, q_buckets, d_buckets, i_buckets, token_cap,
                  q_emb, d_emb, i_w, bias })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let header = format!(
            "{{\"d_buckets\":{},\"dim\":{},\"feature_spec\":\"{}\",\"hash_prime\":{},\
             \"i_buckets\":{},\"params\":{},\"q_buckets\":{},\"token_cap\":{},\"version\":1}}",
            self.d_buckets, self.dim, FEATURE_SPEC, FNV_PRIME, self.i_buckets,
            self.params(), self.q_buckets, self.token_cap);
        let mut out = Vec::with_capacity(12 + header.len() + self.params() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for value in self.q_emb.iter().chain(self.d_emb.iter())
            .chain(self.i_w.iter()).chain(std::iter::once(&self.bias)) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// One (question, passage) score. The positive passage of a pair is the
    /// one this must rank first; nothing here reads the archive.
    pub fn score(&self, question: &str, doc: &str) -> f32 {
        let q_all = tokenize(question);
        let d_all = tokenize(doc);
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
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            bias: 0.25,
        }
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
        let m = tiny();
        let back = ReaderModel::from_bytes(&m.to_bytes()).unwrap();
        assert_eq!(back.params(), m.params());
        assert_eq!(back.bias, m.bias);
        assert_eq!(back.score("tide clock", "the tide clock"),
                   m.score("tide clock", "the tide clock"));
    }

    #[test]
    fn bad_magic_is_refused() {
        assert!(ReaderModel::from_bytes(b"not a model at all").is_err());
    }

    #[test]
    fn truncated_weights_are_refused() {
        let m = tiny();
        let mut bytes = m.to_bytes();
        bytes.truncate(bytes.len() - 8);
        assert!(ReaderModel::from_bytes(&bytes).is_err());
    }
}
