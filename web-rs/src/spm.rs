//! T5 SentencePiece-style unigram tokenizer from `tokenizer.json`.
//!
//! The JSON normalizer is a precompiled SentencePiece charsmap; here the same
//! job is done with Unicode NFKC plus control/whitespace cleanup, which matches
//! on ordinary English text. Pre-tokenization is WhitespaceSplit + Metaspace
//! ("▁" prefix), post-processing appends the eos token ("</s>", id 1).

use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use unicode_normalization::UnicodeNormalization;

pub struct T5Tokenizer {
    inv: Vec<String>,
    map: HashMap<String, (i32, f32)>,
    unk_id: i32,
    eos_id: i32,
    max_piece_chars: usize,
    min_score: f32,
}

impl T5Tokenizer {
    pub fn from_json(path: &str) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("json: {e}"))?;
        let vocab = v
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|x| x.as_array())
            .ok_or_else(|| "tokenizer.json: missing model.vocab".to_string())?;
        let unk_id = v
            .get("model")
            .and_then(|m| m.get("unk_id"))
            .and_then(|x| x.as_i64())
            .unwrap_or(2) as i32;
        let mut inv = vec![String::new(); vocab.len()];
        let mut map = HashMap::new();
        let mut min_score = f32::INFINITY;
        let mut max_piece_chars = 1usize;
        for (i, item) in vocab.iter().enumerate() {
            let piece = item
                .get(0)
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let score = item.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            if !piece.is_empty() && score < min_score {
                min_score = score;
            }
            let nchars = piece.chars().count();
            if nchars > max_piece_chars {
                max_piece_chars = nchars;
            }
            inv[i] = piece.clone();
            map.insert(piece, (i as i32, score));
        }
        if !min_score.is_finite() {
            min_score = -10.0;
        }
        Ok(Self {
            inv,
            map,
            unk_id,
            eos_id: 1,
            max_piece_chars: max_piece_chars.min(64),
            min_score,
        })
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 8);
        for c in text.nfkc() {
            let cp = c as u32;
            if cp == 0 || cp == 0xFFFD {
                continue;
            }
            if c == '\t' || c == '\n' || c == '\r' || c.is_whitespace() {
                out.push(' ');
            } else if c.is_control() {
                continue;
            } else {
                out.push(c);
            }
        }
        let mut pieces: Vec<&str> = out.split_whitespace().collect();
        let mut res = String::new();
        for p in pieces.drain(..) {
            res.push('▁');
            res.push_str(p);
        }
        res
    }

    pub fn encode(&self, text: &str, max_len: usize) -> Vec<i32> {
        let norm = self.normalize(text);
        let chars: Vec<char> = norm.chars().collect();
        let n = chars.len();
        let unk_score = self.min_score - 10.0;
        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut back: Vec<(usize, i32)> = vec![(0, 0); n + 1];
        best[0] = 0.0;
        for i in 0..n {
            if !best[i].is_finite() {
                continue;
            }
            let max_chars = self.max_piece_chars.min(n - i);
            let mut s = String::new();
            for len in 1..=max_chars {
                s.push(chars[i + len - 1]);
                if let Some(&(id, score)) = self.map.get(&s) {
                    let sc = best[i] + score;
                    if sc > best[i + len] {
                        best[i + len] = sc;
                        back[i + len] = (i, id);
                    }
                }
                if len == 1 {
                    let sc = best[i] + unk_score;
                    if sc > best[i + len] {
                        best[i + len] = sc;
                        back[i + len] = (i, self.unk_id);
                    }
                }
            }
        }
        let mut ids: Vec<i32> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let (prev, id) = back[pos];
            ids.push(id);
            pos = prev;
        }
        ids.reverse();
        let limit = max_len.saturating_sub(1);
        if ids.len() > limit {
            ids.truncate(limit);
        }
        ids.push(self.eos_id);
        ids
    }

    /// As `encode`, with `<extra_id_N>` kept as the one token it is.
    pub fn encode_slots(&self, text: &str, max_len: usize) -> Vec<i32> {
        let (mut ids, mut rest) = (Vec::new(), text);
        while let Some((before, slot, after)) = next_slot(rest) {
            ids.extend(self.encode(before, usize::MAX).into_iter().filter(|&i| i != self.eos_id));
            ids.push(32099 - slot);
            rest = after;
        }
        ids.extend(self.encode(rest, usize::MAX).into_iter().filter(|&i| i != self.eos_id));
        ids.truncate(max_len.saturating_sub(1));
        ids.push(self.eos_id);
        ids
    }

    /// As `decode`, with the slots written out.
    pub fn decode_slots(&self, ids: &[i32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if (32000..32100).contains(&id) {
                s.push_str(&format!(" <extra_id_{}>", 32099 - id));
            } else if id > 2 && (id as usize) < self.inv.len() {
                s.push_str(&self.inv[id as usize]);
            }
        }
        s.replace('▁', " ").split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// What new wording may not hold: figures (they come in through slots), slots, unknown and padding.
    pub fn banned(&self) -> Vec<bool> {
        self.inv
            .iter()
            .enumerate()
            .map(|(i, piece)| i == 0 || i == 2 || i >= 32000 || piece.chars().any(char::is_numeric))
            .collect()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if id < 0 || id as usize >= self.inv.len() {
                continue;
            }
            if id == 0 || id == 1 || id == 2 || id >= 32000 {
                continue;
            }
            s.push_str(&self.inv[id as usize]);
        }
        s.replace('▁', " ").trim().to_string()
    }
}

/// The text before the first slot, its number, and the text after it.
fn next_slot(text: &str) -> Option<(&str, i32, &str)> {
    let mut from = 0;
    while let Some(at) = text[from..].find("<extra_id_").map(|i| i + from) {
        let tail = &text[at + 10..];
        if let Some(end) = tail.find('>') {
            if let Ok(n @ 0..=99) = tail[..end].parse::<i32>() {
                return Some((&text[..at], n, &tail[end + 1..]));
            }
        }
        from = at + 10;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::next_slot;

    #[test]
    fn a_slot_is_found_and_others_are_text() {
        assert_eq!(next_slot("a <extra_id_3> b"), Some(("a ", 3, " b")));
        assert_eq!(next_slot("a <extra_id_x> b <extra_id_0>"), Some(("a <extra_id_x> b ", 0, "")));
        assert_eq!(next_slot("<extra_id_100>"), None);
    }
}
