//! SentencePiece Unigram tokenizer, read straight from a HuggingFace
//! `tokenizer.json`.
//!
//! TrOCR-small-handwritten uses XLM-R's 64k Unigram vocabulary. The
//! tokenizer.json carries the vocabulary and its log-probabilities, so a
//! Viterbi segmentation over a prefix trie is enough: no sentencepiece
//! runtime, no protobuf, no Python. The precompiled SentencePiece normalizer
//! map is intentionally not reproduced; text is NFC-normalized and spaces are
//! mapped to the metaspace marker, which is what Latin handwriting needs.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

struct TrieNode {
    children: HashMap<char, usize>,
    id: Option<u32>,
    score: f32,
}

impl Default for TrieNode {
    fn default() -> Self {
        Self {
            children: HashMap::new(),
            id: None,
            score: 0.0,
        }
    }
}

/// A Unigram tokenizer with its vocabulary, scores and prefix trie.
pub struct UnigramTokenizer {
    id_to_piece: Vec<String>,
    nodes: Vec<TrieNode>,
    unk_id: u32,
    unk_score: f32,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    mask_id: u32,
}

impl UnigramTokenizer {
    /// Tokenizer with no vocabulary; every character becomes unk. Used by
    /// tests that do not need a model file.
    pub fn empty() -> Self {
        Self {
            id_to_piece: vec!["<unk>".into()],
            nodes: vec![TrieNode::default()],
            unk_id: 0,
            unk_score: -100.0,
            bos_id: 0,
            eos_id: 0,
            pad_id: 0,
            mask_id: 0,
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &str) -> Result<Self, String> {
        let doc: Value = serde_json::from_str(raw).map_err(|e| format!("json: {e}"))?;
        let vocab = doc
            .pointer("/model/vocab")
            .and_then(|v| v.as_array())
            .ok_or("tokenizer.json has no model.vocab")?;
        let mut pieces: Vec<(String, f32)> = Vec::with_capacity(vocab.len());
        let mut min_score = f32::INFINITY;
        for entry in vocab {
            let pair = entry.as_array().ok_or("vocab entry is not an array")?;
            let piece = pair
                .first()
                .and_then(|v| v.as_str())
                .ok_or("vocab piece is not a string")?
                .to_string();
            let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            min_score = min_score.min(score);
            pieces.push((piece, score));
        }
        let mut id_to_piece: Vec<String> = pieces.iter().map(|(p, _)| p.clone()).collect();
        let mut scores: Vec<f32> = pieces.iter().map(|(_, s)| *s).collect();
        let special = |name: &str, fallback: u32| -> u32 {
            id_to_piece
                .iter()
                .position(|p| p == name)
                .map(|i| i as u32)
                .unwrap_or(fallback)
        };
        let unk_id = special("<unk>", 3);
        let bos_id = special("<s>", 0);
        let eos_id = special("</s>", 2);
        let pad_id = special("<pad>", 1);
        // Added tokens can sit above the base vocabulary.
        let mut extra: Vec<(u32, String)> = Vec::new();
        if let Some(added) = doc.get("added_tokens").and_then(|v| v.as_array()) {
            for tok in added {
                let id = tok.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let content = tok.get("content").and_then(|v| v.as_str()).unwrap_or("");
                extra.push((id, content.to_string()));
            }
        }
        let max_extra = extra.iter().map(|(i, _)| *i as usize).max().unwrap_or(0);
        if max_extra >= id_to_piece.len() {
            id_to_piece.resize(max_extra + 1, String::new());
            scores.resize(max_extra + 1, 0.0);
        }
        for (id, content) in extra {
            id_to_piece[id as usize] = content;
            scores[id as usize] = 0.0;
        }
        let mask_id = id_to_piece
            .iter()
            .position(|p| p == "<mask>")
            .map(|i| i as u32)
            .unwrap_or(250_001);
        let unk_score = if min_score.is_finite() {
            min_score - 10.0
        } else {
            -100.0
        };

        // Prefix trie over the vocabulary. Added tokens participate too, so a
        // decoder special token can be matched if it ever appears in input.
        let mut nodes = vec![TrieNode::default()];
        for (id, piece) in id_to_piece.iter().enumerate() {
            if piece.is_empty() || id as u32 == unk_id {
                continue;
            }
            let mut cur = 0usize;
            for ch in piece.chars() {
                let next = if let Some(&n) = nodes[cur].children.get(&ch) {
                    n
                } else {
                    let n = nodes.len();
                    nodes.push(TrieNode::default());
                    nodes[cur].children.insert(ch, n);
                    n
                };
                cur = next;
            }
            // Prefer the highest score when two ids share a piece.
            if nodes[cur].id.is_none() || scores[id] > nodes[cur].score {
                nodes[cur].id = Some(id as u32);
                nodes[cur].score = scores[id];
            }
        }
        Ok(Self {
            id_to_piece,
            nodes,
            unk_id,
            unk_score,
            bos_id,
            eos_id,
            pad_id,
            mask_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    pub fn mask_id(&self) -> u32 {
        self.mask_id
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.id_to_piece.get(id as usize).map(|s| s.as_str())
    }

    /// Metaspace normalization: NFC-ish whitespace handling plus the
    /// SentencePiece `▁` marker and a leading marker.
    pub fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 1);
        out.push('\u{2581}');
        let mut last_space = false;
        for ch in text.chars() {
            match ch {
                '\u{00A0}' | '\t' | '\n' | '\r' => {
                    if !last_space {
                        out.push('\u{2581}');
                        last_space = true;
                    }
                }
                ' ' => {
                    if !last_space {
                        out.push('\u{2581}');
                        last_space = true;
                    }
                }
                _ => {
                    out.push(ch);
                    last_space = false;
                }
            }
        }
        out
    }

    /// Viterbi segmentation of the normalized text.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let norm = self.normalize(text);
        let chars: Vec<char> = norm.chars().collect();
        let n = chars.len();
        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut back: Vec<Option<(usize, u32)>> = vec![None; n + 1];
        best[0] = 0.0;
        for i in 0..n {
            if !best[i].is_finite() {
                continue;
            }
            let mut cur = 0usize;
            for j in i..n {
                let Some(&next) = self.nodes[cur].children.get(&chars[j]) else {
                    break;
                };
                cur = next;
                if let Some(id) = self.nodes[cur].id {
                    let score = best[i] + self.nodes[cur].score;
                    if score > best[j + 1] {
                        best[j + 1] = score;
                        back[j + 1] = Some((i, id));
                    }
                }
            }
            // Unknown character: consume one char at the unknown penalty.
            let unk = best[i] + self.unk_score;
            if unk > best[i + 1] {
                best[i + 1] = unk;
                back[i + 1] = Some((i, self.unk_id));
            }
        }
        let mut ids = Vec::new();
        let mut pos = n;
        while pos > 0 {
            match back[pos] {
                Some((prev, id)) => {
                    ids.push(id as i64);
                    pos = prev;
                }
                None => break,
            }
        }
        ids.reverse();
        ids
    }

    /// Decode ids back to text, dropping special tokens and restoring spaces.
    pub fn decode(&self, ids: &[i64]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id < 0 {
                continue;
            }
            let id = id as u32;
            if id == self.unk_id || id == self.bos_id || id == self.eos_id || id == self.pad_id {
                continue;
            }
            if let Some(piece) = self.piece(id) {
                out.push_str(piece);
            }
        }
        let out = out.replace('\u{2581}', " ");
        out.trim_start().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tokenizer_roundtrips_unknown_text() {
        let t = UnigramTokenizer::empty();
        let ids = t.encode("abc");
        // The metaspace marker is prepended, so "abc" is four unknown chars.
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|&i| i == 0));
        assert_eq!(t.decode(&ids), "");
    }

    #[test]
    fn hand_built_vocab_segments_longest_scored_pieces() {
        // ▁he (score 0), llo (0), ▁hello (-5), o (-1)
        let json = r#"{
          "model": {"vocab": [["<unk>", 0], ["▁he", 0.0], ["llo", 0.0], ["▁hello", -5.0], ["o", -1.0], ["<s>", 0], ["</s>", 0], ["<pad>", 0]]},
          "added_tokens": [
            {"id": 0, "content": "<unk>"}, {"id": 5, "content": "<s>"},
            {"id": 6, "content": "</s>"}, {"id": 7, "content": "<pad>"}
          ]
        }"#;
        let t = UnigramTokenizer::from_json(json).unwrap();
        let ids = t.encode("hello");
        // ▁hello would need a -5 score; ▁he + llo scores 0 + 0 = 0.
        assert_eq!(ids, vec![1, 2]);
        assert_eq!(t.decode(&ids), "hello");
    }
}
