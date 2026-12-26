//! BERT uncased WordPiece tokenizer (MiniLM reader).
//!
//! Mirrors `BertTokenizer` for the two MiniLM checkpoints: clean text, lower
//! case, strip accents, split on whitespace/punctuation, greedy longest-match
//! WordPiece. The QA reader only needs [CLS] q [SEP] c [SEP] with type ids.

use std::collections::HashMap;
use std::fs;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

const PAD: i32 = 0;
const UNK: i32 = 100;
const CLS: i32 = 101;
const SEP: i32 = 102;

pub struct WordPiece {
    vocab: HashMap<String, i32>,
    inv: Vec<String>,
}

impl WordPiece {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut vocab = HashMap::new();
        let mut inv = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            vocab.insert(tok.to_string(), i as i32);
            inv.push(tok.to_string());
        }
        Ok(Self { vocab, inv })
    }

    fn is_whitespace(c: char) -> bool {
        c == ' ' || c == '\t' || c == '\n' || c == '\r' || c.is_whitespace()
    }

    fn is_control(c: char) -> bool {
        let cp = c as u32;
        if cp == 0x09 || cp == 0x0A || cp == 0x0D {
            return false;
        }
        if (0x00..=0x1F).contains(&cp) || (0x7F..=0x9F).contains(&cp) {
            return true;
        }
        c.is_control()
    }

    fn is_punctuation(c: char) -> bool {
        let cp = c as u32;
        if (33..=47).contains(&cp)
            || (58..=64).contains(&cp)
            || (91..=96).contains(&cp)
            || (123..=126).contains(&cp)
        {
            return true;
        }
        !c.is_ascii() && !c.is_alphanumeric() && !c.is_whitespace() && !Self::is_control(c)
    }

    fn clean(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for c in text.chars() {
            let cp = c as u32;
            if cp == 0 || cp == 0xFFFD || Self::is_control(c) {
                continue;
            }
            if Self::is_whitespace(c) {
                out.push(' ');
            } else {
                out.push(c);
            }
        }
        out
    }

    fn basic_tokenize(&self, text: &str) -> Vec<String> {
        let cleaned = self.clean(text);
        let lowered: String = cleaned.nfkc().flat_map(|c| c.to_lowercase()).collect();
        let stripped: String = lowered.nfd().filter(|c| !is_combining_mark(*c)).collect();
        let mut out = Vec::new();
        for piece in stripped.split(Self::is_whitespace) {
            if piece.is_empty() {
                continue;
            }
            let mut cur = String::new();
            for c in piece.chars() {
                if Self::is_punctuation(c) {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    out.push(c.to_string());
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
        out
    }

    fn wordpiece(&self, word: &str) -> Vec<i32> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > 200 {
            return vec![UNK];
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found: Option<i32> = None;
            while start < end {
                let mut s: String = chars[start..end].iter().collect();
                if start > 0 {
                    s = format!("##{s}");
                }
                if let Some(&id) = self.vocab.get(&s) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    out.push(id);
                    start = end;
                }
                None => return vec![UNK],
            }
        }
        out
    }

    pub fn encode_ids(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        for word in self.basic_tokenize(text) {
            ids.extend(self.wordpiece(&word));
        }
        ids
    }

    /// Return ([CLS] q [SEP] c [SEP] truncated, token_type_ids).
    pub fn encode_pair(&self, question: &str, context: &str, max_len: usize) -> (Vec<i32>, Vec<i32>) {
        let q = self.encode_ids(question);
        let c = self.encode_ids(context);
        let mut ids = Vec::with_capacity(max_len.min(512));
        let mut types = Vec::with_capacity(max_len.min(512));
        ids.push(CLS);
        types.push(0);
        let q_budget = max_len.saturating_sub(3).min(q.len());
        ids.extend_from_slice(&q[..q_budget]);
        types.resize(ids.len(), 0);
        ids.push(SEP);
        types.push(0);
        let c_budget = max_len.saturating_sub(ids.len() + 1).min(c.len());
        ids.extend_from_slice(&c[..c_budget]);
        types.resize(ids.len(), 1);
        ids.push(SEP);
        types.push(1);
        (ids, types)
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut words: Vec<String> = Vec::new();
        for &id in ids {
            if id < 0 || id as usize >= self.inv.len() {
                continue;
            }
            if id == PAD || id == CLS || id == SEP {
                continue;
            }
            let tok = &self.inv[id as usize];
            if let Some(rest) = tok.strip_prefix("##") {
                if let Some(last) = words.last_mut() {
                    last.push_str(rest);
                    continue;
                }
            }
            if id == UNK {
                words.push("[UNK]".to_string());
            } else {
                words.push(tok.clone());
            }
        }
        let joined = words.join(" ");
        clean_up_tokenization(&joined)
    }
}

fn clean_up_tokenization(text: &str) -> String {
    let mut out = text.to_string();
    for (from, to) in [
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ,", ","),
        (" :", ":"),
        (" ;", ";"),
        (" ' ", "'"),
        (" n't", "n't"),
        (" 's", "'s"),
        (" 'm", "'m"),
        (" 'd", "'d"),
        (" 'll", "'ll"),
        (" 're", "'re"),
        (" 've", "'ve"),
    ] {
        out = out.replace(from, to);
    }
    out.trim().to_string()
}
