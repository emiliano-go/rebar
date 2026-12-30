//! Compact mmap-backed `Model` implementations for BPE, WordPiece and Unigram.
//!
//! Algorithmic code is adapted from `tokenizers` 0.23.2, changing only the
//! vocabulary/score/merge storage from heap hash maps to mmap-backed tables.

use crate::format::*;
use memmap2::Mmap;
use serde::Deserialize;
use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use tokenizers::models::bpe::BpeTrainer;
use tokenizers::{
    AddedToken, DecoderWrapper, Model, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    PaddingParams, Token, TokenizerImpl, TruncationParams,
};

type TrainerError = tokenizers::Result<Vec<Token>>;

#[derive(Debug, Clone, Default)]
struct BpeCfg {
    unk_token: Option<String>,
    unk_token_id: Option<u32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
}

#[derive(Debug, Clone, Default)]
struct WpCfg {
    unk_token: String,
    unk_token_id: Option<u32>,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
}

#[derive(Debug, Clone, Default)]
struct UniCfg {
    unk_id: Option<u32>,
    fuse_unk: bool,
    byte_fallback: bool,
    min_score: f64,
    max_token_bytes: usize,
}

pub struct CompactModel {
    mmap: Mmap,
    cache_id: u64,
    kind: u32,
    vocab_count: usize,
    lookup_cap: usize,
    merge_cap: usize,
    sections: [(u64, u64); N_SECTIONS],
    bpe: BpeCfg,
    wp: WpCfg,
    unigram: UniCfg,
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
const CACHE_MAX_ENTRIES: usize = 4096;
const CACHE_MAX_BYTES: usize = 1024;

thread_local! {
    static TOKEN_CACHE: RefCell<HashMap<u64, HashMap<String, Vec<Token>>>> =
        RefCell::new(HashMap::new());
}

impl std::fmt::Debug for CompactModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompactModel")
            .field("kind", &self.kind)
            .field("vocab_count", &self.vocab_count)
            .field("lookup_cap", &self.lookup_cap)
            .field("merge_cap", &self.merge_cap)
            .finish()
    }
}

fn sec_bytes<'a>(mmap: &'a Mmap, sections: &[(u64, u64); N_SECTIONS], idx: usize) -> &'a [u8] {
    let (off, len) = sections[idx];
    &mmap[off as usize..(off + len) as usize]
}

fn u32_slice<'a>(bytes: &'a [u8], name: &str) -> Result<&'a [u32], String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("{name}: length not multiple of 4"));
    }
    if bytes.as_ptr() as usize % 4 != 0 {
        return Err(format!("{name}: misaligned section"));
    }
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, bytes.len() / 4) })
}

fn f64_slice<'a>(bytes: &'a [u8], name: &str) -> Result<&'a [f64], String> {
    if bytes.len() % 8 != 0 {
        return Err(format!("{name}: length not multiple of 8"));
    }
    if bytes.as_ptr() as usize % 8 != 0 {
        return Err(format!("{name}: misaligned section"));
    }
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f64, bytes.len() / 8) })
}

fn u64_slice<'a>(bytes: &'a [u8], name: &str) -> Result<&'a [u64], String> {
    if bytes.len() % 8 != 0 {
        return Err(format!("{name}: length not multiple of 8"));
    }
    if bytes.as_ptr() as usize % 8 != 0 {
        return Err(format!("{name}: misaligned section"));
    }
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u64, bytes.len() / 8) })
}

impl CompactModel {
    fn new(mmap: Mmap, header: Header, config_json: &[u8]) -> Result<Self, String> {
        if header.vocab_count == 0 {
            return Err("empty vocabulary".into());
        }
        if header.kind > KIND_UNIGRAM {
            return Err("unknown model kind".into());
        }
        let cfg: serde_json::Value =
            serde_json::from_slice(config_json).map_err(|e| format!("config json: {e}"))?;
        let mut model = CompactModel {
            mmap,
            cache_id: NEXT_CACHE_ID.fetch_add(1, AtomicOrdering::Relaxed),
            kind: header.kind,
            vocab_count: header.vocab_count as usize,
            lookup_cap: header.lookup_cap as usize,
            merge_cap: header.merge_cap as usize,
            sections: header.sections,
            bpe: BpeCfg::default(),
            wp: WpCfg::default(),
            unigram: UniCfg::default(),
        };
        if model.lookup_cap == 0 || !model.lookup_cap.is_power_of_two() {
            return Err("bad lookup capacity".into());
        }
        if header.kind == KIND_BPE {
            if let Some(d) = cfg.get("dropout").and_then(|v| v.as_f64()) {
                if d != 0.0 {
                    return Err("BPE dropout is not supported by compact tokenizer".into());
                }
            }
            let unk_token = cfg.get("unk_token").and_then(|v| v.as_str()).map(str::to_string);
            model.bpe = BpeCfg {
                unk_token_id: unk_token.as_deref().and_then(|s| model.lookup_id(s)),
                unk_token,
                continuing_subword_prefix: cfg
                    .get("continuing_subword_prefix")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                end_of_word_suffix: cfg
                    .get("end_of_word_suffix")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                fuse_unk: cfg.get("fuse_unk").and_then(|v| v.as_bool()).unwrap_or(false),
                byte_fallback: cfg
                    .get("byte_fallback")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                ignore_merges: cfg
                    .get("ignore_merges")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
        } else if header.kind == KIND_WORDPIECE {
            let unk_token = cfg
                .get("unk_token")
                .and_then(|v| v.as_str())
                .unwrap_or("[UNK]")
                .to_string();
            model.wp = WpCfg {
                unk_token_id: model.lookup_id(&unk_token),
                unk_token,
                continuing_subword_prefix: cfg
                    .get("continuing_subword_prefix")
                    .and_then(|v| v.as_str())
                    .unwrap_or("##")
                    .to_string(),
                max_input_chars_per_word: cfg
                    .get("max_input_chars_per_word")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100) as usize,
            };
        } else {
            let unk_id = match cfg.get("unk_id") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or("bad unigram unk_id")?
                        .try_into()
                        .map_err(|_| "bad unigram unk_id")?,
                ),
            };
            if let Some(id) = unk_id {
                if id as usize >= model.vocab_count {
                    return Err("unigram unk_id out of range".into());
                }
            }
            let scores = model.scores()?;
            if scores.len() != model.vocab_count {
                return Err("unigram scores length mismatch".into());
            }
            let mut min_score = f64::INFINITY;
            for &s in scores {
                if s < min_score {
                    min_score = s;
                }
            }
            let offsets = model.offsets()?;
            let mut max_token_bytes = 0usize;
            for i in 0..model.vocab_count {
                let len = offsets[i + 1].saturating_sub(offsets[i]) as usize;
                if len > max_token_bytes {
                    max_token_bytes = len;
                }
            }
            model.unigram = UniCfg {
                unk_id,
                fuse_unk: true,
                byte_fallback: cfg
                    .get("byte_fallback")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                min_score,
                max_token_bytes,
            };
        }
        Ok(model)
    }

    fn offsets(&self) -> Result<&[u32], String> {
        let b = sec_bytes(&self.mmap, &self.sections, SEC_OFFSETS);
        let s = u32_slice(b, "offsets")?;
        if s.len() < self.vocab_count + 1 {
            return Err("offsets table too short".into());
        }
        Ok(&s[..self.vocab_count + 1])
    }

    fn vocab_blob(&self) -> &[u8] {
        sec_bytes(&self.mmap, &self.sections, SEC_VOCAB)
    }

    fn lookup_table(&self) -> Result<&[u32], String> {
        let b = sec_bytes(&self.mmap, &self.sections, SEC_LOOKUP);
        let s = u32_slice(b, "lookup")?;
        if s.len() < self.lookup_cap * 2 {
            return Err("lookup table too short".into());
        }
        Ok(&s[..self.lookup_cap * 2])
    }

    fn scores(&self) -> Result<&[f64], String> {
        let b = sec_bytes(&self.mmap, &self.sections, SEC_SCORES);
        f64_slice(b, "scores")
    }

    fn merge_table(&self) -> Result<&[u64], String> {
        let b = sec_bytes(&self.mmap, &self.sections, SEC_MERGES);
        let s = u64_slice(b, "merges")?;
        if self.merge_cap > 0 && s.len() < self.merge_cap * 2 {
            return Err("merge table too short".into());
        }
        Ok(s)
    }

    fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if id as usize >= self.vocab_count {
            return None;
        }
        let offsets = self.offsets().ok()?;
        let start = offsets[id as usize] as usize;
        let end = offsets[id as usize + 1] as usize;
        let blob = self.vocab_blob();
        blob.get(start..end)
    }

    fn lookup_id(&self, token: &str) -> Option<u32> {
        let bytes = token.as_bytes();
        let h = fnv1a(bytes);
        let slots = self.lookup_table().ok()?;
        let mask = self.lookup_cap - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let id = slots[idx * 2 + 1];
            if id == u32::MAX {
                return None;
            }
            if slots[idx * 2] == h && self.token_bytes(id) == Some(bytes) {
                return Some(id);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn lookup_id_bytes(&self, bytes: &[u8]) -> Option<u32> {
        let h = fnv1a(bytes);
        let slots = self.lookup_table().ok()?;
        let mask = self.lookup_cap - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let id = slots[idx * 2 + 1];
            if id == u32::MAX {
                return None;
            }
            if slots[idx * 2] == h && self.token_bytes(id) == Some(bytes) {
                return Some(id);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn get_merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        if self.merge_cap == 0 {
            return None;
        }
        let key = ((a as u64) << 32) | b as u64;
        let h = hash_pair(key);
        let slots = self.merge_table().ok()?;
        let mask = self.merge_cap - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let k = slots[idx * 2];
            if k == u64::MAX {
                return None;
            }
            if k == key {
                let v = slots[idx * 2 + 1];
                return Some(((v >> 32) as u32, (v & 0xffff_ffff) as u32));
            }
            idx = (idx + 1) & mask;
        }
    }

    fn bpe_tokenize(&self, sequence: &str) -> Result<Vec<Token>, String> {
        if sequence.is_empty() {
            return Ok(vec![]);
        }
        if self.bpe.ignore_merges {
            if let Some(id) = self.lookup_id(sequence) {
                return Ok(vec![Token::new(id, sequence.to_string(), (0, sequence.len()))]);
            }
        }
        let word = self.merge_word(sequence)?;
        Ok(self.word_to_tokens(&word))
    }

    fn merge_word(&self, w: &str) -> Result<Word, String> {
        let mut indices = w.char_indices().map(|(idx, _)| idx).peekable();
        let mut word = Word::with_capacity(w.len());
        let mut unk: Option<(u32, usize)> = None;
        while let Some(i) = indices.next() {
            let end = indices.peek().copied();
            let is_first = i == 0;
            let is_last = end.is_none();
            let mut s: Cow<'_, str> = match end {
                Some(e) => Cow::Borrowed(&w[i..e]),
                None => Cow::Borrowed(&w[i..]),
            };
            let byte_len = s.len();
            if !is_first {
                if let Some(prefix) = &self.bpe.continuing_subword_prefix {
                    s = format!("{prefix}{s}").into();
                }
            }
            if is_last {
                if let Some(suffix) = &self.bpe.end_of_word_suffix {
                    s = format!("{s}{suffix}").into();
                }
            }
            if let Some(id) = self.lookup_id(s.as_ref()) {
                if let Some((unk_id, unk_len)) = unk.take() {
                    word.add(unk_id, unk_len);
                }
                word.add(id, byte_len);
            } else {
                if self.bpe.byte_fallback {
                    let tokens: Option<Vec<u32>> = s
                        .bytes()
                        .map(|b| self.lookup_id(&format!("<{b:#04X}>")))
                        .collect();
                    if let Some(tokens) = tokens {
                        for t in tokens {
                            word.add(t, 1);
                        }
                        continue;
                    }
                }
                if let Some(unk_token) = &self.bpe.unk_token {
                    let unk_id = *self
                        .bpe
                        .unk_token_id
                        .as_ref()
                        .ok_or_else(|| format!("unk token {unk_token:?} not in vocab"))?;
                    unk = match (unk, self.bpe.fuse_unk) {
                        (Some((uid, ulen)), true) => Some((uid, ulen + byte_len)),
                        (Some((uid, ulen)), false) => {
                            word.add(uid, ulen);
                            Some((unk_id, byte_len))
                        }
                        (None, _) => Some((unk_id, byte_len)),
                    };
                }
            }
        }
        if let Some((unk_id, unk_len)) = unk {
            word.add(unk_id, unk_len);
        }
        word.merge_all(|a, b| self.get_merge(a, b));
        Ok(word)
    }

    fn word_to_tokens(&self, word: &Word) -> Vec<Token> {
        word.get_chars_iter()
            .zip(word.get_offsets_iter())
            .map(|(id, offsets)| {
                let value = self.id_to_token(id).unwrap_or_default();
                Token::new(id, value, offsets)
            })
            .collect()
    }

    fn wordpiece_tokenize(&self, sequence: &str) -> Result<Vec<Token>, String> {
        let char_len = sequence.chars().count();
        if char_len > self.wp.max_input_chars_per_word {
            return Ok(vec![Token {
                value: self.wp.unk_token.clone(),
                id: self.wp.unk_token_id.ok_or("missing unk token")?,
                offsets: (0, sequence.len()),
            }]);
        }
        let mut is_bad = false;
        let mut start = 0usize;
        let mut sub_tokens: Vec<Token> = vec![];
        while start < sequence.len() {
            let mut end = sequence.len();
            let mut cur_str: Option<Token> = None;
            while start < end {
                let mut substr: Cow<'_, str> = Cow::Borrowed(&sequence[start..end]);
                if start > 0 {
                    substr = Cow::Owned(format!("{}{}", self.wp.continuing_subword_prefix, substr));
                }
                if let Some(id) = self.lookup_id(substr.as_ref()) {
                    cur_str = Some(Token {
                        id,
                        value: substr.to_string(),
                        offsets: (start, end),
                    });
                    break;
                }
                end -= substr.chars().last().map_or(1, |c| c.len_utf8());
            }
            let Some(tok) = cur_str else {
                is_bad = true;
                break;
            };
            sub_tokens.push(tok);
            start = end;
        }
        if is_bad {
            Ok(vec![Token {
                value: self.wp.unk_token.clone(),
                id: self.wp.unk_token_id.ok_or("missing unk token")?,
                offsets: (0, sequence.len()),
            }])
        } else {
            Ok(sub_tokens)
        }
    }

    fn unigram_tokenize(&self, sentence: &str) -> Result<Vec<Token>, String> {
        if sentence.is_empty() {
            return Ok(vec![]);
        }
        #[derive(Debug, Clone)]
        struct Node {
            id: u32,
            score: f64,
            starts_at: Option<usize>,
        }
        impl Default for Node {
            fn default() -> Self {
                Self {
                    id: 0,
                    score: 0.0,
                    starts_at: None,
                }
            }
        }
        let cfg = &self.unigram;
        let size = sentence.len();
        let unk_score = cfg.min_score - 10.0;
        let mut best: Vec<Node> = vec![Node::default(); size + 1];
        let mut starts_at = 0usize;
        while starts_at < size {
            let best_here = best[starts_at].score;
            let mut has_single_node = false;
            let mblen = sentence[starts_at..].chars().next().unwrap().len_utf8();
            let mut end = starts_at;
            while end < size {
                let clen = sentence[end..].chars().next().unwrap().len_utf8();
                end += clen;
                let length = end - starts_at;
                if length > cfg.max_token_bytes {
                    break;
                }
                let sub = &sentence[starts_at..end];
                if let Some(id) = self.lookup_id_bytes(sub.as_bytes()) {
                    let score = self.scores()?[id as usize];
                    let target = &mut best[end];
                    let cand = score + best_here;
                    if target.starts_at.is_none() || cand > target.score {
                        target.score = cand;
                        target.starts_at = Some(starts_at);
                        target.id = id;
                    }
                    if length == mblen {
                        has_single_node = true;
                    }
                }
            }
            if !has_single_node {
                let Some(unk_id) = cfg.unk_id else {
                    return Err("missing unk id".into());
                };
                let target = &mut best[starts_at + mblen];
                let cand = unk_score + best_here;
                if target.starts_at.is_none() || cand > target.score {
                    target.score = cand;
                    target.starts_at = Some(starts_at);
                    target.id = unk_id;
                }
            }
            starts_at += mblen;
        }
        let mut ends_at = size;
        let mut results: Vec<String> = vec![];
        let mut token: Vec<String> = vec![];
        while ends_at > 0 {
            let node = &best[ends_at];
            let starts = node.starts_at.ok_or("unigram path error")?;
            if cfg.fuse_unk && Some(node.id) == cfg.unk_id {
                token.push(sentence[starts..ends_at].to_string());
            } else {
                if !token.is_empty() {
                    token.reverse();
                    results.push(token.concat());
                    token = vec![];
                }
                results.push(sentence[starts..ends_at].to_string());
            }
            ends_at = starts;
        }
        if !token.is_empty() {
            token.reverse();
            results.push(token.concat());
        }
        results.reverse();

        let mut offset = 0usize;
        let mut tokens = Vec::with_capacity(results.len());
        for string in results {
            let len = string.len();
            if let Some(id) = self.lookup_id(&string) {
                tokens.push(Token::new(id, string.clone(), (offset, offset + len)));
            } else if cfg.byte_fallback {
                let byte_tokens: Option<Vec<Token>> = string
                    .bytes()
                    .map(|byte| {
                        let bs = format!("<0x{byte:02X}>");
                        self.lookup_id(&bs)
                            .map(|id| Token::new(id, bs, (offset, offset + len)))
                    })
                    .collect();
                if let Some(bt) = byte_tokens {
                    tokens.extend(bt);
                    offset += len;
                    continue;
                }
                let id = cfg.unk_id.ok_or("missing unk id")?;
                tokens.push(Token::new(id, string, (offset, offset + len)));
            } else {
                let id = cfg.unk_id.ok_or("missing unk id")?;
                tokens.push(Token::new(id, string, (offset, offset + len)));
            }
            offset += len;
        }
        Ok(tokens)
    }
}

impl Model for CompactModel {
    type Trainer = BpeTrainer;

    fn tokenize(&self, sequence: &str) -> TrainerError {
        if sequence.len() > CACHE_MAX_BYTES {
            return self.tokenize_uncached(sequence);
        }
        TOKEN_CACHE.with(|cell| {
            let mut all = cell.borrow_mut();
            let cache = all.entry(self.cache_id).or_default();
            if let Some(hit) = cache.get(sequence) {
                return Ok(hit.clone());
            }
            let result = self.tokenize_uncached(sequence)?;
            if cache.len() < CACHE_MAX_ENTRIES {
                cache.insert(sequence.to_owned(), result.clone());
            }
            Ok(result)
        })
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.lookup_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        let b = self.token_bytes(id)?;
        String::from_utf8(b.to_vec()).ok()
    }

    fn get_vocab(&self) -> HashMap<String, u32> {
        // Not on any hot path; avoid materializing the full vocabulary in memory.
        HashMap::new()
    }

    fn get_vocab_size(&self) -> usize {
        self.vocab_count
    }

    fn save(&self, _folder: &Path, _prefix: Option<&str>) -> tokenizers::Result<Vec<PathBuf>> {
        Err("compact tokenizer cannot be saved".into())
    }

    fn get_trainer(&self) -> Self::Trainer {
        BpeTrainer::default()
    }
}

impl CompactModel {
    fn tokenize_uncached(&self, sequence: &str) -> TrainerError {
        let result = match self.kind {
            KIND_BPE => self.bpe_tokenize(sequence),
            KIND_WORDPIECE => self.wordpiece_tokenize(sequence),
            KIND_UNIGRAM => self.unigram_tokenize(sequence),
            _ => Err("unknown model kind".into()),
        };
        result.map_err(|e| -> tokenizers::Error { e.into() })
    }
}

// ---- BPE Word merge machinery (copied from tokenizers 0.23.2, storage-independent) ----

#[derive(Debug, Eq)]
struct Merge {
    pos: usize,
    rank: u32,
    new_id: u32,
}

impl PartialEq for Merge {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.pos == other.pos
    }
}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.rank != other.rank {
            other.rank.cmp(&self.rank)
        } else {
            other.pos.cmp(&self.pos)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Symbol {
    c: u32,
    prev: isize,
    next: isize,
    len: usize,
}
impl Symbol {
    fn merge_with(&mut self, other: &Self, new_c: u32) {
        self.c = new_c;
        self.len += other.len;
        self.next = other.next;
    }
}

#[derive(Clone, Default)]
struct Word {
    symbols: Vec<Symbol>,
}

impl Word {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            symbols: Vec::with_capacity(capacity),
        }
    }
    fn add(&mut self, c: u32, byte_len: usize) {
        let (prev, next) = {
            let len = self.symbols.len() as isize;
            if let Some(last) = self.symbols.last_mut() {
                last.next = len;
                (len - 1, -1)
            } else {
                (-1, -1)
            }
        };
        self.symbols.push(Symbol {
            c,
            prev,
            next,
            len: byte_len,
        });
    }
    fn merge_all<F: Fn(u32, u32) -> Option<(u32, u32)>>(&mut self, lookup: F) {
        let mut queue: BinaryHeap<Merge> = BinaryHeap::with_capacity(self.symbols.len());
        queue.extend(
            self.symbols
                .windows(2)
                .enumerate()
                .filter_map(|(index, window)| {
                    lookup(window[0].c, window[1].c).map(|m| Merge {
                        pos: index,
                        rank: m.0,
                        new_id: m.1,
                    })
                }),
        );
        while let Some(top) = queue.pop() {
            if top.pos >= self.symbols.len() || self.symbols[top.pos].len == 0 {
                continue;
            }
            if self.symbols[top.pos].next == -1 {
                continue;
            }
            let next_pos = self.symbols[top.pos].next as usize;
            if next_pos >= self.symbols.len() {
                continue;
            }
            let right = self.symbols[next_pos];
            let target_new_pair = (self.symbols[top.pos].c, right.c);
            match lookup(target_new_pair.0, target_new_pair.1) {
                Some((_, new_id)) if new_id == top.new_id => {}
                _ => continue,
            }
            self.symbols[top.pos].merge_with(&right, top.new_id);
            self.symbols[next_pos].len = 0;
            if right.next > -1 && (right.next as usize) < self.symbols.len() {
                self.symbols[right.next as usize].prev = top.pos as isize;
            }
            let current = self.symbols[top.pos];
            if current.prev >= 0 {
                let prev = current.prev as usize;
                if prev < self.symbols.len() {
                    let prev_symbol = self.symbols[prev];
                    if let Some((rank, new_id)) = lookup(prev_symbol.c, current.c) {
                        queue.push(Merge {
                            pos: prev,
                            rank,
                            new_id,
                        });
                    }
                }
            }
            let next = current.next as usize;
            if next < self.symbols.len() {
                let next_symbol = self.symbols[next];
                if let Some((rank, new_id)) = lookup(current.c, next_symbol.c) {
                    queue.push(Merge {
                        pos: top.pos,
                        rank,
                        new_id,
                    });
                }
            }
        }
        self.symbols.retain(|s| s.len != 0);
    }
    fn get_chars_iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.symbols.iter().map(|s| s.c)
    }
    fn get_offsets_iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut pos = 0usize;
        self.symbols.iter().map(move |symbol| {
            let new_pos = pos + symbol.len;
            let offset = (pos, new_pos);
            pos = new_pos;
            offset
        })
    }
}

pub type CompactTokenizer = TokenizerImpl<
    CompactModel,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

#[derive(Debug, Deserialize)]
struct AddedEntry {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

impl AddedEntry {
    fn into_token(self) -> (u32, AddedToken) {
        let id = self.id;
        (
            id,
            AddedToken {
                content: self.content,
                single_word: self.single_word,
                lstrip: self.lstrip,
                rstrip: self.rstrip,
                normalized: self.normalized,
                special: self.special,
            },
        )
    }
}

pub fn load_tokenizer(path: &Path, expected_sha: &[u8; 32]) -> Result<CompactTokenizer, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {e}", path.display()))? };
    let header = parse_header(&mmap)?;
    if header.sha256 != *expected_sha {
        return Err("rtok artifact does not match tokenizer.json sha256".into());
    }
    let meta: serde_json::Value = serde_json::from_slice(sec_bytes(&mmap, &header.sections, SEC_META))
        .map_err(|e| format!("meta json: {e}"))?;
    let config_json = sec_bytes(&mmap, &header.sections, SEC_CONFIG).to_vec();
    let model = CompactModel::new(mmap, header, &config_json)?;
    let mut tok = CompactTokenizer::new(model);

    let get_component = |key: &str| -> Result<Option<serde_json::Value>, String> {
        match meta.get(key) {
            Some(v) if !v.is_null() => Ok(Some(v.clone())),
            _ => Ok(None),
        }
    };
    let normalizer: Option<NormalizerWrapper> = match get_component("normalizer")? {
        Some(v) => Some(serde_json::from_value(v).map_err(|e| format!("normalizer: {e}"))?),
        None => None,
    };
    tok.with_normalizer(normalizer).map_err(|e| format!("set normalizer: {e}"))?;
    let pretok: Option<PreTokenizerWrapper> = match get_component("pre_tokenizer")? {
        Some(v) => Some(serde_json::from_value(v).map_err(|e| format!("pre_tokenizer: {e}"))?),
        None => None,
    };
    tok.with_pre_tokenizer(pretok);
    let post: Option<PostProcessorWrapper> = match get_component("post_processor")? {
        Some(v) => Some(serde_json::from_value(v).map_err(|e| format!("post_processor: {e}"))?),
        None => None,
    };
    tok.with_post_processor(post);
    let decoder: Option<DecoderWrapper> = match get_component("decoder")? {
        Some(v) => Some(serde_json::from_value(v).map_err(|e| format!("decoder: {e}"))?),
        None => None,
    };
    tok.with_decoder(decoder);

    let entries: Vec<AddedEntry> =
        serde_json::from_slice(sec_bytes(&tok.get_model().mmap, &tok.get_model().sections, SEC_ADDED))
            .map_err(|e| format!("added tokens: {e}"))?;
    let expected: Vec<(u32, String)> = entries
        .iter()
        .map(|e| (e.id, e.content.clone()))
        .collect();
    let tokens: Vec<AddedToken> = entries.into_iter().map(|e| e.into_token().1).collect();
    tok.add_tokens(tokens).map_err(|e| format!("add tokens: {e}"))?;
    for (id, content) in expected {
        let got = tok.token_to_id(&content).ok_or_else(|| format!("added token {content:?} missing"))?;
        if got != id {
            return Err(format!(
                "added token {content:?} got id {got}, expected {id}"
            ));
        }
    }

    if let Some(v) = get_component("truncation")? {
        let params: TruncationParams =
            serde_json::from_value(v).map_err(|e| format!("truncation: {e}"))?;
        tok.with_truncation(Some(params)).map_err(|e| format!("truncation: {e}"))?;
    }
    if let Some(v) = get_component("padding")? {
        let params: PaddingParams =
            serde_json::from_value(v).map_err(|e| format!("padding: {e}"))?;
        tok.with_padding(Some(params));
    }
    Ok(tok)
}
