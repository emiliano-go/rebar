//! Precompile a HuggingFace `tokenizer.json` into the compact `.rtok` format.

use crate::format::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

fn sha_from_hex(s: &str) -> Result<[u8; 32], String> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return Err("sha256 must be 64 hex chars".into());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (b[i * 2] as char).to_digit(16).ok_or("bad sha256 hex")?;
        let lo = (b[i * 2 + 1] as char).to_digit(16).ok_or("bad sha256 hex")?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

struct Vocab {
    tokens: Vec<Option<String>>,
    scores: Vec<f64>,
    map: HashMap<String, u32>,
}

fn parse_vocab(kind: u32, model: &Value) -> Result<Vocab, String> {
    if kind == KIND_UNIGRAM {
        let arr = model
            .get("vocab")
            .and_then(|v| v.as_array())
            .ok_or("unigram vocab must be an array")?;
        let mut tokens = Vec::with_capacity(arr.len());
        let mut scores = Vec::with_capacity(arr.len());
        let mut map = HashMap::with_capacity(arr.len());
        for (id, item) in arr.iter().enumerate() {
            let a = item.as_array().ok_or("unigram vocab entry must be [token, score]")?;
            if a.len() < 2 {
                return Err("unigram vocab entry too short".into());
            }
            let tok = a[0].as_str().ok_or("unigram token must be string")?;
            let sc = a[1].as_f64().ok_or("unigram score must be number")?;
            tokens.push(Some(tok.to_string()));
            scores.push(sc);
            map.entry(tok.to_string()).or_insert(id as u32);
        }
        return Ok(Vocab { tokens, scores, map });
    }
    let obj = model
        .get("vocab")
        .and_then(|v| v.as_object())
        .ok_or("vocab must be an object")?;
    let mut max_id = 0u32;
    let mut pairs: Vec<(String, u32)> = Vec::with_capacity(obj.len());
    for (tok, idv) in obj {
        let id = idv.as_u64().ok_or("vocab id must be integer")? as u32;
        max_id = max_id.max(id);
        pairs.push((tok.clone(), id));
    }
    let mut tokens = vec![None; (max_id + 1) as usize];
    let mut map = HashMap::with_capacity(pairs.len());
    for (tok, id) in pairs {
        tokens[id as usize] = Some(tok.clone());
        map.insert(tok, id);
    }
    let scores = Vec::new();
    Ok(Vocab { tokens, scores, map })
}

fn parse_merge(item: &Value) -> Result<(String, String), String> {
    if let Some(s) = item.as_str() {
        let parts: Vec<&str> = s.split(' ').collect();
        if parts.len() != 2 {
            return Err(format!("bad merge string: {s:?}"));
        }
        return Ok((parts[0].to_string(), parts[1].to_string()));
    }
    if let Some(a) = item.as_array() {
        if a.len() == 2 {
            if let (Some(x), Some(y)) = (a[0].as_str(), a[1].as_str()) {
                return Ok((x.to_string(), y.to_string()));
            }
        }
    }
    Err("bad merge entry".into())
}

fn opt_string(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(|x| x.as_str()).map(|s| s.to_string())
}

pub fn compile_file(src: &Path, out: &Path, sha_hex: &str) -> Result<(), String> {
    let sha = sha_from_hex(sha_hex)?;
    let text = std::fs::read_to_string(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    let root: Value = serde_json::from_str(&text).map_err(|e| format!("parse json: {e}"))?;
    let model = root.get("model").ok_or("missing model")?;
    let mtype = model.get("type").and_then(|v| v.as_str()).ok_or("missing model type")?;
    let kind = match mtype {
        "BPE" => KIND_BPE,
        "WordPiece" => KIND_WORDPIECE,
        "Unigram" => KIND_UNIGRAM,
        other => return Err(format!("unsupported model type {other}")),
    };

    let vocab = parse_vocab(kind, model)?;
    let vocab_count = vocab.tokens.len();
    if vocab_count == 0 {
        return Err("empty vocab".into());
    }

    // Vocab blob + offsets.
    let mut blob: Vec<u8> = Vec::new();
    let mut offsets: Vec<u32> = Vec::with_capacity(vocab_count + 1);
    offsets.push(0);
    for tok in &vocab.tokens {
        if let Some(t) = tok {
            blob.extend_from_slice(t.as_bytes());
        }
        offsets.push(u32::try_from(blob.len()).map_err(|_| "vocab blob too large")?);
    }

    // Token lookup table: open addressing, (hash, id), empty id = u32::MAX.
    let lookup_cap = next_pow2((vocab_count * 2).max(4));
    let mask = lookup_cap - 1;
    let mut lookup: Vec<u32> = vec![0; lookup_cap * 2];
    for slot in lookup.chunks_mut(2) {
        slot[1] = u32::MAX;
    }
    for (id, tok) in vocab.tokens.iter().enumerate() {
        let Some(t) = tok else { continue };
        let h = fnv1a(t.as_bytes());
        let mut idx = (h as usize) & mask;
        while lookup[idx * 2 + 1] != u32::MAX {
            idx = (idx + 1) & mask;
        }
        lookup[idx * 2] = h;
        lookup[idx * 2 + 1] = id as u32;
    }
    let lookup_bytes: Vec<u8> = lookup.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Scores for Unigram only.
    let mut score_bytes = Vec::new();
    if kind == KIND_UNIGRAM {
        if vocab.scores.len() != vocab_count {
            return Err("score/vocab length mismatch".into());
        }
        for s in &vocab.scores {
            score_bytes.extend_from_slice(&s.to_le_bytes());
        }
    }

    // Merges for BPE.
    let mut merge_cap = 0usize;
    let mut merge_bytes: Vec<u8> = Vec::new();
    if kind == KIND_BPE {
        let prefix = opt_string(model, "continuing_subword_prefix");
        let prefix_len = prefix.as_ref().map(|s| s.len()).unwrap_or(0);
        let merges = model
            .get("merges")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut entries: Vec<(u64, u64)> = Vec::with_capacity(merges.len());
        for (rank, item) in merges.iter().enumerate() {
            let (a, b) = parse_merge(item)?;
            let a_id = *vocab.map.get(&a).ok_or_else(|| format!("merge token {a:?} not in vocab"))?;
            let b_id = *vocab.map.get(&b).ok_or_else(|| format!("merge token {b:?} not in vocab"))?;
            if b.len() < prefix_len {
                return Err("merge b shorter than prefix".into());
            }
            let new_token = format!("{}{}", a, &b[prefix_len..]);
            let new_id = *vocab
                .map
                .get(&new_token)
                .ok_or_else(|| format!("merged token {new_token:?} not in vocab"))?;
            let key = ((a_id as u64) << 32) | b_id as u64;
            let val = ((rank as u64) << 32) | new_id as u64;
            entries.push((key, val));
        }
        merge_cap = if entries.is_empty() { 0 } else { next_pow2(entries.len() * 2) };
        if merge_cap > 0 {
            let mmask = merge_cap - 1;
            let mut slots: Vec<u64> = vec![u64::MAX; merge_cap * 2];
            for idx in (1..slots.len()).step_by(2) {
                slots[idx] = 0;
            }
            for (key, val) in entries {
                let h = hash_pair(key);
                let mut idx = (h as usize) & mmask;
                while slots[idx * 2] != u64::MAX {
                    if slots[idx * 2] == key {
                        return Err("duplicate merge pair".into());
                    }
                    idx = (idx + 1) & mmask;
                }
                slots[idx * 2] = key;
                slots[idx * 2 + 1] = val;
            }
            merge_bytes = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
        }
    }

    // Component configs, preserving exact JSON semantics.
    let mut cfg_model = model.clone();
    if let Some(obj) = cfg_model.as_object_mut() {
        obj.remove("vocab");
        obj.remove("merges");
    }
    let config_json = serde_json::to_vec(&cfg_model).map_err(|e| e.to_string())?;
    let meta = json!({
        "normalizer": root.get("normalizer").cloned().unwrap_or(Value::Null),
        "pre_tokenizer": root.get("pre_tokenizer").cloned().unwrap_or(Value::Null),
        "post_processor": root.get("post_processor").cloned().unwrap_or(Value::Null),
        "decoder": root.get("decoder").cloned().unwrap_or(Value::Null),
        "truncation": root.get("truncation").cloned().unwrap_or(Value::Null),
        "padding": root.get("padding").cloned().unwrap_or(Value::Null),
    });
    let meta_json = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
    let added = root
        .get("added_tokens")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    let added_json = serde_json::to_vec(&added).map_err(|e| e.to_string())?;

    let offsets_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();

    let sections_bytes: [Vec<u8>; N_SECTIONS] = [
        meta_json,
        config_json,
        added_json,
        blob,
        offsets_bytes,
        lookup_bytes,
        score_bytes,
        merge_bytes,
    ];
    let mut sections = [(0u64, 0u64); N_SECTIONS];
    let mut body: Vec<u8> = Vec::new();
    let mut cursor = HEADER_LEN;
    for (i, sec) in sections_bytes.iter().enumerate() {
        let pad = (8 - (cursor % 8)) % 8;
        body.extend(std::iter::repeat(0u8).take(pad));
        cursor += pad;
        sections[i] = (cursor as u64, sec.len() as u64);
        body.extend_from_slice(sec);
        cursor += sec.len();
    }
    let header = build_header(
        kind,
        vocab_count as u32,
        lookup_cap as u32,
        merge_cap as u32,
        sha,
        sections,
    );
    let mut out_bytes = header;
    out_bytes.extend_from_slice(&body);

    // Atomic replace so concurrent readers never see a partial artifact.
    let tmp = out.with_extension(format!("rtok.tmp.{}", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, &out_bytes) {
        return Err(format!("write {}: {e}", tmp.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, out) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("rename {}: {e}", out.display()));
    }
    Ok(())
}
