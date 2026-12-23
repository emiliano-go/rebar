//! C ABI over the pure-text kernels the organ already owns.
//!
//! These are not archive operations: they take text and return text
//! positions, so they run in the caller's process through ctypes instead of
//! one daemon round trip per span. The stem rule is `token::py_token_stem`,
//! the same one the archive indexes with - there is exactly one copy, here.
//!
//! String buffers use the repository convention: UTF-32 codepoints plus an
//! offsets array of `n + 1` entries. Every returned buffer is released with
//! `rb_free_u32`, never with libc free.

use crate::token;
use std::collections::HashMap;

fn split_cp(cp: &[u32], offs: &[u32]) -> Vec<String> {
    offs.windows(2)
        .map(|w| {
            let (a, b) = (w[0] as usize, w[1] as usize);
            cp[a..b].iter().map(|&c| char::from_u32(c).unwrap_or('\u{fffd}')).collect()
        })
        .collect()
}

fn leak_u32_n(v: Vec<u32>, out_buf: *mut *mut u32) -> usize {
    let boxed = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u32;
    unsafe {
        *out_buf = ptr;
    }
    len
}

fn leak_u32(v: Vec<u32>, out_buf: *mut *mut u32, out_len: *mut usize) -> i32 {
    let len = leak_u32_n(v, out_buf);
    unsafe {
        *out_len = len;
    }
    0
}

/// Release a byte buffer returned by the chart-geometry entry points.
#[no_mangle]
pub unsafe extern "C" fn rb_free_u8(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_free_u32(ptr: *mut u32, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

/// Select match indices around anchor positions.
///
/// Pure index arithmetic over two arrays the caller already has: the regex
/// scan that produced `starts` is C-speed in Python, while the double loop
/// over positions and matches is not. `mode` 0 is `near` (every match within
/// `radius` of any position, in match order); mode 1 is `closest` (for each
/// position, the nearest match within the radius, earliest on a tie, one
/// entry per position). Indices, not offsets, so the caller maps them back to
/// the match objects (and their captured groups) it already holds.
///
/// Writes at most `out_cap` indices and the count to `out_n`; returns -2
/// rather than truncating when the capacity is short. No allocation crosses
/// the boundary.
#[no_mangle]
pub unsafe extern "C" fn rb_matches_near(
    pos: *const u32,
    n_pos: usize,
    starts: *const u32,
    n_starts: usize,
    radius: u32,
    mode: u32,
    out: *mut u32,
    out_cap: usize,
    out_n: *mut usize,
) -> i32 {
    if out_n.is_null() || (n_pos > 0 && pos.is_null())
        || (n_starts > 0 && starts.is_null()) || (out_cap > 0 && out.is_null())
    {
        return -1;
    }
    let pos: &[u32] = if n_pos == 0 { &[] } else { unsafe { std::slice::from_raw_parts(pos, n_pos) } };
    let starts: &[u32] = if n_starts == 0 { &[] } else { unsafe { std::slice::from_raw_parts(starts, n_starts) } };
    let out: &mut [u32] = if out_cap == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(out, out_cap) } };
    let r = radius as u64;
    let mut k = 0usize;
    if mode == 1 {
        for &p in pos {
            let mut best: Option<u32> = None;
            let mut bd = u64::MAX;
            for (j, &m) in starts.iter().enumerate() {
                let d = (m as i64 - p as i64).unsigned_abs();
                if d <= r && d < bd {
                    bd = d;
                    best = Some(j as u32);
                }
            }
            if let Some(m) = best {
                if k >= out.len() {
                    return -2;
                }
                out[k] = m;
                k += 1;
            }
        }
    } else {
        for (j, &m) in starts.iter().enumerate() {
            if pos.iter().any(|&p| (m as i64 - p as i64).unsigned_abs() <= r) {
                if k >= out.len() {
                    return -2;
                }
                out[k] = j as u32;
                k += 1;
            }
        }
    }
    unsafe { *out_n = k };
    0
}

/// Batched term hits: the episodic matcher's stem sequence over many texts.
///
/// Per-call FFI loses on short sentences, and returning stem strings only to
/// decode them in Python loses again, so one call returns, for every text,
/// one index per token into the caller's `terms` (or `u32::MAX`). The Python
/// side then builds its sequence from strings it already owns.
///
/// `text_blob` is the UTF-8 concatenation and `text_off` its `n_texts + 1`
/// byte offsets; `terms` is a UTF-32 buffer with `n_terms + 1` offsets.
/// Returned buffers, all released with `rb_free_u32`: `out_idx`/`out_idx_len`
/// the term indices, and `out_text_off` the `n_texts + 1` indices where each
/// text starts in `out_idx`.
#[no_mangle]
pub unsafe extern "C" fn rb_stem_hits_many(
    text_blob: *const u8,
    text_blob_len: usize,
    text_off: *const u32,
    n_texts: usize,
    terms: *const u32,
    term_off: *const u32,
    n_terms: usize,
    out_idx: *mut *mut u32,
    out_idx_len: *mut usize,
    out_text_off: *mut *mut u32,
) -> i32 {
    if text_blob.is_null() || text_off.is_null() || terms.is_null()
        || term_off.is_null() || out_idx.is_null() || out_idx_len.is_null()
        || out_text_off.is_null()
    {
        return -1;
    }
    let blob = unsafe { std::slice::from_raw_parts(text_blob, text_blob_len) };
    let Ok(blob) = std::str::from_utf8(blob) else { return -2 };
    let offs_in = unsafe { std::slice::from_raw_parts(text_off, n_texts + 1) };
    let tcp = unsafe { std::slice::from_raw_parts(terms, term_off.add(n_terms).read() as usize) };
    let toff = unsafe { std::slice::from_raw_parts(term_off, n_terms + 1) };
    let wanted: HashMap<String, u32> = split_cp(tcp, toff)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, i as u32))
        .collect();
    let mut idx: Vec<u32> = Vec::new();
    let mut text_idx_off: Vec<u32> = vec![0];
    for i in 0..n_texts {
        let (a, b) = (offs_in[i] as usize, offs_in[i + 1] as usize);
        if a > b || b > blob.len() || !blob.is_char_boundary(a)
            || !blob.is_char_boundary(b)
        {
            return -3;
        }
        let low = blob[a..b].to_lowercase();
        let bs = low.as_bytes();
        let mut k = 0usize;
        while k < bs.len() {
            if bs[k].is_ascii_lowercase() || bs[k].is_ascii_digit() || bs[k] == b'\'' {
                let start = k;
                while k < bs.len()
                    && (bs[k].is_ascii_lowercase() || bs[k].is_ascii_digit()
                        || bs[k] == b'\'')
                {
                    k += 1;
                }
                let st = token::py_token_stem(&low[start..k]);
                idx.push(wanted.get(&st).copied().unwrap_or(u32::MAX));
            } else {
                k += 1;
            }
        }
        text_idx_off.push(idx.len() as u32);
    }
    let r1 = leak_u32(idx, out_idx, out_idx_len);
    let _ = leak_u32_n(text_idx_off, out_text_off);
    r1
}

/// Anchor scan: the Python consumer's stem matching over one text.
///
/// Tokenizes exactly like `re.finditer(r"[A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z]{2,}")`,
/// stems every token with `py_token_stem`, and emits `(char position,
/// wanted-stem index)` for each token whose stem is one of the wanted ones.
/// Positions are character offsets (what `re.Match.start()` returns on a
/// `str`), not byte offsets.
///
/// `stems` is a UTF-32 buffer with `n_stems + 1` offsets. The returned pair
/// buffer is released with `rb_free_u32(ptr, len)`.
#[no_mangle]
pub unsafe extern "C" fn rb_anchor_scan(
    text: *const u8,
    text_len: usize,
    stems: *const u32,
    stem_offs: *const u32,
    n_stems: usize,
    out_pairs: *mut *mut u32,
    out_len: *mut usize,
) -> i32 {
    if text.is_null() || stems.is_null() || stem_offs.is_null()
        || out_pairs.is_null() || out_len.is_null()
    {
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(text, text_len) };
    let Ok(text) = std::str::from_utf8(bytes) else { return -2 };
    let cp = unsafe { std::slice::from_raw_parts(stems, stem_offs.add(n_stems).read() as usize) };
    let offs = unsafe { std::slice::from_raw_parts(stem_offs, n_stems + 1) };
    let wanted: HashMap<String, u32> = split_cp(cp, offs)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, i as u32))
        .collect();
    let mut pairs: Vec<u32> = Vec::new();
    for (pos, tok) in token::anchor_tokens(text) {
        if let Some(&idx) = wanted.get(&token::py_token_stem(tok)) {
            pairs.push(pos as u32);
            pairs.push(idx);
        }
    }
    leak_u32(pairs, out_pairs, out_len)
}

/// The personal-memory reader's stem rule, byte-for-byte
/// `memory_evidence._stem`: strip one of ing/ed/es/s when the word is longer
/// than the suffix plus two, then keep at most five characters.
fn mem_stem(w: &str) -> &str {
    let mut w = w;
    for suf in ["ing", "ed", "es", "s"] {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            w = &w[..w.len() - suf.len()];
            break;
        }
    }
    &w[..w.len().min(5)]
}

/// Distinct stems of one text, in first-appearance order.
///
/// The token rule is `re.findall(r"[a-z0-9]+", text.lower())`, so the text is
/// lowered with full Unicode case mapping and only ASCII letters and digits
/// are kept; everything else is a boundary.
fn mem_stem_set(text: &str, out: &mut Vec<String>) {
    out.clear();
    let mut cur = String::new();
    let mut flush = |cur: &mut String, out: &mut Vec<String>| {
        if cur.is_empty() {
            return;
        }
        let st = mem_stem(cur);
        if !out.iter().any(|s| s == st) {
            out.push(st.to_string());
        }
        cur.clear();
    };
    for c in text.chars() {
        for lc in c.to_lowercase() {
            if lc.is_ascii_lowercase() || lc.is_ascii_digit() {
                cur.push(lc);
            } else {
                flush(&mut cur, out);
            }
        }
    }
    flush(&mut cur, out);
}

/// Batched per-sentence stems for the personal-memory reader.
///
/// `_idf` and `rank_evidence` rebuild `{_stem(t) for t in _toks(sent)}` for
/// every sentence of the archive on every question, which measured as 96% of
/// all `_stem` calls and the top entry of the memory profile. One call here
/// replaces all of them: `text_blob` is the UTF-8 concatenation of the
/// sentences and `text_off` its `n_texts + 1` byte offsets.
///
/// Returns the interned stem vocabulary as UTF-32 codepoints (`out_vocab`,
/// `out_vocab_n`) with `out_vocab_off` (`n + 1` entries), and per text the
/// vocabulary indices of its distinct stems (`out_idx`, `out_idx_len`) with
/// `out_idx_off` (`n_texts + 1` entries). All four buffers are released with
/// `rb_free_u32`; the two offset arrays pass their own length.
#[no_mangle]
pub unsafe extern "C" fn rb_mem_stem_sets_many(
    text_blob: *const u8,
    text_blob_len: usize,
    text_off: *const u32,
    n_texts: usize,
    out_vocab: *mut *mut u32,
    out_vocab_off: *mut *mut u32,
    out_vocab_n: *mut usize,
    out_idx: *mut *mut u32,
    out_idx_off: *mut *mut u32,
    out_idx_len: *mut usize,
) -> i32 {
    if text_blob.is_null() || text_off.is_null() || out_vocab.is_null()
        || out_vocab_off.is_null() || out_vocab_n.is_null() || out_idx.is_null()
        || out_idx_off.is_null() || out_idx_len.is_null()
    {
        return -1;
    }
    let blob = unsafe { std::slice::from_raw_parts(text_blob, text_blob_len) };
    let Ok(blob) = std::str::from_utf8(blob) else { return -2 };
    let offs = unsafe { std::slice::from_raw_parts(text_off, n_texts + 1) };
    let mut prev = 0u32;
    for (i, &o) in offs.iter().enumerate() {
        if (i == 0 && o != 0) || o < prev || o as usize > blob.len() {
            return -3;
        }
        prev = o;
    }
    let mut vocab: HashMap<String, u32> = HashMap::new();
    let mut vocab_cp: Vec<u32> = Vec::new();
    let mut vocab_off: Vec<u32> = vec![0];
    let mut idx: Vec<u32> = Vec::new();
    let mut idx_off: Vec<u32> = vec![0];
    let mut stems: Vec<String> = Vec::new();
    for w in offs.windows(2) {
        let text = &blob[w[0] as usize..w[1] as usize];
        mem_stem_set(text, &mut stems);
        for st in &stems {
            let next = vocab.len() as u32;
            let id = *vocab.entry(st.clone()).or_insert(next);
            if id == next {
                for c in st.chars() {
                    vocab_cp.push(c as u32);
                }
                vocab_off.push(vocab_cp.len() as u32);
            }
            idx.push(id);
        }
        idx_off.push(idx.len() as u32);
    }
    let n_vocab = vocab.len();
    let r1 = leak_u32(vocab_cp, out_vocab, out_vocab_n);
    let _ = leak_u32_n(vocab_off, out_vocab_off);
    let r2 = leak_u32(idx, out_idx, out_idx_len);
    let _ = leak_u32_n(idx_off, out_idx_off);
    if r1 != 0 { r1 } else { r2 }
}


// -- fact-object memory store ---------------------------------------------
//
// The store owns a heap object across the boundary; queries and serialized
// payloads come back as one UTF-8 buffer released with `rb_free_u8`. These are
// byte payloads (JSON, packed binary), not the UTF-32 codepoint buffers the
// text kernels above use, so UTF-8 is the correct unit here and the length is
// a byte count. The Python side keeps a fallback: no library means the
// existing memory path runs unchanged.

use crate::factstore::{Fact, FactStore};

fn leak_u8(v: Vec<u8>, out_buf: *mut *mut u8, out_len: *mut usize) -> i32 {
    let boxed = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_buf = ptr;
        *out_len = len;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_free_u8(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

#[no_mangle]
pub extern "C" fn rb_factstore_new() -> *mut FactStore {
    Box::into_raw(Box::new(FactStore::new()))
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_free(store: *mut FactStore) {
    if !store.is_null() {
        unsafe {
            let _ = Box::from_raw(store);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_len(store: *const FactStore) -> usize {
    if store.is_null() {
        return 0;
    }
    unsafe { (&*store).len() }
}

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_add_json(
    store: *mut FactStore,
    json: *const u8,
    len: usize,
) -> i32 {
    if store.is_null() {
        return -1;
    }
    let Some(raw) = bytes(json, len) else { return -1 };
    let Ok(text) = std::str::from_utf8(raw) else { return -2 };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(text) else { return -2 };
    let rows = match doc {
        serde_json::Value::Array(a) => a,
        other => vec![other],
    };
    let store = unsafe { &mut *store };
    for row in rows {
        let get = |k: &str| {
            row.get(k).and_then(|v| v.as_str()).unwrap_or_default().to_string()
        };
        let text = get("text");
        let value = get("value");
        if value.is_empty() && !text.is_empty() {
            store.add_text(&text, &get("source"), &get("date"));
            continue;
        }
        store.add(Fact {
            entity: get("entity"),
            relation: get("relation"),
            value,
            date: get("date"),
            source: get("source"),
            precedence: row.get("precedence").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
            text,
        });
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_add_text(
    store: *mut FactStore,
    text: *const u8,
    text_len: usize,
    source: *const u8,
    source_len: usize,
    date: *const u8,
    date_len: usize,
) -> i32 {
    if store.is_null() {
        return -1;
    }
    let (Some(t), Some(s), Some(d)) =
        (bytes(text, text_len), bytes(source, source_len), bytes(date, date_len))
    else {
        return -1;
    };
    let (Ok(t), Ok(s), Ok(d)) = (
        std::str::from_utf8(t),
        std::str::from_utf8(s),
        std::str::from_utf8(d),
    ) else {
        return -2;
    };
    unsafe { (&mut *store).add_text(t, s, d) };
    0
}

fn hit_json(h: &crate::factstore::FactHit<'_>) -> serde_json::Value {
    let f = h.fact;
    serde_json::json!({
        "entity": f.entity,
        "relation": f.relation,
        "value": f.value,
        "date": f.date,
        "text": f.text,
        "sources": f.sources,
        "precedence": f.precedence,
        "seq": f.seq,
        "live": f.live(),
        "conflict": f.conflict,
        "score": h.score,
        "channels": h.channels,
    })
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_query_json(
    store: *const FactStore,
    question: *const u8,
    question_len: usize,
    k: u32,
    history: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if store.is_null() || out.is_null() || out_len.is_null() {
        return -1;
    }
    let Some(q) = bytes(question, question_len) else { return -1 };
    let Ok(q) = std::str::from_utf8(q) else { return -2 };
    let store = unsafe { &*store };
    let hits = store.query_opts(q, k as usize, history != 0);
    let rows: Vec<serde_json::Value> = hits.iter().map(hit_json).collect();
    let payload = serde_json::Value::Array(rows).to_string().into_bytes();
    leak_u8(payload, out, out_len)
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_serialize(
    store: *const FactStore,
    packed: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if store.is_null() || out.is_null() || out_len.is_null() {
        return -1;
    }
    let data = unsafe { (&*store).serialize(packed != 0) };
    leak_u8(data, out, out_len)
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_load(
    store: *mut FactStore,
    data: *const u8,
    len: usize,
    packed: u32,
) -> i32 {
    if store.is_null() {
        return -1;
    }
    let Some(raw) = bytes(data, len) else { return -1 };
    match FactStore::deserialize(raw, packed != 0) {
        Ok(loaded) => {
            unsafe { *store = loaded };
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_factstore_stats_json(
    store: *const FactStore,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if store.is_null() || out.is_null() || out_len.is_null() {
        return -1;
    }
    let s = unsafe { (&*store).stats() };
    let payload = serde_json::json!({
        "objects": s.objects,
        "live": s.live,
        "superseded": s.superseded,
        "conflicts": s.conflicts,
        "sources": s.sources,
        "terms": s.terms,
    })
    .to_string()
    .into_bytes();
    leak_u8(payload, out, out_len)
}

#[cfg(test)]
mod mem_tests {
    use super::{mem_stem, mem_stem_set};

    fn stems(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        mem_stem_set(text, &mut out);
        out
    }

    #[test]
    fn stem_rule_matches_the_python_reference() {
        // _stem: one suffix, then a five-character prefix.
        assert_eq!(mem_stem("completed"), "compl");
        assert_eq!(mem_stem("complete"), "compl");
        assert_eq!(mem_stem("degrees"), "degre");
        assert_eq!(mem_stem("degree"), "degre");
        assert_eq!(mem_stem("visiting"), "visit");
        assert_eq!(mem_stem("is"), "is");
        // the suffix order is ing, ed, es, s: "bikes" loses "es", not "s"
        assert_eq!(mem_stem("bikes"), "bik");
    }

    #[test]
    fn token_rule_is_ascii_alnum_over_the_lowered_text() {
        assert_eq!(stems("I completed degrees in Business Administration."),
                   ["i", "compl", "degre", "in", "busin", "admin"]);
        // non-ASCII letters are boundaries after lowering, as in [a-z0-9]+
        assert_eq!(stems("café Riga"), ["caf", "riga"]);
        // dedup keeps first-appearance order
        assert_eq!(stems("bikes bike biking"), ["bik", "bike"]);
        assert_eq!(stems(""), Vec::<String>::new());
    }
}
