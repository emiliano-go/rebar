//! Fast paths for rebar's Python hot loops (ctypes FFI, mirroring
//! decoder-rs). First module: spanselect candidate enumeration
//! (organ/spanselect.py `candidates`) - the any-kind enumeration is
//! O(widths x positions) of pure Python loop work; word/digits kinds
//! were already run-based in Python and are replicated here so one
//! call covers every kind with identical semantics.
//!
//! Input is codepoints (u32 array): for a str source the caller passes
//! its characters; for a bytes source the byte values. `ascii_only`
//! selects the classification domain exactly as the Python helpers do
//! (bytes `_alnum` is ASCII [0-9A-Za-z]; str `_alnum` is Unicode-aware;
//! digits are ASCII for the helper and Unicode-Nd for the regex path
//! the Python digits branch uses on str - approximated here by
//! char::is_numeric for the non-ASCII domain).
//! Output is a flat [start, end, start, end, ...] codepoint-index
//! buffer the caller slices its own source with (and dedupes).

fn is_alnum(cp: u32, ascii_only: bool) -> bool {
    if ascii_only {
        (48..=57).contains(&cp) || (65..=90).contains(&cp) || (97..=122).contains(&cp)
    } else {
        char::from_u32(cp).map(|c| c.is_alphanumeric()).unwrap_or(false)
    }
}

fn is_digit(cp: u32, ascii_only: bool) -> bool {
    if ascii_only {
        (48..=57).contains(&cp)
    } else {
        // Python re \d on str: Unicode category Nd. is_numeric is
        // broader (Nl/No included) - accepted divergence on exotic
        // digit blocks only; ASCII serving texts are unaffected.
        char::from_u32(cp).map(|c| c.is_numeric()).unwrap_or(false)
    }
}

fn pairs_any(chars: &[u32], lo: usize, hi: usize, out: &mut Vec<u32>) {
    let n = chars.len();
    for w in lo..=hi {
        if w > n {
            break;
        }
        for at in 0..=(n - w) {
            out.push(at as u32);
            out.push((at + w) as u32);
        }
    }
}

fn pairs_word(chars: &[u32], lo: usize, hi: usize, ascii_only: bool, out: &mut Vec<u32>) {
    let n = chars.len();
    let mut ends: Vec<usize> = Vec::new();
    for e in 0..=n {
        if e == n || !is_alnum(chars[e], ascii_only) {
            ends.push(e);
        }
    }
    for at in 0..n {
        if at > 0 && is_alnum(chars[at - 1], ascii_only) {
            continue;
        }
        let lo_i = ends.partition_point(|&e| e < at + lo);
        let hi_i = ends.partition_point(|&e| e <= at + hi);
        for &e in &ends[lo_i..hi_i] {
            out.push(at as u32);
            out.push(e as u32);
        }
    }
}

fn pairs_digits(chars: &[u32], lo: usize, hi: usize, ascii_only: bool, out: &mut Vec<u32>) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        if is_digit(chars[i], ascii_only) {
            let s = i;
            while i < n && is_digit(chars[i], ascii_only) {
                i += 1;
            }
            if i - s >= lo && i - s <= hi {
                out.push(s as u32);
                out.push(i as u32);
            }
        } else {
            i += 1;
        }
    }
}

/// kind: 0=any, 1=word, 2=digits. Returns 0 on success; on success
/// *out_ptr owns a buffer of *out_len u32s (free with rb_free_u32).
#[no_mangle]
pub extern "C" fn rb_candidates(
    chars: *const u32,
    len: usize,
    lo: u32,
    hi: u32,
    kind: u32,
    ascii_only: i32,
    out_ptr: *mut *mut u32,
    out_len: *mut usize,
) -> i32 {
    if chars.is_null() || out_ptr.is_null() || out_len.is_null() || lo < 1 || hi < lo {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(chars, len) };
    let mut out: Vec<u32> = Vec::new();
    match kind {
        0 => pairs_any(slice, lo as usize, hi as usize, &mut out),
        1 => pairs_word(slice, lo as usize, hi as usize, ascii_only != 0, &mut out),
        2 => pairs_digits(slice, lo as usize, hi as usize, ascii_only != 0, &mut out),
        _ => return -2,
    }
    let mut boxed = out.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

/// Keyword-match for the routing scorer: text token ids vs keyword
/// token-id sequences (concatenated in `kw_data`, separated by
/// u32::MAX; `kw_lens` gives each keyword's token count). Returns a
/// leaked u8 per keyword (1 = the token sequence occurs contiguously
/// in the text). Rolling-hash n-gram set over the text + exact verify
/// on hash hits, so collisions cannot false-positive.
#[no_mangle]
pub extern "C" fn rb_route_match(
    text: *const u32,
    text_len: usize,
    kw_data: *const u32,
    kw_data_len: usize,
    kw_lens: *const u32,
    n_kw: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if text.is_null() || kw_data.is_null() || kw_lens.is_null()
        || out_ptr.is_null() || out_len.is_null()
    {
        return -1;
    }
    let text = unsafe { std::slice::from_raw_parts(text, text_len) };
    let kw_data = unsafe { std::slice::from_raw_parts(kw_data, kw_data_len) };
    let kw_lens = unsafe { std::slice::from_raw_parts(kw_lens, n_kw) };
    let max_n = kw_lens.iter().copied().max().unwrap_or(0) as usize;
    // Rolling polynomial hash -> occurrence positions per n-gram length.
    use std::collections::HashSet;
    let mut grams: HashSet<u64> = HashSet::new();
    let gram_hash = |w: &[u32]| -> u64 {
        let n = w.len();
        let mut h: u64 = 0;
        for (j, &id) in w.iter().enumerate() {
            h = h.wrapping_add((id as u64).wrapping_add(1)
                .wrapping_mul(0x9E3779B97F4A7C15)
                .rotate_left(((n - 1 - j) * 8) as u32));
        }
        h
    };
    if max_n > 0 && text_len >= 1 {
        for n in 1..=max_n.min(text_len) {
            for w in text.windows(n) {
                grams.insert(gram_hash(w));
            }
        }
    }
    let mut out: Vec<u8> = vec![0u8; n_kw];
    let mut off = 0usize;
    for (ki, &klen) in kw_lens.iter().enumerate() {
        let klen = klen as usize;
        if klen == 0 || off + klen > kw_data.len() {
            continue;
        }
        let kw = &kw_data[off..off + klen];
        off += klen;
        if klen > text_len {
            continue;
        }
        if !grams.contains(&gram_hash(kw)) {
            continue;
        }
        // Exact verify (hash collisions cannot false-positive).
        if text.windows(klen).any(|w| w == kw) {
            out[ki] = 1;
        }
    }
    // Include the data_len output slot via out_len convention: caller
    // frees with rb_free_u8.
    let mut boxed = out.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

/// Indexed variant: `hashes`/`kw_idx` is a sorted (gram_hash,
/// keyword_index) table built once per registry by the caller.
/// Text grams are binary-searched in the table; only candidate
/// keywords are exact-verified. Returns matched keyword indices as
/// a leaked u32 array (caller frees with rb_free_u32). Same results
/// as rb_route_match without rehashing every keyword per call.
#[no_mangle]
pub extern "C" fn rb_route_match_idx(
    text: *const u32,
    text_len: usize,
    hashes: *const u64,
    kw_idx: *const u32,
    n_ent: usize,
    kw_data: *const u32,
    kw_lens: *const u32,
    n_kw: usize,
    out_ptr: *mut *mut u32,
    out_len: *mut usize,
) -> i32 {
    if text.is_null() || hashes.is_null() || kw_idx.is_null()
        || kw_data.is_null() || kw_lens.is_null() || out_ptr.is_null()
        || out_len.is_null()
    {
        return -1;
    }
    let text = unsafe { std::slice::from_raw_parts(text, text_len) };
    let hashes = unsafe { std::slice::from_raw_parts(hashes, n_ent) };
    let kw_idx = unsafe { std::slice::from_raw_parts(kw_idx, n_ent) };
    let kw_lens = unsafe { std::slice::from_raw_parts(kw_lens, n_kw) };
    use std::collections::HashSet;
    let max_n = kw_lens.iter().copied().max().unwrap_or(0) as usize;
    let gram_hash = |w: &[u32]| -> u64 {
        let n = w.len();
        let mut h: u64 = 0;
        for (j, &id) in w.iter().enumerate() {
            h = h.wrapping_add((id as u64).wrapping_add(1)
                .wrapping_mul(0x9E3779B97F4A7C15)
                .rotate_left(((n - 1 - j) * 8) as u32));
        }
        h
    };
    let mut grams: HashSet<u64> = HashSet::new();
    if max_n > 0 && text_len >= 1 {
        for n in 1..=max_n.min(text_len) {
            for w in text.windows(n) {
                grams.insert(gram_hash(w));
            }
        }
    }
    let mut cand: Vec<u32> = Vec::new();
    for g in &grams {
        let mut i = hashes.partition_point(|&h| h < *g);
        while i < n_ent && hashes[i] == *g {
            cand.push(kw_idx[i]);
            i += 1;
        }
    }
    cand.sort_unstable();
    cand.dedup();
    let kw_data_len: usize = kw_lens.iter().map(|&l| l as usize).sum();
    let kw_data = unsafe { std::slice::from_raw_parts(kw_data, kw_data_len) };
    let mut offs: Vec<usize> = Vec::with_capacity(n_kw + 1);
    let mut off = 0usize;
    offs.push(0);
    for &l in kw_lens {
        off += l as usize;
        offs.push(off);
    }
    let mut out: Vec<u32> = Vec::new();
    for &ki in &cand {
        let ki = ki as usize;
        if ki >= n_kw {
            continue;
        }
        let kw = &kw_data[offs[ki]..offs[ki + 1]];
        if !kw.is_empty() && text.windows(kw.len()).any(|w| w == kw) {
            out.push(ki as u32);
        }
    }
    let mut boxed = out.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

#[no_mangle]
pub extern "C" fn rb_free_u8(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

fn damerau_le1(a: &[u32], b: &[u32]) -> bool {
    // Exact port of ToolCtl._edit_le(a, b, 1): banded Damerau-Levenshtein
    // with adjacent transposition costing one edit (the Python loop with
    // row-min early exit; k=1 specialization kept faithful row by row).
    // Stack rows for the common short-token case (no per-call heap
    // allocation); long inputs keep the allocating DP below.
    if a == b {
        return true;
    }
    if (a.len() as i64 - b.len() as i64).abs() > 1 {
        return false;
    }
    let nb = b.len();
    if nb > 32 {
        let mut prev: Vec<usize> = (0..=nb).collect();
        let mut pprev: Vec<usize> = vec![0; nb + 1];
        for i in 1..=a.len() {
            let mut cur: Vec<usize> = Vec::with_capacity(nb + 1);
            cur.push(i);
            let mut row_min = i;
            for j in 1..=nb {
                let cost = if a[i - 1] != b[j - 1] { 1 } else { 0 };
                let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    v = v.min(pprev[j - 2] + 1);
                }
                cur.push(v);
                if v < row_min {
                    row_min = v;
                }
            }
            if row_min > 1 {
                return false;
            }
            pprev = prev;
            prev = cur;
        }
        return prev[nb] <= 1;
    }
    let mut prev = [0usize; 33];
    let mut pprev = [0usize; 33];
    let mut cur = [0usize; 33];
    for j in 0..=nb {
        prev[j] = j;
    }
    for i in 1..=a.len() {
        cur[0] = i;
        let mut row_min = i;
        for j in 1..=nb {
            let cost = if a[i - 1] != b[j - 1] { 1 } else { 0 };
            let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(pprev[j - 2] + 1);
            }
            cur[j] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if row_min > 1 {
            return false;
        }
        std::mem::swap(&mut pprev, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[nb] <= 1
}

/// Batched one-slip check for routing: for each query string (noun or
/// strong keyword, codepoint-concatenated with per-string lengths),
/// whether ANY text token is within Damerau distance 1 of it - the
/// _one_slip test route() runs per tool per turn (73% of route time at
/// 396 tools, profiled 11/12/26). Adjacent transposition is distance 1
/// under Damerau, so this also covers _swap_within.
#[no_mangle]
pub extern "C" fn rb_slip_batch(
    text_data: *const u32,
    text_lens: *const u32,
    n_text: usize,
    q_data: *const u32,
    q_lens: *const u32,
    n_q: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if text_data.is_null() || text_lens.is_null() || q_data.is_null()
        || q_lens.is_null() || out_ptr.is_null() || out_len.is_null()
    {
        return -1;
    }
    let text_data = unsafe { std::slice::from_raw_parts(text_data, text_lens_to_total(text_lens, n_text)) };
    let text_lens = unsafe { std::slice::from_raw_parts(text_lens, n_text) };
    let q_lens = unsafe { std::slice::from_raw_parts(q_lens, n_q) };
    let mut toks: Vec<&[u32]> = Vec::with_capacity(n_text);
    let mut off = 0usize;
    for &l in text_lens {
        toks.push(&text_data[off..off + l as usize]);
        off += l as usize;
    }
    let total_q: usize = q_lens.iter().map(|&l| l as usize).sum();
    let q_data = unsafe { std::slice::from_raw_parts(q_data, total_q) };
    let mut out: Vec<u8> = vec![0u8; n_q];
    let mut qoff = 0usize;
    for (qi, &qlen) in q_lens.iter().enumerate() {
        let q = &q_data[qoff..qoff + qlen as usize];
        qoff += qlen as usize;
        if toks.iter().any(|t| damerau_le1(t, q)) {
            out[qi] = 1;
        }
    }
    let mut boxed = out.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

/// Same matching as rb_slip_batch, but returns the matched queries
/// themselves as UTF-8 bytes joined by NUL (trailing NUL included),
/// so the Python side splits one buffer instead of indexing a
/// per-query hit array in ctypes.
#[no_mangle]
pub extern "C" fn rb_slip_strings(
    text_data: *const u32,
    text_lens: *const u32,
    n_text: usize,
    q_data: *const u32,
    q_lens: *const u32,
    n_q: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if text_data.is_null() || text_lens.is_null() || q_data.is_null()
        || q_lens.is_null() || out_ptr.is_null() || out_len.is_null()
    {
        return -1;
    }
    let text_data = unsafe { std::slice::from_raw_parts(text_data, text_lens_to_total(text_lens, n_text)) };
    let text_lens = unsafe { std::slice::from_raw_parts(text_lens, n_text) };
    let q_lens = unsafe { std::slice::from_raw_parts(q_lens, n_q) };
    let mut toks: Vec<&[u32]> = Vec::with_capacity(n_text);
    let mut off = 0usize;
    for &l in text_lens {
        toks.push(&text_data[off..off + l as usize]);
        off += l as usize;
    }
    let total_q: usize = q_lens.iter().map(|&l| l as usize).sum();
    let q_data = unsafe { std::slice::from_raw_parts(q_data, total_q) };
    let mut out: Vec<u8> = Vec::new();
    let mut qoff = 0usize;
    let mut buf = [0u8; 4];
    for &qlen in q_lens.iter() {
        let q = &q_data[qoff..qoff + qlen as usize];
        qoff += qlen as usize;
        if toks.iter().any(|t| damerau_le1(t, q)) {
            for &cp in q {
                let c = char::from_u32(cp).unwrap_or('\u{FFFD}');
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
            out.push(0);
        }
    }
    let mut boxed = out.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

fn text_lens_to_total(lens: *const u32, n: usize) -> usize {
    if lens.is_null() || n == 0 {
        return 0;
    }
    let s = unsafe { std::slice::from_raw_parts(lens, n) };
    s.iter().map(|&l| l as usize).sum()
}

/// Full exact-stage route scoring: sum matched plain-keyword weights
/// per tool in Rust, returning one f32 score per tool. Same n-gram
/// matching as rb_route_match (rolling hash + exact verify); the
/// caller keeps the matched set for strong-exact bookkeeping.
#[no_mangle]
pub extern "C" fn rb_route_score(
    text: *const u32,
    text_len: usize,
    kw_data: *const u32,
    kw_data_len: usize,
    kw_lens: *const u32,
    n_kw: usize,
    kw_weights: *const f32,
    kw_tool: *const u32,
    n_tools: usize,
    out_ptr: *mut *mut f32,
    out_len: *mut usize,
) -> i32 {
    if text.is_null() || kw_data.is_null() || kw_lens.is_null()
        || kw_weights.is_null() || kw_tool.is_null()
        || out_ptr.is_null() || out_len.is_null()
    {
        return -1;
    }
    let text = unsafe { std::slice::from_raw_parts(text, text_len) };
    let kw_data = unsafe { std::slice::from_raw_parts(kw_data, kw_data_len) };
    let kw_lens = unsafe { std::slice::from_raw_parts(kw_lens, n_kw) };
    let kw_weights = unsafe { std::slice::from_raw_parts(kw_weights, n_kw) };
    let kw_tool = unsafe { std::slice::from_raw_parts(kw_tool, n_kw) };
    let max_n = kw_lens.iter().copied().max().unwrap_or(0) as usize;
    use std::collections::HashSet;
    let gram_hash = |w: &[u32]| -> u64 {
        let n = w.len();
        let mut h: u64 = 0;
        for (j, &id) in w.iter().enumerate() {
            h = h.wrapping_add((id as u64).wrapping_add(1)
                .wrapping_mul(0x9E3779B97F4A7C15)
                .rotate_left(((n - 1 - j) * 8) as u32));
        }
        h
    };
    let mut grams: HashSet<u64> = HashSet::new();
    if max_n > 0 && text_len >= 1 {
        for n in 1..=max_n.min(text_len) {
            for w in text.windows(n) {
                grams.insert(gram_hash(w));
            }
        }
    }
    let mut scores: Vec<f32> = vec![0.0f32; n_tools];
    let mut off = 0usize;
    for ki in 0..n_kw {
        let klen = kw_lens[ki] as usize;
        if klen == 0 || off + klen > kw_data.len() {
            continue;
        }
        let kw = &kw_data[off..off + klen];
        off += klen;
        if klen > text_len || !grams.contains(&gram_hash(kw)) {
            continue;
        }
        if text.windows(klen).any(|w| w == kw) {
            let t = kw_tool[ki] as usize;
            if t < n_tools {
                scores[t] += kw_weights[ki];
            }
        }
    }
    let mut boxed = scores.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe {
        *out_ptr = ptr;
        *out_len = n;
    }
    0
}

#[no_mangle]
pub extern "C" fn rb_free_f32(ptr: *mut f32, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

/// Whole-route evidence core: per-tool plain exact score, slipped
/// strong score, named-exact flag, slipped-noun named flag, longest
/// slipped noun length, and first slipped distinctive keyword length
/// - every per-tool quantity route()'s loop derives from the matched
/// set + slip set, computed in one pass. Punctuated keywords, regex
/// noun paths and stored-title lookup stay with the caller.
/// All outputs have length n_tools.
#[no_mangle]
pub extern "C" fn rb_route_core(
    text_ids: *const u32,
    text_len: usize,
    t_cp: *const u32,
    t_cp_len: usize,
    t_lens: *const u32,
    n_tok: usize,
    sd: *const u32,
    sd_len: usize,
    sl: *const u32,
    sw: *const f32,
    st: *const u32,
    n_exact: usize,
    s_cp: *const u32,
    s_cp_len: usize,
    s_lens: *const u32,
    s_tok: *const u32,
    s_tok_lens: *const u32,
    s_tool: *const u32,
    s_wlen: *const u32,
    s_verb: *const u8,
    n_s: usize,
    n_tokd: *const u32,
    n_tokd_len: usize,
    n_tok_lens: *const u32,
    n_cp: *const u32,
    n_cp_len: usize,
    n_tool: *const u32,
    n_wlen: *const u32,
    n_slipok: *const u8,
    n_n: usize,
    d_cp: *const u32,
    d_cp_len: usize,
    d_lens: *const u32,
    d_tool: *const u32,
    d_wlen: *const u32,
    n_d: usize,
    n_tools: usize,
    out_exact: *mut *mut f32,
    out_fuzzy: *mut *mut f32,
    out_named: *mut *mut u8,
    out_namedslip: *mut *mut u8,
    out_bestnoun: *mut *mut u32,
    out_distinct: *mut *mut u32,
    out_len: *mut usize,
    out_cand_idx: *mut *mut u32,
    out_cand_score: *mut *mut f32,
    out_cand_len: *mut usize,
    eh: *const u64,
    ei: *const u32,
    n_eh: usize,
) -> i32 {
    if text_ids.is_null() || t_cp.is_null() || t_lens.is_null() || sd.is_null()
        || sl.is_null() || sw.is_null() || st.is_null() || s_cp.is_null()
        || s_lens.is_null() || s_tok.is_null() || s_tok_lens.is_null()
        || s_tool.is_null() || s_wlen.is_null() || s_verb.is_null()
        || n_tokd.is_null() || n_tok_lens.is_null() || n_cp.is_null()
        || n_tool.is_null() || n_wlen.is_null() || n_slipok.is_null()
        || d_cp.is_null() || d_lens.is_null() || d_tool.is_null()
        || d_wlen.is_null() || out_exact.is_null() || out_fuzzy.is_null()
        || out_named.is_null() || out_namedslip.is_null()
        || out_bestnoun.is_null() || out_distinct.is_null() || out_len.is_null()
        || out_cand_idx.is_null() || out_cand_score.is_null()
        || out_cand_len.is_null() || eh.is_null() || ei.is_null()
    {
        return -1;
    }
    let text = unsafe { std::slice::from_raw_parts(text_ids, text_len) };
    let t_lens = unsafe { std::slice::from_raw_parts(t_lens, n_tok) };
    let t_cp = unsafe { std::slice::from_raw_parts(t_cp, t_cp_len) };
    let sl = unsafe { std::slice::from_raw_parts(sl, n_exact) };
    let sw = unsafe { std::slice::from_raw_parts(sw, n_exact) };
    let st = unsafe { std::slice::from_raw_parts(st, n_exact) };
    let sd_all = unsafe { std::slice::from_raw_parts(sd, sd_len) };
    let eh = unsafe { std::slice::from_raw_parts(eh, n_eh) };
    let ei = unsafe { std::slice::from_raw_parts(ei, n_eh) };
    let s_lens = unsafe { std::slice::from_raw_parts(s_lens, n_s) };
    let s_tok_lens = unsafe { std::slice::from_raw_parts(s_tok_lens, n_s) };
    let s_tool = unsafe { std::slice::from_raw_parts(s_tool, n_s) };
    let s_wlen = unsafe { std::slice::from_raw_parts(s_wlen, n_s) };
    let s_verb = unsafe { std::slice::from_raw_parts(s_verb, n_s) };
    let s_cp_all = unsafe { std::slice::from_raw_parts(s_cp, s_cp_len) };
    let s_tok_all = unsafe { std::slice::from_raw_parts(s_tok, s_tok_lens.iter().map(|&l| l as usize).sum()) };
    let n_tok_lens = unsafe { std::slice::from_raw_parts(n_tok_lens, n_n) };
    let n_tool = unsafe { std::slice::from_raw_parts(n_tool, n_n) };
    let n_wlen = unsafe { std::slice::from_raw_parts(n_wlen, n_n) };
    let n_slipok = unsafe { std::slice::from_raw_parts(n_slipok, n_n) };
    let n_cp_all = unsafe { std::slice::from_raw_parts(n_cp, n_cp_len) };
    let n_tok_all = unsafe { std::slice::from_raw_parts(n_tokd, n_tokd_len) };
    let d_lens = unsafe { std::slice::from_raw_parts(d_lens, n_d) };
    let d_tool = unsafe { std::slice::from_raw_parts(d_tool, n_d) };
    let d_wlen = unsafe { std::slice::from_raw_parts(d_wlen, n_d) };
    let d_cp_all = unsafe { std::slice::from_raw_parts(d_cp, d_cp_len) };
    let gram_hash = |w: &[u32]| -> u64 {
        let n = w.len();
        let mut h: u64 = 0;
        for (j, &id) in w.iter().enumerate() {
            h = h.wrapping_add((id as u64).wrapping_add(1)
                .wrapping_mul(0x9E3779B97F4A7C15)
                .rotate_left(((n - 1 - j) * 8) as u32));
        }
        h
    };
    let max_n = sl.iter().copied().max().unwrap_or(0)
        .max(s_tok_lens.iter().copied().max().unwrap_or(0))
        .max(n_tok_lens.iter().copied().max().unwrap_or(0)) as usize;
    let mut grams: Vec<u64> = Vec::new();
    if max_n > 0 && text_len >= 1 {
        for n in 1..=max_n.min(text_len) {
            for w in text.windows(n) {
                grams.push(gram_hash(w));
            }
        }
    }
    grams.sort_unstable();
    grams.dedup();
    let occurs = |seq: &[u32]| -> bool {
        !seq.is_empty() && seq.len() <= text_len
            && grams.binary_search(&gram_hash(seq)).is_ok()
            && text.windows(seq.len()).any(|w| w == seq)
    };
    let mut exact_sc: Vec<f32> = vec![0.0; n_tools];
    let mut ecand: Vec<u32> = Vec::new();
    for g in &grams {
        let mut i = eh.partition_point(|&h| h < *g);
        while i < n_eh && eh[i] == *g {
            ecand.push(ei[i]);
            i += 1;
        }
    }
    ecand.sort_unstable();
    ecand.dedup();
    let mut eoff: Vec<usize> = Vec::with_capacity(n_exact + 1);
    let mut eoff0 = 0usize;
    eoff.push(0);
    for &l in sl {
        eoff0 += l as usize;
        eoff.push(eoff0);
    }
    for &e in &ecand {
        let e = e as usize;
        if e >= n_exact {
            continue;
        }
        let seq = &sd_all[eoff[e]..eoff[e + 1]];
        if occurs(seq) {
            exact_sc[st[e] as usize] += sw[e];
        }
    }
    let mut toks: Vec<&[u32]> = Vec::with_capacity(n_tok);
    let mut toff = 0usize;
    for &l in t_lens {
        toks.push(&t_cp[toff..toff + l as usize]);
        toff += l as usize;
    }
    let mut by_len: Vec<Vec<&[u32]>> = vec![Vec::new(); 65];
    for t in &toks {
        by_len[t.len().min(64)].push(t);
    }
    // Delete-variant hash index over text tokens (SymSpell-style):
    // damerau<=1(q, tok) iff deletes(q)+{q} meets deletes(tok)+{tok},
    // so one hash probe per delete-variant replaces a DP per pair.
    // Hash hits are always verified with the exact DP below.
    let mut dt: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut vbuf = [0u32; 64];
    for t in &toks {
        dt.insert(gram_hash(t));
        if t.len() <= 64 {
            for i in 0..t.len() {
                let (a, b) = t.split_at(i);
                vbuf[..a.len()].copy_from_slice(a);
                vbuf[a.len()..a.len() + b.len() - 1].copy_from_slice(&b[1..]);
                dt.insert(gram_hash(&vbuf[..t.len() - 1]));
            }
        }
    }
    let bucketed = |q: &[u32], min_len: usize| -> bool {
        let l = q.len();
        let lo = l.saturating_sub(1);
        let hi = (l + 1).min(64);
        (lo..=hi).any(|b| by_len[b].iter().any(|t| t.len() >= min_len && damerau_le1(t, q)))
    };
    let mut hit = |q: &[u32], min_len: usize| -> bool {
        if q.len() > 64 {
            return bucketed(q, min_len);
        }
        if dt.contains(&gram_hash(q)) {
            return bucketed(q, min_len);
        }
        for i in 0..q.len() {
            let (a, b) = q.split_at(i);
            vbuf[..a.len()].copy_from_slice(a);
            vbuf[a.len()..a.len() + b.len() - 1].copy_from_slice(&b[1..]);
            if dt.contains(&gram_hash(&vbuf[..q.len() - 1])) {
                return bucketed(q, min_len);
            }
        }
        false
    };
    let mut slipped = |q: &[u32]| hit(q, 0);
    let mut fuzzy: Vec<f32> = vec![0.0; n_tools];
    let mut soff = 0usize;
    let mut stoff = 0usize;
    for i in 0..n_s {
        let slen = s_lens[i] as usize;
        let tlen = s_tok_lens[i] as usize;
        let cp = &s_cp_all[soff..soff + slen];
        let tk = &s_tok_all[stoff..stoff + tlen];
        soff += slen;
        stoff += tlen;
        if occurs(tk) {
            continue;
        }
        if slipped(cp) {
            let wgt = if s_verb[i] != 0 { 2.0 } else { 1.0 };
            fuzzy[s_tool[i] as usize] += wgt * s_wlen[i] as f32;
        }
    }
    let mut named: Vec<u8> = vec![0u8; n_tools];
    let mut namedslip: Vec<u8> = vec![0u8; n_tools];
    let mut bestnoun: Vec<u32> = vec![0u32; n_tools];
    let mut noff = 0usize;
    let mut ncoff = 0usize;
    for i in 0..n_n {
        let tlen = n_tok_lens[i] as usize;
        let clen = n_wlen[i] as usize;
        let tk = &n_tok_all[noff..noff + tlen];
        let cp = &n_cp_all[ncoff..ncoff + clen];
        noff += tlen;
        ncoff += clen;
        let tool = n_tool[i] as usize;
        let ex = occurs(tk);
        if ex {
            named[tool] = 1;
        }
        if n_slipok[i] != 0 && slipped(cp) {
            namedslip[tool] = 1;
            if !ex && n_wlen[i] > bestnoun[tool] {
                bestnoun[tool] = n_wlen[i];
            }
        }
    }
    let mut distinct: Vec<u32> = vec![0u32; n_tools];
    let mut doff = 0usize;
    for i in 0..n_d {
        let clen = d_lens[i] as usize;
        let cp = &d_cp_all[doff..doff + clen];
        doff += clen;
        let tool = d_tool[i] as usize;
        if distinct[tool] == 0 && hit(cp, 5)
        {
            distinct[tool] = d_wlen[i];
        }
    }
    macro_rules! leak {
        ($v:expr, $p:expr) => {{
            let mut boxed = $v.into_boxed_slice();
            let ptr = boxed.as_mut_ptr();
            let n = boxed.len();
            std::mem::forget(boxed);
            unsafe { *$p = ptr; }
            n
        }};
    }
    let mut cand_idx: Vec<u32> = Vec::new();
    let mut cand_score: Vec<f32> = Vec::new();
    for i in 0..n_tools {
        let mut sc = exact_sc[i] + fuzzy[i];
        if sc == 0.0 && distinct[i] > 0 {
            sc += distinct[i] as f32;
        }
        if sc > 0.0 || named[i] != 0 || bestnoun[i] >= 7 {
            sc += bestnoun[i] as f32;
        }
        if sc > 0.0 {
            cand_idx.push(i as u32);
            cand_score.push(sc);
        }
    }
    leak!(exact_sc, out_exact);
    leak!(fuzzy, out_fuzzy);
    leak!(named, out_named);
    leak!(namedslip, out_namedslip);
    leak!(bestnoun, out_bestnoun);
    let n = leak!(distinct, out_distinct);
    unsafe { *out_len = n; }
    leak!(cand_idx, out_cand_idx);
    let cn = leak!(cand_score, out_cand_score);
    unsafe { *out_cand_len = cn; }
    0
}

// ---- hierarchical compose core ----

fn cp_ws(cp: u32) -> bool {
    char::from_u32(cp).map_or(false, |c| c.is_whitespace())
}

fn sentence_ranges(s: &[u32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < s.len() && cp_ws(s[start]) {
        start += 1;
    }
    if start >= s.len() {
        return out;
    }
    let mut i = start;
    while i < s.len() {
        let c = s[i];
        if (c == 46 || c == 33 || c == 63) && (i + 1 == s.len() || cp_ws(s[i + 1])) {
            out.push((start, i + 1));
            i += 1;
            while i < s.len() && cp_ws(s[i]) {
                i += 1;
            }
            start = i;
            continue;
        }
        i += 1;
    }
    if start < s.len() {
        out.push((start, s.len()));
    }
    out
}

fn first_sentence(s: &[u32]) -> &[u32] {
    match sentence_ranges(s).first() {
        Some(&(a, b)) => &s[a..b],
        None => s,
    }
}

fn last_sentence(s: &[u32]) -> &[u32] {
    match sentence_ranges(s).last() {
        Some(&(a, b)) => &s[a..b],
        None => s,
    }
}

fn split_cp<'a>(buf: &'a [u32], lens: &[u32]) -> Vec<&'a [u32]> {
    let mut out = Vec::with_capacity(lens.len());
    let mut off = 0usize;
    for &l in lens {
        let l = l as usize;
        out.push(&buf[off..off + l]);
        off += l;
    }
    out
}

fn topic_groups(n_paras: usize, starts: &[u8]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_paras {
        if starts.get(i).copied().unwrap_or(0) != 0 || groups.is_empty() {
            groups.push(Vec::new());
        }
        groups.last_mut().unwrap().push(i);
    }
    groups
}

fn facts(s: &[u32]) -> std::collections::HashSet<Vec<u32>> {
    let mut out = std::collections::HashSet::new();
    let mut i = 0usize;
    while i < s.len() {
        let cp = s[i];
        let ch = char::from_u32(cp);
        if ch.map_or(false, |c| c.to_digit(10).is_some()) {
            let st = i;
            while i < s.len()
                && char::from_u32(s[i]).map_or(false, |c| c.to_digit(10).is_some())
            {
                i += 1;
            }
            if i < s.len()
                && (s[i] == 46 || s[i] == 44)
                && i + 1 < s.len()
                && char::from_u32(s[i + 1]).map_or(false, |c| c.to_digit(10).is_some())
            {
                i += 1;
                while i < s.len()
                    && char::from_u32(s[i]).map_or(false, |c| c.to_digit(10).is_some())
                {
                    i += 1;
                }
            }
            out.insert(s[st..i].to_vec());
            continue;
        }
        if (65..=90).contains(&cp) {
            let mut j = i + 1;
            while j < s.len() && (97..=122).contains(&s[j]) {
                j += 1;
            }
            if j - i >= 3 {
                out.insert(s[i..j].to_vec());
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn normalize_ws(s: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut pending_space = false;
    for &cp in s {
        if cp_ws(cp) {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(32);
                pending_space = false;
            }
            out.push(cp);
        }
    }
    out
}

fn intro_b(title: &[u32], intro: &[u32]) -> Vec<u32> {
    let mut b: Vec<u32> = Vec::new();
    if !title.is_empty() {
        b.extend_from_slice(title);
        b.extend_from_slice(&[46, 32]);
    }
    b.extend_from_slice(intro);
    b
}

fn leak_cp(v: Vec<u32>, out_ptr: *mut *mut u32) -> usize {
    let mut boxed = v.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let n = boxed.len();
    std::mem::forget(boxed);
    unsafe { *out_ptr = ptr; }
    n
}

/// Compose plan: per topic [intro, conclusion] string pairs (2*nt),
/// then one merge prompt per topic boundary. Strings returned as one
/// codepoint buffer + offsets (n_out + 1 entries).
#[no_mangle]
pub extern "C" fn rb_compose_plan(
    titles_cp: *const u32,
    titles_cp_len: usize,
    title_lens: *const u32,
    n_titles: usize,
    paras_cp: *const u32,
    paras_cp_len: usize,
    para_lens: *const u32,
    n_paras: usize,
    starts: *const u8,
    out_buf: *mut *mut u32,
    out_offs: *mut *mut u32,
    out_len: *mut usize,
) -> i32 {
    if titles_cp.is_null() || title_lens.is_null() || paras_cp.is_null()
        || para_lens.is_null() || starts.is_null() || out_buf.is_null()
        || out_offs.is_null() || out_len.is_null()
    {
        return -1;
    }
    let titles = split_cp(
        unsafe { std::slice::from_raw_parts(titles_cp, titles_cp_len) },
        unsafe { std::slice::from_raw_parts(title_lens, n_titles) },
    );
    let paras = split_cp(
        unsafe { std::slice::from_raw_parts(paras_cp, paras_cp_len) },
        unsafe { std::slice::from_raw_parts(para_lens, n_paras) },
    );
    let starts = unsafe { std::slice::from_raw_parts(starts, n_paras) };
    let groups = topic_groups(n_paras, starts);
    let nt = groups.len().min(titles.len());
    let mut strings: Vec<Vec<u32>> = Vec::new();
    for g in groups.iter().take(nt) {
        strings.push(first_sentence(paras[g[0]]).to_vec());
    }
    for g in groups.iter().take(nt) {
        strings.push(last_sentence(paras[*g.last().unwrap()]).to_vec());
    }
    let prompt_head: Vec<u32> = "Write one short transition paragraph \
        connecting these two passages. Use only facts stated in \
        them.\n\nPassage A: "
        .chars().map(|c| c as u32).collect();
    let prompt_mid: Vec<u32> = "\nPassage B: ".chars().map(|c| c as u32).collect();
    let prompt_tail: Vec<u32> = "\nTransition:".chars().map(|c| c as u32).collect();
    for gi in 1..nt {
        let mut p = prompt_head.clone();
        p.extend_from_slice(&strings[nt + gi - 1]);
        p.extend_from_slice(&prompt_mid);
        p.extend_from_slice(&intro_b(titles[gi], &strings[gi]));
        p.extend_from_slice(&prompt_tail);
        strings.push(p);
    }
    let mut buf: Vec<u32> = Vec::new();
    let mut offs: Vec<u32> = vec![0];
    for s in &strings {
        buf.extend_from_slice(s);
        offs.push(buf.len() as u32);
    }
    leak_cp(buf, out_buf);
    let n = leak_cp(offs.clone(), out_offs);
    let _ = n;
    unsafe { *out_len = strings.len(); }
    0
}

/// Compose assemble: titles, extractive paragraph parts (last leaf's
/// final sentence lifted as the topic conclusion), and grounded
/// merge paragraphs between topics. Output: one codepoint buffer.
#[no_mangle]
pub extern "C" fn rb_compose_assemble(
    titles_cp: *const u32,
    titles_cp_len: usize,
    title_lens: *const u32,
    n_titles: usize,
    paras_cp: *const u32,
    paras_cp_len: usize,
    para_lens: *const u32,
    n_paras: usize,
    starts: *const u8,
    merges_cp: *const u32,
    merges_cp_len: usize,
    merge_lens: *const u32,
    n_merges: usize,
    out_buf: *mut *mut u32,
    out_len: *mut usize,
) -> i32 {
    if titles_cp.is_null() || title_lens.is_null() || paras_cp.is_null()
        || para_lens.is_null() || starts.is_null() || merges_cp.is_null()
        || merge_lens.is_null() || out_buf.is_null() || out_len.is_null()
    {
        return -1;
    }
    let titles = split_cp(
        unsafe { std::slice::from_raw_parts(titles_cp, titles_cp_len) },
        unsafe { std::slice::from_raw_parts(title_lens, n_titles) },
    );
    let paras = split_cp(
        unsafe { std::slice::from_raw_parts(paras_cp, paras_cp_len) },
        unsafe { std::slice::from_raw_parts(para_lens, n_paras) },
    );
    let starts = unsafe { std::slice::from_raw_parts(starts, n_paras) };
    let merges = split_cp(
        unsafe { std::slice::from_raw_parts(merges_cp, merges_cp_len) },
        unsafe { std::slice::from_raw_parts(merge_lens, n_merges) },
    );
    let groups = topic_groups(n_paras, starts);
    let nt = groups.len().min(titles.len());
    let mut parts: Vec<Vec<u32>> = Vec::new();
    let mut prev_conclusion: Vec<u32> = Vec::new();
    for gi in 0..nt {
        let g = &groups[gi];
        let concl: Vec<u32> = last_sentence(paras[*g.last().unwrap()]).to_vec();
        if gi > 0 {
            if let Some(m) = merges.get(gi - 1) {
                let norm = normalize_ws(m);
                if !norm.is_empty() {
                    let b = intro_b(titles[gi], first_sentence(paras[g[0]]));
                    let mut allowed = facts(&prev_conclusion);
                    allowed.extend(facts(&b));
                    if facts(&norm).is_subset(&allowed) {
                        parts.push(norm);
                    }
                }
            }
        }
        if !titles[gi].is_empty() {
            parts.push(titles[gi].to_vec());
        }
        for (k, &pi) in g.iter().enumerate() {
            let text = paras[pi];
            if k + 1 == g.len() {
                let sents = sentence_ranges(text);
                if sents.len() > 1 {
                    let keep_end = sents[sents.len() - 2].1;
                    let keep = &text[..keep_end];
                    let mut e = keep.len();
                    while e > 0 && cp_ws(keep[e - 1]) {
                        e -= 1;
                    }
                    if e > 0 {
                        parts.push(keep[..e].to_vec());
                    }
                    parts.push(concl.clone());
                    continue;
                }
            }
            parts.push(text.to_vec());
        }
        prev_conclusion = concl;
    }
    let mut out: Vec<u32> = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(&[10, 10]);
        }
        out.extend_from_slice(p);
    }
    let n = leak_cp(out, out_buf);
    unsafe { *out_len = n; }
    0
}

mod bind;

#[no_mangle]
pub extern "C" fn rb_free_u32(ptr: *mut u32, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

// --- MCP catalogue scoring (tool_system/mcp_client.py Phase 1) ---
// Port of _Catalogue.search's scoring loop: tokens arrive pre-stemmed
// from the Python catalogue cache; IDF, field weights and trigram
// fuzzy matching are computed here. Ranking policy (evidence floor,
// adaptive depth, tie abstention) stays in Python.

fn cat_dice(a: &[u8], b: &[u8]) -> f32 {
    if a == b {
        return 1.0;
    }
    if a.len() < 3 || b.len() < 3 {
        return 0.0;
    }
    let ta: Vec<&[u8]> = a.windows(3).collect();
    let tb: Vec<&[u8]> = b.windows(3).collect();
    let mut inter = 0usize;
    for x in &ta {
        if tb.contains(x) {
            inter += 1;
        }
    }
    2.0 * inter as f32 / (ta.len() + tb.len()) as f32
}

/// Score every catalogue entry against the query tokens.
/// fields: token ids concatenated per entry as name, desc, params,
/// examples; field_off[k] is the start of field k (4 per entry, field
/// order name/desc/params/examples), field_off[4*n] is the total.
/// query_ids[i] is the vocab id of query token i or -1 when absent;
/// query strings ride in query_blob for fuzzy matching.
/// Outputs per entry: score, matched-token hits, fuzzy-name flag.
#[no_mangle]
pub extern "C" fn rb_catalogue_score(
    vocab_blob: *const u8,
    vocab_blob_len: usize,
    vocab_off: *const u32,
    n_vocab: usize,
    fields: *const u32,
    fields_len: usize,
    field_off: *const u32,
    n_entries: usize,
    query_ids: *const i32,
    query_blob: *const u8,
    query_blob_len: usize,
    query_off: *const u32,
    n_query: usize,
    out_scores: *mut f32,
    out_hits: *mut u32,
    out_fuzzy_name: *mut u8,
) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rb_catalogue_inner(
            vocab_blob, vocab_blob_len, vocab_off, n_vocab, fields, fields_len,
            field_off, n_entries, query_ids, query_blob, query_blob_len,
            query_off, n_query, out_scores, out_hits, out_fuzzy_name,
        )
    })) {
        Ok(rc) => rc,
        Err(_) => -5,
    }
}

fn rb_catalogue_inner(
    vocab_blob: *const u8,
    vocab_blob_len: usize,
    vocab_off: *const u32,
    n_vocab: usize,
    fields: *const u32,
    fields_len: usize,
    field_off: *const u32,
    n_entries: usize,
    query_ids: *const i32,
    query_blob: *const u8,
    query_blob_len: usize,
    query_off: *const u32,
    n_query: usize,
    out_scores: *mut f32,
    out_hits: *mut u32,
    out_fuzzy_name: *mut u8,
) -> i32 {
    if n_entries > 8192
        || n_vocab > 1_000_000
        || fields_len > 4_000_000
        || n_query > 1024
        || vocab_blob_len > 16_777_216
        || query_blob_len > 1_048_576
    {
        return -4;
    }
    if vocab_blob.is_null()
        || vocab_off.is_null()
        || fields.is_null()
        || field_off.is_null()
        || query_ids.is_null()
        || query_blob.is_null()
        || query_off.is_null()
        || out_scores.is_null()
        || out_hits.is_null()
        || out_fuzzy_name.is_null()
    {
        return -1;
    }
    let vocab: &[u8] =
        unsafe { std::slice::from_raw_parts(vocab_blob, vocab_blob_len) };
    let voff: &[u32] =
        unsafe { std::slice::from_raw_parts(vocab_off, n_vocab + 1) };
    let qblob: &[u8] =
        unsafe { std::slice::from_raw_parts(query_blob, query_blob_len) };
    let qoff: &[u32] =
        unsafe { std::slice::from_raw_parts(query_off, n_query + 1) };
    let foff: &[u32] =
        unsafe { std::slice::from_raw_parts(field_off, 4 * n_entries + 1) };
    let total: usize = *foff.last().unwrap_or(&0) as usize;
    // Offset-table sanity: monotonic, anchored at 0, ending exactly
    // at the blob/field lengths the caller declared.
    let offs_ok = |off: &[u32], blob_len: usize| {
        off.first() == Some(&0)
            && *off.last().unwrap_or(&0) as usize == blob_len
            && off.windows(2).all(|w| w[0] <= w[1])
    };
    if !offs_ok(voff, vocab_blob_len)
        || !offs_ok(qoff, query_blob_len)
        || !offs_ok(foff, fields_len)
    {
        return -4;
    }
    let flds: &[u32] = unsafe { std::slice::from_raw_parts(fields, total) };
    let qids: &[i32] =
        unsafe { std::slice::from_raw_parts(query_ids, n_query) };
    let scores: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(out_scores, n_entries) };
    let hits_out: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(out_hits, n_entries) };
    let fuzzy_out: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out_fuzzy_name, n_entries) };
    let tok = |id: usize| -> &[u8] {
        &vocab[voff[id] as usize..voff[id + 1] as usize]
    };
    let range = |e: usize, f: usize| -> (usize, usize) {
        (foff[e * 4 + f] as usize, foff[e * 4 + f + 1] as usize)
    };
    // Document frequencies over each entry's union of tokens.
    let n = n_entries.max(1) as f32;
    let mut df = vec![0u32; n_vocab];
    let mut seen = vec![0u32; n_vocab];
    for e in 0..n_entries {
        let mark = e as u32 + 1;
        for fidx in 0..4 {
            let (lo, hi) = range(e, fidx);
            for &tid in &flds[lo..hi] {
                let t = tid as usize;
                if t < n_vocab && seen[t] != mark {
                    seen[t] = mark;
                    df[t] += 1;
                }
            }
        }
    }
    let idf: Vec<f32> = df
        .iter()
        .map(|&c| (1.0 + (n - c as f32 + 0.5) / (c as f32 + 0.5)).ln())
        .collect();
    let idf_default = (1.0 + n).ln();
    // Field weights derived from mean field lengths (name anchored).
    let mut weights = [0f32; 4];
    if n_entries > 0 {
        let mut avg = [0f32; 4];
        for fidx in 0..4 {
            let mut s = 0f32;
            for e in 0..n_entries {
                let (lo, hi) = range(e, fidx);
                s += (hi - lo) as f32;
            }
            avg[fidx] = s / n_entries as f32;
        }
        let base = if avg[0] > 0.0 { avg[0] } else { 1.0 };
        for fidx in 0..4 {
            weights[fidx] = if avg[fidx] > 0.0 {
                (base / avg[fidx]).sqrt()
            } else {
                0.0
            };
        }
    }
    for e in 0..n_entries {
        let mut score = 0f32;
        let mut hits = 0u32;
        let mut fuzzy_name = false;
        for qi in 0..n_query {
            let qid = qids[qi];
            let qstr = &qblob[qoff[qi] as usize..qoff[qi + 1] as usize];
            let w = if qid >= 0 {
                idf[qid as usize]
            } else {
                idf_default
            };
            let mut matched = false;
            if qid >= 0 {
                for fidx in 0..4 {
                    let (lo, hi) = range(e, fidx);
                    if flds[lo..hi].contains(&(qid as u32)) {
                        score += weights[fidx] * w;
                        matched = true;
                    }
                }
            }
            if matched {
                hits += 1;
                continue;
            }
            if qstr.len() >= 5 {
                let mut best = 0f32;
                let mut best_field: Option<usize> = None;
                for fidx in 0..4 {
                    let (lo, hi) = range(e, fidx);
                    for &tid in &flds[lo..hi] {
                        let t = tok(tid as usize);
                        if t.len() >= 5 && t[0] == qstr[0] {
                            let d = cat_dice(qstr, t);
                            if d > best {
                                best = d;
                                best_field = Some(fidx);
                            }
                        }
                    }
                }
                if best >= 0.4 {
                    score += 0.5 * best * w * weights[best_field.unwrap()];
                    hits += 1;
                    if best_field == Some(0) {
                        fuzzy_name = true;
                    }
                }
            }
        }
        scores[e] = score;
        hits_out[e] = hits;
        fuzzy_out[e] = if fuzzy_name { 1 } else { 0 };
    }
    0
}

/// Mean-pooled byte-embedding vector for one token: EOT row (256)
/// plus one row per UTF-8 byte, L2-normalized.
fn emb_word_vec(emb: &[f32], rows: usize, dim: usize, token: &[u8], out: &mut [f32]) {
    out.fill(0.0);
    let mut count = 0usize;
    let mut base = 0usize;
    if rows > 256 {
        base = 256 * dim;
        for d in 0..dim {
            out[d] += emb[base + d];
        }
        count += 1;
    }
    for &b in token {
        let id = b as usize;
        if id < rows {
            let base = id * dim;
            for d in 0..dim {
                out[d] += emb[base + d];
            }
            count += 1;
        }
    }
    if count > 0 {
        for v in out.iter_mut() {
            *v /= count as f32;
        }
    }
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in out.iter_mut() {
            *v /= norm;
        }
    }
}

/// Embedding neighbour credit: for each query token, find its
/// nearest catalogue token by cosine over mean-pooled byte
/// embeddings; an entry earns that cosine (when >= 0.75) if it
/// contains the winning token. Relative (top-neighbour) credit is
/// what makes the anisotropic embedding space usable: absolute
/// cosines are high for unrelated pairs, but the argmax token is
/// discriminative (e.g. meeting -> event at 0.805).
#[no_mangle]
pub extern "C" fn rb_embedding_credit(
    emb: *const f32,
    emb_rows: usize,
    emb_dim: usize,
    q_blob: *const u8,
    q_len: usize,
    q_off: *const u32,
    n_q: usize,
    e_blob: *const u8,
    e_len: usize,
    e_off: *const u32,
    n_etok: usize,
    entry_off: *const u32,
    n_entries: usize,
    out_credit: *mut f32,
) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rb_embedding_inner(
            emb, emb_rows, emb_dim, q_blob, q_len, q_off, n_q, e_blob, e_len,
            e_off, n_etok, entry_off, n_entries, out_credit,
        )
    })) {
        Ok(rc) => rc,
        Err(_) => -5,
    }
}

fn rb_embedding_inner(
    emb: *const f32,
    emb_rows: usize,
    emb_dim: usize,
    q_blob: *const u8,
    q_len: usize,
    q_off: *const u32,
    n_q: usize,
    e_blob: *const u8,
    e_len: usize,
    e_off: *const u32,
    n_etok: usize,
    entry_off: *const u32,
    n_entries: usize,
    out_credit: *mut f32,
) -> i32 {
    if emb.is_null() || out_credit.is_null() {
        return -1;
    }
    if emb_rows > 1024
        || emb_dim == 0
        || emb_dim > 512
        || n_q > 1024
        || n_etok > 1_000_000
        || n_entries > 8192
        || q_len > 1_048_576
        || e_len > 16_777_216
    {
        return -4;
    }
    if (!q_blob.is_null() || n_q > 0) && q_blob.is_null() {
        return -1;
    }
    let tab: &[f32] = unsafe {
        std::slice::from_raw_parts(emb, emb_rows.saturating_mul(emb_dim))
    };
    let qb: &[u8] = if q_blob.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(q_blob, q_len) }
    };
    let eb: &[u8] = if e_blob.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(e_blob, e_len) }
    };
    let offs_ok = |off: &[u32], blob_len: usize| {
        off.first() == Some(&0)
            && *off.last().unwrap_or(&0) as usize == blob_len
            && off.windows(2).all(|w| w[0] <= w[1])
    };
    let (qoff, eoff, enoff): (&[u32], &[u32], &[u32]) = unsafe {
        (
            std::slice::from_raw_parts(q_off, n_q + 1),
            std::slice::from_raw_parts(e_off, n_etok + 1),
            std::slice::from_raw_parts(entry_off, n_entries + 1),
        )
    };
    if !offs_ok(qoff, q_len) || !offs_ok(eoff, e_len) || !offs_ok(enoff, n_etok) {
        return -4;
    }
    let out: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(out_credit, n_entries) };
    out.fill(0.0);
    if n_q == 0 || n_etok == 0 || emb_rows <= 256 {
        return 0;
    }
    // Unique entry tokens and their vectors.
    let mut uniq_index: std::collections::HashMap<&[u8], u32> =
        std::collections::HashMap::new();
    let mut uniq_strs: Vec<&[u8]> = Vec::new();
    let mut occ_uids: Vec<u32> = Vec::with_capacity(n_etok);
    for i in 0..n_etok {
        let tok = &eb[eoff[i] as usize..eoff[i + 1] as usize];
        let uid = *uniq_index.entry(tok).or_insert_with(|| {
            let id = uniq_strs.len() as u32;
            uniq_strs.push(tok);
            id
        });
        occ_uids.push(uid);
    }
    let dim = emb_dim;
    let mut vecs = vec![0f32; uniq_strs.len() * dim];
    for (i, tok) in uniq_strs.iter().enumerate() {
        emb_word_vec(tab, emb_rows, dim, tok, &mut vecs[i * dim..(i + 1) * dim]);
    }
    // Global best token per query token.
    let mut qvec = vec![0f32; dim];
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(n_q);
    for qi in 0..n_q {
        let qt = &qb[qoff[qi] as usize..qoff[qi + 1] as usize];
        emb_word_vec(tab, emb_rows, dim, qt, &mut qvec);
        let mut best_cos = -2.0f32;
        let mut best_uid = 0u32;
        for (uid, v) in vecs.chunks_exact(dim).enumerate() {
            let mut dot = 0f32;
            for d in 0..dim {
                dot += qvec[d] * v[d];
            }
            if dot > best_cos {
                best_cos = dot;
                best_uid = uid as u32;
            }
        }
        best.push((best_uid, best_cos));
    }
    for e in 0..n_entries {
        let (lo, hi) = (enoff[e] as usize, enoff[e + 1] as usize);
        let mut credit = 0f32;
        for &(buid, bcos) in &best {
            if bcos >= 0.75 && occ_uids[lo..hi].contains(&buid) && bcos > credit {
                credit = bcos;
            }
        }
        out[e] = credit;
    }
    0
}

#[cfg(test)]
mod cat_tests {
    use super::*;

    fn call(
        vocab: &[&str],
        fields: &[u32],
        field_off: &[u32],
        n_entries: usize,
        qids: &[i32],
        qtoks: &[&str],
    ) -> (Vec<f32>, Vec<u32>, Vec<u8>) {
        let mut blob: Vec<u8> = Vec::new();
        let mut voff: Vec<u32> = vec![0];
        for t in vocab {
            blob.extend_from_slice(t.as_bytes());
            voff.push(blob.len() as u32);
        }
        let mut qblob: Vec<u8> = Vec::new();
        let mut qoff: Vec<u32> = vec![0];
        for t in qtoks {
            qblob.extend_from_slice(t.as_bytes());
            qoff.push(qblob.len() as u32);
        }
        let mut scores = vec![0f32; n_entries];
        let mut hits = vec![0u32; n_entries];
        let mut fuzzy = vec![0u8; n_entries];
        let rc = rb_catalogue_score(
            blob.as_ptr(),
            blob.len(),
            voff.as_ptr(),
            vocab.len(),
            fields.as_ptr(),
            fields.len(),
            field_off.as_ptr(),
            n_entries,
            qids.as_ptr(),
            qblob.as_ptr(),
            qblob.len(),
            qoff.as_ptr(),
            qtoks.len(),
            scores.as_mut_ptr(),
            hits.as_mut_ptr(),
            fuzzy.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        (scores, hits, fuzzy)
    }

    // vocab: weather forecast city stock price symbol
    // e0: name{weather} desc{forecast,city} params{} examples{}
    // e1: name{stock,price} desc{} params{symbol} examples{}
    fn fixture() -> (Vec<&'static str>, Vec<u32>, Vec<u32>) {
        let vocab = vec!["weather", "forecast", "city", "stock", "price", "symbol"];
        let fields = vec![0, 1, 2, 3, 4, 5];
        let off = vec![0, 1, 3, 3, 3, 5, 5, 6, 6];
        (vocab, fields, off)
    }

    #[test]
    fn catalogue_score_exact() {
        let (vocab, fields, off) = fixture();
        let (scores, hits, fuzzy) = call(&vocab, &fields, &off, 2, &[0, 2], &["weather", "city"]);
        // idf = ln(2); weights: name 1, desc sqrt(1.5), params sqrt(3)
        let idf = 2f32.ln();
        let want0 = idf + (1.5f32).sqrt() * idf;
        assert!((scores[0] - want0).abs() < 1e-4, "{} vs {}", scores[0], want0);
        assert_eq!(hits[0], 2);
        assert_eq!(fuzzy[0], 0);
        assert!(scores[1].abs() < 1e-6, "{}", scores[1]);
    }

    #[test]
    fn catalogue_score_fuzzy_name() {
        let (vocab, fields, off) = fixture();
        let (scores, hits, fuzzy) = call(&vocab, &fields, &off, 2, &[-1], &["wether"]);
        // dice(wether, weather) = 4/9; idf_default = ln(3); name weight 1
        let want0 = 0.5 * (4.0 / 9.0) * 3f32.ln();
        assert!((scores[0] - want0).abs() < 1e-4, "{} vs {}", scores[0], want0);
        assert_eq!(hits[0], 1);
        assert_eq!(fuzzy[0], 1);
        assert!(scores[1].abs() < 1e-6, "{}", scores[1]);
    }

    #[test]
    fn catalogue_caps_reject_oversize_entry_count() {
        // Caps are checked before any buffer is read.
        let blob = [0u8; 4];
        let off = [0u32; 2];
        let fields = [0u32; 1];
        let foff = [0u32; 2];
        let qids = [0i32; 1];
        let qblob = [0u8; 1];
        let qoff = [0u32; 2];
        let mut scores = [0f32; 1];
        let mut hits = [0u32; 1];
        let mut fuzzy = [0u8; 1];
        let rc = rb_catalogue_score(
            blob.as_ptr(), blob.len(), off.as_ptr(), 1,
            fields.as_ptr(), fields.len(), foff.as_ptr(), 8193,
            qids.as_ptr(), qblob.as_ptr(), qblob.len(), qoff.as_ptr(), 1,
            scores.as_mut_ptr(), hits.as_mut_ptr(), fuzzy.as_mut_ptr(),
        );
        assert_eq!(rc, -4);
    }

    #[test]
    fn catalogue_rejects_corrupt_offsets() {
        let blob = b"weather";
        let off = [0u32, 7, 3]; // non-monotonic
        let fields = [0u32; 1];
        let foff = [0u32, 1, 1, 1, 1];
        let qids = [0i32; 1];
        let qblob = b"weather";
        let qoff = [0u32, 7];
        let mut scores = [0f32; 1];
        let mut hits = [0u32; 1];
        let mut fuzzy = [0u8; 1];
        let rc = rb_catalogue_score(
            blob.as_ptr(), blob.len(), off.as_ptr(), 2,
            fields.as_ptr(), fields.len(), foff.as_ptr(), 1,
            qids.as_ptr(), qblob.as_ptr(), qblob.len(), qoff.as_ptr(), 1,
            scores.as_mut_ptr(), hits.as_mut_ptr(), fuzzy.as_mut_ptr(),
        );
        assert_eq!(rc, -4);
    }

    #[test]
    fn embedding_credit_top_neighbour_only() {
        // dim=2 table: rows for 'x'(120)=[1,0], 'y'(121)=45deg, 'z'(122)=[0,1]
        let dim = 2usize;
        let rows = 260usize;
        let mut emb = vec![0f32; rows * dim];
        emb[120 * dim] = 1.0;
        emb[121 * dim] = 0.7071;
        emb[121 * dim + 1] = 0.7071;
        emb[122 * dim + 1] = 1.0;
        let qblob = b"x";
        let qoff = [0u32, 1];
        let eblob = b"xyz";
        let eoff = [0u32, 1, 2, 3];
        let entry_off = [0u32, 1, 2, 3];
        let mut out = [0f32; 3];
        let rc = rb_embedding_credit(
            emb.as_ptr(), rows, dim,
            qblob.as_ptr(), qblob.len(), qoff.as_ptr(), 1,
            eblob.as_ptr(), eblob.len(), eoff.as_ptr(), 3,
            entry_off.as_ptr(), 3,
            out.as_mut_ptr(),
        );
        assert_eq!(rc, 0);
        assert!((out[0] - 1.0).abs() < 1e-4, "{}", out[0]);
        assert_eq!(out[1], 0.0); // y is 0.707 < 0.75 and not the argmax
        assert_eq!(out[2], 0.0);
    }
}
