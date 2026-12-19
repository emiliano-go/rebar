use super::*;

/// Compose assemble: titles, extractive paragraph parts (last leaf's
/// final sentence lifted as the topic conclusion), and grounded
/// merge paragraphs between topics. Output: one codepoint buffer.
#[no_mangle]
pub unsafe extern "C" fn rb_compose_assemble(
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


#[no_mangle]
pub unsafe extern "C" fn rb_free_u32(ptr: *mut u32, len: usize) {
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

pub(crate) fn cat_dice(a: &[u8], b: &[u8]) -> f32 {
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
pub unsafe extern "C" fn rb_catalogue_score(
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

pub(crate) fn rb_catalogue_inner(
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

