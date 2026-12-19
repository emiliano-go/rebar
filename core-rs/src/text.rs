use super::*;

pub(crate) fn text_lens_to_total(lens: *const u32, n: usize) -> usize {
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
pub unsafe extern "C" fn rb_route_score(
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
pub unsafe extern "C" fn rb_free_f32(ptr: *mut f32, len: usize) {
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
pub unsafe extern "C" fn rb_route_core(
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
        // Mirror the Python loop's gate: slipped-strong evidence only
        // counts where the tool is otherwise named (exact keyword
        // evidence or a slipped/exact specific noun). Ungated fuzzy
        // routed nonsense ("does" -> meds via dose, "stok" alone ->
        // inventory) that the Python loop correctly refuses.
        let named_any = named[i] != 0 || namedslip[i] != 0;
        let mut sc = exact_sc[i];
        if exact_sc[i] > 0.0 || named_any {
            sc += fuzzy[i];
        }
        if sc == 0.0 && named_any && distinct[i] > 0 {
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

pub(crate) fn cp_ws(cp: u32) -> bool {
    char::from_u32(cp).map_or(false, |c| c.is_whitespace())
}

pub(crate) fn sentence_ranges(s: &[u32]) -> Vec<(usize, usize)> {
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

pub(crate) fn first_sentence(s: &[u32]) -> &[u32] {
    match sentence_ranges(s).first() {
        Some(&(a, b)) => &s[a..b],
        None => s,
    }
}

pub(crate) fn last_sentence(s: &[u32]) -> &[u32] {
    match sentence_ranges(s).last() {
        Some(&(a, b)) => &s[a..b],
        None => s,
    }
}

pub(crate) fn split_cp<'a>(buf: &'a [u32], lens: &[u32]) -> Vec<&'a [u32]> {
    let mut out = Vec::with_capacity(lens.len());
    let mut off = 0usize;
    for &l in lens {
        let l = l as usize;
        out.push(&buf[off..off + l]);
        off += l;
    }
    out
}

pub(crate) fn topic_groups(n_paras: usize, starts: &[u8]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n_paras {
        if starts.get(i).copied().unwrap_or(0) != 0 || groups.is_empty() {
            groups.push(Vec::new());
        }
        groups.last_mut().unwrap().push(i);
    }
    groups
}

pub(crate) fn facts(s: &[u32]) -> std::collections::HashSet<Vec<u32>> {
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

pub(crate) fn normalize_ws(s: &[u32]) -> Vec<u32> {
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

pub(crate) fn intro_b(title: &[u32], intro: &[u32]) -> Vec<u32> {
    let mut b: Vec<u32> = Vec::new();
    if !title.is_empty() {
        b.extend_from_slice(title);
        b.extend_from_slice(&[46, 32]);
    }
    b.extend_from_slice(intro);
    b
}

pub(crate) fn leak_cp(v: Vec<u32>, out_ptr: *mut *mut u32) -> usize {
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
pub unsafe extern "C" fn rb_compose_plan(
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

