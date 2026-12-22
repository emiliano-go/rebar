use super::*;

pub(crate) const FUSE_MODE_DEFAULT: u32 = 4;
pub(crate) const FUSE_W0_DEFAULT: f64 = 0.5;

/// Query-side cross-lingual variant expansion policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Variants {
    /// Expand only when the query is not confidently English.
    Auto,
    /// Always expand (the pre-gate behaviour).
    On,
    /// Never expand.
    Off,
}

/// Every knob one search reads, resolved once instead of ad hoc inside the
/// scoring loops. A measurement (or a test) fixes all of them together, which
/// is what makes a before/after comparison attributable to one change.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tuning {
    pub expand_mode: u32,
    pub fuse_w0: f64,
    pub fuse_gate: bool,
    pub norm_head: bool,
    pub bm25_k1: f32,
    pub bm25_b_body: f32,
    pub bm25_b_head: f32,
    pub w_head: f64,
    pub w_section: f64,
    pub variants: Variants,
    pub global_fusion: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            expand_mode: FUSE_MODE_DEFAULT,
            fuse_w0: FUSE_W0_DEFAULT,
            fuse_gate: false,
            norm_head: true,
            bm25_k1: 1.2,
            // BEIR probe: b=0.75 beats the old 0.5 on all four retrieval
            // tasks; the body norm is the one BM25 parameter that matters.
            bm25_b_body: 0.75,
            bm25_b_head: 0.6,
            w_head: 6.0,
            w_section: 1000.0,
            variants: Variants::Auto,
            // Measured on BEIR (16-shard archives, full test queries):
            // nDCG@10 scifact .465 -> .663, nfcorpus .270 -> .323,
            // fiqa .154 -> .216, arguana .196 -> .275 with b=0.5, and higher
            // again with b=0.75. Per-shard RRF rank deltas compress every
            // shard's best document to the same weight; global scores do not.
            global_fusion: true,
        }
    }
}

impl Tuning {
    pub(crate) fn from_env() -> Tuning {
        let mut t = Tuning::default();
        let var = |k: &str| std::env::var(k).ok();
        if let Some(v) = var("ORG_EXPAND").and_then(|v| v.parse().ok()) { t.expand_mode = v; }
        if let Some(v) = var("ORG_FUSE_W0").and_then(|v| v.parse().ok()) { t.fuse_w0 = v; }
        if let Some(v) = var("ORG_FUSE_GATE") { t.fuse_gate = v == "1"; }
        if let Some(v) = var("ORG_NORM") { t.norm_head = v != "0"; }
        if let Some(v) = var("ORG_BM25_K1").and_then(|v| v.parse().ok()) { t.bm25_k1 = v; }
        if let Some(v) = var("ORG_BM25_B").and_then(|v| v.parse().ok()) { t.bm25_b_body = v; }
        if let Some(v) = var("ORG_BM25_B_HEAD").and_then(|v| v.parse().ok()) { t.bm25_b_head = v; }
        if let Some(v) = var("ORG_W_HEAD").and_then(|v| v.parse().ok()) { t.w_head = v; }
        if let Some(v) = var("ORG_W_SECTION").and_then(|v| v.parse().ok()) { t.w_section = v; }
        if let Some(v) = var("ORG_VARIANTS") {
            t.variants = match v.as_str() {
                "0" | "off" | "none" => Variants::Off,
                "1" | "on" | "all" => Variants::On,
                _ => Variants::Auto,
            };
        }
        if let Some(v) = var("ORG_GLOBAL_FUSION") { t.global_fusion = v != "0"; }
        t
    }

}

/// `Variants` policy applied to one detected query language. English is
/// written with the indexed surface forms already, so an English query gains
/// nothing from folded/cognate/Romance extras - they only add postings scans
/// with near-zero idf. Other languages (and queries too short to detect) keep
/// them.
pub(crate) fn variants_allowed(policy: Variants, lang: Option<&str>) -> bool {
    match policy {
        Variants::On => true,
        Variants::Off => false,
        Variants::Auto => lang != Some("en"),
    }
}

pub(crate) fn expand_terms_mode(lower_raw: &[String], mode: u32, variants: Variants) -> Vec<String> {
    // Stem-only, stopword-pruned expansion, matching the reference lab's
    // content() tokenization. The index stores both surfaces and stems, so
    // scoring a surface and its stem counts one occurrence twice; stopwords
    // only add posting scans with near-zero idf.
    // ORG_EXPAND selects the mode for calibration only:
    //   0 surface+stem, stopwords kept   1 surface+stem, pruned
    //   2 stem only, stopwords kept      3 stem only, pruned (chosen)
    //   4 fuse the mode-3 ranking with the mode-0 ranking per query
    let prune = mode == 1 || mode == 3;
    let stem_only = mode >= 2;
    // Stopwords are pruned only for the language the query is written in.
    // A short or mixed query detects as Other and keeps every token: pruning
    // a content word because it is a function word elsewhere is worse than
    // scanning one extra posting.
    let qlang = crate::lang::detect(lower_raw);
    let lang_stops = crate::lang::stop_words(qlang);
    let lang_stop = |s: &str| lang_stops.iter().any(|w| w == s);
    let use_variants = variants_allowed(variants, qlang);
    let mut seen: FastSet<String> = FastSet::default();
    let mut out = Vec::with_capacity(lower_raw.len() * 2);
    for tok in lower_raw {
        if !stem_only {
            if !(prune && (is_bridge_stop(tok) || lang_stop(&crate::lang::fold(tok))))
                && seen.insert(tok.clone()) { out.push(tok.clone()); }
            if tok.contains('_') {
                for part in tok.split('_') {
                    if part.chars().count() >= 2 && seen.insert(part.to_string()) { out.push(part.to_string()); }
                }
            }
        }
        let st = stem(tok);
        if prune && is_bridge_stop(&st) { continue; }
        if seen.insert(st.clone()) { out.push(st); }
        // Multilingual forms: folded spelling, cognate key, Romance stem.
        // Same prune policy as the surface token.
        if use_variants {
            for v in crate::lang::variants(tok) {
                if prune && (is_bridge_stop(&v) || lang_stop(&crate::lang::fold(&v))) { continue; }
                if seen.insert(v.clone()) { out.push(v); }
            }
        }
    }
    // A query made only of stopwords would expand to nothing; keep the
    // unpruned forms instead of answering with an empty query.
    if out.is_empty() {
        for tok in lower_raw {
            if seen.insert(tok.clone()) { out.push(tok.clone()); }
            if use_variants {
                for v in crate::lang::variants(tok) {
                    if seen.insert(v.clone()) { out.push(v); }
                }
            }
        }
    }
    out
}

/// Day keys for relative time a query names, resolved against the question's
/// own day (`anchor`, `YYYYMMDD`; 0 = unknown, which resolves nothing).
///
/// A range ("last week", "3 months ago") is expanded to its days so the date
/// channel can match any session inside it, sampled weekly when it is long.
/// The anchor comes from the question date, never from the clock: replaying
/// the same question over the same archive must retrieve the same evidence.
pub(crate) fn relative_dates(query: &str, anchor: u64) -> Vec<String> {
    if anchor == 0 { return Vec::new(); }
    let low = query.to_lowercase();
    let words: Vec<&str> = low.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty()).collect();
    const NUM_WORDS: [&str; 20] = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty"];
    let num = |w: &str| -> Option<i64> {
        if let Ok(n) = w.parse::<i64>() { return Some(n); }
        if let Some(i) = NUM_WORDS.iter().position(|x| *x == w) {
            return Some(i as i64 + 1);
        }
        match w { "thirty" => Some(30), _ => None }
    };
    let mut out: Vec<String> = Vec::new();
    fn add(anchor: u64, n: i64, out: &mut Vec<String>) {
        let d = crate::events::add_days(anchor, n);
        if d != 0 {
            let s = d.to_string();
            if !out.contains(&s) { out.push(s); }
        }
    }
    fn span(anchor: u64, lo: i64, hi: i64, out: &mut Vec<String>) {
        let step = if hi - lo <= 45 { 1 } else { 7 };
        let mut n = lo;
        while n <= hi { add(anchor, n, out); n += step; }
    }
    for i in 0..words.len() {
        match words[i] {
            "yesterday" => add(anchor, -1, &mut out),
            "today" | "tonight" => add(anchor, 0, &mut out),
            "tomorrow" => add(anchor, 1, &mut out),
            "last" | "past" | "this" => {
                let back = match words.get(i + 1).copied() {
                    Some("week") => 7, Some("month") => 31, Some("year") => 366,
                    _ => 0,
                };
                if back > 0 {
                    if words[i] == "this" { span(anchor, 0, back, &mut out) }
                    else { span(anchor, -back, 0, &mut out) }
                }
            }
            _ => {}
        }
        if let (Some(n), Some(unit)) = (num(words[i]), words.get(i + 1)) {
            if words.get(i + 2).copied() == Some("ago") {
                let step = match unit.trim_end_matches('s') {
                    "day" => 1, "week" => 7, "month" => 30, "year" => 365, _ => 0,
                };
                if step > 0 {
                    let back = n * step;
                    if step == 1 { add(anchor, -back, &mut out) }
                    else { span(anchor, -back - 3, -back + 3, &mut out) }
                }
            }
        }
    }
    out
}

/// Every date key a query mentions: numeric dates the way `extract_dates`
/// reads them (`2026-01-15`, `15.01.2026`, `20260115`), month-name dates
/// in EN/ES/FR/DE/PT ("15 de enero de 2026"), and relative time resolved
/// against the question's day, deduplicated.
pub(crate) fn query_dates(query: &str, anchor: u64) -> Vec<String> {
    let mut d = extract_dates(query);
    d.extend(crate::lang::month_dates(query));
    d.extend(relative_dates(query, anchor));
    d.sort();
    d.dedup();
    d
}

pub(crate) fn expand_terms(lower_raw: &[String], tune: &Tuning) -> Vec<String> {
    let mode = tune.expand_mode;
    // Fused mode scores the pruned stem-only expansion as its primary
    // ranking and the unpruned surface+stem expansion as its fallback.
    expand_terms_mode(lower_raw, if mode == 4 { 3 } else { mode }, tune.variants)
}

pub(crate) fn top_ranked(scores: &[f64], touched: &[u32], top: usize) -> Vec<u32> {
    let mut v: Vec<(u32, f64)> = touched.iter().map(|&t| (t, scores[t as usize])).collect();
    if v.len() > top.saturating_mul(4).max(64) {
        let nth = v.len() - top;
        v.select_nth_unstable_by(nth, |a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        v.truncate(v.len().saturating_sub(0));
        // keep top `top` by re-sorting the tail segment
        let tail = &mut v[nth..];
        tail.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return tail.iter().take(top).map(|x| x.0).collect();
    }
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(top);
    v.into_iter().map(|x| x.0).collect()
}

pub struct RankScratch {
    scores: Vec<f64>,
    touched: Vec<u32>,
}
impl RankScratch {
    pub fn new() -> Self { RankScratch { scores: Vec::new(), touched: Vec::new() } }
    fn reset(&mut self) {
        for &t in &self.touched { self.scores[t as usize] = 0.0; }
        self.touched.clear();
    }
    fn ensure(&mut self, n: usize) {
        if self.scores.len() < n { self.scores.resize(n, 0.0); }
    }
}
impl Default for RankScratch {
    fn default() -> Self { Self::new() }
}

/// Section-level field-weighted BM25.
///
/// Body tf is folded from the segment postings into its section (a section is
/// one heading-delimited span, a segment one tile-bounded piece of it) and
/// length-normalised by the section's own body token count. Heading and
/// section-path tokens come from `field_postings` with a field boost and their
/// own length norm. The two field scores are summed per section; callers turn
/// the section ranking into a document ranking by max (best section per doc).
pub(crate) fn section_bm25_rank(sh: &Shard, terms: &[u32], top: usize, lex: &LexStats,
                               vocab: &Vocab, scr: &mut RankScratch, tune: &Tuning) -> Vec<(u32, f64)> {
    // Calibrated on the disjoint 101-question set (odd/even split): the
    // body/head length norms and W_HEAD moved little; W_HEAD stayed at the
    // prototype value because 2..8 were within noise there.
    let k1 = tune.bm25_k1;
    let b_body = tune.bm25_b_body;
    let b_head = tune.bm25_b_head;
    let w_head = tune.w_head;
    let n = lex.n;
    if n == 0.0 { return Vec::new(); }
    let avg_body = lex.avg_body.max(1.0);
    let avg_head = lex.avg_head.max(1.0);
    // Body terms with the corpus-wide section document frequency: idf is one
    // statistic for the whole query, not one per shard.
    let mut present: Vec<(&Vec<u32>, f64, usize, u32)> = Vec::new();
    for tok in terms {
        if let (Some(post), Some(&df)) = (sh.postings.get(tok), lex.df.get(tok)) {
            if df > 0 {
                let idf = (1.0 + (n - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
                present.push((post, idf, df, *tok));
            }
        }
    }
    if present.is_empty() { return Vec::new(); }
    // same near-universal pruning as bm25_rank, on section df
    if present.iter().any(|(_, _, df, _)| (*df as f64) <= 0.5 * n) {
        present.retain(|(_, _, df, _)| (*df as f64) <= 0.90 * n);
    }
    // Normalized heading tf: count stemmed header-chain tokens per section
    // instead of trusting the raw field tf (header x2, doc-id x3, stem copy).
    // A section whose header does not carry the term gets no heading score,
    // so doc-id-only entries stop inflating every section of the document.
    let normalize = tune.norm_head;
    let mut head_tf: FastMap<u32, FastMap<u32, u32>> = FastMap::default();
    if normalize {
        for tok in terms {
            let t = vocab.terms.get(*tok as usize).map(|s| s.as_str()).unwrap_or("");
            if t.is_empty() { continue; }
            let mut m: FastMap<u32, u32> = FastMap::default();
            if let Some(post) = sh.field_postings.get(tok) {
                for &(sec, _) in post {
                    if m.contains_key(&sec) { continue; }
                    let c = tokenize(&sh.sections[sec as usize].header).iter()
                        .filter(|x| stem(x) == t).count() as u32;
                    if c > 0 { m.insert(sec, c); }
                }
            }
            head_tf.insert(*tok, m);
        }
    }
    scr.ensure(sh.sections.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    let add = |scores: &mut [f64], touched: &mut Vec<u32>, sec: u32, s: f64| {
        if scores[sec as usize] == 0.0 { touched.push(sec); }
        scores[sec as usize] += s;
    };
    for (post, idf, _, tok) in &present {
        // posting entries are in segment order and sections are monotonic,
        // so one pass sums tf per section.
        let mut cur_sec = u32::MAX;
        let mut cur_tf = 0u32;
        for &ent in post.iter() {
            let (sid, tf) = unpack_entry(ent);
            let sec = sh.segs[sid as usize].section as u32;
            if sec != cur_sec {
                if cur_sec != u32::MAX {
                    let dl = *sh.sec_len.get(cur_sec as usize).unwrap_or(&1) as f32;
                    let norm = 1.0 - b_body + b_body * dl / avg_body;
                    let hb = head_tf.get(tok).and_then(|m| m.get(&cur_sec)).copied().unwrap_or(0);
                    let tf_f = cur_tf.saturating_sub(hb) as f32;
                    if tf_f > 0.0 {
                        add(scores, touched, cur_sec,
                            idf * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * norm)) as f64);
                    }
                }
                cur_sec = sec;
                cur_tf = tf;
            } else {
                cur_tf += tf;
            }
        }
        if cur_sec != u32::MAX {
            let dl = *sh.sec_len.get(cur_sec as usize).unwrap_or(&1) as f32;
            let norm = 1.0 - b_body + b_body * dl / avg_body;
            let hb = head_tf.get(tok).and_then(|m| m.get(&cur_sec)).copied().unwrap_or(0);
            let tf_f = cur_tf.saturating_sub(hb) as f32;
            if tf_f > 0.0 {
                add(scores, touched, cur_sec,
                    idf * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * norm)) as f64);
            }
        }
    }
    // Heading / section-path field.
    for tok in terms {
        if let Some(post) = sh.field_postings.get(tok) {
            let df = post.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(sec, raw_tf) in post {
                let tf = if normalize {
                    head_tf.get(tok).and_then(|m| m.get(&sec)).copied().unwrap_or(0)
                } else { raw_tf };
                if tf == 0 { continue; }
                let dl = *sh.sec_hlen.get(sec as usize).unwrap_or(&1) as f32;
                let norm = 1.0 - b_head + b_head * dl / avg_head;
                let tf_f = tf as f32;
                let s = w_head * idf * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * norm)) as f64;
                add(scores, touched, sec, s);
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    let scored: Vec<(u32, f64)> = ranked.into_iter().map(|s| (s, scores[s as usize])).collect();
    scr.reset();
    scored
}

pub(crate) fn token_has_upper(tok: &str) -> bool {
    tok.chars().any(|c| c.is_uppercase())
}

pub(crate) fn exact_rank(sh: &Shard, terms: &[(u32, bool)], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    let n = sh.segs.len() as f64;
    if n == 0.0 { return Vec::new(); }
    enum SegList<'a> { Segs(&'a [u32]), Packed(&'a [u32]) }
    let mut present: Vec<(SegList<'_>, f64, usize)> = Vec::new();
    for (tid, has_upper) in terms {
        let found: Option<(usize, SegList<'_>)> = if *has_upper {
            sh.case_postings.get(tid).map(|v| (v.len(), SegList::Segs(v.as_slice())))
        } else {
            sh.postings.get(tid).map(|v| (v.len(), SegList::Packed(v.as_slice())))
        };
        if let Some((len, list)) = found {
            let df = len as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            present.push((list, idf, len));
        }
    }
    if present.is_empty() { return Vec::new(); }
    if present.iter().any(|(_, _, df)| (*df as f64) <= 0.5 * n) {
        present.retain(|(_, _, df)| (*df as f64) <= 0.90 * n);
    }
    scr.ensure(sh.segs.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for (list, idf, _) in present {
        match list {
            SegList::Segs(segs) => {
                for &sid in segs.iter() {
                    if scores[sid as usize] == 0.0 { touched.push(sid); }
                    scores[sid as usize] += idf;
                }
            }
            SegList::Packed(packed) => {
                for &ent in packed.iter() {
                    let sid = ent & SID_MASK;
                    if scores[sid as usize] == 0.0 { touched.push(sid); }
                    scores[sid as usize] += idf;
                }
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

pub(crate) fn field_rank(sh: &Shard, terms: &[u32], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    let n = sh.sections.len() as f64;
    if n == 0.0 { return Vec::new(); }
    let present: Vec<(&Vec<(u32, u32)>, f64)> = terms.iter().filter_map(|tok| {
        // one entry per (term, section) by construction, so df = len
        sh.field_postings.get(tok).map(|post| {
            let df = post.len() as f64;
            (post, (1.0 + (n - df + 0.5) / (df + 0.5)).ln())
        })
    }).collect();
    if present.is_empty() { return Vec::new(); }
    scr.ensure(sh.sections.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for (post, idf) in present {
            for &(sec, tf) in post {
                if scores[sec as usize] == 0.0 { touched.push(sec); }
                scores[sec as usize] += idf * tf as f64;
            }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

pub(crate) fn date_rank(sh: &Shard, dates: &[u32], top: usize, scr: &mut RankScratch) -> Vec<u32> {
    if sh.segs.is_empty() { return Vec::new(); }
    scr.ensure(sh.segs.len());
    let scores = &mut scr.scores;
    let touched = &mut scr.touched;
    for d in dates {
        if let Some(post) = sh.date_postings.get(d) {
            for &sid in post.iter() {
                if scores[sid as usize] == 0.0 { touched.push(sid); }
                scores[sid as usize] += 1.0;
            }
        }
    }
    let ranked = top_ranked(scores, touched, top);
    scr.reset();
    ranked
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn trigram_dot_avx2(qd: &[u8; DIM], key: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    // q and key bytes are quantised to <=127, so pairwise products in
    // maddubs fit i16 (2*127*127 = 32258 < 32767).
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut off = 0usize;
    while off < DIM {
        let k = _mm256_loadu_si256(key.as_ptr().add(off).cast());
        let q = _mm256_loadu_si256(qd.as_ptr().add(off).cast());
        let m = _mm256_maddubs_epi16(k, q);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones));
        off += 32;
    }
    let mut tmp = [0i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr().cast(), acc);
    tmp.iter().sum::<i32>() as u32
}

pub fn par_workers(cap: usize) -> usize {
    // cached: available_parallelism() re-reads cgroup files per call
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let total = *W.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    total.min(cap).max(1)
}

pub(crate) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn trigram_rank_scores(sh: &Shard, sparse: &[(usize, u32)], top: usize) -> Vec<(u32, u32)> {
    if sparse.is_empty() { return Vec::new(); }
    let threshold = (TRIGRAM_MIN * 127.0f32 * 127.0).ceil() as u32;
    let mut cand: Vec<(u32, u32)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let mut qd = [0u8; DIM];
        for &(d, q) in sparse { qd[d] = q.min(127) as u8; }
        for (t, key) in sh.tile_keys.as_chunks::<DIM>().0.iter().enumerate() {
            // SAFETY: avx2 detected at runtime; key is exactly DIM bytes.
            let s = unsafe { trigram_dot_avx2(&qd, key) };
            if s >= threshold { cand.push((t as u32, s)); }
        }
    } else {
        // scalar sparse dot with suffix-max early abandonment
        let mut suffix = vec![0u32; sparse.len() + 1];
        for i in (0..sparse.len()).rev() {
            suffix[i] = suffix[i + 1] + sparse[i].1 * 127;
        }
        for t in 0..sh.tiles.len() {
            let key = &sh.tile_keys[t * DIM..(t + 1) * DIM];
            let mut s: u32 = 0;
            let mut abandoned = false;
            for (i, &(d, q)) in sparse.iter().enumerate() {
                s += q * key[d] as u32;
                if i % 8 == 7 && s + suffix[i + 1] < threshold {
                    abandoned = true;
                    break;
                }
            }
            if !abandoned && s >= threshold { cand.push((t as u32, s)); }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut suffix = vec![0u32; sparse.len() + 1];
        for i in (0..sparse.len()).rev() {
            suffix[i] = suffix[i + 1] + sparse[i].1 * 127;
        }
        for t in 0..sh.tiles.len() {
            let key = &sh.tile_keys[t * DIM..(t + 1) * DIM];
            let mut s: u32 = 0;
            let mut abandoned = false;
            for (i, &(d, q)) in sparse.iter().enumerate() {
                s += q * key[d] as u32;
                if i % 8 == 7 && s + suffix[i + 1] < threshold {
                    abandoned = true;
                    break;
                }
            }
            if !abandoned && s >= threshold { cand.push((t as u32, s)); }
        }
    }
    if cand.len() > top {
        let nth = cand.len() - top;
        cand.select_nth_unstable_by(nth, |a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)));
        let tail = &mut cand[nth..];
        tail.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        return tail.iter().take(top).copied().collect();
    }
    cand.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    cand.into_iter().take(top).collect()
}
// ---------------------------------------------------------------- shard persistence
