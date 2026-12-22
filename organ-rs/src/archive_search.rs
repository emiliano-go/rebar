use super::*;

/// One query prepared for searching: its resolved term ids and scope.
///
/// Preparing is the query-local half of a search (tokenize, expand, map to
/// vocabulary ids, route shards, build the scope mask).  It is separated so
/// a batch can prepare every subquery first, share the vocabulary
/// resolution, and then run the shards once.
struct Prepared {
    expanded: Vec<u32>,
    expanded_alt: Option<Vec<u32>>,
    case_resolved: Vec<(u32, bool)>,
    date_ids: Vec<u32>,
    sparse: Vec<(usize, u32)>,
    learned_q: Option<[f32; learned::LDIM]>,
    shard_ids: Vec<usize>,
    mask: Option<ScopeMask>,
    tuning: Tuning,
}

/// Vocabulary lookups for one batch: a term string is resolved once.
struct TermCache<'a> {
    vocab: &'a Vocab,
    ids: FastMap<String, Option<u32>>,
}

impl<'a> TermCache<'a> {
    fn new(vocab: &'a Vocab) -> TermCache<'a> {
        TermCache { vocab, ids: FastMap::default() }
    }

    fn id(&mut self, term: &str) -> Option<u32> {
        if let Some(v) = self.ids.get(term) { return *v; }
        let v = self.vocab.get(term);
        self.ids.insert(term.to_string(), v);
        v
    }
}

/// Per-shard lexical statistics over the union of a batch's terms.
#[derive(Default)]
struct ShardLexCache {
    lex: FastMap<usize, LexStats>,
    lex_alt: FastMap<usize, LexStats>,
}

impl LexStats {
    /// This shard's statistics restricted to one query's terms.  ``n`` and
    /// the length averages are shard facts, so only the df table changes.
    fn filtered(&self, terms: &[u32]) -> LexStats {
        let mut df = FastMap::default();
        for &t in terms {
            if let Some(&c) = self.df.get(&t) { df.insert(t, c); }
        }
        LexStats { n: self.n, avg_body: self.avg_body, avg_head: self.avg_head, df }
    }

    /// Combine per-shard statistics into one corpus-wide view, restricted to
    /// `terms`.  Section counts add, document frequencies add (a section lives
    /// in exactly one shard), and the length averages are the section-weighted
    /// mean of the shard averages.  This is exactly what `lex_stats` computes
    /// in one walk, so a batch can reuse its cached per-shard scans under
    /// global score fusion instead of walking the postings again.
    fn merged<'a>(parts: impl Iterator<Item = &'a LexStats>, terms: &[u32]) -> LexStats {
        let mut n = 0.0f64;
        let mut body = 0.0f64;
        let mut head = 0.0f64;
        let mut df: FastMap<u32, usize> = FastMap::default();
        for p in parts {
            n += p.n;
            body += p.avg_body as f64 * p.n;
            head += p.avg_head as f64 * p.n;
            for &t in terms {
                if let Some(&c) = p.df.get(&t) { *df.entry(t).or_insert(0) += c; }
            }
        }
        LexStats {
            n,
            avg_body: if n > 0.0 { (body / n).max(1.0) as f32 } else { 1.0 },
            avg_head: if n > 0.0 { (head / n).max(1.0) as f32 } else { 1.0 },
            df,
        }
    }
}

impl Archive {
    /// Delete all versions of a doc: manifest + shard updated, sheets removed.
    /// Original files remain orphaned on disk but unfetchable (versions gone).
    pub fn delete(&mut self, doc_id: &str) -> Result<usize> {
        let id = if self.versions.keys().any(|(i, _)| i == doc_id) { doc_id.to_string() } else { slugify(doc_id) };
        let removed_versions: Vec<u32> = self.versions.keys()
            .filter(|(i, _)| *i == id).map(|(_, v)| *v).collect();
        if removed_versions.is_empty() {
            return Err(msg(format!("no such document: {doc_id}")));
        }
        self.versions.retain(|(i, _), _| *i != id);
        self.latest.remove(&id);
        // Tombstone rather than rebuild: the rows are skipped by every query
        // and a compaction drops them once enough have accumulated.
        for v in &removed_versions {
            self.pending_records.push(segment::Record::Del { id: id.clone(), version: *v });
            self.pending_records.push(segment::Record::Tomb { id: id.clone(), version: *v });
            self.tombstones.insert((id.clone(), *v));
        }
        self.sheets.retain(|w| w.id != id);
        if let Ok(rd) = std::fs::read_dir(self.root.join(SHEETS_DIR)) {
            for e in rd.flatten() {
                let p = e.path();
                if p.file_name().map(|n| n.to_string_lossy().starts_with(&format!("{id}."))).unwrap_or(false) {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
        let si = self.shard_of(&id);
        for i in 0..self.shards[si].docs.len() {
            if self.shards[si].docs[i].id == id { self.shards[si].dead[i] = true; }
        }
        self.persist_shard(si)?;
        Ok(removed_versions.len())
    }

    pub(crate) fn check_ref(&self, r: &SourceRef) -> Result<&DocMeta> {
        let meta = self.versions.get(&(r.doc_id.clone(), r.version))
            .ok_or_else(|| msg(format!("no such version: {}@v{}", r.doc_id, r.version)))?;
        if r.end > meta.len || r.start > r.end {
            return Err(msg(format!("range {}..{} outside {}@v{} ({} bytes)",
                r.start, r.end, r.doc_id, r.version, meta.len)));
        }
        Ok(meta)
    }

    pub fn fetch(&self, r: &SourceRef) -> Result<Vec<u8>> {
        self.check_ref(r)?;
        let mut f = File::open(self.doc_path(&r.doc_id, r.version))?;
        f.seek(SeekFrom::Start(r.start))?;
        let mut out = vec![0u8; (r.end - r.start) as usize];
        f.read_exact(&mut out)?;
        Ok(out)
    }

    /// Fetch many ranges in one pass: each (doc, version) file is opened
    /// once and its handle is reused for every range from that document.
    /// Results keep the input order; each range is validated like `fetch`.
    pub fn fetch_many(&self, refs: &[SourceRef]) -> Result<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(refs.len());
        let mut open: FastMap<(&str, u32), File> = FastMap::default();
        for r in refs {
            self.check_ref(r)?;
            let f = match open.entry((r.doc_id.as_str(), r.version)) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(File::open(self.doc_path(&r.doc_id, r.version))?)
                }
            };
            f.seek(SeekFrom::Start(r.start))?;
            let mut buf = vec![0u8; (r.end - r.start) as usize];
            f.read_exact(&mut buf)?;
            out.push(buf);
        }
        Ok(out)
    }

    /// Verify a ref: version exists, range in bounds, file fingerprint
    /// matches the manifest, and (for the latest version) the range
    /// corresponds to an indexed section.
    pub fn verify_ref(&self, r: &SourceRef) -> Result<DocMeta> {
        let meta = self.versions.get(&(r.doc_id.clone(), r.version))
            .ok_or_else(|| msg(format!("no such version: {}@v{}", r.doc_id, r.version)))?;
        if r.end > meta.len || r.start > r.end {
            return Err(msg(format!("range {}..{} outside {}@v{}", r.start, r.end, r.doc_id, r.version)));
        }
        let bytes = std::fs::read(self.doc_path(&r.doc_id, r.version))?;
        let mut fp = fnv_init();
        fnv_update(&mut fp, &bytes);
        if fp != meta.fingerprint {
            return Err(msg(format!("fingerprint mismatch for {}@v{}", r.doc_id, r.version)));
        }
        let is_latest = self.latest.get(&r.doc_id).copied() == Some(r.version);
        if is_latest && meta.kind == KIND_TEXT {
            let si = self.shard_of(&r.doc_id);
            let sh = &self.shards[si];
            let ok = sh.sections.iter().any(|s| {
                let d = &sh.docs[s.doc];
                d.id == r.doc_id && s.start == r.start && s.end == r.end
            });
            if !ok {
                return Err(msg(format!("range {}..{} is not an indexed section of {}@v{}", r.start, r.end, r.doc_id, r.version)));
            }
        }
        Ok(meta.clone())
    }

    pub fn load_sheet(&self, doc_id: &str) -> Option<&sheet::Workbook> {
        let id = slugify(doc_id);
        self.sheets.iter().filter(|w| w.id == id || w.id == doc_id)
            .max_by_key(|w| w.version)
    }

    pub fn find_tables(&self, query: &str, k: usize) -> Vec<TableHit> {
        let qtoks: HashSet<String> = tokenize(query).into_iter().collect();
        if qtoks.is_empty() || k == 0 { return Vec::new(); }
        let mut latest: HashMap<String, &sheet::Workbook> = HashMap::new();
        for w in &self.sheets {
            let e = latest.entry(w.id.clone()).or_insert(w);
            if w.version > e.version { *e = w; }
        }
        let mut out: Vec<TableHit> = Vec::new();
        for wb in latest.values() {
            for sh in &wb.sheets {
                let table = sheet::infer_table(sh, &sh.name);
                let mut bag: HashSet<String> = HashSet::new();
                for t in tokenize(&sh.name) { bag.insert(t); }
                for c in &table.columns { for t in tokenize(&c.name) { bag.insert(t); } }
                for (n, r) in &wb.named_ranges {
                    if r.contains(&sh.name) { for t in tokenize(n) { bag.insert(t); } }
                }
                for cell in sh.cells.values() {
                    for t in tokenize(&cell.value.to_display()) { bag.insert(t); }
                }
                let hits = qtoks.iter().filter(|t| bag.contains(*t)).count();
                if hits > 0 {
                    out.push(TableHit { doc_id: wb.id.clone(), version: wb.version,
                        sheet_name: sh.name.clone(), table_name: table.name.clone(),
                        range: table.range(), score: hits as f64 });
                }
            }
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)).then(a.sheet_name.cmp(&b.sheet_name)));
        out.truncate(k);
        out
    }

    pub(crate) fn lex_stats(&self, shard_ids: &[usize], terms: &[u32]) -> LexStats {
        // Tombstoned rows still count toward the length prior until a
        // compaction drops them: they are a small fraction by policy and
        // walking every section per query cost more than the idf shift.
        let n: f64 = shard_ids.iter().map(|&si| self.shards[si].sections.len() as f64).sum();
        let body_total: u64 = shard_ids.iter()
            .map(|&si| self.shards[si].sec_len.iter().map(|&l| l as u64).sum::<u64>()).sum();
        let head_total: u64 = shard_ids.iter()
            .map(|&si| self.shards[si].sec_hlen.iter().map(|&l| l as u64).sum::<u64>()).sum();
        let mut df: FastMap<u32, usize> = FastMap::default();
        for &t in terms {
            let mut total = 0usize;
            for &si in shard_ids {
                let sh = &self.shards[si];
                if let Some(post) = sh.postings.get(&t) {
                    let mut last = u32::MAX;
                    for &ent in post.iter() {
                        let sec = sh.segs[(ent & SID_MASK) as usize].section as u32;
                        if !sh.live(sh.sections[sec as usize].doc) { continue; }
                        if sec != last { total += 1; last = sec; }
                    }
                }
            }
            df.insert(t, total);
        }
        LexStats {
            n,
            avg_body: if n > 0.0 { (body_total as f64 / n).max(1.0) as f32 } else { 1.0 },
            avg_head: if n > 0.0 { (head_total as f64 / n).max(1.0) as f32 } else { 1.0 },
            df,
        }
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<Hit> {
        self.search_scoped(query, k, &QueryScope::default(), self.nshards)
    }
    pub fn search_query(&self, q: &Query, k: usize) -> Vec<Hit> {
        self.search_query_tuned(q, k, &Tuning::from_env())
    }
    pub fn search_routed(&self, query: &str, k: usize, max_shards: usize) -> Vec<Hit> {
        self.search_scoped(query, k, &QueryScope::default(), max_shards)
    }
    /// `search_query` with every knob supplied by the caller: the entry point
    /// a measurement uses so an A/B differs in exactly one field.
    pub(crate) fn search_query_tuned(&self, q: &Query, k: usize, tune: &Tuning) -> Vec<Hit> {
        self.search_scoped_tuned(&q.text, k, &q.scope, self.nshards, *tune)
    }

    /// Per-shard search with the shard's lexical statistics supplied by the
    /// caller.  A batch resolves them once over the union of every query's
    /// terms and then slices them per query, so the postings walk is shared.
    #[allow(clippy::too_many_arguments)]
    fn shard_search_lexed(&self, si: usize, expanded: &[u32], expanded_alt: Option<&[u32]>, case_resolved: &[(u32, bool)],
                    dates: &[u32], sparse: &[(usize, u32)],
                    learned_q: &Option<[f32; learned::LDIM]>,
                    mask: Option<&ScopeMask>,
                    lex: &LexStats, lex_alt: Option<&LexStats>,
                    tune: &Tuning) -> ShardSearchOut {
        let sh = &self.shards[si];
        let mut out = ShardSearchOut { si, adds: Vec::new(), trigram: Vec::new(),
            bm25: Vec::new(), lexical_any: false, learned_any: false };
        if sh.tiles.is_empty() && sh.segs.is_empty() && sh.sections.is_empty() { return out; }
        // Calibrated on the disjoint 101-question set: 1000 ties 10000
        // exactly and 100 loses ~0.02 R@5, so 1000 is the saturation knee
        // without the prototype's extreme weight.
        let w_section = tune.w_section;
        macro_rules! matches {
            ($sec:expr) => {
                sh.live(sh.sections[$sec].doc)
                    && mask.map(|m| m.section(si, sh.sections[$sec].doc, &sh.sections[$sec]))
                        .unwrap_or(true)
            };
        }
        macro_rules! add {
            ($sec:expr, $rank:expr, $bit:expr) => {{
                out.adds.push((((si as u64) << 32) | ($sec as u64),
                                1.0 / (60.0 + $rank as f64), $bit));
            }};
        }
        let mut scr = RankScratch::new();
        // BM25: section-level field-weighted score, then max over each
        // document's sections (one RRF entry per document, not one per
        // matching section, so a doc cannot accumulate fusion mass by having
        // many mediocre sections).
        // `lex` is per-shard under rank fusion and corpus-wide over the routed
        // shards under global score fusion (see `global_lex`); the section
        // score itself is what changed, not the archive's sharding model.
        let bm = section_bm25_rank(sh, expanded, 10000, lex, &self.vocab, &mut scr, tune);
        // Per-query expansion fallback: rank the same sections with the
        // unpruned surface+stem expansion and fuse both document rankings
        // with reciprocal rank fusion, so a query that only one expansion
        // mode retrieves still reaches the section channel.
        let bm_alt = expanded_alt.map(|alt| match lex_alt {
            Some(l) => section_bm25_rank(sh, alt, 10000, l, &self.vocab, &mut scr, tune),
            None => {
                let l = self.lex_stats(&[si], alt);
                section_bm25_rank(sh, alt, 10000, &l, &self.vocab, &mut scr, tune)
            }
        }).unwrap_or_default();
        if !bm.is_empty() || !bm_alt.is_empty() {
            if tune.global_fusion {
                // Global score fusion: keep each document's best section
                // score per expansion mode and fuse the scores additively.
                // The BM25 statistics are corpus-wide (see `global_lex`), so
                // these scores are comparable across shards - which is what
                // per-shard RRF deltas threw away.
                let ndoc = sh.docs.len();
                let mut best = vec![f64::NEG_INFINITY; ndoc];
                let mut sec_of = vec![0usize; ndoc];
                for &(sec, s) in &bm {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc { continue; }
                    if s > best[doc] { best[doc] = s; sec_of[doc] = sec; }
                }
                let mut best_alt = vec![f64::NEG_INFINITY; ndoc];
                for &(sec, s) in &bm_alt {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc { continue; }
                    if s > best_alt[doc] { best_alt[doc] = s; if best[doc] == f64::NEG_INFINITY { sec_of[doc] = sec; } }
                }
                for doc in 0..ndoc {
                    if best[doc] == f64::NEG_INFINITY && best_alt[doc] == f64::NEG_INFINITY { continue; }
                    let mut s = 0.0;
                    if best[doc] != f64::NEG_INFINITY { s += best[doc]; }
                    if best_alt[doc] != f64::NEG_INFINITY { s += tune.fuse_w0 * best_alt[doc]; }
                    out.lexical_any = true;
                    out.bm25.push((((si as u64) << 32) | sec_of[doc] as u64, s));
                }
            } else if bm_alt.is_empty() {
                let mut seen_doc = vec![false; sh.docs.len()];
                let mut doc_rank = 0usize;
                for (sec, _) in bm {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if seen_doc.get(doc).copied().unwrap_or(true) { continue; }
                    seen_doc[doc] = true;
                    out.lexical_any = true;
                    // The section-level lexical channel is the primary signal:
                    // weight it above the auxiliary channels inside the same RRF
                    // fusion instead of replacing the fusion.
                    out.adds.push((((si as u64) << 32) | (sec as u64),
                        w_section / (60.0 + doc_rank as f64), 1u8));
                    doc_rank += 1;
                }
            } else {
                let ndoc = sh.docs.len();
                let mut rank3 = vec![usize::MAX; ndoc];
                let mut rank0 = vec![usize::MAX; ndoc];
                let mut sec_of = vec![0usize; ndoc];
                let mut r = 0usize;
                for &(sec, _) in &bm {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc || rank3[doc] != usize::MAX { continue; }
                    rank3[doc] = r; sec_of[doc] = sec; r += 1;
                }
                let mut r = 0usize;
                for &(sec, _) in &bm_alt {
                    let sec = sec as usize;
                    if !matches!(sec) { continue; }
                    let doc = sh.sections[sec].doc;
                    if doc >= ndoc || rank0[doc] != usize::MAX { continue; }
                    rank0[doc] = r;
                    if rank3[doc] == usize::MAX { sec_of[doc] = sec; }
                    r += 1;
                }
                let w0 = tune.fuse_w0;
                // Calibrated on the disjoint 101-question set: the two modes
                // agree on at most one top-5 document only when the query is
                // genuinely ambiguous between them; there fusion never lost
                // R@5 and gained MRR on both halves. When they agree more,
                // the pruned stem-only ranking is kept untouched.
                let ov5 = (0..ndoc)
                    .filter(|&d| rank3[d] < 5 && rank0[d] < 5).count();
                if ov5 > 1 && tune.fuse_gate {
                    let mut keep: Vec<(usize, usize)> = (0..ndoc)
                        .filter(|&d| rank3[d] != usize::MAX)
                        .map(|d| (rank3[d], d)).collect();
                    keep.sort_unstable();
                    for (doc_rank, (_, doc)) in keep.into_iter().enumerate() {
                        out.lexical_any = true;
                        out.adds.push((((si as u64) << 32) | (sec_of[doc] as u64),
                            w_section / (60.0 + doc_rank as f64), 1u8));
                    }
                } else {
                    let mut fused: Vec<(usize, f64)> = (0..ndoc)
                        .filter(|&d| rank3[d] != usize::MAX || rank0[d] != usize::MAX)
                        .map(|d| {
                            let mut s = 0.0;
                            if rank3[d] != usize::MAX { s += 1.0 / (60.0 + rank3[d] as f64); }
                            if rank0[d] != usize::MAX { s += w0 / (60.0 + rank0[d] as f64); }
                            (d, s)
                        })
                        .collect();
                    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    for (doc_rank, (doc, _)) in fused.iter().enumerate() {
                        out.lexical_any = true;
                        out.adds.push((((si as u64) << 32) | (sec_of[*doc] as u64),
                            w_section / (60.0 + doc_rank as f64), 1u8));
                    }
                }
            }
        }
        // trigram (pending; abstention gate applied by caller)
        let th = trigram_rank_scores(sh, sparse, 20);
        for (rank, (tid, dot)) in th.iter().enumerate() {
            let sec = sh.tiles[*tid as usize].section;
            if matches!(sec) { out.trigram.push((((si as u64) << 32) | sec as u64, rank, *dot)); }
        }
        // exact
        if !case_resolved.is_empty() {
            let ex = exact_rank(sh, case_resolved, 20, &mut scr);
            for (rank, sid) in ex.iter().enumerate() {
                let sec = sh.segs[*sid as usize].section;
                if matches!(sec) { out.lexical_any = true; add!(sec, rank, 4u8); }
            }
        }
        // field
        let fr = field_rank(sh, expanded, 20, &mut scr);
        for (rank, sec) in fr.iter().enumerate() {
            if matches!(*sec as usize) { out.lexical_any = true; add!(*sec as usize, rank, 8u8); }
        }
        // dates
        if !dates.is_empty() {
            let dr = date_rank(sh, dates, 20, &mut scr);
            for (rank, sid) in dr.iter().enumerate() {
                let sec = sh.segs[*sid as usize].section;
                if matches!(sec) { out.lexical_any = true; add!(sec, rank, 16u8); }
            }
        }
        // learned
        if let (Some(model), Some(q)) = (&self.learned, learned_q) {
            if sh.learned_keys.len() == sh.sections.len() && !sh.learned_keys.is_empty() {
                let mut sc: Vec<(usize, f32)> = Vec::new();
                for (sec_idx, key) in sh.learned_keys.iter().enumerate() {
                    let s = model.score_vec(q, key);
                    if s >= model.threshold { sc.push((sec_idx, s)); }
                }
                sc.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                sc.truncate(20);
                for (rank, (sec, _)) in sc.iter().enumerate() {
                    if matches!(*sec) { out.learned_any = true; add!(*sec, rank, 32u8); }
                }
            }
        }
        out
    }

    pub fn search_scoped(&self, query: &str, k: usize, scope: &QueryScope, max_shards: usize) -> Vec<Hit> {
        self.search_scoped_tuned(query, k, scope, max_shards, Tuning::from_env())
    }

    fn search_scoped_tuned(&self, query: &str, k: usize, scope: &QueryScope,
                           max_shards: usize, tune: Tuning) -> Vec<Hit> {
        if k == 0 || query.trim().is_empty() { return Vec::new(); }
        let mut terms = TermCache::new(&self.vocab);
        match self.prepare_search(query, scope, max_shards, &mut terms, tune) {
            Some(p) => self.run_prepared(&p, k, None),
            None => Vec::new(),
        }
    }

    /// Search many queries against one loaded archive in one call.
    ///
    /// Every query keeps its own text and scope, so document/owner isolation
    /// is exactly what a single search would enforce.  What is shared is the
    /// work that does not depend on the query: vocabulary id resolution and,
    /// per shard, the document-frequency scan over the union of every query's
    /// expanded terms.  A plan issues several subqueries that share most of
    /// their subject terms, so the shared scan is where the batch wins.
    /// Returns one hit list per input query, in input order.
    pub fn search_batch(&self, queries: &[Query], k: usize, max_shards: usize) -> Vec<Vec<Hit>> {
        let ks = vec![k; queries.len()];
        let shards = vec![max_shards; queries.len()];
        self.search_batch_with(queries, &ks, &shards)
    }

    /// `search_batch` with a k and a shard cap per query: the daemon op lets
    /// each subquery carry its own k (a plan widens one operand's window
    /// without widening the others), and an older single-k request keeps
    /// working through the uniform wrapper above.
    pub fn search_batch_with(&self, queries: &[Query], ks: &[usize],
                             max_shards: &[usize]) -> Vec<Vec<Hit>> {
        self.search_batch_with_tuned(queries, ks, max_shards, &Tuning::from_env())
    }

    pub(crate) fn search_batch_with_tuned(&self, queries: &[Query], ks: &[usize],
                             max_shards: &[usize], tune: &Tuning) -> Vec<Vec<Hit>> {
        if queries.is_empty() { return Vec::new(); }
        let k_at = |i: usize| ks.get(i).copied().unwrap_or(10);
        let shards_at = |i: usize| max_shards.get(i).copied().unwrap_or(usize::MAX);
        if queries.iter().enumerate().all(|(i, _)| k_at(i) == 0) {
            return vec![Vec::new(); queries.len()];
        }
        let mut terms = TermCache::new(&self.vocab);
        let preps: Vec<Option<Prepared>> = queries.iter().enumerate()
            .map(|(i, q)| self.prepare_search(&q.text, &q.scope, shards_at(i), &mut terms, *tune))
            .collect();
        // Union of the resolved term ids across the batch: one postings walk
        // per (shard, term) instead of one per (query, shard, term).
        let mut union: Vec<u32> = Vec::new();
        let mut union_alt: Vec<u32> = Vec::new();
        for p in preps.iter().flatten() {
            union.extend_from_slice(&p.expanded);
            if let Some(a) = &p.expanded_alt { union_alt.extend_from_slice(a); }
        }
        union.sort_unstable();
        union.dedup();
        union_alt.sort_unstable();
        union_alt.dedup();
        let mut cache = ShardLexCache::default();
        for p in preps.iter().flatten() {
            for &si in &p.shard_ids {
                if !cache.lex.contains_key(&si) {
                    cache.lex.insert(si, self.lex_stats(&[si], &union));
                }
                if !union_alt.is_empty() && !cache.lex_alt.contains_key(&si) {
                    cache.lex_alt.insert(si, self.lex_stats(&[si], &union_alt));
                }
            }
        }
        preps.iter().enumerate().map(|(i, p)| match p {
            Some(p) => self.run_prepared(p, k_at(i), Some(&cache)),
            None => Vec::new(),
        }).collect()
    }

    /// Tokenize, expand, resolve ids and scope one query.
    fn prepare_search(&self, query: &str, scope: &QueryScope, max_shards: usize,
                      terms: &mut TermCache, tune: Tuning) -> Option<Prepared> {
        if query.trim().is_empty() { return None; }
        let (lower_raw, case_raw) = token::tokenize_both(query);
        let expanded: Vec<u32> = expand_terms(&lower_raw, &tune).iter()
            .filter_map(|s| terms.id(s)).collect();
        let expanded_alt: Option<Vec<u32>> = if tune.expand_mode == 4 {
            Some(expand_terms_mode(&lower_raw, 0, tune.variants).iter()
                 .filter_map(|s| terms.id(s)).collect())
        } else { None };
        let mut seen = FastSet::default();
        let case_resolved: Vec<(u32, bool)> = case_raw.iter()
            .filter(|tok| seen.insert((*tok).clone()))
            .filter_map(|s| terms.id(s).map(|id| (id, token_has_upper(s))))
            .collect();
        let date_ids: Vec<u32> = query_dates(query, scope.anchor).iter()
            .filter_map(|d| terms.id(d)).collect();
        let sparse = sparse_query(query.as_bytes());
        let learned_q = self.learned.as_ref().map(|m| m.embed(&lower_raw));
        let mut shard_ids = self.route_terms(max_shards, &expanded,
                                            &case_resolved, &date_ids, &sparse);
        // Resolve the scope once and drop shards with no allowed document
        // before any channel runs: a doc-scoped query stops scoring 15 of 16
        // shards, and per-section checks become one array read.
        let mask = if !scope.doc_ids.is_empty() || !scope.collections.is_empty()
            || !scope.owners.is_empty() || !scope.tags_any.is_empty()
            || scope.after.is_some() || scope.before.is_some() {
            let m = ScopeMask::build(self, scope);
            shard_ids.retain(|&si| m.shards_any.get(si).copied().unwrap_or(false));
            Some(m)
        } else {
            None
        };
        if shard_ids.is_empty() { return None; }
        Some(Prepared { expanded, expanded_alt, case_resolved, date_ids,
                        sparse, learned_q, shard_ids, mask, tuning: tune })
    }

    /// Shard routing over already-resolved query terms.
    fn route_terms(&self, max_shards: usize, expanded: &[u32],
                   case_resolved: &[(u32, bool)], dates: &[u32],
                   sparse: &[(usize, u32)]) -> Vec<usize> {
        if max_shards >= self.nshards { return (0..self.nshards).collect(); }
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for (si, sh) in self.shards.iter().enumerate() {
            let cos = sh.centroid_cos(sparse);
            let mut s = cos as f64 * 2.0;
            if expanded.iter().any(|t| sh.postings.contains_key(t)) { s += 1.0; }
            if case_resolved.iter().any(|(tid, up)| {
                if *up { sh.case_postings.contains_key(tid) }
                else { sh.postings.contains_key(tid) }
            }) { s += 0.5; }
            if expanded.iter().any(|t| sh.field_postings.contains_key(t)) { s += 0.5; }
            if dates.iter().any(|t| sh.date_postings.contains_key(t)) { s += 0.5; }
            scored.push((si, s));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(max_shards.max(1));
        scored.into_iter().map(|(si, _)| si).collect()
    }

    /// Lexical statistics for one shard: from the batch's shared union scan
    /// when present, else computed for this query alone.
    fn cached_lex(&self, shared: Option<&ShardLexCache>, si: usize,
                  terms: &[u32], alt: bool) -> LexStats {
        let hit = shared.and_then(|c| if alt { c.lex_alt.get(&si) } else { c.lex.get(&si) });
        match hit {
            Some(l) => l.filtered(terms),
            None => self.lex_stats(&[si], terms),
        }
    }

    /// Corpus-wide statistics over exactly the shards this query routed to.
    /// One idf and one length norm for the whole query is what makes BM25
    /// scores comparable across shards; per-shard statistics made them not.
    fn global_lex(&self, shared: Option<&ShardLexCache>, shard_ids: &[usize],
                  terms: &[u32], alt: bool) -> LexStats {
        if let Some(c) = shared {
            let parts: Vec<&LexStats> = shard_ids.iter()
                .filter_map(|si| if alt { c.lex_alt.get(si) } else { c.lex.get(si) })
                .collect();
            if parts.len() == shard_ids.len() {
                return LexStats::merged(parts.into_iter(), terms);
            }
        }
        self.lex_stats(shard_ids, terms)
    }

    fn run_prepared(&self, p: &Prepared, k: usize,
                    shared: Option<&ShardLexCache>) -> Vec<Hit> {
        if k == 0 || p.shard_ids.is_empty() { return Vec::new(); }
        let shard_ids = &p.shard_ids;
        let tune = p.tuning;
        let expanded_ids = &p.expanded;
        let expanded_alt_ids = p.expanded_alt.as_deref();
        let case_resolved = &p.case_resolved;
        let date_ids = &p.date_ids;
        let sparse = &p.sparse;
        let learned_q = &p.learned_q;
        let mask = &p.mask;
        // Global statistics are query-wide, so they are computed once here
        // (or merged from the batch's per-shard cache) and then reused by
        // every shard instead of each shard weighting itself.
        let global_lex: Option<(LexStats, Option<LexStats>)> = if tune.global_fusion {
            Some((
                self.global_lex(shared, shard_ids, expanded_ids, false),
                expanded_alt_ids.map(|alt| self.global_lex(shared, shard_ids, alt, true)),
            ))
        } else {
            None
        };
        // Per-shard channel work, optionally parallel over shards with
        // scoped threads. Small archives stay serial: thread spawn
        // overhead would dominate the ~50us queries there.
        const PAR_MIN_WORK: usize = 3000;
        let work: usize = shard_ids.iter().map(|&si| self.shards[si].tiles.len() + self.shards[si].segs.len()).sum();
        let mut outs: Vec<ShardSearchOut> = Vec::with_capacity(shard_ids.len());
        let workers = par_workers(4);
        if work >= PAR_MIN_WORK && workers > 1 && shard_ids.len() > 1 {
            // stride partition for balance across uneven shards
            let groups: Vec<Vec<usize>> = (0..workers).map(|w: usize| {
                shard_ids.iter().copied().enumerate()
                    .filter(|(i, _)| i % workers == w).map(|(_, si)| si).collect::<Vec<usize>>()
            }).filter(|g: &Vec<usize>| !g.is_empty()).collect();
            std::thread::scope(|scope_h| {
                let mut handles = Vec::with_capacity(groups.len());
                for g in &groups {
                    let expanded = expanded_ids;
                    let expanded_alt = expanded_alt_ids;
                    let case_unique = case_resolved;
                    let dates = date_ids;
                    let sparse = sparse;
                    let learned_q = learned_q;
                    let mask_ref = mask.as_ref();
                    let global_ref = global_lex.as_ref();
                    let tune_ref = &tune;
                    handles.push(scope_h.spawn(move || {
                        g.iter().map(|&si| {
                            match global_ref {
                                Some((lex, lex_alt)) => self.shard_search_lexed(
                                    si, expanded, expanded_alt, case_unique, dates, sparse,
                                    learned_q, mask_ref, lex, lex_alt.as_ref(), tune_ref),
                                None => {
                                    let lex = self.cached_lex(shared, si, expanded, false);
                                    let lex_alt = expanded_alt.map(|alt| self.cached_lex(shared, si, alt, true));
                                    self.shard_search_lexed(si, expanded, expanded_alt, case_unique, dates, sparse,
                                                            learned_q, mask_ref, &lex, lex_alt.as_ref(), tune_ref)
                                }
                            }
                        }).collect::<Vec<_>>()
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(mut v) => outs.append(&mut v),
                        Err(_) => { /* a failed worker loses its shards; merge rest */ }
                    }
                }
            });
            outs.sort_by_key(|o| o.si);
        } else {
            for &si in shard_ids {
                match &global_lex {
                    Some((lex, lex_alt)) => outs.push(self.shard_search_lexed(
                        si, expanded_ids, expanded_alt_ids, case_resolved, date_ids, sparse,
                        learned_q, mask.as_ref(), lex, lex_alt.as_ref(), &tune)),
                    None => {
                        let lex = self.cached_lex(shared, si, expanded_ids, false);
                        let lex_alt = expanded_alt_ids.map(|alt| self.cached_lex(shared, si, alt, true));
                        outs.push(self.shard_search_lexed(si, expanded_ids, expanded_alt_ids,
                                                          case_resolved, date_ids, sparse, learned_q,
                                                          mask.as_ref(), &lex, lex_alt.as_ref(), &tune));
                    }
                }
            }
        }
        // fusion keys are packed (shard << 32 | section); channel bits:
        // 1 bm25, 2 trigram, 4 exact, 8 field, 16 date, 32 learned
        let mut scores: FastMap<u64, (f64, u8)> = FastMap::default();
        scores.reserve(256);
        // trigram hits are held back until we know whether any lexical
        // (or learned) channel fired: trigram-only results must clear a
        // higher bar, else hash collisions at scale produce false hits.
        let mut pending_trigram: Vec<(u64, usize, u32)> = Vec::new();
        let mut lexical_any = false;
        let mut learned_any = false;
        let mut bm25: FastMap<u64, f64> = FastMap::default();
        for out in &outs {
            lexical_any |= out.lexical_any;
            learned_any |= out.learned_any;
            for &(key, delta, bit) in &out.adds {
                let e = scores.entry(key).or_insert((0.0, 0));
                e.0 += delta;
                e.1 |= bit;
            }
            for &(key, s) in &out.bm25 {
                let e = bm25.entry(key).or_insert(f64::NEG_INFINITY);
                if s > *e { *e = s; }
            }
            pending_trigram.extend(out.trigram.iter().copied());
        }
        // Score fusion keeps the RRF scale of the channel it replaces: the
        // best BM25 document of the query weighs what a rank-1 RRF entry did
        // (W_SECTION/60), so the auxiliary channels keep their calibrated
        // relative weight. The scaling is monotone, so it cannot change the
        // BM25 order itself.
        if !bm25.is_empty() {
            let max = bm25.values().copied().fold(f64::NEG_INFINITY, f64::max);
            let scale = if max > 0.0 { (tune.w_section / 60.0) / max } else { 1.0 };
            for (key, s) in bm25 {
                let e = scores.entry(key).or_insert((0.0, 0));
                e.0 += s.max(0.0) * scale;
                e.1 |= 1u8;
            }
        }
        {
            let tri_threshold = (0.35f32 * 127.0 * 127.0).ceil() as u32;
            let max_dot = pending_trigram.iter().map(|x| x.2).max().unwrap_or(0);
            if lexical_any || learned_any || max_dot >= tri_threshold {
                for (key, rank, _) in pending_trigram {
                    let e = scores.entry(key).or_insert((0.0, 0));
                    e.0 += 1.0 / (60.0 + rank as f64);
                    e.1 |= 2u8;
                }
            }
        }
        // cache tie-break keys in the sort vector (no shard/doc chasing
        // or string clones inside the comparator)
        let mut order: Vec<(u64, f64, u8, &str, u64)> = scores.into_iter().map(|(key, (score, bits))| {
            let sec = &self.shards[(key >> 32) as usize].sections[(key & 0xffff_ffff) as usize];
            let doc_id = self.shards[(key >> 32) as usize].docs[sec.doc].id.as_str();
            (key, score, bits, doc_id, sec.start)
        }).collect();
        order.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| (a.3, a.4).cmp(&(b.3, b.4)))
        });
        order.truncate(k);
        const CHAN_NAMES: [(u8, &str); 6] = [(1, "bm25"), (2, "trigram"), (4, "exact"), (8, "field"), (16, "date"), (32, "learned")];
        order.into_iter().map(|(key, score, bits, _doc_id, _start)| {
            let si = (key >> 32) as usize;
            let sec_idx = (key & 0xffff_ffff) as usize;
            let sec = &self.shards[si].sections[sec_idx];
            let doc = &self.shards[si].docs[sec.doc];
            Hit {
                source: SourceRef { doc_id: doc.id.clone(), version: doc.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() },
                score,
                channels: CHAN_NAMES.iter().filter(|(b, _)| bits & b != 0).map(|(_, n)| n.to_string()).collect(),
            }
        }).collect()
    }


}
