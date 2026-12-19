use super::*;

impl Archive {
    /// Owner-scoped salience: counts for ops, no entry text.
    pub fn salience_stats(&self) -> String {
        let sal = match self.salience.lock() {
            Ok(s) => s,
            Err(_) => return "{\"error\":\"salience lock poisoned\"}".to_string(),
        };
        let store = sal.store();
        let mut owners: BTreeMap<&str, usize> = BTreeMap::new();
        let mut pinned = 0usize;
        for rec in store_records(store) {
            *owners.entry(rec.owner.as_str()).or_default() += 1;
            pinned += usize::from(rec.pinned);
        }
        let owners_json: Vec<String> = owners.iter()
            .map(|(o, n)| format!("{}:{}", json_str(o), n)).collect();
        format!(
            "{{\"path\":{},\"records\":{},\"owners\":{{{}}},\"pinned\":{},\"writable\":{},\"error\":{}}}",
            json_str(&sal.path().display().to_string()), store.len(),
            owners_json.join(","), pinned, sal.writable(),
            match sal.last_error() {
                Some(e) => json_str(e),
                None => "null".to_string(),
            })
    }

    /// Sleep-time decay of access evidence (never runs inside a query).
    pub fn salience_decay(&self, now: i64) -> (usize, usize) {
        match self.salience.lock() {
            Ok(mut s) => {
                let out = s.decay_all(now);
                s.maybe_save(now, 0);
                out
            }
            Err(_) => (0, 0),
        }
    }

    /// Rebuild the sidecar from the live sections, keeping access evidence.
    pub fn salience_rebuild(&self) -> usize {
        let mut rows: Vec<(String, String, u64, salience::Prior)> = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                if sh.dead.get(sec.doc).copied().unwrap_or(false) {
                    continue;
                }
                let doc = match sh.docs.get(sec.doc) {
                    Some(d) => d,
                    None => continue,
                };
                rows.push((doc.owner.clone(), doc.id.clone(), sec.start,
                           salience::Prior::from_section(&sec.speaker, &sec.header)));
            }
        }
        match self.salience.lock() {
            Ok(mut s) => {
                let changed = s.rebuild(&rows, salience::now_unix());
                s.flush();
                changed
            }
            Err(_) => 0,
        }
    }

    /// Persist pending access evidence now (daemon shutdown / ops).
    pub fn flush_salience(&self) -> bool {
        match self.salience.lock() {
            Ok(mut s) => s.flush(),
            Err(_) => false,
        }
    }

    /// Compact every shard: rebuild the live documents into one base
    /// generation and drop tombstoned rows. The archive answers the same
    /// queries afterwards; this reclaims space and bounds replay.
    pub fn compact(&mut self) -> Result<()> {
        for si in 0..self.nshards {
            self.compact_shard(si)?;
        }
        self.checkpoint()?;
        // Fold the vocabulary log into its snapshot: ids keep their order, so
        // nothing that references them changes. A crash between the snapshot
        // and the truncation replays duplicate terms idempotently.
        self.vocab.save(&self.root.join(VOCAB_FILE))?;
        if self.root.join(segment::VOCAB_LOG).exists() {
            segment::truncate_vocab_log(&self.root, 0).map_err(msg)?;
        }
        self.vocab_logged = self.vocab.len();
        Ok(())
    }

    pub fn train_learned(&mut self, pairs_path: &Path, epochs: usize, lr: f32) -> Result<learned::TrainReport> {
        let text = std::fs::read_to_string(pairs_path)?;
        let mut pairs: Vec<learned::Pair> = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 6 {
                return Err(msg(format!("{}:{} expected 6 tab fields (query,pos_doc,pos_section,neg_doc,neg_section,grade)", pairs_path.display(), ln + 1)));
            }
            let grade: i32 = f[5].parse().map_err(|_| msg(format!("{}:{} bad grade", pairs_path.display(), ln + 1)))?;
            let resolve = |doc: &str, sec: &str| -> Result<Vec<String>> {
                if doc == "*" || doc.is_empty() { return Ok(Vec::new()); }
                let toks = self.section_tokens(doc, sec)
                    .ok_or_else(|| msg(format!("{}:{} section {doc}#{sec} not found", pairs_path.display(), ln + 1)))?;
                Ok(toks)
            };
            let pos_tokens = resolve(f[1], f[2])?;
            let neg_tokens = resolve(f[3], f[4])?;
            pairs.push(learned::Pair {
                query: f[0].to_string(), pos_doc: f[1].into(), pos_section: f[2].into(),
                neg_doc: f[3].into(), neg_section: f[4].into(), grade,
                q_tokens: tokenize(f[0]), pos_tokens, neg_tokens,
            });
        }
        if pairs.is_empty() { return Err(msg("no training pairs")); }
        let mut model = self.learned.clone().unwrap_or_else(|| learned::LearnedModel::new_seeded(42));
        let report = learned::train(&mut model, &pairs, epochs, lr);
        self.learned = Some(model);
        if let Some(m) = &self.learned {
            m.save(&self.root.join(LEARNED_FILE)).map_err(msg)?;
        }
        // Learned keys are part of the shard snapshot, not of a segment
        // fragment, so training rewrites each shard's base generation.
        for si in 0..self.nshards {
            self.compute_learned_keys(si)?;
            self.persist_base_file(si)?;
        }
        self.checkpoint()?;
        Ok(report)
    }

    pub(crate) fn section_tokens(&self, doc_id: &str, section: &str) -> Option<Vec<String>> {
        let id = if self.versions.keys().any(|(i, _)| i == doc_id) { doc_id.to_string() } else { slugify(doc_id) };
        for sh in &self.shards {
            for (di, d) in sh.docs.iter().enumerate() {
                if d.id != id || !sh.live(di) { continue; }
                for sec in &sh.sections {
                    if sec.doc != di { continue; }
                    if section == "*" || section.is_empty() || sec.header == section {
                        let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                            start: sec.start, end: sec.end, section: sec.header.clone() };
                        let bytes = self.fetch(&r).ok()?;
                        return Some(tokenize(&String::from_utf8_lossy(&bytes)));
                    }
                }
                // fallback: first section of doc when header given but unmatched handled by caller error;
                // here exact-or-*: no section matched
                return None;
            }
        }
        None
    }

    /// Python-compatible stem vocabulary over all indexed tokens
    /// (postings + case + field keys), for consumer stemvocab checks.
    pub fn stem_vocab_py(&self) -> Vec<String> {
        self.stem_vocab_py_since(0).1
    }

    /// Stem vocabulary added since term index `since`, for callers that
    /// cache the set: the vocabulary only grows, so an ingest can transfer
    /// the new stems instead of the whole list. Returns
    /// `(generation, stems, reset)`; `reset` is true when `since` is past the
    /// current generation (a rebuilt archive) and the full set is returned.
    /// The generation is a term count, so it is only meaningful together
    /// with the archive epoch (`Archive::epoch`).
    pub fn stem_vocab_py_since(&self, since: usize) -> (usize, Vec<String>, bool) {
        let gen = self.vocab.len();
        let (from, reset) = if since > gen { (0usize, true) } else { (since, false) };
        let mut set = std::collections::BTreeSet::new();
        for k in &self.vocab.terms[from..] {
            set.insert(token::py_token_stem(k));
        }
        (gen, set.into_iter().collect(), reset)
    }

    /// Identity of this archive directory (empty for pre-epoch archives).
    pub fn epoch(&self) -> String { read_cfg_epoch(&self.root) }

    pub(crate) fn text_defines(bytes: &[u8], name_lower: &str) -> bool {
        let hay: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
        let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let name = name_lower.as_bytes();
        if name.is_empty() {
            return false;
        }
        for kw in [&b"def "[..], &b"class "[..]] {
            let mut start = 0usize;
            while start + kw.len() + name.len() <= hay.len() {
                match hay[start..].windows(kw.len()).position(|w| w == kw) {
                    None => break,
                    Some(pos) => {
                        let i = start + pos;
                        let name_at = i + kw.len();
                        // A keyword with fewer than `name.len()` bytes left
                        // cannot define the name. Every later match starts
                        // further right, so stop this keyword's scan instead
                        // of slicing past the end (the range panic this
                        // guard replaced).
                        let Some(name_end) = name_at.checked_add(name.len())
                            .filter(|end| *end <= hay.len()) else { break };
                        let before_ok = i == 0 || !word(hay[i - 1]);
                        let after_ok = name_end == hay.len() || !word(hay[name_end]);
                        if before_ok
                            && hay[name_at..name_end].eq(name)
                            && after_ok {
                            return true;
                        }
                        start = i + 1;
                    }
                }
            }
        }
        false
    }

    /// Whether every token of `text` is attested in this archive.
    ///
    /// A definition lookup that finds nothing must still tell "not defined
    /// here" from "this identifier is not in the archive at all": only the
    /// second is an abstention, the first may be another language's syntax
    /// that the def/class scan does not parse.
    pub fn has_terms(&self, text: &str) -> bool {
        let toks = tokenize(text);
        !toks.is_empty() && toks.iter().all(|t| {
            self.vocab.get(t).is_some() || self.vocab.get(&stem(t)).is_some()
        })
    }

    /// Find a section defining `name` (`def name(` / `class name` in
    /// lowercased text, mirroring consumer_answer._answer_doc).
    /// BM25 candidates first, then a full section scan fallback.
    pub fn find_definition(&self, name: &str) -> Option<(SourceRef, Vec<u8>)> {
        let lname = name.to_lowercase();
        for hit in self.search(name, 20) {
            if let Ok(bytes) = self.fetch(&hit.source) {
                if Self::text_defines(&bytes, &lname) {
                    return Some((hit.source, bytes));
                }
            }
        }
        for sh in &self.shards {
            for sec in &sh.sections {
                let doc = &sh.docs[sec.doc];
                if doc.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                let r = SourceRef { doc_id: doc.id.clone(), version: doc.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() };
                if let Ok(bytes) = self.fetch(&r) {
                    if Self::text_defines(&bytes, &lname) {
                        return Some((r, bytes));
                    }
                }
            }
        }
        None
    }

    pub fn stats(&self) -> (usize, usize, usize, usize) {
        let docs = self.latest_docs().len();
        let sections: usize = self.shards.iter()
            .map(|s| s.sections.iter().filter(|sec| s.live(sec.doc)).count()).sum();
        let tiles: usize = self.shards.iter().map(|s| s.tiles.len()).sum();
        let key_bytes: usize = self.shards.iter().map(|s| s.tile_keys.len()).sum();
        (docs, sections, tiles, key_bytes)
    }
}

impl Archive {
    /// One sleep-time consolidation pass over the live sections: read bounded
    /// section text, cluster by shared entities, extract dated cards, replace
    /// this archive's card set and persist it atomically. Never called by a
    /// query; the answer path is unchanged until a caller reads the cards.
    pub fn consolidate(&self) -> consolidation::Report {
        self.consolidate_with(true)
    }

    /// `persist=false` is a dry run: the same work and report, no sidecar write.
    pub fn consolidate_with(&self, persist: bool) -> consolidation::Report {
        let t0 = std::time::Instant::now();
        let cfg = consolidation::Config::from_env();
        // (ref, owner, section, speaker, turn, date_min, date_max)
        let mut live: Vec<(SourceRef, String, String, String, u32, u64, u64)> = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                if sh.dead.get(sec.doc).copied().unwrap_or(false) {
                    continue;
                }
                let doc = match sh.docs.get(sec.doc) {
                    Some(d) => d,
                    None => continue,
                };
                live.push((
                    SourceRef { doc_id: doc.id.clone(), version: doc.version,
                                start: sec.start, end: sec.end,
                                section: sec.header.clone() },
                    doc.owner.clone(), sec.header.clone(), sec.speaker.clone(),
                    sec.turn, sec.date_min, sec.date_max));
            }
        }
        // Bound the pass per owner before reading any text: keep the newest
        // sections (date, then id) and count the rest as skipped. This is what
        // keeps a huge archive's sleep pass bounded in memory.
        let mut keep = vec![true; live.len()];
        let mut skipped = 0usize;
        {
            let mut by_owner: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for (i, row) in live.iter().enumerate() {
                by_owner.entry(row.1.as_str()).or_default().push(i);
            }
            for idxs in by_owner.values() {
                if idxs.len() <= cfg.max_items_per_owner {
                    continue;
                }
                let mut order = idxs.clone();
                order.sort_by(|&a, &b| {
                    (live[b].6, live[b].0.doc_id.as_str(), live[b].0.start)
                        .cmp(&(live[a].6, live[a].0.doc_id.as_str(), live[a].0.start))
                });
                for &i in order.iter().skip(cfg.max_items_per_owner) {
                    keep[i] = false;
                    skipped += 1;
                }
            }
        }
        let live: Vec<(SourceRef, String, String, String, u32, u64, u64)> = live
            .into_iter().enumerate().filter(|(i, _)| keep[*i])
            .map(|(_, row)| row).collect();
        // Batched fetch keeps one file handle per document; a bad range falls
        // back to per-ref reads so one corrupt section cannot drop the pass.
        let refs: Vec<SourceRef> = live.iter().map(|row| row.0.clone()).collect();
        let mut texts: Vec<String> = Vec::with_capacity(refs.len());
        for chunk in refs.chunks(256) {
            match self.fetch_many(chunk) {
                Ok(blobs) => texts.append(&mut blobs.iter()
                    .map(|b| bounded_text(b)).collect()),
                Err(_) => {
                    for r in chunk {
                        texts.push(self.fetch(r).map(|b| bounded_text(&b)).unwrap_or_default());
                    }
                }
            }
        }
        let items: Vec<consolidation::Item> = live.into_iter().zip(texts).map(
            |((r, owner, section, speaker, turn, date_min, date_max), text)| {
                consolidation::Item {
                    owner, doc_id: r.doc_id, version: r.version,
                    start: r.start, end: r.end, section, turn, speaker,
                    date_min, date_max, text,
                }
            }).collect();
        let out = consolidation::consolidate_report(&items, &cfg);
        let mut rep = consolidation::Report {
            owners: out.owners, sections: out.sections, duplicates: out.duplicates,
            items_skipped: out.items_skipped + skipped, communities: out.communities,
            cards: out.cards.len(), ..Default::default()
        };
        let built = out.cards.len();
        let mut kept = 0usize;
        if !persist {
            rep.bytes = out.cards.iter().map(|c| c.text.len()).sum();
            rep.kept = built;
            rep.ms = t0.elapsed().as_millis();
            return rep;
        }
        if let Ok(mut con) = self.consolidation.lock() {
            kept = con.replace(out.cards);
            con.flush();
            rep.bytes = con.store().cards("", usize::MAX).iter().map(|c| c.text.len()).sum();
        }
        rep.kept = kept;
        rep.evicted = built.saturating_sub(kept);
        rep.ms = t0.elapsed().as_millis();
        rep
    }

    /// Card sidecar health: counts per owner, bytes, writability, last error.
    pub fn consolidation_stats(&self) -> String {
        match self.consolidation.lock() {
            Ok(c) => c.stats_json(),
            Err(_) => "{\"error\":\"consolidation lock poisoned\"}".to_string(),
        }
    }

    /// Owner-scoped cards as JSON. `owner == ""` returns every owner, capped by
    /// `limit`; a card never cites a document outside its owner.
    pub fn consolidation_cards(&self, owner: &str, limit: usize) -> String {
        match self.consolidation.lock() {
            Ok(c) => c.cards_json(owner, limit),
            Err(_) => "{\"error\":\"consolidation lock poisoned\"}".to_string(),
        }
    }

    /// Persist pending cards now (daemon shutdown / ops).
    pub fn flush_consolidation(&self) -> bool {
        match self.consolidation.lock() {
            Ok(mut c) => c.flush(),
            Err(_) => false,
        }
    }
}

/// Section text for analysis, cut on a char boundary at `TEXT_MAX`.
fn bounded_text(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes).into_owned();
    if text.len() <= consolidation::TEXT_MAX {
        return text;
    }
    let mut cut = consolidation::TEXT_MAX;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    text[..cut].to_string()
}

/// Small accessor so the stats path can walk records without exposing the map.
fn store_records(store: &salience::SalienceStore) -> Vec<&salience::Record> {
    store.records_sorted()
}
