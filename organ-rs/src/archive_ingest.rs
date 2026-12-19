use super::*;

impl Archive {
    pub(crate) fn finish_preps(&mut self, preps: Vec<Prep>, mut results: Vec<Option<DocMeta>>) -> Result<Vec<DocMeta>> {
        if preps.is_empty() {
            return Ok(results.into_iter().map(|r| r.unwrap()).collect());
        }
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        let workers = par_workers(16).min(preps.len());
        let mut affected: Vec<(usize, usize, usize)> = Vec::new();
        let mut failed: Option<String> = None;
        if workers > 1 {
            let groups: Vec<Vec<usize>> = (0..workers).map(|w| {
                (0..preps.len()).filter(|i| i % workers == w).collect::<Vec<usize>>()
            }).filter(|g| !g.is_empty()).collect();
            let (tx, rx) = std::sync::mpsc::channel::<std::result::Result<(usize, DocMeta, Shard, Vec<String>), String>>();
            std::thread::scope(|scope_h| {
                for g in &groups {
                    let txc = tx.clone();
                    let preps_ref = &preps;
                    let docs_dir = self.root.join(DOCS_DIR);
                    scope_h.spawn(move || {
                        for &pi in g {
                            let built: std::result::Result<(usize, DocMeta, Shard, Vec<String>), String> = (|| {
                                let pr = &preps_ref[pi];
                                let dest = docs_dir.join(format!("{}.v{}.bin", pr.id, pr.version));
                                let (len, fp) = match &pr.src {
                                    PrepSource::Path(src) => copy_stream(src, &dest).map_err(|e| e.to_string())?,
                                    PrepSource::Bytes(data) => {
                                        std::fs::write(&dest, data).map_err(|e| e.to_string())?;
                                        (data.len() as u64, fnv_hash(data))
                                    }
                                };
                                let mut meta = DocMeta::new(pr.id.clone(), pr.version, len, fp);
                                meta.collection = sanitize_field(&pr.meta_opts.collection);
                                meta.owner = sanitize_field(&pr.meta_opts.owner);
                                meta.tags = sanitize_tags(&pr.meta_opts.tags);
                                let mut frag = Shard::default();
                                frag.docs.push(meta.clone());
                                let mut lvocab = Vocab::default();
                                let mut f = File::open(&dest).map_err(|e| e.to_string())?;
                                frag.index_stream(0, &mut f, &mut lvocab).map_err(|e| e.to_string())?;
                                Ok((pi, meta, frag, lvocab.terms))
                            })();
                            if txc.send(built).is_err() { break; }
                        }
                    });
                }
                let mut received = 0usize;
                while received < preps.len() {
                    match rx.recv() {
                        Ok(Ok((pi, meta, frag, fterms))) => {
                            received += 1;
                            self.versions.insert((meta.id.clone(), meta.version), meta.clone());
                            self.note_version(&meta.id, meta.version);
                            results[preps[pi].idx] = Some(meta.clone());
                            self.absorb_fragment(meta, &frag, &fterms, &mut affected);
                        }
                        Ok(Err(e)) => {
                            received += 1;
                            if failed.is_none() { failed = Some(e); }
                        }
                        Err(_) => break,
                    }
                }
            });
        } else {
            for pr in preps.iter() {
                let dest = self.doc_path(&pr.id, pr.version);
                let (len, fp) = match &pr.src {
                    PrepSource::Path(src) => copy_stream(src, &dest)?,
                    PrepSource::Bytes(data) => {
                        std::fs::write(&dest, data)?;
                        (data.len() as u64, fnv_hash(data))
                    }
                };
                let mut meta = DocMeta::new(pr.id.clone(), pr.version, len, fp);
                meta.collection = sanitize_field(&pr.meta_opts.collection);
                meta.owner = sanitize_field(&pr.meta_opts.owner);
                meta.tags = sanitize_tags(&pr.meta_opts.tags);
                let mut frag = Shard::default();
                frag.docs.push(meta.clone());
                let mut lvocab = Vocab::default();
                let mut f = File::open(&dest)?;
                frag.index_stream(0, &mut f, &mut lvocab)?;
                self.versions.insert((meta.id.clone(), meta.version), meta.clone());
                self.note_version(&meta.id, meta.version);
                results[pr.idx] = Some(meta.clone());
                self.absorb_fragment(meta, &frag, &lvocab.terms, &mut affected);
            }
        }
        self.finalize_affected(affected)?;
        if let Some(e) = failed { return Err(msg(e)); }
        Ok(results.into_iter().map(|r| r.expect("ingest slot filled")).collect())
    }

    /// Bulk-ingest text files. Brand-new doc ids are indexed in parallel
    /// (per-doc fragments built on worker threads, merged serially in
    /// input order); replacements, duplicate ids in the batch, or a
    /// single item fall back to the serial ingest_with path.
    pub fn ingest_many(&mut self, items: &[IngestItem]) -> Result<Vec<DocMeta>> {
        if items.len() <= 1 {
            let mut out = Vec::new();
            for it in items { out.push(self.ingest_with(&it.path, it.doc_id.as_deref(), &it.opts)?); }
            return Ok(out);
        }
        // Prep defined at module level (shared with ingest_blobs)
        let mut results: Vec<Option<DocMeta>> = vec![None; items.len()];
        // parallel fingerprint pass (dedup needs content hashes; the
        // reads are page-cache hot by the time workers re-read them)
        let fps: Vec<(u64, u64)> = {
            let workers = par_workers(16).min(items.len());
            let mut fps = vec![(0u64, 0u64); items.len()];
            if workers > 1 && items.len() > 8 {
                let groups: Vec<Vec<usize>> = (0..workers).map(|w| {
                    (0..items.len()).filter(|i| i % workers == w).collect::<Vec<usize>>()
                }).filter(|g| !g.is_empty()).collect();
                let mut failed: Option<String> = None;
                std::thread::scope(|scope_h| {
                    let mut handles = Vec::new();
                    for g in &groups {
                        let items_ref = items;
                        handles.push(scope_h.spawn(move || -> std::result::Result<Vec<(usize, u64, u64)>, String> {
                            let mut out = Vec::with_capacity(g.len());
                            for &i in g {
                                let (n, h) = fingerprint_of(&items_ref[i].path).map_err(|e| e.to_string())?;
                                out.push((i, n, h));
                            }
                            Ok(out)
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(Ok(v)) => for (i, n, hh) in v { fps[i] = (n, hh); },
                            Ok(Err(e)) => { if failed.is_none() { failed = Some(e); } }
                            Err(_) => { if failed.is_none() { failed = Some("fingerprint worker panicked".into()); } }
                        }
                    }
                });
                if let Some(e) = failed { return Err(msg(e)); }
            } else {
                for (i, it) in items.iter().enumerate() {
                    fps[i] = fingerprint_of(&it.path)?;
                }
            }
            fps
        };
        let mut preps: Vec<Prep> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut fallback_serial = false;
        for (idx, it) in items.iter().enumerate() {
            let raw = it.doc_id.clone().unwrap_or_else(|| {
                it.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "doc".into())
            });
            let id = slugify(&raw);
            let (n, h) = fps[idx];
            let dedup = self.latest_of(&id)
                .filter(|m| m.len == n && m.fingerprint == h && m.kind == KIND_TEXT
                    && m.collection == sanitize_field(&it.opts.collection)
                    && m.owner == sanitize_field(&it.opts.owner)
                    && m.tags == sanitize_tags(&it.opts.tags))
                .cloned();
            if let Some(meta) = dedup {
                results[idx] = Some(meta);
                continue;
            }
            if self.latest.contains_key(&id) {
                fallback_serial = true;
            }
            if !seen_ids.insert(id.clone()) {
                fallback_serial = true;
            }
            let version = self.next_version(&id);
            preps.push(Prep { idx, id, version, meta_opts: it.opts.clone(), src: PrepSource::Path(it.path.clone()) });
        }
        if fallback_serial {
            let mut out: Vec<DocMeta> = Vec::with_capacity(items.len());
            for it in items { out.push(self.ingest_with(&it.path, it.doc_id.as_deref(), &it.opts)?); }
            return Ok(out);
        }
        self.finish_preps(preps, results)
    }

    /// Bulk-ingest in-memory text blobs (decoded formats from the
    /// Python layer). Same parallel/dedup semantics as ingest_many.
    pub fn ingest_blobs(&mut self, mut items: Vec<IngestBlob>) -> Result<Vec<DocMeta>> {
        let mut results: Vec<Option<DocMeta>> = vec![None; items.len()];
        let mut preps: Vec<Prep> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut fallback_serial = false;
        for (idx, it) in items.iter().enumerate() {
            let id = slugify(&it.doc_id);
            let (n, h) = (it.data.len() as u64, fnv_hash(&it.data));
            let dedup = self.latest_of(&id)
                .filter(|m| m.len == n && m.fingerprint == h && m.kind == KIND_TEXT
                    && m.collection == sanitize_field(&it.opts.collection)
                    && m.owner == sanitize_field(&it.opts.owner)
                    && m.tags == sanitize_tags(&it.opts.tags))
                .cloned();
            if let Some(meta) = dedup {
                results[idx] = Some(meta);
                continue;
            }
            if self.latest.contains_key(&id) {
                fallback_serial = true;
            }
            if !seen_ids.insert(id.clone()) {
                fallback_serial = true;
            }
            let version = self.next_version(&id);
            preps.push(Prep { idx, id, version, meta_opts: it.opts.clone(), src: PrepSource::Bytes(Vec::new()) });
        }
        if fallback_serial || items.len() <= 1 {
            let mut out: Vec<DocMeta> = Vec::with_capacity(items.len());
            let tmpdir = self.root.join(".ingest_tmp");
            std::fs::create_dir_all(&tmpdir)?;
            for it in &items {
                let tmp = tmpdir.join(format!("{}.bin", slugify(&it.doc_id)));
                std::fs::write(&tmp, &it.data)?;
                let m = self.ingest_with(&tmp, Some(&it.doc_id), &it.opts)?;
                let _ = std::fs::remove_file(&tmp);
                out.push(m);
            }
            return Ok(out);
        }
        // move blob data into preps (items consumed by index)
        for (pi, pr) in preps.iter_mut().enumerate() {
            let _ = pi;
            pr.src = PrepSource::Bytes(std::mem::take(&mut items[pr.idx].data));
        }
        self.finish_preps(preps, results)
    }

    /// All sections of latest text documents, as SourceRefs sorted by
    /// (doc_id, start). The unit the Python consumer cites/fetches.
    pub fn sections(&self) -> Vec<SourceRef> {
        let mut out = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                out.push(SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() });
            }
        }
        out.sort_by(|a, b| a.doc_id.cmp(&b.doc_id).then(a.start.cmp(&b.start)));
        out
    }

    /// Generation of the stem map: (vocab epoch, vocab length). Any appended
    /// term changes the length; a vocabulary rewrite changes the epoch.
    pub(crate) fn stem_gen(&self) -> (u64, usize) {
        (self.vocab_epoch.load(std::sync::atomic::Ordering::Relaxed), self.vocab.len())
    }

    /// Sections with their persisted metadata (turn, speaker, date range),
    /// sorted like `sections`. The consumer reads turns from here instead of
    /// re-parsing markdown per query.
    pub fn section_meta(&self) -> Vec<SectionMeta> {
        let mut out = Vec::new();
        for sh in &self.shards {
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                out.push(SectionMeta { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone(),
                    turn: sec.turn, speaker: sec.speaker.clone(),
                    date_min: sec.date_min, date_max: sec.date_max });
            }
        }
        out.sort_by(|a, b| a.doc_id.cmp(&b.doc_id).then(a.start.cmp(&b.start)));
        out
    }

    pub(crate) fn py_stem_index(&self) -> std::sync::Arc<StemIndex> {
        let gen = self.stem_gen();
        if let Ok(g) = self.py_stem_index.read() {
            if let Some((cached, m)) = g.as_ref() {
                if *cached == gen {
                    return m.clone();
                }
            }
        }
        let mut m: FastMap<String, Vec<u32>> = FastMap::default();
        for (id, term) in self.vocab.terms.iter().enumerate() {
            // Synthetic multilingual keys ("@n:1234.56", "@p:elec") are
            // matching aids, not words: the span-join stem map must not
            // bucket them under their first five characters.
            if term.starts_with('@') { continue; }
            let mut stems_here = vec![token::py_token_stem(term)];
            if term.contains('_') {
                for part in term.split('_') {
                    if part.chars().count() >= 2 {
                        stems_here.push(token::py_token_stem(part));
                    }
                }
            }
            for s in stems_here {
                m.entry(s).or_default().push(id as u32);
            }
        }
        let arc = std::sync::Arc::new(m);
        if let Ok(mut g) = self.py_stem_index.write() {
            *g = Some((gen, arc.clone()));
        }
        arc
    }


}
