use super::*;

impl Archive {
    pub fn create(root: &Path) -> Result<Archive> { Archive::create_with_shards(root, DEFAULT_SHARDS) }

    pub fn create_with_shards(root: &Path, nshards: usize) -> Result<Archive> {
        std::fs::create_dir_all(root.join(DOCS_DIR))?;
        std::fs::create_dir_all(root.join(INDEX_DIR))?;
        std::fs::create_dir_all(root.join(SHEETS_DIR))?;
        let cfg = root.join(CFG_FILE);
        if !cfg.exists() {
            // The epoch identifies this archive directory across re-creation:
            // a stem-vocabulary delta cache keyed only by term count would
            // serve stale stems after an archive was deleted and rebuilt with
            // a different corpus that happens to reach the same length.
            let epoch = new_epoch();
            std::fs::write(&cfg, format!("shards={}\nepoch={}\n", nshards.max(1), epoch))?;
        }
        let m = root.join(MANIFEST);
        if !m.exists() { File::create(&m)?; }
        Archive::open(root)
    }

    pub fn open(root: &Path) -> Result<Archive> {
        let nshards = read_cfg(root).unwrap_or(DEFAULT_SHARDS).max(1);
        let mut arch = Archive {
            root: root.to_path_buf(), nshards, versions: FastMap::default(),
            latest: FastMap::default(),
            shards: (0..nshards).map(|_| Shard::default()).collect(),
            learned: None, sheets: Vec::new(), defer_save: false, dirty_shards: HashSet::new(),
            vocab: Vocab::default(), vocab_logged: 0,
            py_stem_index: std::sync::RwLock::new(None),
            vocab_epoch: std::sync::atomic::AtomicU64::new(0),
            rounds: std::sync::RwLock::new(None),
            journal: (0..nshards).map(|_| segment::ShardLog::default()).collect(),
            pending: (0..nshards).map(|_| Vec::new()).collect(),
            pending_records: Vec::new(),
            tombstones: HashSet::new(),
            retired_files: Vec::new(),
            journal_dirty: 0,
            salience: std::sync::Mutex::new(salience::Salience::default()),
            consolidation: std::sync::Mutex::new(consolidation::Consolidation::default()),
            events_cache: std::sync::Mutex::new(None),
            ppr: ppr::PprStore::new(ppr::PprConfig::from_env(), nshards),
        };
        arch.read_manifest()?;
        // Replay the append journal over the manifest snapshot. Records are
        // absolute state (a doc row, a base generation), so replay is
        // idempotent even when the snapshot already contains them.
        let replay = segment::read_journal(&arch.root).map_err(msg)?;
        for r in &replay.records {
            match r {
                segment::Record::Doc(m) => {
                    arch.versions.insert((m.id.clone(), m.version), m.clone());
                }
                segment::Record::Del { id, version } => {
                    arch.versions.remove(&(id.clone(), *version));
                }
                segment::Record::Tomb { id, version } => {
                    arch.tombstones.insert((id.clone(), *version));
                }
                segment::Record::Seg { shard, .. } | segment::Record::Base { shard, .. } => {
                    if let Some(sl) = arch.journal.get_mut(*shard as usize) { sl.apply(r); }
                }
            }
        }
        arch.rebuild_latest();
        if replay.valid_len < replay.total_len {
            // A crash mid-append left a torn record: cut it before a later
            // append would hide behind it.
            segment::truncate_journal(&arch.root, replay.valid_len).map_err(msg)?;
        }
        let vocab_path = root.join(VOCAB_FILE);
        if vocab_path.exists() {
            arch.vocab = Vocab::load(&vocab_path)?;
        }
        let (logged, vvalid, vtotal) = segment::read_vocab_log(root).map_err(msg)?;
        if vvalid < vtotal {
            segment::truncate_vocab_log(root, vvalid).map_err(msg)?;
        }
        // Replaying log terms over a snapshot is idempotent: intern returns
        // the existing id for a term the snapshot already holds.
        for t in logged { arch.vocab.intern(&t); }
        arch.vocab_logged = arch.vocab.len();
        let mut force_rebuild_all = false;
        if !vocab_path.exists() && arch.vocab.is_empty() {
            // stale v7 sidecars without their vocab cannot be trusted
            let idx_dir = root.join(INDEX_DIR);
            if idx_dir.exists() {
                if let Ok(rd) = std::fs::read_dir(&idx_dir) {
                    if rd.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".bin")) {
                        force_rebuild_all = true;
                    }
                }
            }
        }
        let lp = root.join(LEARNED_FILE);
        if lp.exists() {
            arch.learned = Some(learned::LearnedModel::load(&lp).map_err(msg)?);
        }
        // validate doc files exist with right length (cheap stat per doc)
        for meta in arch.latest_docs() {
            let p = arch.doc_path(&meta.id, meta.version);
            match std::fs::metadata(&p) {
                Ok(md) if md.len() == meta.len => {}
                Ok(md) => return Err(msg(format!("archive document {} size {} != manifest {}", p.display(), md.len(), meta.len))),
                Err(e) => return Err(msg(format!("archive document {} missing/unreadable ({}): {e}", p.display(), meta.id))),
            }
        }
        // group the latest docs by shard once instead of re-sorting the whole
        // latest set for every shard
        let mut expected: Vec<Vec<DocMeta>> = (0..nshards).map(|_| Vec::new()).collect();
        for meta in arch.latest_docs() {
            let si = arch.shard_of(&meta.id);
            expected[si].push(meta);
        }
        let exp_fps: Vec<u64> = expected.iter().map(|docs| docset_fp(docs)).collect();
        let mut rebuilt: Vec<usize> = Vec::new();
        for si in 0..nshards {
            let mut loaded = Shard::default();
            let sl = arch.journal[si].clone();
            if let Some(file) = &sl.base_file {
                let path = segment::segment_dir(&arch.root, si).join(file);
                if let Ok(b) = std::fs::read(&path) {
                    if let Ok((sh, _, _)) = load_shard_bytes(&b) { loaded = sh; }
                }
            } else if !force_rebuild_all {
                // pre-segment archive: shard-NN.bin is base generation 0
                if let Ok((sh, _m, d)) = load_shard(&arch.root, si) {
                    if d == exp_fps[si] && docset_fp(&sh.docs) == exp_fps[si] {
                        loaded = sh;
                    } else if !sh.docs.is_empty() {
                        // A stale base is still history: segments may follow it.
                        // Whether the live set is complete is checked below.
                        loaded = sh;
                    }
                }
            }
            arch.shards[si] = loaded;
            let mut need_rebuild = force_rebuild_all;
            for seg in sl.segments.iter() {
                if seg.last_seq <= sl.base_gen { continue; }
                let path = segment::segment_dir(&arch.root, si).join(&seg.file);
                match segment::SegmentRun::read(&path) {
                    Ok(run) if run.shard as usize == si => {
                        for f in &run.frags { arch.apply_fragment(si, f); }
                    }
                    _ => { need_rebuild = true; }
                }
            }
            arch.mark_dead(si);
            if !need_rebuild && !arch.shard_matches(si, &expected[si]) { need_rebuild = true; }
            if need_rebuild {
                arch.rebuild_shard_live(si)?;
                rebuilt.push(si);
            }
            // avgdl is derived from seg_len, which a base snapshot stores
            // only implicitly: after replaying fragments it must be recomputed
            // or BM25 ranks on the default 1.0 length prior.
            arch.shards[si].compute_avgdl();
            arch.shards[si].compute_norms();
        }
        // Learned keys are not carried in fragments (they depend on the
        // optional model), so a shard that replayed segments gets them
        // recomputed once at open when the model is present.
        if arch.learned.is_some() {
            for si in 0..nshards {
                if arch.journal[si].segments.iter().any(|g| g.last_seq > arch.journal[si].base_gen) {
                    arch.compute_learned_keys(si)?;
                }
            }
        }
        // Base snapshots are written before one checkpoint: a crash before the
        // checkpoint leaves the old journal replaying over the old base.
        for &si in &rebuilt { arch.persist_base_file(si)?; }
        if !rebuilt.is_empty() { arch.checkpoint()?; }
        let mut compacted = false;
        for si in 0..nshards { compacted |= arch.maybe_compact(si)?; }
        if compacted { arch.checkpoint()?; }
        arch.cleanup_orphans();
        arch.load_sheets()?;
        // Salience is a rebuildable sidecar: load it after the shards so rows
        // for documents that left the archive can be dropped on the spot.
        {
            let live: HashSet<String> = arch.latest.keys().cloned().collect();
            let mut sal = salience::Salience::open(&arch.root, &live);
            sal.maybe_save(salience::now_unix(), 0);
            arch.salience = std::sync::Mutex::new(sal);
            let mut con = consolidation::Consolidation::open(&arch.root, &live);
            con.maybe_save(consolidation::now_unix(), 0);
            arch.consolidation = std::sync::Mutex::new(con);
        }
        Ok(arch)
    }

    pub fn shard_count(&self) -> usize { self.nshards }
    pub fn shard_of(&self, id: &str) -> usize { (fnv_hash(id.as_bytes()) % self.nshards.max(1) as u64) as usize }

    pub(crate) fn doc_path(&self, id: &str, version: u32) -> PathBuf {
        self.root.join(DOCS_DIR).join(format!("{id}.v{version}.bin"))
    }
    pub(crate) fn shard_path(&self, si: usize) -> PathBuf {
        self.root.join(INDEX_DIR).join(format!("shard-{si:02}.bin"))
    }

    pub(crate) fn manifest_content(&self) -> String {
        let mut metas: Vec<&DocMeta> = self.versions.values().collect();
        metas.sort_by(|a, b| a.id.cmp(&b.id).then(a.version.cmp(&b.version)));
        let mut buf = String::new();
        for m in metas {
            buf.push_str(&format!("1\t{}\t{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\n",
                m.id, m.version, m.len, m.fingerprint,
                sanitize_field(&m.collection), sanitize_field(&m.owner),
                m.tags.join(","), m.kind));
        }
        buf
    }
    pub(crate) fn manifest_fp(&self) -> u64 { fnv_hash(self.manifest_content().as_bytes()) }

    pub(crate) fn write_manifest(&self) -> Result<()> {
        let tmp = self.root.join("manifest.tsv.tmp");
        std::fs::write(&tmp, self.manifest_content())?;
        std::fs::rename(&tmp, self.root.join(MANIFEST))?;
        Ok(())
    }
    pub(crate) fn read_manifest(&mut self) -> Result<()> {
        let path = self.root.join(MANIFEST);
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        self.versions.clear();
        self.latest.clear();
        for (ln, line) in text.lines().enumerate() {
            if line.is_empty() { continue; }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 5 || f.len() > 9 {
                return Err(msg(format!("manifest line {}: expected 5-9 fields, got {}", ln + 1, f.len())));
            }
            let version: u32 = f[2].parse().map_err(|_| msg(format!("manifest line {}: bad version", ln + 1)))?;
            let len: u64 = f[3].parse().map_err(|_| msg(format!("manifest line {}: bad length", ln + 1)))?;
            let fingerprint = u64::from_str_radix(f[4], 16)
                .map_err(|_| msg(format!("manifest line {}: bad fingerprint", ln + 1)))?;
            let mut meta = DocMeta::new(f[1].to_string(), version, len, fingerprint);
            if f.len() >= 6 { meta.collection = f[5].to_string(); }
            if f.len() >= 7 { meta.owner = f[6].to_string(); }
            if f.len() >= 8 && !f[7].is_empty() { meta.tags = f[7].split(',').map(|s| s.to_string()).collect(); }
            if f.len() >= 9 { meta.kind = f[8].parse().unwrap_or(KIND_TEXT); }
            self.versions.insert((meta.id.clone(), version), meta);
        }
        self.rebuild_latest();
        Ok(())
    }

    pub(crate) fn rebuild_latest(&mut self) {
        self.latest.clear();
        for (id, version) in self.versions.keys() {
            let slot = self.latest.entry(id.clone()).or_insert(0);
            if *version > *slot { *slot = *version; }
        }
    }

    pub(crate) fn note_version(&mut self, id: &str, version: u32) {
        match self.latest.get_mut(id) {
            Some(slot) if *slot >= version => {}
            Some(slot) => *slot = version,
            None => { self.latest.insert(id.to_string(), version); }
        }
    }

    pub(crate) fn latest_of(&self, id: &str) -> Option<&DocMeta> {
        let version = *self.latest.get(id)?;
        self.versions.get(&(id.to_string(), version))
    }

    pub(crate) fn latest_docs(&self) -> Vec<DocMeta> {
        let mut docs: Vec<DocMeta> = Vec::with_capacity(self.latest.len());
        for (id, version) in &self.latest {
            if let Some(meta) = self.versions.get(&(id.clone(), *version)) {
                docs.push(meta.clone());
            }
        }
        docs.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        docs
    }
    pub fn docs(&self) -> Vec<DocMeta> { self.latest_docs() }

    /// Every stored version of one doc id, newest first. The retrieval index
    /// holds the latest version only, so this is how a query finds out that an
    /// older version is still on record.
    pub fn versions_of(&self, id: &str) -> Vec<DocMeta> {
        let mut v: Vec<DocMeta> = self.versions.iter()
            .filter(|((doc, _), _)| doc == id)
            .map(|(_, m)| m.clone())
            .collect();
        v.sort_unstable_by_key(|a| std::cmp::Reverse(a.version));
        v
    }

    pub(crate) fn expected_shard_docs(&self, si: usize) -> Vec<DocMeta> {
        self.latest_docs().into_iter().filter(|m| self.shard_of(&m.id) == si).collect()
    }

    /// Rebuild one shard in memory from its live documents (the manifest is
    /// the truth): used on open when the persisted state is incomplete and by
    /// compaction to drop tombstoned rows.
    pub(crate) fn rebuild_shard_live(&mut self, si: usize) -> Result<()> {
        let expected = self.expected_shard_docs(si);
        let mut shard = Shard { docs: expected, ..Shard::default() };
        shard.dead = vec![false; shard.docs.len()];
        for di in 0..shard.docs.len() {
            if shard.docs[di].kind != KIND_TEXT { continue; }
            let meta = shard.docs[di].clone();
            let path = self.doc_path(&meta.id, meta.version);
            let mut file = File::open(&path).map_err(|e| msg(format!(
                "archive document {} missing/unreadable ({}): {e}", path.display(), meta.id)))?;
            shard.index_stream(di, &mut file, &mut self.vocab)?;
        }
        shard.compute_avgdl();
        shard.compute_norms();
        shard.compute_centroid_sum();
        self.shards[si] = shard;
        if self.learned.is_some() { self.compute_learned_keys(si)?; }
        Ok(())
    }

    /// Append new vocabulary terms to the log instead of rewriting the whole
    /// vocabulary snapshot per ingest.
    pub(crate) fn save_vocab_delta(&mut self) -> Result<()> {
        if self.vocab.len() == self.vocab_logged { return Ok(()); }
        let terms: Vec<String> = self.vocab.terms[self.vocab_logged..].to_vec();
        segment::append_vocab_log(&self.root, &terms).map_err(msg)?;
        self.vocab_logged = self.vocab.len();
        Ok(())
    }

    /// Write the shard's pending fragments as one immutable segment run and
    /// queue its journal record. The run is durable before the record is.
    pub(crate) fn stage_segment(&mut self, si: usize) -> Result<()> {
        if self.pending[si].is_empty() { return Ok(()); }
        self.save_vocab_delta()?;
        let first = self.journal[si].max_seq + 1;
        let mut frags = std::mem::take(&mut self.pending[si]);
        for (i, f) in frags.iter_mut().enumerate() { f.seq = first + i as u64; }
        let last = first + frags.len() as u64 - 1;
        let run = segment::SegmentRun { shard: si as u32, frags };
        let path = unique_path(&segment::seg_path(&self.root, si, first), "run");
        let (bytes, crc) = run.write_atomic(&path).map_err(msg)?;
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        self.pending_records.push(segment::Record::Seg {
            shard: si as u32, first_seq: first, last_seq: last, file,
            nfrag: run.frags.len() as u32, bytes, crc });
        Ok(())
    }

    /// Append queued records to the journal and fold them into the in-memory
    /// log state. One fsync for the whole batch.
    pub(crate) fn commit_records(&mut self) -> Result<()> {
        if self.pending_records.is_empty() { return Ok(()); }
        let recs = std::mem::take(&mut self.pending_records);
        segment::append_journal(&self.root, &recs).map_err(msg)?;
        for r in &recs {
            if let segment::Record::Seg { shard, .. } | segment::Record::Base { shard, .. } = r {
                if let Some(sl) = self.journal.get_mut(*shard as usize) { sl.apply(r); }
            }
        }
        self.journal_dirty += recs.len();
        Ok(())
    }

    /// Write a full shard snapshot as a new base generation. The BASE record
    /// reaches disk with the next checkpoint; a crash before it leaves the
    /// orphan snapshot ignored and the old journal replaying.
    pub(crate) fn persist_base_file(&mut self, si: usize) -> Result<()> {
        let gen = self.journal[si].max_seq;
        let mfp = self.manifest_fp();
        let dfp = docset_fp(&self.shards[si].docs);
        let buf = serialize_shard(&self.shards[si], mfp, dfp);
        let path = unique_path(&segment::base_path(&self.root, si, gen), "base");
        segment::write_atomic_durable(&path, &buf).map_err(msg)?;
        let crc = fnv_hash(&buf);
        if let Some(old) = self.journal[si].base_file.take() {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(old));
        }
        for seg in std::mem::take(&mut self.journal[si].segments) {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(seg.file));
        }
        self.journal[si].base_gen = gen;
        self.journal[si].base_file = Some(path.file_name().unwrap().to_string_lossy().into_owned());
        self.journal[si].base_crc = crc;
        Ok(())
    }

    /// Rewrite the manifest snapshot and a normalized journal (current base +
    /// pending runs), then drop files the normalized journal no longer names.
    /// Called after every compaction/merge and when the journal grows.
    pub(crate) fn checkpoint(&mut self) -> Result<()> {
        for si in 0..self.nshards { self.stage_segment(si)?; }
        self.commit_records()?;
        self.write_manifest()?;
        let mut recs: Vec<segment::Record> = Vec::new();
        for (si, sl) in self.journal.iter().enumerate() {
            if let Some(file) = &sl.base_file {
                recs.push(segment::Record::Base { shard: si as u32, gen: sl.base_gen,
                    file: file.clone(), crc: sl.base_crc });
            }
            for seg in &sl.segments {
                recs.push(segment::Record::Seg { shard: si as u32,
                    first_seq: seg.first_seq, last_seq: seg.last_seq,
                    file: seg.file.clone(), nfrag: seg.nfrag, bytes: seg.bytes,
                    crc: seg.crc });
            }
        }
        segment::rewrite_journal(&self.root, &recs).map_err(msg)?;
        self.journal_dirty = 0;
        for p in std::mem::take(&mut self.retired_files) { let _ = std::fs::remove_file(p); }
        for si in 0..self.nshards {
            if self.journal[si].base_file.is_some() {
                let _ = std::fs::remove_file(self.shard_path(si));
            }
        }
        Ok(())
    }

    /// Full compaction of one shard: rebuild from live documents and replace
    /// its history with one base generation.
    pub(crate) fn compact_shard(&mut self, si: usize) -> Result<()> {
        self.ppr.invalidate(si);
        self.rebuild_shard_live(si)?;
        self.pending[si].clear();
        self.persist_base_file(si)?;
        Ok(())
    }

    /// Merge the smallest runs of one shard so replay stays bounded without
    /// reindexing anything (fragments are copied verbatim).
    pub(crate) fn merge_segments(&mut self, si: usize) -> Result<()> {
        self.stage_segment(si)?;
        self.commit_records()?;
        if self.journal[si].segments.len() <= SEGMENT_MERGE_MIN { return Ok(()); }
        let mut segs = self.journal[si].segments.clone();
        segs.sort_by_key(|s| s.nfrag);
        let chosen: Vec<segment::SegRec> = segs.into_iter().take(SEGMENT_MERGE_MIN).collect();
        let mut frags = Vec::new();
        for seg in &chosen {
            let run = segment::SegmentRun::read(
                &segment::segment_dir(&self.root, si).join(&seg.file)).map_err(msg)?;
            frags.extend(run.frags);
        }
        frags.sort_by_key(|f| f.seq);
        let first = frags.first().map(|f| f.seq).unwrap_or(1);
        let last = frags.last().map(|f| f.seq).unwrap_or(first);
        let run = segment::SegmentRun { shard: si as u32, frags };
        let path = unique_path(&segment::segment_dir(&self.root, si)
            .join(format!("merge-{first:012}-{last:012}.run")), "merge");
        let (bytes, crc) = run.write_atomic(&path).map_err(msg)?;
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        let sl = &mut self.journal[si];
        sl.segments.retain(|s| !chosen.iter().any(|c| c.file == s.file));
        sl.segments.push(segment::SegRec { first_seq: first, last_seq: last,
            file, nfrag: run.frags.len() as u32, bytes, crc });
        sl.segments.sort_by_key(|s| s.first_seq);
        for seg in chosen {
            self.retired_files.push(segment::segment_dir(&self.root, si).join(seg.file));
        }
        Ok(())
    }

    /// Compact or merge one shard when its policy says so. Returns true when
    /// the journal changed and a checkpoint is due (the caller batches it).
    pub(crate) fn maybe_compact(&mut self, si: usize) -> Result<bool> {
        let sh = &self.shards[si];
        let total = sh.docs.len();
        let dead_ratio = if total == 0 { 0.0 } else { sh.dead_count() as f64 / total as f64 };
        let many_segments = self.journal[si].segments.len() > SEGMENT_MERGE_MIN;
        if dead_ratio >= COMPACT_DEAD_RATIO {
            self.compact_shard(si)?;
            Ok(true)
        } else if many_segments {
            self.merge_segments(si)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub(crate) fn persist_shard(&mut self, si: usize) -> Result<()> {
        // Any shard mutation (new versions, tombstones, merges) makes the
        // cached PPR graph and its sidecar stale: drop the slot now, the
        // sidecar is revalidated by fingerprint on the next PPR query.
        self.ppr.invalidate(si);
        if self.defer_save {
            self.dirty_shards.insert(si);
            Ok(())
        } else {
            self.dirty_shards.remove(&si);
            self.stage_segment(si)?;
            self.commit_records()?;
            if self.maybe_compact(si)? { self.checkpoint()?; }
            Ok(())
        }
    }
    pub fn set_defer_save(&mut self, v: bool) { self.defer_save = v; }
    pub fn flush(&mut self) -> Result<()> {
        let dirty: Vec<usize> = self.dirty_shards.drain().collect();
        let mut merged = false;
        for si in dirty {
            self.stage_segment(si)?;
            merged = true;
        }
        if merged { self.commit_records()?; }
        let mut changed = false;
        for si in 0..self.nshards { changed |= self.maybe_compact(si)?; }
        if changed || self.journal_dirty > JOURNAL_CHECKPOINT_RECORDS { self.checkpoint()?; }
        // The durability point: everything appended since the last flush is
        // on disk before the caller is told the ingest is done.
        segment::sync_journal(&self.root).map_err(msg)?;
        if let Ok(mut sal) = self.salience.lock() {
            sal.flush();
        }
        Ok(())
    }

    pub(crate) fn mark_dead(&mut self, si: usize) {
        let latest = &self.latest;
        let tombstones = &self.tombstones;
        let sh = &mut self.shards[si];
        sh.dead.clear();
        for d in &sh.docs {
            let live = latest.get(&d.id) == Some(&d.version)
                && !tombstones.contains(&(d.id.clone(), d.version));
            sh.dead.push(!live);
        }
    }

    pub(crate) fn shard_matches(&self, si: usize, expected: &[DocMeta]) -> bool {
        let sh = &self.shards[si];
        let mut live: Vec<&DocMeta> = sh.docs.iter().enumerate()
            .filter(|(i, _)| sh.live(*i)).map(|(_, d)| d).collect();
        if live.len() != expected.len() { return false; }
        let mut exp: Vec<&DocMeta> = expected.iter().collect();
        exp.sort_by(|a, b| a.id.cmp(&b.id));
        live.sort_by(|a, b| a.id.cmp(&b.id));
        live.iter().zip(exp.iter()).all(|(a, b)|
            a.id == b.id && a.version == b.version && a.fingerprint == b.fingerprint)
    }

    /// Remove segment/base files no journal record names (orphans from a crash
    /// between a file write and its record, or files retired after a
    /// checkpoint). Only runs after a successful open.
    pub(crate) fn cleanup_orphans(&self) {
        for si in 0..self.nshards {
            let dir = segment::segment_dir(&self.root, si);
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            let mut keep: HashSet<String> = HashSet::new();
            let sl = &self.journal[si];
            if let Some(f) = &sl.base_file { keep.insert(f.clone()); }
            for seg in &sl.segments { keep.insert(seg.file.clone()); }
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if !keep.contains(&name) { let _ = std::fs::remove_file(e.path()); }
            }
        }
    }

    pub(crate) fn compute_learned_keys(&mut self, si: usize) -> Result<()> {
        let model = match &self.learned { None => {
            self.shards[si].learned_keys.clear();
            return Ok(());
        } Some(m) => m.clone() };
        let refs: Vec<SourceRef> = {
            let sh = &self.shards[si];
            sh.sections.iter().map(|sec| {
                let d = &sh.docs[sec.doc];
                SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() }
            }).collect()
        };
        let mut keys = Vec::with_capacity(refs.len());
        for r in &refs {
            let bytes = self.fetch(r)?;
            let text = String::from_utf8_lossy(&bytes);
            keys.push(model.embed(&tokenize(&text)));
        }
        self.shards[si].learned_keys = keys;
        Ok(())
    }

    pub(crate) fn compute_learned_keys_range(&mut self, si: usize, from_sec: usize) -> Result<()> {
        let model = match &self.learned { None => return Ok(()), Some(m) => m.clone() };
        let refs: Vec<SourceRef> = {
            let sh = &self.shards[si];
            sh.sections.iter().skip(from_sec).map(|sec| {
                let d = &sh.docs[sec.doc];
                SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: sec.start, end: sec.end, section: sec.header.clone() }
            }).collect()
        };
        let mut keys = Vec::with_capacity(refs.len());
        for r in &refs {
            let bytes = self.fetch(r)?;
            keys.push(model.embed(&tokenize(&String::from_utf8_lossy(&bytes))));
        }
        let sh = &mut self.shards[si];
        if sh.learned_keys.len() < from_sec { sh.learned_keys.resize(from_sec, [0f32; learned::LDIM]); }
        sh.learned_keys.truncate(from_sec);
        sh.learned_keys.extend(keys);
        Ok(())
    }

    pub(crate) fn load_sheets(&mut self) -> Result<()> {
        let dir = self.root.join(SHEETS_DIR);
        self.sheets.clear();
        if !dir.exists() { return Ok(()); }
        let mut paths: Vec<PathBuf> = Vec::new();
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            if p.extension().map(|x| x == "sheet").unwrap_or(false) { paths.push(p); }
        }
        paths.sort();
        for p in paths {
            let wb = sheet::load_workbook(&p).map_err(msg)?;
            self.sheets.push(wb);
        }
        Ok(())
    }

    pub(crate) fn copy_in(&mut self, src: &Path, id: &str, version: u32) -> Result<(u64, u64)> {
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        copy_stream(src, &self.doc_path(id, version))
    }

    pub(crate) fn next_version(&self, id: &str) -> u32 {
        self.latest.get(id).map(|v| v + 1).unwrap_or(1)
    }

    pub fn ingest(&mut self, src: &Path, doc_id: Option<&str>) -> Result<DocMeta> {
        self.ingest_with(src, doc_id, &IngestOptions::default())
    }

    pub fn ingest_with(&mut self, src: &Path, doc_id: Option<&str>, opts: &IngestOptions) -> Result<DocMeta> {
        let raw_id = doc_id.map(|d| d.to_string()).unwrap_or_else(|| {
            src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "doc".into())
        });
        let id = slugify(&raw_id);
        // dedup: identical content + metadata to the latest version returns
        // it unchanged (repeated consumer ingest of the same paths must not
        // pile up versions)
        {
            let (n, h) = fingerprint_of(src)?;
            if let Some(latest) = self.latest_of(&id) {
                if latest.len == n && latest.fingerprint == h && latest.kind == KIND_TEXT
                    && latest.collection == sanitize_field(&opts.collection)
                    && latest.owner == sanitize_field(&opts.owner)
                    && latest.tags == sanitize_tags(&opts.tags) {
                    return Ok(latest.clone());
                }
            }
        }
        let version = self.next_version(&id);
        let (len, fp) = self.copy_in(src, &id, version)?;
        let mut meta = DocMeta::new(id.clone(), version, len, fp);
        meta.collection = sanitize_field(&opts.collection);
        meta.owner = sanitize_field(&opts.owner);
        meta.tags = sanitize_tags(&opts.tags);
        self.versions.insert((id.clone(), version), meta.clone());
        self.note_version(&id, version);
        self.pending_records.push(segment::Record::Doc(meta.clone()));
        let si = self.shard_of(&id);
        // A replacement tombstones the older versions instead of reindexing
        // the shard: the new version is appended like a new document and the
        // old rows are skipped by every query until compaction drops them.
        self.tombstone_others(si, &id, version);
        let sec_start = self.shards[si].sections.len();
        let tile_start = self.shards[si].tiles.len();
        let mut frag_shard = Shard::default();
        frag_shard.docs.push(meta.clone());
        let mut lvocab = Vocab::default();
        let mut f = File::open(self.doc_path(&id, version))?;
        frag_shard.index_stream(0, &mut f, &mut lvocab)?;
        let frag = self.fragment_of(meta.clone(), &frag_shard, &lvocab.terms);
        self.apply_fragment(si, &frag);
        self.pending[si].push(frag);
        self.shards[si].compute_avgdl();
        self.shards[si].compute_norms();
        self.shards[si].add_tiles_to_centroid(tile_start);
        if self.learned.is_some() {
            self.compute_learned_keys_range(si, sec_start)?;
        }
        self.persist_shard(si)?;
        Ok(meta)
    }

    /// Mark every stored version of `id` except `keep` dead and record
    /// tombstones. Rows stay in the merged shard until compaction.
    pub(crate) fn tombstone_others(&mut self, si: usize, id: &str, keep: u32) {
        let sh = &mut self.shards[si];
        for i in 0..sh.docs.len() {
            if sh.docs[i].id == id && sh.docs[i].version != keep && !sh.dead[i] {
                sh.dead[i] = true;
                let v = sh.docs[i].version;
                self.pending_records.push(segment::Record::Tomb { id: id.to_string(), version: v });
            }
        }
    }

    /// Convert a one-doc fragment shard (as built by `index_stream`) into a
    /// serializable Fragment with archive-global term ids.
    pub(crate) fn fragment_of(&mut self, meta: DocMeta, frag: &Shard, frag_terms: &[String])
        -> segment::Fragment {
        let mut f = segment::Fragment { docs: vec![meta], ..Default::default() };
        for sec in &frag.sections {
            f.sections.push(segment::FragSection { doc: sec.doc as u32,
                start: sec.start, end: sec.end, date_min: sec.date_min,
                date_max: sec.date_max, turn: sec.turn, speaker: sec.speaker.clone(),
                header: sec.header.clone() });
        }
        for t in &frag.tiles { f.tiles.push(t.section as u32); }
        for g in &frag.segs { f.segs.push(g.section as u32); }
        f.seg_len = frag.seg_len.clone();
        f.tile_keys = frag.tile_keys.clone();
        for (lid, list) in &frag.postings {
            f.postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.case_postings {
            f.case_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.date_postings {
            f.date_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        for (lid, list) in &frag.field_postings {
            f.field_postings.push((self.vocab.intern(&frag_terms[*lid as usize]), list.clone()));
        }
        f
    }

    /// Merge one fragment into the in-memory shard (docs, sections, segments,
    /// postings), offsetting local ids by what the shard already holds.
    pub(crate) fn apply_fragment(&mut self, si: usize, f: &segment::Fragment) {
        let sh = &mut self.shards[si];
        let doc_off = sh.docs.len();
        let sec_off = sh.sections.len();
        let seg_off = sh.segs.len() as u32;
        for d in &f.docs { sh.docs.push(d.clone()); sh.dead.push(false); }
        // Learned keys are not carried in fragments (they depend on the
        // optional model). When a model is in use, keep the vector aligned
        // with sections using zeros that open/training recompute; without one
        // the vector stays empty instead of holding dead placeholders.
        let learned_active = !sh.learned_keys.is_empty();
        for s in &f.sections {
            sh.sections.push(Section { doc: s.doc as usize + doc_off, start: s.start,
                end: s.end, header: s.header.clone(), date_min: s.date_min,
                date_max: s.date_max, turn: s.turn, speaker: s.speaker.clone() });
            if learned_active { sh.learned_keys.push([0f32; learned::LDIM]); }
        }
        for t in &f.tiles { sh.tiles.push(TileMeta { section: *t as usize + sec_off }); }
        for g in &f.segs { sh.segs.push(SegMeta { section: *g as usize + sec_off }); }
        sh.seg_len.extend_from_slice(&f.seg_len);
        sh.seg_norm.extend(std::iter::repeat_n(0.0f32, f.seg_len.len()));
        sh.tile_keys.extend_from_slice(&f.tile_keys);
        for (tid, list) in &f.postings {
            sh.postings.entry(*tid).or_default().extend(list.iter().map(|&e| {
                let (sid, tf) = unpack_entry(e);
                pack_entry(sid + seg_off, tf)
            }));
        }
        for (tid, list) in &f.case_postings {
            sh.case_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&sid| sid + seg_off));
        }
        for (tid, list) in &f.date_postings {
            sh.date_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&sid| sid + seg_off));
        }
        for (tid, list) in &f.field_postings {
            sh.field_postings.entry(*tid).or_default()
                .extend(list.iter().map(|&(sec, tf)| (sec + sec_off as u32, tf)));
        }
    }

    /// Merge one prepared doc into a shard and remember it for the next
    /// segment write.
    pub(crate) fn absorb_fragment(&mut self, meta: DocMeta, frag: &Shard, fterms: &[String],
                       affected: &mut Vec<(usize, usize, usize)>) {
        let si = self.shard_of(&meta.id);
        if !affected.iter().any(|(s, _, _)| *s == si) {
            affected.push((si, self.shards[si].tiles.len(), self.shards[si].sections.len()));
        }
        let sf = self.fragment_of(meta.clone(), frag, fterms);
        self.apply_fragment(si, &sf);
        self.pending[si].push(sf);
        self.pending_records.push(segment::Record::Doc(meta));
    }

    pub(crate) fn finalize_affected(&mut self, affected: Vec<(usize, usize, usize)>) -> Result<()> {
        for (si, tiles_before, sections_before) in affected {
            self.shards[si].compute_avgdl();
            self.shards[si].compute_norms();
            self.shards[si].add_tiles_to_centroid(tiles_before);
            if self.learned.is_some() {
                self.compute_learned_keys_range(si, sections_before)?;
            }
            self.persist_shard(si)?;
        }
        Ok(())
    }


}
