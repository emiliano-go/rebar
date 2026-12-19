use super::*;

impl Archive {
    /// True when every stem (Python token_stem form) co-occurs in at
    /// least one section: candidate sections from the stem with the
    /// fewest sections, verified by fetching and stemming their text.
    ///
    /// Verification mirrors the Python consumer's span rule
    /// (`consumer_text.join_on_record`): text splits into `JOIN_WINDOW`
    /// chunks, each chunk is scanned for ASCII words of two or more
    /// letters, and a word matches a wanted stem under `token::stem_same`
    /// (the trailing-e rule: `leave`/`leav`). The Python rule runs over
    /// spans that include the synthetic `### file (kind)` header line, so
    /// each section is verified with its own header line prepended: a stem
    /// in the document name joins exactly as it did in the Python scan.
    pub fn join_on_record(&self, stems: &[String]) -> bool {
        self.join_spans(stems, None, None)
    }

    /// The consumer's join rule exactly: each span is the synthetic
    /// `### file (kind)` header line followed by the section bytes, split
    /// into `JOIN_WINDOW` chunks aligned to the span start, and `scope`
    /// limits documents to what the caller may cite. With `headers` supplied
    /// the verdict equals `consumer_text.join_on_record` on the same archive,
    /// so the Python span scan (and its cold 3.6 s stem build on the live
    /// archive) is unnecessary. Without headers it is the body-only rule.
    pub fn join_on_record_spans(&self, stems: &[String], headers: &HashMap<String, String>,
                                scope: Option<&HashSet<String>>) -> bool {
        self.join_spans(stems, Some(headers), scope)
    }

    pub(crate) fn join_spans(&self, stems: &[String], headers: Option<&HashMap<String, String>>,
                  scope: Option<&HashSet<String>>) -> bool {
        if stems.is_empty() { return true; }
        let index = self.py_stem_index();
        // Header stems per doc, when the caller supplied the header lines:
        // a stem attested only in a filename is still attested in the span.
        let hdr: FastMap<&str, HashSet<String>> = match headers {
            None => FastMap::default(),
            Some(h) => {
                let mut m: FastMap<&str, HashSet<String>> = FastMap::default();
                for sh in &self.shards {
                    for d in &sh.docs {
                        if let Some(sc) = scope {
                            if !sc.contains(&d.id) { continue; }
                        }
                        let line = h.get(&d.id).map(|s| s.as_str()).unwrap_or("");
                        let mut hs = HashSet::new();
                        scan_words(line.as_bytes(), |w| { hs.insert(w); });
                        m.insert(d.id.as_str(), hs);
                    }
                }
                m
            }
        };
        // Sections grouped by document, built once: a header match makes every
        // section of that document a candidate, and walking all sections per
        // matching document would make the join O(docs x sections).
        let sec_by_doc: Vec<Vec<Vec<u32>>> = self.shards.iter()
            .map(|sh| {
                let mut by: Vec<Vec<u32>> = vec![Vec::new(); sh.docs.len()];
                for (seci, sec) in sh.sections.iter().enumerate() {
                    if !sh.live(sec.doc) { continue; }
                    by[sec.doc].push(seci as u32);
                }
                by
            })
            .collect();
        // One section set per subject stem, packed (shard << 32 | section).
        // Intersecting them - rather than verifying only the smallest stem's
        // list - is exact and can only shrink the work: a section holding every
        // stem (fuzzily) must appear in every stem's set, because a fuzzy match
        // is by construction one of `stem_variants`.
        let mut sets: Vec<HashSet<u64>> = Vec::with_capacity(stems.len());
        for stem in stems {
            let mut secs: HashSet<u64> = HashSet::new();
            // the trailing-e rule means the section may hold `s + "e"` (or `s`
            // without its e) instead of `s`, so every variant contributes
            // candidates - otherwise a subject written "leaves" is invisible
            // to a question that says "leave" and the join falls back to Python.
            for variant in token::stem_variants(stem) {
                if let Some(tids) = index.get(&variant) {
                    for (si, sh) in self.shards.iter().enumerate() {
                        for tid in tids {
                            if let Some(post) = sh.postings.get(tid) {
                                for &ent in post {
                                    let sec = sh.segs[(ent & SID_MASK) as usize].section;
                                    secs.insert(((si as u64) << 32) | sec as u64);
                                }
                            }
                        }
                    }
                }
                // A stem attested only in the synthetic `### file (kind)`
                // header line has no posting: the header is not indexed.
                // Python's span scan sees it, so every section of a document
                // whose header joins the wanted stem is a candidate too.
                for (si, sh) in self.shards.iter().enumerate() {
                    for (sidx, sec) in sh.sections.iter().enumerate() {
                        let d = &sh.docs[sec.doc];
                        if d.kind != KIND_TEXT { continue; }
                        let header = format!("### {} (text)", d.id);
                        if window_joins(header.as_bytes(), &[stem.as_str()]) {
                            secs.insert(((si as u64) << 32) | sidx as u64);
                        }
                    }
                }
            }
            // Header-only attestation: every section of a doc whose header
            // carries this stem is a candidate (the header is part of the span).
            if headers.is_some() {
                for (si, sh) in self.shards.iter().enumerate() {
                    for (di, d) in sh.docs.iter().enumerate() {
                        if let Some(sc) = scope {
                            if !sc.contains(&d.id) { continue; }
                        }
                        let hit = hdr.get(d.id.as_str())
                            .map(|hs| hs.iter().any(|t| token::stem_same(stem, t)))
                            .unwrap_or(false);
                        if !hit { continue; }
                        for &seci in &sec_by_doc[si][di] {
                            secs.insert(((si as u64) << 32) | seci as u64);
                        }
                    }
                }
            }
            if secs.is_empty() { return false; }
            sets.push(secs);
        }
        sets.sort_by_key(|s| s.len());
        let mut cand = sets.swap_remove(0);
        for s in &sets {
            cand.retain(|x| s.contains(x));
            if cand.is_empty() { return false; }
        }
        let want: Vec<&str> = stems.iter().map(|s| s.as_str()).collect();
        for packed in cand {
            let si = (packed >> 32) as usize;
            let sec_idx = (packed & 0xFFFF_FFFF) as usize;
            let sh = &self.shards[si];
            let sec = &sh.sections[sec_idx];
            let d = &sh.docs[sec.doc];
            if !sh.live(sec.doc) { continue; }
            if let Some(sc) = scope {
                if !sc.contains(&d.id) { continue; }
            }
            let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                start: sec.start, end: sec.end, section: sec.header.clone() };
            let Ok(bytes) = self.fetch(&r) else { continue; };
            let text = match headers {
                Some(h) => format!("{}{}", h.get(&d.id).map(|s| s.as_str()).unwrap_or(""),
                                   String::from_utf8_lossy(&bytes)),
                None => format!("### {} (text)\n{}", d.id,
                                String::from_utf8_lossy(&bytes)),
            };
            if windowed_join(&text, &want) {
                return true;
            }
        }
        false
    }

    /// General cross-document join: every wanted stem must be attested, and
    /// the attesting spans must form one connected chain through selective
    /// bridge stems. Unlike `join_on_record`, the stems need not share one
    /// span: "who owns the launch window for X" joins the owner brief
    /// (owner, X) with the project page (launch, window, X) through X.
    pub fn join_multi(&self, stems: &[String]) -> MultiJoin {
        self.join_multi_spans(stems, None, None)
    }

    /// `join_multi` with the consumer's synthetic header lines and doc scope,
    /// so the span text is exactly what the Python span scan would see.
    pub fn join_multi_spans(&self, stems: &[String], headers: Option<&HashMap<String, String>>,
                            scope: Option<&HashSet<String>>) -> MultiJoin {
        let mut want: Vec<String> = stems.to_vec();
        want.sort();
        want.dedup();
        if want.is_empty() {
            return MultiJoin::verdict(true, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0);
        }
        let index = self.py_stem_index();
        let mut per_stem: Vec<HashSet<u64>> = Vec::with_capacity(want.len());
        for stem in &want {
            let mut secs = self.stem_candidates(stem, &index, scope);
            // A stem attested only in the synthetic `### file (kind)` header
            // has no posting; the header is part of the span, so every
            // section of that document is a candidate (same rule as the
            // single-span join).
            for (si, sh) in self.shards.iter().enumerate() {
                for (sidx, sec) in sh.sections.iter().enumerate() {
                    let d = &sh.docs[sec.doc];
                    if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                    if let Some(sc) = scope {
                        if !sc.contains(&d.id) { continue; }
                    }
                    let header = match headers {
                        Some(h) => h.get(&d.id).map(|s| s.as_str()).unwrap_or(""),
                        None => "",
                    };
                    let line = if header.is_empty() {
                        format!("### {} (text)", d.id)
                    } else { header.to_string() };
                    if window_joins(line.as_bytes(), &[stem.as_str()]) {
                        secs.insert(((si as u64) << 32) | sidx as u64);
                    }
                }
            }
            per_stem.push(secs);
        }
        let mut counts: HashMap<u64, usize> = HashMap::new();
        let mut missing: Vec<String> = Vec::new();
        for (i, secs) in per_stem.iter().enumerate() {
            if secs.is_empty() { missing.push(want[i].clone()); }
            for &p in secs { *counts.entry(p).or_insert(0) += 1; }
        }
        if !missing.is_empty() {
            return MultiJoin::verdict(false, Vec::new(), missing, Vec::new(),
                                      Vec::new(), 0);
        }
        // Verify the sections carrying the most wanted stems first; a common
        // stem can put thousands of sections in every set.
        let mut ranked: Vec<(usize, u64)> =
            counts.into_iter().map(|(p, c)| (c, p)).collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked.truncate(MULTI_JOIN_MAX_SECTIONS);
        let want_ref: Vec<&str> = want.iter().map(|s| s.as_str()).collect();
        let mut spans: Vec<MultiJoinSpan> = Vec::new();
        let mut scanned_bytes = 0u64;
        for (_, packed) in ranked {
            if scanned_bytes >= MULTI_JOIN_SCAN_BYTES { break; }
            let si = (packed >> 32) as usize;
            let sec_idx = (packed & 0xFFFF_FFFF) as usize;
            let sh = &self.shards[si];
            let sec = &sh.sections[sec_idx];
            let d = &sh.docs[sec.doc];
            if let Some(sc) = scope {
                if !sc.contains(&d.id) { continue; }
            }
            let end = sec.end.min(sec.start + MULTI_JOIN_SECTION_BYTES);
            scanned_bytes += end.saturating_sub(sec.start);
            let r = SourceRef { doc_id: d.id.clone(), version: d.version,
                start: sec.start, end, section: sec.header.clone() };
            let Ok(bytes) = self.fetch(&r) else { continue; };
            let body = String::from_utf8_lossy(&bytes);
            let text = match headers {
                Some(h) => format!("{}{}", h.get(&d.id).map(|s| s.as_str()).unwrap_or(""), body),
                None => format!("### {} (text)\n{}", d.id, body),
            };
            let (covered, keys) = scan_span(&text, &want_ref);
            if !covered.iter().any(|c| *c) { continue; }
            let mut attested = Vec::new();
            for (i, c) in covered.iter().enumerate() {
                if *c { attested.push(want[i].clone()); }
            }
            spans.push(MultiJoinSpan { source: r, stems: attested,
                                       bridges: keys.into_iter().collect() });
        }
        // Keep only bridge stems that are selective across the verified
        // spans: a word every span carries connects everything.
        let mut df: HashMap<String, usize> = HashMap::new();
        for sp in &spans {
            for k in &sp.bridges { *df.entry(k.clone()).or_insert(0) += 1; }
        }
        for sp in &mut spans {
            sp.bridges.retain(|k| {
                let n = df.get(k).copied().unwrap_or(0);
                (2..=MULTI_JOIN_MAX_BRIDGE_DF).contains(&n) && !is_bridge_stop(k)
            });
            sp.bridges.sort();
            sp.bridges.dedup();
        }
        // Stem graph: an edge says two wanted stems are related because one
        // span attests each and both spans share a selective bridge. The edge
        // remembers its span pair, so the evidence is the chain itself.
        let pos: HashMap<&str, usize> =
            want.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut by_bridge: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut adj: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); want.len()];
        // Two wanted stems attested by the SAME span are related without a
        // bridge; record that edge too, or a span carrying both would only be
        // reachable through an unrelated section pair.
        for (i, sp) in spans.iter().enumerate() {
            for (x, s) in sp.stems.iter().enumerate() {
                let Some(&si) = pos.get(s.as_str()) else { continue };
                for t in &sp.stems[x + 1..] {
                    let Some(&tj) = pos.get(t.as_str()) else { continue };
                    if adj[si].len() < 64 { adj[si].push((tj, i, i)); }
                    if adj[tj].len() < 64 { adj[tj].push((si, i, i)); }
                }
            }
        }
        for (i, sp) in spans.iter().enumerate() {
            for b in &sp.bridges { by_bridge.entry(b.as_str()).or_default().push(i); }
        }
        for holders in by_bridge.values() {
            // A bridge attested by hundreds of spans is not a link; the
            // document-frequency filter already bounds this, and the pair
            // walk is capped again so the graph stays small.
            let holders = &holders[..holders.len().min(8)];
            for (x, &i) in holders.iter().enumerate() {
                for &j in &holders[x + 1..] {
                    for s in &spans[i].stems {
                        let Some(&si) = pos.get(s.as_str()) else { continue };
                        for t in &spans[j].stems {
                            let Some(&tj) = pos.get(t.as_str()) else { continue };
                            if si == tj { continue; }
                            if adj[si].len() < 64 { adj[si].push((tj, i, j)); }
                            if adj[tj].len() < 64 { adj[tj].push((si, j, i)); }
                        }
                    }
                }
            }
        }
        // Components of the stem graph: wanted stems no bridge chain relates
        // are reported as separate groups, never silently joined.
        let mut seen = vec![false; want.len()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for s in 0..want.len() {
            if seen[s] { continue; }
            seen[s] = true;
            let mut stack = vec![s];
            let mut comp = Vec::new();
            while let Some(x) = stack.pop() {
                comp.push(x);
                for &(t, _, _) in &adj[x] {
                    if !seen[t] { seen[t] = true; stack.push(t); }
                }
            }
            comp.sort_unstable();
            comps.push(comp);
        }
        if comps.len() > 1 {
            let mut disconnected: Vec<String> = comps.iter()
                .map(|c| c.iter().map(|&i| want[i].clone())
                     .collect::<Vec<_>>().join("+"))
                .collect();
            disconnected.sort();
            return MultiJoin::verdict(false, Vec::new(), Vec::new(),
                                      disconnected, Vec::new(), spans.len());
        }
        // Spanning tree over the stem graph from the first stem, keeping the
        // span pair of every tree edge: that is the shortest citation chain.
        let mut seen = vec![false; want.len()];
        seen[0] = true;
        let mut stack = vec![0usize];
        let mut chosen: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        while let Some(x) = stack.pop() {
            for &(t, a, b) in &adj[x] {
                if seen[t] { continue; }
                seen[t] = true;
                chosen.insert(a);
                chosen.insert(b);
                stack.push(t);
            }
        }
        if chosen.is_empty() {
            if let Some(i) = spans.iter().position(|sp| !sp.stems.is_empty()) {
                chosen.insert(i);
            }
        }
        // Prune spans the other chosen ones already cover AND still connect:
        // a span that is the only holder of a stem's bridge is load-bearing
        // even when another span repeats its words.
        let mut chosen: Vec<usize> = chosen.into_iter().collect();
        let mut pruned = true;
        while pruned {
            pruned = false;
            for idx in 0..chosen.len() {
                let rest: Vec<usize> = chosen.iter().copied()
                    .filter(|&x| x != chosen[idx]).collect();
                if want.iter().all(|w| rest.iter().any(|&i| spans[i].stems.contains(w)))
                    && spans_connected(&spans, &rest) {
                    chosen.remove(idx);
                    pruned = true;
                    break;
                }
            }
        }
        if chosen.len() > MULTI_JOIN_MAX_SPANS {
            return MultiJoin::verdict(false, Vec::new(), Vec::new(),
                vec![format!("join chain needs {} spans", chosen.len())],
                Vec::new(), spans.len());
        }
        let ev: Vec<MultiJoinSpan> = chosen.iter().map(|&i| spans[i].clone()).collect();
        let mut by_sec: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
        for sp in &ev {
            if !sp.source.section.is_empty() {
                by_sec.entry((sp.source.doc_id.clone(), sp.source.section.clone()))
                    .or_default().push(sp.source.version);
            }
        }
        let mut conflicts = Vec::new();
        for ((doc, sec), mut versions) in by_sec {
            versions.sort_unstable();
            versions.dedup();
            for i in 0..versions.len() {
                for j in i + 1..versions.len() {
                    conflicts.push(format!("{}#{} versions {} vs {}",
                                           doc, sec, versions[i], versions[j]));
                }
            }
        }
        MultiJoin::verdict(true, ev, Vec::new(), Vec::new(), conflicts, spans.len())
    }

    /// Candidate sections for one stem: every section holding a term whose
    /// Python stem is the stem or a trailing-e variant of it.
    pub(crate) fn stem_candidates(&self, stem: &str, index: &StemIndex,
                       scope: Option<&HashSet<String>>) -> HashSet<u64> {
        let mut secs: HashSet<u64> = HashSet::new();
        for variant in token::stem_variants(stem) {
            if let Some(tids) = index.get(&variant) {
                for (si, sh) in self.shards.iter().enumerate() {
                    for tid in tids {
                        if let Some(post) = sh.postings.get(tid) {
                            for &ent in post {
                                let sec = sh.segs[(ent & SID_MASK) as usize].section;
                                if !sh.live(sh.sections[sec].doc) { continue; }
                                // Scope selects evidence before it is verified:
                                // a doc the caller may not cite is not a
                                // candidate, however well it matches.
                                if let Some(sc) = scope {
                                    if !sc.contains(&sh.docs[sh.sections[sec].doc].id) { continue; }
                                }
                                secs.insert(((si as u64) << 32) | sec as u64);
                            }
                        }
                    }
                }
            }
        }
        secs
    }

    /// Count sections whose words cover every wanted stem, under the Python
    /// consumer's count rule (`consumer_answer._answer_count`): ASCII letter
    /// runs of two or more, lowercased and Python-stemmed (`py_stem5`), over
    /// the span text. A span is the consumer's synthetic header line
    /// (`### file (kind)`) followed by the section bytes, so `headers` maps
    /// doc id to exactly that line; an absent header is the empty string.
    /// Matching is EXACT stem equality (the Python count uses a set), not the
    /// join's trailing-e rule. `scope` limits documents like the consumer's
    /// doc-id scope; empty means every document.
    pub fn count_spans(&self, stems: &[String], headers: &HashMap<String, String>,
                       scope: Option<&HashSet<String>>) -> usize {
        let mut want: Vec<&str> = stems.iter().map(|s| s.as_str()).collect();
        want.sort_unstable();
        want.dedup();
        if want.is_empty() { return 0; }
        let mut n = 0usize;
        for sh in &self.shards {
            // One open handle per document: a count reads every section, and
            // reopening the same file per section dominated the scan.
            let mut cur: Option<(usize, File)> = None;
            for sec in &sh.sections {
                let d = &sh.docs[sec.doc];
                if d.kind != KIND_TEXT || !sh.live(sec.doc) { continue; }
                if let Some(scope) = scope {
                    if !scope.contains(&d.id) { continue; }
                }
                let mut found = vec![false; want.len()];
                if let Some(h) = headers.get(&d.id) {
                    scan_stem_cover(h.as_bytes(), &want, &mut found);
                }
                if !found.iter().all(|f| *f) {
                    if cur.as_ref().map(|(i, _)| *i) != Some(sec.doc) {
                        cur = File::open(self.doc_path(&d.id, d.version)).ok().map(|f| (sec.doc, f));
                    }
                    let mut buf = vec![0u8; (sec.end - sec.start) as usize];
                    let read = cur.as_mut().and_then(|(_, f)| {
                        f.seek(SeekFrom::Start(sec.start)).ok()?;
                        f.read_exact(&mut buf).ok()
                    });
                    if read.is_some() {
                        scan_stem_cover(&buf, &want, &mut found);
                    }
                }
                if found.iter().all(|f| *f) { n += 1; }
            }
        }
        n
    }

    pub fn ingest_sheet(&mut self, src: &Path, doc_id: Option<&str>, opts: &IngestOptions) -> Result<DocMeta> {
        let raw_id = doc_id.map(|d| d.to_string()).unwrap_or_else(|| {
            src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "sheet".into())
        });
        let id = slugify(&raw_id);
        const MAX_SHEET_BYTES: u64 = 256 * 1024 * 1024;
        let md = std::fs::metadata(src)?;
        if md.len() > MAX_SHEET_BYTES { return Err(msg(format!("sheet file {} exceeds {} bytes", src.display(), MAX_SHEET_BYTES))); }
        let bytes = std::fs::read(src)?;
        {
            let h = fnv_hash(&bytes);
            if let Some(latest) = self.latest_of(&id) {
                if latest.len == bytes.len() as u64 && latest.fingerprint == h && latest.kind == KIND_SHEET {
                    return Ok(latest.clone());
                }
            }
        }
        let version = self.next_version(&id);
        let mut wb = sheet::parse_workbook_bytes(&bytes, &id, version,
            src.to_string_lossy().as_ref())?;
        wb.id = id.clone();
        wb.version = version;
        // store original bytes as a document version (kind=sheet)
        std::fs::create_dir_all(self.root.join(DOCS_DIR))?;
        let dest = self.doc_path(&id, version);
        std::fs::write(&dest, &bytes)?;
        let fp = fnv_hash(&bytes);
        let mut meta = DocMeta::new(id.clone(), version, bytes.len() as u64, fp);
        meta.kind = KIND_SHEET;
        meta.collection = sanitize_field(&opts.collection);
        meta.owner = sanitize_field(&opts.owner);
        meta.tags = sanitize_tags(&opts.tags);
        self.versions.insert((id.clone(), version), meta.clone());
        self.note_version(&id, version);
        self.pending_records.push(segment::Record::Doc(meta.clone()));
        // persist parsed workbook
        std::fs::create_dir_all(self.root.join(SHEETS_DIR))?;
        let spath = self.root.join(SHEETS_DIR).join(format!("{id}.v{version}.sheet"));
        sheet::save_workbook(&wb, &spath).map_err(msg)?;
        self.sheets.retain(|w| !(w.id == id));
        self.sheets.push(wb);
        let si = self.shard_of(&id);
        self.tombstone_others(si, &id, version);
        // A sheet has no text sections; its fragment is the doc row, so the
        // shard's doc table stays in step with the manifest without a rebuild.
        let frag = segment::Fragment { docs: vec![meta.clone()], ..Default::default() };
        self.apply_fragment(si, &frag);
        self.pending[si].push(frag);
        self.persist_shard(si)?;
        Ok(meta)
    }


}

/// Turn metadata of one heading chain: (turn number, speaker, date).
///
/// Mirrors the consumer's turn rule (`## [N] Speaker (date)` - a heading with
/// a parenthesized suffix): the last component of the chain is read, an
/// optional leading number is the turn, the next all-alphabetic word the
/// speaker, and the first date inside the parentheses the turn date. A
/// heading without parentheses or with a non-word speaker is not a turn.
pub(crate) fn parse_turn_heading(chain: &str) -> (u32, String, u64) {
    let last = chain.rsplit(" > ").next().unwrap_or(chain).trim();
    let t = last.trim_start_matches('#').trim();
    let Some(open) = t.find('(') else { return (0, String::new(), 0) };
    let Some(close) = t.rfind(')') else { return (0, String::new(), 0) };
    if close <= open { return (0, String::new(), 0); }
    let before = t[..open].trim();
    let inside = &t[open + 1..close];
    let mut words = before.split_whitespace();
    let first = words.next().unwrap_or("");
    let (num, sp) = match first.parse::<u32>() {
        Ok(n) => (n, words.next().unwrap_or("").to_string()),
        Err(_) => (0, first.to_string()),
    };
    if sp.is_empty() || !sp.chars().all(|c| c.is_ascii_alphabetic()) {
        return (0, String::new(), 0);
    }
    let date = extract_dates(inside).first()
        .and_then(|d| d.parse::<u64>().ok()).unwrap_or(0);
    (num, sp, date)
}

/// True when all wanted stems are attested in one join window of text: the
/// whole section when it is small, a `JOIN_WINDOW` chunk when it is long.
pub(crate) fn windowed_join(text: &str, want: &[&str]) -> bool {
    let b = text.as_bytes();
    if b.is_empty() { return want.is_empty(); }
    let window = if b.len() <= JOIN_SECTION_MAX { b.len() } else { JOIN_WINDOW };
    let step = window.saturating_sub(JOIN_OVERLAP).max(1);
    let mut start = 0usize;
    loop {
        let end = (start + window).min(b.len());
        if window_joins(&b[start..end], want) { return true; }
        if end == b.len() { return false; }
        start += step;
    }
}

/// The Python span rule for one window: letter-led alphanumeric tokens of two
/// or more characters, lowercased and stemmed with `py_token_stem`, matched to
/// a wanted stem under `stem_same`. A run split by the window edge is two
/// runs, exactly as the consumer's `[A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z]{2,}`
/// scan sees it.
pub(crate) fn window_joins(win: &[u8], want: &[&str]) -> bool {
    if want.is_empty() { return true; }
    let mut found = vec![false; want.len()];
    let mut left = want.len();
    let mut i = 0usize;
    while i < win.len() {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let t = token::py_token_stem(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && token::stem_same(stem, &t) {
                        found[j] = true;
                        left -= 1;
                        if left == 0 { return true; }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

/// `window_joins` for several wanted stems at once, marking every stem the
/// window attests. One word scan instead of one per stem.
pub(crate) fn window_cover(win: &[u8], want: &[&str], found: &mut [bool]) {
    let mut left = found.iter().filter(|f| !**f).count();
    let mut i = 0usize;
    while i < win.len() && left > 0 {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let t = token::py_token_stem(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && token::stem_same(stem, &t) {
                        found[j] = true;
                        left -= 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Collect the bridge candidates of one window: stems of letter-led runs that
/// are capitalized or carry a digit. Such a run is an entity, a name or a
/// code - the kind of term that can relate two spans - while an ordinary
/// lowercase word is too weak a link without a document-frequency check.
pub(crate) fn window_keys(win: &[u8], keys: &mut HashSet<String>) {
    let mut i = 0usize;
    while i < win.len() {
        if win[i].is_ascii_alphabetic() {
            let s = i;
            while i < win.len() && win[i].is_ascii_alphanumeric() { i += 1; }
            if i - s >= 3 {
                let w = std::str::from_utf8(&win[s..i]).unwrap_or("");
                let capital = w.as_bytes()[0].is_ascii_uppercase();
                let code = w.bytes().any(|b| b.is_ascii_digit());
                if capital || code {
                    keys.insert(token::py_token_stem(&w.to_ascii_lowercase()));
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Scan one span exactly like `windowed_join`, but report which wanted stems
/// are attested in some window and the bridge candidates of windows that
/// carry a wanted stem. A bridge is only kept when it shares a window with a
/// wanted stem, so a long section cannot link two words it mentions pages
/// apart.
pub(crate) fn scan_span(text: &str, want: &[&str]) -> (Vec<bool>, HashSet<String>) {
    let b = text.as_bytes();
    let mut found = vec![false; want.len()];
    let mut keys: HashSet<String> = HashSet::new();
    if b.is_empty() { return (found, keys); }
    let window = if b.len() <= JOIN_SECTION_MAX { b.len() } else { JOIN_WINDOW };
    let step = window.saturating_sub(JOIN_OVERLAP).max(1);
    let mut start = 0usize;
    loop {
        let end = (start + window).min(b.len());
        let win = &b[start..end];
        let mut local = vec![false; want.len()];
        window_cover(win, want, &mut local);
        if local.iter().any(|f| *f) {
            for (i, f) in local.iter().enumerate() {
                if *f { found[i] = true; }
            }
            window_keys(win, &mut keys);
        }
        if end == b.len() { break; }
        start += step;
    }
    (found, keys)
}

/// True when every span in `set` is in one component of the span graph whose
/// edges are shared bridge stems: the evidence is a chain, not a bag.
pub(crate) fn spans_connected(spans: &[MultiJoinSpan], set: &[usize]) -> bool {
    if set.len() <= 1 { return true; }
    let mut seen = vec![false; set.len()];
    seen[0] = true;
    let mut stack = vec![0usize];
    while let Some(x) = stack.pop() {
        for y in 0..set.len() {
            if seen[y] { continue; }
            if spans[set[x]].bridges.iter().any(|k| spans[set[y]].bridges.contains(k)) {
                seen[y] = true;
                stack.push(y);
            }
        }
    }
    seen.iter().all(|s| *s)
}

/// Common words never bridge two spans, in the stem form `scan_span` sees.
pub(crate) fn is_bridge_stop(stem: &str) -> bool {
    static STOP: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
    const WORDS: &[&str] = &[
        "the", "and", "for", "with", "this", "that", "these", "those", "from",
        "into", "onto", "over", "under", "between", "after", "before",
        "during", "while", "when", "where", "which", "who", "whom", "whose",
        "what", "why", "how", "is", "are", "was", "were", "be", "been",
        "being", "has", "have", "had", "do", "does", "did", "done", "not",
        "no", "yes", "but", "or", "if", "then", "than", "so", "such", "some",
        "any", "all", "each", "every", "both", "more", "most", "other",
        "another", "same", "own", "only", "also", "just", "very", "can",
        "could", "may", "might", "must", "shall", "should", "will", "would",
        "one", "two", "three", "first", "second", "next", "last", "new",
        "old", "per", "via", "its", "it", "he", "she", "they", "them",
        "their", "there", "here", "his", "her", "him", "we", "you", "your",
        "our", "us", "i", "a", "an", "of", "in", "on", "at", "to", "by", "as",
    ];
    let set = STOP.get_or_init(|| WORDS.iter().map(|w| token::py_stem5(w)).collect());
    set.contains(stem)
}

/// Call `f` with every ASCII letter run of two or more, lowercased and
/// `py_stem5`-stemmed: the Python word rule shared by the join and the count.
pub(crate) fn scan_words(buf: &[u8], mut f: impl FnMut(String)) {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i].is_ascii_alphabetic() {
            let s = i;
            while i < buf.len() && buf[i].is_ascii_alphabetic() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&buf[s..i]).unwrap_or("");
                f(token::py_stem5(&w.to_ascii_lowercase()));
            }
        } else {
            i += 1;
        }
    }
}

/// Mark wanted stems found in one buffer under the Python count rule: ASCII
/// letter runs of two or more, lowercased and `py_stem5`-stemmed, matched by
/// EXACT equality (the count uses a set, unlike the join's trailing-e rule).
/// Returns early once every wanted stem is found.
pub(crate) fn scan_stem_cover(buf: &[u8], want: &[&str], found: &mut [bool]) {
    let mut left = found.iter().filter(|f| !**f).count();
    let mut i = 0usize;
    while i < buf.len() && left > 0 {
        if buf[i].is_ascii_alphabetic() {
            let s = i;
            while i < buf.len() && buf[i].is_ascii_alphabetic() { i += 1; }
            if i - s >= 2 {
                let w = std::str::from_utf8(&buf[s..i]).unwrap_or("");
                let t = token::py_stem5(&w.to_ascii_lowercase());
                for (j, stem) in want.iter().enumerate() {
                    if !found[j] && t == *stem {
                        found[j] = true;
                        left -= 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- tests

