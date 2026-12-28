use super::*;

/// The size at which a section is cut, at a paragraph or line break.
pub(crate) const SECTION_BYTES: usize = 1500;

/// Rows under one header line: the first lines agree on how many delimiters they hold.
/// Such a section stays whole, or a row would lose its column names.
pub(crate) fn is_table(head: &[u8]) -> bool {
    let lines: Vec<&[u8]> = head.split(|&c| c == b'\n').filter(|l| !l.is_empty() && l[0] != b'#').take(6).collect();
    lines.len() >= 4 && [b',', b'\t', b'|', b';'].iter().any(|&d| {
        let count = |l: &[u8]| l.iter().filter(|&&c| c == d).count();
        let first = count(lines[0]);
        first >= 2 && lines[1..lines.len() - 1].iter().all(|l| count(l) == first)
    })
}

/// `bounds` with extra cuts so that no piece is much longer than SECTION_BYTES: at the last blank
/// line, else line end, else space, before the limit.
fn cut_long(bytes: &[u8], bounds: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize];
    for w in bounds.windows(2) {
        let (mut a, b) = (w[0], w[1]);
        while b - a > SECTION_BYTES {
            let window = &bytes[a + SECTION_BYTES / 2..a + SECTION_BYTES];
            let cut = window.windows(2).rposition(|p| p == b"\n\n").map(|i| i + 2)
                .or_else(|| window.iter().rposition(|&c| c == b'\n').map(|i| i + 1))
                .or_else(|| window.iter().rposition(|&c| c == b' ').map(|i| i + 1));
            let mut at = a + SECTION_BYTES / 2 + cut.unwrap_or(SECTION_BYTES / 2);
            while at < b && (bytes[at] & 0xC0) == 0x80 { at += 1; }   // never inside a character
            out.push(at);
            a = at;
        }
        out.push(b);
    }
    out
}

impl Shard {
    /// True when the doc row is still the live version.
    pub(crate) fn live(&self, doc: usize) -> bool {
        !self.dead.get(doc).copied().unwrap_or(false)
    }
    pub(crate) fn dead_count(&self) -> usize { self.dead.iter().filter(|d| **d).count() }
    pub(crate) fn compute_norms(&mut self) {
        self.seg_norm = self.seg_len.iter().map(|&dl| {
            (1.0 - 0.75 + 0.75 * dl as f32 / self.avgdl as f32).max(0.01)
        }).collect();
        self.compute_section_stats();
    }
    /// Per-section body length (sum of its segment lengths) and heading
    /// length, plus their averages. Body tf is folded from the segment
    /// postings at query time; only the lengths need to be kept here.
    pub(crate) fn compute_section_stats(&mut self) {
        self.sec_len = vec![0u32; self.sections.len()];
        for (si, seg) in self.segs.iter().enumerate() {
            if let (Some(len), Some(slot)) = (self.seg_len.get(si), self.sec_len.get_mut(seg.section)) {
                *slot = slot.saturating_add(*len);
            }
        }
        self.sec_hlen = self.sections.iter()
            .map(|s| tokenize(&s.header).len() as u32).collect();
        let n = self.sections.len() as f64;
        self.avg_sec_len = if n > 0.0 {
            (self.sec_len.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
        self.avg_hlen = if n > 0.0 {
            (self.sec_hlen.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
    }
    pub(crate) fn compute_avgdl(&mut self) {
        let n = self.segs.len() as f64;
        self.avgdl = if n > 0.0 {
            (self.seg_len.iter().map(|&l| l as u64).sum::<u64>() as f64 / n).max(1.0)
        } else { 1.0 };
    }
    pub(crate) fn compute_centroid_sum(&mut self) {
        self.centroid_sum = [0f32; DIM];
        self.add_tiles_to_centroid(0);
    }
    pub(crate) fn add_tiles_to_centroid(&mut self, from_tile: usize) {
        for t in from_tile..self.tiles.len() {
            let base = t * DIM;
            for i in 0..DIM {
                self.centroid_sum[i] += self.tile_keys[base + i] as f32 / 127.0;
            }
        }
    }
    pub(crate) fn centroid_cos(&self, sparse: &[(usize, u32)]) -> f32 {
        let norm: f32 = self.centroid_sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm <= 0.0 { return 0.0; }
        let mut s = 0f32;
        for &(d, q) in sparse { s += (q as f32 / 127.0) * (self.centroid_sum[d] / norm); }
        s
    }
    pub(crate) fn apply_heading(&mut self, doc_idx: usize, abs: u64, header: &str, cur: &mut usize) {
        let (turn, speaker, date) = parse_turn_heading(header);
        let c = &mut self.sections[*cur];
        if c.start == abs && c.header.is_empty() && c.end == 0 {
            c.header = header.to_string();
            c.turn = turn;
            c.speaker = speaker;
            if date != 0 { c.date_min = date; c.date_max = date; }
            return;
        }
        c.end = abs;
        self.sections.push(Section { doc: doc_idx, start: abs, end: 0,
            header: header.to_string(), date_min: date, date_max: date,
            turn, speaker });
        *cur = self.sections.len() - 1;
    }
    /// A section that has grown past SECTION_BYTES goes on as a new one under the same heading:
    /// ranking cannot find a rare word in a section of a hundred thousand.
    fn continue_section(&mut self, abs: u64, cur: &mut usize) {
        if abs.saturating_sub(self.sections[*cur].start) < SECTION_BYTES as u64 { return; }
        let c = &mut self.sections[*cur];
        c.end = abs;
        let next = Section { doc: c.doc, start: abs, end: 0, header: c.header.clone(),
            date_min: c.date_min, date_max: c.date_max, turn: c.turn, speaker: c.speaker.clone() };
        self.sections.push(next);
        *cur = self.sections.len() - 1;
    }
    pub(crate) fn index_stream(&mut self, doc_idx: usize, reader: &mut dyn Read, vocab: &mut Vocab) -> std::result::Result<(), Error> {
        let doc_id = self.docs[doc_idx].id.clone();
        let sec_start = self.sections.len();
        self.sections.push(Section { doc: doc_idx, start: 0, end: 0, header: String::new(),
            date_min: 0, date_max: 0, turn: 0, speaker: String::new() });
        let mut cur_section = self.sections.len() - 1;
        let mut table = None;   // decided by the first chunk
        let mut heading_stack: Vec<(usize, String)> = Vec::new();
        let mut at_line_start = true;
        let mut base: u64 = 0;
        let mut tilebuf: Vec<u8> = Vec::with_capacity(TILE * 2);
        let mut chunk = vec![0u8; 65536];
        loop {
            let n = reader.read(&mut chunk)?;
            if n == 0 { break; }
            let table = *table.get_or_insert_with(|| is_table(&chunk[..n]));
            let mut rest = &chunk[..n];
            while !rest.is_empty() {
                let take = rest.len().min(4096);
                tilebuf.extend_from_slice(&rest[..take]);
                rest = &rest[take..];
                if tilebuf.len() >= TILE {
                    // End a tile only at a line boundary: splitting a
                    // heading line across tiles used to register its '#'
                    // prefix as an empty-titled heading, corrupting the
                    // heading stack for the rest of the document.
                    if let Some(p) = tilebuf.iter().rposition(|&b| b == b'\n') {
                        let cut = p + 1;
                        self.index_tile(doc_idx, &tilebuf[..cut], base, &mut at_line_start, &mut cur_section, &mut heading_stack, vocab, table);
                        base += cut as u64;
                        tilebuf.drain(..cut);
                    }
                }
            }
        }
        if !tilebuf.is_empty() {
            let len = tilebuf.len() as u64;
            self.index_tile(doc_idx, &tilebuf, base, &mut at_line_start, &mut cur_section, &mut heading_stack, vocab, table.unwrap_or(false));
            base += len;
        }
        self.sections[cur_section].end = base;
        // Turn numbers: a heading may carry its own ("## 3 User (...)"), but
        // the common shape has none, so number the turn sections of this doc
        // in order and let an explicit number resynchronize the count.
        let mut n = 0u32;
        for si in sec_start..self.sections.len() {
            if self.sections[si].speaker.is_empty() { continue; }
            match self.sections[si].turn {
                0 => { n += 1; self.sections[si].turn = n; }
                t => n = t,
            }
        }
        // field postings: doc-id tokens (x3, all sections) + header tokens (x2)
        let id_toks = tokenize(&doc_id);
        for si in sec_start..self.sections.len() {
            let mut tf: BTreeMap<String, u32> = BTreeMap::new();
            for t in &id_toks { *tf.entry(t.clone()).or_insert(0) += 3; }
            for t in tokenize(&self.sections[si].header.clone()) {
                *tf.entry(t).or_insert(0) += 2;
            }
            // also stemmed header/id tokens at same weight
            let extra: Vec<(String, u32)> = tf.iter().map(|(t, c)| (stem(t), *c)).collect();
            for (t, c) in extra { tf.entry(t).or_insert(c); }
            for (t, c) in tf {
                let id = vocab.intern(&t);
                self.field_postings.entry(id).or_default().push((si as u32, c));
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn index_tile(&mut self, doc_idx: usize, bytes: &[u8], base: u64,
                  at_line_start: &mut bool, cur_section: &mut usize,
                  heading_stack: &mut Vec<(usize, String)>, vocab: &mut Vocab, table: bool) {
        let mut headings: Vec<(usize, String)> = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let line_start = (i == 0 && *at_line_start) || (i > 0 && bytes[i - 1] == b'\n');
            let n_hash = if line_start && bytes[i] == b'#' {
                bytes[i..].iter().take_while(|&&b| b == b'#').count()
            } else { 0 };
            if (1..=6).contains(&n_hash) && (i + n_hash == bytes.len() || matches!(bytes[i + n_hash], b' ' | b'\t')) {
                let mut j = i;
                while j < bytes.len() && bytes[j] != b'\n' { j += 1; }
                let level = bytes[i..j].iter().take_while(|&&b| b == b'#').count();
                let title: String = String::from_utf8_lossy(&bytes[i..j]).trim()
                    .trim_start_matches('#').trim().chars().take(120).collect();
                while heading_stack.last().is_some_and(|(lv, _)| *lv >= level) {
                    heading_stack.pop();
                }
                heading_stack.push((level, title));
                let chain = heading_stack.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>().join(" > ");
                headings.push((i, chain));
                i = j;
            } else { i += 1; }
        }
        let mut bounds: Vec<usize> = vec![0];
        for &(pos, _) in &headings { if pos > 0 { bounds.push(pos); } }
        bounds.push(bytes.len());
        if let Some((0, header)) = headings.first() {
            self.apply_heading(doc_idx, base, header, cur_section);
        }
        let bounds = if table { bounds } else { cut_long(bytes, &bounds) };
        let tile_section = *cur_section;
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a > 0 {
                if let Some((_, header)) = headings.iter().find(|&&(p, _)| p == a) {
                    self.apply_heading(doc_idx, base + a as u64, header, cur_section);
                }
            }
            if b <= a { continue; }
            if !table && !headings.iter().any(|&(p, _)| p == a) { self.continue_section(base + a as u64, cur_section); }
            let seg_section = *cur_section;
            let seg_id = self.segs.len() as u32;
            let seg_bytes = &bytes[a..b];
            let text_cow;
            let text: &str = match std::str::from_utf8(seg_bytes) {
                Ok(s) => s,
                Err(_) => { text_cow = String::from_utf8_lossy(seg_bytes).into_owned(); &text_cow }
            };
            let (mut toks, mut ctoks): (Vec<std::borrow::Cow<'_, str>>, Vec<std::borrow::Cow<'_, str>>) =
                if seg_bytes.is_ascii() {
                    token::tokenize_ascii_cows(text)
                } else {
                    let (l, c) = token::tokenize_both(text);
                    (l.into_iter().map(std::borrow::Cow::Owned).collect(),
                     c.into_iter().map(std::borrow::Cow::Owned).collect())
                };
            let ntoks = toks.len() as u32;
            // BM25 postings by sort-count over Cow tokens (borrowed slices
            // for known terms: zero allocation on the insert path).
            toks.sort_unstable();
            let mut surfaces: Vec<(std::borrow::Cow<'_, str>, u32)> = Vec::new();
            for tok in toks {
                match surfaces.last_mut() {
                    Some((s, c)) if *s == tok => *c += 1,
                    _ => surfaces.push((tok, 1)),
                }
            }
            let mut extras: Vec<(String, u32)> = Vec::new();
            for (surf, cnt) in &surfaces {
                let st = stem(surf);
                if st != *surf { extras.push((st, *cnt)); }
                if surf.contains('_') {
                    for part in surf.split('_') {
                        if part.chars().count() >= 2 {
                            extras.push((part.to_string(), *cnt));
                        }
                    }
                }
                // Multilingual matching forms: folded spelling, Latinate
                // cognate key and light Romance stem. Extra forms only, so
                // the exact surface posting above is never lost.
                for v in crate::lang::variants(surf) {
                    extras.push((v, *cnt));
                }
            }
            // Locale-independent number/currency keys: "1.234,56 EUR" and
            // "1,234.56 euros" must meet in the index.
            for key in crate::lang::numeric_keys(text) {
                extras.push((key, 1));
            }
            extras.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            {
                fn push_posting(map: &mut FastMap<u32, Vec<u32>>, id: u32, val: u32) {
                    match map.get_mut(&id) {
                        Some(l) => l.push(val),
                        None => { map.insert(id, vec![val]); }
                    }
                }
                let mut si = surfaces.into_iter().peekable();
                let mut ei = extras.into_iter().peekable();
                while si.peek().is_some() || ei.peek().is_some() {
                    let key_is_surf = match (si.peek(), ei.peek()) {
                        (Some((s, _)), Some((e, _))) => s.as_ref() <= e.as_str(),
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => unreachable!(),
                    };
                    let (key_cow, mut tf) = if key_is_surf {
                        si.next().unwrap()
                    } else {
                        // extras key is owned String; wrap so merge loop is uniform
                        let (k, c) = ei.next().unwrap();
                        (std::borrow::Cow::Owned(k), c)
                    };
                    while let Some((e, c)) = ei.peek() {
                        if e.as_str() == key_cow.as_ref() { tf += *c; ei.next(); } else { break; }
                    }
                    let pid = vocab.intern(key_cow.as_ref());
                    push_posting(&mut self.postings, pid, pack_entry(seg_id, tf));
                }
            }
            // case postings: sort-count, seg id once per distinct term,
            // only for case-bearing tokens (see exact_rank).
            ctoks.sort_unstable();
            {
                let mut prev: Option<&str> = None;
                for tok in &ctoks {
                    let ts: &str = tok.as_ref();
                    if prev != Some(ts) {
                        if ts.chars().any(|c| c.is_uppercase()) {
                            let cid = vocab.intern(ts);
                            match self.case_postings.get_mut(&cid) {
                                Some(l) => l.push(seg_id),
                                None => { self.case_postings.insert(cid, vec![seg_id]); }
                            }
                        }
                        prev = Some(ts);
                    }
                }
            }
            // date postings (cheap gate: a date-ish separator, or a digit and
            // a space for a month-name date like "15 de enero de 2026")
            let has_sep = seg_bytes.iter().any(|&b| b == b'-' || b == b'/' || b == b'.');
            let has_digit_space = seg_bytes.iter().any(|b| b.is_ascii_digit())
                && seg_bytes.iter().any(|&b| b == b' ');
            if has_sep || has_digit_space {
                let mut dates = extract_dates(text);
                dates.extend(crate::lang::month_dates(text));
                if !dates.is_empty() {
                    dates.sort();
                    dates.dedup();
                    let mut dmin = u64::MAX; let mut dmax = 0u64;
                    for d in &dates {
                        if let Ok(v) = d.parse::<u64>() { dmin = dmin.min(v); dmax = dmax.max(v); }
                        let did = vocab.intern(d);
                        self.date_postings.entry(did).or_default().push(seg_id);
                    }
                    if dmax > 0 {
                        let sec = &mut self.sections[seg_section];
                        if sec.date_min == 0 || dmin < sec.date_min { sec.date_min = dmin; }
                        if dmax > sec.date_max { sec.date_max = dmax; }
                    }
                }
            }
            self.seg_len.push(ntoks);
            self.seg_norm.push(0.0);
            self.segs.push(SegMeta { section: seg_section });
        }
        self.tile_keys.extend_from_slice(&trigram_quantized(bytes));
        self.tiles.push(TileMeta { section: tile_section });
        *at_line_start = bytes.last() == Some(&b'\n');
    }
}

// ---------------------------------------------------------------- archive


pub(crate) const SHARD_MAGIC: &[u8; 8] = b"ORGSHARD";
pub(crate) const SHARD_VERSION: u32 = 10; // v10: turn/speaker metadata per section
/// Oldest shard layout this reader accepts. v8 and v9 differ only in heading
/// detection, not in the serialized layout, so both parse as v9.
pub(crate) const SHARD_MIN_VERSION: u32 = 8;

pub(crate) struct BinWriter { buf: Vec<u8> }
impl BinWriter {
    fn u8v(&mut self, v: u8) { self.buf.push(v); }
    fn u32v(&mut self, v: u32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn u64v(&mut self, v: u64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn f32v(&mut self, v: f32) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn f64v(&mut self, v: f64) { self.buf.extend_from_slice(&v.to_le_bytes()); }
    fn strv(&mut self, s: &str) { let b = s.as_bytes(); self.u32v(b.len() as u32); self.buf.extend_from_slice(b); }
    fn bytes(&mut self, b: &[u8]) { self.buf.extend_from_slice(b); }
}

pub(crate) struct BinReader<'a> { buf: &'a [u8], pos: usize }
impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() { return Err("shard file truncated".into()); }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8v(&mut self) -> std::result::Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32v(&mut self) -> std::result::Result<u32, String> {
        let b = self.take(4)?; Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64v(&mut self) -> std::result::Result<u64, String> {
        let b = self.take(8)?; Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn f32v(&mut self) -> std::result::Result<f32, String> {
        let b = self.take(4)?; Ok(f32::from_le_bytes(b.try_into().unwrap()))
    }
    fn f64v(&mut self) -> std::result::Result<f64, String> {
        let b = self.take(8)?; Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }
    fn strv(&mut self) -> std::result::Result<String, String> {
        let n = self.u32v()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

pub(crate) fn serialize_shard(sh: &Shard, manifest_fp: u64, docset_fp: u64) -> Vec<u8> {
    serialize_shard_ver(sh, manifest_fp, docset_fp, SHARD_VERSION)
}

/// Serialize at a chosen layout version. Tests use it to produce a genuine
/// v8/v9 snapshot and prove the current reader still opens it.
pub(crate) fn serialize_shard_ver(sh: &Shard, manifest_fp: u64, docset_fp: u64, ver: u32) -> Vec<u8> {
    let mut w = BinWriter { buf: Vec::new() };
    w.bytes(SHARD_MAGIC);
    w.u32v(ver);
    w.u64v(manifest_fp);
    w.u64v(docset_fp);
    w.u64v(sh.docs.len() as u64);
    for d in &sh.docs {
        w.strv(&d.id); w.u32v(d.version); w.u64v(d.len); w.u64v(d.fingerprint);
        w.strv(&d.collection); w.strv(&d.owner); w.strv(&d.tags.join(",")); w.u8v(d.kind);
    }
    w.u64v(sh.sections.len() as u64);
    for s in &sh.sections {
        w.u32v(s.doc as u32); w.u64v(s.start); w.u64v(s.end);
        w.u64v(s.date_min); w.u64v(s.date_max);
        if ver >= 10 {
            w.u32v(s.turn); w.strv(&s.speaker);
        }
        w.strv(&s.header);
    }
    w.u64v(sh.tiles.len() as u64);
    for t in &sh.tiles { w.u32v(t.section as u32); }
    w.u64v(sh.segs.len() as u64);
    for s in &sh.segs { w.u32v(s.section as u32); }
    for l in &sh.seg_len { w.u32v(*l); }
    w.u64v(sh.tile_keys.len() as u64);
    w.bytes(&sh.tile_keys);
    w.f64v(sh.avgdl);
    let write_map = |w: &mut BinWriter, m: &FastMap<u32, Vec<(u32, u32)>>| {
        w.u64v(m.len() as u64);
        let mut keys: Vec<&u32> = m.keys().collect();
        keys.sort();
        for k in keys {
            w.u32v(*k);
            let v = &m[k];
            w.u32v(v.len() as u32);
            for &(a, b) in v { w.u32v(a); w.u32v(b); }
        }
    };
    {
        // u32-list maps (bm25 packed, case/date seg ids): term -> count -> u32s
        let write_segs = |w: &mut BinWriter, m: &FastMap<u32, Vec<u32>>| {
            w.u64v(m.len() as u64);
            let mut keys: Vec<&u32> = m.keys().collect();
            keys.sort();
            for k in keys {
                w.u32v(*k);
                let v = &m[k];
                w.u32v(v.len() as u32);
                for &x in v { w.u32v(x); }
            }
        };
        write_segs(&mut w, &sh.postings);
        write_segs(&mut w, &sh.case_postings);
    }
    write_map(&mut w, &sh.field_postings);
    {
        let write_segs = |w: &mut BinWriter, m: &FastMap<u32, Vec<u32>>| {
            w.u64v(m.len() as u64);
            let mut keys: Vec<&u32> = m.keys().collect();
            keys.sort();
            for k in keys {
                w.u32v(*k);
                let v = &m[k];
                w.u32v(v.len() as u32);
                for &sid in v { w.u32v(sid); }
            }
        };
        write_segs(&mut w, &sh.date_postings);
    }
    w.u64v(sh.learned_keys.len() as u64);
    for key in &sh.learned_keys { for x in key { w.f32v(*x); } }
    for x in &sh.centroid_sum { w.f32v(*x); }
    let checksum = fnv_hash(&w.buf);
    w.u64v(checksum);
    w.buf
}

pub(crate) fn load_shard(root: &Path, si: usize) -> std::result::Result<(Shard, u64, u64), String> {
    let path = root.join(INDEX_DIR).join(format!("shard-{si:02}.bin"));
    let buf = std::fs::read(&path).map_err(|e| format!("{e}"))?;
    load_shard_bytes(&buf)
}

/// Decode one shard snapshot. Accepts v8 and v9 (same layout, older heading
/// detection) as well as the current v10, which adds turn/speaker metadata.
pub(crate) fn load_shard_bytes(buf: &[u8]) -> std::result::Result<(Shard, u64, u64), String> {
    if buf.len() < 8 { return Err("shard file too small".into()); }
    let (body, trailer) = buf.split_at(buf.len() - 8);
    let stored = u64::from_le_bytes(trailer.try_into().unwrap());
    if fnv_hash(body) != stored { return Err("shard checksum mismatch".into()); }
    let mut r = BinReader { buf: body, pos: 0 };
    if r.take(8)? != SHARD_MAGIC { return Err("bad shard magic".into()); }
    let ver = r.u32v()?;
    if !(SHARD_MIN_VERSION..=SHARD_VERSION).contains(&ver) {
        return Err(format!("shard version {ver}"));
    }
    let mfp = r.u64v()?;
    let dfp = r.u64v()?;
    let read_map = |r: &mut BinReader| -> std::result::Result<FastMap<u32, Vec<(u32, u32)>>, String> {
        let n = r.u64v()? as usize;
        let mut m = FastMap::default(); m.reserve(n);
        for _ in 0..n {
            let k = r.u32v()?;
            let cnt = r.u32v()? as usize;
            let raw = r.take(cnt * 8)?;
            let mut v = Vec::with_capacity(cnt);
            v.extend(raw.as_chunks::<8>().0.iter().map(|c| (
                u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
            )));
            m.insert(k, v);
        }
        Ok(m)
    };
    let ndocs = r.u64v()? as usize;
    let mut docs = Vec::with_capacity(ndocs);
    for _ in 0..ndocs {
        let id = r.strv();
        let version = r.u32v()?;
        let len = r.u64v()?;
        let fingerprint = r.u64v()?;
        let collection = r.strv()?;
        let owner = r.strv()?;
        let tags_s = r.strv()?;
        let kind = r.u8v()?;
        let id = id?;
        let tags = if tags_s.is_empty() { Vec::new() } else { tags_s.split(',').map(|s| s.to_string()).collect() };
        docs.push(DocMeta { id, version, len, fingerprint, collection, owner, tags, kind });
    }
    let nsec = r.u64v()? as usize;
    let mut sections = Vec::with_capacity(nsec);
    for _ in 0..nsec {
        let doc = r.u32v()? as usize;
        let start = r.u64v()?;
        let end = r.u64v()?;
        let date_min = r.u64v()?;
        let date_max = r.u64v()?;
        let (turn, speaker, header) = if ver >= 10 {
            let turn = r.u32v()?;
            let speaker = r.strv()?;
            (turn, speaker, r.strv()?)
        } else {
            (0u32, String::new(), r.strv()?)
        };
        sections.push(Section { doc, start, end, header, date_min, date_max, turn, speaker });
    }
    let ntile = r.u64v()? as usize;
    let mut tiles = Vec::with_capacity(ntile);
    for _ in 0..ntile { tiles.push(TileMeta { section: r.u32v()? as usize }); }
    let nseg = r.u64v()? as usize;
    let mut segs = Vec::with_capacity(nseg);
    for _ in 0..nseg { segs.push(SegMeta { section: r.u32v()? as usize }); }
    let mut seg_len = Vec::with_capacity(nseg);
    for _ in 0..nseg { seg_len.push(r.u32v()?); }
    let nkeys = r.u64v()? as usize;
    let tile_keys = r.take(nkeys)?.to_vec();
    if tile_keys.len() != ntile * DIM { return Err("shard tile_keys length mismatch".into()); }
    let avgdl = r.f64v()?;
    let read_segs = |r: &mut BinReader| -> std::result::Result<FastMap<u32, Vec<u32>>, String> {
        let n = r.u64v()? as usize;
        let mut m = FastMap::default();
        m.reserve(n);
        for _ in 0..n {
            let k = r.u32v()?;
            let cnt = r.u32v()? as usize;
            let raw = r.take(cnt * 4)?;
            let v: Vec<u32> = raw.as_chunks::<4>().0.iter()
                .map(|c| u32::from_le_bytes(*c)).collect();
            m.insert(k, v);
        }
        Ok(m)
    };
    let postings = read_segs(&mut r)?;
    let case_postings = read_segs(&mut r)?;
    let field_postings = read_map(&mut r)?;
    let date_postings = read_segs(&mut r)?;
    let nlearn = r.u64v()? as usize;
    let mut learned_keys = Vec::with_capacity(nlearn);
    for _ in 0..nlearn {
        let mut key = [0f32; learned::LDIM];
        for slot in key.iter_mut() { *slot = r.f32v()?; }
        learned_keys.push(key);
    }
    let mut centroid_sum = [0f32; DIM];
    for slot in centroid_sum.iter_mut() { *slot = r.f32v()?; }
    Ok((Shard { docs, dead: Vec::new(), sections, tiles, segs, seg_len, seg_norm: Vec::new(), tile_keys, postings,
        case_postings, field_postings, date_postings, learned_keys, avgdl,
        sec_len: Vec::new(), sec_hlen: Vec::new(), avg_sec_len: 1.0, avg_hlen: 1.0,
        centroid_sum }, mfp, dfp))
}
