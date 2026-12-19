//! Archive integration of the entity-passage PPR channel: per-shard graph
//! lifecycle (lazy open, sidecar validation, rebuild) and the cross-shard
//! query view.
//!
//! A shard's graph is persisted beside its shard sidecar and rebuilt from
//! that shard's live sections. At query time the shard graphs are merged into
//! one immutable [`GlobalPpr`] view: sections keep a dense id that maps back
//! to `(shard, section)`, and entities are keyed by `(owner, alias)` so the
//! same name under two tenants stays two nodes. The merge is what lets a
//! two-hop bridge cross a shard boundary (Alice in shard 3, Acme in shard 9);
//! a per-shard walk alone could never connect them.

use super::*;
use ppr::{GlobalPpr, PprConfig, PprGraph, PprMention};
use std::sync::Arc;

/// Bytes of section text read per rebuild batch: bounds the transient
/// allocation while a shard's graph is rebuilt from its documents.
const PPR_REBUILD_BATCH_BYTES: u64 = 8 << 20;
/// Sections per rebuild batch (whichever bound is hit first).
const PPR_REBUILD_BATCH_SECTIONS: usize = 512;

/// Sidecar key: the stored document set *and* which rows are live. A
/// tombstone (or a new version replacing an old one) changes the live set
/// without changing `docs`, so the plain document-set fingerprint would
/// resurrect a graph that still walks dead sections.
fn ppr_docset_fp(sh: &Shard) -> u64 {
    let mut h = docset_fp(&sh.docs);
    for (i, d) in sh.docs.iter().enumerate() {
        let live = sh.live(i);
        fnv_update(&mut h, &[live as u8]);
        if live {
            fnv_update(&mut h, d.id.as_bytes());
            fnv_update(&mut h, &d.version.to_le_bytes());
        }
    }
    h
}

fn ppr_scope_active(scope: &QueryScope) -> bool {
    !scope.doc_ids.is_empty() || !scope.collections.is_empty()
        || !scope.owners.is_empty() || !scope.tags_any.is_empty()
        || scope.after.is_some() || scope.before.is_some()
}

/// Resident set size in KiB, read from `/proc` on Linux (the deployment
/// target); 0 where the platform does not expose it. Reported by `ppr-info`
/// so the channel's memory cost is a measured number, not an estimate.
fn rss_kb() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm").ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()));
    // Linux reports resident pages; 4 KiB is the page size on the supported
    // x86_64/aarch64 targets.
    pages.map(|p| p * 4).unwrap_or(0)
}

impl Archive {
    pub fn ppr_enabled(&self) -> bool { self.ppr.cfg.enabled }
    pub fn ppr_config(&self) -> &PprConfig { &self.ppr.cfg }

    /// The shard's graph, opened lazily on first use. `None` means the
    /// channel is disabled or the graph could not be built: every caller
    /// degrades to the six-channel result rather than failing the query.
    pub fn ppr_graph(&self, si: usize) -> Option<Arc<PprGraph>> {
        if !self.ppr.cfg.enabled { return None; }
        if let Some(g) = self.ppr.cached(si) { return Some(g); }
        let g = self.load_or_build_ppr(si);
        self.ppr.store(si, g)
    }

    /// Sidecar first (validated by version, live document-set fingerprint
    /// and section count), then a rebuild from this shard's live sections.
    /// A rejected sidecar counts as `corrupt` and is overwritten by the
    /// rebuild, so the next open is a plain load.
    fn load_or_build_ppr(&self, si: usize) -> Option<Arc<PprGraph>> {
        let sh = &self.shards[si];
        let dfp = ppr_docset_fp(sh);
        let path = ppr::sidecar_path(&self.root, si);
        if path.exists() {
            match PprGraph::read(&path, dfp, sh.sections.len()) {
                Ok(g) => {
                    self.ppr.stats.loads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(Arc::new(g));
                }
                Err(_) => {
                    self.ppr.stats.corrupt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let g = self.build_ppr_graph(si)?;
        if self.ppr.cfg.persist {
            let _ = g.write(&path, dfp);
        }
        self.ppr.stats.builds.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Arc::new(g))
    }

    /// Rebuild one shard's graph from the archive itself: owners from the
    /// shard's document rows, entities from the exact section bytes (fetched
    /// in bounded batches), dead sections left empty so section ids stay
    /// aligned with `shard.sections`.
    fn build_ppr_graph(&self, si: usize) -> Option<PprGraph> {
        let sh = &self.shards[si];
        if sh.sections.is_empty() { return None; }
        let mut owners: Vec<String> = Vec::new();
        let mut owner_id: FastMap<String, u32> = FastMap::default();
        for d in &sh.docs {
            if !owner_id.contains_key(&d.owner) {
                owner_id.insert(d.owner.clone(), owners.len() as u32);
                owners.push(d.owner.clone());
            }
        }
        let mut mentions: Vec<PprMention> = Vec::new();
        let mut refs: Vec<SourceRef> = Vec::new();
        let mut slots: Vec<(u32, u32)> = Vec::new(); // (section, owner)
        let mut batch_bytes: u64 = 0;
        let flush = |refs: &mut Vec<SourceRef>, slots: &mut Vec<(u32, u32)>,
                     batch_bytes: &mut u64, mentions: &mut Vec<PprMention>| -> Result<()> {
            if refs.is_empty() { return Ok(()); }
            let texts = self.fetch_many(refs)?;
            for ((sec, owner), bytes) in slots.iter().zip(texts.iter()) {
                let text = String::from_utf8_lossy(bytes);
                let entities = ppr::extract_entities(
                    &text, self.ppr.cfg.max_entities_per_section);
                if !entities.is_empty() {
                    mentions.push(PprMention { section: *sec, owner: *owner, entities });
                }
            }
            refs.clear();
            slots.clear();
            *batch_bytes = 0;
            Ok(())
        };
        for (idx, sec) in sh.sections.iter().enumerate() {
            if !sh.live(sec.doc) || sec.start >= sec.end { continue; }
            let doc = &sh.docs[sec.doc];
            let len = sec.end - sec.start;
            if len > PPR_REBUILD_BATCH_BYTES && !refs.is_empty()
                && flush(&mut refs, &mut slots, &mut batch_bytes, &mut mentions).is_err() {
                return None;
            }
            refs.push(SourceRef { doc_id: doc.id.clone(), version: doc.version,
                start: sec.start, end: sec.end, section: sec.header.clone() });
            slots.push((idx as u32, owner_id.get(&doc.owner).copied().unwrap_or(0)));
            batch_bytes += len;
            if (batch_bytes >= PPR_REBUILD_BATCH_BYTES
                || slots.len() >= PPR_REBUILD_BATCH_SECTIONS)
                && flush(&mut refs, &mut slots, &mut batch_bytes, &mut mentions).is_err() {
                return None;
            }
        }
        if flush(&mut refs, &mut slots, &mut batch_bytes, &mut mentions).is_err() {
            return None;
        }
        Some(PprGraph::build(sh.sections.len(), &mentions, owners, self.ppr.cfg.max_edges))
    }

    /// Drop every cached graph and rebuild all shards now (ops command).
    pub fn rebuild_ppr(&self) -> Result<()> {
        if !self.ppr.cfg.enabled { return Ok(()); }
        self.ppr.invalidate_all();
        for si in 0..self.nshards {
            let _ = self.ppr_graph(si);
        }
        let _ = self.ppr_global(None);
        Ok(())
    }

    /// Key of the merged view: the shards the current scope can cite. A
    /// doc-scoped query must not force every shard's graph open.
    fn ppr_shard_key(&self, mask: Option<&ScopeMask>) -> u64 {
        let mut buf: Vec<u8> = Vec::new();
        for si in 0..self.nshards {
            let keep = mask.map(|m| m.shards_any.get(si).copied().unwrap_or(false))
                .unwrap_or(true);
            if keep { buf.extend_from_slice(&(si as u32).to_le_bytes()); }
        }
        fnv_hash(&buf)
    }

    /// The merged cross-shard graph for this scope, built lazily from the
    /// shard graphs and cached until the archive changes.
    pub(crate) fn ppr_global(&self, mask: Option<&ScopeMask>) -> Option<Arc<GlobalPpr>> {
        if !self.ppr.cfg.enabled { return None; }
        let key = self.ppr_shard_key(mask);
        if let Some((k, g)) = self.ppr.global_cached() {
            if k == key { return Some(g); }
        }
        let g = self.build_global_ppr(mask)?;
        Some(self.ppr.store_global(key, Arc::new(g)))
    }

    fn build_global_ppr(&self, mask: Option<&ScopeMask>) -> Option<GlobalPpr> {
        let cap = self.ppr.cfg.max_global_edges;
        let mut sections: Vec<(u32, u32)> = Vec::new();
        let mut sec_ids: FastMap<(u32, u32), u32> = FastMap::default();
        let mut owners: Vec<String> = Vec::new();
        let mut owner_ids: FastMap<String, u32> = FastMap::default();
        let mut ent_alias: Vec<String> = Vec::new();
        let mut ent_owner: Vec<u32> = Vec::new();
        let mut ent_ids: FastMap<(u32, String), u32> = FastMap::default();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        'shards: for si in 0..self.nshards {
            if mask.map(|m| !m.shards_any.get(si).copied().unwrap_or(false)).unwrap_or(false) {
                continue;
            }
            let g = match self.ppr_graph(si) { Some(g) => g, None => continue };
            let mut local_owner: Vec<u32> = Vec::with_capacity(g.owners().len());
            for o in g.owners() {
                let id = match owner_ids.get(o).copied() {
                    Some(id) => id,
                    None => {
                        let id = owners.len() as u32;
                        owners.push(o.clone());
                        owner_ids.insert(o.clone(), id);
                        id
                    }
                };
                local_owner.push(id);
            }
            for e in 0..g.n_entities() as u32 {
                let alias = g.entity_alias(e);
                let oid = local_owner.get(g.entity_owner(e) as usize).copied().unwrap_or(0);
                let gid = match ent_ids.get(&(oid, alias.to_string())).copied() {
                    Some(id) => id,
                    None => {
                        if ent_alias.len() >= ppr::PPR_HARD_MAX_ENTITIES { continue; }
                        let id = ent_alias.len() as u32;
                        ent_alias.push(alias.to_string());
                        ent_owner.push(oid);
                        ent_ids.insert((oid, alias.to_string()), id);
                        id
                    }
                };
                for &sec in g.entity_sections(e) {
                    let key = (si as u32, sec);
                    let sid = match sec_ids.get(&key).copied() {
                        Some(id) => id,
                        None => {
                            let id = sections.len() as u32;
                            sections.push(key);
                            sec_ids.insert(key, id);
                            id
                        }
                    };
                    if pairs.len() >= cap { break 'shards; }
                    pairs.push((sid, gid));
                }
            }
        }
        if pairs.is_empty() { return None; }
        let graph = PprGraph::from_parts(sections.len(), ent_alias, ent_owner,
            owners, pairs, cap);
        Some(GlobalPpr::new(graph, sections))
    }

    /// The PPR channel over the merged graph: `(packed section key, RRF
    /// delta, channel bit)`. Empty when disabled, unseeded or out of scope.
    /// Seeds are entity nodes with at least one in-scope section (scope-aware
    /// seeds), capped and ordered by node specificity `1 / degree`.
    pub(crate) fn ppr_channel(&self, q_ents: &[String],
                             mask: Option<&ScopeMask>) -> Vec<(u64, f64, u8)> {
        if q_ents.is_empty() { return Vec::new(); }
        let gp = match self.ppr_global(mask) { Some(g) => g, None => return Vec::new() };
        let g = gp.graph();
        let allowed = |gid: u32| -> bool {
            let (si, sec) = match gp.section(gid) { Some(x) => x, None => return false };
            let sh = &self.shards[si];
            sec < sh.sections.len()
                && sh.live(sh.sections[sec].doc)
                && mask.map(|m| m.section(si, sh.sections[sec].doc, &sh.sections[sec]))
                    .unwrap_or(true)
        };
        let seeds = g.seed_entities(q_ents, Some(&allowed), self.ppr.cfg.max_seeds);
        if seeds.is_empty() { return Vec::new(); }
        self.ppr.stats.queries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.ppr.stats.seeded.fetch_add(seeds.len() as u64,
            std::sync::atomic::Ordering::Relaxed);
        // The walk itself is restricted to live, in-scope sections: a
        // disallowed section can neither receive nor conduct mass.
        let allowed_secs: Vec<bool> = (0..g.n_sections() as u32).map(allowed).collect();
        let t = std::time::Instant::now();
        let mass = g.ppr_masked(&seeds, self.ppr.cfg.damping, self.ppr.cfg.iters,
            self.ppr.cfg.tol, Some(&allowed_secs));
        self.ppr.stats.last_query_us.store(
            t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        let mut ranked: Vec<(u32, f32)> = mass.iter().enumerate()
            .filter(|(gid, m)| **m > 0.0 && allowed(*gid as u32))
            .map(|(gid, m)| (gid as u32, *m))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(self.ppr.cfg.top);
        ranked.iter().enumerate()
            .filter_map(|(rank, (gid, _))| {
                let (si, sec) = gp.section(*gid)?;
                Some((((si as u64) << 32) | sec as u64,
                    self.ppr.cfg.weight / (60.0 + rank as f64), ppr::PPR_CHANNEL_BIT))
            })
            .collect()
    }

    /// The PPR channel alone over the merged graph, with provenance: used by
    /// the `ppr` CLI/daemon op and by channel-level benchmarking.
    pub fn ppr_search(&self, query: &str, k: usize, scope: &QueryScope) -> Vec<Hit> {
        if k == 0 || query.trim().is_empty() || !self.ppr.cfg.enabled {
            return Vec::new();
        }
        let q_ents = ppr::extract_entities(query, self.ppr.cfg.max_entities_per_section);
        if q_ents.is_empty() { return Vec::new(); }
        let mask = if ppr_scope_active(scope) {
            Some(ScopeMask::build(self, scope))
        } else { None };
        let mut cands: Vec<(f64, String, u64, usize, u32)> = Vec::new();
        for (key, delta, _bit) in self.ppr_channel(&q_ents, mask.as_ref()) {
            let si = (key >> 32) as usize;
            let sec = (key & 0xffff_ffff) as usize;
            let sh = &self.shards[si];
            let sd = &sh.sections[sec];
            cands.push((delta, sh.docs[sd.doc].id.clone(), sd.start, si, sec as u32));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        cands.truncate(k);
        cands.into_iter().map(|(score, _, _, si, sec)| {
            let s = &self.shards[si].sections[sec as usize];
            let d = &self.shards[si].docs[s.doc];
            Hit {
                source: SourceRef { doc_id: d.id.clone(), version: d.version,
                    start: s.start, end: s.end, section: s.header.clone() },
                score,
                channels: vec!["ppr".to_string()],
            }
        }).collect()
    }

    /// Graph state as JSON: gate, knobs, counters, the merged view and one
    /// row per shard (a lazy archive reports `loaded:false` for the rest).
    pub fn ppr_info(&self) -> String {
        let cfg = &self.ppr.cfg;
        let (loads, builds, corrupt, queries, seeded) = self.ppr.stats.snapshot();
        let mut shards: Vec<String> = Vec::new();
        let mut total_ent = 0usize;
        let mut total_edges = 0usize;
        for si in 0..self.nshards {
            let cached = self.ppr.cached(si);
            let (loaded, ent, sec, edges) = match &cached {
                Some(g) => {
                    total_ent += g.n_entities();
                    total_edges += g.n_edges();
                    (true, g.n_entities(), g.n_sections(), g.n_edges())
                }
                None => (false, 0, self.shards[si].sections.len(), 0),
            };
            shards.push(format!(
                "{{\"shard\":{si},\"loaded\":{loaded},\"entities\":{ent},\"sections\":{sec},\"edges\":{edges}}}"));
        }
        let global = self.ppr.global_cached().map(|(_, g)| g);
        let (gl, ge, gs, gw, gb) = match &global {
            Some(g) => (true, g.graph().n_entities(), g.n_sections(),
                        g.graph().n_edges(), g.graph().graph_bytes()),
            None => (false, 0, 0, 0, 0),
        };
        let last_query_us = self.ppr.stats.last_query_us();
        format!(
            "{{\"enabled\":{},\"damping\":{},\"iters\":{},\"tol\":{},\"max_seeds\":{},\"top\":{},\"weight\":{},\"max_edges\":{},\"max_global_edges\":{},\"loads\":{loads},\"builds\":{builds},\"corrupt\":{corrupt},\"queries\":{queries},\"seeded\":{seeded},\"entities\":{total_ent},\"edges\":{total_edges},\"last_query_us\":{last_query_us},\"rss_kb\":{},\"global\":{{\"loaded\":{gl},\"entities\":{ge},\"sections\":{gs},\"edges\":{gw},\"bytes\":{gb}}},\"shards\":[{}]}}",
            cfg.enabled, cfg.damping, cfg.iters, cfg.tol, cfg.max_seeds, cfg.top,
            cfg.weight, cfg.max_edges, cfg.max_global_edges, rss_kb(), shards.join(","))
    }
}
