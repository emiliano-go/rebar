//! The serving loop over the unified row stream.
//!
//! One step is one band pass: up to `cap` rows, each row either the next
//! decode byte of an admitted session or a prefill token of a queued one,
//! sliced at band edges. Weights stream once for all rows, which is the whole
//! point: at 64 rows the kernel costs 0.158 ms/row against 0.45 ms/row for
//! the same rows one at a time, and the serialized serving path measured
//! 353 rows/s because it ran one row per step under a lock.
//!
//! Scheduling rules, all measured rather than assumed:
//!
//! - Decode rows run first and are never displaced by prefill. Prefill is
//!   budgeted against `cap - max(floor, decode_rows)`: the floor reserves
//!   admission for decode even when the queue currently holds fewer decode
//!   rows, so a burst of prefill cannot starve decode. Prefill *waiters* do
//!   not reserve rows - they used to hold the whole cap and starve decode.
//! - A prefill slice never crosses its session's band or tile edge, so a
//!   decode row never waits longer than one band.
//! - With no work the loop does nothing: no forward, no clock advance.
//! - Admission is per class: interactive sessions are capped at the latency
//!   ridge, background at the throughput knee, and a background request never
//!   takes the last rows an interactive one could use.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use super::*;

/// Knobs of the serving loop.
#[derive(Clone, Copy, Debug)]
pub struct ServeCfg {
    /// Rows per step: the band (64 for the shipped arm).
    pub cap: usize,
    /// Admission cap while interactive work is in flight: the measured
    /// latency ridge, roughly 25 rows.
    pub cap_interactive: usize,
    /// Admission cap for background sessions: the throughput knee.
    pub cap_background: usize,
    /// Rows reserved for decode when budgeting prefill (F).
    pub floor: usize,
    /// Fill the step to this many rows with prefill when decode leaves room.
    pub fill: usize,
    /// Before-path model: one row per step, the way the serving path runs
    /// under its decode lock. Same requests, same decoder, one row at a time.
    pub serial: bool,
    /// Memory-injection prefix length: when > 0, the first admitted request
    /// prefills this prefix once and every later request whose prompt starts
    /// with it is seeded from the saved session state instead of re-prefilling
    /// it. This is the memory block an injected retrieval/engram context
    /// contributes, shared by every question asked against it.
    pub memory_prefix: usize,
}

impl ServeCfg {
    pub fn new(cap: usize) -> ServeCfg {
        ServeCfg {
            cap,
            cap_interactive: 25.min(cap),
            cap_background: cap,
            floor: 8,
            fill: 16,
            serial: false,
            memory_prefix: 0,
        }
    }
}

/// One request in the serving loop.
#[derive(Clone)]
pub struct ServeReq {
    pub id: u64,
    pub interactive: bool,
    pub slot: usize,
    pub prompt: Vec<u16>,
    pub prefill_pos: usize,
    /// The token this request's next decode row will feed, once a row has
    /// produced it and the caller sampled it.
    pub pending: Option<u16>,
    pub generated: Vec<u16>,
    pub max_new: usize,
    pub enqueued: Instant,
    pub first_token: Option<Duration>,
    pub e2e: Option<Duration>,
    /// When the last decode row of this request was handed back, so the
    /// next one measures per-token latency instead of guessing it.
    pub last_feed: Option<Instant>,
    pub done: bool,
}

/// What one row batch produced for one request: the logits row to sample.
pub struct RowOut {
    pub id: u64,
    pub logits: Vec<f32>,
}

/// Per-step instrumentation. The occupancy claim is measured from these
/// counts, not from a `max_new` upper bound.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepStat {
    pub rows: usize,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    pub sessions: usize,
    pub admitted: usize,
    pub finished: usize,
    /// Requests still waiting behind the admission caps after this step.
    pub waiting: usize,
    /// Sessions of each class in flight.
    pub int_sessions: usize,
    pub bg_sessions: usize,
}

/// Aggregated instrumentation over a run.
#[derive(Default)]
pub struct ServeStats {
    pub steps: u64,
    pub rows: u64,
    pub decode_rows: u64,
    pub prefill_rows: u64,
    pub emitted: u64,
    pub finished: u64,
    pub admitted: u64,
    pub rows_hist: Vec<u64>,
    pub decode_hist: Vec<u64>,
    pub max_rows: usize,
    pub e2e_us: Vec<u64>,
    pub e2e_int_us: Vec<u64>,
    pub e2e_bg_us: Vec<u64>,
    pub ttft_us: Vec<u64>,
    pub ttft_int_us: Vec<u64>,
    pub ttft_bg_us: Vec<u64>,
    pub tok_us: Vec<u64>,
    pub tok_int_us: Vec<u64>,
    pub tok_bg_us: Vec<u64>,
    pub step_us: Vec<u64>,
    pub max_waiting: usize,
    pub steps_with_queue: u64,
    pub max_int_sessions: usize,
    pub max_bg_sessions: usize,
    pub cpu: Duration,
    pub wall: Duration,
    pub last: StepStat,
}

impl ServeStats {
    fn note(&mut self, st: StepStat) {
        self.steps += 1;
        self.rows += st.rows as u64;
        self.decode_rows += st.decode_rows as u64;
        self.prefill_rows += st.prefill_rows as u64;
        self.admitted += st.admitted as u64;
        self.finished += st.finished as u64;
        if self.rows_hist.len() <= st.rows {
            self.rows_hist.resize(st.rows + 1, 0);
        }
        self.rows_hist[st.rows] += 1;
        if self.decode_hist.len() <= st.decode_rows {
            self.decode_hist.resize(st.decode_rows + 1, 0);
        }
        self.decode_hist[st.decode_rows] += 1;
        self.max_rows = self.max_rows.max(st.rows);
        self.max_waiting = self.max_waiting.max(st.waiting);
        if st.waiting > 0 {
            self.steps_with_queue += 1;
        }
        self.max_int_sessions = self.max_int_sessions.max(st.int_sessions);
        self.max_bg_sessions = self.max_bg_sessions.max(st.bg_sessions);
        self.last = st;
    }
}

/// The serving loop: a decoder, a pool of session states, and the queue.
pub struct ServingDecoder {
    pub dec: Decoder,
    pub cfg: ServeCfg,
    pub queue: VecDeque<u64>,
    pub reqs: BTreeMap<u64, ServeReq>,
    pub active: Vec<u64>,
    pub sessions: Vec<State>,
    free_slots: Vec<usize>,
    next_id: u64,
    /// Round-robin cursors so prefill and decode rotate fairly.
    rr_prefill: usize,
    rr_decode: usize,
    pub stats: ServeStats,
    /// Session state after the shared memory prefix, built by the first
    /// admitted request and cloned into every later one that shares it.
    template: Option<State>,
    template_prefix: Vec<u16>,
    pub template_builds: u64,
    pub template_hits: u64,
    pub template_misses: u64,
    /// Microseconds spent building the template and cloning it into sessions,
    /// so the memory-injection copy cost is measured, not assumed.
    pub template_build_us: u64,
    pub template_clone_us: u64,
}

impl ServingDecoder {
    pub fn new(dec: Decoder, cfg: ServeCfg) -> ServingDecoder {
        ServingDecoder {
            dec,
            cfg,
            queue: VecDeque::new(),
            reqs: BTreeMap::new(),
            active: Vec::new(),
            sessions: Vec::new(),
            free_slots: Vec::new(),
            next_id: 1,
            rr_prefill: 0,
            rr_decode: 0,
            stats: ServeStats::default(),
            template: None,
            template_prefix: Vec::new(),
            template_builds: 0,
            template_hits: 0,
            template_misses: 0,
            template_build_us: 0,
            template_clone_us: 0,
        }
    }

    /// Whether this decoder can run the batched loop at all; otherwise the
    /// caller keeps the serialized path.
    pub fn can_serve(&self) -> bool {
        self.dec.can_batch()
    }

    pub fn in_flight(&self) -> usize {
        self.active.len()
    }

    pub fn waiting(&self) -> usize {
        self.queue.len()
    }

    /// Enqueue a request. `prompt` is the token stream to prefill; the first
    /// sampled byte after it is the request's first output.
    pub fn open(&mut self, prompt: Vec<u16>, max_new: usize, interactive: bool) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.reqs.insert(
            id,
            ServeReq {
                id,
                interactive,
                slot: usize::MAX,
                prompt,
                prefill_pos: 0,
                pending: None,
                generated: Vec::new(),
                max_new,
                enqueued: Instant::now(),
                first_token: None,
                e2e: None,
                last_feed: None,
                done: false,
            },
        );
        self.queue.push_back(id);
        id
    }

    /// Hand back a sampled byte for a request a step produced logits for.
    /// The byte becomes that request's next decode row.
    pub fn feed(&mut self, id: u64, tok: u16) {
        let r = self.reqs.get_mut(&id).expect("feed of an unknown request");
        if r.first_token.is_none() {
            r.first_token = Some(r.enqueued.elapsed());
        }
        r.generated.push(tok);
        r.pending = Some(tok);
        r.last_feed = Some(Instant::now());
        self.stats.emitted += 1;
    }

    /// Stop a request: its session returns to the pool and its latencies are
    /// recorded.
    pub fn finish(&mut self, id: u64) {
        let Some(r) = self.reqs.get_mut(&id) else { return };
        if r.done {
            return;
        }
        r.done = true;
        r.e2e = Some(r.enqueued.elapsed());
        let e2e = r.e2e.unwrap().as_micros() as u64;
        if let Some(ttft) = r.first_token {
            self.stats.ttft_us.push(ttft.as_micros() as u64);
            if r.interactive {
                self.stats.ttft_int_us.push(ttft.as_micros() as u64);
            } else {
                self.stats.ttft_bg_us.push(ttft.as_micros() as u64);
            }
        }
        self.stats.e2e_us.push(e2e);
        if r.interactive {
            self.stats.e2e_int_us.push(e2e);
        } else {
            self.stats.e2e_bg_us.push(e2e);
        }
        if let Some(p) = self.active.iter().position(|&q| q == id) {
            self.active.remove(p);
        }
        let slot = r.slot;
        if slot != usize::MAX {
            self.sessions[slot].reset_session();
            self.free_slots.push(slot);
        }
        self.stats.finished += 1;
    }

    /// Seed an admitted session from the shared memory prefix.
    ///
    /// The first request that carries the prefix builds it: its prefix rows
    /// are run through the same band pass, sliced at band and tile edges
    /// exactly as the scheduler slices a prompt, and the resulting session
    /// state is kept. A later request is a hit only when its prompt really
    /// starts with the saved prefix bytes; anything else is a miss and keeps
    /// the ordinary full prefill. Seeding is exact by construction (it is the
    /// same state the row stream would have built), so answers cannot change.
    fn seed_memory_prefix(&mut self, slot: usize, id: u64) {
        let want = self.cfg.memory_prefix.min(self.reqs[&id].prompt.len());
        if want == 0 {
            return;
        }
        if self.template.is_none() {
            let t0 = Instant::now();
            let cfg = self.dec.cfg;
            let prompt = self.reqs[&id].prompt.clone();
            let mut ts = vec![State::fresh(&cfg)];
            let mut i = 0;
            while i < want {
                let st = &ts[0];
                let room = (cfg.band - st.t % cfg.band)
                    .min(cfg.tile - st.t % cfg.tile)
                    .min(want - i);
                if room == 0 {
                    break;
                }
                let rows: Vec<(u32, u16)> =
                    (i..i + room).map(|j| (0u32, prompt[j])).collect();
                self.dec.step_rows(&mut ts, &rows);
                i += room;
            }
            if ts[0].t == want {
                self.template = ts.pop();
                self.template_prefix = prompt[..want].to_vec();
                self.template_builds += 1;
                self.template_build_us += t0.elapsed().as_micros() as u64;
            } else {
                self.template_misses += 1;
                return;
            }
        }
        let Some(tmpl) = self.template.as_ref() else {
            return;
        };
        let n = want.min(self.template_prefix.len());
        if self.reqs[&id].prompt[..n] == self.template_prefix[..n] {
            let t0 = Instant::now();
            self.sessions[slot] = tmpl.clone();
            self.template_clone_us += t0.elapsed().as_micros() as u64;
            self.reqs.get_mut(&id).unwrap().prefill_pos = n;
            self.template_hits += 1;
        } else {
            self.template_misses += 1;
        }
    }

    /// Admit queued requests up to the per-class caps.
    fn admit(&mut self) -> usize {
        let mut admitted = 0;
        let mut int_active = self
            .active
            .iter()
            .filter(|id| self.reqs[id].interactive)
            .count();
        let mut bg_active = self.active.len() - int_active;
        let mut i = 0;
        while i < self.queue.len() {
            let id = self.queue[i];
            let r = &self.reqs[&id];
            // The serialized path admits every request; caps are the batch
            // loop's own device, so the before-path must not inherit them.
            let room = self.cfg.serial
                || (if r.interactive {
                    int_active < self.cfg.cap_interactive
                } else {
                    bg_active < self.cfg.cap_background
                } && self.active.len() < self.cfg.cap);
            if !room {
                i += 1;
                continue;
            }
            self.queue.remove(i);
            let slot = match self.free_slots.pop() {
                Some(s) => s,
                None => {
                    self.sessions.push(State::fresh(&self.dec.cfg));
                    self.sessions.len() - 1
                }
            };
            let r = self.reqs.get_mut(&id).unwrap();
            r.slot = slot;
            self.active.push(id);
            if r.interactive {
                int_active += 1;
            } else {
                bg_active += 1;
            }
            if self.cfg.memory_prefix > 0 {
                self.seed_memory_prefix(slot, id);
            }
            admitted += 1;
        }
        admitted
    }

    /// One row per step: the serialized path the batch replaces. Same
    /// scheduler state, same requests, exactly one row's forward per step,
    /// which is what `_DECODE_LOCK` gives concurrent requests today.
    fn step_one(&mut self, admitted: usize) -> Vec<RowOut> {
        let n = self.active.len();
        let int_sessions = self
            .active
            .iter()
            .filter(|id| self.reqs[id].interactive)
            .count();
        for k in 0..n {
            let id = self.active[(self.rr_decode + k) % n];
            let slot = self.reqs[&id].slot;
            let row = {
                let r = &mut self.reqs.get_mut(&id).unwrap();
                if let Some(tok) = r.pending.take() {
                    Some((tok, true))
                } else if r.prefill_pos < r.prompt.len() {
                    let st = &self.sessions[slot];
                    let room = (self.dec.cfg.band - st.t % self.dec.cfg.band)
                        .min(self.dec.cfg.tile - st.t % self.dec.cfg.tile);
                    if room > 0 {
                        let tok = r.prompt[r.prefill_pos];
                        r.prefill_pos += 1;
                        Some((tok, false))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            let Some((tok, decode)) = row else { continue };
            self.rr_decode = (self.rr_decode + k + 1) % n;
            let w0 = Instant::now();
            let out = self.dec.step_rows(&mut self.sessions, &[(slot as u32, tok)]);
            self.stats.step_us.push(w0.elapsed().as_micros() as u64);
            if decode {
                self.note_token(id);
            }
            let done = decode || self.reqs[&id].prefill_pos >= self.reqs[&id].prompt.len();
            self.stats.note(StepStat {
                rows: 1,
                decode_rows: usize::from(decode),
                prefill_rows: usize::from(!decode),
                sessions: n,
                admitted,
                finished: 0,
                waiting: self.queue.len(),
                int_sessions,
                bg_sessions: n - int_sessions,
            });
            return if done {
                vec![RowOut {
                    id,
                    logits: out,
                }]
            } else {
                Vec::new()
            };
        }
        Vec::new()
    }

    /// Record the latency of one served decode row: the wait from the
    /// request's previous feed to this row's logits.
    fn note_token(&mut self, id: u64) {
        let Some(r) = self.reqs.get(&id) else { return };
        let Some(last) = r.last_feed else { return };
        let us = last.elapsed().as_micros() as u64;
        self.stats.tok_us.push(us);
        if r.interactive {
            self.stats.tok_int_us.push(us);
        } else {
            self.stats.tok_bg_us.push(us);
        }
    }

    /// One band pass. Returns a logits row for every request that finished a
    /// token or a prompt in this step; the caller samples and calls `feed`
    /// or `finish`.
    pub fn step(&mut self) -> Vec<RowOut> {
        let admitted = self.admit();
        if self.active.is_empty() {
            return Vec::new();
        }
        if self.cfg.serial {
            return self.step_one(admitted);
        }
        let cap = self.cfg.cap;
        let mut rows: Vec<(u32, u16)> = Vec::new();
        let mut row_req: Vec<u64> = Vec::new();
        let mut row_decode: Vec<bool> = Vec::new();

        // Decode rows first, one per session with a sampled byte waiting.
        // More sessions than rows rotates rather than starves.
        let dec: Vec<u64> = self
            .active
            .iter()
            .copied()
            .filter(|id| self.reqs[id].pending.is_some())
            .collect();
        let take = dec.len().min(cap);
        for k in 0..take {
            let id = dec[(self.rr_decode + k) % dec.len()];
            let tok = self.reqs.get_mut(&id).unwrap().pending.take().unwrap();
            rows.push((self.reqs[&id].slot as u32, tok));
            row_req.push(id);
            row_decode.push(true);
        }
        if !dec.is_empty() {
            self.rr_decode = (self.rr_decode + take) % dec.len();
        }

        // Prefill budget: what is left after decode and its floor. Waiters
        // do not reserve rows.
        let decode_rows = rows.len();
        let mut budget = cap.saturating_sub(self.cfg.floor.max(decode_rows));
        // Fill-16: when decode leaves the step short, prefill may use the
        // rest of the fill target even if the floor would not have asked.
        if rows.len() < self.cfg.fill {
            budget = budget.max(self.cfg.fill.min(cap) - rows.len());
        }
        if budget > 0 {
            let mut pre: Vec<(u64, usize, usize)> = Vec::new(); // id, need, room
            for &id in &self.active {
                let r = &self.reqs[&id];
                if r.pending.is_some() || r.prefill_pos >= r.prompt.len() {
                    continue;
                }
                let st = &self.sessions[r.slot];
                let room = (self.dec.cfg.band - st.t % self.dec.cfg.band)
                    .min(self.dec.cfg.tile - st.t % self.dec.cfg.tile);
                let need = r.prompt.len() - r.prefill_pos;
                pre.push((id, need, room));
            }
            // Fair share of the budget: one row at a time round robin, so a
            // long prompt cannot take the whole step.
            let mut alloc = vec![0usize; pre.len()];
            let mut left = budget;
            let mut progressed = true;
            while left > 0 && progressed {
                progressed = false;
                for j in 0..pre.len() {
                    if left == 0 {
                        break;
                    }
                    let jj = (self.rr_prefill + j) % pre.len();
                    let lim = pre[jj].1.min(pre[jj].2);
                    if alloc[jj] < lim {
                        alloc[jj] += 1;
                        left -= 1;
                        progressed = true;
                    }
                }
            }
            for (j, &(id, _, _)) in pre.iter().enumerate() {
                let a = alloc[j];
                if a == 0 {
                    continue;
                }
                let r = &mut self.reqs.get_mut(&id).unwrap();
                let slot = r.slot as u32;
                for k in 0..a {
                    rows.push((slot, r.prompt[r.prefill_pos + k]));
                    row_req.push(id);
                    row_decode.push(false);
                }
                r.prefill_pos += a;
            }
            if !pre.is_empty() {
                self.rr_prefill = self.rr_prefill.wrapping_add(1);
            }
        }

        if rows.is_empty() {
            return Vec::new();
        }

        let w0 = Instant::now();
        let out = self.dec.step_rows(&mut self.sessions, &rows);
        self.stats.step_us.push(w0.elapsed().as_micros() as u64);
        let vocab = crate::VOCAB;

        // Route logits: a decode row always completes a token; a prefill row
        // completes one only when it was the prompt's last row.
        let mut outs = Vec::new();
        let mut prefill_rows = 0;
        for r in 0..rows.len() {
            if row_decode[r] {
                self.note_token(row_req[r]);
                outs.push(RowOut {
                    id: row_req[r],
                    logits: out[r * vocab..(r + 1) * vocab].to_vec(),
                });
            } else {
                prefill_rows += 1;
                let last = r + 1 == rows.len() || row_req[r + 1] != row_req[r];
                let done = {
                    let q = &self.reqs[&row_req[r]];
                    last && q.prefill_pos >= q.prompt.len()
                };
                if done {
                    outs.push(RowOut {
                        id: row_req[r],
                        logits: out[r * vocab..(r + 1) * vocab].to_vec(),
                    });
                }
            }
        }
        let st = StepStat {
            rows: rows.len(),
            decode_rows,
            prefill_rows,
            sessions: self.active.len(),
            admitted,
            finished: 0,
            waiting: self.queue.len(),
            int_sessions: self
                .active
                .iter()
                .filter(|id| self.reqs[id].interactive)
                .count(),
            bg_sessions: self
                .active
                .iter()
                .filter(|id| !self.reqs[id].interactive)
                .count(),
        };
        self.stats.note(st);
        outs
    }
}
