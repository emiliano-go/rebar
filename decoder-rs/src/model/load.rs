//! Decoder methods extracted from model.rs.
use super::*;

/// Checkpoint geometry resolved once at load.
struct Geometry {
    tile: usize,
    band: usize,
    window: usize,
    win_kv: usize,
    summary_tiles: usize,
    summary_rate: usize,
    sink_tiles: usize,
    index_tick: i64,
    key_order: usize,
    index_val: IndexVal,
    index_w: f32,
    index_ways: usize,
}

/// Which weight groups a load narrows to f16, and whether the f32 masters
/// survive alongside them.
///
/// The groups exist so the precision choice can be mixed instead of
/// all-or-nothing: the embedding (the lookup table and the tied output head)
/// is the most quality-sensitive tensor, so it can be narrowed on its own
/// while the trunk stays f32, or the trunk can be narrowed while the
/// embedding keeps its exact master.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct F16Cfg {
    pub emb: bool,
    pub blocks: bool,
    pub pool: bool,
    pub slow: bool,
    pub keep_masters: bool,
}

impl F16Cfg {
    pub(super) const OFF: F16Cfg = F16Cfg {
        emb: false,
        blocks: false,
        pool: false,
        slow: false,
        keep_masters: false,
    };

    #[allow(dead_code)]
    pub(super) fn all(keep_masters: bool) -> F16Cfg {
        F16Cfg {
            emb: true,
            blocks: true,
            pool: true,
            slow: true,
            keep_masters,
        }
    }

    pub(super) fn any(&self) -> bool {
        self.emb || self.blocks || self.pool || self.slow
    }

    /// `REBAR_RS_F16` selects the groups, `REBAR_RS_F16_KEEP_MASTERS` keeps
    /// the f32 copies. `1`/`true`/`all` is the global mode; `mixed` narrows
    /// only the embedding (the priority tensor); `blocks` narrows the trunk
    /// and leaves the embedding exact; a comma list (`emb,pool`) picks groups
    /// by name for measurement.
    fn from_env() -> F16Cfg {
        let keep_masters = std::env::var("REBAR_RS_F16_KEEP_MASTERS")
            .map(|v| v == "1" || v == "true")
            .unwrap_or(false);
        let raw = std::env::var("REBAR_RS_F16").unwrap_or_default();
        F16Cfg::parse(&raw, keep_masters)
    }

    /// The group list `REBAR_RS_F16` names, without touching the environment.
    pub(super) fn parse(raw: &str, keep_masters: bool) -> F16Cfg {
        let mut cfg = F16Cfg {
            keep_masters,
            ..F16Cfg::OFF
        };
        for part in raw.split(',').map(|p| p.trim().to_ascii_lowercase()) {
            match part.as_str() {
                "" | "0" | "false" | "off" => {}
                "1" | "true" | "all" | "global" => {
                    cfg.emb = true;
                    cfg.blocks = true;
                    cfg.pool = true;
                    cfg.slow = true;
                }
                // Row-count-adaptive: every group in halves, masters kept so
                // a call past the crossover can still run the f32 kernels.
                "auto" | "adaptive" => {
                    cfg.emb = true;
                    cfg.blocks = true;
                    cfg.pool = true;
                    cfg.slow = true;
                    cfg.keep_masters = true;
                }
                "mixed" | "priority" | "emb" | "embedding" => cfg.emb = true,
                "blocks" | "trunk" => {
                    cfg.blocks = true;
                    cfg.pool = true;
                    cfg.slow = true;
                }
                "pool" => cfg.pool = true,
                "slow" => cfg.slow = true,
                _ => {}
            }
        }
        cfg
    }
}

impl Decoder {
    pub fn load(path: &str) -> Result<Decoder, String> {
        Decoder::load_with_cfg(path, F16Cfg::from_env())
    }

    /// `load` with the f16 choice explicit. The environment is process-wide
    /// and tests run in parallel, so a test that compares the two precisions
    /// calls this instead of setting `REBAR_RS_F16`.
    #[cfg(test)]
    pub(super) fn load_with(path: &str, f16_mode: bool) -> Result<Decoder, String> {
        let keep_masters = std::env::var("REBAR_RS_F16_KEEP_MASTERS")
            .map(|v| v == "1" || v == "true")
            .unwrap_or(false);
        Decoder::load_with_cfg(path, if f16_mode { F16Cfg::all(keep_masters) } else { F16Cfg::OFF })
    }

    /// [`load_with`](Self::load_with) plus the f16 master choice: when
    /// `keep_masters` is set, the f32 tensors an f16 run converts are kept
    /// instead of dropped, so a caller can materialize effective weights. The
    /// arithmetic path is unchanged either way - f16 kernels still read the
    /// f16 copies - so this trades memory for inspectability, not accuracy.
    pub(super) fn load_with_cfg(path: &str, f16: F16Cfg) -> Result<Decoder, String> {
        let f16_mode = f16.any();
        let keep_masters = f16.keep_masters;
        let mut w = Weights::load(path)?;
        let d = w.find("emb.weight").map(|t| t.dims[1]).ok_or("no emb")?;
        let vocab = w.find("emb.weight").map(|t| t.dims[0]).ok_or("no emb")?;
        if vocab != VOCAB {
            return Err(format!("vocabulary is {vocab}, expected {VOCAB}"));
        }
        // Everything `find` is asked for later, before the tensors that back
        // it get moved out below.
        let ffn = w
            .find("blocks.0.mlp.w1.weight")
            .map(|t| t.dims[0])
            .ok_or("no w1")?;
        // Tensors are moved, not copied: copying them left the parsed dump
        // and the decoder's own weights alive together, which was the peak.
        let emb = w.take_owned("emb.weight");
        let emb_h = if f16.emb { Some(to_half(&emb)) } else { None };
        let mut blocks = Vec::new();
        let mut li = 0;
        while w.has(&format!("blocks.{li}.qkv.weight")) {
            let p = format!("blocks.{li}");
            let exact = w.has(&format!("{p}.sq.weight"));
            let mut b = Block {
                n1: w.need(&format!("{p}.n1.weight")),
                qkv: w.take_owned(&format!("{p}.qkv.weight")),
                qkv_h: None,
                q_norm: w.need(&format!("{p}.q_norm.weight")),
                k_norm: w.need(&format!("{p}.k_norm.weight")),
                rope_inv: w.need(&format!("{p}.rope.inv")),
                sink_k: w.need(&format!("{p}.sink_k")),
                sink_v: w.need(&format!("{p}.sink_v")),
                out: w.take_owned(&format!("{p}.out.weight")),
                out_h: None,
                n2: w.need(&format!("{p}.n2.weight")),
                w1: w.take_owned(&format!("{p}.mlp.w1.weight")),
                w1_h: None,
                w2: w.take_owned(&format!("{p}.mlp.w2.weight")),
                w2_h: None,
                w3: w.take_owned(&format!("{p}.mlp.w3.weight")),
                w3_h: None,
                sq: if exact {
                    Some(w.need(&format!("{p}.sq.weight")))
                } else {
                    None
                },
                sq_h: None,
                sg_w: if exact {
                    Some(w.need(&format!("{p}.sg.weight")))
                } else {
                    None
                },
                sg_b: if exact {
                    w.scalar(&format!("{p}.sg.bias"))
                } else {
                    0.0
                },
            };
            if f16.blocks {
                b.qkv_h = Some(to_half(&b.qkv));
                b.out_h = Some(to_half(&b.out));
                b.w1_h = Some(to_half(&b.w1));
                b.w2_h = Some(to_half(&b.w2));
                b.w3_h = Some(to_half(&b.w3));
                if !keep_masters {
                    // Keep one representation, not two: these are the bytes
                    // that decode actually reads, so the f32 copy is dead
                    // weight. A caller that may materialize later opts out.
                    b.qkv = Vec::new();
                    b.out = Vec::new();
                    b.w1 = Vec::new();
                    b.w2 = Vec::new();
                    b.w3 = Vec::new();
                }
                b.sq_h = b.sq.as_ref().map(|sq| to_half(sq));
            }
            blocks.push(b);
            li += 1;
        }
        if blocks.is_empty() {
            return Err("no blocks".into());
        }
        let layers = blocks.len();
        let sink_dims = w
            .find("blocks.0.sink_k")
            .map(|t| t.dims.clone())
            .ok_or("no sink_k")?;
        let heads = sink_dims[0];
        let sinks = sink_dims[1];
        let hd = sink_dims[2];
        if heads * hd != d {
            return Err(format!("{heads} heads of {hd} do not make {d}"));
        }
        let pool = Decoder::load_pool(&mut w, f16.pool, layers)?;
        let slow = Decoder::load_slow(&mut w, f16.slow)?;
        let ptr = Decoder::load_pointer(&mut w, d)?;
        let copy_gate = Decoder::load_copy_gate(&mut w, d)?;
        let (engram, res_engram) = Decoder::load_engrams(&mut w, d)?;
        let Geometry {
            tile,
            band,
            window,
            win_kv,
            summary_tiles,
            summary_rate,
            sink_tiles,
            index_tick,
            key_order,
            index_val,
            index_w,
            index_ways,
        } = Decoder::load_geometry(&mut w)?;
        let summary = Decoder::load_summary(&mut w, hd, summary_rate)?;
        let conv_stem = Decoder::load_conv_stem(&mut w, d)?;
        let index = Decoder::load_index(
            &mut w, d, key_order, index_val, index_w, index_ways, index_tick,
        )?;

        // Everything a loaded optional feature can do is on by default; the
        // caller narrows it with rb_set_features.
        let active_features = default_active_features(
            ptr.is_some(),
            copy_gate.is_some(),
            index.is_some(),
            engram.is_some() || res_engram.is_some(),
            summary_tiles > 0,
            conv_stem.is_some(),
        );

        let (keep, cap) = if summary_tiles > 0 {
            // The ring must hold the previous carry plus a whole tile before
            // the close compresses it; the carry itself never exceeds
            // win_kv + summary_tiles after a close.
            let keep = win_kv + summary_tiles + tile;
            (keep, keep + band)
        } else {
            (window + band + 8, window + band + 8 + band)
        };
        let cfg = Cfg {
            d,
            layers,
            heads,
            hd,
            sinks,
            tile,
            window,
            band,
            key_order,
            index_val,
            index_w,
            index_ways,
            win_kv,
            summary_tiles,
            summary_rate,
            sink_tiles,
            keep,
            cap,
            ffn,
            experts: pool.as_ref().map(|p| p.experts).unwrap_or(0),
            top_k: pool.as_ref().map(|p| p.top_k).unwrap_or(0),
            levels: slow.as_ref().map(|s| s.levels).unwrap_or(0),
            branch: 4,
        };

        let norm = w.need("norm.weight");
        let zp_w = if w.has("zp_w") {
            w.need("zp_w")
        } else {
            vec![1.0; layers]
        };
        let mut gate = |name: &str| if w.has(name) { w.scalar(name) } else { 1.0 };
        let g_bank = gate("gates.bank");
        let g_moe = gate("gates.moe");
        let g_slow = gate("gates.slow");
        let g_zp = gate("gates.zp");

        let rope_shared = blocks.windows(2).all(|w| w[0].rope_inv == w[1].rope_inv);
        // Ring invariants: every live slot plus the next worst-case call has to
        // fit, or an append would overwrite a key the mask can still see.
        if cfg.cap < cfg.keep + cfg.band || cfg.keep < cfg.band {
            return Err(format!(
                "geometry window={} band={} gives keep={} cap={}: the ring cannot hold a call",
                cfg.window, cfg.band, cfg.keep, cfg.cap
            ));
        }
        // One calloc per ring, never a clone of a first ring: `vec![inner; n]`
        // copies `inner` n-1 times, which touches every page of every layer's
        // ring at load (270 MB of faults here) even though a decode reads only
        // the slots it has written. A fresh zeroed Vec is lazy zero pages.
        let ring = |n: usize| (0..layers).map(|_| vec![0f32; n]).collect::<Vec<_>>();
        let st = State {
            t: 0,
            k: ring(cfg.cap * heads * hd),
            v: ring(cfg.cap * heads * hd),
            n: 0,
            k0: 0,
            ring0: 0,
            bank: Vec::new(),
            mems: (0..cfg.levels).map(|_| vec![0f32; d * d]).collect(),
            read_vec: vec![0f32; d],
            tile_sums: ring(d),
            tile_n: 0,
            ptr_keys: Vec::new(),
            ptr_ids: Vec::new(),
            conv_buf: vec![
                0f32;
                conv_stem
                    .as_ref()
                    .map(|c| c.history * d)
                    .unwrap_or(0)
            ],
        };

        let mut dec = Decoder {
            cfg,
            emb,
            emb_h,
            norm,
            blocks,
            pool,
            slow,
            zp_w,
            g_bank,
            g_moe,
            g_slow,
            g_zp,
            skip: std::env::var("RB_SKIP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            rope_shared,
            debug: std::env::var("RB_DEBUG").is_ok(),
            bi_block: false,
            trace: Vec::new(),
            st,
            exec: WorkerPool::new_capped(),
            profile: std::env::var_os("RB_PROFILE").is_some(),
            gemm: std::env::var("RB_GEMM").map(|v| v != "0").unwrap_or(true),
            moe_batch: std::env::var("RB_MOE_BATCH")
                .map(|v| v != "0")
                .unwrap_or(true),
            mlp_batch: std::env::var("RB_MLP_BATCH")
                .map(|v| v != "0")
                .unwrap_or(true),
            pool_group: std::env::var("RB_POOL_GROUP")
                .map(|v| v != "0")
                .unwrap_or(true),
            noexp: std::env::var("RB_NOEXP").map(|v| v == "1").unwrap_or(false),
            think: ThinkCfg::off(layers),
            active_features,
            ptr,
            pick_trace: Vec::new(),
            trace_pick: false,
            copy_gate,
            copy_state: CopyState::with_order(key_order),
            engram,
            res_engram,
            eng_hist: Vec::new(),
            summary,
            conv_stem,
            index,
            masters_kept: f16_mode && keep_masters,
            attn_rows: std::env::var("RB_ATTN_ROWS").map(|v| v != "0").unwrap_or(false),
            rows_profile: std::env::var_os("RB_PROFILE_ROWS").is_some(),
            scratch: Scratch::default(),
        };
        dec.reset();
        Ok(dec)
    }

    fn load_pool(w: &mut Weights, f16_mode: bool, layers: usize) -> Result<Option<Pool>, String> {
        let pool = if w.has("pool.w1") {
            let pw1_dims = w.find("pool.w1").unwrap().dims.clone();
            let pw2_dims = w.find("pool.w2").unwrap().dims.clone();
            let experts = pw1_dims[0];
            let half = pw1_dims[2] / 2;
            if pw2_dims[1] != half {
                return Err("pool halves disagree".into());
            }
            let mut routers = Vec::new();
            for l in 0..layers {
                routers.push(w.need(&format!("pool.routers.{l}.weight")));
            }
            // In f16 mode the transpose is written straight to halves: building
            // the f32 transpose first meant the source, the transpose and the
            // halves were all alive, which was most of the load-time peak.
            let d_in = pw1_dims[1];
            let pw1 = w.take_owned("pool.w1");
            let mut w1t = Vec::new();
            let mut w1t_h: Option<Vec<u16>> = None;
            if f16_mode {
                let mut h = vec![0u16; pw1.len()];
                for e in 0..experts {
                    for k in 0..d_in {
                        for o in 0..2 * half {
                            h[e * d_in * 2 * half + o * d_in + k] =
                                f32_to_f16_bits(pw1[e * d_in * 2 * half + k * 2 * half + o]);
                        }
                    }
                }
                w1t_h = Some(h);
            } else {
                w1t = vec![0f32; pw1.len()];
                for e in 0..experts {
                    for k in 0..d_in {
                        for o in 0..2 * half {
                            w1t[e * d_in * 2 * half + o * d_in + k] =
                                pw1[e * d_in * 2 * half + k * 2 * half + o];
                        }
                    }
                }
            }
            drop(pw1);
            let d_out = pw2_dims[2];
            let pw2 = w.take_owned("pool.w2");
            let mut w2t = Vec::new();
            let mut w2t_h: Option<Vec<u16>> = None;
            if f16_mode {
                let mut h = vec![0u16; pw2.len()];
                for e in 0..experts {
                    for ii in 0..half {
                        for j in 0..d_out {
                            h[e * half * d_out + j * half + ii] =
                                f32_to_f16_bits(pw2[e * half * d_out + ii * d_out + j]);
                        }
                    }
                }
                w2t_h = Some(h);
            } else {
                w2t = vec![0f32; pw2.len()];
                for e in 0..experts {
                    for ii in 0..half {
                        for j in 0..d_out {
                            w2t[e * half * d_out + j * half + ii] =
                                pw2[e * half * d_out + ii * d_out + j];
                        }
                    }
                }
            }
            drop(pw2);
            Some(Pool {
                routers,
                w1t_h,
                w2t_h,
                w1t,
                w2t,
                experts,
                top_k: 2,
                half,
            })
        } else {
            None
        };
        Ok(pool)
    }

    fn load_slow(w: &mut Weights, f16_mode: bool) -> Result<Option<Slow>, String> {
        let slow = if w.has("slow.wq.weight") {
            let mut wq = w.take_owned("slow.wq.weight");
            let mut wk = w.take_owned("slow.wk.weight");
            let mut wv = w.take_owned("slow.wv.weight");
            let mut read_proj = w.take_owned("slow.read_proj.weight");
            let wq_h = if f16_mode { Some(to_half(&wq)) } else { None };
            let wk_h = if f16_mode { Some(to_half(&wk)) } else { None };
            let wv_h = if f16_mode { Some(to_half(&wv)) } else { None };
            let read_proj_h = if f16_mode {
                Some(to_half(&read_proj))
            } else {
                None
            };
            if f16_mode {
                wq = Vec::new();
                wk = Vec::new();
                wv = Vec::new();
                read_proj = Vec::new();
            }
            Some(Slow {
                gates: w.need("slow.gates"),
                wq_h,
                wk_h,
                wv_h,
                read_proj_h,
                wq,
                wk,
                wv,
                read_proj,
                erase_w: w.take_owned("slow.erase_g.weight"),
                erase_b: w.need("slow.erase_g.bias"),
                write_w: w.take_owned("slow.write_g.weight"),
                write_b: w.need("slow.write_g.bias"),
                branch: 4,
                levels: w.need("slow.gates").len(),
            })
        } else {
            None
        };
        Ok(slow)
    }

    fn load_pointer(w: &mut Weights, d: usize) -> Result<Option<Pointer>, String> {
        // The pointer head is optional: a dump without it is the trunk-only
        // arm. Its projections are (d, d) and the gate is one scalar per
        // position, so they read the same d the rest of the port uses.
        // `ptr_temp` defaults to 1.0 for a dump written before it existed.
        let ptr = if w.has("ptr_q.weight") {
            let q_dims = w.find("ptr_q.weight").unwrap().dims.clone();
            let k_dims = w
                .find("ptr_k.weight")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_k.weight")?;
            let g_dims = w
                .find("ptr_gate.weight")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_gate.weight")?;
            let b_dims = w
                .find("ptr_gate.bias")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_gate.bias")?;
            if q_dims != [d, d] || k_dims != [d, d] {
                return Err(format!(
                    "pointer projections are {q_dims:?}/{k_dims:?}, expected [{d}, {d}]"
                ));
            }
            if g_dims != [1, d] || b_dims != [1] {
                return Err(format!(
                    "pointer gate is {g_dims:?} + {b_dims:?}, expected [1, {d}] + [1]"
                ));
            }
            Some(Pointer {
                q: w.take_owned("ptr_q.weight"),
                k: w.take_owned("ptr_k.weight"),
                gate_w: w.take_owned("ptr_gate.weight"),
                gate_b: w.scalar("ptr_gate.bias"),
                temp: if w.has("ptr_temp") {
                    w.scalar("ptr_temp")
                } else {
                    1.0
                },
            })
        } else {
            None
        };
        Ok(ptr)
    }

    fn load_copy_gate(w: &mut Weights, d: usize) -> Result<Option<CopyGate>, String> {
        // The copy gate is optional (`model/v7.py` `copy_gate`). Its first
        // layer reads [base log-probs (vocab), stored-byte embedding (d),
        // hit], so a gate whose input width disagrees with this trunk is a
        // load error rather than a row read out of bounds at decode time.
        // Kept f32 even under REBAR_RS_F16, like the pointer head.
        let copy_gate = if w.has("copy_gate.net.0.weight") {
            let in_n = VOCAB + d + 1;
            let w0_dims = w.find("copy_gate.net.0.weight").unwrap().dims.clone();
            if w0_dims.len() != 2 || w0_dims[1] != in_n {
                return Err(format!(
                    "copy_gate.net.0.weight is {w0_dims:?}, expected [hidden, {in_n}]"
                ));
            }
            let hidden = w0_dims[0];
            let b0_dims = w
                .find("copy_gate.net.0.bias")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.0.bias")?;
            let w2_dims = w
                .find("copy_gate.net.2.weight")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.2.weight")?;
            let b2_dims = w
                .find("copy_gate.net.2.bias")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.2.bias")?;
            if b0_dims != [hidden] {
                return Err(format!(
                    "copy_gate.net.0.bias is {b0_dims:?}, expected [{hidden}]"
                ));
            }
            if w2_dims != [1, hidden] || b2_dims != [1] {
                return Err(format!(
                    "copy_gate.net.2 is {w2_dims:?} + {b2_dims:?}, expected [1, {hidden}] + [1]"
                ));
            }
            Some(CopyGate {
                w0: w.take_owned("copy_gate.net.0.weight"),
                b0: w.need("copy_gate.net.0.bias"),
                w2: w.take_owned("copy_gate.net.2.weight"),
                b2: w.scalar("copy_gate.net.2.bias"),
                hidden,
                d,
            })
        } else {
            None
        };
        Ok(copy_gate)
    }

    fn load_engrams(
        w: &mut Weights,
        d: usize,
    ) -> Result<(Option<Engram>, Option<ResidualEngram>), String> {
        // The engram prior is optional too (`research/scripts/engram.py`):
        // three hashed tables of four values and one 4 -> vocab projection
        // each. The bucket count is read from the table shape so a small
        // fixture is the same arithmetic with a smaller modulus.
        //
        // `engram.proj.weight` marks the residual variant (`model/engram.py`)
        // instead, whose projections are not per order. A dump carrying both
        // markers would be two priors behind one gate, so it is refused.
        let residual_marker = w.has("engram.proj.weight");
        if residual_marker && w.has("engram.proj.0.weight") {
            return Err(
                "engram weights mix the residual form (engram.proj.weight) with the \
                 additive form (engram.proj.0.weight); load one variant"
                    .into(),
            );
        }
        let engram = if !residual_marker && w.has("engram.tables.0.weight") {
            let mut tables = Vec::new();
            let mut buckets: Option<usize> = None;
            for i in 0..crate::engram::ORDERS.len() {
                let name = format!("engram.tables.{i}.weight");
                let dims = w
                    .find(&name)
                    .map(|t| t.dims.clone())
                    .ok_or_else(|| format!("engram.tables.0.weight without {name}"))?;
                if dims.len() != 2 || dims[1] != crate::engram::SLOTS {
                    return Err(format!(
                        "{name} is {dims:?}, expected [BUCKETS, {}]",
                        crate::engram::SLOTS
                    ));
                }
                match buckets {
                    Some(b) if b != dims[0] => {
                        return Err(format!("{name} has {} buckets, expected {b}", dims[0]));
                    }
                    None => buckets = Some(dims[0]),
                    _ => {}
                }
                tables.push(w.take_owned(&name));
            }
            let buckets = buckets.unwrap();
            if buckets == 0 {
                return Err("engram tables have zero buckets".into());
            }
            let mut projs = Vec::new();
            let mut biases = Vec::new();
            for i in 0..crate::engram::ORDERS.len() {
                let name = format!("engram.proj.{i}.weight");
                let dims = w
                    .find(&name)
                    .map(|t| t.dims.clone())
                    .ok_or_else(|| format!("engram.tables.{i}.weight without {name}"))?;
                if dims != [VOCAB, crate::engram::SLOTS] {
                    return Err(format!(
                        "{name} is {dims:?}, expected [{VOCAB}, {}]",
                        crate::engram::SLOTS
                    ));
                }
                projs.push(w.take_owned(&name));
                let bname = format!("engram.proj.{i}.bias");
                if w.has(&bname) {
                    let bdims = w.find(&bname).unwrap().dims.clone();
                    if bdims != [VOCAB] {
                        return Err(format!("{bname} is {bdims:?}, expected [{VOCAB}]"));
                    }
                    biases.push(Some(w.need(&bname)));
                } else {
                    biases.push(None);
                }
            }
            Some(Engram {
                buckets,
                tables,
                projs,
                biases,
            })
        } else {
            None
        };

        // The residual engram (`model/engram.py`): one (buckets, dim) table
        // per order, one bias-free (d, dim * orders) projection and a scalar
        // gate. It shares the engram feature bit but not the weights.
        let res_engram = if residual_marker {
            let mut tables: Vec<Vec<f32>> = Vec::new();
            let mut buckets: Option<usize> = None;
            let mut dim: Option<usize> = None;
            let mut i = 0usize;
            loop {
                let name = format!("engram.tables.{i}.weight");
                let Some(info) = w.find(&name) else { break };
                let shape = info.dims.clone();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(format!(
                        "{name} is {shape:?}, expected [BUCKETS, DIM] with both positive"
                    ));
                }
                match buckets {
                    Some(b) if b != shape[0] => {
                        return Err(format!("{name} has {} buckets, expected {b}", shape[0]));
                    }
                    _ => buckets = Some(shape[0]),
                }
                match dim {
                    Some(m) if m != shape[1] => {
                        return Err(format!("{name} has dim {}, expected {m}", shape[1]));
                    }
                    _ => dim = Some(shape[1]),
                }
                tables.push(w.take_owned(&name));
                i += 1;
            }
            let buckets = buckets
                .ok_or_else(|| "engram.proj.weight without engram.tables.0.weight".to_string())?;
            if buckets < 2 || !buckets.is_power_of_two() {
                return Err(format!(
                    "engram.tables.0.weight has {buckets} buckets, expected a power of two >= 2"
                ));
            }
            let dim = dim.unwrap();
            let stray = w.index.iter().find(|(name, _)| {
                match name
                    .strip_prefix("engram.tables.")
                    .and_then(|rest| rest.strip_suffix(".weight"))
                {
                    Some(k) => k.parse::<usize>().map_or(true, |j| j >= i),
                    None => false,
                }
            });
            if let Some((stray, _)) = stray {
                return Err(format!(
                    "{stray}: residual engram tables must be contiguous from engram.tables.0"
                ));
            }
            let proj_name = "engram.proj.weight";
            let pshape = w.find(proj_name).map(|t| t.dims.clone()).unwrap();
            let width = dim * tables.len();
            if pshape != [d, width] {
                return Err(format!(
                    "{proj_name} is {pshape:?}, expected [{d}, {width}]"
                ));
            }
            let proj = w.take_owned(proj_name);
            let gate_dims = w
                .find("engram.gate")
                .map(|t| t.dims.clone())
                .ok_or("engram.proj.weight without engram.gate")?;
            if gate_dims.iter().product::<usize>() != 1 {
                return Err(format!("engram.gate is {gate_dims:?}, expected one scalar"));
            }
            let gate = w.scalar("engram.gate");
            // Weights cannot say which n-gram orders trained the tables. The
            // Python loader takes arm_kw["engram_orders"] when it is recorded
            // and otherwise (2, 3, ...); the dump can record them as one
            // __geometry.engram_orders tensor (any shape with one entry per
            // table, so the natural [n] vector works).
            let mut orders = Vec::new();
            if let Some(info) = w.find("__geometry.engram_orders") {
                let len: usize = info.dims.iter().product();
                if len != tables.len() {
                    // Silently falling back would hash with different orders
                    // than the ones the checkpoint was trained with, which no
                    // later check can see.
                    return Err(format!(
                        "__geometry.engram_orders has {len} entries, expected one \
                         per engram table ({})",
                        tables.len()
                    ));
                }
                let recorded = w.take_owned("__geometry.engram_orders");
                for (j, &v) in recorded.iter().enumerate() {
                    if v < 1.0 || v.fract() != 0.0 {
                        return Err(format!(
                            "__geometry.engram_orders[{j}] is {v}, expected a positive integer"
                        ));
                    }
                    orders.push(v as usize);
                }
            }
            if orders.is_empty() {
                orders = (0..tables.len()).map(|j| j + 2).collect();
            }
            Some(ResidualEngram {
                buckets,
                dim,
                orders,
                tables,
                proj,
                gate,
                d,
            })
        } else {
            None
        };
        Ok((engram, res_engram))
    }

    fn load_geometry(mut w: &mut Weights) -> Result<Geometry, String> {
        // Geometry belongs to the checkpoint, not to the port: the tile clock,
        // the band the mask anchors to and the carried window all come with the
        // dump. The defaults are the shipped arm's, so an older dump still
        // loads, and a 32/32 arm is no longer silently run as 128/64.
        let tile = geometry_value(&mut w, "tile", DEFAULT_TILE)?;
        let band = geometry_value(&mut w, "band", DEFAULT_BAND)?;
        let trained = geometry_value(&mut w, "window", DEFAULT_WINDOW)?;
        // RB_WINDOW stays as the explicit experiment override. Long reach is
        // the one thing a small machine pays for by the byte, and a measurement
        // needs to widen it without editing a dump. It is not a repair for a
        // missing geometry entry: an unparsable value is refused, not replaced.
        let window = match std::env::var("RB_WINDOW") {
            Ok(text) => match text.trim().parse::<usize>() {
                Ok(n) if n >= 1 => n,
                _ => {
                    return Err(format!("RB_WINDOW {text:?} is not a positive window"));
                }
            },
            Err(_) => trained,
        };

        // The summarised carry's geometry. Zero counts are the shipped arm
        // and keep the old ring exactly; a positive summary count widens the
        // ring so a whole tile plus the previous carry always fits before the
        // close compresses it.
        let win_kv = geometry_value(&mut w, "win_kv", trained)?;
        let summary_tiles = geometry_count(&mut w, "summary_tiles");
        let summary_rate = geometry_value(&mut w, "summary_rate", 2)?;
        let sink_tiles = geometry_count(&mut w, "sink_tiles");
        // The clock is an int64 too: the f32 geometry entry is the fallback for
        // an older dump, the limbs are exact past 2^24.
        let index_tick = match w.find("__i64.index_state.tick.0").map(|t| t.dims.clone()) {
            Some(dims) => {
                if dims != [1] {
                    return Err(format!("__i64.index_state.tick is {dims:?}, expected [1]"));
                }
                let exact = w
                    .i64_limbs("index_state.tick")?
                    .ok_or("__i64.index_state.tick.0 disappeared while loading")?;
                if exact.len() != 1 {
                    return Err(format!(
                        "__i64.index_state.tick has {} values, expected 1",
                        exact.len()
                    ));
                }
                exact[0]
            }
            None => geometry_scalar(&mut w, "index_tick")
                .map(|v| v as i64)
                .unwrap_or(0),
        };
        // The index/copy key width, the index's value mode and weight, and its
        // associativity. Every one is read once here and carried on Cfg and the
        // index itself; a value this port cannot serve is refused by name.
        let key_order = geometry_key_order(&mut w)?;
        let index_val = geometry_index_val(&mut w)?;
        let index_w = geometry_index_w(&mut w)?;
        let index_ways = geometry_index_ways(&mut w)?;
        Ok(Geometry {
            tile,
            band,
            window,
            win_kv,
            summary_tiles,
            summary_rate,
            sink_tiles,
            index_tick,
            key_order,
            index_val,
            index_w,
            index_ways,
        })
    }

    fn load_summary(
        w: &mut Weights,
        hd: usize,
        summary_rate: usize,
    ) -> Result<Option<SummaryConv>, String> {
        // The learned carry compressor (`model/carry.py` SummaryConv): one
        // Conv1d over each head's key axis, kernel and stride both the rate.
        // A multi-rate checkpoint names its convs by rate; the single-rate
        // form is the `conv` alias every older checkpoint carries.
        let conv_name = format!("summary_conv.convs.{summary_rate}.weight");
        let summary = if w.has(&conv_name) {
            let wd = w.find(&conv_name).unwrap().dims.clone();
            if wd != [hd, hd, summary_rate] {
                return Err(format!(
                    "{conv_name} is {wd:?}, expected [{hd}, {hd}, {summary_rate}]"
                ));
            }
            let bname = format!("summary_conv.convs.{summary_rate}.bias");
            let bd = w
                .find(&bname)
                .map(|t| t.dims.clone())
                .ok_or_else(|| format!("{conv_name} without {bname}"))?;
            if bd != [hd] {
                return Err(format!("{bname} is {bd:?}, expected [{hd}]"));
            }
            Some(SummaryConv {
                weight: w.take_owned(&conv_name),
                bias: w.need(&bname),
            })
        } else if w.has("summary_conv.conv.weight") {
            let wd = w.find("summary_conv.conv.weight").unwrap().dims.clone();
            if wd != [hd, hd, summary_rate] {
                return Err(format!(
                    "summary_conv.conv.weight is {wd:?}, expected [{hd}, {hd}, {summary_rate}] \
                     (summary_rate); a conv with a different kernel cannot stand in"
                ));
            }
            let bd = w
                .find("summary_conv.conv.bias")
                .map(|t| t.dims.clone())
                .ok_or("summary_conv.conv.weight without summary_conv.conv.bias")?;
            if bd != [hd] {
                return Err(format!("summary_conv.conv.bias is {bd:?}, expected [{hd}]"));
            }
            Some(SummaryConv {
                weight: w.take_owned("summary_conv.conv.weight"),
                bias: w.need("summary_conv.conv.bias"),
            })
        } else {
            None
        };
        Ok(summary)
    }

    fn load_conv_stem(w: &mut Weights, d: usize) -> Result<Option<ConvStem>, String> {
        // The ConvByte-Stem is optional: branches are contiguous from
        // `conv_stem.convs.0.weight`, each PyTorch's depthwise Conv1d layout
        // (d, 1, kernel). `conv_stem.scale` is the per-channel residual scale.
        // A branch's dilation is not part of its weight shape, so the dump
        // records it as `__geometry.conv_dilations` (one entry per branch);
        // without it every branch is dilation 1.
        let mut branches = Vec::new();
        loop {
            let name = format!("conv_stem.convs.{}.weight", branches.len());
            let Some(info) = w.find(&name) else { break };
            let dims = info.dims.clone();
            if dims.len() != 3 || dims[0] != d || dims[1] != 1 || dims[2] == 0 {
                return Err(format!(
                    "{name} is {dims:?}, expected [{d}, 1, kernel] with a positive kernel"
                ));
            }
            branches.push(ConvBranch {
                kernel: dims[2],
                dilation: 1,
                weight: w.take_owned(&name),
            });
        }
        if branches.is_empty() {
            if w.has("conv_stem.scale") {
                return Err("conv_stem.scale without conv_stem.convs.0.weight".into());
            }
            return Ok(None);
        }
        let stray = w.index.iter().find(|(name, _)| {
            match name
                .strip_prefix("conv_stem.convs.")
                .and_then(|rest| rest.strip_suffix(".weight"))
            {
                Some(k) => k.parse::<usize>().map_or(true, |j| j >= branches.len()),
                None => false,
            }
        });
        if let Some((stray, _)) = stray {
            return Err(format!(
                "{stray}: conv stem branches must be contiguous from conv_stem.convs.0.weight"
            ));
        }
        if let Some(info) = w.find("__geometry.conv_dilations") {
            let len: usize = info.dims.iter().product();
            if len != branches.len() {
                return Err(format!(
                    "__geometry.conv_dilations has {len} entries, expected one per \
                     conv stem branch ({})",
                    branches.len()
                ));
            }
            let recorded = w.take_owned("__geometry.conv_dilations");
            for (j, &v) in recorded.iter().enumerate() {
                if v < 1.0 || v.fract() != 0.0 {
                    return Err(format!(
                        "__geometry.conv_dilations[{j}] is {v}, expected a positive integer"
                    ));
                }
                branches[j].dilation = v as usize;
            }
        }
        let sd = w
            .find("conv_stem.scale")
            .map(|t| t.dims.clone())
            .ok_or("conv_stem.convs.0.weight without conv_stem.scale")?;
        if sd != [d] {
            return Err(format!("conv_stem.scale is {sd:?}, expected [{d}]"));
        }
        let scale = w.need("conv_stem.scale");
        let history = branches
            .iter()
            .map(|b| (b.kernel - 1) * b.dilation)
            .max()
            .unwrap_or(0);
        Ok(Some(ConvStem {
            branches,
            scale,
            history,
        }))
    }

    fn load_index(
        mut w: &mut Weights,
        d: usize,
        key_order: usize,
        index_val: IndexVal,
        index_w: f32,
        index_ways: usize,
        index_tick: i64,
    ) -> Result<Option<PersistentIndex>, String> {
        // The persistent index (`model/v6.py` PersistentIndex): trained table
        // state plus the two projections that read it. A table without its
        // projections (or the reverse) is refused rather than half-loaded: an
        // index that cannot hit is not an index, and a handle that silently
        // dropped one would decode a different model.
        let index = if w.has("index_state.table") || w.has("idx_proj.weight") {
            if !w.has("index_state.table") {
                return Err("idx_proj.weight without index_state.table".into());
            }
            let residual = index_val.uses_residual();
            if residual && !w.has("idx_proj.weight") {
                return Err("index_state.table without idx_proj.weight".into());
            }
            // The residual read is `tanh(idx_proj(raw)) * sigmoid(idx_gate(raw))`;
            // both are required, or the gate dot would read an empty vector at
            // decode time instead of failing here.
            if residual && !w.has("idx_gate.weight") {
                return Err("index_state.table without idx_gate.weight".into());
            }
            let table_dims = w.find("index_state.table").unwrap().dims.clone();
            let vw = index_val.width(d);
            if table_dims.len() != 2 || table_dims[1] != vw {
                return Err(format!(
                    "index_state.table is {table_dims:?}, expected [size, {vw}] \
                     for index_val {index_val:?}"
                ));
            }
            let size = table_dims[0];
            if size == 0 {
                return Err("index_state.table has no slots".into());
            }
            if size % index_ways != 0 {
                return Err(format!(
                    "index_state.table has {size} slots, not divisible by \
                     index_ways {index_ways}"
                ));
            }
            if let Some(proj_dims) = w.find("idx_proj.weight").map(|t| t.dims.clone()) {
                if proj_dims != [d, d] {
                    return Err(format!(
                        "idx_proj.weight is {proj_dims:?}, expected [{d}, {d}]"
                    ));
                }
            }
            if w.has("idx_gate.weight") || w.has("idx_gate.bias") {
                let gw_dims = w
                    .find("idx_gate.weight")
                    .map(|t| t.dims.clone())
                    .ok_or("idx_gate.bias without idx_gate.weight")?;
                let gb_dims = w
                    .find("idx_gate.bias")
                    .map(|t| t.dims.clone())
                    .ok_or("idx_gate.weight without idx_gate.bias")?;
                if gw_dims != [1, d] || gb_dims != [1] {
                    return Err(format!(
                        "idx_gate is {gw_dims:?} + {gb_dims:?}, expected [1, {d}] + [1]"
                    ));
                }
            }
            if let Some(dims) = w.find("index_state.seen").map(|t| t.dims.clone()) {
                if dims != [size] && dims != [size, 1] {
                    return Err(format!(
                        "index_state.seen is {dims:?}, expected [{size}] or [{size}, 1]"
                    ));
                }
            }
            for name in ["fp", "age", "pos"] {
                if let Some(dims) = w
                    .find(&format!("index_state.{name}"))
                    .map(|t| t.dims.clone())
                {
                    if dims != [size] {
                        return Err(format!("index_state.{name} is {dims:?}, expected [{size}]"));
                    }
                }
            }
            let fp = index_i64_field(&mut w, "fp", size, -1)?;
            let age = index_i64_field(&mut w, "age", size, 0)?;
            let pos = index_i64_field(&mut w, "pos", size, -1)?;
            let seen = if w.has("index_state.seen") {
                w.need("index_state.seen")
            } else {
                vec![0.0; size]
            };
            let st = IndexState::from_parts(
                size,
                vw,
                w.take_owned("index_state.table"),
                seen,
                fp,
                age,
                pos,
                index_tick,
            );
            Some(PersistentIndex {
                size,
                ways: index_ways,
                vw,
                val: index_val,
                w: index_w,
                order: key_order,
                proj: if w.has("idx_proj.weight") {
                    w.take_owned("idx_proj.weight")
                } else {
                    Vec::new()
                },
                gate_w: if w.has("idx_gate.weight") {
                    w.need("idx_gate.weight")
                } else {
                    Vec::new()
                },
                gate_b: if w.has("idx_gate.bias") {
                    w.scalar("idx_gate.bias")
                } else {
                    0.0
                },
                g: if w.has("gates.index") {
                    w.scalar("gates.index")
                } else {
                    1.0
                },
                base: st.clone(),
                st,
                hist: Vec::new(),
                tile_keys: Vec::new(),
                pending: None,
            })
        } else {
            None
        };
        Ok(index)
    }
}
