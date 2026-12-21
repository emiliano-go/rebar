//! One training run per (arm, seed): matched encoder, different objectives,
//! then frozen-encoder probes on held-out rows.

use crate::data::{class_id, class_table, load_jsonl, Row};
use crate::model::*;
use crate::optim::*;
use crate::probe::*;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Ar,
    Jepa,
    ArJepa,
    JepaNoSig,
    ArCtrl,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::Ar => "ar",
            Arm::Jepa => "jepa",
            Arm::ArJepa => "ar_jepa",
            Arm::JepaNoSig => "jepa_nosig",
            Arm::ArCtrl => "ar_ctrl",
        }
    }
    pub fn use_ce(self) -> bool {
        matches!(self, Arm::Ar | Arm::ArJepa | Arm::ArCtrl)
    }
    pub fn use_jepa(self) -> bool {
        matches!(self, Arm::Jepa | Arm::ArJepa | Arm::JepaNoSig | Arm::ArCtrl)
    }
    pub fn sig_weight(self) -> f32 {
        match self {
            Arm::Jepa | Arm::ArJepa => 1.0,
            _ => 0.0,
        }
    }
    pub fn jepa_weight(self) -> f32 {
        match self {
            Arm::Jepa => 1.0,
            Arm::ArJepa | Arm::ArCtrl => 0.5,
            _ => 0.0,
        }
    }
    pub fn shuffled_target(self) -> bool {
        matches!(self, Arm::ArCtrl)
    }
    pub fn from_name(s: &str) -> Option<Arm> {
        match s {
            "ar" => Some(Arm::Ar),
            "jepa" => Some(Arm::Jepa),
            "ar_jepa" => Some(Arm::ArJepa),
            "jepa_nosig" => Some(Arm::JepaNoSig),
            "ar_ctrl" => Some(Arm::ArCtrl),
            _ => None,
        }
    }
}

pub struct Dataset {
    pub train: Vec<Row>,
    pub val: Vec<Row>,
    pub classes: Vec<(String, String)>,
    pub tools: Vec<String>,
}

impl Dataset {
    pub fn load(train_path: &str, val_path: &str) -> Self {
        let train = load_jsonl(train_path);
        let val = load_jsonl(val_path);
        let classes = class_table(&train);
        let mut tools: Vec<String> = train.iter().map(|r| r.tool.clone()).collect();
        tools.sort();
        tools.dedup();
        Dataset {
            train,
            val,
            classes,
            tools,
        }
    }
}

fn encode_view(rows: &[&Row], field_text: bool, max_len: usize) -> (Vec<u16>, Vec<usize>) {
    let b = rows.len();
    let mut ids = vec![0u16; b * max_len];
    let mut lens = vec![0usize; b];
    for (i, r) in rows.iter().enumerate() {
        let bytes = if field_text { &r.text } else { &r.target };
        let len = bytes.len().min(max_len).max(1);
        for j in 0..len {
            ids[i * max_len + j] = bytes[j] as u16;
        }
        lens[i] = len;
    }
    (ids, lens)
}

fn one_hot(labels: &[usize], classes: usize) -> Vec<f32> {
    let mut y = vec![0.0; labels.len() * classes];
    for (i, &c) in labels.iter().enumerate() {
        y[i * classes + c] = 1.0;
    }
    y
}

fn tool_label(ds: &Dataset, r: &Row) -> usize {
    ds.tools.iter().position(|t| t == &r.tool).unwrap()
}

pub struct RunResult {
    pub arm: &'static str,
    pub seed: u64,
    pub p1_ta: f32,
    pub p1_tool: f32,
    pub r3_ta: f32,
    pub pair_r1: f32,
    pub bpb: f32,
    pub pr: f32,
    pub min_std: f32,
    pub sig: f32,
    pub params: usize,
    pub seconds: f32,
}

impl RunResult {
    pub fn to_tsv(&self) -> String {
        format!(
            "{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.2}",
            self.arm,
            self.seed,
            self.p1_ta,
            self.p1_tool,
            self.r3_ta,
            self.pair_r1,
            self.bpb,
            self.pr,
            self.min_std,
            self.sig,
            self.params,
            self.seconds
        )
    }
}

type PredGrads = Option<PredictorGrads>;
type HeadGrads = Option<ArHeadGrads>;

fn global_clip(enc_g: &mut EncoderGrads, pred_g: &mut PredGrads, head_g: &mut HeadGrads, max_norm: f32) {
    let mut sq = 0.0f32;
    for g in enc_g.param_slices() {
        for v in g.iter() {
            sq += v * v;
        }
    }
    if let Some(p) = pred_g.as_mut() {
        for g in p.param_slices() {
            for v in g.iter() {
                sq += v * v;
            }
        }
    }
    if let Some(h) = head_g.as_mut() {
        for g in h.param_slices() {
            for v in g.iter() {
                sq += v * v;
            }
        }
    }
    let norm = sq.sqrt();
    if norm > max_norm && norm > 0.0 {
        let s = max_norm / norm;
        for g in enc_g.param_slices() {
            for v in g.iter_mut() {
                *v *= s;
            }
        }
        if let Some(p) = pred_g.as_mut() {
            for g in p.param_slices() {
                for v in g.iter_mut() {
                    *v *= s;
                }
            }
        }
        if let Some(h) = head_g.as_mut() {
            for g in h.param_slices() {
                for v in g.iter_mut() {
                    *v *= s;
                }
            }
        }
    }
}

pub fn run(
    arm: Arm,
    seed: u64,
    ds: &Dataset,
    cfg: &Config,
    steps: usize,
    batch: usize,
    lr: f32,
) -> RunResult {
    let start = std::time::Instant::now();
    let d = cfg.d;
    let f = cfg.f;
    let lt = cfg.len_text;
    let ltar = cfg.len_target;

    let mut rng_enc = Rng::new(seed);
    let mut enc = Encoder::new(*cfg, &mut rng_enc);
    let mut target_enc = enc.clone();
    let mut pred = if arm.use_jepa() {
        Some(Predictor::new(d, f, &mut Rng::new(seed ^ 0x51)))
    } else {
        None
    };
    let mut head = if arm.use_ce() {
        Some(ArHead::new(d, &mut Rng::new(seed ^ 0x52)))
    } else {
        None
    };
    let sigreg = SigReg::new(64, d, 17, &mut Rng::new(seed ^ 0x77));

    let mut adam_enc = Adam::new(lr);
    let mut adam_pred = Adam::new(lr);
    let mut adam_head = Adam::new(lr);

    let n = ds.train.len();
    let steps_per_epoch = n.div_ceil(batch);
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng_data = Rng::new(seed ^ 0x1234);
    rng_data.shuffle(&mut order);
    let ema_m = 0.99f32;

    for step in 0..steps {
        if step > 0 && step % steps_per_epoch == 0 {
            rng_data.shuffle(&mut order);
        }
        let start_i = (step % steps_per_epoch) * batch;
        let end_i = (start_i + batch).min(n);
        let b = end_i - start_i;
        let rows: Vec<&Row> = order[start_i..end_i].iter().map(|&i| &ds.train[i]).collect();

        let (text_ids, lens) = encode_view(&rows, true, lt);
        let (h, cache) = enc.forward(&text_ids, b, lt);
        let z = pool_last(&h, b, lt, d, &lens);

        let mut dh = vec![0.0; b * lt * d];
        let mut dz = vec![0.0; b * d];
        let mut pred_g: PredGrads = None;
        let mut head_g: HeadGrads = None;

        if arm.use_ce() {
            let hd = head.as_ref().unwrap();
            let logits = hd.forward(&h, b * lt);
            let mut tg: Vec<u16> = Vec::new();
            let mut pos_idx: Vec<usize> = Vec::new();
            for bi in 0..b {
                for li in 0..lens[bi].saturating_sub(1) {
                    tg.push(text_ids[bi * lt + li + 1]);
                    pos_idx.push(bi * lt + li);
                }
            }
            let m = pos_idx.len();
            let mut sel = vec![0.0; m * VOCAB];
            for (r, &p) in pos_idx.iter().enumerate() {
                sel[r * VOCAB..(r + 1) * VOCAB]
                    .copy_from_slice(&logits[p * VOCAB..(p + 1) * VOCAB]);
            }
            let (_, _, dsel) = ce_loss(&sel, &tg, m);
            let mut dfull = vec![0.0; b * lt * VOCAB];
            for (r, &p) in pos_idx.iter().enumerate() {
                for j in 0..VOCAB {
                    dfull[p * VOCAB + j] = dsel[r * VOCAB + j];
                }
            }
            let mut hg = ArHeadGrads::zero_like(hd);
            let dhh = hd.backward(&h, &dfull, b * lt, &mut hg);
            for i in 0..dh.len() {
                dh[i] += dhh[i];
            }
            head_g = Some(hg);
        }

        if arm.use_jepa() {
            let (tgt_ids, tgt_lens) = encode_view(&rows, false, ltar);
            let (ht, _) = target_enc.forward(&tgt_ids, b, ltar);
            let zt = pool_last(&ht, b, ltar, d, &tgt_lens);

            let pd = pred.as_ref().unwrap();
            let (p, pcache) = pd.forward(&z, b);
            let mut zt_used = zt.clone();
            if arm.shuffled_target() {
                for i in 0..b {
                    let j = (i + 1) % b;
                    zt_used[i * d..(i + 1) * d].copy_from_slice(&zt[j * d..(j + 1) * d]);
                }
            }
            let (_, dp) = mse_mean(&p, &zt_used);
            let mut pg = PredictorGrads::zero_like(pd);
            let dctx = pd.backward(&pcache, &dp, b, &mut pg);

            let (_, dsig) = sigreg.loss_grad(&z, b);
            let sw = arm.sig_weight();
            for i in 0..dz.len() {
                dz[i] += arm.jepa_weight() * (dctx[i] + sw * dsig[i]);
            }
            pred_g = Some(pg);
        }

        let dh_pool = pool_last_backward(&dz, b, lt, d, &lens);
        for i in 0..dh.len() {
            dh[i] += dh_pool[i];
        }
        let mut enc_g = EncoderGrads::zero_like(&enc);
        enc.backward(&cache, &dh, &mut enc_g);

        global_clip(&mut enc_g, &mut pred_g, &mut head_g, 1.0);

        adam_enc.step(&mut enc.param_slices(), &mut enc_g.param_slices());
        if let Some(pg) = pred_g.as_mut() {
            let p = pred.as_mut().unwrap();
            adam_pred.step(&mut p.param_slices(), &mut pg.param_slices());
        }
        if let Some(hg) = head_g.as_mut() {
            let hd = head.as_mut().unwrap();
            adam_head.step(&mut hd.param_slices(), &mut hg.param_slices());
        }

        {
            let mut tgt = target_enc.param_slices();
            let src = enc.param_slices();
            let src_ref: Vec<&[f32]> = src.iter().map(|s| &**s).collect();
            ema_update(&mut tgt, &src_ref, ema_m);
        }
    }

    // ----- evaluation: frozen encoder -----
    let train_rows: Vec<&Row> = ds.train.iter().collect();
    let val_rows: Vec<&Row> = ds.val.iter().collect();
    let (tr_ids, tr_lens) = encode_view(&train_rows, true, lt);
    let (va_ids, va_lens) = encode_view(&val_rows, true, lt);
    let (h_tr, _) = enc.forward(&tr_ids, train_rows.len(), lt);
    let (h_va, _) = enc.forward(&va_ids, val_rows.len(), lt);
    let z_tr = pool_last(&h_tr, train_rows.len(), lt, d, &tr_lens);
    let z_va = pool_last(&h_va, val_rows.len(), lt, d, &va_lens);

    let y_ta_tr: Vec<usize> = ds
        .train
        .iter()
        .map(|r| class_id(&ds.classes, &r.tool, &r.action))
        .collect();
    let y_ta_va: Vec<usize> = ds
        .val
        .iter()
        .map(|r| class_id(&ds.classes, &r.tool, &r.action))
        .collect();
    let y_tool_tr: Vec<usize> = ds.train.iter().map(|r| tool_label(ds, r)).collect();
    let y_tool_va: Vec<usize> = ds.val.iter().map(|r| tool_label(ds, r)).collect();

    let ntr = train_rows.len();
    let nva = val_rows.len();
    let cta = ds.classes.len();
    let ctool = ds.tools.len();

    let yta = one_hot(&y_ta_tr, cta);
    let (m1, s1, w1, b1) = ridge_fit(&z_tr, &yta, ntr, d, cta, 1.0);
    let sc_ta = ridge_scores(&z_va, nva, d, &m1, &s1, &w1, &b1, cta);
    let p1_ta = top1(&sc_ta, &y_ta_va, nva, cta);
    let r3_ta = recall_at_k(&sc_ta, &y_ta_va, nva, cta, 3);

    let ytool = one_hot(&y_tool_tr, ctool);
    let (m2, s2, w2, b2) = ridge_fit(&z_tr, &ytool, ntr, d, ctool, 1.0);
    let sc_tool = ridge_scores(&z_va, nva, d, &m2, &s2, &w2, &b2, ctool);
    let p1_tool = top1(&sc_tool, &y_tool_va, nva, ctool);

    // Pair retrieval on positive val rows (text vs canonical target).
    let pos_idx: Vec<usize> = (0..nva).filter(|&i| ds.val[i].intent == "positive").collect();
    let pos_rows: Vec<&Row> = pos_idx.iter().map(|&i| &ds.val[i]).collect();
    let q = pos_rows.len();
    let (tgt_ids, tgt_lens) = encode_view(&pos_rows, false, ltar);
    let (h_t, _) = enc.forward(&tgt_ids, q, ltar);
    let z_key = pool_last(&h_t, q, ltar, d, &tgt_lens);
    let mut z_query = vec![0.0; q * d];
    for (k, &i) in pos_idx.iter().enumerate() {
        z_query[k * d..(k + 1) * d].copy_from_slice(&z_va[i * d..(i + 1) * d]);
    }
    let pair_r1 = pair_r1(&z_query, &z_key, q, d);

    let pr = participation_ratio(&z_va, nva, d);
    let min_std = min_dim_std(&z_va, nva, d);
    let sig = sigreg.value(&z_va, nva);

    // BPB on val for CE arms.
    let mut bpb = f32::NAN;
    if arm.use_ce() {
        let hd = head.as_ref().unwrap();
        let logits = hd.forward(&h_va, nva * lt);
        let mut tg: Vec<u16> = Vec::new();
        let mut pos: Vec<usize> = Vec::new();
        for bi in 0..nva {
            for li in 0..va_lens[bi].saturating_sub(1) {
                tg.push(va_ids[bi * lt + li + 1]);
                pos.push(bi * lt + li);
            }
        }
        let m = pos.len();
        let mut sel = vec![0.0; m * VOCAB];
        for (r, &p) in pos.iter().enumerate() {
            sel[r * VOCAB..(r + 1) * VOCAB].copy_from_slice(&logits[p * VOCAB..(p + 1) * VOCAB]);
        }
        let (mean_ce, _, _) = ce_loss(&sel, &tg, m);
        bpb = mean_ce / std::f32::consts::LN_2;
    }

    let params = enc.num_params()
        + pred.as_ref().map(|p| p.num_params()).unwrap_or(0)
        + head.as_ref().map(|h| h.num_params()).unwrap_or(0);

    RunResult {
        arm: arm.name(),
        seed,
        p1_ta,
        p1_tool,
        r3_ta,
        pair_r1,
        bpb,
        pr,
        min_std,
        sig,
        params,
        seconds: start.elapsed().as_secs_f32(),
    }
}
