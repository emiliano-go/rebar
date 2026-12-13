//! Learned selector (MSA2-pattern, CPU): hashed two-tower embeddings.
//! Query/section vectors are means of token embeddings; training pulls
//! query tokens toward confirmed-evidence tokens and pushes away from
//! hard negatives. The model only ranks candidates (channel 4 in RRF);
//! fetched bytes remain the factual authority.

pub const LDIM: usize = 32;
pub const BUCKETS: usize = 512;
pub const MAGIC: &[u8; 8] = b"ORGLEARN";
pub const VERSION: u32 = 1;

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    h
}

#[derive(Clone, Debug)]
pub struct LearnedModel {
    pub weights: Vec<f32>, // BUCKETS * LDIM
    pub threshold: f32,
}

impl LearnedModel {
    pub fn new_seeded(seed: u64) -> Self {
        let mut s = seed | 1;
        let mut next = move || -> f32 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32) - 0.5
        };
        let weights = (0..BUCKETS * LDIM).map(|_| next() * 0.2).collect();
        LearnedModel { weights, threshold: 0.2 }
    }
    pub fn bucket(&self, tok: &str) -> usize {
        (fnv1a(tok.as_bytes()) % BUCKETS as u64) as usize
    }
    pub fn embed(&self, tokens: &[String]) -> [f32; LDIM] {
        let mut v = [0f32; LDIM];
        if tokens.is_empty() { return v; }
        for t in tokens {
            let b = self.bucket(t) * LDIM;
            for i in 0..LDIM { v[i] += self.weights[b + i]; }
        }
        let n = tokens.len() as f32;
        for x in &mut v { *x /= n; }
        normalize(&mut v);
        v
    }
    pub fn score_vec(&self, q: &[f32; LDIM], d: &[f32; LDIM]) -> f32 {
        let mut s = 0f32;
        for i in 0..LDIM { s += q[i] * d[i]; }
        s
    }
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        use std::io::Write;
        let mut buf = Vec::with_capacity(16 + 4 + self.weights.len() * 4);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&self.threshold.to_le_bytes());
        for w in &self.weights { buf.extend_from_slice(&w.to_le_bytes()); }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &buf).map_err(|e| format!("{e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{e}"))?;
        let _ = std::io::stdout().flush();
        Ok(())
    }
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("{e}"))?;
        if buf.len() < 16 || &buf[0..8] != MAGIC { return Err("bad learned model magic".into()); }
        let ver = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if ver != VERSION { return Err(format!("learned model version {ver}")); }
        let threshold = f32::from_le_bytes(buf[12..16].try_into().unwrap());
        let need = 16 + BUCKETS * LDIM * 4;
        if buf.len() < need { return Err("truncated learned model".into()); }
        let mut weights = vec![0f32; BUCKETS * LDIM];
        for i in 0..weights.len() {
            weights[i] = f32::from_le_bytes(buf[16+i*4..20+i*4].try_into().unwrap());
        }
        Ok(LearnedModel { weights, threshold })
    }
}

pub fn normalize(v: &mut [f32; LDIM]) {
    let n = v.iter().map(|x| x*x).sum::<f32>().sqrt();
    if n > 0.0 { for x in v.iter_mut() { *x /= n; } }
}

/// One validated training example. grade: 2 relevant, 1 topical-but-
/// insufficient, 0 hard negative is in `neg`, -1 abstain (query only).
#[derive(Clone, Debug)]
pub struct Pair {
    pub query: String,
    pub pos_doc: String,
    pub pos_section: String,
    pub neg_doc: String,
    pub neg_section: String,
    pub grade: i32,
    pub q_tokens: Vec<String>,
    pub pos_tokens: Vec<String>,
    pub neg_tokens: Vec<String>,
}

fn pull(m: &mut LearnedModel, a: &[String], b: &[String], lr: f32, sign: f32) {
    if a.is_empty() || b.is_empty() { return; }
    // Snapshot embeddings of b tokens and a tokens first (avoid order effects).
    let emb = |m: &LearnedModel, toks: &[String]| -> Vec<[f32; LDIM]> {
        toks.iter().map(|t| {
            let bk = m.bucket(t) * LDIM;
            let mut v = [0f32; LDIM];
            v.copy_from_slice(&m.weights[bk..bk+LDIM]);
            v
        }).collect()
    };
    let ea = emb(m, a);
    let eb = emb(m, b);
    let deduct = |m: &mut LearnedModel, toks: &[String], delta: &[[f32; LDIM]], other: &[[f32; LDIM]]| {
        for (ti, t) in toks.iter().enumerate() {
            let bk = m.bucket(t) * LDIM;
            let mut mean = [0f32; LDIM];
            for o in other { for i in 0..LDIM { mean[i] += o[i]; } }
            let inv = 1.0 / other.len().max(1) as f32;
            for i in 0..LDIM {
                m.weights[bk+i] += sign * lr * (mean[i]*inv - delta[ti][i]);
            }
        }
    };
    // clone token lists to satisfy borrow checker simplicity
    let a2 = a.to_vec(); let b2 = b.to_vec();
    deduct(m, &a2, &ea, &eb);
    deduct(m, &b2, &eb, &ea);
}

pub struct TrainReport {
    pub train_pairs: usize,
    pub heldout_pairs: usize,
    pub train_acc_before: f64,
    pub train_acc_after: f64,
    pub heldout_acc_after: f64,
    pub threshold: f32,
}

pub fn pair_correct(m: &LearnedModel, p: &Pair) -> Option<bool> {
    if p.grade == 2 && !p.neg_tokens.is_empty() && !p.pos_tokens.is_empty() {
        let q = m.embed(&p.q_tokens);
        let sp = m.score_vec(&q, &m.embed(&p.pos_tokens));
        let sn = m.score_vec(&q, &m.embed(&p.neg_tokens));
        Some(sp > sn)
    } else { None }
}

pub fn train(m: &mut LearnedModel, pairs: &[Pair], epochs: usize, lr: f32) -> TrainReport {
    let acc = |m: &LearnedModel, ps: &[&Pair]| -> f64 {
        let mut ok = 0; let mut tot = 0;
        for p in ps { if let Some(c) = pair_correct(m, p) { tot += 1; ok += c as usize; } }
        if tot == 0 { 0.0 } else { ok as f64 / tot as f64 }
    };
    let train_ps: Vec<&Pair> = pairs.iter().enumerate().filter(|(i, _)| i % 5 != 4).map(|(_, p)| p).collect();
    let held_ps: Vec<&Pair> = pairs.iter().enumerate().filter(|(i, _)| i % 5 == 4).map(|(_, p)| p).collect();
    let before = acc(m, &train_ps);
    for _ep in 0..epochs.max(1) {
        for p in &train_ps {
            if p.grade == 2 {
                if !p.pos_tokens.is_empty() {
                    pull(m, &p.q_tokens, &p.pos_tokens, lr, 1.0);
                }
                if !p.neg_tokens.is_empty() {
                    pull(m, &p.q_tokens, &p.neg_tokens, lr, -1.0);
                }
            } else if p.grade == 1 {
                // topical-but-insufficient: push away as a negative
                if !p.pos_tokens.is_empty() {
                    pull(m, &p.q_tokens, &p.pos_tokens, lr, -1.0);
                }
            } else if p.grade == -1
                && !p.neg_tokens.is_empty() {
                    pull(m, &p.q_tokens, &p.neg_tokens, lr, -1.0);
                }
        }
        // renormalize rows each epoch
        for b in 0..BUCKETS {
            let mut v = [0f32; LDIM];
            v.copy_from_slice(&m.weights[b*LDIM..(b+1)*LDIM]);
            normalize(&mut v);
            m.weights[b*LDIM..(b+1)*LDIM].copy_from_slice(&v);
        }
    }
    // calibrate threshold from abstain examples if present
    let mut abstain_max = 0f32;
    let mut any_abstain = false;
    for p in pairs.iter().filter(|p| p.grade == -1) {
        let q = m.embed(&p.q_tokens);
        let toks = if !p.neg_tokens.is_empty() { &p.neg_tokens } else { &p.pos_tokens };
        if !toks.is_empty() {
            any_abstain = true;
            abstain_max = abstain_max.max(m.score_vec(&q, &m.embed(toks)));
        }
    }
    if any_abstain {
        m.threshold = (abstain_max + 0.05).clamp(0.05, 0.6);
    }
    TrainReport {
        train_pairs: train_ps.len(),
        heldout_pairs: held_ps.len(),
        train_acc_before: before,
        train_acc_after: acc(m, &train_ps),
        heldout_acc_after: acc(m, &held_ps),
        threshold: m.threshold,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::tokenize;
    fn pair(q: &str, pos: &str, neg: &str) -> Pair {
        Pair { query: q.into(), pos_doc: String::new(), pos_section: String::new(),
            neg_doc: String::new(), neg_section: String::new(), grade: 2,
            q_tokens: tokenize(q), pos_tokens: tokenize(pos), neg_tokens: tokenize(neg) }
    }
    #[test]
    fn learns_synonym_association() {
        // automobile↔car and fee↔charge share no stems/trigrams by design.
        let raw = [
            pair("automobile price", "car cost value", "bicycle wheel spokes"),
            pair("automobile rental", "car hire service", "bicycle pedal chain"),
            pair("fee amount", "charge total sum", "recipe flour sugar"),
            pair("fee payment", "charge payment due", "garden soil seeds"),
            pair("car automobile", "car vehicle motor", "boat sail harbour"),
            pair("charge fee", "charge fee billed", "museum ticket tour"),
        ];
        let mut m = LearnedModel::new_seeded(42);
        let before = pair_correct(&m, &raw[0]).unwrap_or(false);
        let rep = train(&mut m, &raw, 60, 0.08);
        assert!(rep.train_acc_after >= 0.99, "{:?} before={before}", rep.train_acc_after);
        let q = m.embed(&tokenize("automobile"));
        let car = m.embed(&tokenize("car"));
        let bike = m.embed(&tokenize("bicycle wheel"));
        assert!(m.score_vec(&q, &car) > m.score_vec(&q, &bike));
    }
}
