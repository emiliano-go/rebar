//! T5-small greedy answer generator on candle-core, CPU.
//!
//! Decoder KV cache for self-attention and a precomputed encoder cross-attention
//! cache per layer; greedy argmax generation up to `max_target` tokens. Weights
//! are f16, activations f32.

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use std::fs;
use std::path::Path;

const D_MODEL: usize = 512;
const D_KV: usize = 64;
const HEADS: usize = 8;
const LAYERS: usize = 6;
const NUM_BUCKETS: usize = 32;
const MAX_DISTANCE: i64 = 128;

enum Weight {
    F16(Tensor), // [in, out] F16
    Q8(QMatMul),
}

struct Linear {
    w: Weight,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.w {
            Weight::F16(w) => x.to_dtype(DType::F16)?.matmul(w)?.to_dtype(DType::F32),
            Weight::Q8(q) => q.forward(&x.to_dtype(DType::F32)?)?.to_dtype(DType::F32),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct LoopCfg {
    input_layers: usize,
    recurrent_layers: usize,
    output_layers: usize,
    max_loops: usize,
    default_loops: usize,
    conditioning: bool,
}

impl LoopCfg {
    fn is_looped(&self) -> bool {
        self.recurrent_layers > 0
            && self.input_layers + self.recurrent_layers + self.output_layers > 0
    }
}

/// Affine layer with a bias (used by the loop-conditioning MLP and the
/// per-layer scale/shift heads); weight is [in, out] F16, bias [1, out] F32.
struct Affine {
    w: Tensor,
    b: Tensor,
}

impl Affine {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.to_dtype(DType::F16)?
            .matmul(&self.w)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.b)
    }
}

struct CondNet {
    fc1: Affine,
    fc2: Affine,
    r_scale: Vec<Affine>,
    r_shift: Vec<Affine>,
    o_scale: Vec<Affine>,
    o_shift: Vec<Affine>,
}

#[derive(Clone, Copy)]
struct LoopSlot {
    layer: usize,
    cond_idx: Option<usize>,
    kind: u8, // 0 = recurrent block, 1 = output block
    pos: usize,
}

fn loop_cfg_from_file(weights: &str) -> LoopCfg {
    let dir = Path::new(weights).parent().unwrap_or(Path::new("."));
    let path = dir.join("loop.json");
    if let Ok(raw) = fs::read_to_string(path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let g = |k: &str, d: usize| -> usize {
                v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
            };
            return LoopCfg {
                input_layers: g("input_layers", 2),
                recurrent_layers: g("recurrent_layers", 2),
                output_layers: g("output_layers", 2),
                max_loops: g("max_loops", 4),
                default_loops: g("default_loops", 1),
                conditioning: v.get("conditioning").and_then(|x| x.as_bool()).unwrap_or(true),
            };
        }
    }
    LoopCfg::default()
}

fn sinusoidal(scalar: f64, half: usize) -> Vec<f32> {
    let denom = ((half as f64) - 1.0).max(1.0);
    let mut out = Vec::with_capacity(half * 2);
    let mut args = Vec::with_capacity(half);
    for i in 0..half {
        let freq = (-((10000.0f64).ln()) / denom * (i as f64)).exp();
        args.push(scalar * freq);
    }
    for a in &args {
        out.push(a.sin() as f32);
    }
    for a in &args {
        out.push(a.cos() as f32);
    }
    out
}

fn cond_features(tau: f64, kappa: f64) -> Vec<f32> {
    let mut out = sinusoidal(tau, 32);
    out.extend(sinusoidal(kappa, 32));
    out
}

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    e.broadcast_div(&s)
}

fn layer_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    // T5 layer norm is RMSNorm: no mean subtraction, no bias.
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    x.broadcast_div(&denom)?.broadcast_mul(w)
}

fn rel_bucket(rel: i64, bidirectional: bool) -> usize {
    let mut num_buckets: i64 = NUM_BUCKETS as i64;
    let mut buckets: i64 = 0;
    let r;
    if bidirectional {
        num_buckets /= 2;
        if rel > 0 {
            buckets += num_buckets;
        }
        r = rel.abs();
    } else {
        r = -rel.min(0);
    }
    let max_exact = num_buckets / 2;
    let v = if r < max_exact {
        r
    } else {
        let f = (r as f64 / max_exact as f64).ln() / (MAX_DISTANCE as f64 / max_exact as f64).ln();
        let big = max_exact + (f * (num_buckets - max_exact) as f64) as i64;
        big.min(num_buckets - 1)
    };
    (buckets + v) as usize
}

fn pos_bias_from(
    rel_bias: &[f32], // [32, HEADS] flattened bucket-major
    q_len: usize,
    k_len: usize,
    q_offset: usize,
    bidirectional: bool,
) -> Vec<f32> {
    // layout [1, HEADS, q_len, k_len]
    let mut out = vec![0f32; HEADS * q_len * k_len];
    for q in 0..q_len {
        let ctx_pos = (q + q_offset) as i64;
        for k in 0..k_len {
            let rel = k as i64 - ctx_pos;
            let b = rel_bucket(rel, bidirectional);
            for h in 0..HEADS {
                out[h * q_len * k_len + q * k_len + k] = rel_bias[b * HEADS + h];
            }
        }
    }
    out
}

struct EncLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln1: Tensor,
    wi: Linear,
    wo: Linear,
    ln2: Tensor,
}

struct DecLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_o: Linear,
    ln1: Tensor,
    ln2: Tensor,
    wi: Linear,
    wo: Linear,
    ln3: Tensor,
}

pub struct T5Gen {
    dev: Device,
    shared: Tensor, // [VOCAB, 512] F16
    lm_head: Tensor, // [512, VOCAB] F16 (transposed from [VOCAB,512])
    enc: Vec<EncLayer>,
    dec: Vec<DecLayer>,
    enc_final_ln: Tensor,
    dec_final_ln: Tensor,
    enc_rel_bias: Vec<f32>, // [32, HEADS]
    dec_rel_bias: Vec<f32>,
    pub max_input: usize,
    pub max_target: usize,
    eos_id: i32,
    loop_cfg: LoopCfg,
    cond: Option<CondNet>,
    lm_head_q: Option<QMatMul>,
}

struct Loader<'a> {
    st: &'a MmapedSafetensors,
    dev: &'a Device,
    int8: bool,
}

impl<'a> Loader<'a> {
    fn raw(&self, name: &str) -> Result<Tensor> {
        self.st.load(name, self.dev)
    }
    fn linear(&self, prefix: &str) -> Result<Linear> {
        let w = self.raw(&format!("{prefix}.weight"))?;
        if self.int8 {
            let qt = QTensor::quantize(&w.to_dtype(DType::F32)?, GgmlDType::Q8_0)?;
            return Ok(Linear { w: Weight::Q8(QMatMul::from_qtensor(qt)?) });
        }
        Ok(Linear {
            w: Weight::F16(w.t()?.contiguous()?.to_dtype(DType::F16)?),
        })
    }
    fn vec(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(DType::F32)
    }
    fn mat(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(DType::F16)
    }
    fn affine(&self, prefix: &str) -> Result<Affine> {
        let w = self.raw(&format!("{prefix}.weight"))?;
        let out_d = w.dim(0)?;
        let b = self
            .raw(&format!("{prefix}.bias"))?
            .to_dtype(DType::F32)?
            .reshape((1, out_d))?;
        Ok(Affine {
            w: w.t()?.contiguous()?.to_dtype(DType::F16)?,
            b,
        })
    }
}

fn read_rel_bias(t: &Tensor) -> Result<Vec<f32>> {
    // [32, HEADS] f32
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(v)
}

impl T5Gen {
    pub fn load(weights: &str, max_input: usize, max_target: usize) -> Result<Self> {
        let dev = Device::Cpu;
        let st = unsafe { MmapedSafetensors::new(weights)? };
        let int8 = std::env::var("REBAR_T5_INT8")
            .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "off" | ""))
            .unwrap_or(false);
        let ldr = Loader { st: &st, dev: &dev, int8 };
        let shared = ldr.mat("shared.weight")?;
        let lm_head = shared.t()?.contiguous()?;
        let lm_head_q = if int8 {
            let qt = QTensor::quantize(&shared.to_dtype(DType::F32)?, GgmlDType::Q8_0)?;
            Some(QMatMul::from_qtensor(qt)?)
        } else {
            None
        };
        let mut enc = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("encoder.block.{i}");
            enc.push(EncLayer {
                q: ldr.linear(&format!("{p}.layer.0.SelfAttention.q"))?,
                k: ldr.linear(&format!("{p}.layer.0.SelfAttention.k"))?,
                v: ldr.linear(&format!("{p}.layer.0.SelfAttention.v"))?,
                o: ldr.linear(&format!("{p}.layer.0.SelfAttention.o"))?,
                ln1: ldr.vec(&format!("{p}.layer.0.layer_norm.weight"))?,
                wi: ldr.linear(&format!("{p}.layer.1.DenseReluDense.wi"))?,
                wo: ldr.linear(&format!("{p}.layer.1.DenseReluDense.wo"))?,
                ln2: ldr.vec(&format!("{p}.layer.1.layer_norm.weight"))?,
            });
        }
        let mut dec = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("decoder.block.{i}");
            dec.push(DecLayer {
                q: ldr.linear(&format!("{p}.layer.0.SelfAttention.q"))?,
                k: ldr.linear(&format!("{p}.layer.0.SelfAttention.k"))?,
                v: ldr.linear(&format!("{p}.layer.0.SelfAttention.v"))?,
                o: ldr.linear(&format!("{p}.layer.0.SelfAttention.o"))?,
                cross_q: ldr.linear(&format!("{p}.layer.1.EncDecAttention.q"))?,
                cross_k: ldr.linear(&format!("{p}.layer.1.EncDecAttention.k"))?,
                cross_v: ldr.linear(&format!("{p}.layer.1.EncDecAttention.v"))?,
                cross_o: ldr.linear(&format!("{p}.layer.1.EncDecAttention.o"))?,
                ln1: ldr.vec(&format!("{p}.layer.0.layer_norm.weight"))?,
                ln2: ldr.vec(&format!("{p}.layer.1.layer_norm.weight"))?,
                wi: ldr.linear(&format!("{p}.layer.2.DenseReluDense.wi"))?,
                wo: ldr.linear(&format!("{p}.layer.2.DenseReluDense.wo"))?,
                ln3: ldr.vec(&format!("{p}.layer.2.layer_norm.weight"))?,
            });
        }
        let enc_final_ln = ldr.vec("encoder.final_layer_norm.weight")?;
        let dec_final_ln = ldr.vec("decoder.final_layer_norm.weight")?;
        let enc_rel_bias = read_rel_bias(&ldr.raw(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        )?)?;
        let dec_rel_bias = read_rel_bias(&ldr.raw(
            "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        )?)?;
        let loop_cfg = loop_cfg_from_file(weights);
        let mut cond: Option<CondNet> = None;
        if loop_cfg.is_looped() && loop_cfg.conditioning {
            let fc1 = ldr.affine("looped.cond_mlp.0")?;
            let fc2 = ldr.affine("looped.cond_mlp.2")?;
            let mut r_scale = Vec::new();
            let mut r_shift = Vec::new();
            for j in 0..loop_cfg.recurrent_layers {
                r_scale.push(ldr.affine(&format!("looped.r_scale.{j}"))?);
                r_shift.push(ldr.affine(&format!("looped.r_shift.{j}"))?);
            }
            let mut o_scale = Vec::new();
            let mut o_shift = Vec::new();
            for j in 0..loop_cfg.output_layers {
                o_scale.push(ldr.affine(&format!("looped.o_scale.{j}"))?);
                o_shift.push(ldr.affine(&format!("looped.o_shift.{j}"))?);
            }
            cond = Some(CondNet { fc1, fc2, r_scale, r_shift, o_scale, o_shift });
        }
        Ok(Self {
            dev,
            shared,
            lm_head,
            enc,
            dec,
            enc_final_ln,
            dec_final_ln,
            enc_rel_bias,
            dec_rel_bias,
            max_input,
            max_target,
            eos_id: 1,
            loop_cfg,
            cond,
            lm_head_q,
        })
    }

    fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        let idx = Tensor::from_slice(ids, (ids.len(),), &self.dev)?;
        self.shared.index_select(&idx, 0)?.to_dtype(DType::F32)
    }

    fn attention(
        &self,
        x: &Tensor,
        q_w: &Linear,
        k_w: &Linear,
        v_w: &Linear,
        o_w: &Linear,
        k_src: &Tensor,
        v_src: &Tensor,
        bias: Option<&Tensor>,
        bidirectional: bool,
        scale: f64,
    ) -> Result<Tensor> {
        let n = x.dim(0)?;
        let q = q_w.forward(x)?.reshape((n, HEADS, D_KV))?.transpose(0, 1)?;
        let k = k_w
            .forward(k_src)?
            .reshape((k_src.dim(0)?, HEADS, D_KV))?
            .transpose(0, 1)?;
        let v = v_w
            .forward(v_src)?
            .reshape((v_src.dim(0)?, HEADS, D_KV))?
            .transpose(0, 1)?;
        let _ = bidirectional;
        let mut scores = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
        scores = (scores * scale)?;
        if let Some(b) = bias {
            scores = scores.broadcast_add(b)?;
        }
        let probs = softmax_last(&scores)?;
        let ctx = probs.matmul(&v)?;
        let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((n, D_MODEL))?;
        o_w.forward(&ctx)
    }

    fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        let n = ids.len();
        let mut x = self.embed(ids)?;
        let bias = Tensor::from_slice(
            &pos_bias_from(&self.enc_rel_bias, n, n, 0, true),
            (HEADS, n, n),
            &self.dev,
        )?;
        let scale = 1.0;
        for layer in &self.enc {
            let normed = layer_norm(&x, &layer.ln1, 1e-6)?;
            let attn = self.attention(
                &normed,
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.o,
                &normed,
                &normed,
                Some(&bias),
                true,
                scale,
            )?;
            x = x.add(&attn)?;
            let normed = layer_norm(&x, &layer.ln2, 1e-6)?;
            let h = layer.wi.forward(&normed)?.relu()?;
            let ff = layer.wo.forward(&h)?;
            x = x.add(&ff)?;
        }
        layer_norm(&x, &self.enc_final_ln, 1e-6)
    }

    fn cross_cache(&self, enc_out: &Tensor) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
        let n = enc_out.dim(0)?;
        let mut ks = Vec::with_capacity(LAYERS);
        let mut vs = Vec::with_capacity(LAYERS);
        for layer in &self.dec {
            let k = layer
                .cross_k
                .forward(enc_out)?
                .reshape((n, HEADS, D_KV))?
                .transpose(0, 1)?
                .contiguous()?;
            let v = layer
                .cross_v
                .forward(enc_out)?
                .reshape((n, HEADS, D_KV))?
                .transpose(0, 1)?
                .contiguous()?;
            ks.push(k);
            vs.push(v);
        }
        Ok((ks, vs))
    }

    fn cond_vector(&self, net: &CondNet, loop_idx: usize, k: usize) -> Result<Vec<f32>> {
        let feat = cond_features(
            loop_idx as f64 / k as f64,
            k as f64 / self.loop_cfg.max_loops as f64,
        );
        let x = Tensor::from_slice(&feat, (1, feat.len()), &self.dev)?;
        let h = net.fc1.forward(&x)?.relu()?;
        let c = net.fc2.forward(&h)?;
        c.i(0)?.to_vec1::<f32>()
    }

    fn cond_vectors(&self, k: usize) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        if let Some(net) = self.cond.as_ref() {
            for i in 1..=k {
                out.push(self.cond_vector(net, i, k)?);
            }
        }
        Ok(out)
    }

    fn slots(&self, k: usize) -> Vec<LoopSlot> {
        let lc = &self.loop_cfg;
        if !lc.is_looped() {
            return (0..self.dec.len())
                .map(|i| LoopSlot { layer: i, cond_idx: None, kind: 0, pos: 0 })
                .collect();
        }
        let mut v = Vec::new();
        for i in 0..lc.input_layers {
            v.push(LoopSlot { layer: i, cond_idx: None, kind: 0, pos: 0 });
        }
        for li in 0..k {
            for j in 0..lc.recurrent_layers {
                v.push(LoopSlot {
                    layer: lc.input_layers + j,
                    cond_idx: Some(li),
                    kind: 0,
                    pos: j,
                });
            }
        }
        for j in 0..lc.output_layers {
            v.push(LoopSlot {
                layer: lc.input_layers + lc.recurrent_layers + j,
                cond_idx: Some(k - 1),
                kind: 1,
                pos: j,
            });
        }
        v
    }

    fn modulate(&self, x: &Tensor, c: &[f32], scale: &Affine, shift: &Affine) -> Result<Tensor> {
        let ct = Tensor::from_slice(c, (1, c.len()), &self.dev)?;
        let sc = scale.forward(&ct)?.affine(1.0, 1.0)?;
        let sh = shift.forward(&ct)?;
        x.broadcast_mul(&sc)?.broadcast_add(&sh)
    }

    /// The score of every token to come next.
    fn decode_step(
        &self,
        token: u32,
        past_self: &mut Vec<(Tensor, Tensor)>,
        cross_k: &[Tensor],
        cross_v: &[Tensor],
        slots: &[LoopSlot],
        conds: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let first = past_self.is_empty();
        let past_len = if first {
            0
        } else {
            past_self[0].0.dim(1)?
        };
        let mut x = self.embed(&[token])?; // [1, D_MODEL]
        let scale = 1.0;
        let pb = pos_bias_from(&self.dec_rel_bias, 1, past_len + 1, past_len, false);
        let pb_t = Tensor::from_slice(&pb, (HEADS, 1, past_len + 1), &self.dev)?;
        for (slot_i, slot) in slots.iter().enumerate() {
            let layer = &self.dec[slot.layer];
            if let (Some(ci), Some(net)) = (slot.cond_idx, self.cond.as_ref()) {
                let c = &conds[ci];
                let (sc, sh) = if slot.kind == 0 {
                    (&net.r_scale[slot.pos], &net.r_shift[slot.pos])
                } else {
                    (&net.o_scale[slot.pos], &net.o_shift[slot.pos])
                };
                x = self.modulate(&x, c, sc, sh)?;
            }
            let normed = layer_norm(&x, &layer.ln1, 1e-6)?;
            let q = layer.q.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let k_new = layer.k.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let v_new = layer.v.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let (k, v) = if first {
                (k_new, v_new)
            } else {
                let (pk, pv) = &past_self[slot_i];
                (
                    Tensor::cat(&[pk, &k_new], 1)?.contiguous()?,
                    Tensor::cat(&[pv, &v_new], 1)?.contiguous()?,
                )
            };
            if first {
                past_self.push((k.clone(), v.clone()));
            } else {
                past_self[slot_i] = (k.clone(), v.clone());
            }
            let mut scores = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
            scores = (scores * scale)?;
            scores = scores.broadcast_add(&pb_t)?;
            let probs = softmax_last(&scores)?;
            let ctx = probs.matmul(&v)?;
            let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((1, D_MODEL))?;
            let attn = layer.o.forward(&ctx)?;
            x = x.add(&attn)?;
            // cross-attention
            let normed2 = layer_norm(&x, &layer.ln2, 1e-6)?;
            let qc = layer
                .cross_q
                .forward(&normed2)?
                .reshape((1, HEADS, D_KV))?
                .transpose(0, 1)?;
            let mut cscores =
                qc.matmul(&cross_k[slot.layer].transpose(1, 2)?.contiguous()?)?;
            cscores = (cscores * scale)?;
            let cprobs = softmax_last(&cscores)?;
            let cctx = cprobs.matmul(&cross_v[slot.layer])?;
            let cctx = cctx.transpose(0, 1)?.contiguous()?.reshape((1, D_MODEL))?;
            let cattn = layer.cross_o.forward(&cctx)?;
            x = x.add(&cattn)?;
            // FFN
            let normed3 = layer_norm(&x, &layer.ln3, 1e-6)?;
            let h = layer.wi.forward(&normed3)?.relu()?;
            let ff = layer.wo.forward(&h)?;
            x = x.add(&ff)?;
        }
        let x = layer_norm(&x, &self.dec_final_ln, 1e-6)?;
        // T5ForConditionalGeneration scales decoder outputs before lm_head.
        let x = (x * (D_MODEL as f64).powf(-0.5))?;
        let logits = if let Some(q) = self.lm_head_q.as_ref() {
            q.forward(&x.to_dtype(DType::F32)?)?.to_dtype(DType::F32)?
        } else {
            x.to_dtype(DType::F16)?.matmul(&self.lm_head)?.to_dtype(DType::F32)?
        };
        let row = logits.i(0)?;
        row.to_vec1::<f32>()
    }

    pub fn encode_trace(&self, input_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let n = input_ids.len();
        let mut trace: Vec<Vec<f32>> = Vec::new();
        let mut x = self.embed(input_ids)?;
        trace.push(x.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let bias = Tensor::from_slice(
            &pos_bias_from(&self.enc_rel_bias, n, n, 0, true),
            (HEADS, n, n),
            &self.dev,
        )?;
        let scale = 1.0;
        for layer in &self.enc {
            let normed = layer_norm(&x, &layer.ln1, 1e-6)?;
            trace.push(normed.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
            let attn = self.attention(
                &normed, &layer.q, &layer.k, &layer.v, &layer.o,
                &normed, &normed, Some(&bias), true, scale,
            )?;
            trace.push(attn.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
            x = x.add(&attn)?;
            let normed = layer_norm(&x, &layer.ln2, 1e-6)?;
            let h = layer.wi.forward(&normed)?.relu()?;
            let ff = layer.wo.forward(&h)?;
            trace.push(ff.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
            x = x.add(&ff)?;
        }
        let xf = layer_norm(&x, &self.enc_final_ln, 1e-6)?;
        trace.push(xf.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        Ok(trace)
    }

    pub fn encode_debug(&self, input_ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let n = input_ids.len();
        let mut out: Vec<Vec<f32>> = Vec::new();
        let x0 = self.embed(input_ids)?;
        let layer = &self.enc[0];
        let normed = layer_norm(&x0, &layer.ln1, 1e-6)?;
        out.push(normed.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let q = layer.q.forward(&normed)?;
        let k = layer.k.forward(&normed)?;
        let v = layer.v.forward(&normed)?;
        out.push(q.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        out.push(k.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        out.push(v.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let qh = q.reshape((n, HEADS, D_KV))?.transpose(0, 1)?;
        let kh = k.reshape((n, HEADS, D_KV))?.transpose(0, 1)?;
        let scale = 1.0;
        let scores = (qh.matmul(&kh.transpose(1, 2)?.contiguous()?)? * scale)?;
        out.push(scores.i((0, 0))?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let bias = Tensor::from_slice(&pos_bias_from(&self.enc_rel_bias, n, n, 0, true), (HEADS, n, n), &self.dev)?;
        out.push(bias.i((0, 0))?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let probs = softmax_last(&scores.broadcast_add(&bias)?)?;
        out.push(probs.i((0, 0))?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        let vh = v.reshape((n, HEADS, D_KV))?.transpose(0, 1)?;
        let ctx = probs.matmul(&vh)?;
        let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((n, D_MODEL))?;
        let attn = layer.o.forward(&ctx)?;
        out.push(attn.i(0)?.narrow(0, 0, 4)?.to_vec1::<f32>()?);
        Ok(out)
    }

    pub fn encode_flat(&self, input_ids: &[u32]) -> Result<(Vec<usize>, Vec<f32>)> {
        let e = self.encode(input_ids)?;
        let dims = e.dims().to_vec();
        let flat = e.flatten_all()?.to_vec1::<f32>()?;
        Ok((dims, flat))
    }

    pub fn default_loops(&self) -> usize {
        self.loop_cfg.default_loops.max(1)
    }

    pub fn generate(&self, input_ids: &[u32], loops: usize) -> Result<Vec<u32>> {
        self.run(input_ids, loops, likeliest)
    }

    /// New wording: drawn, not the likeliest, so the same request is worded anew. No banned token can
    /// come out, and a slot only when the request holds it, once.
    pub fn draw(&self, input_ids: &[u32], loops: usize, how: &Draw, banned: &[bool]) -> Result<Vec<u32>> {
        let mut rng = Rng(how.seed);
        let mut left: Vec<u32> = input_ids.iter().copied().filter(|&t| is_slot(t)).collect();
        self.run(input_ids, loops, |mut scores| {
            for (i, v) in scores.iter_mut().enumerate() {
                let t = i as u32;
                if banned.get(i).copied().unwrap_or(true) && !(is_slot(t) && left.contains(&t)) {
                    *v = f32::NEG_INFINITY;
                }
            }
            let t = pick(&scores, how, &mut rng);
            left.retain(|&x| x != t);
            t
        })
    }

    fn run(&self, input_ids: &[u32], loops: usize, mut choose: impl FnMut(Vec<f32>) -> u32) -> Result<Vec<u32>> {
        let enc_out = self.encode(input_ids)?;
        let (ck, cv) = self.cross_cache(&enc_out)?;
        let k = if self.loop_cfg.is_looped() {
            loops.clamp(1, self.loop_cfg.max_loops.max(1))
        } else {
            1
        };
        let slots = self.slots(k);
        let conds = self.cond_vectors(k)?;
        let mut out = Vec::new();
        let mut past: Vec<(Tensor, Tensor)> = Vec::new();
        let mut token: u32 = 0; // decoder_start_token_id = pad = 0
        for _ in 0..self.max_target {
            token = choose(self.decode_step(token, &mut past, &ck, &cv, &slots, &conds)?);
            if token == self.eos_id as u32 {
                break;
            }
            out.push(token);
        }
        Ok(out)
    }
}

/// How freely new wording is drawn.
pub struct Draw {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// `<extra_id_0>` is 32099, `<extra_id_99>` is 32000.
pub fn is_slot(token: u32) -> bool {
    (32000..32100).contains(&token)
}

fn likeliest(scores: Vec<f32>) -> u32 {
    let mut best = 0usize;
    for (i, &v) in scores.iter().enumerate() {
        if v > scores[best] {
            best = i;
        }
    }
    best as u32
}

/// SplitMix64: small, and the same everywhere for one seed.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One of the likeliest tokens that together hold `top_p` of the chance.
fn pick(scores: &[f32], how: &Draw, rng: &mut Rng) -> u32 {
    if how.temperature <= 0.0 {
        return likeliest(scores.to_vec());
    }
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| scores[i].is_finite()).collect();
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(200);
    let top = scores[order[0]];
    let mut chance: Vec<f32> = order.iter().map(|&i| ((scores[i] - top) / how.temperature).exp()).collect();
    let all: f32 = chance.iter().sum();
    let (mut held, mut n) = (0.0, 0);
    while n < chance.len() && held < how.top_p * all {
        held += chance[n];
        n += 1;
    }
    chance.truncate(n.max(1));
    let mut at = rng.unit() * chance.iter().sum::<f32>();
    for (c, &i) in chance.iter().zip(&order) {
        at -= c;
        if at < 0.0 {
            return i as u32;
        }
    }
    order[chance.len() - 1] as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_differ_by_seed_and_never_leave_the_likeliest() {
        let scores = [1.0, 5.0, 4.8, f32::NEG_INFINITY, 4.9];
        let how = |seed| Draw { temperature: 0.9, top_p: 0.9, seed };
        let got: Vec<u32> = (0..200).map(|s| pick(&scores, &how(s), &mut Rng(s))).collect();
        assert!(got.iter().all(|t| [1, 2, 4].contains(t)));
        assert!([1, 2, 4].iter().all(|t| got.contains(t)));
        assert_eq!(pick(&scores, &Draw { temperature: 0.0, top_p: 1.0, seed: 1 }, &mut Rng(1)), 1);
    }
}
