//! T5-small greedy answer generator on candle-core, CPU.
//!
//! Decoder KV cache for self-attention and a precomputed encoder cross-attention
//! cache per layer; greedy argmax generation up to `max_target` tokens. Weights
//! are f16, activations f32.

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, IndexOp, Result, Tensor, D};

const D_MODEL: usize = 512;
const D_KV: usize = 64;
const HEADS: usize = 8;
const LAYERS: usize = 6;
const VOCAB: usize = 32128;
const NUM_BUCKETS: usize = 32;
const MAX_DISTANCE: i64 = 128;

struct Linear {
    w: Tensor, // [in, out] F16
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.to_dtype(DType::F16)?
            .matmul(&self.w)?
            .to_dtype(DType::F32)
    }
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
}

struct Loader<'a> {
    st: &'a MmapedSafetensors,
    dev: &'a Device,
}

impl<'a> Loader<'a> {
    fn raw(&self, name: &str) -> Result<Tensor> {
        self.st.load(name, self.dev)
    }
    fn linear(&self, prefix: &str) -> Result<Linear> {
        let w = self.raw(&format!("{prefix}.weight"))?;
        Ok(Linear {
            w: w.t()?.contiguous()?.to_dtype(DType::F16)?,
        })
    }
    fn vec(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(DType::F32)
    }
    fn mat(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(DType::F16)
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
        let ldr = Loader { st: &st, dev: &dev };
        let shared = ldr.mat("shared.weight")?;
        let lm_head = shared.t()?.contiguous()?;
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

    fn decode_step(
        &self,
        token: u32,
        past_self: &mut Vec<(Tensor, Tensor)>,
        cross_k: &[Tensor],
        cross_v: &[Tensor],
    ) -> Result<u32> {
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
        for (i, layer) in self.dec.iter().enumerate() {
            let normed = layer_norm(&x, &layer.ln1, 1e-6)?;
            let q = layer.q.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let k_new = layer.k.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let v_new = layer.v.forward(&normed)?.reshape((1, HEADS, D_KV))?.transpose(0, 1)?;
            let (k, v) = if first {
                (k_new, v_new)
            } else {
                let (pk, pv) = &past_self[i];
                (
                    Tensor::cat(&[pk, &k_new], 1)?.contiguous()?,
                    Tensor::cat(&[pv, &v_new], 1)?.contiguous()?,
                )
            };
            if first {
                past_self.push((k.clone(), v.clone()));
            } else {
                past_self[i] = (k.clone(), v.clone());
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
            let mut cscores = qc.matmul(&cross_k[i].transpose(1, 2)?.contiguous()?)?;
            cscores = (cscores * scale)?;
            let cprobs = softmax_last(&cscores)?;
            let cctx = cprobs.matmul(&cross_v[i])?;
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
        let logits = x.to_dtype(DType::F16)?.matmul(&self.lm_head)?.to_dtype(DType::F32)?;
        let row = logits.i(0)?;
        let vals = row.to_vec1::<f32>()?;
        let mut best = 0usize;
        for (i, &v) in vals.iter().enumerate() {
            if v > vals[best] {
                best = i;
            }
        }
        Ok(best as u32)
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

    pub fn generate(&self, input_ids: &[u32]) -> Result<Vec<u32>> {
        let enc_out = self.encode(input_ids)?;
        let (ck, cv) = self.cross_cache(&enc_out)?;
        let mut out = Vec::new();
        let mut past: Vec<(Tensor, Tensor)> = Vec::new();
        let mut token: u32 = 0; // decoder_start_token_id = pad = 0
        for _ in 0..self.max_target {
            token = self.decode_step(token, &mut past, &ck, &cv)?;
            if token == self.eos_id as u32 {
                break;
            }
            out.push(token);
        }
        Ok(out)
    }
}
