//! MiniLM (BERT) extractive QA reader on candle-core, CPU.
//!
//! Weights are kept in f16 (half the RAM) and each linear layer runs the f16
//! matmul with f32 accumulation via the `gemm` crate (multithreaded, AVX2).
//! Normalization, softmax and the attention score matmuls stay f32.

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use crate::wp::WordPiece;

const HIDDEN: usize = 384;
const HEADS: usize = 12;
const HEAD_DIM: usize = 32;
const LAYERS: usize = 12;

struct Linear {
    w: Tensor, // [in, out] F16
    b: Option<Tensor>, // [out] F32
}

fn weight_dtype() -> DType {
    if std::env::var("REBAR_WEB_F32").map(|v| v == "1").unwrap_or(false) {
        DType::F32
    } else {
        DType::F16
    }
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = if self.w.dtype() == DType::F32 {
            x.matmul(&self.w)?
        } else {
            x.to_dtype(DType::F16)?.matmul(&self.w)?.to_dtype(DType::F32)?
        };
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    e.broadcast_div(&s)
}

fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    xc.broadcast_div(&denom)?
        .broadcast_mul(w)?
        .broadcast_add(b)
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln1_w: Tensor,
    ln1_b: Tensor,
    ffn_i: Linear,
    ffn_o: Linear,
    ln2_w: Tensor,
    ln2_b: Tensor,
}

pub struct BertQa {
    dev: Device,
    word_emb: Tensor,  // [vocab, hidden] F16
    pos_emb: Tensor,   // [512, hidden] F16
    type_emb: Tensor,  // [2, hidden] F16
    emb_ln_w: Tensor,
    emb_ln_b: Tensor,
    layers: Vec<Layer>,
    loops: usize,
    qa_w: Tensor, // [hidden, 2] F16
    qa_b: Tensor, // [2] F32
    pub tok: WordPiece,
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
        // safetensors linear weight is [out, in]; transpose to [in, out].
        let w = w.t()?.contiguous()?.to_dtype(weight_dtype())?;
        let b = match self.raw(&format!("{prefix}.bias")) {
            Ok(b) => Some(b.to_dtype(DType::F32)?),
            Err(_) => None,
        };
        Ok(Linear { w, b })
    }
    fn vec(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(DType::F32)
    }
    fn emb(&self, name: &str) -> Result<Tensor> {
        self.raw(name)?.to_dtype(weight_dtype())
    }
}

impl BertQa {
    pub fn load(weights: &str, vocab: &str) -> Result<Self> {
        let dev = Device::Cpu;
        let st = unsafe { MmapedSafetensors::new(weights)? };
        let ldr = Loader { st: &st, dev: &dev };
        let word_emb = ldr.emb("bert.embeddings.word_embeddings.weight")?;
        let pos_emb = ldr.emb("bert.embeddings.position_embeddings.weight")?;
        let type_emb = ldr.emb("bert.embeddings.token_type_embeddings.weight")?;
        let emb_ln_w = ldr.vec("bert.embeddings.LayerNorm.weight")?;
        let emb_ln_b = ldr.vec("bert.embeddings.LayerNorm.bias")?;
        // Optional loop.json next to the weights: shared-block depth.
        let mut n_layers = LAYERS;
        let mut loops = 1usize;
        if let Some(parent) = std::path::Path::new(weights).parent() {
            if let Ok(raw) = std::fs::read_to_string(parent.join("loop.json")) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(k) = v.get("num_hidden_layers").and_then(|x| x.as_u64()) {
                        n_layers = (k as usize).clamp(1, 64);
                    }
                    if let Some(l) = v.get("loop_count").and_then(|x| x.as_u64()) {
                        loops = (l as usize).clamp(1, 16);
                    }
                }
            }
        }
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("bert.encoder.layer.{i}");
            layers.push(Layer {
                q: ldr.linear(&format!("{p}.attention.self.query"))?,
                k: ldr.linear(&format!("{p}.attention.self.key"))?,
                v: ldr.linear(&format!("{p}.attention.self.value"))?,
                o: ldr.linear(&format!("{p}.attention.output.dense"))?,
                ln1_w: ldr.vec(&format!("{p}.attention.output.LayerNorm.weight"))?,
                ln1_b: ldr.vec(&format!("{p}.attention.output.LayerNorm.bias"))?,
                ffn_i: ldr.linear(&format!("{p}.intermediate.dense"))?,
                ffn_o: ldr.linear(&format!("{p}.output.dense"))?,
                ln2_w: ldr.vec(&format!("{p}.output.LayerNorm.weight"))?,
                ln2_b: ldr.vec(&format!("{p}.output.LayerNorm.bias"))?,
            });
        }
        let qa_w = ldr
            .raw("qa_outputs.weight")?
            .t()?
            .contiguous()?
            .to_dtype(weight_dtype())?;
        let qa_b = ldr.vec("qa_outputs.bias")?;
        let tok = WordPiece::from_file(vocab).map_err(candle_core::Error::Msg)?;
        Ok(Self {
            dev,
            word_emb,
            pos_emb,
            type_emb,
            emb_ln_w,
            emb_ln_b,
            layers,
            loops,
            qa_w,
            qa_b,
            tok,
        })
    }

    fn forward(&self, ids: &[i32], types: &[i32]) -> Result<Tensor> {
        let n = ids.len();
        let ids_u: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
        let types_u: Vec<u32> = types.iter().map(|&x| x as u32).collect();
        let pos_u: Vec<u32> = (0..n as u32).collect();
        let ids_t = Tensor::from_slice(&ids_u, (n,), &self.dev)?;
        let types_t = Tensor::from_slice(&types_u, (n,), &self.dev)?;
        let pos_t = Tensor::from_slice(&pos_u, (n,), &self.dev)?;
        let we = self.word_emb.index_select(&ids_t, 0)?;
        let pe = self.pos_emb.index_select(&pos_t, 0)?;
        let te = self.type_emb.index_select(&types_t, 0)?;
        let mut x = we.add(&pe)?.add(&te)?.to_dtype(DType::F32)?;
        x = layer_norm(&x, &self.emb_ln_w, &self.emb_ln_b, 1e-12)?;
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        for _loop in 0..self.loops {
        for layer in &self.layers {
            // self-attention, post-norm
            let q = layer.q.forward(&x)?.reshape((n, HEADS, HEAD_DIM))?.transpose(0, 1)?;
            let k = layer.k.forward(&x)?.reshape((n, HEADS, HEAD_DIM))?.transpose(0, 1)?;
            let v = layer.v.forward(&x)?.reshape((n, HEADS, HEAD_DIM))?.transpose(0, 1)?;
            let scores = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
            let probs = softmax_last(&(scores * scale)?)?;
            let ctx = probs.matmul(&v)?;
            let ctx = ctx.transpose(0, 1)?.contiguous()?.reshape((n, HIDDEN))?;
            let attn = layer.o.forward(&ctx)?;
            let x1 = layer_norm(&x.add(&attn)?, &layer.ln1_w, &layer.ln1_b, 1e-12)?;
            // feed-forward, post-norm
            let inter = layer.ffn_i.forward(&x1)?.gelu_erf()?;
            let ffn = layer.ffn_o.forward(&inter)?;
            x = layer_norm(&x1.add(&ffn)?, &layer.ln2_w, &layer.ln2_b, 1e-12)?;
        }
        }
        Ok(x)
    }

    /// `_span` equivalent: (answer, score).
    pub fn span(&self, question: &str, context: &str, max_len: usize) -> Result<(String, f32)> {
        let (ids, types) = self.tok.encode_pair(question, context, max_len);
        let n = ids.len();
        let x = self.forward(&ids, &types)?;
        let logits = if self.qa_w.dtype() == DType::F32 {
            x.matmul(&self.qa_w)?.broadcast_add(&self.qa_b)?
        } else {
            x.to_dtype(DType::F16)?
                .matmul(&self.qa_w)?
                .to_dtype(DType::F32)?
                .broadcast_add(&self.qa_b)?
        }; // [n, 2]
        let start = logits.i((.., 0))?.to_vec1::<f32>()?;
        let end = logits.i((.., 1))?.to_vec1::<f32>()?;
        let null = start[0] + end[0];
        let mut best_i = 0usize;
        let mut best_j = 0usize;
        for (i, &v) in start.iter().enumerate() {
            if v > start[best_i] {
                best_i = i;
            }
        }
        for (j, &v) in end.iter().enumerate() {
            if v > end[best_j] {
                best_j = j;
            }
        }
        if best_j < best_i {
            best_j = best_i;
        }
        let score = start[best_i] + end[best_j] - null;
        if best_i >= n {
            return Ok((String::new(), score));
        }
        let answer = self.tok.decode(&ids[best_i..=best_j.min(n - 1)]);
        Ok((answer, score))
    }
}
