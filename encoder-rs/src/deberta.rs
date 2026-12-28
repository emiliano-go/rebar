//! DeBERTa-v2 / v3 sequence classifier on the CPU, without torch, in f32.
//!
//! Mirrors transformers' DebertaV2 with share_att_key, pos_att_type [c2p, p2c], position
//! buckets, layer-norm on the relative embeddings, no position or token-type embeddings, and
//! the context pooler (token 0, dense, GELU) with a linear classifier. One unpadded sequence at
//! a time; the caller tokenizes and truncates.

use std::ffi::{c_char, CStr};
use std::path::Path;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Tensor, D};

struct Lin {
    w: Tensor, // [in, out]
    b: Tensor, // [out]
}

impl Lin {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.w)?.broadcast_add(&self.b)
    }
}

struct Norm {
    w: Tensor,
    b: Tensor,
    eps: f64,
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let centred = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let spread = (centred.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        centred.broadcast_div(&spread)?.broadcast_mul(&self.w)?.broadcast_add(&self.b)
    }
}

struct Layer {
    query: Lin,
    key: Lin,
    value: Lin,
    attn_out: Lin,
    attn_norm: Norm,
    up: Lin,
    down: Lin,
    out_norm: Norm,
    /// Relative-position projections, computed once from the shared table: [heads, 2*buckets, d].
    pos_query: Tensor,
    pos_key: Tensor,
}

pub struct Deberta {
    words: Tensor,      // [vocab, hidden]
    emb_norm: Norm,
    layers: Vec<Layer>,
    pool: Lin,          // pooler.dense
    classes: Lin,       // classifier
    heads: usize,
    hidden: usize,
    buckets: i64,       // position_buckets; the table holds 2 * buckets rows
    max_position: i64,  // max_relative_positions (max_position_embeddings when -1)
}

fn lin(file: &MmapedSafetensors, name: &str) -> Result<Lin> {
    let w = file.load(&format!("{name}.weight"), &Device::Cpu)?.to_dtype(DType::F32)?;
    Ok(Lin {
        w: w.t()?.contiguous()?,
        b: file.load(&format!("{name}.bias"), &Device::Cpu)?.to_dtype(DType::F32)?,
    })
}

fn norm(file: &MmapedSafetensors, name: &str, eps: f64) -> Result<Norm> {
    Ok(Norm {
        w: file.load(&format!("{name}.weight"), &Device::Cpu)?.to_dtype(DType::F32)?,
        b: file.load(&format!("{name}.bias"), &Device::Cpu)?.to_dtype(DType::F32)?,
        eps,
    })
}

/// transformers' make_log_bucket_position, in f32 as torch computes it.
fn bucket(rel: i64, mid: i64, max_position: i64) -> i64 {
    let r = rel as f32;
    let sign = (rel.signum()) as f32;
    let m = mid as f32;
    let abs_pos = if rel < mid && rel > -mid { (mid - 1) as f32 } else { r.abs() };
    let log_pos = (((abs_pos / m).ln() / (((max_position - 1) as f32) / m).ln()) * (m - 1.0))
        .ceil()
        + m;
    if abs_pos <= m {
        rel
    } else {
        (log_pos * sign) as i64
    }
}

impl Deberta {
    pub fn load(weights: &Path, config: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config)?;
        let config: serde_json::Value =
            serde_json::from_str(&text).map_err(candle_core::Error::wrap)?;
        let number = |key: &str| {
            config[key]
                .as_i64()
                .ok_or_else(|| candle_core::Error::Msg(format!("config has no {key}")))
        };
        let eps = config["layer_norm_eps"].as_f64().unwrap_or(1e-7);
        let heads = number("num_attention_heads")? as usize;
        let hidden = number("hidden_size")? as usize;
        let buckets = number("position_buckets")?;
        let max_position = match number("max_relative_positions")? {
            v if v < 1 => number("max_position_embeddings")?,
            v => v,
        };
        let file = unsafe { MmapedSafetensors::new(weights)? };
        let width = hidden / heads;
        let rel = norm(&file, "deberta.encoder.LayerNorm", eps)?; // LayerNorm over the relative table
        let table = file.load("deberta.encoder.rel_embeddings.weight", &Device::Cpu)?
            .to_dtype(DType::F32)?;
        let table = rel.forward(&table.narrow(0, 0, (2 * buckets) as usize)?)?;
        let mut layers = Vec::new();
        for i in 0..number("num_hidden_layers")? {
            let at = format!("deberta.encoder.layer.{i}");
            let query = lin(&file, &format!("{at}.attention.self.query_proj"))?;
            let key = lin(&file, &format!("{at}.attention.self.key_proj"))?;
            // relative positions use the shared projections, bias included
            let project = |l: &Lin| -> Result<Tensor> {
                table
                    .matmul(&l.w)?
                    .broadcast_add(&l.b)?
                    .reshape((2 * buckets as usize, heads, width))?
                    .transpose(0, 1)?
                    .contiguous()
            };
            layers.push(Layer {
                pos_query: project(&query)?,
                pos_key: project(&key)?,
                query,
                key,
                value: lin(&file, &format!("{at}.attention.self.value_proj"))?,
                attn_out: lin(&file, &format!("{at}.attention.output.dense"))?,
                attn_norm: norm(&file, &format!("{at}.attention.output.LayerNorm"), eps)?,
                up: lin(&file, &format!("{at}.intermediate.dense"))?,
                down: lin(&file, &format!("{at}.output.dense"))?,
                out_norm: norm(&file, &format!("{at}.output.LayerNorm"), eps)?,
            });
        }
        Ok(Self {
            words: file.load("deberta.embeddings.word_embeddings.weight", &Device::Cpu)?
                .to_dtype(DType::F32)?,
            emb_norm: norm(&file, "deberta.embeddings.LayerNorm", eps)?,
            layers,
            pool: lin(&file, "pooler.dense")?,
            classes: lin(&file, "classifier")?,
            heads,
            hidden,
            buckets,
            max_position,
        })
    }

    /// Index tables for c2p and p2c over an n-token sequence, each [heads, n, n] as u32.
    fn indexes(&self, n: usize) -> Result<(Tensor, Tensor)> {
        let span = self.buckets;
        let mut c2p = Vec::with_capacity(n * n);
        let mut p2c = Vec::with_capacity(n * n);
        for a in 0..n {
            for b in 0..n {
                let r = bucket(a as i64 - b as i64, self.buckets / 2, self.max_position);
                c2p.push((r + span).clamp(0, 2 * span - 1) as u32);
                p2c.push((-r + span).clamp(0, 2 * span - 1) as u32);
            }
        }
        let dev = Device::Cpu;
        let c = Tensor::from_vec(c2p, (1, n, n), &dev)?.broadcast_as((self.heads, n, n))?
            .contiguous()?;
        let p = Tensor::from_vec(p2c, (1, n, n), &dev)?.broadcast_as((self.heads, n, n))?
            .contiguous()?;
        Ok((c, p))
    }

    fn attention(&self, layer: &Layer, x: &Tensor, c2p_ix: &Tensor, p2c_ix: &Tensor)
        -> Result<Tensor> {
        let n = x.dim(0)?;
        let width = self.hidden / self.heads;
        let split = |t: Tensor| t.reshape((n, self.heads, width))?.transpose(0, 1)?.contiguous();
        let q = split(layer.query.forward(x)?)?;
        let k = split(layer.key.forward(x)?)?;
        let v = split(layer.value.forward(x)?)?;
        // one scale for all three terms: sqrt(head size * number of terms) = sqrt(64 * 3)
        let scale = ((width * 3) as f64).sqrt();
        let content = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
        let c2p_full = q.matmul(&layer.pos_key.transpose(1, 2)?.contiguous()?)?;
        let c2p = c2p_full.gather(c2p_ix, 2)?;
        let p2c_full = k.matmul(&layer.pos_query.transpose(1, 2)?.contiguous()?)?;
        let p2c = p2c_full.gather(p2c_ix, 2)?.transpose(1, 2)?;
        let scores = ((content + c2p)? + p2c)?;
        let scores = (scores * (1.0 / scale))?;
        let top = scores.max_keepdim(D::Minus1)?;
        let raised = scores.broadcast_sub(&top)?.exp()?;
        let chances = raised.broadcast_div(&raised.sum_keepdim(D::Minus1)?)?;
        let mixed = chances.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, self.hidden))?;
        let x1 = layer.attn_norm.forward(&(x + layer.attn_out.forward(&mixed)?)?)?;
        let fed = layer.down.forward(&layer.up.forward(&x1)?.gelu_erf()?)?;
        layer.out_norm.forward(&(x1 + fed)?)
    }

    /// Hidden states after the embeddings (index 0) and after each layer (1 to the last).
    pub fn trace(&self, ids: &[u32]) -> Result<Vec<Tensor>> {
        let n = ids.len();
        let (c2p_ix, p2c_ix) = self.indexes(n)?;
        let rows = Tensor::from_slice(ids, n, &Device::Cpu)?;
        let mut x = self.emb_norm.forward(&self.words.index_select(&rows, 0)?)?;
        let mut out = vec![x.clone()];
        for layer in &self.layers {
            x = self.attention(layer, &x, &c2p_ix, &p2c_ix)?;
            out.push(x.clone());
        }
        Ok(out)
    }

    /// Class logits: pooler on token 0 (dense, exact GELU), then the classifier.
    pub fn logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let last = self.trace(ids)?.pop().ok_or_else(|| candle_core::Error::Msg("empty".into()))?;
        let first = last.narrow(0, 0, 1)?;
        let pooled = self.pool.forward(&first)?.gelu_erf()?;
        self.classes.forward(&pooled)?.flatten_all()?.to_vec1::<f32>()
    }
}

fn path(raw: *const c_char) -> Option<std::path::PathBuf> {
    if raw.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(raw) }.to_str().ok().map(Into::into)
}

/// Returns null when the model cannot be loaded; the reason goes to stderr.
#[no_mangle]
pub extern "C" fn rb_deb_load(weights: *const c_char, config: *const c_char) -> *mut Deberta {
    let (Some(weights), Some(config)) = (path(weights), path(config)) else {
        return std::ptr::null_mut();
    };
    match Deberta::load(&weights, &config) {
        Ok(model) => Box::into_raw(Box::new(model)),
        Err(error) => {
            eprintln!("rebar_deberta: {}: {error}", weights.display());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rb_deb_free(model: *mut Deberta) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

/// `out` holds the class count floats. Returns 0 on success.
///
/// # Safety
/// `model` comes from `rb_deb_load`; `ids` holds n values; `out` holds classes floats.
#[no_mangle]
pub unsafe extern "C" fn rb_deb_logits(model: *const Deberta, ids: *const u32, n: usize,
    out: *mut f32) -> i32 {
    let model = &*model;
    let ids = std::slice::from_raw_parts(ids, n);
    match model.logits(ids) {
        Ok(values) => {
            std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
            0
        }
        Err(error) => {
            eprintln!("rebar_deberta: {error}");
            1
        }
    }
}

/// Hidden states after layer `layer` (0 = embeddings): n * hidden floats to `out`. Returns 0 on success.
///
/// # Safety
/// As `rb_deb_logits`; `out` holds n * hidden floats.
#[no_mangle]
pub unsafe extern "C" fn rb_deb_trace(model: *const Deberta, ids: *const u32, n: usize,
    layer: usize, out: *mut f32) -> i32 {
    let model = &*model;
    let ids = std::slice::from_raw_parts(ids, n);
    match model.trace(ids).and_then(|v| v[layer].flatten_all()?.to_vec1::<f32>()) {
        Ok(values) => {
            std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
            0
        }
        Err(error) => {
            eprintln!("rebar_deberta: {error}");
            1
        }
    }
}
