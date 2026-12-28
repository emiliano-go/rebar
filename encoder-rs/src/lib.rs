//! BERT-family encoder (BERT, MiniLM, e5, RoBERTa) on the CPU, without torch.
//!
//! Weights are held in 16 bits, which halves their memory; sums and normalisation are 32-bit.
//! Only the encoder is here. Tokenizing and the small output layers stay with the caller.

pub mod deberta;
pub mod detect;
pub mod onnx;

use std::ffi::{c_char, CStr};
use std::path::Path;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Tensor, D};

/// REBAR_ENCODER_F32=1 keeps weights in 32 bits: twice the memory, to compare speed.
fn stored() -> DType {
    match std::env::var("REBAR_ENCODER_F32").as_deref() {
        Ok("1") => DType::F32,
        _ => DType::F16,
    }
}

struct Linear {
    w: Tensor, // [in, out], F16
    b: Tensor, // [out], F32
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.to_dtype(self.w.dtype())?
            .matmul(&self.w)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.b)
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
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    after_attention: Norm,
    up: Linear,
    down: Linear,
    after_feed: Norm,
}

/// The relaxed loop: the last two layers run again, each pass moving the state by a gated
/// step, with a small adapter of its own. Absent from most models.
struct Loop {
    gate: Linear,
    step: Tensor,         // [passes, hidden]
    down: Vec<Tensor>,    // [hidden, rank] per pass
    up: Vec<Tensor>,      // [rank, hidden] per pass
}

pub struct Encoder {
    again: Option<Loop>,
    words: Tensor,
    positions: Tensor,
    types: Tensor,
    norm: Norm,
    layers: Vec<Layer>,
    heads: usize,
    hidden: usize,
    /// RoBERTa counts positions from the padding id; BERT counts from zero.
    first_position: u32,
}

struct Weights<'a> {
    file: &'a MmapedSafetensors,
    prefix: String,
    eps: f64,
    store: DType,
}

impl Weights<'_> {
    fn load(&self, name: &str) -> Result<Tensor> {
        self.file.load(&format!("{}{name}", self.prefix), &Device::Cpu)
    }
    fn half(&self, name: &str) -> Result<Tensor> {
        self.load(name)?.to_dtype(DType::F16)
    }
    fn full(&self, name: &str) -> Result<Tensor> {
        self.load(name)?.to_dtype(DType::F32)
    }
    fn linear(&self, name: &str) -> Result<Linear> {
        let w = self.load(&format!("{name}.weight"))?.t()?.contiguous()?.to_dtype(self.store)?;
        Ok(Linear { w, b: self.full(&format!("{name}.bias"))? })
    }
    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            w: self.full(&format!("{name}.weight"))?,
            b: self.full(&format!("{name}.bias"))?,
            eps: self.eps,
        })
    }
}

impl Encoder {
    pub fn load(weights: &Path, config: &Path) -> Result<Self> {
        Self::load_as(weights, config, stored())
    }

    /// Weights are stored as `store` (F32, F16 or BF16); norms and biases are always F32.
    pub fn load_as(weights: &Path, config: &Path, store: DType) -> Result<Self> {
        let text = std::fs::read_to_string(config)?;
        let config: serde_json::Value =
            serde_json::from_str(&text).map_err(candle_core::Error::wrap)?;
        let number = |key: &str| {
            config[key]
                .as_u64()
                .ok_or_else(|| candle_core::Error::Msg(format!("config has no {key}")))
        };
        let file = unsafe { MmapedSafetensors::new(weights)? };
        let prefix = ["", "bert.", "roberta.", "encoder."]
            .into_iter()
            .find(|p| file.get(&format!("{p}embeddings.word_embeddings.weight")).is_ok())
            .ok_or_else(|| candle_core::Error::Msg("no word embeddings in the file".into()))?;
        let weights = Weights {
            file: &file,
            prefix: prefix.to_string(),
            eps: config["layer_norm_eps"].as_f64().unwrap_or(1e-12),
            store,
        };
        let mut layers = Vec::new();
        for i in 0..number("num_hidden_layers")? {
            let at = format!("encoder.layer.{i}");
            layers.push(Layer {
                q: weights.linear(&format!("{at}.attention.self.query"))?,
                k: weights.linear(&format!("{at}.attention.self.key"))?,
                v: weights.linear(&format!("{at}.attention.self.value"))?,
                o: weights.linear(&format!("{at}.attention.output.dense"))?,
                after_attention: weights.norm(&format!("{at}.attention.output.LayerNorm"))?,
                up: weights.linear(&format!("{at}.intermediate.dense"))?,
                down: weights.linear(&format!("{at}.output.dense"))?,
                after_feed: weights.norm(&format!("{at}.output.LayerNorm"))?,
            });
        }
        let roberta = config["model_type"].as_str() == Some("roberta");
        let again = if file.get("loop.step").is_ok() {
            let raw = |name: &str| file.load(name, &Device::Cpu)?.to_dtype(DType::F32);
            let step = raw("loop.step")?;
            let (mut down, mut up) = (Vec::new(), Vec::new());
            if file.get("loop.down").is_ok() {
                let (d, u) = (raw("loop.down")?, raw("loop.up")?);
                for k in 0..step.dim(0)? {
                    down.push(d.get(k)?.contiguous()?);
                    up.push(u.get(k)?.contiguous()?);
                }
            }
            let gate = Linear {
                w: raw("loop.gate.weight")?.t()?.contiguous()?.to_dtype(store)?,
                b: raw("loop.gate.bias")?,
            };
            Some(Loop { gate, step, down, up })
        } else {
            None
        };
        Ok(Self {
            again,
            words: weights.half("embeddings.word_embeddings.weight")?,
            positions: weights.half("embeddings.position_embeddings.weight")?,
            types: weights.half("embeddings.token_type_embeddings.weight")?,
            norm: weights.norm("embeddings.LayerNorm")?,
            layers,
            heads: number("num_attention_heads")? as usize,
            hidden: number("hidden_size")? as usize,
            first_position: if roberta { number("pad_token_id")? as u32 + 1 } else { 0 },
        })
    }

    fn block(&self, layer: &Layer, x: &Tensor, n: usize) -> Result<Tensor> {
        let width = self.hidden / self.heads;
        let scale = 1.0 / (width as f64).sqrt();
        let split = |t: Tensor| t.reshape((n, self.heads, width))?.transpose(0, 1)?.contiguous();
        let q = split(layer.q.forward(x)?)?;
        let k = split(layer.k.forward(x)?)?;
        let v = split(layer.v.forward(x)?)?;
        let scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
        let top = scores.max_keepdim(D::Minus1)?;
        let raised = scores.broadcast_sub(&top)?.exp()?;
        let chances = raised.broadcast_div(&raised.sum_keepdim(D::Minus1)?)?;
        let mixed = chances.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, self.hidden))?;
        let x1 = layer.after_attention.forward(&(x + layer.o.forward(&mixed)?)?)?;
        let fed = layer.down.forward(&layer.up.forward(&x1)?.gelu_erf()?)?;
        layer.after_feed.forward(&(x1 + fed)?)
    }

    fn repeat(&self, again: &Loop, mut hidden: Tensor, n: usize) -> Result<Tensor> {
        let last = &self.layers[self.layers.len().saturating_sub(2)..];
        for k in 0..again.step.dim(0)? {
            let mut state = hidden.clone();
            for layer in last {
                state = self.block(layer, &state, n)?;
            }
            let mut delta = (&state - &hidden)?;
            if let (Some(down), Some(up)) = (again.down.get(k), again.up.get(k)) {
                delta = (delta + state.matmul(down)?.matmul(up)?)?;
            }
            let gate = sigmoid(&again.gate.forward(&hidden)?)?;
            let moved = (gate.broadcast_mul(&again.step.get(k)?)? * delta)?;
            hidden = (hidden + moved)?;
        }
        Ok(hidden)
    }

    /// One unpadded sequence in, [tokens, hidden] out.
    /// `keep` names layer outputs, 1 to the last, joined along the features in that order.
    /// Empty means the last layer only.
    pub fn forward(&self, ids: &[u32], types: &[u32], keep: &[usize]) -> Result<Tensor> {
        let n = ids.len();
        let positions: Vec<u32> = (0..n as u32).map(|p| p + self.first_position).collect();
        let pick = |table: &Tensor, rows: &[u32]| {
            table.index_select(&Tensor::from_slice(rows, rows.len(), &Device::Cpu)?, 0)?
                .to_dtype(DType::F32)
        };
        let sum = ((pick(&self.words, ids)? + pick(&self.positions, &positions)?)?
            + pick(&self.types, types)?)?;
        let mut x = self.norm.forward(&sum)?;
        let mut kept: Vec<Option<Tensor>> = vec![None; keep.len()];
        for (number, layer) in self.layers.iter().enumerate() {
            x = self.block(layer, &x, n)?;
            for (slot, _) in keep.iter().enumerate().filter(|(_, k)| **k == number + 1) {
                kept[slot] = Some(x.clone());
            }
        }
        if keep.is_empty() {
            if let Some(again) = &self.again {
                x = self.repeat(again, x, n)?;
            }
            return Ok(x);
        }
        let kept: Option<Vec<Tensor>> = kept.into_iter().collect();
        let kept = kept.ok_or_else(|| candle_core::Error::Msg("no such layer".into()))?;
        Tensor::cat(&kept, 1)
    }
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    (x.neg()?.exp()? + 1.0)?.recip()
}

fn path(raw: *const c_char) -> Option<std::path::PathBuf> {
    if raw.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(raw) }.to_str().ok().map(Into::into)
}

/// Returns null when the model cannot be loaded; the reason goes to stderr.
#[no_mangle]
pub extern "C" fn rb_load(weights: *const c_char, config: *const c_char) -> *mut Encoder {
    let (Some(weights), Some(config)) = (path(weights), path(config)) else {
        return std::ptr::null_mut();
    };
    match Encoder::load(&weights, &config) {
        Ok(model) => Box::into_raw(Box::new(model)),
        Err(error) => {
            eprintln!("rebar_encoder: {}: {error}", weights.display());
            std::ptr::null_mut()
        }
    }
}

/// Like rb_load, with the storage type given: 0 = F32, 1 = F16, 2 = BF16. Null on any error.
#[no_mangle]
pub extern "C" fn rb_load_as(weights: *const c_char, config: *const c_char, kind: u32)
    -> *mut Encoder {
    let store = match kind {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::BF16,
        _ => {
            eprintln!("rebar_encoder: unknown storage type {kind}");
            return std::ptr::null_mut();
        }
    };
    let (Some(weights), Some(config)) = (path(weights), path(config)) else {
        return std::ptr::null_mut();
    };
    match Encoder::load_as(&weights, &config, store) {
        Ok(model) => Box::into_raw(Box::new(model)),
        Err(error) => {
            eprintln!("rebar_encoder: {}: {error}", weights.display());
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rb_hidden(model: *const Encoder) -> usize {
    unsafe { &*model }.hidden
}

/// `out` holds n * hidden * max(count, 1) floats. Returns 0 on success.
///
/// # Safety
/// `model` comes from `rb_load`; `ids` and `types` hold n values, `keep` holds count.
#[no_mangle]
pub unsafe extern "C" fn rb_forward(
    model: *const Encoder,
    ids: *const u32,
    types: *const u32,
    n: usize,
    keep: *const usize,
    count: usize,
    out: *mut f32,
) -> i32 {
    let model = &*model;
    let ids = std::slice::from_raw_parts(ids, n);
    let types = std::slice::from_raw_parts(types, n);
    let keep = std::slice::from_raw_parts(keep, count);
    match model.forward(ids, types, keep).and_then(|t| t.flatten_all()?.to_vec1::<f32>()) {
        Ok(values) => {
            std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
            0
        }
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}
