//! The reasoner's word head: LayerNorm, linear, GELU, a residual two-way GRU over the words,
//! then a tag per word and, for the extractor, a value type per word. Mirrors
//! model/reader_heads.py. Words are read at their first token.
use candle_core::{Device, Result, Tensor, D};

use crate::bert;
use crate::params::Params;

fn gru(p: &Params, head: &str, suffix: &str, x: &Tensor, mask: &Tensor, back: bool) -> Result<Tensor> {
    let weight = |name: &str| p.get(&format!("{head}.gru.{name}_l0{suffix}"));
    let (rows, len, width) = x.dims3()?;
    let fed = x.reshape((rows * len, width))?.matmul(&weight("weight_ih")?.t()?.contiguous()?)?
        .broadcast_add(&weight("bias_ih")?)?;
    let gates = fed.dim(1)?;
    let fed = fed.reshape((rows, len, gates))?;
    let size = gates / 3;
    let (past_weight, past_bias) = (weight("weight_hh")?.t()?.contiguous()?, weight("bias_hh")?);
    let mut state = Tensor::zeros((rows, size), candle_core::DType::F32, x.device())?;
    let mut out = vec![None; len];
    for step in 0..len {
        let t = if back { len - 1 - step } else { step };
        let now = fed.narrow(1, t, 1)?.squeeze(1)?;
        let past = state.matmul(&past_weight)?.broadcast_add(&past_bias)?;
        let part = |of: &Tensor, k: usize| of.narrow(1, k * size, size);
        let reset = candle_nn::ops::sigmoid(&(part(&now, 0)? + part(&past, 0)?)?)?;
        let keep = candle_nn::ops::sigmoid(&(part(&now, 1)? + part(&past, 1)?)?)?;
        let new = (part(&now, 2)? + (reset * part(&past, 2)?)?)?.tanh()?;
        let next = (((1.0 - &keep)? * new)? + (keep * &state)?)?;
        // padding leaves the state alone, so the backward direction starts at the last word
        let seen = mask.narrow(1, t, 1)?;
        state = (next.broadcast_mul(&seen)? + state.broadcast_mul(&(1.0 - &seen)?)?)?;
        out[t] = Some(state.clone());
    }
    Tensor::stack(&out.into_iter().flatten().collect::<Vec<_>>(), 1)
}

/// Sum of the cross entropy over the words whose gold is not -1.
fn summed(logits: &Tensor, gold: &[Vec<i32>], len: usize, device: &Device) -> Result<Tensor> {
    let (rows, _, classes) = logits.dims3()?;
    let (mut at, mut seen) = (vec![0u32; rows * len], vec![0f32; rows * len]);
    for (r, words) in gold.iter().enumerate() {
        for (w, &g) in words.iter().enumerate().take(len) {
            if g >= 0 {
                at[r * len + w] = g as u32;
                seen[r * len + w] = 1.0;
            }
        }
    }
    let flat = logits.reshape((rows * len, classes))?;
    let top = flat.max_keepdim(D::Minus1)?.detach();
    let all = (flat.broadcast_sub(&top)?.exp()?.sum_keepdim(D::Minus1)?.log()? + top)?.squeeze(1)?;
    let picked = flat.gather(&Tensor::from_vec(at, (rows * len, 1), device)?, 1)?.squeeze(1)?;
    ((all - picked)? * Tensor::from_vec(seen, rows * len, device)?)?.sum_all()
}

/// Loss of one piece: its share of the mean over all scored words of the whole batch.
/// `hidden` is (rows, tokens, the chosen layers joined).
#[allow(clippy::too_many_arguments)]
pub fn loss(p: &Params, head: &str, hidden: &Tensor, at: &[Vec<u32>], tags: &[Vec<i32>], types: &[Vec<i32>],
            tag_total: f64, type_total: f64, train: bool, device: &Device) -> Result<Tensor> {
    let (rows, tokens, width) = hidden.dims3()?;
    let len = at.iter().map(|w| w.len()).max().unwrap_or(0).max(1);
    let (mut index, mut mask) = (vec![0u32; rows * len], vec![0f32; rows * len]);
    for (r, words) in at.iter().enumerate() {
        for (w, &token) in words.iter().enumerate() {
            index[r * len + w] = (r * tokens) as u32 + token;
            mask[r * len + w] = 1.0;
        }
    }
    let index = Tensor::from_vec(index, rows * len, device)?;
    let mask = Tensor::from_vec(mask, (rows, len), device)?;
    let x = hidden.contiguous()?.reshape((rows * tokens, width))?.index_select(&index, 0)?
        .reshape((rows, len, width))?.broadcast_mul(&mask.unsqueeze(2)?)?;
    // torch's LayerNorm
    let mean = x.mean_keepdim(D::Minus1)?;
    let centred = x.broadcast_sub(&mean)?;
    let spread = (centred.sqr()?.mean_keepdim(D::Minus1)? + 1e-5)?.sqrt()?;
    let z = centred.broadcast_div(&spread)?.broadcast_mul(&p.get(&format!("{head}.body.0.weight"))?)?
        .broadcast_add(&p.get(&format!("{head}.body.0.bias"))?)?;
    let z = bert::linear(p, &format!("{head}.body.2"), &bert::drop(z, train)?)?;
    let z = bert::drop(z.gelu_erf()?, train)?;
    let both = Tensor::cat(&[gru(p, head, "", &z, &mask, false)?, gru(p, head, "_reverse", &z, &mask, true)?], 2)?;
    let z = (z + both)?;
    let mut total = (summed(&bert::linear(p, &format!("{head}.tag"), &z)?, tags, len, device)? / tag_total)?;
    if type_total > 0.0 {
        let typed = summed(&bert::linear(p, &format!("{head}.typ"), &z)?, types, len, device)?;
        total = (total + (typed / type_total)?)?;
    }
    Ok(total)
}
