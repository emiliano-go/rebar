//! The input head: one encoder, a match head for options and a span head for values. The last two
//! layers run again `loops - 1` times, each pass moving the state by a gated step.
use crate::bert;
use crate::params::Params;
use candle_core::{Device, Result, Tensor, D};
use serde::Deserialize;

const HEADS: usize = 12;
const LAYERS: usize = 12;

#[derive(Deserialize)]
pub struct Row {
    pub i: Vec<u32>,
    pub t: Vec<u32>,
    /// 1 where the token belongs to the second text (the request, for spans).
    #[serde(default)]
    pub s: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Part {
    /// `rows` in groups of `n`; the first of each group is right.
    Choice { rows: Vec<Row>, n: usize },
    /// Groups of different sizes; `gold[g]` is the right row inside group g.
    Groups { rows: Vec<Row>, sizes: Vec<usize>, gold: Vec<usize> },
    /// `gold[r]` is the (start, end) token of row r.
    Spans { rows: Vec<Row>, gold: Vec<(u32, u32)> },
    /// A specialist head over the pooled text: linear layer `head`, one class per row.
    Class {
        rows: Vec<Row>,
        head: String,
        gold: Vec<u32>,
        /// A weight per class; the loss is then the weighted mean, as torch computes it.
        #[serde(default)]
        classes: Vec<f32>,
        /// Read the first token through the pooler instead of the mean of the tokens.
        #[serde(default)]
        first: bool,
    },
    /// One yes/no logit per row from linear layer `head`; `gold[r]` is 0 or 1.
    Binary {
        rows: Vec<Row>,
        head: String,
        gold: Vec<f32>,
        #[serde(default)]
        first: bool,
    },
    /// A class per token from linear layer `head`; -1 is not scored.
    Tokens { rows: Vec<Row>, head: String, gold: Vec<Vec<i32>> },
}

struct Batch {
    ids: Tensor,
    types: Tensor,
    mask: Tensor,
    allowed: Vec<f32>,
    rows: usize,
    len: usize,
}

fn batch(rows: &[Row], device: &Device) -> Result<Batch> {
    let len = rows.iter().map(|r| r.i.len()).max().unwrap_or(0);
    let n = rows.len();
    let (mut ids, mut types, mut mask) = (vec![0u32; n * len], vec![0u32; n * len], vec![0f32; n * len]);
    let mut allowed = vec![-1e4f32; n * len];
    for (r, row) in rows.iter().enumerate() {
        for (c, (&id, &kind)) in row.i.iter().zip(&row.t).enumerate() {
            ids[r * len + c] = id;
            types[r * len + c] = kind;
            mask[r * len + c] = 1.0;
        }
        allowed[r * len] = 0.0;
        for (c, &side) in row.s.iter().enumerate() {
            if side == 1 {
                allowed[r * len + c] = 0.0;
            }
        }
    }
    Ok(Batch {
        ids: Tensor::from_vec(ids, (n, len), device)?,
        types: Tensor::from_vec(types, (n, len), device)?,
        mask: Tensor::from_vec(mask, (n, len), device)?,
        allowed,
        rows: n,
        len,
    })
}

/// The hidden state after each pass, the unlooped one first.
fn passes(p: &Params, b: &Batch, train: bool) -> Result<Vec<Tensor>> {
    let blocked = bert::blocked(&b.mask)?;
    let mut hidden = bert::embed(p, &b.ids, &b.types, train)?;
    for i in 0..LAYERS {
        hidden = bert::layer(p, i, HEADS, &hidden, &blocked, train)?;
    }
    let mut out = vec![hidden.clone()];
    let loops = p.0.get("step").map(|s| s.dims()[0] + 1).unwrap_or(1);
    for k in 0..loops - 1 {
        let mut state = hidden.clone();
        for i in LAYERS - 2..LAYERS {
            state = bert::layer(p, i, HEADS, &state, &blocked, train)?;
        }
        let mut delta = (&state - &hidden)?;
        if p.0.contains_key("down") {
            let (rows, len, width) = state.dims3()?;
            let flat = state.reshape((rows * len, width))?;
            let extra = flat.matmul(&p.get("down")?.get(k)?.contiguous()?)?.matmul(&p.get("up")?.get(k)?.contiguous()?)?;
            delta = (delta + extra.reshape((rows, len, width))?)?;
        }
        let gate = candle_nn::ops::sigmoid(&bert::linear(p, "gate", &hidden)?)?;
        hidden = (&hidden + (gate.broadcast_mul(&p.get("step")?.get(k)?)? * delta)?)?;
        out.push(hidden.clone());
    }
    Ok(out)
}

fn mean(hidden: &Tensor, b: &Batch) -> Result<Tensor> {
    let mask = b.mask.unsqueeze(2)?;
    hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&mask.sum(1)?)
}

/// What a row head reads: the mean of the tokens, or BERT's pooled first token.
fn pool(p: &Params, hidden: &Tensor, b: &Batch, first: bool) -> Result<Tensor> {
    if first {
        bert::linear(p, "encoder.pooler.dense", &hidden.narrow(1, 0, 1)?.squeeze(1)?)?.tanh()
    } else {
        mean(hidden, b)
    }
}

/// The logits of linear layer `head` for every row (`each_token`: for every token), no dropout.
pub fn predict(p: &Params, rows: &[Row], head: &str, first: bool, each_token: bool, device: &Device) -> Result<Tensor> {
    let mut out = Vec::new();
    let len = rows.iter().map(|r| r.i.len()).max().unwrap_or(0);
    for piece in rows.chunks(PIECE) {
        let b = batch(piece, device)?;
        let hidden = passes(p, &b, false)?.pop().ok_or_else(|| candle_core::Error::Msg("no pass".into()))?;
        let x = if each_token { hidden } else { pool(p, &hidden, &b, first)? };
        let mut y = bert::linear(p, head, &x)?.detach();
        if each_token && b.len < len {
            y = y.pad_with_zeros(1, 0, len - b.len)?;
        }
        out.push(y);
    }
    Tensor::cat(&out, 0)
}

fn pooled(p: &Params, hidden: &Tensor, b: &Batch) -> Result<Tensor> {
    bert::linear(p, "match", &mean(hidden, b)?)?.squeeze(1)
}

fn log_sum_exp(x: &Tensor) -> Result<Tensor> {
    let top = x.max_keepdim(D::Minus1)?.detach();
    let shifted = x.broadcast_sub(&top)?.exp()?.sum_keepdim(D::Minus1)?.log()?;
    (shifted + top)?.squeeze(D::Minus1)
}

/// Mean cross entropy of rows of logits (rows, options).
fn cross_entropy(logits: &Tensor, gold: &[u32]) -> Result<Tensor> {
    let at = Tensor::from_vec(gold.to_vec(), (gold.len(), 1), logits.device())?;
    let picked = logits.contiguous()?.gather(&at, 1)?.squeeze(1)?;
    (log_sum_exp(logits)? - picked)?.mean_all()
}

/// Candle keeps every intermediate for the backward pass, so a part is run in pieces. Each
/// piece's loss is a mean, so it counts by its share of the part: the gradient is the same.
const PIECE: usize = 24;

pub fn split(part: Part) -> Vec<(Part, f64)> {
    match part {
        Part::Choice { mut rows, n } => {
            let groups = rows.len() / n;
            let per = (PIECE / n).max(1);
            let mut out = Vec::new();
            while !rows.is_empty() {
                let piece: Vec<Row> = rows.drain(..(per * n).min(rows.len())).collect();
                let share = (piece.len() / n) as f64 / groups as f64;
                out.push((Part::Choice { rows: piece, n }, share));
            }
            out
        }
        Part::Groups { mut rows, sizes, gold } => {
            let count = sizes.len();
            let mut out = Vec::new();
            let mut at = 0;
            while at < count {
                let (mut end, mut taken) = (at, 0);
                while end < count && (end == at || taken + sizes[end] <= PIECE) {
                    taken += sizes[end];
                    end += 1;
                }
                let piece: Vec<Row> = rows.drain(..taken).collect();
                let part = Part::Groups { rows: piece, sizes: sizes[at..end].to_vec(), gold: gold[at..end].to_vec() };
                out.push((part, (end - at) as f64 / count as f64));
                at = end;
            }
            out
        }
        Part::Class { mut rows, head, mut gold, classes, first } => {
            // With class weights the whole part is a weighted mean, so pieces count by weight.
            let weigh = |g: &[u32]| g.iter().map(|&y| classes.get(y as usize).copied().unwrap_or(1.0) as f64).sum::<f64>();
            let total = weigh(&gold);
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = PIECE.min(rows.len());
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<u32> = gold.drain(..k).collect();
                let share = weigh(&wanted) / total;
                out.push((Part::Class { rows: piece, head: head.clone(), gold: wanted, classes: classes.clone(), first }, share));
            }
            out
        }
        Part::Binary { mut rows, head, mut gold, first } => {
            let total = rows.len();
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = PIECE.min(rows.len());
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<f32> = gold.drain(..k).collect();
                out.push((Part::Binary { rows: piece, head: head.clone(), gold: wanted, first }, k as f64 / total as f64));
            }
            out
        }
        Part::Tokens { mut rows, head, mut gold } => {
            let count = |g: &[Vec<i32>]| g.iter().flatten().filter(|&&y| y >= 0).count() as f64;
            let total = count(&gold);
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = PIECE.min(rows.len());
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<Vec<i32>> = gold.drain(..k).collect();
                let share = count(&wanted) / total;
                out.push((Part::Tokens { rows: piece, head: head.clone(), gold: wanted }, share));
            }
            out
        }
        Part::Spans { mut rows, mut gold } => {
            let total = rows.len();
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = PIECE.min(rows.len());
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<(u32, u32)> = gold.drain(..k).collect();
                out.push((Part::Spans { rows: piece, gold: wanted }, k as f64 / total as f64));
            }
            out
        }
    }
}

/// The loss of one part, summed over passes with `weights` (one per pass; 0 skips a pass).
pub fn loss(p: &Params, part: &Part, weights: &[f64], train: bool, device: &Device) -> Result<Tensor> {
    let rows = match part {
        Part::Choice { rows, .. }
        | Part::Groups { rows, .. }
        | Part::Spans { rows, .. }
        | Part::Class { rows, .. }
        | Part::Binary { rows, .. }
        | Part::Tokens { rows, .. } => rows,
    };
    let b = batch(rows, device)?;
    let states = passes(p, &b, train)?;
    let mut total: Option<Tensor> = None;
    for (hidden, &weight) in states.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        let one = match part {
            Part::Choice { n, .. } => {
                let scores = pooled(p, hidden, &b)?.reshape((b.rows / n, *n))?;
                cross_entropy(&scores, &vec![0; b.rows / n])?
            }
            Part::Groups { sizes, gold, .. } => {
                let scores = pooled(p, hidden, &b)?;
                let (mut at, mut sum) = (0, Tensor::new(0f32, device)?);
                for (&size, &right) in sizes.iter().zip(gold) {
                    let group = scores.narrow(0, at, size)?.unsqueeze(0)?;
                    sum = (sum + (log_sum_exp(&group)? - group.narrow(1, right, 1)?.squeeze(1)?)?.sum_all()?)?;
                    at += size;
                }
                (sum / sizes.len() as f64)?
            }
            Part::Class { head, gold, classes, first, .. } => {
                let logits = bert::linear(p, head, &pool(p, hidden, &b, *first)?)?;
                if classes.is_empty() {
                    cross_entropy(&logits, gold)?
                } else {
                    let at = Tensor::from_vec(gold.clone(), (gold.len(), 1), device)?;
                    let picked = logits.contiguous()?.gather(&at, 1)?.squeeze(1)?;
                    let weight: Vec<f32> = gold.iter().map(|&y| classes[y as usize]).collect();
                    let sum: f32 = weight.iter().sum();
                    let weight = Tensor::from_vec(weight, gold.len(), device)?;
                    (((log_sum_exp(&logits)? - picked)? * weight)?.sum_all()? / sum as f64)?
                }
            }
            Part::Binary { head, gold, first, .. } => {
                let x = bert::linear(p, head, &pool(p, hidden, &b, *first)?)?.squeeze(1)?;
                let y = Tensor::from_slice(gold, gold.len(), device)?;
                // max(x, 0) - x*y + log(1 + exp(-|x|))
                let tail = ((x.abs()?.neg()?.exp()? + 1.0)?.log())?;
                ((x.relu()? - (&x * y)?)? + tail)?.mean_all()?
            }
            Part::Tokens { head, gold, .. } => {
                let logits = bert::linear(p, head, hidden)?;
                let (rows, len, classes) = logits.dims3()?;
                let (mut at, mut seen) = (vec![0u32; rows * len], vec![0f32; rows * len]);
                for (r, row) in gold.iter().enumerate() {
                    for (c, &y) in row.iter().enumerate() {
                        if y >= 0 {
                            at[r * len + c] = y as u32;
                            seen[r * len + c] = 1.0;
                        }
                    }
                }
                let count: f32 = seen.iter().sum();
                let logits = logits.reshape((rows * len, classes))?;
                let at = Tensor::from_vec(at, (rows * len, 1), device)?;
                let picked = logits.gather(&at, 1)?.squeeze(1)?;
                let seen = Tensor::from_vec(seen, rows * len, device)?;
                (((log_sum_exp(&logits)? - picked)? * seen)?.sum_all()? / count.max(1.0) as f64)?
            }
            Part::Spans { gold, .. } => {
                let logits = bert::linear(p, "span", hidden)?;
                let allowed = Tensor::from_slice(&b.allowed, (b.rows, b.len), device)?;
                let mut sum = Tensor::new(0f32, device)?;
                for side in 0..2 {
                    let column = (logits.narrow(2, side, 1)?.squeeze(2)? + &allowed)?;
                    let want: Vec<u32> = gold.iter().map(|g| if side == 0 { g.0 } else { g.1 }).collect();
                    sum = (sum + cross_entropy(&column, &want)?)?;
                }
                (sum * 0.5)?
            }
        };
        let one = (one * weight)?;
        total = Some(match total { Some(t) => (t + one)?, None => one });
    }
    total.ok_or_else(|| candle_core::Error::Msg("every pass weight is zero".into()))
}
