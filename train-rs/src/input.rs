//! The input head: one encoder, a match head for options and a span head for values. The last two
//! layers run again `loops - 1` times, each pass moving the state by a gated step.
use crate::words;
use crate::bert;
use crate::params::Params;
use candle_core::{backprop::GradStore, Device, Result, Tensor, Var, D};
use std::collections::HashMap;
use serde::Deserialize;

const HEADS: usize = 12;

/// How many layers the encoder in `p` has (e5-small: 12, the MiniLM cross-encoder: 6).
fn depth(p: &Params) -> usize {
    (0..).take_while(|i| p.0.contains_key(&format!("encoder.encoder.layer.{i}.attention.self.query.weight"))).count()
}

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
        /// How much a positive row counts (torch's pos_weight); 0 or absent means 1.
        #[serde(default)]
        positive: f64,
    },
    /// Groups of candidate rows with one logit each and any number of right ones. Summed over
    /// groups: the softmax loss of the right set (`softmax`), plus `bce` times the mean yes/no
    /// loss over the group's candidates (0 leaves it out).
    Sets { rows: Vec<Row>, head: String, sizes: Vec<usize>, right: Vec<Vec<usize>>, softmax: bool, bce: f64 },
    /// The reasoner's word head (words.rs) on the encoder outputs `layers`, joined in that
    /// order. `at[r]` holds each word's first token; `tags`/`types` are -1 where not scored.
    Words {
        rows: Vec<Row>,
        head: String,
        at: Vec<Vec<u32>>,
        tags: Vec<Vec<i32>>,
        #[serde(default)]
        types: Vec<Vec<i32>>,
        layers: Vec<usize>,
        /// Scored words and typed words of the whole batch; set when it is split.
        #[serde(default)]
        tag_total: f64,
        #[serde(default)]
        type_total: f64,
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
    let layers = depth(p);
    for i in 0..layers {
        hidden = bert::layer(p, i, HEADS, &hidden, &blocked, train)?;
    }
    let mut out = vec![hidden.clone()];
    let loops = p.0.get("step").map(|s| s.dims()[0] + 1).unwrap_or(1);
    for k in 0..loops - 1 {
        let mut state = hidden.clone();
        for i in layers - 2..layers {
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

/// Mean binary cross entropy with logits: max(x, 0) - x*y + log(1 + exp(-|x|)).
fn yes_no(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let tail = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    ((x.relu()? - (x * y)?)? + tail)?.mean_all()
}

/// `yes_no` with the positive rows counting `positive` times:
/// (1-y)*x + (1 + (positive-1)*y) * (log(1 + exp(-|x|)) + max(-x, 0)).
fn weighted_yes_no(x: &Tensor, y: &Tensor, positive: f64) -> Result<Tensor> {
    let soft = ((x.abs()?.neg()?.exp()? + 1.0)?.log()? + x.neg()?.relu()?)?;
    let weight = ((y * (positive - 1.0))? + 1.0)?;
    ((y.affine(-1.0, 1.0)? * x)? + (weight * soft)?)?.mean_all()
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
    let mut rest = rows;
    while !rest.is_empty() {
        let (piece, after) = rest.split_at(leading(rest, TOKENS));
        rest = after;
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
/// Rows per piece: `REBAR_TRAIN_ROWS` lowers it when the card is shared. The gradient is the same.
fn piece() -> usize {
    match std::env::var("REBAR_TRAIN_ROWS") {
        Ok(v) => v.parse().expect("REBAR_TRAIN_ROWS is a number"),
        Err(_) => PIECE,
    }
}
/// Tokens (rows times the longest of them) one piece may hold on an 8 GB card.
const TOKENS: usize = 4608;

/// Token budget of a piece. A looped head cannot be checkpointed (every pass needs every
/// layer's values), so its pieces are much smaller.
pub fn budget(p: &Params) -> usize {
    if p.0.contains_key("step") { layer_tokens() } else { TOKENS }
}
/// Tokens one layer is rebuilt for at a time: this sets the trainer's GPU memory.
const LAYER_TOKENS: usize = 768;
/// `REBAR_TRAIN_TOKENS` lowers it when the card is shared. The gradient is the same.
fn layer_tokens() -> usize {
    match std::env::var("REBAR_TRAIN_TOKENS") {
        Ok(v) => v.parse().expect("REBAR_TRAIN_TOKENS is a number"),
        Err(_) => LAYER_TOKENS,
    }
}

/// How many of the leading rows make one piece: at least one.
fn leading(rows: &[Row], budget: usize) -> usize {
    let (mut k, mut len) = (0, 0);
    while k < rows.len().min(piece()) {
        len = len.max(rows[k].i.len());
        if k > 0 && (k + 1) * len > budget {
            break;
        }
        k += 1;
    }
    k
}

pub fn split(part: Part, budget: usize) -> Vec<(Part, f64)> {
    match part {
        Part::Choice { mut rows, n } => {
            let groups = rows.len() / n;
            let per = (piece() / n).max(1);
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
                while end < count && (end == at || taken + sizes[end] <= piece()) {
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
                let k = leading(&rows, budget);
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<u32> = gold.drain(..k).collect();
                let share = weigh(&wanted) / total;
                out.push((Part::Class { rows: piece, head: head.clone(), gold: wanted, classes: classes.clone(), first }, share));
            }
            out
        }
        Part::Words { mut rows, head, mut at, mut tags, mut types, layers, .. } => {
            // means over all words of the batch: each piece sums its words over these totals
            let count = |g: &[Vec<i32>]| g.iter().flatten().filter(|&&x| x >= 0).count() as f64;
            let (tag_total, type_total) = (count(&tags), count(&types));
            types.resize(rows.len(), Vec::new());
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = leading(&rows, budget);
                let part = Part::Words {
                    rows: rows.drain(..k).collect(),
                    head: head.clone(),
                    at: at.drain(..k).collect(),
                    tags: tags.drain(..k).collect(),
                    types: types.drain(..k).collect(),
                    layers: layers.clone(),
                    tag_total,
                    type_total,
                };
                out.push((part, 1.0));
            }
            out
        }
        Part::Binary { mut rows, head, mut gold, first, positive } => {
            let total = rows.len();
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = leading(&rows, budget);
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<f32> = gold.drain(..k).collect();
                out.push((Part::Binary { rows: piece, head: head.clone(), gold: wanted, first, positive }, k as f64 / total as f64));
            }
            out
        }
        Part::Sets { mut rows, head, sizes, right, softmax, bce } => {
            // a sum over groups, so every piece counts in full
            let mut out = Vec::new();
            let mut at = 0;
            while at < sizes.len() {
                // whole groups; the piece is padded to its longest row
                let (mut end, mut taken, mut len) = (at, 0, 0);
                while end < sizes.len() {
                    let group = rows[taken..taken + sizes[end]].iter().map(|r| r.i.len()).max().unwrap_or(0);
                    let size = taken + sizes[end];
                    if end > at && (size > piece() || size * len.max(group) > budget) {
                        break;
                    }
                    len = len.max(group);
                    taken = size;
                    end += 1;
                }
                let part = Part::Sets {
                    rows: rows.drain(..taken).collect(),
                    head: head.clone(),
                    sizes: sizes[at..end].to_vec(),
                    right: right[at..end].to_vec(),
                    softmax,
                    bce,
                };
                out.push((part, 1.0));
                at = end;
            }
            out
        }
        Part::Tokens { mut rows, head, mut gold } => {
            let count = |g: &[Vec<i32>]| g.iter().flatten().filter(|&&y| y >= 0).count() as f64;
            let total = count(&gold);
            let mut out = Vec::new();
            while !rows.is_empty() {
                let k = leading(&rows, budget);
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
                let k = leading(&rows, budget);
                let piece: Vec<Row> = rows.drain(..k).collect();
                let wanted: Vec<(u32, u32)> = gold.drain(..k).collect();
                out.push((Part::Spans { rows: piece, gold: wanted }, k as f64 / total as f64));
            }
            out
        }
    }
}

/// What one part loses on the hidden states of one pass.
fn head_loss(p: &Params, part: &Part, hidden: &Tensor, b: &Batch, train: bool, device: &Device) -> Result<Tensor> {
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
            Part::Binary { head, gold, first, positive, .. } => {
                let x = bert::linear(p, head, &pool(p, hidden, &b, *first)?)?.squeeze(1)?;
                let y = Tensor::from_slice(gold, gold.len(), device)?;
                weighted_yes_no(&x, &y, if *positive > 0.0 { *positive } else { 1.0 })?
            }
            Part::Sets { head, sizes, right, softmax, bce, .. } => {
                let scores = bert::linear(p, head, &mean(hidden, &b)?)?.squeeze(1)?;
                let (mut at, mut sum) = (0, Tensor::new(0f32, device)?);
                for (&size, good) in sizes.iter().zip(right) {
                    let x = scores.narrow(0, at, size)?;
                    at += size;
                    if *softmax {
                        let picks = Tensor::from_vec(good.iter().map(|&g| g as u32).collect::<Vec<_>>(), good.len(), device)?;
                        let all = log_sum_exp(&x.unsqueeze(0)?)?.sum_all()?;
                        let chosen = log_sum_exp(&x.index_select(&picks, 0)?.unsqueeze(0)?)?.sum_all()?;
                        sum = (sum + (all - chosen)?)?;
                    }
                    if *bce > 0.0 {
                        let mut truth = vec![0f32; size];
                        for &g in good {
                            truth[g] = 1.0;
                        }
                        let y = Tensor::from_vec(truth, size, device)?;
                        sum = (sum + (yes_no(&x, &y)? * *bce)?)?;
                    }
                }
                sum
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
            Part::Words { head, at, tags, types, tag_total, type_total, .. } => {
                words::loss(p, head, hidden, at, tags, types, *tag_total, *type_total, train, device)?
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
    Ok(one)
}

fn rows_of(part: &Part) -> &[Row] {
    match part {
        Part::Choice { rows, .. }
        | Part::Groups { rows, .. }
        | Part::Spans { rows, .. }
        | Part::Class { rows, .. }
        | Part::Binary { rows, .. }
        | Part::Tokens { rows, .. }
        | Part::Sets { rows, .. }
        | Part::Words { rows, .. } => rows,
    }
}

fn collect(store: &GradStore, p: &Params, grads: &mut HashMap<String, Tensor>) -> Result<()> {
    for (name, var) in &p.0 {
        if let Some(g) = store.get(var.as_tensor()) {
            let sum = match grads.remove(name) { Some(old) => (old + g)?, None => g.clone() };
            grads.insert(name.clone(), sum);
        }
    }
    Ok(())
}

/// Adds the gradient of `scale` times the part's loss to `grads` and returns that loss. A looped
/// head keeps every layer; a plain encoder is checkpointed: run forward keeping only the states
/// between layers, then rebuild one layer at a time on the way back.
#[allow(clippy::too_many_arguments)]
pub fn backprop(p: &Params, part: &Part, weights: &[f64], scale: f64, train: bool, seed: u64,
                grads: &mut HashMap<String, Tensor>, device: &Device) -> Result<f64> {
    if train && !matches!(device, Device::Cpu) {
        device.set_seed(seed | 1 << 62)?;       // every draw follows from the step, so a run that was cut off goes on the same
    }
    let b = batch(rows_of(part), device)?;
    if p.0.contains_key("step") {
        let mut total: Option<Tensor> = None;
        for (hidden, &weight) in passes(p, &b, train)?.iter().zip(weights) {
            if weight == 0.0 {
                continue;
            }
            let one = (head_loss(p, part, hidden, &b, train, device)? * weight)?;
            total = Some(match total { Some(t) => (t + one)?, None => one });
        }
        let loss = (total.ok_or_else(|| candle_core::Error::Msg("every pass weight is zero".into()))? * scale)?;
        collect(&loss.backward()?, p, grads)?;
        return Ok(loss.to_scalar::<f32>()? as f64);
    }
    let blocked = bert::blocked(&b.mask)?;
    let embedded = bert::embed(p, &b.ids, &b.types, train)?;
    // Attention never crosses rows, so a layer runs a few rows at a time whatever the part's size.
    let step = (layer_tokens() / b.len.max(1)).max(1);
    let pieces: Vec<(usize, usize)> = (0..b.rows).step_by(step).map(|at| (at, step.min(b.rows - at))).collect();
    let seeded = |layer: usize, piece: usize| seed + (layer * 1000 + piece) as u64;
    let mut states = vec![embedded.detach()];
    let layers = depth(p);
    for i in 0..layers {
        let mut next = Vec::with_capacity(pieces.len());
        for (k, &(at, n)) in pieces.iter().enumerate() {
            if train && !matches!(device, Device::Cpu) {
                device.set_seed(seeded(i, k))?; // the way back must drop the same values
            }
            let x = states[i].narrow(0, at, n)?.contiguous()?;
            next.push(bert::layer(p, i, HEADS, &x, &blocked.narrow(0, at, n)?, train)?.detach());
        }
        states.push(Tensor::cat(&next, 0)?);
    }
    // the head reads the last layer's output, or the layer outputs it names, joined
    let read: Vec<usize> = match part {
        Part::Words { layers, .. } => layers.clone(),
        _ => vec![layers],
    };
    let tops = read.iter().map(|&n| Var::from_tensor(&states[n])).collect::<Result<Vec<_>>>()?;
    let joined = Tensor::cat(&tops.iter().map(|t| t.as_tensor().clone()).collect::<Vec<_>>(), 2)?;
    let loss = (head_loss(p, part, &joined, &b, train, device)? * (weights[0] * scale))?;
    let value = loss.to_scalar::<f32>()? as f64;
    let store = loss.backward()?;
    collect(&store, p, grads)?;
    let at_top = |n: usize| -> Result<Option<Tensor>> {
        match read.iter().position(|&x| x == n) {
            Some(k) => store.get(tops[k].as_tensor()).cloned().map(Some)
                .ok_or_else(|| candle_core::Error::Msg("no gradient at a read layer".into())),
            None => Ok(None),
        }
    };
    let mut back = match at_top(layers)? {
        Some(g) => g,
        None => states[layers].zeros_like()?,
    };
    for i in (0..layers).rev() {
        let mut below = Vec::with_capacity(pieces.len());
        for (k, &(at, n)) in pieces.iter().enumerate() {
            let input = Var::from_tensor(&states[i].narrow(0, at, n)?.contiguous()?)?;
            if train && !matches!(device, Device::Cpu) {
                device.set_seed(seeded(i, k))?;
            }
            let out = bert::layer(p, i, HEADS, input.as_tensor(), &blocked.narrow(0, at, n)?, train)?;
            let store = (out * back.narrow(0, at, n)?.contiguous()?)?.sum_all()?.backward()?;
            collect(&store, p, grads)?;
            below.push(store.get(input.as_tensor()).ok_or_else(|| candle_core::Error::Msg("no gradient into a layer".into()))?.clone());
        }
        back = Tensor::cat(&below, 0)?;
        if let Some(extra) = at_top(i)? {
            back = (back + extra)?;
        }
    }
    collect(&(embedded * back)?.sum_all()?.backward()?, p, grads)?;
    Ok(value)
}
