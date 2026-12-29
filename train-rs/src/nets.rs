//! Small nets over feature vectors: a linear scorer over a list of options, or one tanh hidden
//! layer for a binary or multi-class label. Data, start weights and the order rows are visited
//! in all come in one safetensors file.
//!
//! x (n, f) and y (n) [f32 = yes/no, u32 = class], weights 0.* and 2.*; or x (n, k, f) with
//! mask and y (n, k) [the right share of each option], weights w and b.
//! order (epochs, n) u32. xv, yv: held-out rows; the epoch that scores best on them is kept.
use candle_core::{DType, Device, Result, Tensor, Var, D};
use std::collections::HashMap;

fn log_softmax(x: &Tensor) -> Result<Tensor> {
    let top = x.max_keepdim(D::Minus1)?.detach();
    let shifted = x.broadcast_sub(&top)?;
    let sum = shifted.exp()?.sum_keepdim(D::Minus1)?.log()?;
    shifted.broadcast_sub(&sum)
}

struct Net<'a>(&'a HashMap<String, Var>);

impl Net<'_> {
    fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.0[&format!("{name}.weight")].t()?)?.broadcast_add(&self.0[&format!("{name}.bias")])
    }

    fn mlp(&self, x: &Tensor) -> Result<Tensor> {
        self.linear("2", &self.linear("0", x)?.tanh()?)
    }

    fn loss(&self, x: &Tensor, y: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if let Some(mask) = mask {
            let (n, k, f) = x.dims3()?;
            let w = self.0["w"].reshape((f, 1))?;
            let logits = x.reshape((n * k, f))?.matmul(&w)?.reshape((n, k))?.broadcast_add(&self.0["b"])?;
            let logits = (logits + ((mask - 1.0)? * 1e9)?)?;
            return (log_softmax(&logits)? * y)?.sum(D::Minus1)?.neg()?.mean_all();
        }
        let out = self.mlp(x)?;
        if y.dtype() == DType::U32 {
            let picked = log_softmax(&out)?.gather(&y.unsqueeze(1)?, 1)?;
            return picked.neg()?.mean_all();
        }
        let out = out.squeeze(1)?;
        let tail = (out.abs()?.neg()?.exp()? + 1.0)?.log()?;
        ((out.relu()? - (&out * y)?)? + tail)?.mean_all()
    }

    fn accuracy(&self, x: &Tensor, y: &Tensor) -> Result<f32> {
        let out = self.mlp(x)?;
        let right = if y.dtype() == DType::U32 {
            out.argmax(D::Minus1)?.eq(y)?
        } else {
            out.squeeze(1)?.ge(0.0)?.to_dtype(DType::F32)?.eq(y)?
        };
        right.to_dtype(DType::F32)?.mean_all()?.to_scalar::<f32>()
    }
}

pub fn train(input: &str, out: &str, lr: f64, batch: usize, decay: f64, device: &Device) -> Result<()> {
    let mut data = candle_core::safetensors::load(input, device)?;
    let mut take = |name: &str| data.remove(name);
    let missing = |name: &str| candle_core::Error::Msg(format!("{name} is missing from the data"));
    let x = take("x").ok_or_else(|| missing("x"))?;
    let y = take("y").ok_or_else(|| missing("y"))?;
    let order = take("order").ok_or_else(|| missing("order"))?;
    let mask = take("mask");
    let held = take("xv").zip(take("yv"));
    let mut vars = HashMap::new();
    for (name, value) in data {
        vars.insert(name, Var::from_tensor(&value)?);
    }
    let mut moments: HashMap<String, (Tensor, Tensor)> = HashMap::new();
    let (epochs, n) = order.dims2()?;
    let (mut best, mut kept) = (-1f32, HashMap::new());
    let mut step = 0i32;
    for epoch in 0..epochs {
        let row = order.get(epoch)?;
        for start in (0..n).step_by(batch) {
            let at = row.narrow(0, start, batch.min(n - start))?.contiguous()?;
            let pick = |t: &Tensor| t.index_select(&at, 0);
            let m = match &mask { Some(m) => Some(pick(m)?), None => None };
            let store = Net(&vars).loss(&pick(&x)?, &pick(&y)?, m.as_ref())?.backward()?;
            step += 1;
            for (name, var) in &vars {
                let g = store.get(var.as_tensor()).ok_or_else(|| missing(name))?;
                let (one, two) = match moments.remove(name) {
                    Some((a, b)) => (((a * 0.9)? + (g * 0.1)?)?, ((b * 0.999)? + (g.sqr()? * 0.001)?)?),
                    None => ((g * 0.1)?, (g.sqr()? * 0.001)?),
                };
                let top = (&one / (1.0 - 0.9f64.powi(step)))?;
                let low = ((&two / (1.0 - 0.999f64.powi(step)))?.sqrt()? + 1e-8)?;
                let next = ((var.as_tensor() * (1.0 - lr * decay))? - ((top / low)? * lr)?)?;
                var.set(&next.detach())?;
                moments.insert(name.clone(), (one.detach(), two.detach()));
            }
        }
        if let Some((xv, yv)) = &held {
            let score = Net(&vars).accuracy(xv, yv)?;
            if score > best {
                best = score;
                kept = vars.iter().map(|(k, v)| Ok((k.clone(), v.as_tensor().copy()?))).collect::<Result<_>>()?;
            }
        }
    }
    if held.is_none() {
        kept = vars.iter().map(|(k, v)| (k.clone(), v.as_tensor().clone())).collect();
    } else {
        kept.insert("val_accuracy".to_string(), Tensor::new(&[best], device)?);
    }
    candle_core::safetensors::save(&kept, out)
}
