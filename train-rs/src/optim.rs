//! AdamW with two learning rates and the linear one-cycle schedule, as torch computes them
//! (the cycle also moves beta1 between 0.95 and 0.85).
use crate::params::Params;
use crate::Plan;
use candle_core::{Result, Tensor};
use std::collections::HashMap;

const BETA2: f64 = 0.999;
const EPS: f64 = 1e-8;
const DECAY: f64 = 0.01;

pub struct AdamW {
    /// first moment, second moment, product of the beta1s used so far, steps taken
    state: HashMap<String, (Tensor, Tensor, f64, i32)>,
}

/// (learning rate, beta1) at `step` of the cycle that peaks at `top`.
fn cycle(top: f64, step: usize, plan: &Plan) -> (f64, f64) {
    let (first, last) = (top / 25.0, top / 25.0 / 1e4);
    let peak = plan.warm * plan.steps as f64 - 1.0;
    let end = plan.steps as f64 - 1.0;
    let at = step as f64;
    let mix = |a: f64, b: f64, part: f64| a + (b - a) * part;
    if at <= peak {
        let part = at / peak;
        (mix(first, top, part), mix(0.95, 0.85, part))
    } else {
        let part = (at - peak) / (end - peak);
        (mix(top, last, part), mix(0.85, 0.95, part))
    }
}

pub fn clip(grads: &mut HashMap<String, Tensor>, most: f64) -> Result<()> {
    if most <= 0.0 {
        return Ok(());
    }
    let mut squares = 0f64;
    for g in grads.values() {
        squares += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
    }
    let scale = most / (squares.sqrt() + 1e-6);
    if scale < 1.0 {
        for g in grads.values_mut() {
            *g = (&*g * scale)?;
        }
    }
    Ok(())
}

impl AdamW {
    pub fn new(_: &Params) -> Result<Self> {
        Ok(Self { state: HashMap::new() })
    }

    /// Everything needed to go on: moments and steps taken, under names of their own.
    pub fn held(&self) -> Result<HashMap<String, Tensor>> {
        let mut out = HashMap::new();
        for (name, (m, v, _, t)) in &self.state {
            out.insert(format!("m:{name}"), m.clone());
            out.insert(format!("v:{name}"), v.clone());
            out.insert(format!("t:{name}"), Tensor::new(&[*t as i64], &candle_core::Device::Cpu)?);
        }
        Ok(out)
    }

    pub fn resume(saved: &HashMap<String, Tensor>) -> Result<Self> {
        let get = |k: String| saved.get(&k).cloned().ok_or_else(|| candle_core::Error::Msg(format!("the save has no {k}")));
        let mut state = HashMap::new();
        for name in saved.keys().filter_map(|k| k.strip_prefix("m:")) {
            let t = get(format!("t:{name}"))?.to_vec1::<i64>()?[0] as i32;
            state.insert(name.to_string(), (get(format!("m:{name}"))?, get(format!("v:{name}"))?, 1.0, t));
        }
        Ok(Self { state })
    }

    /// A parameter without a gradient is left alone, weight decay included.
    pub fn step(&mut self, params: &Params, grads: &HashMap<String, Tensor>, plan: &Plan, step: usize) -> Result<()> {
        for (name, grad) in grads {
            let top = if name.starts_with("encoder.") { plan.encoder_lr } else { plan.head_lr };
            let (lr, beta1) = cycle(top, step, plan);
            let var = &params.0[name];
            let (m, v, _, t) = match self.state.remove(name) {
                Some(s) => s,
                None => (grad.zeros_like()?, grad.zeros_like()?, 1.0, 0),
            };
            let t = t + 1;
            let m = ((m * beta1)? + (grad * (1.0 - beta1))?)?;
            let v = ((v * BETA2)? + (grad.sqr()? * (1.0 - BETA2))?)?;
            let m_hat = (&m / (1.0 - beta1.powi(t)))?;
            let v_hat = (&v / (1.0 - BETA2.powi(t)))?;
            let kept = (var.as_tensor() * (1.0 - lr * DECAY))?;
            let new = (kept - ((m_hat / (v_hat.sqrt()? + EPS)?)? * lr)?)?;
            var.set(&new)?;
            self.state.insert(name.clone(), (m.detach(), v.detach(), 1.0, t));
        }
        Ok(())
    }
}
