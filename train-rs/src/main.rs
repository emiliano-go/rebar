//! rebar-train input-grad  WEIGHTS PLAN BATCHES OUT   loss and gradients of the first step, no dropout
//! rebar-train input-train WEIGHTS PLAN BATCHES OUT   train and save
//! rebar-train predict     WEIGHTS ASK OUT            logits of one head, for the exam
//! rebar-train net-train   DATA OUT LR BATCH DECAY    a small net over features (see nets.rs)
mod bert;
mod input;
mod nets;
mod optim;
mod params;
mod words;

use candle_core::{Device, Result, Tensor};
use input::Part;
use params::Params;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

fn device() -> Result<Device> {
    if std::env::var_os("REBAR_TRAIN_CPU").is_some() {
        Ok(Device::Cpu)
    } else {
        Device::new_cuda(0)
    }
}

#[derive(Deserialize)]
pub struct Plan {
    /// Weight of each pass, unlooped first.
    pub weights: Vec<f64>,
    /// Every part's loss is divided by this.
    pub divide: f64,
    /// Largest global gradient norm; 0 means no limit.
    pub clip: f64,
    pub encoder_lr: f64,
    pub head_lr: f64,
    pub steps: usize,
    pub warm: f64,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if let [_, command, weights, ask, out] = args.as_slice() {
        if command == "predict" {
            return predict(weights, ask, out);
        }
    }
    if let [_, command, data, out, lr, batch, decay] = args.as_slice() {
        if command == "net-train" {
            let number = |x: &String| x.parse::<f64>().map_err(candle_core::Error::wrap);
            return nets::train(data, out, number(lr)?, number(batch)? as usize, number(decay)?, &device()?);
        }
    }
    let [_, command, weights, plan, batches, out] = args.as_slice() else {
        return Err(candle_core::Error::Msg("usage: rebar-train input-grad|input-train WEIGHTS PLAN BATCHES OUT".into()));
    };
    let device = device()?;
    let params = Params::load(Path::new(weights), &device)?;
    let plan: Plan = serde_json::from_str(&std::fs::read_to_string(plan)?).map_err(candle_core::Error::wrap)?;
    let train = match command.as_str() {
        "input-grad" => false,
        "input-train" => true,
        other => return Err(candle_core::Error::Msg(format!("unknown command {other}"))),
    };
    let lines = std::io::BufReader::new(std::fs::File::open(batches)?).lines();
    let mut optim = optim::AdamW::new(&params)?;
    let started = std::time::Instant::now();
    let mut done = 0;
    for line in lines {
        let parts: Vec<Part> = serde_json::from_str(&line?).map_err(candle_core::Error::wrap)?;
        let mut grads: HashMap<String, Tensor> = HashMap::new();
        let mut total = 0f64;
        for (k, (part, share)) in parts.into_iter().flat_map(|p| input::split(p, input::budget(&params))).enumerate() {
            let seed = (done as u64) << 24 | (k as u64) << 8;
            total += input::backprop(&params, &part, &plan.weights, share / plan.divide, train, seed, &mut grads, &device)?;
        }
        if !train {
            println!("loss {total:.6}");
            return candle_core::safetensors::save(&grads, out);
        }
        optim::clip(&mut grads, plan.clip)?;
        optim.step(&params, &grads, &plan, done)?;
        done += 1;
        if done % 250 == 0 || done == 20 {
            println!("== step {done} loss {total:.3} {}s", started.elapsed().as_secs());
        }
    }
    if done != plan.steps {
        return Err(candle_core::Error::Msg(format!("{done} batches for {} steps", plan.steps)));
    }
    params.save(Path::new(out))
}

#[derive(Deserialize)]
struct Ask {
    rows: Vec<input::Row>,
    head: String,
    #[serde(default)]
    first: bool,
    #[serde(default)]
    tokens: bool,
}

fn predict(weights: &str, ask: &str, out: &str) -> Result<()> {
    let device = device()?;
    let params = Params::load(Path::new(weights), &device)?;
    let ask: Ask = serde_json::from_str(&std::fs::read_to_string(ask)?).map_err(candle_core::Error::wrap)?;
    let logits = input::predict(&params, &ask.rows, &ask.head, ask.first, ask.tokens, &device)?;
    candle_core::safetensors::save(&HashMap::from([("logits".to_string(), logits)]), out)
}
