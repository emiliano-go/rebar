//! Decoding: greedy and beam search over the TrOCR decoder with per-token
//! confidence. Confidence is the geometric mean of the chosen tokens'
//! probabilities, which is what the low-confidence line detector consumes.

use tract_onnx::prelude::TractResult;

use crate::model::HtrModel;

/// One recognized line before language correction.
#[derive(Debug, Clone)]
pub struct DecodedLine {
    pub text: String,
    pub token_ids: Vec<i64>,
    pub token_probs: Vec<f32>,
    /// Geometric mean of the token probabilities in [0, 1].
    pub confidence: f32,
    /// True when confidence is below the detector threshold.
    pub low_confidence: bool,
}

/// Below this geometric-mean probability a line is routed to fallback.
pub const LOW_CONFIDENCE: f32 = 0.55;

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let log_sum = sum.ln();
    logits.iter().map(|v| v - max - log_sum).collect()
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in xs.iter().enumerate() {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

fn finish(model: &HtrModel, ids: Vec<i64>, logps: Vec<f32>) -> DecodedLine {
    let mut token_ids = Vec::new();
    let mut token_probs = Vec::new();
    for (id, lp) in ids.into_iter().zip(logps) {
        if id == model.config.decoder_start_id || id == model.config.eos_id {
            continue;
        }
        token_ids.push(id);
        token_probs.push(lp.exp());
    }
    let text = model.tokenizer.decode(&token_ids);
    let confidence = if token_probs.is_empty() {
        0.0
    } else {
        let mean_log =
            token_probs.iter().map(|p| p.max(1e-8).ln()).sum::<f32>() / token_probs.len() as f32;
        mean_log.exp()
    };
    DecodedLine {
        text,
        token_ids,
        token_probs,
        confidence,
        low_confidence: confidence < LOW_CONFIDENCE,
    }
}

/// Greedy decoding from the decoder start token.
pub fn greedy_decode(
    model: &HtrModel,
    encoder_states: &[f32],
    patches: usize,
    max_new_tokens: usize,
) -> TractResult<DecodedLine> {
    let mut ids = vec![model.config.decoder_start_id];
    let mut logps = Vec::new();
    for _ in 0..max_new_tokens {
        let logits = model.decode_step(&ids, encoder_states, patches)?;
        let lp = log_softmax(&logits);
        let next = argmax(&lp) as i64;
        logps.push(lp[next as usize]);
        ids.push(next);
        if next == model.config.eos_id {
            break;
        }
    }
    Ok(finish(model, ids, logps))
}

/// Beam search with length-normalized scoring.
///
/// Each beam is a prefix plus its cumulative log probability. At every step
/// every beam is expanded by its `beam` best tokens, then the pool is pruned.
/// With `beam_width == 1` this is greedy.
pub fn beam_decode(
    model: &HtrModel,
    encoder_states: &[f32],
    patches: usize,
    max_new_tokens: usize,
    beam_width: usize,
    length_penalty: f32,
) -> TractResult<DecodedLine> {
    let beam_width = beam_width.max(1);
    if beam_width == 1 {
        return greedy_decode(model, encoder_states, patches, max_new_tokens);
    }
    struct Beam {
        ids: Vec<i64>,
        logps: Vec<f32>,
        score: f32,
        done: bool,
    }
    let mut beams = vec![Beam {
        ids: vec![model.config.decoder_start_id],
        logps: Vec::new(),
        score: 0.0,
        done: false,
    }];
    for _ in 0..max_new_tokens {
        let mut pool: Vec<Beam> = Vec::new();
        for beam in &beams {
            if beam.done {
                pool.push(Beam {
                    ids: beam.ids.clone(),
                    logps: beam.logps.clone(),
                    score: beam.score,
                    done: true,
                });
                continue;
            }
            let logits = model.decode_step(&beam.ids, encoder_states, patches)?;
            let lp = log_softmax(&logits);
            let mut order: Vec<usize> = (0..lp.len()).collect();
            order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            for &tok in order.iter().take(beam_width) {
                let mut ids = beam.ids.clone();
                ids.push(tok as i64);
                let mut logps = beam.logps.clone();
                logps.push(lp[tok]);
                let len = logps.len() as f32;
                let score = logps.iter().sum::<f32>() / len.powf(length_penalty);
                pool.push(Beam {
                    done: tok as i64 == model.config.eos_id,
                    ids,
                    logps,
                    score,
                });
            }
        }
        pool.sort_by(|a, b| b.score.total_cmp(&a.score));
        pool.truncate(beam_width);
        beams = pool;
        if beams.iter().all(|b| b.done) {
            break;
        }
    }
    beams.sort_by(|a, b| b.score.total_cmp(&a.score));
    let best = beams.remove(0);
    Ok(finish(model, best.ids, best.logps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_normalizes() {
        let lp = log_softmax(&[1.0, 2.0, 3.0]);
        let total: f32 = lp.iter().map(|v| v.exp()).sum();
        assert!((total - 1.0).abs() < 1e-5);
        assert!(lp[2] > lp[1] && lp[1] > lp[0]);
    }

    #[test]
    fn argmax_picks_the_largest() {
        assert_eq!(argmax(&[0.1, 0.9, 0.5]), 1);
    }
}
