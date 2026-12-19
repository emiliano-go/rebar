//! Extracted from model.rs: kernel implementation.

/// Greedy pick from one logits row, with an optional 0/1 mask.
///
/// Ties keep the first maximum, matching Python's `max`/`argmax` (`>` rather
/// than `>=`). The probability is the log-softmax of the row over the allowed
/// entries, computed in f64 and written so `+inf` never turns into `NaN`:
/// one infinite maximum gets probability 1 (log 0), several share the
/// infinite mass and are also reported as 0, and an all `-inf` row reports
/// `-inf`.
pub fn pick_token(logits: &[f32], mask: Option<&[u8]>) -> (usize, f32) {
    let allowed = |i: usize| mask.map_or(true, |m| m.get(i).copied().unwrap_or(0) != 0);
    let mut best = usize::MAX;
    let mut bv = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        if allowed(i) && (best == usize::MAX || logits[i] > bv) {
            best = i;
            bv = logits[i];
        }
    }
    if best == usize::MAX {
        return (0, f32::NEG_INFINITY);
    }
    let mut m = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        if allowed(i) && logits[i] > m {
            m = logits[i];
        }
    }
    let lp = if m == f32::INFINITY {
        if bv == f32::INFINITY {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    } else if m == f32::NEG_INFINITY {
        f32::NEG_INFINITY
    } else {
        let mut sum = 0f64;
        for i in 0..logits.len() {
            if allowed(i) {
                sum += ((logits[i] - m) as f64).exp();
            }
        }
        (-sum.ln()) as f32
    };
    (best, lp)
}
