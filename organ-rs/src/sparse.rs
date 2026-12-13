//! Sparse-attention selection logic (Opportunity 1, CPU reference):
//! recent region + anchors always visible, top-k historical blocks by
//! query/key score, masked softmax attention over the selected set.
//! This is the algorithmic principle, not SM100 kernels; 32K training
//! remains a separate model experiment (master window is extrapolated).

/// KV bytes for `positions` x layers x 2 (K and V) x d_model x bytes/elem.
pub fn kv_bytes(positions: u64, layers: u64, d_model: u64, bytes_per_elem: u64) -> u64 {
    positions * layers * 2 * d_model * bytes_per_elem
}

/// Score blocks by dot(query, key); always include `recent` (indices) and
/// `anchors`; fill remaining budget with top-k historical by score.
/// Returns sorted selected indices.
pub fn select_blocks(query: &[f32], block_keys: &[Vec<f32>], recent: &[usize],
                     anchors: &[usize], k: usize) -> Vec<usize> {
    let mut selected: Vec<usize> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &i in anchors.iter().chain(recent.iter()) {
        if i < block_keys.len() && seen.insert(i) { selected.push(i); }
    }
    if selected.len() >= k && k > 0 {
        selected.sort_unstable();
        selected.truncate(k);
        return selected;
    }
    let mut scored: Vec<(usize, f32)> = block_keys.iter().enumerate()
        .filter(|(i, _)| !seen.contains(i))
        .map(|(i, key)| {
            let mut s = 0f32;
            for j in 0..query.len().min(key.len()) { s += query[j] * key[j]; }
            (i, s)
        }).collect();
    let take = k.saturating_sub(selected.len());
    if scored.len() > take.saturating_mul(4).max(64) && take > 0 {
        let nth = scored.len() - take;
        scored.select_nth_unstable_by(nth, |a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        for (i, _) in scored.into_iter().skip(nth) { selected.push(i); }
    } else {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for (i, _) in scored.into_iter().take(take) { selected.push(i); }
    }
    selected.sort_unstable();
    selected
}

/// Softmax attention restricted to `selected` block indices.
/// Equals dense attention with all other positions masked to -inf.
pub fn masked_attention(query: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>],
                        selected: &[usize]) -> Vec<f32> {
    let d = values.first().map(|v| v.len()).unwrap_or(0);
    let mut out = vec![0f32; d];
    if selected.is_empty() || d == 0 { return out; }
    let scale = 1.0 / (query.len() as f32).sqrt();
    let mut logits: Vec<f32> = Vec::with_capacity(selected.len());
    for &i in selected {
        let key = &keys[i];
        let mut s = 0f32;
        for j in 0..query.len().min(key.len()) { s += query[j] * key[j]; }
        logits.push(s * scale);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for l in logits.iter_mut() { *l = (*l - max).exp(); sum += *l; }
    if sum <= 0.0 { return out; }
    for (n, &i) in selected.iter().enumerate() {
        let w = logits[n] / sum;
        for j in 0..d { out[j] += w * values[i][j]; }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dense_masked_ref(query: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>],
                        keep: &[bool]) -> Vec<f32> {
        // independent dense computation with -inf masking
        let d = values[0].len();
        let scale = 1.0 / (query.len() as f32).sqrt();
        let mut logits = Vec::new();
        for i in 0..keys.len() {
            if !keep[i] { logits.push(f32::NEG_INFINITY); continue; }
            let s: f32 = query.iter().zip(&keys[i]).map(|(a, b)| a * b).sum();
            logits.push(s * scale);
        }
        let m = logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| if l.is_finite() { (l - m).exp() } else { 0.0 }).collect();
        let sum: f32 = exps.iter().sum();
        let mut out = vec![0f32; d];
        for i in 0..keys.len() {
            if exps[i] > 0.0 { for j in 0..d { out[j] += exps[i] / sum * values[i][j]; } }
        }
        out
    }
    #[test]
    fn masked_equals_dense_restricted() {
        let keys = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0], vec![2.0, 0.0], vec![0.0, 2.0]];
        let values = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![3.0, 3.0], vec![4.0, 0.0], vec![0.0, 5.0]];
        let q = vec![1.0, 0.5];
        let sel = select_blocks(&q, &keys, &[4], &[0], 3);
        assert!(sel.contains(&0) && sel.contains(&4), "{sel:?}");
        assert_eq!(sel.len(), 3);
        let got = masked_attention(&q, &keys, &values, &sel);
        let mut keep = vec![false; 5];
        for &i in &sel { keep[i] = true; }
        let want = dense_masked_ref(&q, &keys, &values, &keep);
        for j in 0..2 { assert!((got[j] - want[j]).abs() < 1e-6, "{got:?} vs {want:?}"); }
    }
    #[test]
    fn kv_size_32k() {
        assert_eq!(kv_bytes(32768, 8, 128, 2), 128 * 1024 * 1024);
        assert_eq!(kv_bytes(200, 8, 128, 2), 200 * 8 * 2 * 128 * 2);
    }
    #[test]
    fn recent_and_anchors_always_present() {
        let keys = vec![vec![0.0], vec![0.0], vec![9.0], vec![8.0]];
        let sel = select_blocks(&[1.0], &keys, &[1], &[0], 3);
        assert!(sel.contains(&0) && sel.contains(&1));
    }
}
