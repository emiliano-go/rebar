//! C ABI for `CqEncoder` so Python (`organ/cq_core_backend.py`) can invoke the
//! quantized 50M-110M 4-head discriminative core with zero PyTorch dependency.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::cq_encoder::CqEncoder;

#[no_mangle]
pub unsafe extern "C" fn rb_cq_load(path: *const c_char) -> *mut CqEncoder {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match CqEncoder::load(p) {
        Ok(enc) => Box::into_raw(Box::new(enc)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_free(ptr: *mut CqEncoder) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_d_model(ptr: *const CqEncoder) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).cfg.d_model as u32
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_abstain_threshold(ptr: *const CqEncoder) -> f32 {
    if ptr.is_null() {
        return 0.5;
    }
    (*ptr).cfg.abstain_threshold
}

/// Full token hidden states `[T * d_model]` for the pointer-copy generator.
///
/// The encoder's `encode()` already computes both the per-token final-norm
/// states and the pooled representation; this exposes the token states so the
/// Rust PCG decoder can run without PyTorch while still leaving the
/// discriminative heads unchanged.
#[no_mangle]
pub unsafe extern "C" fn rb_cq_encode_states(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_states: *mut f32,
) -> i32 {
    if ptr.is_null() || ids.is_null() || out_states.is_null() || len == 0 {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).encode(slice) {
        Ok((states, _pooled)) => {
            let d = (*ptr).cfg.d_model;
            std::slice::from_raw_parts_mut(out_states, len * d).copy_from_slice(&states);
            0
        }
        Err(_) => -2,
    }
}

/// Token hidden states before the final norm (HF `last_hidden_state`).
#[no_mangle]
pub unsafe extern "C" fn rb_cq_encode_unorm_states(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_states: *mut f32,
) -> i32 {
    if ptr.is_null() || ids.is_null() || out_states.is_null() || len == 0 {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).encode_unorm_states(slice) {
        Ok((states, _pooled)) => {
            let d = (*ptr).cfg.d_model;
            std::slice::from_raw_parts_mut(out_states, len * d).copy_from_slice(&states);
            0
        }
        Err(_) => -2,
    }
}

/// Batched post-final-norm token states in one encoder call.
///
/// `ids` is the concatenation of the `n_seqs` sequences and `lengths` holds
/// each sequence length. `out_states` receives `sum(lengths) * d_model`
/// floats in sequence order and `out_pooled` receives `n_seqs * d_model`.
/// Results are bit-identical to one `rb_cq_encode_states` call per sequence.
#[no_mangle]
pub unsafe extern "C" fn rb_cq_encode_batch(
    ptr: *const CqEncoder,
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
    out_states: *mut f32,
    out_pooled: *mut f32,
) -> i32 {
    if ptr.is_null()
        || n_seqs == 0
        || ids.is_null()
        || lengths.is_null()
        || out_states.is_null()
        || out_pooled.is_null()
    {
        return -1;
    }
    let enc = &*ptr;
    let lens = std::slice::from_raw_parts(lengths, n_seqs);
    let mut total = 0usize;
    for &l in lens {
        if l == 0 || l as usize > enc.cfg.max_seq_len {
            return -1;
        }
        total = match total.checked_add(l as usize) {
            Some(v) => v,
            None => return -1,
        };
    }
    let all_ids = std::slice::from_raw_parts(ids, total);
    let mut seqs: Vec<&[u32]> = Vec::with_capacity(n_seqs);
    let mut off = 0usize;
    for &l in lens {
        let n = l as usize;
        seqs.push(&all_ids[off..off + n]);
        off += n;
    }
    match enc.encode_batch(&seqs) {
        Ok(results) => {
            let d = enc.cfg.d_model;
            let mut tok_off = 0usize;
            for (si, (states, pooled)) in results.iter().enumerate() {
                std::slice::from_raw_parts_mut(out_states.add(tok_off), states.len())
                    .copy_from_slice(states);
                std::slice::from_raw_parts_mut(out_pooled.add(si * d), d).copy_from_slice(pooled);
                tok_off += states.len();
            }
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_rerank(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_logit: *mut f32,
) -> i32 {
    if ptr.is_null() || ids.is_null() || out_logit.is_null() || len == 0 {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).forward_rerank(slice) {
        Ok(v) => {
            *out_logit = v;
            0
        }
        Err(_) => -2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_batch_rejects_null_arguments() {
        let rc = unsafe {
            rb_cq_encode_batch(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, -1);
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_span(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_start: *mut f32,
    out_end: *mut f32,
    out_answerable_prob: *mut f32,
) -> i32 {
    if ptr.is_null()
        || ids.is_null()
        || out_start.is_null()
        || out_end.is_null()
        || out_answerable_prob.is_null()
        || len == 0
    {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).forward_span(slice) {
        Ok((s, e, p)) => {
            std::slice::from_raw_parts_mut(out_start, len).copy_from_slice(&s);
            std::slice::from_raw_parts_mut(out_end, len).copy_from_slice(&e);
            *out_answerable_prob = p;
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_rerank_and_span(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_logit: *mut f32,
    out_start: *mut f32,
    out_end: *mut f32,
    out_answerable_prob: *mut f32,
) -> i32 {
    if ptr.is_null()
        || ids.is_null()
        || out_logit.is_null()
        || out_start.is_null()
        || out_end.is_null()
        || out_answerable_prob.is_null()
        || len == 0
    {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).forward_rerank_and_span(slice) {
        Ok((logit, s, e, p)) => {
            *out_logit = logit;
            std::slice::from_raw_parts_mut(out_start, len).copy_from_slice(&s);
            std::slice::from_raw_parts_mut(out_end, len).copy_from_slice(&e);
            *out_answerable_prob = p;
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_tool_embed(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_emb: *mut f32,
    out_dim: usize,
) -> i32 {
    if ptr.is_null() || ids.is_null() || out_emb.is_null() || len == 0 {
        return -1;
    }
    let enc = &*ptr;
    if out_dim != enc.cfg.d_model {
        return -3;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match enc.encode_for_tool(slice) {
        Ok(emb) => {
            std::slice::from_raw_parts_mut(out_emb, out_dim).copy_from_slice(&emb);
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_nli(
    ptr: *const CqEncoder,
    ids: *const u32,
    len: usize,
    out_probs3: *mut f32,
) -> i32 {
    if ptr.is_null() || ids.is_null() || out_probs3.is_null() || len == 0 {
        return -1;
    }
    let slice = std::slice::from_raw_parts(ids, len);
    match (*ptr).forward_nli(slice) {
        Ok(probs) => {
            std::slice::from_raw_parts_mut(out_probs3, 3).copy_from_slice(&probs);
            0
        }
        Err(_) => -2,
    }
}

/// Splits a flat `ids_flat` token stream by `lengths` into borrowed slices.
unsafe fn flat_sequences<'a>(
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
) -> Option<Vec<&'a [u32]>> {
    if ids.is_null() || lengths.is_null() || n_seqs == 0 {
        return None;
    }
    let lens = std::slice::from_raw_parts(lengths, n_seqs);
    let mut total = 0usize;
    for &l in lens {
        if l == 0 {
            return None;
        }
        total = total.checked_add(l as usize)?;
    }
    let all = std::slice::from_raw_parts(ids, total);
    let mut seqs = Vec::with_capacity(n_seqs);
    let mut off = 0usize;
    for &l in lens {
        let n = l as usize;
        seqs.push(&all[off..off + n]);
        off += n;
    }
    Some(seqs)
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_rerank_batch(
    ptr: *const CqEncoder,
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
    out_logits: *mut f32,
) -> i32 {
    if ptr.is_null() || out_logits.is_null() {
        return -1;
    }
    let Some(seqs) = flat_sequences(ids, lengths, n_seqs) else { return -1; };
    match (*ptr).forward_rerank_batch(&seqs) {
        Ok(logits) => {
            std::slice::from_raw_parts_mut(out_logits, n_seqs).copy_from_slice(&logits);
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_span_batch(
    ptr: *const CqEncoder,
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
    out_start: *mut f32,
    out_end: *mut f32,
    out_answerable_prob: *mut f32,
) -> i32 {
    if ptr.is_null() || out_start.is_null() || out_end.is_null() || out_answerable_prob.is_null() {
        return -1;
    }
    let Some(seqs) = flat_sequences(ids, lengths, n_seqs) else { return -1; };
    match (*ptr).forward_span_batch(&seqs) {
        Ok(results) => {
            let mut off = 0usize;
            for (i, (s, e, p)) in results.iter().enumerate() {
                std::slice::from_raw_parts_mut(out_start.add(off), s.len()).copy_from_slice(s);
                std::slice::from_raw_parts_mut(out_end.add(off), e.len()).copy_from_slice(e);
                *out_answerable_prob.add(i) = *p;
                off += s.len();
            }
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_rerank_and_span_batch(
    ptr: *const CqEncoder,
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
    out_logits: *mut f32,
    out_start: *mut f32,
    out_end: *mut f32,
    out_answerable_prob: *mut f32,
) -> i32 {
    if ptr.is_null()
        || out_logits.is_null()
        || out_start.is_null()
        || out_end.is_null()
        || out_answerable_prob.is_null()
    {
        return -1;
    }
    let Some(seqs) = flat_sequences(ids, lengths, n_seqs) else { return -1; };
    match (*ptr).forward_rerank_and_span_batch(&seqs) {
        Ok(results) => {
            let mut off = 0usize;
            for (i, (logit, s, e, p)) in results.iter().enumerate() {
                *out_logits.add(i) = *logit;
                std::slice::from_raw_parts_mut(out_start.add(off), s.len()).copy_from_slice(s);
                std::slice::from_raw_parts_mut(out_end.add(off), e.len()).copy_from_slice(e);
                *out_answerable_prob.add(i) = *p;
                off += s.len();
            }
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_cq_nli_batch(
    ptr: *const CqEncoder,
    ids: *const u32,
    lengths: *const u32,
    n_seqs: usize,
    out_probs: *mut f32,
) -> i32 {
    if ptr.is_null() || out_probs.is_null() {
        return -1;
    }
    let Some(seqs) = flat_sequences(ids, lengths, n_seqs) else { return -1; };
    match (*ptr).forward_nli_batch(&seqs) {
        Ok(rows) => {
            for (i, probs) in rows.iter().enumerate() {
                std::slice::from_raw_parts_mut(out_probs.add(i * 3), 3).copy_from_slice(probs);
            }
            0
        }
        Err(_) => -2,
    }
}
