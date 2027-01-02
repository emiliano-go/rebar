//! C ABI for pure-Rust `CqWriterDecoder` (`writer_350m_cq3.rbcq`) inference.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

use crate::writer_decoder::{CqWriterDecoder, KVCache};

#[no_mangle]
pub unsafe extern "C" fn rb_writer_load(
    bin_path: *const c_char,
    manifest_path: *const c_char,
) -> *mut CqWriterDecoder {
    if bin_path.is_null() || manifest_path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(bp) = CStr::from_ptr(bin_path).to_str() else {
        return std::ptr::null_mut();
    };
    let Ok(mp) = CStr::from_ptr(manifest_path).to_str() else {
        return std::ptr::null_mut();
    };
    match CqWriterDecoder::from_rbcq_v1(bp, mp) {
        Ok(dec) => Box::into_raw(Box::new(dec)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_writer_free(ptr: *mut CqWriterDecoder) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Prefill `prompt_ids[..prompt_len]` and greedily generate up to `max_new` tokens
/// into `out_ids[..max_new]`, stopping on `eos_id` or `abstain_id`.
/// Returns the number of generated tokens, or -1 on error.
#[no_mangle]
pub unsafe extern "C" fn rb_writer_generate(
    ptr: *const CqWriterDecoder,
    prompt_ids: *const u32,
    prompt_len: usize,
    eos_id: u32,
    abstain_id: u32,
    max_new: usize,
    out_ids: *mut u32,
) -> i32 {
    if ptr.is_null() || prompt_ids.is_null() || out_ids.is_null() || prompt_len == 0 || max_new == 0 {
        return -1;
    }
    let dec = &*ptr;
    let prompt = slice::from_raw_parts(prompt_ids, prompt_len);
    let out = slice::from_raw_parts_mut(out_ids, max_new);
    let max_seq = (prompt_len + max_new + 4).min(dec.cfg.max_seq);
    let mut cache = KVCache::new(dec.cfg.n_layers, dec.cfg.n_kv, dec.cfg.head_dim(), max_seq);
    let mut scratch = dec.new_scratch();
    let mut logits = vec![0.0f32; dec.cfg.v_fixed];

    let mut last_tok = 0usize;
    for &tid in prompt {
        if cache.len() >= cache.max_seq {
            break;
        }
        let clamped = (tid as usize).min(dec.cfg.v_fixed.saturating_sub(1));
        last_tok = dec.decode_step_with_scratch(clamped, &mut cache, &mut scratch, &mut logits);
    }

    let mut written = 0usize;
    let mut cur = last_tok;
    for slot in out.iter_mut() {
        if cur as u32 == eos_id || cur as u32 == abstain_id {
            break;
        }
        *slot = cur as u32;
        written += 1;
        if written >= max_new || cache.len() >= cache.max_seq {
            break;
        }
        cur = dec.decode_step_with_scratch(cur, &mut cache, &mut scratch, &mut logits);
    }
    written as i32
}
