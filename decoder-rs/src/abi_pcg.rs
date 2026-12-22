//! C ABI for `PcgDecoder` so Python (`organ/pointer_copy_runtime.py`) can
//! run `PointerCopyGenHead` v2 in pure Rust CQ4/CQ3 with zero PyTorch.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::pcg_decoder::PcgDecoder;

#[no_mangle]
pub unsafe extern "C" fn rb_pcg_load(path: *const c_char) -> *mut PcgDecoder {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match PcgDecoder::load(p) {
        Ok(dec) => Box::into_raw(Box::new(dec)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_pcg_free(ptr: *mut PcgDecoder) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_pcg_generate(
    ptr: *const PcgDecoder,
    enc_hidden: *const f32,
    src_len: usize,
    src_ids: *const u32,
    src_mask: *const u8,
    max_new_tokens: usize,
    use_shortlist: i32,
    out_tokens: *mut u32,
    out_p_copy: *mut f32,
    out_len: *mut usize,
) -> i32 {
    if ptr.is_null()
        || enc_hidden.is_null()
        || src_ids.is_null()
        || out_tokens.is_null()
        || out_len.is_null()
        || src_len == 0
        || max_new_tokens == 0
    {
        return -1;
    }
    let dec = &*ptr;
    let enc_slice = std::slice::from_raw_parts(enc_hidden, src_len * dec.cfg.enc_dim);
    let ids_slice = std::slice::from_raw_parts(src_ids, src_len);
    let mask_opt = if src_mask.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(src_mask, src_len))
    };

    match dec.generate(
        enc_slice,
        src_len,
        ids_slice,
        mask_opt,
        max_new_tokens,
        use_shortlist != 0,
    ) {
        Ok((toks, pcopy)) => {
            let n = toks.len().min(max_new_tokens);
            std::slice::from_raw_parts_mut(out_tokens, n).copy_from_slice(&toks[..n]);
            if !out_p_copy.is_null() {
                std::slice::from_raw_parts_mut(out_p_copy, n).copy_from_slice(&pcopy[..n]);
            }
            *out_len = n;
            0
        }
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_pcg_bench(
    ptr: *const PcgDecoder,
    src_len: usize,
    gen_tokens: usize,
    use_shortlist: i32,
    warmup: usize,
    n_runs: usize,
    out_avg_ms: *mut f64,
) -> i32 {
    if ptr.is_null() || out_avg_ms.is_null() || src_len == 0 || gen_tokens == 0 || n_runs == 0 {
        return -1;
    }
    match (*ptr).bench(src_len, gen_tokens, use_shortlist != 0, warmup, n_runs) {
        Ok(ms) => {
            *out_avg_ms = ms;
            0
        }
        Err(_) => -2,
    }
}
