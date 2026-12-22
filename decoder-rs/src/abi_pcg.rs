//! C ABI for `PcgDecoder` so Python (`organ/pointer_copy_runtime.py`) can
//! run `PointerCopyGenHead` v2 in pure Rust CQ4/CQ3 with zero PyTorch.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::pcg_decoder::{NumericMask, PcgDecoder};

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

unsafe fn parse_string_table(
    blob: *const u8,
    blob_len: usize,
    offsets: *const u32,
    count: usize,
) -> Result<Vec<String>, i32> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if blob.is_null() || offsets.is_null() {
        return Err(-1);
    }
    let bytes = std::slice::from_raw_parts(blob, blob_len);
    let off = std::slice::from_raw_parts(offsets, count + 1);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let a = off[i] as usize;
        let b = off[i + 1] as usize;
        if a > b || b > bytes.len() {
            return Err(-1);
        }
        let s = std::str::from_utf8(&bytes[a..b]).map_err(|_| -1)?;
        out.push(s.to_string());
    }
    Ok(out)
}

/// Masked generation: pointer-copy plus the same contiguous numeric-span
/// constraint as Python `AllowedNumTrie`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn rb_pcg_generate_masked(
    ptr: *const PcgDecoder,
    enc_hidden: *const f32,
    src_len: usize,
    src_ids: *const u32,
    src_mask: *const u8,
    max_new_tokens: usize,
    use_shortlist: i32,
    piece_blob: *const u8,
    piece_blob_len: usize,
    piece_offsets: *const u32,
    piece_token_ids: *const u32,
    piece_count: usize,
    num_blob: *const u8,
    num_blob_len: usize,
    num_offsets: *const u32,
    num_count: usize,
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
        || (piece_count > 0 && piece_token_ids.is_null())
    {
        return -1;
    }
    let dec = &*ptr;
    let pieces = match unsafe { parse_string_table(piece_blob, piece_blob_len, piece_offsets, piece_count) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let numbers = match unsafe { parse_string_table(num_blob, num_blob_len, num_offsets, num_count) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let token_ids = if piece_count == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(piece_token_ids, piece_count)
    };
    let pairs: Vec<(u32, String)> = token_ids.iter().copied().zip(pieces).collect();
    let mut mask = NumericMask::new(dec.cfg.vocab_size, pairs, numbers);
    let enc_slice = std::slice::from_raw_parts(enc_hidden, src_len * dec.cfg.enc_dim);
    let ids_slice = std::slice::from_raw_parts(src_ids, src_len);
    let mask_opt = if src_mask.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(src_mask, src_len))
    };
    match dec.generate_masked(
        enc_slice,
        src_len,
        ids_slice,
        mask_opt,
        max_new_tokens,
        use_shortlist != 0,
        &mut mask,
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
