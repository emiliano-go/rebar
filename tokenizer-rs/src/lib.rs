//! C ABI for the compact mmap-backed tokenizer runtime.

pub mod compile;
pub mod format;
pub mod model;

use model::{load_tokenizer, CompactTokenizer};
use std::ffi::{c_char, CStr};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::{TruncationDirection, TruncationParams, TruncationStrategy};

pub struct TokHandle {
    inner: Mutex<CompactTokenizer>,
}

#[repr(C)]
pub struct TokResult {
    pub ids: *mut u32,
    pub types: *mut u32,
    pub offsets: *mut u32,
    pub sequence_ids: *mut i32,
    pub word_ids: *mut i32,
    pub len: usize,
}

#[repr(C)]
pub struct TokString {
    pub data: *mut c_char,
    pub len: usize,
}

unsafe fn fill_result(enc: &tokenizers::Encoding) -> TokResult {
    let ids = enc.get_ids();
    let types = enc.get_type_ids();
    let offsets = enc.get_offsets();
    let len = ids.len();
    let mut offs: Vec<u32> = Vec::with_capacity(len * 2);
    for &(a, b) in offsets {
        offs.push(a as u32);
        offs.push(b as u32);
    }
    let seq_ids: Vec<i32> = enc
        .get_sequence_ids()
        .into_iter()
        .map(|v| v.map_or(-1, |x| x as i32))
        .collect();
    let word_ids: Vec<i32> = enc
        .get_word_ids()
        .iter()
        .map(|v| v.map_or(-1, |x| x as i32))
        .collect();
    TokResult {
        ids: boxed_u32(ids.to_vec()),
        types: boxed_u32(types.to_vec()),
        offsets: boxed_u32(offs),
        sequence_ids: Box::into_raw(seq_ids.into_boxed_slice()) as *mut i32,
        word_ids: Box::into_raw(word_ids.into_boxed_slice()) as *mut i32,
        len,
    }
}

unsafe fn write_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(len - 1);
    std::ptr::copy_nonoverlapping(b.as_ptr(), buf as *mut u8, n);
    *buf.add(n) = 0;
}

fn parse_sha_hex(s: &str) -> Result<[u8; 32], String> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return Err("sha256 must be 64 hex chars".into());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (b[i * 2] as char).to_digit(16).ok_or("bad sha256 hex")?;
        let lo = (b[i * 2 + 1] as char).to_digit(16).ok_or("bad sha256 hex")?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_load(
    path: *const c_char,
    sha_hex: *const c_char,
    err: *mut c_char,
    err_len: usize,
) -> *mut TokHandle {
    if path.is_null() || sha_hex.is_null() {
        write_err(err, err_len, "null path or sha");
        return std::ptr::null_mut();
    }
    let path_s = match CStr::from_ptr(path).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, err_len, "non-utf8 path");
            return std::ptr::null_mut();
        }
    };
    let sha_s = match CStr::from_ptr(sha_hex).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, err_len, "non-utf8 sha");
            return std::ptr::null_mut();
        }
    };
    let sha = match parse_sha_hex(sha_s) {
        Ok(s) => s,
        Err(e) => {
            write_err(err, err_len, &e);
            return std::ptr::null_mut();
        }
    };
    match load_tokenizer(Path::new(path_s), &sha) {
        Ok(tok) => Box::into_raw(Box::new(TokHandle {
            inner: Mutex::new(tok),
        })),
        Err(e) => {
            write_err(err, err_len, &e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_free(handle: *mut TokHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_set_truncation(
    handle: *mut TokHandle,
    max_length: i32,
    strategy: u32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let h = &*handle;
    let mut tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => return -2,
    };
    if max_length < 0 {
        return match tok.with_truncation(None) {
            Ok(_) => 0,
            Err(_) => -3,
        };
    }
    let strat = match strategy {
        0 => TruncationStrategy::LongestFirst,
        1 => TruncationStrategy::OnlyFirst,
        2 => TruncationStrategy::OnlySecond,
        _ => return -4,
    };
    let params = TruncationParams {
        max_length: max_length as usize,
        strategy: strat,
        stride: 0,
        direction: TruncationDirection::Right,
    };
    match tok.with_truncation(Some(params)) {
        Ok(_) => 0,
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_set_padding_none(handle: *mut TokHandle) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let h = &*handle;
    let mut tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => return -2,
    };
    tok.with_padding(None);
    0
}

fn boxed_u32(v: Vec<u32>) -> *mut u32 {
    Box::into_raw(v.into_boxed_slice()) as *mut u32
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_encode(
    handle: *mut TokHandle,
    text: *const c_char,
    pair: *const c_char,
    add_special_tokens: u8,
    out: *mut TokResult,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if handle.is_null() || out.is_null() || text.is_null() {
        write_err(err, err_len, "null handle/text/out");
        return -1;
    }
    let s = match CStr::from_ptr(text).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, err_len, "non-utf8 input");
            return -2;
        }
    };
    let h = &*handle;
    let tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => {
            write_err(err, err_len, "tokenizer lock poisoned");
            return -3;
        }
    };
    let add = add_special_tokens != 0;
    let enc = if pair.is_null() {
        tok.encode_char_offsets(s, add)
    } else {
        match CStr::from_ptr(pair).to_str() {
            Ok(p) => tok.encode_char_offsets((s, p), add),
            Err(_) => {
                write_err(err, err_len, "non-utf8 pair input");
                return -2;
            }
        }
    };
    let enc = match enc {
        Ok(e) => e,
        Err(e) => {
            write_err(err, err_len, &format!("encode failed: {e}"));
            return -4;
        }
    };
    *out = fill_result(&enc);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_encode_pretokenized(
    handle: *mut TokHandle,
    words: *const *const c_char,
    n_words: usize,
    pair_words: *const *const c_char,
    n_pair_words: usize,
    has_pair: u8,
    add_special_tokens: u8,
    out: *mut TokResult,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if handle.is_null() || out.is_null() {
        write_err(err, err_len, "null handle/out");
        return -1;
    }
    let h = &*handle;
    let tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => {
            write_err(err, err_len, "tokenizer lock poisoned");
            return -3;
        }
    };
    let mut first: Vec<&str> = Vec::with_capacity(n_words);
    if n_words > 0 {
        if words.is_null() {
            write_err(err, err_len, "null words");
            return -1;
        }
        for i in 0..n_words {
            let p = *words.add(i);
            if p.is_null() {
                write_err(err, err_len, "null word");
                return -1;
            }
            match CStr::from_ptr(p).to_str() {
                Ok(s) => first.push(s),
                Err(_) => {
                    write_err(err, err_len, "non-utf8 word");
                    return -2;
                }
            }
        }
    }
    let add = add_special_tokens != 0;
    let enc = if has_pair == 0 {
        tok.encode_char_offsets(first.as_slice(), add)
    } else {
        let mut second: Vec<&str> = Vec::with_capacity(n_pair_words);
        if n_pair_words > 0 {
            if pair_words.is_null() {
                write_err(err, err_len, "null pair words");
                return -1;
            }
            for i in 0..n_pair_words {
                let p = *pair_words.add(i);
                if p.is_null() {
                    write_err(err, err_len, "null pair word");
                    return -1;
                }
                match CStr::from_ptr(p).to_str() {
                    Ok(s) => second.push(s),
                    Err(_) => {
                        write_err(err, err_len, "non-utf8 pair word");
                        return -2;
                    }
                }
            }
        }
        tok.encode_char_offsets((first.as_slice(), second.as_slice()), add)
    };
    let enc = match enc {
        Ok(e) => e,
        Err(e) => {
            write_err(err, err_len, &format!("encode failed: {e}"));
            return -4;
        }
    };
    *out = fill_result(&enc);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_free_result(out: *mut TokResult) {
    if out.is_null() {
        return;
    }
    // `out` points to caller-owned (Python ctypes) storage; only the buffers
    // inside it were allocated by Rust.
    let r = std::ptr::read(out);
    if !r.ids.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(r.ids, r.len)));
    }
    if !r.types.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(r.types, r.len)));
    }
    if !r.offsets.is_null() {
        drop(Box::from_raw(
            std::ptr::slice_from_raw_parts_mut(r.offsets, r.len * 2),
        ));
    }
    if !r.sequence_ids.is_null() {
        drop(Box::from_raw(
            std::ptr::slice_from_raw_parts_mut(r.sequence_ids, r.len),
        ));
    }
    if !r.word_ids.is_null() {
        drop(Box::from_raw(
            std::ptr::slice_from_raw_parts_mut(r.word_ids, r.len),
        ));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_token_to_id(
    handle: *mut TokHandle,
    token: *const c_char,
) -> i64 {
    if handle.is_null() || token.is_null() {
        return -1;
    }
    let h = &*handle;
    let tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    let Ok(s) = CStr::from_ptr(token).to_str() else {
        return -1;
    };
    match tok.token_to_id(s) {
        Some(id) => id as i64,
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_vocab_size(
    handle: *mut TokHandle,
    with_added_tokens: u8,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let h = &*handle;
    match h.inner.lock() {
        Ok(tok) => tok.get_vocab_size(with_added_tokens != 0),
        Err(_) => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_decode(
    handle: *mut TokHandle,
    ids: *const u32,
    n_ids: usize,
    skip_special_tokens: u8,
    out: *mut TokString,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if handle.is_null() || out.is_null() || (n_ids > 0 && ids.is_null()) {
        write_err(err, err_len, "null handle/ids");
        return -1;
    }
    let h = &*handle;
    let tok = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => {
            write_err(err, err_len, "tokenizer lock poisoned");
            return -3;
        }
    };
    let slice = if n_ids == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(ids, n_ids)
    };
    match tok.decode(slice, skip_special_tokens != 0) {
        Ok(s) => {
            let boxed = s.into_bytes().into_boxed_slice();
            let len = boxed.len();
            *out = TokString {
                data: Box::into_raw(boxed) as *mut c_char,
                len,
            };
            0
        }
        Err(e) => {
            write_err(err, err_len, &format!("decode failed: {e}"));
            -4
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_tok_free_string(s: *mut TokString) {
    if s.is_null() {
        return;
    }
    let s = std::ptr::read(s);
    if !s.data.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            s.data as *mut u8,
            s.len,
        )));
    }
}
