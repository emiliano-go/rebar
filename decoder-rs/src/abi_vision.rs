//! C ABI for the pure-Rust SigLIP 2 vision encoder.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::vision_cq::VisionCq;

#[no_mangle]
pub unsafe extern "C" fn rb_vision_load(path: *const c_char) -> *mut VisionCq {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match VisionCq::load(p) {
        Ok(v) => Box::into_raw(Box::new(v)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_free(ptr: *mut VisionCq) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_dim(ptr: *const VisionCq) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).dim() as u32
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_embed(
    ptr: *const VisionCq,
    pixels: *const f32,
    pixel_count: usize,
    out_embedding: *mut f32,
) -> i32 {
    if ptr.is_null() || pixels.is_null() || out_embedding.is_null() || pixel_count == 0 {
        return -1;
    }
    let pixels = std::slice::from_raw_parts(pixels, pixel_count);
    match (*ptr).encode(pixels) {
        Ok(emb) => {
            std::slice::from_raw_parts_mut(out_embedding, emb.len()).copy_from_slice(&emb);
            0
        }
        Err(_) => -2,
    }
}
