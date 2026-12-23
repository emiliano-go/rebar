//! C ABI for the Python organ.
//!
//! The Python side can call the recognition kernels without spawning a
//! process: `rebar_htr_page_json` returns a heap JSON string that the caller
//! releases with `rebar_htr_free`. Both functions are thin wrappers over the
//! same Rust code the CLI runs.

use std::ffi::{c_char, CStr, CString};

use crate::model::{HtrModel, ModelConfig};
use crate::page::{recognize_page, HtrOptions, PageArtifacts};

fn page_json_impl(model_dir: &str, image_path: &str) -> Result<String, String> {
    let cfg = ModelConfig::from_dir(model_dir);
    if !cfg.is_complete() {
        return Err(format!("incomplete model dir {model_dir}"));
    }
    let model = HtrModel::load(cfg).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(image_path).map_err(|e| e.to_string())?;
    let img = image::load_from_memory(&bytes).map_err(|e| e.to_string())?;
    let gray = crate::lines::to_gray(&img);
    let opts = HtrOptions::default();
    let page = recognize_page(&model, &gray, &opts, &PageArtifacts::default())
        .map_err(|e| e.to_string())?;
    serde_json::to_string(&page).map_err(|e| e.to_string())
}

/// Recognize a page and return a malloc'd JSON string (free with
/// `rebar_htr_free`). Returns null on error.
#[no_mangle]
pub extern "C" fn rebar_htr_page_json(
    model_dir: *const c_char,
    image_path: *const c_char,
) -> *mut c_char {
    if model_dir.is_null() || image_path.is_null() {
        return std::ptr::null_mut();
    }
    let model_dir = unsafe { CStr::from_ptr(model_dir) }
        .to_string_lossy()
        .into_owned();
    let image_path = unsafe { CStr::from_ptr(image_path) }
        .to_string_lossy()
        .into_owned();
    match page_json_impl(&model_dir, &image_path) {
        Ok(json) => CString::new(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut()),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free a string returned by `rebar_htr_page_json`.
#[no_mangle]
pub extern "C" fn rebar_htr_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}
