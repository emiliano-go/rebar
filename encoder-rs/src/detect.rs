//! Object detectors (D-FINE, OWLv2) on ONNX Runtime, on the pool `rb_init` started.
//!
//! One image in: `pixel_values` [1,3,side,side], and for an open-vocabulary detector one
//! `input_ids` / `attention_mask` row per text query. `logits` and `pred_boxes` come out.
//! Nothing falls back: a missing model or a failed run is an error.

use std::ffi::{c_char, CStr};
use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

pub struct Detector {
    session: Mutex<Session>,
}

/// Token ids and mask of the text queries, `rows` x `cols`.
pub struct Queries<'a> {
    ids: &'a [i64],
    mask: &'a [i64],
    rows: usize,
    cols: usize,
}

impl Detector {
    fn run(&self, pixels: &[f32], side: usize, queries: Option<Queries>, logits: &mut [f32],
           boxes: &mut [f32]) -> Result<(), String> {
        let text = |e: ort::Error| e.to_string();
        let mut session = self.session.lock().map_err(|_| "session poisoned".to_string())?;
        let image = Tensor::from_array(([1, 3, side, side], pixels.to_vec())).map_err(text)?;
        let outputs = match queries {
            None => session.run(ort::inputs!["pixel_values" => image]),
            Some(q) => session.run(ort::inputs![
                "pixel_values" => image,
                "input_ids" => Tensor::from_array(([q.rows, q.cols], q.ids.to_vec())).map_err(text)?,
                "attention_mask" => Tensor::from_array(([q.rows, q.cols], q.mask.to_vec())).map_err(text)?,
            ]),
        }
        .map_err(text)?;
        for (name, out) in [("logits", logits), ("pred_boxes", boxes)] {
            let (dims, values) = outputs[name].try_extract_tensor::<f32>().map_err(text)?;
            if values.len() != out.len() {
                return Err(format!("{name} has shape {dims:?}, the caller holds {}", out.len()));
            }
            out.copy_from_slice(values);
        }
        Ok(())
    }
}

/// # Safety
/// `model` is a NUL-terminated path or null. Null on any error (reason on stderr).
#[no_mangle]
pub unsafe extern "C" fn rb_load_detector(model: *const c_char) -> *mut Detector {
    let path = (!model.is_null()).then(|| CStr::from_ptr(model).to_str().ok()).flatten();
    let Some(path) = path else {
        return std::ptr::null_mut();
    };
    match crate::onnx::session(Path::new(path)) {
        Ok(session) => Box::into_raw(Box::new(Detector { session: Mutex::new(session) })),
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            std::ptr::null_mut()
        }
    }
}

/// Runs one image. `queries` = 0 for a closed-vocabulary detector. 0 on success.
/// # Safety
/// `model` comes from rb_load_detector; `pixels` holds 3*side*side floats, `ids` and `mask`
/// queries*tokens values, `logits` and `boxes` the lengths given.
#[no_mangle]
pub unsafe extern "C" fn rb_detect(
    model: *const Detector,
    pixels: *const f32,
    side: usize,
    ids: *const i64,
    mask: *const i64,
    queries: usize,
    tokens: usize,
    logits: *mut f32,
    logits_len: usize,
    boxes: *mut f32,
    boxes_len: usize,
) -> i32 {
    let pixels = std::slice::from_raw_parts(pixels, 3 * side * side);
    let queries = (queries > 0).then(|| Queries {
        ids: std::slice::from_raw_parts(ids, queries * tokens),
        mask: std::slice::from_raw_parts(mask, queries * tokens),
        rows: queries,
        cols: tokens,
    });
    let logits = std::slice::from_raw_parts_mut(logits, logits_len);
    let boxes = std::slice::from_raw_parts_mut(boxes, boxes_len);
    match (*model).run(pixels, side, queries, logits, boxes) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}

/// # Safety
/// `model` comes from rb_load_detector and is freed once.
#[no_mangle]
pub unsafe extern "C" fn rb_free_detector(model: *mut Detector) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}
