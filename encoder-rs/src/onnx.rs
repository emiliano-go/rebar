//! BERT / RoBERTa encoders on ONNX Runtime (CPU), loaded from a library given by the caller.
//!
//! One process-wide thread pool (`rb_init`) serves every session, so the sessions do not each
//! start their own threads. Inputs are padded batches: `ids`, `types` and `mask` are
//! rows x cols values; the output is rows x cols x width floats, where width is the export's
//! `meta.json` width (the requested layer outputs joined along the features).
//! Nothing falls back: a missing library, a missing model or a failed run is an error.

use std::ffi::{c_char, CStr};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Loads the ONNX Runtime library at `lib` and starts the shared pool with `threads` threads.
/// Only the first call counts; later calls return its result.
pub fn init(lib: &Path, threads: usize) -> Result<(), String> {
    ENVIRONMENT
        .get_or_init(|| {
            let builder = ort::init_from(lib).map_err(|e| format!("{}: {e}", lib.display()))?;
            // Workers spin briefly while a call's parallel sections are running. Without this, each
            // of the ~90 parallel steps in a run waits for a futex wake-up (measured: 2.9 cores busy
            // and ~700 context switches per run, against 7.3 cores and about one with spinning).
            // Idle workers stop after a short bounded spin: measured 0 ms CPU in 2 s with no calls.
            let pool = ort::environment::GlobalThreadPoolOptions::default()
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())?
                .with_spin_control(true)
                .map_err(|e| e.to_string())?;
            builder
                .with_global_thread_pool(pool)
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

pub struct OnnxEncoder {
    session: Mutex<Session>,
    width: usize,
}

/// Turns off ONNX Runtime's CPU memory arena for a session.
/// With prepacking off as well, anonymous memory fell by about 600 MB; prepacking off moves scores
/// by up to 5e-5 (no reply or span changed on 300 synthetic questions).
fn no_arena(builder: &ort::session::builder::SessionBuilder, model: &Path) -> Result<(), String> {
    use ort::AsPointer;
    let options = builder.ptr() as *mut ort::sys::OrtSessionOptions;
    let status = unsafe { (ort::api().DisableCpuMemArena)(options) };
    if status.0.is_null() {
        Ok(())
    } else {
        Err(format!("{}: DisableCpuMemArena failed", model.display()))
    }
}

/// A session of the model file on the shared pool.
pub(crate) fn session(model: &Path) -> Result<Session, String> {
    let env = match ENVIRONMENT.get() {
        Some(Ok(env)) => env,
        _ => return Err("ONNX Runtime is not initialised (rb_init)".into()),
    };
    let builder = Session::builder(env).map_err(|e| e.to_string())?;
    let builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| e.to_string())?;
    let mut builder = builder.with_memory_pattern(false).map_err(|e| e.to_string())?;
    builder
        .commit_from_file(model)
        .map_err(|e| format!("{}: {e}", model.display()))
}

impl OnnxEncoder {
    pub fn load(model: &Path, width: usize) -> Result<Self, String> {
        Ok(Self { session: Mutex::new(session(model)?), width })
    }

    pub fn run(&self, ids: &[i64], types: &[i64], mask: &[i64], rows: usize, cols: usize,
               out: &mut [f32]) -> Result<(), String> {
        if ids.len() != rows * cols || types.len() != ids.len() || mask.len() != ids.len() {
            return Err("input sizes disagree with rows x cols".into());
        }
        if out.len() != rows * cols * self.width {
            return Err(format!("output holds {} floats, need {}", out.len(),
                               rows * cols * self.width));
        }
        let shape = [rows, cols];
        let mut session = self.session.lock().map_err(|_| "session poisoned".to_string())?;
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids.to_vec())).map_err(|e| e.to_string())?,
            "attention_mask" => Tensor::from_array((shape, mask.to_vec())).map_err(|e| e.to_string())?,
            "token_type_ids" => Tensor::from_array((shape, types.to_vec())).map_err(|e| e.to_string())?,
        ];
        let outputs = session.run(inputs).map_err(|e| e.to_string())?;
        let (dims, values) = outputs["hidden"]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if values.len() != out.len() || dims.len() != 3 {
            return Err(format!("model returned shape {dims:?}, expected [{rows}, {cols}, {}]",
                               self.width));
        }
        out.copy_from_slice(values);
        Ok(())
    }
}

fn text(raw: *const c_char) -> Option<&'static str> {
    if raw.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(raw) }.to_str().ok()
}

/// Starts ONNX Runtime from the library at `lib` with `threads` threads. 0 on success.
/// # Safety
/// `lib` is a NUL-terminated string or null.
#[no_mangle]
pub unsafe extern "C" fn rb_init(lib: *const c_char, threads: u32) -> i32 {
    let Some(lib) = text(lib) else {
        eprintln!("rebar_encoder: rb_init needs the library path");
        return 1;
    };
    match init(Path::new(lib), threads.max(1) as usize) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}

/// Loads an ONNX encoder whose output width is `width`. Null on any error (reason on stderr).
/// # Safety
/// `model` is a NUL-terminated path or null.
#[no_mangle]
pub unsafe extern "C" fn rb_load_onnx(model: *const c_char, width: usize) -> *mut OnnxEncoder {
    let Some(model) = text(model) else {
        return std::ptr::null_mut();
    };
    match OnnxEncoder::load(Path::new(model), width) {
        Ok(encoder) => Box::into_raw(Box::new(encoder)),
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            std::ptr::null_mut()
        }
    }
}

/// Runs a padded batch. `out` holds rows * cols * width floats. 0 on success.
/// # Safety
/// `model` comes from rb_load_onnx; the pointers hold the sizes given.
#[no_mangle]
pub unsafe extern "C" fn rb_run(
    model: *const OnnxEncoder,
    ids: *const i64,
    types: *const i64,
    mask: *const i64,
    rows: usize,
    cols: usize,
    out: *mut f32,
) -> i32 {
    let model = &*model;
    let n = rows * cols;
    let ids = std::slice::from_raw_parts(ids, n);
    let types = std::slice::from_raw_parts(types, n);
    let mask = std::slice::from_raw_parts(mask, n);
    let out = std::slice::from_raw_parts_mut(out, n * model.width);
    match model.run(ids, types, mask, rows, cols, out) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}

/// # Safety
/// `model` comes from rb_load_onnx and is freed once.
#[no_mangle]
pub unsafe extern "C" fn rb_free_onnx(model: *mut OnnxEncoder) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// A SigLIP tower on ONNX Runtime: `pixel_values` [B,3,H,W] or `input_ids`/`attention_mask`
/// [B,L] in, `features` [B,D] out. Loaded by the caller and freed by the caller.
pub struct OnnxTower {
    session: Mutex<Session>,
    dim: usize,
}

impl OnnxTower {
    pub fn load(model: &Path, dim: usize) -> Result<Self, String> {
        let env = match ENVIRONMENT.get() {
            Some(Ok(env)) => env,
            _ => return Err("ONNX Runtime is not initialised (rb_init)".into()),
        };
        let builder = Session::builder(env).map_err(|e| e.to_string())?;
        let builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?;
        let mut builder = builder.with_memory_pattern(false).map_err(|e| e.to_string())?;
        let mut builder = builder.with_config_entry("session.disable_prepacking", "1").map_err(|e| e.to_string())?;
        no_arena(&builder, model)?;
        let session = builder
            .commit_from_file(model)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        Ok(Self { session: Mutex::new(session), dim })
    }

    /// Pixels as rows of 3 x h x w floats; returns rows x dim features.
    pub fn image(&self, pixels: &[f32], rows: usize, h: usize, w: usize, out: &mut [f32])
        -> Result<(), String> {
        if pixels.len() != rows * 3 * h * w || out.len() != rows * self.dim {
            return Err("pixel or output size disagrees with the tower".into());
        }
        let mut session = self.session.lock().map_err(|_| "session poisoned".to_string())?;
        let shape = [rows, 3, h, w];
        let inputs = ort::inputs![
            "pixel_values" => Tensor::from_array((shape, pixels.to_vec())).map_err(|e| e.to_string())?,
        ];
        let outputs = session.run(inputs).map_err(|e| e.to_string())?;
        let (_, values) = outputs["features"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if values.len() != out.len() {
            return Err(format!("tower returned {} values, need {}", values.len(), out.len()));
        }
        out.copy_from_slice(values);
        Ok(())
    }

    /// Token ids and attention mask, rows x cols; returns rows x dim features.
    pub fn text(&self, ids: &[i64], mask: &[i64], rows: usize, cols: usize, out: &mut [f32])
        -> Result<(), String> {
        if ids.len() != rows * cols || mask.len() != ids.len() || out.len() != rows * self.dim {
            return Err("token or output size disagrees with the tower".into());
        }
        let mut session = self.session.lock().map_err(|_| "session poisoned".to_string())?;
        let shape = [rows, cols];
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids.to_vec())).map_err(|e| e.to_string())?,
            "attention_mask" => Tensor::from_array((shape, mask.to_vec())).map_err(|e| e.to_string())?,
        ];
        let outputs = session.run(inputs).map_err(|e| e.to_string())?;
        let (_, values) = outputs["features"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        if values.len() != out.len() {
            return Err(format!("tower returned {} values, need {}", values.len(), out.len()));
        }
        out.copy_from_slice(values);
        Ok(())
    }
}

/// # Safety
/// `model` is a NUL-terminated path or null. Null on any error (reason on stderr).
#[no_mangle]
pub unsafe extern "C" fn rb_load_tower(model: *const c_char, dim: usize) -> *mut OnnxTower {
    let Some(model) = text(model) else {
        return std::ptr::null_mut();
    };
    match OnnxTower::load(Path::new(model), dim) {
        Ok(tower) => Box::into_raw(Box::new(tower)),
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `tower` comes from rb_load_tower; `pixels` holds rows*3*h*w floats, `out` rows*dim.
#[no_mangle]
pub unsafe extern "C" fn rb_tower_image(tower: *const OnnxTower, pixels: *const f32, rows: usize,
                                        h: usize, w: usize, out: *mut f32) -> i32 {
    let tower = &*tower;
    let pixels = std::slice::from_raw_parts(pixels, rows * 3 * h * w);
    let out = std::slice::from_raw_parts_mut(out, rows * tower.dim);
    match tower.image(pixels, rows, h, w, out) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}

/// # Safety
/// `tower` comes from rb_load_tower; `ids` and `mask` hold rows*cols values, `out` rows*dim.
#[no_mangle]
pub unsafe extern "C" fn rb_tower_text(tower: *const OnnxTower, ids: *const i64, mask: *const i64,
                                       rows: usize, cols: usize, out: *mut f32) -> i32 {
    let tower = &*tower;
    let ids = std::slice::from_raw_parts(ids, rows * cols);
    let mask = std::slice::from_raw_parts(mask, rows * cols);
    let out = std::slice::from_raw_parts_mut(out, rows * tower.dim);
    match tower.text(ids, mask, rows, cols, out) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("rebar_encoder: {error}");
            1
        }
    }
}

/// # Safety
/// `tower` comes from rb_load_tower and is freed once.
#[no_mangle]
pub unsafe extern "C" fn rb_free_tower(tower: *mut OnnxTower) {
    if !tower.is_null() {
        drop(Box::from_raw(tower));
    }
}
