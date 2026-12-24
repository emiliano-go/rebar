//! End-to-end smoke test against the real ONNX export.
//!
//! Skipped (returns early) when `REBAR_HTR_MODEL_DIR` is unset or incomplete,
//! so `cargo test` stays model-free. With the model fetched:
//!
//! ```bash
//! REBAR_HTR_MODEL_DIR=/path/to/trocr-small-handwritten cargo test --release --test model_smoke
//! ```

use image::{GrayImage, Luma};
use rebar_htr::model::{HtrModel, ModelConfig};

fn model() -> Option<HtrModel> {
    let dir = std::env::var("REBAR_HTR_MODEL_DIR").ok()?;
    let cfg = ModelConfig::from_dir(&dir);
    if !cfg.is_complete() {
        return None;
    }
    Some(HtrModel::load(cfg).expect("load ONNX model"))
}

#[test]
fn tokenizer_roundtrips_a_word() {
    let Some(m) = model() else { return };
    let ids = m.tokenizer.encode("hello");
    assert!(!ids.is_empty());
    assert_eq!(m.tokenizer.decode(&ids), "hello");
    // The metaspace marker must come back as a space between words.
    let ids = m.tokenizer.encode("total amount");
    assert_eq!(m.tokenizer.decode(&ids), "total amount");
}

#[test]
fn synthetic_line_runs_through_encoder_and_decoder() {
    let Some(m) = model() else { return };
    let mut img = GrayImage::from_pixel(200, 48, Luma([255]));
    for x in (10..190).step_by(12) {
        for y in 8..40 {
            img.put_pixel(x, y, Luma([0]));
        }
    }
    let (text, conf) = m.recognize_line(&img).expect("recognize");
    assert!(
        conf.is_finite() && (0.0..=1.0).contains(&conf),
        "confidence {conf}"
    );
    assert!(!text.contains('\u{fffd}'));
}

#[test]
fn page_pipeline_detects_and_merges() {
    let Some(m) = model() else { return };
    let mut img = GrayImage::from_pixel(400, 200, Luma([255]));
    for y in [30u32, 100] {
        for x in (20..380).step_by(9) {
            for dy in 0..18 {
                img.put_pixel(x, y + dy, Luma([0]));
            }
        }
    }
    let opts = rebar_htr::page::HtrOptions::default();
    let page = rebar_htr::page::recognize_page(&m, &img, &opts, &Default::default())
        .expect("recognize page");
    assert!(page.line_count >= 2, "lines {}", page.line_count);
    assert!(!page.full_text.is_empty());
    assert!(page.mean_confidence.is_finite());
}

#[test]
fn ffi_and_direct_paths_agree() {
    let Some(m) = model() else { return };
    let dir = std::env::var("REBAR_HTR_MODEL_DIR").unwrap();
    let mut img = GrayImage::from_pixel(300, 120, Luma([255]));
    for y in [20u32, 60] {
        for x in (15..280).step_by(8) {
            for dy in 0..16 {
                img.put_pixel(x, y + dy, Luma([0]));
            }
        }
    }
    let tmp = std::env::temp_dir().join(format!("htr_ffi_parity_{}.png", std::process::id()));
    img.save(&tmp).expect("save test image");
    let path = tmp.to_string_lossy().into_owned();

    // Direct Rust path.
    let gray = image::open(&tmp).unwrap().to_luma8();
    let direct =
        rebar_htr::page::recognize_page(&m, &gray, &Default::default(), &Default::default())
            .expect("direct page");

    // C ABI path.
    let c_model = std::ffi::CString::new(dir).unwrap();
    let c_path = std::ffi::CString::new(path).unwrap();
    let ptr = rebar_htr::ffi::rebar_htr_page_json(c_model.as_ptr(), c_path.as_ptr());
    assert!(!ptr.is_null(), "FFI returned null");
    let json = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    rebar_htr::ffi::rebar_htr_free(ptr);
    let _ = std::fs::remove_file(&tmp);

    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    let ffi_lines: Vec<String> = parsed["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["text"].as_str().unwrap_or("").to_string())
        .collect();
    let direct_lines: Vec<String> = direct.lines.iter().map(|l| l.text.clone()).collect();
    assert_eq!(ffi_lines, direct_lines);
}
