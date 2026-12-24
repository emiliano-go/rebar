//! CLI for the handwritten text recognition organ.

use std::path::PathBuf;
use std::process::ExitCode;

use image::GrayImage;
use rebar_htr::correct::{correct_line, CorrectionConfig};
use rebar_htr::lines::to_gray;
use rebar_htr::model::{HtrModel, ModelConfig};
use rebar_htr::page::{recognize_page, HtrOptions, PageArtifacts};

fn usage() -> &'static str {
    "rebar-htr - handwritten text recognition organ

USAGE:
  rebar-htr page   --image PAGE --model-dir DIR [--beam N] [--json] [--crops-dir DIR] [--no-correct] [--no-deskew]
  rebar-htr line   --image LINE --model-dir DIR [--beam N] [--json]
  rebar-htr batch  --manifest JSONL --out JSONL --model-dir DIR [--beam N] [--no-correct] [--limit K]
  rebar-htr correct --input JSONL --out JSONL [--lexicon FILE]
  rebar-htr detect --image PAGE [--json]
  rebar-htr inspect --model-dir DIR
  rebar-htr version

The model dir holds onnx/encoder_model.onnx, onnx/decoder_model.onnx and
tokenizer.json (TrOCR-small handwriting export). REBAR_HTR_MODEL_DIR is used
when --model-dir is omitted."
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn model_dir(args: &[String]) -> Result<PathBuf, String> {
    arg_value(args, "--model-dir")
        .or_else(|| std::env::var("REBAR_HTR_MODEL_DIR").ok())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| "no model dir: pass --model-dir or set REBAR_HTR_MODEL_DIR".to_string())
}

fn load_model(args: &[String]) -> Result<(HtrModel, HtrOptions), String> {
    let dir = model_dir(args)?;
    let cfg = ModelConfig::from_dir(&dir);
    if !cfg.is_complete() {
        return Err(format!(
            "model dir {} is missing onnx/encoder_model.onnx, onnx/decoder_model.onnx or tokenizer.json",
            dir.display()
        ));
    }
    let model = HtrModel::load(cfg).map_err(|e| format!("load model: {e}"))?;
    let mut opts = HtrOptions::default();
    if let Some(beam) = arg_value(args, "--beam").and_then(|v| v.parse().ok()) {
        opts.beam_width = beam;
    }
    if let Some(max) = arg_value(args, "--max-tokens").and_then(|v| v.parse().ok()) {
        opts.max_new_tokens = max;
    }
    if has_flag(args, "--no-correct") {
        opts.correct = false;
    }
    if has_flag(args, "--no-deskew") {
        opts.deskew = false;
    }
    if let Some(path) = arg_value(args, "--lexicon") {
        opts.correction = CorrectionConfig::default()
            .with_lexicon_file(path)
            .map_err(|e| format!("lexicon: {e}"))?;
    }
    Ok((model, opts))
}

fn read_gray(path: &str) -> Result<GrayImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("open {path}: {e}"))?;
    // Benchmarks hand us JPEG bytes under a .png name; decode by content.
    let img = image::load_from_memory(&bytes).map_err(|e| format!("decode {path}: {e}"))?;
    Ok(to_gray(&img))
}

fn run(cmd: &str, rest: &[String]) -> Result<(), String> {
    match cmd {
        "version" => {
            println!("rebar-htr {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "inspect" => {
            let dir = model_dir(rest)?;
            let cfg = ModelConfig::from_dir(&dir);
            if !cfg.is_complete() {
                return Err(format!("incomplete model dir {}", dir.display()));
            }
            let m = HtrModel::load(cfg).map_err(|e| format!("load model: {e}"))?;
            println!(
                "loaded: encoder={} decoder={} vocab={} patches={}",
                m.config.encoder_path.display(),
                m.config.decoder_path.display(),
                m.tokenizer.vocab_size(),
                m.config.patch_count()
            );
            Ok(())
        }
        "line" => {
            let image = arg_value(rest, "--image").ok_or("--image is required")?;
            let (model, opts) = load_model(rest)?;
            let gray = read_gray(&image)?;
            let (text, confidence) = model
                .recognize_line(&gray)
                .map_err(|e| format!("recognize: {e}"))?;
            let corrected = correct_line(&text, confidence, &opts.correction);
            if has_flag(rest, "--json") {
                let out = serde_json::json!({
                    "text": corrected.text,
                    "raw_text": text,
                    "confidence": confidence,
                    "low_confidence": confidence < rebar_htr::decode::LOW_CONFIDENCE,
                    "corrections": corrected.corrections.iter().map(|c| serde_json::json!({
                        "from": c.from, "to": c.to, "reason": c.reason, "distance": c.distance
                    })).collect::<Vec<_>>(),
                });
                println!("{out}");
            } else {
                println!("{}", corrected.text);
            }
            Ok(())
        }
        "page" => {
            let image = arg_value(rest, "--image").ok_or("--image is required")?;
            let (model, opts) = load_model(rest)?;
            let gray = read_gray(&image)?;
            let artifacts = PageArtifacts {
                crops_dir: arg_value(rest, "--crops-dir").map(PathBuf::from),
            };
            let page = recognize_page(&model, &gray, &opts, &artifacts)
                .map_err(|e| format!("recognize page: {e}"))?;
            if has_flag(rest, "--json") {
                println!(
                    "{}",
                    serde_json::to_string(&page).map_err(|e| format!("json: {e}"))?
                );
            } else {
                println!("{}", page.full_text);
            }
            Ok(())
        }
        "batch" => {
            let manifest = arg_value(rest, "--manifest").ok_or("--manifest is required")?;
            let out_path = arg_value(rest, "--out").ok_or("--out is required")?;
            let limit = arg_value(rest, "--limit")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(usize::MAX);
            let (model, opts) = load_model(rest)?;
            let raw =
                std::fs::read_to_string(&manifest).map_err(|e| format!("read {manifest}: {e}"))?;
            let mut out = String::new();
            for (i, line) in raw.lines().enumerate() {
                if i >= limit {
                    break;
                }
                if line.trim().is_empty() {
                    continue;
                }
                let mut entry: serde_json::Value = serde_json::from_str(line)
                    .map_err(|e| format!("manifest line {}: {e}", i + 1))?;
                let image = entry
                    .get("image")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("manifest line {} has no image", i + 1))?
                    .to_string();
                let t0 = std::time::Instant::now();
                let gray = read_gray(&image)?;
                let (text, confidence) = model
                    .recognize_line(&gray)
                    .map_err(|e| format!("recognize {image}: {e}"))?;
                let corrected = if opts.correct {
                    correct_line(&text, confidence, &opts.correction)
                } else {
                    rebar_htr::correct::CorrectedLine {
                        text: text.clone(),
                        corrections: Vec::new(),
                        confidence,
                    }
                };
                let obj = entry
                    .as_object_mut()
                    .ok_or("manifest entry is not an object")?;
                obj.insert("htr_text".into(), serde_json::json!(corrected.text));
                obj.insert("htr_raw".into(), serde_json::json!(text));
                obj.insert("htr_confidence".into(), serde_json::json!(confidence));
                obj.insert(
                    "htr_low_confidence".into(),
                    serde_json::json!(confidence < rebar_htr::decode::LOW_CONFIDENCE),
                );
                obj.insert(
                    "htr_corrections".into(),
                    serde_json::json!(corrected
                        .corrections
                        .iter()
                        .map(|c| serde_json::json!({
                            "from": c.from, "to": c.to, "reason": c.reason, "distance": c.distance
                        }))
                        .collect::<Vec<_>>()),
                );
                obj.insert(
                    "htr_ms".into(),
                    serde_json::json!(t0.elapsed().as_secs_f64() * 1000.0),
                );
                out.push_str(&entry.to_string());
                out.push('\n');
            }
            std::fs::write(&out_path, out).map_err(|e| format!("write {out_path}: {e}"))?;
            Ok(())
        }
        "correct" => {
            let input = arg_value(rest, "--input").ok_or("--input is required")?;
            let out_path = arg_value(rest, "--out").ok_or("--out is required")?;
            let mut cfg = CorrectionConfig::default();
            if let Some(path) = arg_value(rest, "--lexicon") {
                cfg = cfg
                    .with_lexicon_file(path)
                    .map_err(|e| format!("lexicon: {e}"))?;
            }
            let raw = std::fs::read_to_string(&input).map_err(|e| format!("read {input}: {e}"))?;
            let mut out = String::new();
            for (i, line) in raw.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let mut entry: serde_json::Value =
                    serde_json::from_str(line).map_err(|e| format!("input line {}: {e}", i + 1))?;
                let text = entry
                    .get("htr_raw")
                    .or_else(|| entry.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let conf = entry
                    .get("htr_confidence")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let corrected = correct_line(&text, conf, &cfg);
                let obj = entry
                    .as_object_mut()
                    .ok_or("input entry is not an object")?;
                obj.insert("htr_corrected".into(), serde_json::json!(corrected.text));
                obj.insert(
                    "htr_corrections".into(),
                    serde_json::json!(corrected
                        .corrections
                        .iter()
                        .map(|c| serde_json::json!({
                            "from": c.from, "to": c.to, "reason": c.reason, "distance": c.distance
                        }))
                        .collect::<Vec<_>>()),
                );
                out.push_str(&entry.to_string());
                out.push('\n');
            }
            std::fs::write(&out_path, out).map_err(|e| format!("write {out_path}: {e}"))?;
            Ok(())
        }
        "detect" => {
            let image = arg_value(rest, "--image").ok_or("--image is required")?;
            let gray = read_gray(&image)?;
            let boxes = rebar_htr::lines::detect_lines(&gray);
            if has_flag(rest, "--json") {
                let out: Vec<serde_json::Value> = boxes
                    .iter()
                    .map(|b| {
                        serde_json::json!({
                            "bbox": [b.x, b.y, b.w, b.h],
                            "ink_fraction": b.ink_fraction,
                        })
                    })
                    .collect();
                println!("{}", serde_json::json!({ "lines": out }));
            } else {
                for b in boxes {
                    println!("{}\t{}\t{}\t{}", b.x, b.y, b.w, b.h);
                }
            }
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };
    match run(cmd, &args[1..]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rebar-htr: {e}");
            ExitCode::from(1)
        }
    }
}
