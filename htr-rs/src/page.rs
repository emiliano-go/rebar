//! Page orchestration: detect lines, crop/deskew, recognize, correct, merge.

use std::time::Instant;

use image::GrayImage;
use serde::Serialize;
use tract_onnx::prelude::TractResult;

use crate::correct::{correct_line, Correction, CorrectionConfig};
use crate::decode::{beam_decode, DecodedLine};
use crate::lines::{crop_line, detect_lines, estimate_skew_with_mask, ink_mask, LineBox};
use crate::model::HtrModel;

/// Knobs for one page.
#[derive(Debug, Clone)]
pub struct HtrOptions {
    pub beam_width: usize,
    pub max_new_tokens: usize,
    pub deskew: bool,
    pub correct: bool,
    pub correction: CorrectionConfig,
    /// Minimum line height in pixels; thinner boxes are noise.
    pub min_line_height: u32,
}

impl Default for HtrOptions {
    fn default() -> Self {
        Self {
            beam_width: 1,
            max_new_tokens: 48,
            deskew: true,
            correct: true,
            correction: CorrectionConfig::default(),
            min_line_height: 6,
        }
    }
}

/// One recognized line, in page coordinates.
#[derive(Debug, Clone, Serialize)]
pub struct HtrLine {
    /// Corrected text.
    pub text: String,
    /// Raw recognizer text before correction.
    pub raw_text: String,
    pub confidence: f32,
    pub low_confidence: bool,
    /// x, y, w, h of the detected line box.
    pub bbox: [u32; 4],
    pub skew_deg: f32,
    pub token_count: usize,
    pub corrections: Vec<CorrectionRecord>,
    pub latency_ms: f64,
}

/// Serializable correction record.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CorrectionRecord {
    pub from: String,
    pub to: String,
    pub reason: String,
    pub distance: f32,
}

impl From<&Correction> for CorrectionRecord {
    fn from(c: &Correction) -> Self {
        Self {
            from: c.from.clone(),
            to: c.to.clone(),
            reason: c.reason.to_string(),
            distance: c.distance,
        }
    }
}

/// A whole page's recognition result.
#[derive(Debug, Clone, Serialize)]
pub struct HtrPage {
    pub lines: Vec<HtrLine>,
    pub full_text: String,
    pub mean_confidence: f32,
    pub low_confidence_lines: Vec<usize>,
    pub line_count: usize,
    pub latency_ms: f64,
}

/// Options controlling what the CLI writes next to the JSON.
#[derive(Debug, Clone, Default)]
pub struct PageArtifacts {
    /// When set, each line crop is written here as `line_0000.png`.
    pub crops_dir: Option<std::path::PathBuf>,
}

fn recognize_one(
    model: &HtrModel,
    gray: &GrayImage,
    mask: &[bool],
    line: &LineBox,
    opts: &HtrOptions,
) -> TractResult<(DecodedLine, Vec<u8>, u32, u32)> {
    let skew = if opts.deskew {
        estimate_skew_with_mask(gray, mask, line)
    } else {
        0.0
    };
    let crop = crop_line(gray, line, skew);
    let patches = model.config.patch_count();
    let enc = model.encode(&crop_gray(&crop))?;
    let decoded = beam_decode(
        model,
        &enc,
        patches,
        opts.max_new_tokens,
        opts.beam_width,
        model.config.length_penalty,
    )?;
    Ok((decoded, crop.pixels, crop.width, crop.height))
}

fn crop_gray(crop: &crate::lines::LineCrop) -> GrayImage {
    GrayImage::from_raw(crop.width, crop.height, crop.pixels.clone())
        .unwrap_or_else(|| GrayImage::new(crop.width, crop.height))
}

/// Recognize every text line on a page.
pub fn recognize_page(
    model: &HtrModel,
    gray: &GrayImage,
    opts: &HtrOptions,
    artifacts: &PageArtifacts,
) -> TractResult<HtrPage> {
    let t0 = Instant::now();
    let mut boxes = detect_lines(gray);
    boxes.retain(|b| b.h >= opts.min_line_height);
    // One ink mask per page, shared by every line's deskew estimate.
    let mask = ink_mask(gray);
    if let Some(dir) = &artifacts.crops_dir {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut lines = Vec::new();
    for (idx, b) in boxes.iter().enumerate() {
        let t_line = Instant::now();
        let (decoded, pixels, cw, ch) = recognize_one(model, gray, &mask, b, opts)?;
        if let Some(dir) = &artifacts.crops_dir {
            let path = dir.join(format!("line_{idx:04}.png"));
            if let Some(img) = image::GrayImage::from_raw(cw, ch, pixels) {
                let _ = img.save(&path);
            }
        }
        let corrected = if opts.correct {
            correct_line(&decoded.text, decoded.confidence, &opts.correction)
        } else {
            crate::correct::CorrectedLine {
                text: decoded.text.clone(),
                corrections: Vec::new(),
                confidence: decoded.confidence,
            }
        };
        lines.push(HtrLine {
            text: corrected.text,
            raw_text: decoded.text,
            confidence: decoded.confidence,
            low_confidence: decoded.low_confidence,
            bbox: [b.x, b.y, b.w, b.h],
            skew_deg: b.skew_deg,
            token_count: decoded.token_ids.len(),
            corrections: corrected.corrections.iter().map(Into::into).collect(),
            latency_ms: t_line.elapsed().as_secs_f64() * 1000.0,
        });
    }
    let merged = merge_page_lines(&lines);
    let low: Vec<usize> = merged
        .iter()
        .enumerate()
        .filter(|(_, l)| l.low_confidence)
        .map(|(i, _)| i)
        .collect();
    let mean_confidence = if merged.is_empty() {
        0.0
    } else {
        merged.iter().map(|l| l.confidence).sum::<f32>() / merged.len() as f32
    };
    let full_text = merged
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(HtrPage {
        line_count: merged.len(),
        lines: merged,
        full_text,
        mean_confidence,
        low_confidence_lines: low,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Merge line fragments that belong to the same physical row.
///
/// Detection can split one line into two boxes when a wide gap or a tall
/// ascender separates them. Two boxes are merged when their vertical centres
/// are within half the shorter height and their horizontal gap is smaller
/// than two line heights. The result keeps reading order (top to bottom,
/// left to right) and joins fragments with a space.
pub fn merge_page_lines(lines: &[HtrLine]) -> Vec<HtrLine> {
    if lines.len() <= 1 {
        return lines.to_vec();
    }
    let mut sorted: Vec<HtrLine> = lines.to_vec();
    sorted.sort_by_key(|l| (l.bbox[1], l.bbox[0]));
    let mut rows: Vec<Vec<HtrLine>> = Vec::new();
    for line in sorted {
        let (y, h) = (line.bbox[1] as f32, line.bbox[3].max(1) as f32);
        match rows.last_mut() {
            Some(row) => {
                let r0 = &row[0];
                let ry = r0.bbox[1] as f32;
                let rh = r0.bbox[3].max(1) as f32;
                let cy = y + h / 2.0;
                let rcy = ry + rh / 2.0;
                let same_row = (cy - rcy).abs() <= rh.min(h) / 2.0;
                if same_row {
                    row.push(line);
                } else {
                    rows.push(vec![line]);
                }
            }
            None => rows.push(vec![line]),
        }
    }
    let mut out = Vec::new();
    for mut row in rows {
        row.sort_by_key(|l| l.bbox[0]);
        let mut base = row.remove(0);
        for frag in row {
            let gap = frag.bbox[0].saturating_sub(base.bbox[0] + base.bbox[2]);
            let h = base.bbox[3].max(1);
            if gap <= 3 * h {
                base.text = format!("{} {}", base.text, frag.text).trim().to_string();
                base.raw_text = format!("{} {}", base.raw_text, frag.raw_text)
                    .trim()
                    .to_string();
                base.token_count += frag.token_count;
                base.confidence = (base.confidence + frag.confidence) / 2.0;
                base.low_confidence = base.low_confidence || frag.low_confidence;
                let x1 = (base.bbox[0] + base.bbox[2]).max(frag.bbox[0] + frag.bbox[2]);
                let y1 = (base.bbox[1] + base.bbox[3]).max(frag.bbox[1] + frag.bbox[3]);
                base.bbox[2] = x1 - base.bbox[0];
                base.bbox[3] = y1 - base.bbox[1];
                base.corrections.extend(frag.corrections);
                base.latency_ms += frag.latency_ms;
            } else {
                out.push(base);
                base = frag;
            }
        }
        out.push(base);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, x: u32, y: u32, w: u32, h: u32) -> HtrLine {
        HtrLine {
            text: text.into(),
            raw_text: text.into(),
            confidence: 0.9,
            low_confidence: false,
            bbox: [x, y, w, h],
            skew_deg: 0.0,
            token_count: 1,
            corrections: Vec::new(),
            latency_ms: 0.0,
        }
    }

    #[test]
    fn merges_fragments_on_the_same_row() {
        let merged =
            merge_page_lines(&[line("total", 10, 10, 40, 12), line("42.00", 60, 11, 30, 12)]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "total 42.00");
    }

    #[test]
    fn keeps_separate_rows_apart() {
        let merged = merge_page_lines(&[
            line("first", 10, 10, 40, 12),
            line("second", 10, 40, 40, 12),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].text, "first");
        assert_eq!(merged[1].text, "second");
    }

    #[test]
    fn orders_left_to_right_within_a_row() {
        let merged =
            merge_page_lines(&[line("world", 80, 10, 40, 12), line("hello", 10, 10, 40, 12)]);
        assert_eq!(merged[0].text, "hello world");
    }

    #[test]
    fn a_wide_gap_is_not_merged() {
        let merged = merge_page_lines(&[
            line("left column", 10, 10, 40, 12),
            line("right column", 300, 10, 40, 12),
        ]);
        assert_eq!(merged.len(), 2);
    }
}
