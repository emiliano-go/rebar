//! Text-line detection, cropping and deskew on a page image.
//!
//! A page is binarized with an adaptive threshold, connected components are
//! filtered to ink-sized blobs, and blobs are grouped into lines by vertical
//! overlap. Each line box is padded, cropped, and deskewed by choosing the
//! angle that minimizes the horizontal projection variance of its ink.

use image::GrayImage;

/// One detected text line in page coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct LineBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Estimated skew of the line in degrees (positive = counter-clockwise).
    pub skew_deg: f32,
    /// Fraction of the line box covered by ink. Handwriting is sparse; a
    /// photographic region is dense.
    pub ink_fraction: f32,
}

/// A cropped, deskewed line ready for the recognition model.
#[derive(Debug, Clone)]
pub struct LineCrop {
    pub line: LineBox,
    /// Grayscale pixels, dark ink on light background.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub fn to_gray(img: &image::DynamicImage) -> GrayImage {
    img.to_luma8()
}

/// Otsu threshold on the grayscale histogram.
pub fn otsu_threshold(gray: &GrayImage) -> u8 {
    let mut hist = [0u64; 256];
    for px in gray.pixels() {
        hist[px.0[0] as usize] += 1;
    }
    let total: u64 = gray.width() as u64 * gray.height() as u64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let mut sum_b = 0.0f64;
    let mut w_b = 0u64;
    let mut best = 0u8;
    let mut best_var = -1.0f64;
    for t in 0..256usize {
        w_b += hist[t];
        if w_b == 0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0 {
            break;
        }
        sum_b += t as f64 * hist[t] as f64;
        let m_b = sum_b / w_b as f64;
        let m_f = (sum_all - sum_b) / w_f as f64;
        let var = w_b as f64 * w_f as f64 * (m_b - m_f) * (m_b - m_f);
        if var > best_var {
            best_var = var;
            best = t as u8;
        }
    }
    best
}

/// True when the page is light text on a dark background, judged by the
/// median of its border pixels.
pub fn needs_invert(gray: &GrayImage) -> bool {
    let (w, h) = (gray.width(), gray.height());
    if w == 0 || h == 0 {
        return false;
    }
    let mut border: Vec<u8> = Vec::new();
    for x in 0..w {
        border.push(gray.get_pixel(x, 0).0[0]);
        border.push(gray.get_pixel(x, h - 1).0[0]);
    }
    for y in 0..h {
        border.push(gray.get_pixel(0, y).0[0]);
        border.push(gray.get_pixel(w - 1, y).0[0]);
    }
    border.sort_unstable();
    border[border.len() / 2] < 128
}

/// Ink mask: true where the pixel belongs to the text class.
///
/// A global Otsu cut reads a large shaded region as ink and loses thin
/// handwriting next to it, so the mask uses Sauvola's local threshold: a
/// pixel is ink when it is darker than its neighbourhood mean scaled by the
/// local contrast. On uniform paper or a uniform dark band the local standard
/// deviation is small and nothing is marked; on a stroke the window mixes ink
/// and paper and the stroke is marked. Light-on-dark pages are inverted first.
pub fn ink_mask(gray: &GrayImage) -> Vec<bool> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let invert = needs_invert(gray);
    let vals: Vec<f64> = gray
        .pixels()
        .map(|p| {
            if invert {
                255.0 - p.0[0] as f64
            } else {
                p.0[0] as f64
            }
        })
        .collect();
    // Integral images of value and value^2 for O(1) window mean/variance.
    let mut ii = vec![0f64; (w + 1) * (h + 1)];
    let mut ii2 = vec![0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let v = vals[y * w + x];
            let idx = (y + 1) * (w + 1) + x + 1;
            ii[idx] = v + ii[idx - 1] + ii[idx - w - 1] - ii[idx - w - 2];
            ii2[idx] = v * v + ii2[idx - 1] + ii2[idx - w - 1] - ii2[idx - w - 2];
        }
    }
    let win = 25usize.min(w.max(3)).min(h.max(3)) | 1;
    let half = win / 2;
    let k = 0.2f64;
    let r = 128.0f64;
    let mut mask = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(half);
        let y1 = (y + half + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(half);
            let x1 = (x + half + 1).min(w);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let a = |ii: &[f64]| {
                ii[y1 * (w + 1) + x1] - ii[y0 * (w + 1) + x1] - ii[y1 * (w + 1) + x0]
                    + ii[y0 * (w + 1) + x0]
            };
            let mean = a(&ii) / area;
            let var = (a(&ii2) / area - mean * mean).max(0.0);
            let std = var.sqrt();
            let t = mean * (1.0 + k * (std / r - 1.0));
            mask[y * w + x] = vals[y * w + x] < t;
        }
    }
    mask
}

#[derive(Debug, Clone, Copy)]
struct Blob {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    area: u32,
}

/// Connected components (8-connectivity) of the ink mask, filtered to
/// plausible glyph blobs.
fn components(mask: &[bool], w: u32, h: u32) -> Vec<Blob> {
    let mut seen = vec![false; mask.len()];
    let mut out = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1, mut area) = (u32::MAX, u32::MAX, 0, 0, 0u32);
        while let Some(idx) = stack.pop() {
            let x = (idx as u32) % w;
            let y = (idx as u32) / w;
            area += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let nidx = ny as usize * w as usize + nx as usize;
                    if mask[nidx] && !seen[nidx] {
                        seen[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }
        }
        out.push(Blob {
            x0,
            y0,
            x1,
            y1,
            area,
        });
    }
    out
}

/// Detect text lines on a page.
///
/// Components that are noise (a single speck, a full-page border) are dropped;
/// the rest are clustered by vertical overlap and left-to-right order. Returns
/// boxes in reading order, top to bottom.
pub fn detect_lines(gray: &GrayImage) -> Vec<LineBox> {
    let (w, h) = (gray.width(), gray.height());
    let mask = ink_mask(gray);
    let mut blobs = components(&mask, w, h);
    let page_area = (w as u64 * h as u64).max(1);
    blobs.retain(|b| {
        let bw = b.x1 - b.x0 + 1;
        let bh = b.y1 - b.y0 + 1;
        let area = b.area as u64;
        // Drop specks and near-page-sized frames.
        let frame = bw * 100 >= w * 95 && bh * 100 >= h * 95;
        area >= 2 && bw <= w && bh <= h && !frame && area * 100 < page_area * 60 && bh >= 2
    });
    // Background bands and photo regions survive the geometric filter but are
    // far taller/coarser than glyphs. Scale the filter to the page's own
    // median component instead of a fixed pixel size.
    if blobs.len() >= 5 {
        let mut heights: Vec<u32> = blobs.iter().map(|b| b.y1 - b.y0 + 1).collect();
        heights.sort_unstable();
        let median_h = heights[heights.len() / 2].max(4);
        let mut areas: Vec<u32> = blobs.iter().map(|b| b.area).collect();
        areas.sort_unstable();
        let median_area = areas[areas.len() / 2].max(4);
        blobs.retain(|b| {
            let bh = b.y1 - b.y0 + 1;
            bh <= median_h * 5 && b.area <= median_area * 80
        });
        if std::env::var("HTR_DEBUG").is_ok() {
            eprintln!("[htr] blobs after size filter: {} (median_h {median_h}, median_area {median_area})", blobs.len());
        }
    }
    if blobs.is_empty() {
        return Vec::new();
    }
    blobs.sort_by_key(|b| (b.y0, b.x0));

    // Greedy agglomeration by vertical overlap; a component joins a cluster
    // when its vertical span overlaps at least half of the shorter span.
    #[derive(Clone)]
    struct Cluster {
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
        members: Vec<usize>,
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    for (bi, b) in blobs.iter().enumerate() {
        let bh = (b.y1 - b.y0 + 1) as i64;
        let mut best: Option<(usize, i64)> = None;
        for (ci, c) in clusters.iter().enumerate() {
            let overlap = (b.y1.min(c.y1) as i64 - b.y0.max(c.y0) as i64 + 1).max(0);
            let ch = (c.y1 - c.y0 + 1) as i64;
            let min_h = bh.min(ch).max(1);
            if overlap * 2 >= min_h {
                // Vertical centre distance breaks ties between two lines that
                // both overlap a descender cluster.
                let d = ((b.y0 + b.y1) as i64 - (c.y0 + c.y1) as i64).abs();
                if best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((ci, d));
                }
            }
        }
        match best {
            Some((ci, _)) => {
                let c = &mut clusters[ci];
                c.x0 = c.x0.min(b.x0);
                c.y0 = c.y0.min(b.y0);
                c.x1 = c.x1.max(b.x1);
                c.y1 = c.y1.max(b.y1);
                c.members.push(bi);
            }
            None => clusters.push(Cluster {
                x0: b.x0,
                y0: b.y0,
                x1: b.x1,
                y1: b.y1,
                members: vec![bi],
            }),
        }
    }

    // Merge clusters that ended up on the same baseline (a line broken by a
    // wide word gap becomes two clusters with the same vertical span).
    let clusters_len = clusters.len();
    clusters.sort_by_key(|c| (c.y0, c.x0));
    let mut merged: Vec<Cluster> = Vec::new();
    for c in clusters {
        let ch = (c.y1 - c.y0 + 1) as i64;
        let mut joined = false;
        for m in merged.iter_mut() {
            let mh = (m.y1 - m.y0 + 1) as i64;
            let overlap = (c.y1.min(m.y1) as i64 - c.y0.max(m.y0) as i64 + 1).max(0);
            let min_h = ch.min(mh).max(1);
            let gap_x = if c.x0 > m.x1 {
                c.x0 - m.x1
            } else if m.x0 > c.x1 {
                m.x0 - c.x1
            } else {
                0
            };
            if overlap * 2 >= min_h && gap_x <= (3 * min_h) as u32 {
                m.x0 = m.x0.min(c.x0);
                m.y0 = m.y0.min(c.y0);
                m.x1 = m.x1.max(c.x1);
                m.y1 = m.y1.max(c.y1);
                m.members.extend(c.members.iter().copied());
                joined = true;
                break;
            }
        }
        if !joined {
            merged.push(c);
        }
    }

    // Sanity filter: a line is wider than tall, has enough members or area,
    // and is not a page-wide rule.
    let mut out = Vec::new();
    let merged_len = merged.len();
    for c in merged {
        let cw = c.x1 - c.x0 + 1;
        let ch = c.y1 - c.y0 + 1;
        if ch < 4 || cw < 4 || cw > w {
            continue;
        }
        if ch > h {
            continue;
        }
        if c.members.len() < 2 && (cw < 12 || ch < 8) {
            continue;
        }
        let area = cw as u64 * ch as u64;
        let ink = c.members.iter().map(|&i| blobs[i].area as u64).sum::<u64>();
        let ink_fraction = ink as f64 / area.max(1) as f64;
        if ink_fraction > 0.8 {
            // A dense region is a photo or a shaded background, not text.
            continue;
        }
        out.push(LineBox {
            x: c.x0,
            y: c.y0,
            w: cw,
            h: ch,
            skew_deg: 0.0,
            ink_fraction: ink_fraction as f32,
        });
    }
    if std::env::var("HTR_DEBUG").is_ok() {
        eprintln!(
            "[htr] clusters {} -> merged {} -> kept {}",
            clusters_len,
            merged_len,
            out.len()
        );
    }
    out.sort_by_key(|b| (b.y, b.x));
    out
}

/// Estimate a line's skew in degrees by minimizing the variance of the
/// horizontal ink projection over candidate angles.
pub fn estimate_skew(gray: &GrayImage, b: &LineBox) -> f32 {
    let mask = ink_mask(gray);
    estimate_skew_with_mask(gray, &mask, b)
}

/// Same as [`estimate_skew`] but reuses a page ink mask. Recomputing the mask
/// for every line makes recognition quadratic in page size; the page pipeline
/// computes it once.
pub fn estimate_skew_with_mask(gray: &GrayImage, mask: &[bool], b: &LineBox) -> f32 {
    let x0 = b.x as i64;
    let y0 = b.y as i64;
    let w = b.w as i64;
    let h = b.h as i64;
    if w < 4 || h < 4 {
        return 0.0;
    }
    let gw = gray.width() as i64;
    let gh = gray.height() as i64;
    if mask.len() < (gw * gh) as usize {
        return 0.0;
    }
    let mut best = 0.0f32;
    let mut best_score = f64::INFINITY;
    let mut angle = -8.0f32;
    while angle <= 8.0 {
        let rad = (angle as f64).to_radians();
        let (sin, cos) = (rad.sin(), rad.cos());
        let mut profile = vec![0f64; (h + (w as f64 * sin.abs()) as i64 + 2) as usize];
        let mut ink = 0u64;
        for yy in 0..h {
            for xx in 0..w {
                let px = x0 + xx;
                let py = y0 + yy;
                if px < 0 || py < 0 || px >= gw || py >= gh {
                    continue;
                }
                if mask[py as usize * gw as usize + px as usize] {
                    let rx = xx as f64 - w as f64 / 2.0;
                    let ry = yy as f64 - h as f64 / 2.0;
                    let yrot = (-rx * sin + ry * cos + h as f64 / 2.0).round() as i64;
                    if yrot >= 0 && (yrot as usize) < profile.len() {
                        profile[yrot as usize] += 1.0;
                        ink += 1;
                    }
                }
            }
        }
        if ink < 8 {
            angle += 1.0;
            continue;
        }
        let mean = profile.iter().sum::<f64>() / profile.len() as f64;
        let var = profile.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        // Normalize by ink so a sparse line is comparable to a dense one.
        let score = var / ink as f64;
        if score < best_score {
            best_score = score;
            best = angle;
        }
        angle += 1.0;
    }
    best
}

/// Crop a line and rotate it upright. The returned image is dark-on-light
/// grayscale with a small white margin.
pub fn crop_line(gray: &GrayImage, b: &LineBox, skew_deg: f32) -> LineCrop {
    let pad = 4i64;
    let x0 = (b.x as i64 - pad).max(0);
    let y0 = (b.y as i64 - pad).max(0);
    let x1 = ((b.x + b.w) as i64 + pad).min(gray.width() as i64);
    let y1 = ((b.y + b.h) as i64 + pad).min(gray.height() as i64);
    let (cw, ch) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let rad = (skew_deg as f64).to_radians();
    let (sin, cos) = (rad.sin(), rad.cos());
    let cx = cw as f64 / 2.0;
    let cy = ch as f64 / 2.0;
    let invert = needs_invert(gray);
    let mut out = vec![255u8; (cw * ch) as usize];
    for y in 0..ch {
        for x in 0..cw {
            let rx = x as f64 - cx;
            let ry = y as f64 - cy;
            // Inverse rotation: sample the source that maps here.
            let sx = (rx * cos + ry * sin + cx).round() as i64 + x0;
            let sy = (-rx * sin + ry * cos + cy).round() as i64 + y0;
            if sx >= 0 && sy >= 0 && sx < gray.width() as i64 && sy < gray.height() as i64 {
                let v = gray.get_pixel(sx as u32, sy as u32).0[0];
                out[(y * cw + x) as usize] = if invert { 255 - v } else { v };
            }
        }
    }
    LineCrop {
        line: LineBox { skew_deg, ..*b },
        pixels: out,
        width: cw,
        height: ch,
    }
}

/// Pad a crop to a square, white canvas (the recognizer expects 384x384).
pub fn square_pad(crop: &LineCrop) -> (Vec<u8>, u32, u32) {
    let side = crop.width.max(crop.height);
    let mut out = vec![255u8; (side * side) as usize];
    let ox = (side - crop.width) / 2;
    let oy = (side - crop.height) / 2;
    for y in 0..crop.height {
        for x in 0..crop.width {
            out[((y + oy) * side + x + ox) as usize] = crop.pixels[(y * crop.width + x) as usize];
        }
    }
    (out, side, side)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn canvas(w: u32, h: u32) -> GrayImage {
        GrayImage::from_pixel(w, h, Luma([255]))
    }

    fn draw_rect(img: &mut GrayImage, x: u32, y: u32, w: u32, h: u32) {
        for yy in y..(y + h).min(img.height()) {
            for xx in x..(x + w).min(img.width()) {
                img.put_pixel(xx, yy, Luma([0]));
            }
        }
    }

    #[test]
    fn otsu_splits_bimodal_ink() {
        let mut img = canvas(64, 64);
        draw_rect(&mut img, 10, 10, 20, 20);
        let t = otsu_threshold(&img);
        // A pure black/white image puts the optimum at 0: the ink class is
        // exactly the black pixels.
        assert!(t < 255, "threshold {t}");
        let mask = ink_mask(&img);
        assert!(mask.iter().filter(|&&m| m).count() >= 400);
    }

    #[test]
    fn detects_two_separated_lines() {
        let mut img = canvas(320, 160);
        for x in (20..280).step_by(6) {
            draw_rect(&mut img, x, 30, 3, 18);
            draw_rect(&mut img, x, 100, 3, 18);
        }
        let lines = detect_lines(&img);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].y < lines[1].y);
        assert!(lines.iter().all(|l| l.w > 200));
    }

    #[test]
    fn deskew_estimates_a_known_rotation() {
        // Draw a line of bars on a slanted baseline (about +6 degrees).
        let mut img = canvas(400, 300);
        for i in 0..40u32 {
            let x = 20 + i * 9;
            let y = 120 + (i as f32 * 9.0 * 0.105).round() as u32; // tan(6deg)
            draw_rect(&mut img, x, y, 3, 22);
        }
        let lines = detect_lines(&img);
        assert!(!lines.is_empty());
        let est = estimate_skew(&img, &lines[0]);
        assert!(est.abs() >= 3.0, "estimated {est}");
        // Sharing one page mask must give exactly the same estimate.
        let shared = estimate_skew_with_mask(&img, &ink_mask(&img), &lines[0]);
        assert_eq!(est, shared);
    }

    #[test]
    fn square_pad_centers_the_crop() {
        let crop = LineCrop {
            line: LineBox {
                x: 0,
                y: 0,
                w: 10,
                h: 4,
                skew_deg: 0.0,
                ink_fraction: 0.1,
            },
            pixels: vec![0u8; 40],
            width: 10,
            height: 4,
        };
        let (px, w, h) = square_pad(&crop);
        assert_eq!((w, h), (10, 10));
        assert_eq!(px.len(), 100);
        assert_eq!(px[30], 0); // first row of the crop
        assert_eq!(px[0], 255); // top padding
    }

    #[test]
    fn light_text_on_dark_background_is_ink() {
        let mut img = image::GrayImage::from_pixel(40, 20, Luma([20]));
        draw_rect(&mut img, 8, 6, 12, 8);
        // draw_rect paints black; paint the glyph white instead.
        for y in 6..14 {
            for x in 8..20 {
                img.put_pixel(x, y, Luma([240]));
            }
        }
        assert!(needs_invert(&img));
        let mask = ink_mask(&img);
        assert!(mask.iter().filter(|&&m| m).count() >= 90);
    }
}
