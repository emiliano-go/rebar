//! Chart geometry organ: pixels + OCR boxes in, grounded chart points out.
//!
//! The chart reader used to pair OCR numbers with nearby text, which knows
//! nothing about where the plot frame, the bars or the legend are. This module
//! reads the picture instead: preprocess (crop, deskew, scale), find the axis
//! lines and ticks, cluster the plot colours, recover bar/line/pie geometry,
//! calibrate pixels to values through the tick labels, pair every mark with
//! the OCR label it belongs to, and answer the numeric question from those
//! grounded points.
//!
//! Everything here is deterministic geometry and arithmetic - no model, no
//! benchmark-specific rules. The Python side passes a decoded RGB buffer and
//! Tesseract word boxes; the JSON result is consumed by
//! `organ.visual_chart_geom`, with the old OCR-text pairing kept as fallback.
//!
//! Rust owns the pixels because the loops are per-pixel and per-column; the
//! FFI boundary is one JSON document per image (see `rb_chart_analyze`).

use serde_json::{json, Value};
use std::time::Instant;

// ---------------------------------------------------------------------------
// small value types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    fn w(&self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }

    fn h(&self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }

    fn shrink(&self, m: f64) -> Rect {
        Rect { x0: self.x0 + m, y0: self.y0 + m, x1: self.x1 - m, y1: self.y1 - m }
    }
}

#[derive(Clone, Debug)]
pub struct OcrToken {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub conf: f64,
}

impl OcrToken {
    fn cy(&self) -> f64 {
        self.y + self.h / 2.0
    }

    fn x1(&self) -> f64 {
        self.x + self.w
    }

    fn y1(&self) -> f64 {
        self.y + self.h
    }
}

/// One OCR phrase: adjacent words on one baseline merged into a label.
#[derive(Clone, Debug)]
struct Phrase {
    text: String,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl From<Phrase> for Rect {
    fn from(p: Phrase) -> Rect {
        Rect { x0: p.x0, y0: p.y0, x1: p.x1, y1: p.y1 }
    }
}

impl Phrase {
    fn cx(&self) -> f64 {
        (self.x0 + self.x1) / 2.0
    }

    fn cy(&self) -> f64 {
        (self.y0 + self.y1) / 2.0
    }
}

// ---------------------------------------------------------------------------
// image buffer
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Img {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Img {
    fn from_rgb(rgb: &[u8], w: usize, h: usize) -> Img {
        Img { w, h, rgb: rgb.to_vec() }
    }

    fn blank(w: usize, h: usize, c: [u8; 3]) -> Img {
        let mut rgb = vec![0u8; w * h * 3];
        for i in 0..w * h {
            rgb[i * 3] = c[0];
            rgb[i * 3 + 1] = c[1];
            rgb[i * 3 + 2] = c[2];
        }
        Img { w, h, rgb }
    }

    #[inline]
    fn px(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }

    /// Box-average downscale. Only ever shrinks.
    fn resize(&self, nw: usize, nh: usize) -> Img {
        if nw >= self.w && nh >= self.h {
            return self.clone();
        }
        let mut out = Img::blank(nw, nh, [255, 255, 255]);
        for oy in 0..nh {
            let sy0 = oy * self.h / nh;
            let sy1 = (((oy + 1) * self.h + nh - 1) / nh).min(self.h);
            for ox in 0..nw {
                let sx0 = ox * self.w / nw;
                let sx1 = (((ox + 1) * self.w + nw - 1) / nw).min(self.w);
                let mut acc = [0u64; 3];
                let mut n = 0u64;
                for y in sy0..sy1 {
                    for x in sx0..sx1 {
                        let p = self.px(x, y);
                        acc[0] += p[0] as u64;
                        acc[1] += p[1] as u64;
                        acc[2] += p[2] as u64;
                        n += 1;
                    }
                }
                let n = n.max(1);
                let o = (oy * nw + ox) * 3;
                out.rgb[o] = (acc[0] / n) as u8;
                out.rgb[o + 1] = (acc[1] / n) as u8;
                out.rgb[o + 2] = (acc[2] / n) as u8;
            }
        }
        out
    }

    /// Bilinear rotation around the image centre (used only for small
    /// deskew corrections).
    fn rotate(&self, phi: f64) -> Img {
        let (c, s) = (phi.cos(), phi.sin());
        let cx = self.w as f64 / 2.0;
        let cy = self.h as f64 / 2.0;
        let mut out = Img::blank(self.w, self.h, [255, 255, 255]);
        for y in 0..self.h {
            for x in 0..self.w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                // inverse of the rotation we apply to the content
                let sx = cx + c * dx + s * dy;
                let sy = cy - s * dx + c * dy;
                let o = (y * self.w + x) * 3;
                if sx < 0.0 || sy < 0.0 || sx > (self.w - 1) as f64 || sy > (self.h - 1) as f64 {
                    out.rgb[o] = 255;
                    out.rgb[o + 1] = 255;
                    out.rgb[o + 2] = 255;
                    continue;
                }
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = (x0 + 1).min(self.w - 1);
                let y1 = (y0 + 1).min(self.h - 1);
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;
                for ch in 0..3 {
                    let p00 = self.px(x0, y0)[ch] as f64;
                    let p10 = self.px(x1, y0)[ch] as f64;
                    let p01 = self.px(x0, y1)[ch] as f64;
                    let p11 = self.px(x1, y1)[ch] as f64;
                    let v = (p00 * (1.0 - fx) + p10 * fx) * (1.0 - fy)
                        + (p01 * (1.0 - fx) + p11 * fx) * fy;
                    out.rgb[o + ch] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// preprocessing: crop, scale, deskew
// ---------------------------------------------------------------------------

/// Median colour of the one-pixel border, the page background.
fn border_bg(img: &Img) -> [f64; 3] {
    let mut vals: Vec<[u8; 3]> = Vec::new();
    for x in 0..img.w {
        vals.push(img.px(x, 0));
        vals.push(img.px(x, img.h - 1));
    }
    for y in 0..img.h {
        vals.push(img.px(0, y));
        vals.push(img.px(img.w - 1, y));
    }
    let median = |ch: usize| -> f64 {
        let mut v: Vec<u8> = vals.iter().map(|p| p[ch]).collect();
        v.sort_unstable();
        v[v.len() / 2] as f64
    };
    [median(0), median(1), median(2)]
}

fn color_dist(a: [u8; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] as f64 - b[0];
    let dg = a[1] as f64 - b[1];
    let db = a[2] as f64 - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

/// Crop to the content bounding box, keeping a margin. Returns the cropped
/// image and the (x, y) offset in the old coordinate system.
fn crop_content(img: &Img, bg: [f64; 3], words: &[OcrToken]) -> (Img, f64, f64) {
    let mut row_hit = vec![0u32; img.h];
    let mut col_hit = vec![0u32; img.w];
    for y in 0..img.h {
        for x in 0..img.w {
            if color_dist(img.px(x, y), bg) > 28.0 {
                row_hit[y] += 1;
                col_hit[x] += 1;
            }
        }
    }
    let row_min = (img.w as f64 * 0.002).max(1.0) as u32;
    let col_min = (img.h as f64 * 0.002).max(1.0) as u32;
    let mut y0 = row_hit.iter().position(|&v| v >= row_min).unwrap_or(0);
    let mut y1 = row_hit.iter().rposition(|&v| v >= row_min).unwrap_or(img.h - 1);
    let mut x0 = col_hit.iter().position(|&v| v >= col_min).unwrap_or(0);
    let mut x1 = col_hit.iter().rposition(|&v| v >= col_min).unwrap_or(img.w - 1);
    // OCR words are content too: an axis label just below the drawn frame
    // must survive the crop or the geometry loses the categories.
    for wd in words {
        x0 = x0.min(wd.x.max(0.0) as usize);
        y0 = y0.min(wd.y.max(0.0) as usize);
        x1 = x1.max((wd.x1().min(img.w as f64 - 1.0)).max(0.0) as usize);
        y1 = y1.max((wd.y1().min(img.h as f64 - 1.0)).max(0.0) as usize);
    }
    // Do not crop more than a quarter of a dimension away: a chart whose only
    // content is a thin frame still needs its whitespace for context.
    let mx = ((x1 - x0 + 1) as f64 * 0.01).ceil() as usize;
    let my = ((y1 - y0 + 1) as f64 * 0.01).ceil() as usize;
    let cx0 = x0.saturating_sub(mx);
    let cx1 = (x1 + mx).min(img.w - 1);
    let cy0 = y0.saturating_sub(my);
    let cy1 = (y1 + my).min(img.h - 1);
    if cx1 <= cx0 + 8 || cy1 <= cy0 + 8 {
        return (img.clone(), 0.0, 0.0);
    }
    let nw = cx1 - cx0 + 1;
    let nh = cy1 - cy0 + 1;
    let mut out = Img::blank(nw, nh, [255, 255, 255]);
    for y in 0..nh {
        for x in 0..nw {
            let p = img.px(cx0 + x, cy0 + y);
            let o = (y * nw + x) * 3;
            out.rgb[o] = p[0];
            out.rgb[o + 1] = p[1];
            out.rgb[o + 2] = p[2];
        }
    }
    (out, cx0 as f64, cy0 as f64)
}

/// Best deskew angle in degrees by maximizing the variance of the row
/// projection of ink under a shear. A plot's axis lines and text baselines
/// are the dominant horizontal structure, so the peak is their slope.
fn estimate_skew(img: &Img, bg: [f64; 3]) -> f64 {
    let step = (img.w / 420).max(1);
    let ink = |x: usize, y: usize| color_dist(img.px(x, y), bg) > 40.0;
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for y in (0..img.h).step_by(step) {
        for x in (0..img.w).step_by(step) {
            if !ink(x, y) {
                continue;
            }
            // Only thin horizontal structure carries the skew: axis lines,
            // text baselines, gridlines. A solid bar is a thick blob and
            // would pull the estimate towards the bar edges, so its pixels
            // are dropped (vertical thickness > 3).
            let mut thick = 1;
            for d in 1..=3 {
                if y >= d && ink(x, y - d) {
                    thick += 1;
                }
                if y + d < img.h && ink(x, y + d) {
                    thick += 1;
                }
            }
            if thick <= 3 {
                pts.push((x as f64, y as f64));
            }
        }
    }
    if pts.len() < 50 {
        return 0.0;
    }
    let cx = img.w as f64 / 2.0;
    let mut best = (0.0f64, -1.0f64);
    let mut a = -10.0f64;
    while a <= 10.0001 {
        let t = a.to_radians().tan();
        let mut hist = vec![0u32; img.h + 2];
        for &(x, y) in &pts {
            let yy = y - t * (x - cx);
            let i = (yy.round() as i64).clamp(0, img.h as i64 + 1) as usize;
            hist[i] += 1;
        }
        // normalized variance: concentration of ink on few rows
        let n = pts.len() as f64;
        let score: f64 = hist.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n;
        if score > best.1 {
            best = (a, score);
        }
        a += 0.5;
    }
    // A peak at the edge of the search range means the evidence was not a
    // baseline at all; leaving the page alone is safer than rotating it.
    if best.1 <= 0.0 || best.0.abs() > 9.0 {
        0.0
    } else {
        best.0
    }
}

fn map_word(w: &OcrToken, ox: f64, oy: f64, scale: f64, cx: f64, cy: f64,
            phi: f64) -> OcrToken {
    // crop -> scale -> rotate, the same order the image went through
    let mut x = (w.x - ox) * scale;
    let mut y = (w.y - oy) * scale;
    let mut ww = w.w * scale;
    let mut hh = w.h * scale;
    if phi.abs() > 1e-9 {
        let (c, s) = (phi.cos(), phi.sin());
        let wcx = x + ww / 2.0 - cx;
        let wcy = y + hh / 2.0 - cy;
        let nx = cx + c * wcx - s * wcy;
        let ny = cy + s * wcx + c * wcy;
        x = nx - ww / 2.0;
        y = ny - hh / 2.0;
        // a rotated box's axis-aligned hull grows slightly
        let grow = phi.abs().tan() * hh.max(ww) * 0.5;
        ww += grow;
        hh += grow;
    }
    OcrToken { text: w.text.clone(), x, y, w: ww, h: hh, conf: w.conf }
}

const MAX_SIDE: usize = 1400;

fn preprocess(img: &Img, words: &[OcrToken]) -> (Img, Vec<OcrToken>, f64, f64) {
    let bg0 = border_bg(img);
    let (cropped, ox, oy) = crop_content(img, bg0, words);
    let max_side = cropped.w.max(cropped.h);
    let scale = if max_side > MAX_SIDE {
        MAX_SIDE as f64 / max_side as f64
    } else {
        1.0
    };
    let scaled = if scale < 0.999 {
        (cropped.resize(
            ((cropped.w as f64 * scale).round() as usize).max(16),
            ((cropped.h as f64 * scale).round() as usize).max(16),
        ),)
        .0
    } else {
        cropped
    };
    let bg1 = border_bg(&scaled);
    let angle = estimate_skew(&scaled, bg1);
    let phi = if angle.abs() >= 0.8 { -angle.to_radians() } else { 0.0 };
    let out = if phi != 0.0 { scaled.rotate(phi) } else { scaled };
    let cx = out.w as f64 / 2.0;
    let cy = out.h as f64 / 2.0;
    let mapped: Vec<OcrToken> = words
        .iter()
        .map(|w| map_word(w, ox, oy, scale, cx, cy, phi))
        .collect();
    (out, mapped, angle, scale)
}

// ---------------------------------------------------------------------------
// binarization, axis lines, ticks
// ---------------------------------------------------------------------------

fn ink_mask(img: &Img, bg: [f64; 3]) -> Vec<u8> {
    let mut mask = vec![0u8; img.w * img.h];
    let bg_lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2];
    for y in 0..img.h {
        for x in 0..img.w {
            let p = img.px(x, y);
            let lum = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
            let far = color_dist(p, bg) > 42.0;
            let contrast = (lum - bg_lum).abs() > 45.0;
            if far || contrast {
                mask[y * img.w + x] = 1;
            }
        }
    }
    mask
}

#[derive(Clone, Debug)]
struct Band {
    pos: f64,
    a: f64,
    b: f64,
    thickness: f64,
}

impl Band {
    fn span(&self) -> f64 {
        self.b - self.a
    }
}

/// Long dark runs, merged into bands. `horizontal` scans rows (a horizontal
/// axis line), otherwise columns.
fn line_bands(mask: &[u8], w: usize, h: usize, horizontal: bool, min_len: usize) -> Vec<Band> {
    let mut recs: Vec<(f64, f64, f64)> = Vec::new(); // (row, start, end)
    if horizontal {
        for y in 0..h {
            let mut run = 0usize;
            for x in 0..w {
                if mask[y * w + x] != 0 {
                    run += 1;
                } else {
                    if run >= min_len {
                        recs.push((y as f64, (x - run) as f64, x as f64));
                    }
                    run = 0;
                }
            }
            if run >= min_len {
                recs.push((y as f64, (w - run) as f64, w as f64));
            }
        }
    } else {
        for x in 0..w {
            let mut run = 0usize;
            for y in 0..h {
                if mask[y * w + x] != 0 {
                    run += 1;
                } else {
                    if run >= min_len {
                        recs.push((x as f64, (y - run) as f64, y as f64));
                    }
                    run = 0;
                }
            }
            if run >= min_len {
                recs.push((x as f64, (h - run) as f64, h as f64));
            }
        }
    }
    let mut bands: Vec<Band> = Vec::new();
    for (row, a, b) in recs {
        let mut hit: Option<usize> = None;
        for (i, band) in bands.iter().enumerate() {
            let overlap = (band.b.min(b) - band.a.max(a)).max(0.0);
            let min_span = band.span().min(b - a).max(1.0);
            if (band.pos - row).abs() <= 2.0 && overlap >= 0.5 * min_span {
                hit = Some(i);
                break;
            }
        }
        match hit {
            Some(i) => {
                let band = &mut bands[i];
                let n = band.thickness;
                band.pos = (band.pos * n + row) / (n + 1.0);
                band.a = band.a.min(a);
                band.b = band.b.max(b);
                band.thickness = n + 1.0;
            }
            None => bands.push(Band { pos: row, a, b, thickness: 1.0 }),
        }
    }
    bands.sort_by(|x, y| y.span().partial_cmp(&x.span()).unwrap_or(std::cmp::Ordering::Equal));
    bands
}

fn plot_frame(hbands: &[Band], vbands: &[Band], w: usize, h: usize) -> (Rect, bool) {
    let mut rect = Rect { x0: 0.0, y0: 0.0, x1: w as f64, y1: h as f64 };
    let bottom = hbands
        .iter()
        .filter(|b| b.pos > h as f64 * 0.45 && b.span() > w as f64 * 0.45)
        .max_by(|a, b| a.span().partial_cmp(&b.span()).unwrap());
    let top = hbands
        .iter()
        .filter(|b| b.pos < h as f64 * 0.45 && b.span() > w as f64 * 0.45)
        .max_by(|a, b| a.span().partial_cmp(&b.span()).unwrap());
    let left = vbands
        .iter()
        .filter(|b| b.pos < w as f64 * 0.5 && b.span() > h as f64 * 0.4)
        .max_by(|a, b| a.span().partial_cmp(&b.span()).unwrap());
    let right = vbands
        .iter()
        .filter(|b| b.pos > w as f64 * 0.5 && b.span() > h as f64 * 0.4)
        .max_by(|a, b| a.span().partial_cmp(&b.span()).unwrap());
    if let Some(b) = bottom {
        rect.y1 = b.pos;
        rect.x0 = rect.x0.max(b.a);
        rect.x1 = rect.x1.min(b.b);
    }
    if let Some(t) = top {
        rect.y0 = t.pos;
    }
    if let Some(l) = left {
        rect.x0 = l.pos;
        rect.y0 = rect.y0.max(l.a);
        rect.y1 = rect.y1.min(l.b);
    }
    if let Some(r) = right {
        rect.x1 = r.pos;
    }
    // A frame smaller than a tenth of the page is a box of text, not a plot.
    if rect.w() < w as f64 * 0.15 || rect.h() < h as f64 * 0.12 {
        return (Rect { x0: 0.0, y0: 0.0, x1: w as f64, y1: h as f64 }, false);
    }
    (rect, bottom.is_some() || left.is_some())
}

/// Tick positions along one axis, read as short runs crossing the axis line:
/// below the bottom axis for x, left of the left axis for y.
fn ticks(mask: &[u8], w: usize, h: usize, plot: &Rect, x_axis: bool) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    if x_axis {
        let base = plot.y1.round() as i64;
        let xa = (plot.x0 - 2.0).max(0.0) as usize;
        let xb = ((plot.x1 + 2.0).min(w as f64 - 1.0)) as usize;
        for x in xa..=xb {
            let mut hit = 0;
            for dy in 2..10 {
                let y = base + dy;
                if y < 0 || y as usize >= h {
                    continue;
                }
                if mask[y as usize * w + x] != 0 {
                    hit += 1;
                }
            }
            if hit >= 2 {
                out.push(x as f64);
            }
        }
    } else {
        let base = plot.x0.round() as i64;
        let ya = (plot.y0 - 4.0).max(0.0) as usize;
        let yb = ((plot.y1 + 2.0).min(h as f64 - 1.0)) as usize;
        for y in ya..=yb {
            let mut hit = 0;
            for dx in 2..10 {
                let x = base - dx;
                if x < 0 || x as usize >= w {
                    continue;
                }
                if mask[y * w + x as usize] != 0 {
                    hit += 1;
                }
            }
            if hit >= 2 {
                out.push(y as f64);
            }
        }
    }
    // runs -> centres
    let mut centres = Vec::new();
    let mut i = 0;
    while i < out.len() {
        let mut j = i;
        while j + 1 < out.len() && out[j + 1] - out[j] <= 2.0 {
            j += 1;
        }
        centres.push((out[i] + out[j]) / 2.0);
        i = j + 1;
    }
    centres
}

// ---------------------------------------------------------------------------
// OCR phrases and their roles
// ---------------------------------------------------------------------------

fn phrases(words: &[OcrToken]) -> Vec<Phrase> {
    let mut ws: Vec<&OcrToken> = words.iter().filter(|w| !w.text.trim().is_empty()).collect();
    ws.sort_by(|a, b| a.cy().partial_cmp(&b.cy()).unwrap_or(std::cmp::Ordering::Equal));
    let mut groups: Vec<Vec<&OcrToken>> = Vec::new();
    let mut centres: Vec<f64> = Vec::new();
    for w in ws {
        let yc = w.cy();
        let mut placed = false;
        for (i, c) in centres.iter().enumerate() {
            if (yc - c).abs() <= (w.h * 0.55).max(6.0) {
                groups[i].push(w);
                centres[i] = (centres[i] * (groups[i].len() - 1) as f64 + yc)
                    / groups[i].len() as f64;
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![w]);
            centres.push(yc);
        }
    }
    let mut out = Vec::new();
    for mut g in groups {
        g.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
        let med_h = {
            let mut hs: Vec<f64> = g.iter().map(|w| w.h).collect();
            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            hs[hs.len() / 2]
        };
        let mut cur: Vec<&OcrToken> = Vec::new();
        let flush = |cur: &mut Vec<&OcrToken>, out: &mut Vec<Phrase>| {
            if cur.is_empty() {
                return;
            }
            let text = cur.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" ");
            out.push(Phrase {
                text,
                x0: cur.iter().map(|w| w.x).fold(f64::MAX, f64::min),
                x1: cur.iter().map(|w| w.x1()).fold(f64::MIN, f64::max),
                y0: cur.iter().map(|w| w.y).fold(f64::MAX, f64::min),
                y1: cur.iter().map(|w| w.y1()).fold(f64::MIN, f64::max),
            });
            cur.clear();
        };
        for w in g {
            if let Some(last) = cur.last() {
                if w.x - last.x1() > med_h.max(8.0) * 0.9 {
                    flush(&mut cur, &mut out);
                }
            }
            cur.push(w);
        }
        flush(&mut cur, &mut out);
    }
    out
}

/// Chart-axis labels, not the caption or the source line under the plot:
/// short phrases close to the frame. Footer text ("Source: ...", "PEW
/// RESEARCH CENTER") otherwise reads as a category and poisons every point.
fn axis_phrases(ph: &[Phrase], plot: &Rect, below: bool) -> Vec<Phrase> {
    let footer = ["source", "survey", "center", "research", "note", "pew",
                  "copyright", "http", "www", "retrieved", "global",
                  "attitudes", "spring", "data", "q48", "q48h", "figure"];
    let mut out: Vec<Phrase> = ph
        .iter()
        .filter(|p| {
            let nwords = p.text.split_whitespace().count();
            let near = if below {
                p.y0 >= plot.y1 - 6.0 && p.y0 - plot.y1 <= 90.0
            } else {
                // tick labels may overhang the data mass, so allow a small
                // overlap and a generous gap to the left
                p.x1 <= plot.x0 + 40.0 && plot.x0 - p.x1 <= 220.0
            };
            let low = p.text.to_lowercase();
            let ntok: Vec<&str> = low
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .collect();
            let has_footer = footer.iter().any(|f| ntok.contains(f));
            near && nwords <= 4 && p.text.chars().count() <= 28 && !has_footer
        })
        .cloned()
        .collect();
    out.sort_by(|a, b| {
        a.y0.partial_cmp(&b.y0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.x0.partial_cmp(&b.x0).unwrap_or(std::cmp::Ordering::Equal))
    });
    out
}

fn labels_below(ph: &[Phrase], plot: &Rect, h: usize) -> Vec<Phrase> {
    ph.iter()
        .filter(|p| p.y0 >= plot.y1 - 8.0 && p.y0 < h as f64)
        .cloned()
        .collect()
}

fn labels_left(ph: &[Phrase], plot: &Rect) -> Vec<Phrase> {
    ph.iter()
        .filter(|p| p.x1 <= plot.x0 + 40.0 && p.x0 < plot.x0 + plot.w() * 0.35)
        .cloned()
        .collect()
}

// ---------------------------------------------------------------------------
// colour clustering and connected components
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Cluster {
    centroid: [f64; 3],
    area: usize,
}

const QBITS: usize = 5;
const QN: usize = 1 << QBITS;
const QSIZE: usize = QN * QN * QN;

#[inline]
fn qkey(p: [u8; 3]) -> usize {
    let r = (p[0] as usize) >> (8 - QBITS);
    let g = (p[1] as usize) >> (8 - QBITS);
    let b = (p[2] as usize) >> (8 - QBITS);
    (r << (2 * QBITS)) | (g << QBITS) | b
}

#[inline]
fn qcentroid(k: usize) -> [f64; 3] {
    let r = (k >> (2 * QBITS)) & (QN - 1);
    let g = (k >> QBITS) & (QN - 1);
    let b = k & (QN - 1);
    let half = (1 << (8 - QBITS)) as f64 / 2.0;
    [
        r as f64 * (1 << (8 - QBITS)) as f64 + half,
        g as f64 * (1 << (8 - QBITS)) as f64 + half,
        b as f64 * (1 << (8 - QBITS)) as f64 + half,
    ]
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

/// Quantize the ink colours of the plot into at most `max_k` clusters and
/// assign every ink pixel a cluster id (0 = background/ignored).
fn color_clusters(img: &Img, mask: &[u8], plot: &Rect, max_k: usize) -> (Vec<u8>, Vec<Cluster>) {
    let mut count = vec![0u32; QSIZE];
    let mut sum = vec![[0u64; 3]; QSIZE];
    for y in (plot.y0.max(0.0) as usize)..(plot.y1.min(img.h as f64) as usize) {
        for x in (plot.x0.max(0.0) as usize)..(plot.x1.min(img.w as f64) as usize) {
            if mask[y * img.w + x] == 0 {
                continue;
            }
            let p = img.px(x, y);
            let k = qkey(p);
            count[k] += 1;
            sum[k][0] += p[0] as u64;
            sum[k][1] += p[1] as u64;
            sum[k][2] += p[2] as u64;
        }
    }
    let mut bins: Vec<usize> = (0..QSIZE).filter(|&k| count[k] > 0).collect();
    bins.sort_by_key(|&k| std::cmp::Reverse(count[k]));
    let mut clusters: Vec<Cluster> = Vec::new();
    for k in bins {
        let c = [
            sum[k][0] as f64 / count[k] as f64,
            sum[k][1] as f64 / count[k] as f64,
            sum[k][2] as f64 / count[k] as f64,
        ];
        let mut best: Option<usize> = None;
        let mut bd = 46.0;
        for (i, cl) in clusters.iter().enumerate() {
            let d = dist3(c, cl.centroid);
            if d < bd {
                bd = d;
                best = Some(i);
            }
        }
        match best {
            Some(i) => {
                let cl = &mut clusters[i];
                let n = cl.area as f64;
                let m = count[k] as f64;
                cl.centroid[0] = (cl.centroid[0] * n + c[0] * m) / (n + m);
                cl.centroid[1] = (cl.centroid[1] * n + c[1] * m) / (n + m);
                cl.centroid[2] = (cl.centroid[2] * n + c[2] * m) / (n + m);
                cl.area += count[k] as usize;
            }
            None => {
                if clusters.len() < max_k {
                    clusters.push(Cluster { centroid: c, area: count[k] as usize });
                }
            }
        }
    }
    // Drop specks: they are anti-aliasing, not a mark.
    let min_area = ((plot.w() * plot.h()) * 0.0004).max(24.0) as usize;
    let keep: Vec<usize> = (0..clusters.len())
        .filter(|&i| clusters[i].area >= min_area)
        .collect();
    let mut remap = vec![0u8; clusters.len()];
    let mut kept: Vec<Cluster> = Vec::new();
    for (new_i, &old) in keep.iter().enumerate() {
        remap[old] = (new_i + 1) as u8;
        kept.push(clusters[old].clone());
    }
    // LUT from quantized colour to cluster id, by nearest centroid.
    let mut lut = vec![0u8; QSIZE];
    if !kept.is_empty() {
        for k in 0..QSIZE {
            let c = qcentroid(k);
            let mut best = 0usize;
            let mut bd = 70.0;
            for (i, cl) in kept.iter().enumerate() {
                let d = dist3(c, cl.centroid);
                if d < bd {
                    bd = d;
                    best = i + 1;
                }
            }
            lut[k] = best as u8;
        }
    }
    let mut cid = vec![0u8; img.w * img.h];
    for y in 0..img.h {
        for x in 0..img.w {
            if mask[y * img.w + x] == 0 {
                continue;
            }
            cid[y * img.w + x] = lut[qkey(img.px(x, y))];
        }
    }
    (cid, kept)
}

#[derive(Clone, Debug)]
struct Comp {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    area: usize,
}

impl Comp {
    fn w(&self) -> f64 {
        (self.x1 - self.x0 + 1) as f64
    }

    fn h(&self) -> f64 {
        (self.y1 - self.y0 + 1) as f64
    }

    fn fill(&self) -> f64 {
        self.area as f64 / (self.w() * self.h()).max(1.0)
    }

    fn cx(&self) -> f64 {
        (self.x0 + self.x1) as f64 / 2.0
    }

    fn cy(&self) -> f64 {
        (self.y0 + self.y1) as f64 / 2.0
    }

    fn bbox(&self) -> Rect {
        Rect { x0: self.x0 as f64, y0: self.y0 as f64, x1: self.x1 as f64, y1: self.y1 as f64 }
    }
}

/// Rasterize the OCR word boxes: anything a Tesseract token covers is text,
/// not a chart mark.
fn text_mask(words: &[OcrToken], w: usize, h: usize) -> Vec<u8> {
    let mut m = vec![0u8; w * h];
    for wd in words {
        let x0 = wd.x.max(0.0) as usize;
        let y0 = wd.y.max(0.0) as usize;
        let x1 = (wd.x1().min(w as f64)).max(0.0) as usize;
        let y1 = (wd.y1().min(h as f64)).max(0.0) as usize;
        for y in y0..y1.min(h) {
            for x in x0..x1.min(w) {
                m[y * w + x] = 1;
            }
        }
    }
    m
}

/// Keep the components that are marks: drop text (the OCR already says where
/// it is), axis rules and gridlines.
fn mark_comps(comps: &[Vec<Comp>], text: &[u8], w: usize, h: usize) -> Vec<Vec<Comp>> {
    let mut out: Vec<Vec<Comp>> = vec![Vec::new(); comps.len()];
    for (cid, cs) in comps.iter().enumerate() {
        for c in cs {
            if c.area < 8 {
                continue;
            }
            let bw = c.w();
            let bh = c.h();
            if (bw > w as f64 * 0.7 && bh <= 3.0) || (bh > h as f64 * 0.7 && bw <= 3.0) {
                continue; // axis or gridline
            }
            let mut hit = 0usize;
            for y in c.y0..=c.y1 {
                for x in c.x0..=c.x1 {
                    hit += text[y * w + x] as usize;
                }
            }
            let cov = hit as f64 / (bw * bh).max(1.0);
            if cov > 0.55 && c.area < 4000 {
                continue; // a text glyph, not a mark
            }
            out[cid].push(c.clone());
        }
    }
    out
}

fn components(cid: &[u8], w: usize, h: usize, k: usize) -> Vec<Vec<Comp>> {
    let mut out: Vec<Vec<Comp>> = vec![Vec::new(); k + 1];
    let mut visited = vec![0u8; w * h];
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..w * h {
        let c = cid[i];
        if c == 0 || visited[i] != 0 {
            continue;
        }
        visited[i] = 1;
        stack.push(i);
        let mut area = 0usize;
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        while let Some(p) = stack.pop() {
            area += 1;
            let x = p % w;
            let y = p / w;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            if x > 0 {
                let q = p - 1;
                if cid[q] == c && visited[q] == 0 {
                    visited[q] = 1;
                    stack.push(q);
                }
            }
            if x + 1 < w {
                let q = p + 1;
                if cid[q] == c && visited[q] == 0 {
                    visited[q] = 1;
                    stack.push(q);
                }
            }
            if y > 0 {
                let q = p - w;
                if cid[q] == c && visited[q] == 0 {
                    visited[q] = 1;
                    stack.push(q);
                }
            }
            if y + 1 < h {
                let q = p + w;
                if cid[q] == c && visited[q] == 0 {
                    visited[q] = 1;
                    stack.push(q);
                }
            }
        }
        out[c as usize].push(Comp { x0, y0, x1, y1, area });
    }
    out
}

// ---------------------------------------------------------------------------
// numbers and text matching
// ---------------------------------------------------------------------------

/// Parse an OCR number, keeping whether it carried a percent sign.
fn parse_num(text: &str) -> Option<(f64, bool)> {
    let mut s: String = text.trim().to_string();
    if s.is_empty() {
        return None;
    }
    let pct = s.contains('%');
    s = s.replace('%', "");
    for cur in ["$", "€", "£", "₹", "¥", "usd", "USD", "eur", "EUR"] {
        s = s.replace(cur, "");
    }
    s = s.replace(',', "");
    s = s.trim().to_string();
    if s.is_empty() {
        return None;
    }
    let neg = s.starts_with('(') && s.ends_with(')');
    if neg {
        s = s[1..s.len() - 1].trim().to_string();
    }
    let mut mult = 1.0;
    if let Some(last) = s.chars().last() {
        if last.is_ascii_alphabetic() {
            let l = last.to_ascii_lowercase();
            let prefix = s[..s.len() - 1].trim().to_string();
            if prefix.parse::<f64>().is_ok() {
                match l {
                    'k' => {
                        mult = 1e3;
                        s = prefix;
                    }
                    'm' => {
                        mult = 1e6;
                        s = prefix;
                    }
                    'b' => {
                        mult = 1e9;
                        s = prefix;
                    }
                    _ => {}
                }
            }
        }
    }
    let v: f64 = s.parse().ok()?;
    Some((if neg { -v } else { v } * mult, pct))
}

fn is_year(text: &str) -> bool {
    let t = text.trim().trim_end_matches('.');
    t.len() == 4 && (t.starts_with("19") || t.starts_with("20"))
        && t.chars().all(|c| c.is_ascii_digit())
}

const STOP: &[&str] = &[
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "is", "are", "was",
    "were", "what", "which", "who", "whom", "whose", "how", "many", "much",
    "and", "or", "by", "with", "does", "do", "did", "from", "than", "that",
    "this", "these", "those", "it", "its", "as", "be", "been", "has", "have",
    "had", "can", "could", "would", "should", "there", "their", "they",
    "image", "chart", "graph", "figure", "shown", "show", "according", "values",
    "value", "number", "amount", "percent", "percentage", "total",
];

fn toks(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '.' || c == '%' || c == '\''))
        .map(|t| t.trim_matches('.').to_string())
        .filter(|t| !t.is_empty() && t.len() > 1 && !STOP.contains(&t.as_str()))
        .collect()
}

fn content_tokens(s: &str) -> Vec<String> {
    toks(s)
}

// ---------------------------------------------------------------------------
// calibration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Calibration {
    slope: f64,
    intercept: f64,
    r2: f64,
    ticks: Vec<(f64, f64)>, // (pixel position, value)
    from_labels: bool,
}

impl Calibration {
    fn value(&self, px: f64) -> f64 {
        self.slope * px + self.intercept
    }

    fn ok(&self) -> bool {
        self.ticks.len() >= 2 && self.slope.is_finite() && self.r2 >= 0.5
    }
}

fn fit_line(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for &(x, y) in pts {
        sxx += (x - mx) * (x - mx);
        sxy += (x - mx) * (y - my);
        syy += (y - my) * (y - my);
    }
    if sxx.abs() < 1e-9 {
        return None;
    }
    let a = sxy / sxx;
    let b = my - a * mx;
    let r2 = if syy.abs() < 1e-9 {
        1.0
    } else {
        (sxy * sxy) / (sxx * syy)
    };
    Some((a, b, r2))
}

/// Robust calibration from (pixel, value) tick pairs: fit, drop the worst
/// outlier once, refit.
fn calibrate(mut pairs: Vec<(f64, f64)>) -> Option<Calibration> {
    pairs.retain(|(p, v)| p.is_finite() && v.is_finite());
    if pairs.len() < 2 {
        return None;
    }
    let mut fit = fit_line(&pairs)?;
    if pairs.len() >= 4 {
        let resid: Vec<(f64, usize)> = pairs
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| ((fit.0 * x + fit.1 - y).abs(), i))
            .collect();
        let mut med: Vec<f64> = resid.iter().map(|r| r.0).collect();
        med.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = med[med.len() / 2];
        if let Some((worst, _)) = resid.iter().cloned().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()) {
            if worst > (med * 3.0).max(1e-9) {
                let idx = resid.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()).unwrap().1;
                pairs.remove(idx);
                fit = fit_line(&pairs)?;
            }
        }
    }
    Some(Calibration { slope: fit.0, intercept: fit.1, r2: fit.2, ticks: pairs, from_labels: false })
}

/// Pair tick positions with the numeric OCR phrases sitting beside them.
fn tick_values(ticks: &[f64], labels: &[Phrase], axis: f64, vertical: bool) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut used = vec![false; labels.len()];
    let spacing = if ticks.len() >= 2 {
        let mut d: Vec<f64> = ticks.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d[d.len() / 2]
    } else {
        40.0
    };
    let positions: Vec<f64> = if ticks.is_empty() {
        labels
            .iter()
            .filter(|p| parse_num(&p.text).is_some())
            .map(|p| if vertical { p.cy() } else { p.cx() })
            .collect()
    } else {
        ticks.to_vec()
    };
    for &t in &positions {
        let mut best: Option<(f64, usize, f64)> = None;
        for (i, p) in labels.iter().enumerate() {
            if used[i] {
                continue;
            }
            let Some((v, _)) = parse_num(&p.text) else { continue };
            // A year on the left is a stray time label, never a y value.
            if vertical && is_year(&p.text) {
                continue;
            }
            let pos = if vertical { p.cy() } else { p.cx() };
            let dist = (pos - t).abs();
            if dist > (spacing * 0.6).max(10.0) {
                continue;
            }
            // label must sit outside the plot on the axis side
            let outside = if vertical {
                p.x1 <= axis + 40.0
            } else {
                p.y0 >= axis - 8.0
            };
            if !outside {
                continue;
            }
            if best.is_none() || dist < best.unwrap().0 {
                best = Some((dist, i, v));
            }
        }
        if let Some((_, i, v)) = best {
            used[i] = true;
            pairs.push((t, v));
        }
    }
    // one value per pixel position, ascending
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    pairs.dedup_by(|a, b| (a.0 - b.0).abs() < 0.5);
    pairs
}

// ---------------------------------------------------------------------------
// grounded points
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Point {
    labels: Vec<String>,
    series: String,
    value: f64,
    raw: String,
    pct: bool,
    bbox: Rect,
    source: String,
    conf: f64,
}

impl Point {
    fn primary(&self) -> String {
        self.labels.first().cloned().unwrap_or_default()
    }

    fn all_text(&self) -> String {
        let mut s = self.labels.join(" ");
        if !self.series.is_empty() {
            s.push(' ');
            s.push_str(&self.series);
        }
        s
    }

    fn citation(&self) -> Value {
        json!({
            "source": format!("image:chart:{}", self.source),
            "text": format!("{} {}", self.primary(), self.raw).trim().to_string(),
        })
    }
}

fn fmt_val(v: f64, pct: bool) -> String {
    let r = (v * 10000.0).round() / 10000.0;
    let body = if (r - r.round()).abs() < 1e-9 {
        format!("{}", r.round() as i64)
    } else {
        let mut s = format!("{:.4}", r);
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        s
    };
    if pct && !body.ends_with('%') {
        format!("{}%", body)
    } else {
        body
    }
}

fn nearest_label(labels: &[Phrase], x: f64, y: f64, vertical: bool) -> Option<Phrase> {
    let mut best: Option<(f64, &Phrase)> = None;
    for p in labels {
        let d = if vertical {
            (p.cy() - y).abs()
        } else {
            (p.cx() - x).abs()
        };
        if best.is_none() || d < best.unwrap().0 {
            best = Some((d, p));
        }
    }
    best.map(|(_, p)| p.clone())
}

fn numeric_phrases_in_rect(ph: &[Phrase], rect: &Rect) -> Vec<(Phrase, f64, bool)> {
    ph.iter()
        .filter_map(|p| {
            if !rect.contains(p.cx(), p.cy()) {
                return None;
            }
            parse_num(&p.text).map(|(v, pct)| (p.clone(), v, pct))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// legend
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Legend {
    label: String,
    cid: u8,
    color: [f64; 3],
}

fn legend_entries(
    clusters: &[Cluster],
    comps: &[Vec<Comp>],
    phrases: &[Phrase],
    data_bbox: &Rect,
) -> Vec<Legend> {
    let mut out: Vec<Legend> = Vec::new();
    for (ci, cluster) in clusters.iter().enumerate() {
        let cid = (ci + 1) as u8;
        // a legend swatch: a small, squarish, filled component outside the plot
        let swatch = comps[cid as usize].iter().find(|c| {
            let r = c.bbox();
            !data_bbox.contains(r.x0, r.y0)
                && c.area >= 10
                && c.w() >= 3.0
                && c.h() >= 2.0
                && c.w() <= 60.0
                && c.h() <= 26.0
                && c.fill() > 0.35
        });
        let Some(sw) = swatch else { continue };
        let anchor_x = sw.x0 as f64;
        let anchor_y = sw.cy();
        let mut best: Option<(f64, &Phrase)> = None;
        for p in phrases {
            if data_bbox.contains(p.cx(), p.cy()) {
                continue;
            }
            let dx = p.x0 - anchor_x;
            let dy = (p.cy() - anchor_y).abs();
            if dx < -6.0 || dx > 120.0 || dy > (sw.h() * 0.8).max(10.0) {
                continue;
            }
            let d = dy * 2.0 + dx.max(0.0);
            if best.is_none() || d < best.unwrap().0 {
                best = Some((d, p));
            }
        }
        if let Some((_, p)) = best {
            if !out.iter().any(|l| l.label.eq_ignore_ascii_case(&p.text)) {
                out.push(Legend { label: p.text.clone(), cid, color: cluster.centroid });
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// chart shape classification and extraction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Bar,
    Line,
    Pie,
    Other,
}

#[derive(Clone, Debug)]
struct Series {
    cid: u8,
    label: String,
    color: [f64; 3],
    shape: Shape,
    span: f64,
    median_thickness: f64,
    area: usize,
    bbox: Rect,
    end_x: f64,
    end_y: f64,
}

fn classify_series(clusters: &[Cluster], comps: &[Vec<Comp>], cid: &[u8],
                   w: usize, h: usize, plot: &Rect, pie: bool) -> Vec<Series> {
    let mut out = Vec::new();
    for (ci, cluster) in clusters.iter().enumerate() {
        let id = (ci + 1) as u8;
        let cs = &comps[id as usize];
        if cs.is_empty() {
            continue;
        }
        let mut col_cnt = vec![0u32; w];
        let mut col_y = vec![0.0f64; w];
        for y in (plot.y0.max(0.0) as usize)..(plot.y1.min(h as f64) as usize) {
            for x in (plot.x0.max(0.0) as usize)..(plot.x1.min(w as f64) as usize) {
                if cid[y * w + x] == id {
                    col_cnt[x] += 1;
                    col_y[x] += y as f64;
                }
            }
        }
        let occ: Vec<usize> = (0..w).filter(|&x| col_cnt[x] > 0).collect();
        let (span, med_thick, end_x, end_y) = if occ.is_empty() {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let span = (occ[occ.len() - 1] - occ[0]) as f64;
            let mut th: Vec<u32> = occ.iter().map(|&x| col_cnt[x]).collect();
            th.sort_unstable();
            let ex = occ[occ.len() - 1] as f64;
            (span, th[th.len() / 2] as f64, ex, col_y[occ[occ.len() - 1]] / col_cnt[occ[occ.len() - 1]] as f64)
        };
        let bbox = cs.iter().fold(Rect::default(), |acc, c| {
            let r = c.bbox();
            if acc.x1 == 0.0 && acc.y1 == 0.0 {
                return r;
            }
            Rect {
                x0: acc.x0.min(r.x0),
                y0: acc.y0.min(r.y0),
                x1: acc.x1.max(r.x1),
                y1: acc.y1.max(r.y1),
            }
        });
        let shape = if pie {
            Shape::Pie
        } else if span > plot.w() * 0.3
            && med_thick <= 7.0
            && occ.len() as f64 > span * 0.3
        {
            Shape::Line
        } else if cs.iter().any(|c| {
            c.area >= 20 && c.fill() > 0.55 && c.w() >= 3.0 && c.h() >= 5.0
        }) {
            Shape::Bar
        } else {
            Shape::Other
        };
        out.push(Series {
            cid: id,
            label: String::new(),
            color: cluster.centroid,
            shape,
            span,
            median_thickness: med_thick,
            area: cluster.area,
            bbox,
            end_x,
            end_y,
        });
    }
    out
}

/// Bar components that look like a mark, not a text fragment.
fn bar_comps(comps: &[Comp]) -> Vec<&Comp> {
    comps.iter()
        .filter(|c| {
            c.area >= 12
                && c.fill() > 0.38
                && c.w().min(c.h()) >= 2.0
                && c.w().max(c.h()) >= 8.0
        })
        .collect()
}

fn mode_with_tol(vals: &[f64], tol: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut best = (0usize, vals[0]);
    for &v in vals {
        let n = vals.iter().filter(|&&x| (x - v).abs() <= tol).count();
        if n > best.0 {
            best = (n, v);
        }
    }
    let mut group: Vec<f64> = vals
        .iter()
        .cloned()
        .filter(|&x| (x - best.1).abs() <= tol)
        .collect();
    group.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(group[group.len() / 2])
}

// ---------------------------------------------------------------------------
// reasoning over grounded points
// ---------------------------------------------------------------------------

fn point_terms(p: &Point, terms: &[String]) -> f64 {
    let texts: Vec<String> = p.labels.iter().cloned().chain(std::iter::once(p.series.clone())).collect();
    let mut union: Vec<String> = Vec::new();
    for t in &texts {
        for tok in toks(t) {
            if !union.contains(&tok) {
                union.push(tok);
            }
        }
    }
    if terms.is_empty() || union.is_empty() {
        return 0.0;
    }
    let hits = terms.iter().filter(|t| union.contains(t)).count();
    let coverage = hits as f64 / terms.len() as f64;
    let precision = hits as f64 / union.len() as f64;
    coverage * (0.8 + 0.4 * precision) + 0.001 * hits as f64
}

fn q_has(qt: &[String], words: &[&str]) -> bool {
    words.iter().any(|w| qt.iter().any(|t| t == w))
}

#[derive(Clone, Debug, Default)]
struct ChartFacts {
    bars: usize,
    bar_groups: usize,
    line_series: usize,
    series: usize,
    categories: usize,
}

#[derive(Clone, Debug)]
struct Answer {
    text: String,
    reason: String,
    confidence: f64,
    citations: Vec<Value>,
}

fn reason(points: &[Point], question: &str, calib: &Calibration,
          facts: &ChartFacts) -> Option<Answer> {
    if points.is_empty() {
        return None;
    }
    let terms = content_tokens(question);
    // q_has must see function words too ("total", "how many"), which the
    // content-token list deliberately drops.
    let qt: Vec<String> = question
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect();
    let scored: Vec<(f64, &Point)> = points.iter().map(|p| (point_terms(p, &terms), p)).collect();
    let relevant: Vec<(f64, &Point)> = scored.iter().cloned().filter(|(s, _)| *s > 0.05).collect();
    let has_relevant = !relevant.is_empty();
    let mut pool: Vec<(f64, &Point)> = if has_relevant {
        relevant.clone()
    } else {
        scored.clone()
    };
    pool.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let q_nums: Vec<f64> = question
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter_map(|t| t.parse::<f64>().ok())
        .collect();
    let _ = q_nums;
    let conf_base = if calib.ok() {
        if calib.from_labels { 0.5 } else { 0.6 }
    } else {
        0.45
    };

    // yes/no comparisons
    if q_has(&qt, &["greater", "more", "less", "higher", "lower", "larger", "smaller", "exceed"])
        && relevant.len() >= 2
        && relevant[0].0 >= 0.5
        && relevant[1].0 >= 0.5
    {
        let a = &relevant[0].1;
        let b = &relevant[1].1;
        let gt = q_has(&qt, &["greater", "more", "higher", "larger"]);
        let yes = if gt { a.value > b.value } else { a.value < b.value };
        return Some(Answer {
            text: if yes { "yes".into() } else { "no".into() },
            reason: "chart_compare".into(),
            confidence: conf_base,
            citations: vec![a.citation(), b.citation()],
        });
    }
    if q_has(&qt, &["difference", "differ", "gap", "compare", "compared"]) {
        if relevant.len() >= 2 {
            let a = &relevant[0].1;
            let b = &relevant[1].1;
            let pct = a.pct || b.pct;
            return Some(Answer {
                text: fmt_val((a.value - b.value).abs(), pct),
                reason: "chart_difference".into(),
                confidence: conf_base,
                citations: vec![a.citation(), b.citation()],
            });
        }
        return None;
    }
    if q_has(&qt, &["ratio", "divided", "per", "times"]) {
        if relevant.len() >= 2 {
            let a = &relevant[0].1;
            let b = &relevant[1].1;
            if b.value.abs() > 1e-9 {
                return Some(Answer {
                    text: fmt_val(a.value / b.value, a.pct || b.pct),
                    reason: "chart_ratio".into(),
                    confidence: conf_base,
                    citations: vec![a.citation(), b.citation()],
                });
            }
        }
        return None;
    }
    if q_has(&qt, &["median"]) {
        if pool.len() >= 3 {
            let mut vals: Vec<f64> = pool.iter().map(|(_, p)| p.value).collect();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mid = vals.len() / 2;
            let med = if vals.len() % 2 == 0 {
                (vals[mid - 1] + vals[mid]) / 2.0
            } else {
                vals[mid]
            };
            let pct = pool[0].1.pct;
            return Some(Answer {
                text: fmt_val(med, pct),
                reason: "chart_median".into(),
                confidence: conf_base,
                citations: pool.iter().take(6).map(|(_, p)| p.citation()).collect(),
            });
        }
        return None;
    }
    if q_has(&qt, &["highest", "maximum", "max", "largest", "greatest", "most", "peak", "top"])
        || q_has(&qt, &["lowest", "minimum", "min", "smallest", "least", "bottom"])
    {
        let want_max = q_has(&qt, &["highest", "maximum", "max", "largest", "greatest", "most", "peak", "top"]);
        let top = pool
            .iter()
            .max_by(|a, b| {
                let va = if want_max { a.1.value } else { -a.1.value };
                let vb = if want_max { b.1.value } else { -b.1.value };
                va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|x| x.1)?;
        let wants_label = q_has(&qt, &["which", "who", "name", "color", "colour", "year", "category",
            "country", "month", "type", "kind", "label", "item", "product", "company", "series"]);
        // "Which line has the lowest value of 71%?" names the value, not an
        // extreme to search for: the mark at 71 is the one being asked about.
        if wants_label && !q_nums.is_empty() {
            let target = q_nums[0];
            if let Some(p) = points
                .iter()
                .min_by(|a, b| {
                    (a.value - target).abs()
                        .partial_cmp(&(b.value - target).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                if (p.value - target).abs() <= (target.abs() * 0.05).max(0.5) {
                    let lbl = if !p.primary().is_empty() {
                        p.primary()
                    } else {
                        p.series.clone()
                    };
                    if !lbl.is_empty() {
                        return Some(Answer {
                            text: lbl,
                            reason: "chart_named_value".into(),
                            confidence: conf_base,
                            citations: vec![p.citation()],
                        });
                    }
                }
            }
        }
        if wants_label {
            let lbl = if !top.primary().is_empty() { top.primary() } else { top.series.clone() };
            if lbl.is_empty()
                || (parse_num(&lbl).is_some() && !is_year(&lbl))
            {
                return None;
            }
            return Some(Answer {
                text: lbl,
                reason: "chart_extreme_label".into(),
                confidence: conf_base,
                citations: vec![top.citation()],
            });
        }
        if top.raw.is_empty() && !calib.ok() && top.source != "pie" {
            return None;
        }
        return Some(Answer {
            text: if top.raw.is_empty() { fmt_val(top.value, top.pct) } else { top.raw.clone() },
            reason: "chart_extreme_value".into(),
            confidence: conf_base,
            citations: vec![top.citation()],
        });
    }
    if q_has(&qt, &["total", "sum", "combined", "altogether", "average", "mean"]) {
        if pool.len() >= 2 {
            let vals: Vec<f64> = pool.iter().map(|(_, p)| p.value).collect();
            let total: f64 = vals.iter().sum();
            let pct = pool[0].1.pct;
            let avg = q_has(&qt, &["average", "mean"]);
            return Some(Answer {
                text: fmt_val(if avg { total / vals.len() as f64 } else { total }, pct),
                reason: "chart_aggregate".into(),
                confidence: conf_base,
                citations: pool.iter().take(6).map(|(_, p)| p.citation()).collect(),
            });
        }
        return None;
    }
    if q_has(&qt, &["how", "many", "number", "count"]) && q_has(&qt, &["many", "count"]) {
        let n = if q_has(&qt, &["bar", "bars", "column", "columns"]) {
            facts.bar_groups.max(facts.bars)
        } else if q_has(&qt, &["line", "lines"]) {
            facts.line_series
        } else if q_has(&qt, &["color", "colour", "colors", "colours"]) {
            facts.series
        } else if q_has(&qt, &["year", "years", "category", "categories", "group", "groups"])
            && facts.categories > 0
        {
            facts.categories
        } else {
            points.len()
        };
        if n == 0 {
            return None;
        }
        return Some(Answer {
            text: format!("{}", n),
            reason: "chart_count".into(),
            confidence: 0.4,
            citations: points.iter().take(4).map(|p| p.citation()).collect(),
        });
    }
    // value of a named mark
    let (best_score, best) = pool.first().map(|x| (x.0, x.1))?;
    if has_relevant && best_score < 0.5 {
        return None;
    }
    if best.raw.is_empty() && !calib.ok() && best.source != "pie" {
        return None;
    }
    if best.raw.is_empty() {
        Some(Answer {
            text: fmt_val(best.value, best.pct),
            reason: "chart_value".into(),
            confidence: conf_base,
            citations: vec![best.citation()],
        })
    } else {
        Some(Answer {
            text: best.raw.clone(),
            reason: "chart_value".into(),
            confidence: conf_base,
            citations: vec![best.citation()],
        })
    }
}

// ---------------------------------------------------------------------------
// the whole pipeline
// ---------------------------------------------------------------------------

pub fn analyze(rgb: &[u8], w: usize, h: usize, words: &[OcrToken], question: &str) -> Value {
    let t0 = Instant::now();
    if w < 16 || h < 16 || rgb.len() < w * h * 3 {
        return json!({"ok": false, "error": "bad image buffer"});
    }
    let img0 = Img::from_rgb(rgb, w, h);
    let (img, words, angle, scale) = preprocess(&img0, words);
    let (w, h) = (img.w, img.h);
    let bg = border_bg(&img);
    let mask = ink_mask(&img, bg);
    let hbands = line_bands(&mask, w, h, true, ((w as f64) * 0.35) as usize);
    let vbands = line_bands(&mask, w, h, false, ((h as f64) * 0.35) as usize);
    let (plot0, has_axis) = plot_frame(&hbands, &vbands, w, h);
    let ph = phrases(&words);

    // Colour first, over the whole page: with no axis line the data mass is
    // what defines the plot rectangle, and a legend swatch lives outside it.
    let whole = Rect { x0: 0.0, y0: 0.0, x1: w as f64, y1: h as f64 };
    let (cid, clusters) = color_clusters(&img, &mask, &whole, 14);
    let text = text_mask(&words, w, h);
    let comps = mark_comps(&components(&cid, w, h, clusters.len()), &text, w, h);
    let data_bbox = {
        // Weight each mark by area and take the 2..98% mass range on both
        // axes: a stray antialiased fragment must not stretch the plot.
        let mut row = vec![0f64; h];
        let mut col = vec![0f64; w];
        let mut any = false;
        for cs in comps.iter() {
            for c in cs {
                if c.area < 8 {
                    continue;
                }
                any = true;
                let per_y = c.area as f64 / c.h().max(1.0);
                let per_x = c.area as f64 / c.w().max(1.0);
                for y in c.y0..=c.y1 {
                    row[y] += per_y;
                }
                for x in c.x0..=c.x1 {
                    col[x] += per_x;
                }
            }
        }
        let range = |mass: &[f64]| -> (f64, f64) {
            let tot: f64 = mass.iter().sum();
            if tot <= 0.0 {
                return (0.0, mass.len() as f64 - 1.0);
            }
            let mut acc = 0.0;
            let mut lo = 0usize;
            let mut hi = mass.len() - 1;
            for (i, &m) in mass.iter().enumerate() {
                acc += m;
                if acc >= tot * 0.02 {
                    lo = i;
                    break;
                }
            }
            acc = 0.0;
            for (i, &m) in mass.iter().enumerate().rev() {
                acc += m;
                if acc >= tot * 0.02 {
                    hi = i;
                    break;
                }
            }
            (lo as f64, hi as f64)
        };
        if any {
            let (y0, y1) = range(&row);
            let (x0, x1) = range(&col);
            Rect { x0, y0, x1, y1 }
        } else {
            plot0
        }
    };
    // An axis frame that covers the whole page is no frame at all; a chart
    // without drawn axes still has a data rectangle, and the labels sit
    // around it.
    let plot = if !has_axis
        || (plot0.w() > w as f64 * 0.95 && plot0.h() > h as f64 * 0.95)
    {
        let mx = (w as f64 * 0.04).max(6.0);
        let my = (h as f64 * 0.04).max(6.0);
        Rect {
            x0: (data_bbox.x0 - mx).max(0.0),
            y0: (data_bbox.y0 - my).max(0.0),
            x1: (data_bbox.x1 + mx).min(w as f64 - 1.0),
            y1: (data_bbox.y1 + my).min(h as f64 - 1.0),
        }
    } else {
        plot0
    };
    let x_ticks = ticks(&mask, w, h, &plot, true);
    let y_ticks = ticks(&mask, w, h, &plot, false);
    let mut below = axis_phrases(&labels_below(&ph, &plot, h), &plot, true);
    // The data mass defines the plot bottom, so an axis label row can sit a
    // few pixels inside it. Short, wordy phrases there are categories too.
    for p in ph.iter() {
        if p.y0 >= plot.y1 - plot.h() * 0.12
            && p.y0 < plot.y1 - 8.0
            && p.text.split_whitespace().count() <= 4
            && p.text.chars().count() <= 28
            && !p.text.chars().all(|c| c.is_ascii_digit() || c == '.' || c == '%')
            && !below.iter().any(|b| b.text == p.text)
        {
            below.push(p.clone());
        }
    }
    below.sort_by(|a, b| a.y0.partial_cmp(&b.y0).unwrap_or(std::cmp::Ordering::Equal));
    let left = axis_phrases(&labels_left(&ph, &plot), &plot, false);

    let y_pairs = tick_values(&y_ticks, &left, plot.x0, true);
    let mut calib = calibrate(y_pairs).unwrap_or_default();
    if calib.slope > 0.0 {
        // values rise upward on a y axis; a positive slope means the pairs
        // are not a value axis at all
        calib = Calibration::default();
    }
    if !calib.ok() {
        // No readable tick column: data labels printed beside the marks still
        // define the scale, because they sit at (or a constant offset from)
        // the value they name.
        let in_plot = numeric_phrases_in_rect(&ph, &plot);
        let pairs: Vec<(f64, f64)> = in_plot
            .iter()
            .filter(|(p, _, _)| p.text.trim().chars().any(|c| c.is_ascii_digit())
                && !is_year(&p.text))
            .map(|(p, v, _)| (p.cy(), *v))
            .collect();
        if pairs.len() >= 3 {
            if let Some(c) = calibrate(pairs.clone()) {
                // A label-derived scale must still look like an axis: values
                // rise upward, correlate tightly, and span a sensible range.
                let vspan = (c.value(plot.y1) - c.value(plot.y0)).abs();
                let vals: Vec<f64> = pairs.iter().map(|p| p.1).collect();
                let lspan = vals
                    .iter()
                    .cloned()
                    .fold(f64::MIN, f64::max)
                    - vals.iter().cloned().fold(f64::MAX, f64::min);
                if c.r2 >= 0.85
                    && c.slope < 0.0
                    && vspan >= lspan * 0.4
                    && vspan <= lspan * 8.0 + 1.0
                {
                    calib = Calibration { from_labels: true, ..c };
                }
            }
        }
    }
    let x_pairs = tick_values(&x_ticks, &below, plot.y1, false);
    let x_calib = calibrate(x_pairs).unwrap_or_default();
    let x_cat: Vec<(f64, String)> = {
        let pairs = tick_values(&x_ticks, &below, plot.y1, false);
        if !pairs.is_empty() {
            pairs
                .into_iter()
                .map(|(x, v)| (x, fmt_val(v, false)))
                .collect()
        } else {
            below.iter().map(|p| (p.cx(), p.text.clone())).collect()
        }
    };
    let legend = legend_entries(&clusters, &comps, &ph, &data_bbox);

    // Pie: no meaningful axis frame, a roughly circular colour mass.
    let colored_area: usize = clusters.iter().map(|c| c.area).sum();
    let area_frac = colored_area as f64 / (w * h) as f64;
    let pie_hint = !has_axis
        && clusters.len() >= 2
        && area_frac > 0.02
        && clusters.iter().filter(|c| c.area > 100).count() >= 2;
    let mut series = classify_series(&clusters, &comps, &cid, w, h, &plot, pie_hint);

    // Legend labels by colour.
    for s in series.iter_mut() {
        if let Some(l) = legend.iter().find(|l| l.cid == s.cid) {
            s.label = l.label.clone();
        }
    }
    // Colour words in the OCR ("blue line", a legend without a visible
    // swatch) name the series whose colour is closest to that word.
    const NAMED_COLORS: &[(&str, [f64; 3])] = &[
        ("blue", [45.0, 85.0, 200.0]), ("red", [205.0, 55.0, 50.0]),
        ("green", [45.0, 155.0, 75.0]), ("orange", [240.0, 150.0, 45.0]),
        ("yellow", [230.0, 205.0, 60.0]), ("purple", [130.0, 70.0, 170.0]),
        ("pink", [240.0, 140.0, 180.0]), ("brown", [140.0, 90.0, 50.0]),
        ("gray", [150.0, 150.0, 150.0]), ("grey", [150.0, 150.0, 150.0]),
        ("black", [30.0, 30.0, 30.0]), ("cyan", [60.0, 195.0, 220.0]),
        ("teal", [40.0, 145.0, 145.0]), ("navy", [30.0, 50.0, 120.0]),
        ("gold", [210.0, 170.0, 40.0]), ("magenta", [220.0, 60.0, 200.0]),
        ("maroon", [120.0, 40.0, 40.0]), ("olive", [130.0, 130.0, 40.0]),
        ("lime", [120.0, 215.0, 60.0]), ("violet", [150.0, 90.0, 210.0]),
        ("indigo", [70.0, 60.0, 160.0]), ("silver", [190.0, 190.0, 190.0]),
    ];
    {
        let text_all = ph.iter().map(|p| p.text.to_lowercase()).collect::<Vec<_>>().join(" ");
        let mut used: Vec<usize> = Vec::new();
        for (name, rgb) in NAMED_COLORS {
            if !text_all.contains(name) {
                continue;
            }
            let mut best: Option<(f64, usize)> = None;
            for (i, s) in series.iter().enumerate() {
                if !s.label.is_empty() || used.contains(&i) {
                    continue;
                }
                let d = dist3(s.color, *rgb);
                if best.is_none() || d < best.unwrap().0 {
                    best = Some((d, i));
                }
            }
            if let Some((d, i)) = best {
                if d < 130.0 {
                    series[i].label = name.to_string();
                    used.push(i);
                }
            }
        }
    }
    // A line annotated at its right end ("Economy", "Jobs") names its series.
    for s in series.iter_mut() {
        if !s.label.is_empty() || s.shape != Shape::Line {
            continue;
        }
        let mut best: Option<(f64, &Phrase)> = None;
        for p in &ph {
            let dx = p.x0 - s.end_x;
            let dy = (p.cy() - s.end_y).abs();
            if dx < -8.0 || dx > 140.0 || dy > 18.0 {
                continue;
            }
            if p.text.split_whitespace().count() > 3 || parse_num(&p.text).is_some() {
                continue;
            }
            let d = dy + dx.max(0.0) * 0.2;
            if best.is_none() || d < best.unwrap().0 {
                best = Some((d, p));
            }
        }
        if let Some((_, p)) = best {
            s.label = p.text.clone();
        }
    }

    let mut points: Vec<Point> = Vec::new();
    let mut bar_count = 0usize;
    let mut bar_xs: Vec<f64> = Vec::new();
    let mut chart_type = if pie_hint { "pie" } else { "unknown" };
    let mut debug_extra = String::new();

    let numeric_words = numeric_phrases_in_rect(&ph, &plot);

    if pie_hint {
        // centre and radius from the coloured mass
        // Centre and radius of the coloured disk. Legend swatches share
        // the slice colours, so the estimate is re-run from the pixels
        // inside the radius instead of trusting the first centroid.
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for y in (plot.y0.max(0.0) as usize)..(plot.y1.min(h as f64) as usize) {
            for x in (plot.x0.max(0.0) as usize)..(plot.x1.min(w as f64) as usize) {
                if cid[y * w + x] != 0 {
                    pts.push((x as f64, y as f64));
                }
            }
        }
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut rmax = 0.0;
        if !pts.is_empty() {
            for _ in 0..2 {
                cx = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
                cy = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
                let mut ds: Vec<f64> = pts
                    .iter()
                    .map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt())
                    .collect();
                ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
                rmax = ds[(ds.len() as f64 * 0.97) as usize];
                pts.retain(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt() <= rmax * 1.02);
            }
        }
        if !pts.is_empty() {
            // slice share by occupied angular bins
            let mut shares: Vec<(u8, f64)> = Vec::new();
            for s in &series {
                let mut bins = vec![false; 360];
                for y in (plot.y0.max(0.0) as usize)..(plot.y1.min(h as f64) as usize) {
                    for x in (plot.x0.max(0.0) as usize)..(plot.x1.min(w as f64) as usize) {
                        if cid[y * w + x] != s.cid {
                            continue;
                        }
                        let d = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
                        if d > rmax * 1.02 {
                            continue;
                        }
                        let a = (y as f64 - cy).atan2(x as f64 - cx);
                        let mut deg = a.to_degrees();
                        if deg < 0.0 {
                            deg += 360.0;
                        }
                        bins[(deg as usize).min(359)] = true;
                    }
                }
                let occ = bins.iter().filter(|&&b| b).count() as f64;
                shares.push((s.cid, occ / 360.0));
            }
            let share_total: f64 = shares.iter().map(|x| x.1).sum::<f64>().max(1e-9);
            // percentages or absolute labels inside slices
            let mut total = 100.0;
            let mut pct = true;
            let label_sum: f64 = numeric_words.iter().map(|x| x.1).sum();
            if label_sum > 0.0 && (label_sum - 100.0).abs() > 5.0 {
                total = label_sum;
                pct = false;
            }
            for s in &series {
                let share = shares
                    .iter()
                    .find(|x| x.0 == s.cid)
                    .map(|x| x.1 / share_total)
                    .unwrap_or(0.0);
                let mut value = share * total;
                let mut raw = String::new();
                // a numeric label whose centre falls in this slice
                let mut best: Option<(f64, &(Phrase, f64, bool))> = None;
                for nw in &numeric_words {
                    let a = (nw.0.cy() - cy).atan2(nw.0.cx() - cx);
                    let mut deg = a.to_degrees();
                    if deg < 0.0 {
                        deg += 360.0;
                    }
                    let d = ((nw.0.cx() - cx).powi(2) + (nw.0.cy() - cy).powi(2)).sqrt();
                    if d > rmax * 1.1 {
                        continue;
                    }
                    // nearest slice by angle: approximate through the cluster
                    // mask at the label position
                    let lx = nw.0.cx().clamp(0.0, (w - 1) as f64) as usize;
                    let ly = nw.0.cy().clamp(0.0, (h - 1) as f64) as usize;
                    if cid[ly * w + lx] != s.cid {
                        continue;
                    }
                    if best.is_none() || d < best.unwrap().0 {
                        best = Some((d, nw));
                    }
                }
                if let Some((_, nw)) = best {
                    value = nw.1;
                    raw = nw.0.text.clone();
                }
                points.push(Point {
                    labels: vec![s.label.clone()],
                    series: s.label.clone(),
                    value,
                    raw,
                    pct,
                    bbox: s.bbox,
                    source: "pie".into(),
                    conf: 0.55,
                });
            }
            chart_type = "pie";
        }
    } else {
        // Bar and line extraction, one series at a time.
        for s in &series {
            let cs = &comps[s.cid as usize];
            match s.shape {
                Shape::Bar => {
                    let bc = bar_comps(cs);
                    if bc.is_empty() {
                        continue;
                    }
                    bar_count += bc.len();
                    for c in &bc {
                        bar_xs.push((c.cx() / 8.0).round() * 8.0);
                    }
                    let tall = bc.iter().filter(|c| c.h() >= c.w()).count();
                    let vertical = tall * 2 >= bc.len();
                    let baseline = mode_with_tol(
                        &bc.iter()
                            .map(|c| if vertical { c.y1 as f64 } else { c.x0 as f64 })
                            .collect::<Vec<_>>(),
                        5.0,
                    )
                    .unwrap_or(0.0);
                    for c in bc {
                        let (top, bottom) = if vertical {
                            (c.y0 as f64, c.y1 as f64)
                        } else {
                            (c.x0 as f64, c.x1 as f64)
                        };
                        // A horizontal bar grows rightwards from its baseline,
                        // so its value is read at the right edge on the x scale.
                        let value_px = if vertical { top } else { c.x1 as f64 };
                        let scale_cal = if vertical {
                            &calib
                        } else if x_calib.ok() {
                            &x_calib
                        } else {
                            &calib
                        };
                        let mut value = if scale_cal.ok() {
                            scale_cal.value(value_px)
                        } else {
                            f64::NAN
                        };
                        let mut raw = String::new();
                        let mut pct = false;
                        // nearest data label just outside the mark
                        let mut best: Option<(f64, &(Phrase, f64, bool))> = None;
                        for nw in &numeric_words {
                            let dx = (nw.0.cx() - c.cx()).abs();
                            let dy = if vertical {
                                nw.0.cy() - top
                            } else {
                                nw.0.cy() - c.cy()
                            };
                            if dx > c.w() * 0.75 + 18.0 {
                                continue;
                            }
                            if vertical && (dy < -10.0 || dy > c.h() + 6.0) {
                                continue;
                            }
                            if !vertical && (nw.0.cx() < bottom || nw.0.cx() > bottom + 60.0) {
                                continue;
                            }
                            let d = dx + dy.abs() * 0.2;
                            if best.is_none() || d < best.unwrap().0 {
                                best = Some((d, nw));
                            }
                        }
                        if let Some((_, nw)) = best {
                            value = nw.1;
                            raw = nw.0.text.clone();
                            pct = nw.2;
                        }
                        if value.is_nan() {
                            continue;
                        }
                        let mut cat = if vertical {
                            nearest_label(&below, c.cx(), c.y1 as f64, false)
                        } else {
                            nearest_label(&left, c.cx(), c.cy(), true)
                        }
                        .map(|p| p.text)
                        .unwrap_or_default();
                        if cat.is_empty() && !vertical {
                            // horizontal bars are often labelled at their end
                            let mut best: Option<(f64, &Phrase)> = None;
                            for p in &ph {
                                if parse_num(&p.text).is_some() || p.x0 < c.x1 as f64 - 12.0 {
                                    continue;
                                }
                                let dy = (p.cy() - c.cy()).abs();
                                if dy > 14.0 {
                                    continue;
                                }
                                let d = dy + (p.x0 - c.x1 as f64).max(0.0) * 0.1;
                                if best.is_none() || d < best.unwrap().0 {
                                    best = Some((d, p));
                                }
                            }
                            if let Some((_, p)) = best {
                                cat = p.text.clone();
                            }
                        }
                        let mut labels = Vec::new();
                        if !cat.is_empty() {
                            labels.push(cat);
                        }
                        if !s.label.is_empty() {
                            labels.push(s.label.clone());
                        }
                        let _ = baseline;
                        points.push(Point {
                            labels,
                            series: s.label.clone(),
                            value,
                            raw,
                            pct,
                            bbox: c.bbox(),
                            source: if vertical { "bar" } else { "hbar" }.into(),
                            conf: if calib.ok() { 0.6 } else { 0.4 },
                        });
                    }
                }
                Shape::Line => {
                    if !calib.ok() || x_cat.is_empty() {
                        // No readable x axis: a numeric label printed next to
                        // the line still names its value at that spot.
                        for nw in &numeric_words {
                            let x = nw.0.cx().round() as usize;
                            if x >= w {
                                continue;
                            }
                            let mut best: Option<f64> = None;
                            for d in 0..6usize {
                                for xx in [x.saturating_sub(d), (x + d).min(w - 1)] {
                                    let mut sy = 0.0;
                                    let mut n = 0u32;
                                    for y in (plot.y0.max(0.0) as usize)
                                        ..(plot.y1.min(h as f64) as usize)
                                    {
                                        if cid[y * w + xx] == s.cid {
                                            sy += y as f64;
                                            n += 1;
                                        }
                                    }
                                    if n > 0 {
                                        let yv = sy / n as f64;
                                        if (yv - nw.0.cy()).abs() <= 22.0 {
                                            best = Some(match best {
                                                Some(b) => b.min((yv - nw.0.cy()).abs()),
                                                None => (yv - nw.0.cy()).abs(),
                                            });
                                        }
                                    }
                                }
                            }
                            if best.is_none() {
                                continue;
                            }
                            let mut labels = Vec::new();
                            if !s.label.is_empty() {
                                labels.push(s.label.clone());
                            }
                            points.push(Point {
                                labels,
                                series: s.label.clone(),
                                value: nw.1,
                                raw: nw.0.text.clone(),
                                pct: nw.2,
                                bbox: nw.0.clone().into(),
                                source: "line_label".into(),
                                conf: 0.4,
                            });
                        }
                        continue;
                    }
                        // per-column mean y of this series
                        let mut col: Vec<Option<f64>> = vec![None; w];
                        for x in (plot.x0.max(0.0) as usize)..(plot.x1.min(w as f64) as usize) {
                            let mut sy = 0.0;
                            let mut n = 0u32;
                            for y in (plot.y0.max(0.0) as usize)..(plot.y1.min(h as f64) as usize)
                            {
                                if cid[y * w + x] == s.cid {
                                    sy += y as f64;
                                    n += 1;
                                }
                            }
                            if n > 0 {
                                col[x] = Some(sy / n as f64);
                            }
                        }
                        for (xt, text) in &x_cat {
                            let x = *xt as usize;
                            if x >= w {
                                continue;
                            }
                            let mut yv: Option<f64> = None;
                            for d in 0..4usize {
                                for xx in [x.saturating_sub(d), (x + d).min(w - 1)] {
                                    if let Some(v) = col[xx] {
                                        yv = Some(v);
                                        break;
                                    }
                                }
                                if yv.is_some() {
                                    break;
                                }
                            }
                            let Some(yv) = yv else { continue };
                            let value = calib.value(yv);
                            if !value.is_finite() {
                                continue;
                            }
                            let mut labels = vec![text.clone()];
                            if !s.label.is_empty() {
                                labels.push(s.label.clone());
                            }
                            points.push(Point {
                                labels,
                                series: s.label.clone(),
                                value,
                                raw: String::new(),
                                pct: false,
                                bbox: Rect { x0: x as f64, y0: yv, x1: x as f64, y1: yv },
                                source: "line".into(),
                                conf: 0.5,
                            });
                        }
                }
                _ => {}
            }
        }
        if bar_count >= 2 {
            chart_type = "bar";
        } else if series.iter().any(|s| s.shape == Shape::Line) {
            chart_type = "line";
        }
        if chart_type == "unknown" {
            let bars = points.iter().filter(|p| p.source.starts_with("bar") || p.source == "hbar").count();
            let lines = points.iter().filter(|p| p.source.starts_with("line")).count();
            if bars >= 2 {
                chart_type = "bar";
            } else if lines >= 2 {
                chart_type = "line";
            }
        }
        debug_extra = format!("bars={}", bar_count);
    }

    // Deduplicate: a mark echoed by a tick and a data label is one statement.
    let mut seen: Vec<String> = Vec::new();
    points.retain(|p| {
        let key = format!("{}|{}", p.all_text().to_lowercase(), (p.value * 1000.0).round() as i64);
        if seen.contains(&key) {
            false
        } else {
            seen.push(key);
            true
        }
    });

    // A document page with a few ruled lines and numbers is not a chart.
    // Answer only when the picture carries chart evidence: a pie, a legend, a
    // real tick scale, or several baseline-aligned bars.
    let tick_cal = calib.ok() && !calib.from_labels && calib.ticks.len() >= 3;
    let aligned_bars = points.iter().filter(|p| p.source == "bar" || p.source == "hbar").count() >= 3;
    let labelled = points.iter().filter(|p| !p.raw.is_empty()).count();
    let credible = chart_type == "pie"
        || !legend.is_empty()
        || tick_cal
        || (aligned_bars && calib.ok())
        || (chart_type != "unknown" && labelled >= 2);
    bar_xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    bar_xs.dedup_by(|a, b| (*a - *b).abs() < 1.0);
    let facts = ChartFacts {
        bars: bar_count,
        bar_groups: bar_xs.len(),
        line_series: series.iter().filter(|s| s.shape == Shape::Line).count(),
        series: series.iter().filter(|s| s.area > 150).count(),
        categories: x_cat.len(),
    };
    let answer = if credible { reason(&points, question, &calib, &facts) } else { None };

    let legend_json: Vec<Value> = legend
        .iter()
        .map(|l| {
            json!({
                "label": l.label,
                "color": [l.color[0].round(), l.color[1].round(), l.color[2].round()],
            })
        })
        .collect();
    let series_json: Vec<Value> = series
        .iter()
        .map(|s| {
            json!({
                "label": s.label,
                "color": [s.color[0].round(), s.color[1].round(), s.color[2].round()],
                "shape": format!("{:?}", s.shape).to_lowercase(),
                "span": s.span.round(),
                "median_thickness": s.median_thickness.round(),
                "area": s.area,
                "bbox": [s.bbox.x0.round(), s.bbox.y0.round(), s.bbox.x1.round(), s.bbox.y1.round()],
            })
        })
        .collect();
    let points_json: Vec<Value> = points
        .iter()
        .map(|p| {
            json!({
                "label": p.primary(),
                "labels": p.labels,
                "series": p.series,
                "value": (p.value * 10000.0).round() / 10000.0,
                "raw": p.raw,
                "pct": p.pct,
                "bbox": [p.bbox.x0.round(), p.bbox.y0.round(), p.bbox.x1.round(), p.bbox.y1.round()],
                "source": p.source,
                "conf": p.conf,
            })
        })
        .collect();
    let answer_json = match &answer {
        Some(a) => json!({
            "text": a.text,
            "reason": a.reason,
            "confidence": a.confidence,
            "citations": a.citations,
        }),
        None => Value::Null,
    };
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    json!({
        "ok": true,
        "chart_type": chart_type,
        "width": w,
        "height": h,
        "angle": (angle * 10.0).round() / 10.0,
        "scale": (scale * 1000.0).round() / 1000.0,
        "plot": {
            "left": plot.x0.round(), "top": plot.y0.round(),
            "right": plot.x1.round(), "bottom": plot.y1.round(),
        },
        "calibration": {
            "slope": calib.slope,
            "intercept": calib.intercept,
            "r2": (calib.r2 * 1000.0).round() / 1000.0,
            "ticks": calib.ticks.iter().map(|(p, v)| json!([p.round(), v])).collect::<Vec<_>>(),
            "ok": calib.ok(),
        },
        "x_categories": x_cat.iter().map(|(x, t)| json!({"x": x.round(), "label": t})).collect::<Vec<_>>(),
        "legend": legend_json,
        "series": series_json,
        "points": points_json,
        "answer": answer_json,
        "debug": {
            "clusters": clusters.len(),
            "x_ticks": x_ticks.len(),
            "y_ticks": y_ticks.len(),
            "phrases": ph.len(),
            "numeric_in_plot": numeric_words.len(),
            "bg": [bg[0].round(), bg[1].round(), bg[2].round()],
            "below": below.iter().map(|p| p.text.clone()).collect::<Vec<_>>(),
            "left": left.iter().map(|p| p.text.clone()).collect::<Vec<_>>(),
            "ink": mask.iter().filter(|&&v| v != 0).count(),
            "credible": credible,
            "extra": debug_extra,
        },
        "elapsed_ms": (elapsed * 100.0).round() / 100.0,
    })
}

// ---------------------------------------------------------------------------
// FFI: one JSON document in, one JSON document out
// ---------------------------------------------------------------------------

fn parse_words(words_json: &[u8]) -> Vec<OcrToken> {
    let Ok(v) = serde_json::from_slice::<Value>(words_json) else {
        return Vec::new();
    };
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let text = item.get("text").and_then(|t| t.as_str()).unwrap_or("");
        let bbox = item.get("bbox").and_then(|b| b.as_array());
        let (x, y, w, h) = match bbox {
            Some(b) if b.len() >= 4 => (
                b[0].as_f64().unwrap_or(0.0),
                b[1].as_f64().unwrap_or(0.0),
                b[2].as_f64().unwrap_or(0.0),
                b[3].as_f64().unwrap_or(0.0),
            ),
            _ => continue,
        };
        let conf = item.get("conf").and_then(|c| c.as_f64()).unwrap_or(0.0);
        out.push(OcrToken { text: text.to_string(), x, y, w, h, conf });
    }
    out
}

/// Analyze one chart image.
///
/// * `rgb`/`width`/`height`: packed RGB pixels, row-major.
/// * `words_json`: `[{"text","bbox":[x,y,w,h],"conf"}]` OCR words.
/// * `question`: UTF-8 question.
/// * `out_ptr`/`out_len`: receives a JSON result; free it with `rb_free_u8`.
///
/// Returns 0 on success, -1 on a null argument or bad buffer, -2 when the
/// result could not be serialized.
#[no_mangle]
pub unsafe extern "C" fn rb_chart_analyze(
    rgb: *const u8,
    width: usize,
    height: usize,
    words_json: *const u8,
    words_json_len: usize,
    question: *const u8,
    question_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if rgb.is_null() || out_ptr.is_null() || out_len.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let pixels = unsafe { std::slice::from_raw_parts(rgb, width * height * 3) };
    let words = if words_json.is_null() || words_json_len == 0 {
        Vec::new()
    } else {
        parse_words(unsafe { std::slice::from_raw_parts(words_json, words_json_len) })
    };
    let question = if question.is_null() || question_len == 0 {
        String::new()
    } else {
        match std::str::from_utf8(unsafe { std::slice::from_raw_parts(question, question_len) }) {
            Ok(s) => s.to_string(),
            Err(_) => return -1,
        }
    };
    let result = analyze(pixels, width, height, &words, &question);
    let Ok(bytes) = serde_json::to_vec(&result) else {
        return -2;
    };
    let boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_ptr = ptr;
        *out_len = len;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white(w: usize, h: usize) -> Img {
        Img::blank(w, h, [255, 255, 255])
    }

    fn set(img: &mut Img, x: usize, y: usize, c: [u8; 3]) {
        if x >= img.w || y >= img.h {
            return;
        }
        let o = (y * img.w + x) * 3;
        img.rgb[o] = c[0];
        img.rgb[o + 1] = c[1];
        img.rgb[o + 2] = c[2];
    }

    fn rect(img: &mut Img, x0: usize, y0: usize, x1: usize, y1: usize, c: [u8; 3]) {
        for y in y0..y1 {
            for x in x0..x1 {
                set(img, x, y, c);
            }
        }
    }

    fn hline(img: &mut Img, x0: usize, x1: usize, y: usize, c: [u8; 3]) {
        for x in x0..x1 {
            set(img, x, y, c);
        }
    }

    fn vline(img: &mut Img, y0: usize, y1: usize, x: usize, c: [u8; 3]) {
        for y in y0..y1 {
            set(img, x, y, c);
        }
    }

    fn word(text: &str, x: f64, y: f64, w: f64, h: f64) -> OcrToken {
        OcrToken { text: text.into(), x, y, w, h, conf: 90.0 }
    }

    #[test]
    fn parses_numbers_with_surface_details() {
        assert_eq!(parse_num("12.5%"), Some((12.5, true)));
        assert_eq!(parse_num("$1,234"), Some((1234.0, false)));
        assert_eq!(parse_num("(42)"), Some((-42.0, false)));
        assert_eq!(parse_num("10k"), Some((10000.0, false)));
        assert_eq!(parse_num("Revenue"), None);
    }

    #[test]
    fn calibration_maps_pixels_to_values() {
        // value grows upward: y=250 -> 0, y=150 -> 10, y=50 -> 20
        let cal = calibrate(vec![(250.0, 0.0), (150.0, 10.0), (50.0, 20.0)]).unwrap();
        assert!(cal.ok());
        assert!((cal.value(100.0) - 15.0).abs() < 1e-6, "{}", cal.value(100.0));
    }

    #[test]
    fn crop_removes_only_margins() {
        let mut img = white(200, 150);
        rect(&mut img, 40, 30, 160, 120, [0, 0, 0]);
        let (out, ox, oy) = crop_content(&img, [255.0, 255.0, 255.0], &[]);
        assert!(ox >= 38.0 && ox <= 40.0, "ox={ox}");
        assert!(oy >= 28.0 && oy <= 30.0, "oy={oy}");
        assert!(out.w < img.w && out.h < img.h);
    }

    #[test]
    fn skew_estimate_recovers_a_shear() {
        let mut img = white(300, 200);
        // a long line sloping by 5 degrees: dy/dx = tan(5deg)
        let t = 5.0f64.to_radians().tan();
        for x in 40..260 {
            let y = (100.0 + t * (x as f64 - 150.0)).round() as usize;
            set(&mut img, x, y, [0, 0, 0]);
            set(&mut img, x, y + 1, [0, 0, 0]);
        }
        let a = estimate_skew(&img, [255.0, 255.0, 255.0]);
        assert!((a - 5.0).abs() <= 0.6, "angle={a}");
    }

    #[test]
    fn bar_chart_geometry_and_question() {
        let (mut img, mut words) = (white(420, 320), Vec::new());
        // frame: left axis x=60, bottom axis y=260
        vline(&mut img, 30, 262, 60, [0, 0, 0]);
        hline(&mut img, 58, 390, 260, [0, 0, 0]);
        // ticks and labels: 0 at 260, 10 at 160, 20 at 60
        for (y, label) in [(260usize, "0"), (160, "10"), (60, "20")] {
            hline(&mut img, 52, 60, y, [0, 0, 0]);
            words.push(word(label, 25.0, y as f64 - 8.0, 22.0, 16.0));
        }
        // three bars: A=10 (height 100), B=15 (height 150), C=5 (height 50)
        for (i, (x, top, col)) in [
            (0usize, (90usize, 160usize, [40u8, 90, 200])),
            (1, (160, 110, [200, 60, 50])),
            (2, (230, 210, [40, 160, 80])),
        ] {
            rect(&mut img, x, top, x + 40, 260, col);
            words.push(word(["A", "B", "C"][i], x as f64 + 10.0, 265.0, 20.0, 16.0));
        }
        let q = "What is the maximum value?";
        let v = analyze(&img.rgb, img.w, img.h, &words, q);
        assert_eq!(v["ok"], true);
        let pts = v["points"].as_array().unwrap();
        assert!(pts.len() >= 3, "{v}");
        let answer = v["answer"]["text"].as_str().unwrap_or("");
        assert_eq!(answer, "15", "{v}");
        let q2 = "Which category has the lowest value?";
        let v2 = analyze(&img.rgb, img.w, img.h, &words, q2);
        assert_eq!(v2["answer"]["text"].as_str().unwrap_or(""), "C", "{v2}");
    }

    #[test]
    fn pie_chart_shares_from_angles() {
        let (mut img, mut words) = (white(320, 320), Vec::new());
        let (cx, cy, r) = (160.0f64, 160.0f64, 110.0f64);
        // three slices: 25% red (0..90deg), 50% green (90..270), 25% blue (270..360)
        for y in 0..320 {
            for x in 0..320 {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let mut deg = dy.atan2(dx).to_degrees();
                if deg < 0.0 {
                    deg += 360.0;
                }
                let c = if deg < 90.0 {
                    [220u8, 40, 40]
                } else if deg < 270.0 {
                    [40, 170, 60]
                } else {
                    [50, 80, 220]
                };
                set(&mut img, x, y, c);
            }
        }
        // legend swatches + labels to the right
        rect(&mut img, 300, 60, 312, 72, [220, 40, 40]);
        words.push(word("Red", 316.0, 58.0, 30.0, 14.0));
        rect(&mut img, 300, 100, 312, 112, [40, 170, 60]);
        words.push(word("Green", 316.0, 98.0, 36.0, 14.0));
        rect(&mut img, 300, 140, 312, 152, [50, 80, 220]);
        words.push(word("Blue", 316.0, 138.0, 30.0, 14.0));
        let v = analyze(&img.rgb, img.w, img.h, &words, "What is the value of Green?");
        assert_eq!(v["chart_type"], "pie", "{v}");
        let ans = v["answer"]["text"].as_str().unwrap_or("");
        let num: f64 = ans.trim_end_matches('%').parse().unwrap_or(-1.0);
        assert!((num - 50.0).abs() <= 3.0, "answer={ans} {v}");
    }

    #[test]
    fn line_chart_reads_values_at_categories() {
        let (mut img, mut words) = (white(460, 320), Vec::new());
        vline(&mut img, 30, 262, 60, [0, 0, 0]);
        hline(&mut img, 58, 430, 260, [0, 0, 0]);
        for (y, label) in [(260usize, "0"), (160, "10"), (60, "20")] {
            hline(&mut img, 52, 60, y, [0, 0, 0]);
            words.push(word(label, 25.0, y as f64 - 8.0, 22.0, 16.0));
        }
        for (i, label) in ["2018", "2019", "2020", "2021"].iter().enumerate() {
            let x = 100 + i * 80;
            words.push(word(label, x as f64 - 15.0, 265.0, 40.0, 16.0));
        }
        // line through (100,210)=5, (180,160)=10, (260,110)=15, (340,60)=20
        let pts = [(100usize, 210usize), (180, 160), (260, 110), (340, 60)];
        for w in pts.windows(2) {
            let (x0, y0) = w[0];
            let (x1, y1) = w[1];
            for x in x0..=x1 {
                let t = (x - x0) as f64 / (x1 - x0) as f64;
                let y = (y0 as f64 * (1.0 - t) + y1 as f64 * t).round() as usize;
                for dy in 0..3 {
                    set(&mut img, x, y + dy, [30, 90, 210]);
                }
            }
        }
        let v = analyze(&img.rgb, img.w, img.h, &words, "What is the value in 2020?");
        assert_eq!(v["chart_type"], "line", "{v}");
        let ans = v["answer"]["text"].as_str().unwrap_or("");
        let num: f64 = ans.parse().unwrap_or(-1.0);
        assert!((num - 15.0).abs() <= 1.0, "answer={ans} {v}");
    }

    #[test]
    fn reasoning_operations_over_points() {
        let mk = |label: &str, value: f64| Point {
            labels: vec![label.into()],
            series: String::new(),
            value,
            raw: fmt_val(value, false),
            pct: false,
            bbox: Rect::default(),
            source: "bar".into(),
            conf: 0.6,
        };
        let pts = vec![mk("Blue", 10.0), mk("Green", 20.0), mk("Red", 5.0)];
        let cal = Calibration::default();
        assert_eq!(reason(&pts, "What is the difference between blue and green?", &cal, &ChartFacts::default()).unwrap().text, "10");
        assert_eq!(reason(&pts, "What is the total?", &cal, &ChartFacts::default()).unwrap().text, "35");
        assert_eq!(reason(&pts, "Which color has the highest value?", &cal, &ChartFacts::default()).unwrap().text, "Green");
        assert_eq!(reason(&pts, "What is the ratio of green to red?", &cal, &ChartFacts::default()).unwrap().text, "4");
    }
}
