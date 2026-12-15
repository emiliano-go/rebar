//! Kernel-variant probe for the f16 weight matvec used by the decoder.
//!
//! Standalone on purpose (no crate imports, compile with rustc) so it is not
//! affected by edits to `src/model.rs` happening elsewhere.
//!
//!     rustc -O -C target-cpu=native src/bin/kern_f16_variants.rs -o target/kern_variants
//!     ./target/kern_variants <variant 0..6> <big|mix> [reps]
//!     ./target/kern_variants 0 check        # cross-variant correctness only
//!
//! `big` is one 24064x128 matrix (6.16 MB of halves), the shape the isolated
//! probe used. `mix` is 19 copies of the decoder's four real shapes called in
//! sequence (128x128, 128x512, 384x128, 260x128) with distinct buffers and the
//! same total bytes, so it has a decode step's call pattern without the cache
//! reuse a repeated small loop would get.

use std::alloc::{alloc, dealloc, Layout};
use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;

const BIG_ROWS: usize = 24_064;
const BIG_IN: usize = 128;
const SHAPES: [(usize, usize); 4] = [(128, 128), (128, 512), (384, 128), (260, 128)];
const MIX_COPIES: usize = 19;

const VARIANTS: [&str; 8] = [
    "base4",
    "rows8",
    "rows6",
    "unroll2",
    "prefetch",
    "aligned16",
    "halves32",
    "unroll2a",
];

struct Aligned {
    p: *mut u16,
    n: usize,
}

impl Aligned {
    fn new(v: &[u16]) -> Aligned {
        let layout = Layout::from_size_align(v.len() * 2, 64).unwrap();
        unsafe {
            let p = alloc(layout) as *mut u16;
            std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len());
            Aligned { p, n: v.len() }
        }
    }
    fn slice(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.p, self.n) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe {
            dealloc(
                self.p as *mut u8,
                Layout::from_size_align(self.n * 2, 64).unwrap(),
            )
        }
    }
}

struct Mat {
    w: Vec<u16>,
    aligned: Option<Aligned>,
    rows: usize,
    in_n: usize,
}

impl Mat {
    fn new(rows: usize, in_n: usize, seed: &mut u32) -> Mat {
        let mut w = vec![0u16; rows * in_n];
        for v in w.iter_mut() {
            *v = f32_to_f16_bits(rng(seed) * 0.05);
        }
        Mat { w, aligned: None, rows, in_n }
    }
    fn aligned(self) -> Mat {
        let a = Aligned::new(&self.w);
        Mat { w: self.w, aligned: Some(a), rows: self.rows, in_n: self.in_n }
    }
    fn half(&self) -> &[u16] {
        match &self.aligned {
            Some(a) => a.slice(),
            None => &self.w,
        }
    }
}

fn rng(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    (*s as f32 / u32::MAX as f32 - 0.5) * 2.0
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let man = (man + 0x1000) >> 13;
    if man >= 0x400 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | man as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127i32 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[inline]
unsafe fn hsum(a: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

#[inline]
unsafe fn row_scalar(x: &[f32], w: &[u16], row: usize, in_n: usize) -> f32 {
    let mut s = 0f32;
    for k in 0..in_n {
        s += *x.get_unchecked(k) * f16_to_f32(*w.get_unchecked(row * in_n + k));
    }
    s
}

#[inline]
unsafe fn cvt8(w: &[u16], off: usize) -> __m256 {
    _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(off) as *const __m128i))
}

#[inline]
unsafe fn cvt8a(w: &[u16], off: usize) -> __m256 {
    _mm256_cvtph_ps(_mm_load_si128(w.as_ptr().add(off) as *const __m128i))
}

/// R rows per x load, 8 halves per cvt. R=4 is the shipped kernel.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_rows<const R: usize>(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + R <= out_n {
        let mut acc = [_mm256_setzero_ps(); R];
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            for r in 0..R {
                acc[r] = _mm256_fmadd_ps(xv, cvt8(w, (j + r) * in_n + k), acc[r]);
            }
            k += 8;
        }
        for r in 0..R {
            let mut s = hsum(acc[r]);
            let mut kk = k;
            while kk < in_n {
                s += *x.get_unchecked(kk) * f16_to_f32(*w.get_unchecked((j + r) * in_n + kk));
                kk += 1;
            }
            *out.get_unchecked_mut(j + r) = s;
        }
        j += R;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

/// 4 rows, k unrolled by two chunks (16 halves per row per iteration).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_unroll2(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 16 <= in_n {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(k));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(k + 8));
            a0 = _mm256_fmadd_ps(x0, cvt8(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(x0, cvt8(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(x0, cvt8(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(x0, cvt8(w, (j + 3) * in_n + k), a3);
            a0 = _mm256_fmadd_ps(x1, cvt8(w, j * in_n + k + 8), a0);
            a1 = _mm256_fmadd_ps(x1, cvt8(w, (j + 1) * in_n + k + 8), a1);
            a2 = _mm256_fmadd_ps(x1, cvt8(w, (j + 2) * in_n + k + 8), a2);
            a3 = _mm256_fmadd_ps(x1, cvt8(w, (j + 3) * in_n + k + 8), a3);
            k += 16;
        }
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, cvt8(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(xv, cvt8(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(xv, cvt8(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(xv, cvt8(w, (j + 3) * in_n + k), a3);
            k += 8;
        }
        let mut kk = k;
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

/// 4 rows, k unrolled by two chunks, 16-byte aligned loads.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_unroll2a(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 16 <= in_n {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(k));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(k + 8));
            a0 = _mm256_fmadd_ps(x0, cvt8a(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(x0, cvt8a(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(x0, cvt8a(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(x0, cvt8a(w, (j + 3) * in_n + k), a3);
            a0 = _mm256_fmadd_ps(x1, cvt8a(w, j * in_n + k + 8), a0);
            a1 = _mm256_fmadd_ps(x1, cvt8a(w, (j + 1) * in_n + k + 8), a1);
            a2 = _mm256_fmadd_ps(x1, cvt8a(w, (j + 2) * in_n + k + 8), a2);
            a3 = _mm256_fmadd_ps(x1, cvt8a(w, (j + 3) * in_n + k + 8), a3);
            k += 16;
        }
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, cvt8a(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 3) * in_n + k), a3);
            k += 8;
        }
        let mut kk = k;
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

/// 4 rows with a software prefetch one 64-byte line ahead in each row.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_prefetch(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            if k + 32 < in_n {
                _mm_prefetch(w.as_ptr().add(j * in_n + k + 32) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w.as_ptr().add((j + 1) * in_n + k + 32) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w.as_ptr().add((j + 2) * in_n + k + 32) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w.as_ptr().add((j + 3) * in_n + k + 32) as *const i8, _MM_HINT_T0);
            }
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, cvt8(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(xv, cvt8(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(xv, cvt8(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(xv, cvt8(w, (j + 3) * in_n + k), a3);
            k += 8;
        }
        let mut kk = k;
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

/// 4 rows, 16-byte aligned loads from a 64-byte aligned arena.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_aligned(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, cvt8a(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(xv, cvt8a(w, (j + 3) * in_n + k), a3);
            k += 8;
        }
        let mut kk = k;
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

/// 4 rows, 32 halves per row per iteration: two 32-byte aligned loads and two
/// cvt per row, four x vectors.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_halves32(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 32 <= in_n {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(k));
            let x1 = _mm256_loadu_ps(x.as_ptr().add(k + 8));
            let x2 = _mm256_loadu_ps(x.as_ptr().add(k + 16));
            let x3 = _mm256_loadu_ps(x.as_ptr().add(k + 24));

            let p0 = w.as_ptr().add(j * in_n + k) as *const __m256i;
            let (w0a, w0b) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p0))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p0))),
            );
            let (w0c, w0d) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p0.add(1)))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p0.add(1)))),
            );
            let p1 = w.as_ptr().add((j + 1) * in_n + k) as *const __m256i;
            let (w1a, w1b) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p1))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p1))),
            );
            let (w1c, w1d) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p1.add(1)))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p1.add(1)))),
            );
            let p2 = w.as_ptr().add((j + 2) * in_n + k) as *const __m256i;
            let (w2a, w2b) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p2))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p2))),
            );
            let (w2c, w2d) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p2.add(1)))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p2.add(1)))),
            );
            let p3 = w.as_ptr().add((j + 3) * in_n + k) as *const __m256i;
            let (w3a, w3b) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p3))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p3))),
            );
            let (w3c, w3d) = (
                _mm256_cvtph_ps(_mm256_castsi256_si128(_mm256_load_si256(p3.add(1)))),
                _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(_mm256_load_si256(p3.add(1)))),
            );

            a0 = _mm256_fmadd_ps(x0, w0a, a0);
            a1 = _mm256_fmadd_ps(x0, w1a, a1);
            a2 = _mm256_fmadd_ps(x0, w2a, a2);
            a3 = _mm256_fmadd_ps(x0, w3a, a3);
            a0 = _mm256_fmadd_ps(x1, w0b, a0);
            a1 = _mm256_fmadd_ps(x1, w1b, a1);
            a2 = _mm256_fmadd_ps(x1, w2b, a2);
            a3 = _mm256_fmadd_ps(x1, w3b, a3);
            a0 = _mm256_fmadd_ps(x2, w0c, a0);
            a1 = _mm256_fmadd_ps(x2, w1c, a1);
            a2 = _mm256_fmadd_ps(x2, w2c, a2);
            a3 = _mm256_fmadd_ps(x2, w3c, a3);
            a0 = _mm256_fmadd_ps(x3, w0d, a0);
            a1 = _mm256_fmadd_ps(x3, w1d, a1);
            a2 = _mm256_fmadd_ps(x3, w2d, a2);
            a3 = _mm256_fmadd_ps(x3, w3d, a3);
            k += 32;
        }
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, cvt8(w, j * in_n + k), a0);
            a1 = _mm256_fmadd_ps(xv, cvt8(w, (j + 1) * in_n + k), a1);
            a2 = _mm256_fmadd_ps(xv, cvt8(w, (j + 2) * in_n + k), a2);
            a3 = _mm256_fmadd_ps(xv, cvt8(w, (j + 3) * in_n + k), a3);
            k += 8;
        }
        let mut kk = k;
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        *out.get_unchecked_mut(j) = row_scalar(x, w, j, in_n);
        j += 1;
    }
}

fn run(variant: usize, m: &Mat, x: &[f32], out: &mut [f32]) {
    unsafe {
        match variant {
            0 => k_rows::<4>(x, m.half(), m.rows, m.in_n, out),
            1 => k_rows::<8>(x, m.half(), m.rows, m.in_n, out),
            2 => k_rows::<6>(x, m.half(), m.rows, m.in_n, out),
            3 => k_unroll2(x, m.half(), m.rows, m.in_n, out),
            4 => k_prefetch(x, m.half(), m.rows, m.in_n, out),
            5 => k_aligned(x, m.half(), m.rows, m.in_n, out),
            6 => k_halves32(x, m.half(), m.rows, m.in_n, out),
            7 => k_unroll2a(x, m.half(), m.rows, m.in_n, out),
            _ => unreachable!(),
        }
    }
}

fn validate() {
    let rows = 13usize;
    for in_n in [24usize, 128, 512] {
        let mut seed = 7u32;
        let w: Vec<u16> = (0..rows * in_n)
            .map(|_| f32_to_f16_bits(rng(&mut seed) * 0.05))
            .collect();
        let x: Vec<f32> = (0..in_n).map(|_| rng(&mut seed) * 0.1).collect();
        let base = Mat { w: w.clone(), aligned: None, rows, in_n };
        let mut want = vec![0f32; rows];
        run(0, &base, &x, &mut want);
        for v in 1..VARIANTS.len() {
            let mat = Mat { w: w.clone(), aligned: None, rows, in_n }.aligned();
            let mut got = vec![0f32; rows];
            run(v, &mat, &x, &mut got);
            let worst = want
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            if worst > 1e-3 {
                println!("FAIL v{} {} in_n={} worst {:.4}", v, VARIANTS[v], in_n, worst);
            }
        }
    }
    println!("check done");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: kern_variants <variant 0..6> <big|mix|check> [reps]");
        std::process::exit(2);
    }
    let variant: usize = args[1].parse().expect("variant");
    let mode = args[2].as_str();
    if mode == "check" {
        validate();
        return;
    }
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(400);

    let mut seed = 0x9e37_79b9u32;
    let mut mats: Vec<Mat> = Vec::new();
    if mode == "big" {
        mats.push(Mat::new(BIG_ROWS, BIG_IN, &mut seed).aligned());
    } else {
        for _ in 0..MIX_COPIES {
            for &(r, c) in SHAPES.iter() {
                mats.push(Mat::new(r, c, &mut seed).aligned());
            }
        }
    }
    let bytes: usize = mats.iter().map(|m| m.rows * m.in_n * 2).sum();

    let mut xs: Vec<Vec<f32>> = Vec::new();
    for c in [128usize, 512] {
        xs.push((0..c).map(|_| rng(&mut seed) * 0.1).collect());
    }
    let mut out: Vec<f32> = vec![0f32; BIG_ROWS.max(512)];

    for _ in 0..5 {
        for m in mats.iter() {
            let x = if m.in_n == 128 { &xs[0] } else { &xs[1] };
            run(variant, m, x, &mut out);
        }
    }

    let t0 = Instant::now();
    for _ in 0..reps {
        for m in mats.iter() {
            let x = if m.in_n == 128 { &xs[0] } else { &xs[1] };
            run(variant, m, x, &mut out);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&out);
    let per = dt / reps as f64;
    println!(
        "V{} {} ms={:.3} gbs={:.1} bytes={} reps={}",
        variant,
        mode,
        per * 1e3,
        (bytes as f64) / (per * 1e9),
        bytes,
        reps
    );
}
