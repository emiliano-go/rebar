//! Extracted from model.rs: kernel implementation.

/// Whether this processor can do this arithmetic eight lanes at a time. Asked
/// once per process: `is_x86_feature_detected!` keeps its own cache, and the
/// answer cannot change under a running one.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn lanes() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static HAVE: AtomicU8 = AtomicU8::new(0);
    let seen = HAVE.load(Ordering::Relaxed);
    if seen != 0 {
        return seen == 1;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    HAVE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
    ok
}

#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor, and the answer is cached.
        return unsafe { dot_avx2(a, b, n) };
    }
    dot_scalar(a, b, n)
}

/// Σ a[i]·b[i] four wide in f64: the fallback for a processor without the wide
/// instructions, and the reference the wide path is checked against.
pub(crate) fn dot_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut acc = 0f64;
    let mut i = 0usize;
    while i + 4 <= n {
        acc += (a[i] as f64) * (b[i] as f64)
            + (a[i + 1] as f64) * (b[i + 1] as f64)
            + (a[i + 2] as f64) * (b[i + 2] as f64)
            + (a[i + 3] as f64) * (b[i + 3] as f64);
        i += 4;
    }
    while i < n {
        acc += (a[i] as f64) * (b[i] as f64);
        i += 1;
    }
    acc as f32
}

/// Σ a[i]·b[i] eight lanes at a time. Four accumulators because an FMA's result
/// is not readable for four cycles while the unit can start one every half
/// cycle, so a single chain spends most of its time waiting on itself.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn dot_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
    use core::arch::x86_64::*;
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            a1,
        );
        a2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            a2,
        );
        a3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            a3,
        );
        i += 32;
    }
    while i + 8 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        i += 8;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    let mut acc = _mm_cvtss_f32(q);
    while i < n {
        acc += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    acc
}

/// out[i] += a·b[i], eight lanes at a time where the processor has them. The
/// accumulations this stands in for (a residual, an attention weighted sum, an
/// expert's weighted output) were the other half of the profile.
#[inline]
pub(crate) fn axpy(a: f32, b: &[f32], out: &mut [f32]) {
    let n = b.len().min(out.len());
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor; the pointers are two distinct
        // buffers, `out` mutable for n elements.
        unsafe { axpy_avx2(a, b.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        out[i] += a * b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy_avx2(a: f32, b: *const f32, out: *mut f32, n: usize) {
    use core::arch::x86_64::*;
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        let bv = _mm256_loadu_ps(b.add(i));
        let ov = _mm256_loadu_ps(out.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(va, bv, ov));
        i += 8;
    }
    while i < n {
        *out.add(i) += a * *b.add(i);
        i += 1;
    }
}
