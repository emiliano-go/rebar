//! Extracted from model.rs: kernel implementation.

/// Narrow a weight matrix to f16 bits: half the bytes, the same values to
/// about 1e-3 relative. Built once at load, only when REBAR_RS_F16=1.
pub fn to_half(v: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    #[cfg(target_arch = "x86_64")]
    // The wide conversion loads and converts eight lanes with AVX registers,
    // so AVX is required as well as F16C; F16C alone is not a guarantee that
    // the 256-bit form is available.
    if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
        // SAFETY: f16c and avx were asked.
        unsafe { to_half_f16c(v, &mut out) };
        return out;
    }
    for (o, &f) in out.iter_mut().zip(v.iter()) {
        *o = f32_to_f16_bits(f);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
pub(crate) unsafe fn to_half_f16c(v: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= v.len() {
        let s = _mm256_loadu_ps(v.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(s);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < v.len() {
        out[i] = f32_to_f16_bits(v[i]);
        i += 1;
    }
}

/// Scalar f32 -> f16 bits, round to nearest even, for the tail of a row and
/// for processors without f16c.
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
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

pub(crate) fn f32_to_f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        // Subnormal halves are below the resolution this model needs; flush
        // rather than emit a wrong value.
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    // Round to nearest, ties to even: the 13 dropped mantissa bits are the
    // remainder, and a tie only rounds up when the kept LSB is odd. Always
    // adding half an ulp (the obvious version) rounds every tie away from
    // zero, which is one ulp off half the time.
    let rest = man & 0x1fff;
    let mut kept = man >> 13;
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        kept += 1;
    }
    if kept >= 0x400 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | kept as u16
}

/// Widen a run of halves into f32, eight at a time when f16c is available.
///
/// The batched kernel converts one weight panel once and then reuses it for
/// every token of the tile; converting per weight per token was what made the
/// first f16 tile slower than the per-token matvec it replaced.
pub(crate) fn half_to_f32(h: &[u16], out: &mut [f32]) {
    assert_eq!(h.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("f16c") {
        // SAFETY: f16c was asked.
        unsafe { half_to_f32_f16c(h, out) };
        return;
    }
    for (o, &v) in out.iter_mut().zip(h.iter()) {
        *o = f16_bits_to_f32(v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn half_to_f32_f16c(h: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= h.len() {
        let v = _mm_loadu_si128(h.as_ptr().add(i) as *const __m128i);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(v));
        i += 8;
    }
    while i < h.len() {
        out[i] = f16_bits_to_f32(h[i]);
        i += 1;
    }
}
