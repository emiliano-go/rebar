//! The graftable ConvByte-Stem: depthwise causal convolution at the byte
//! boundary, with streaming history.
//!
//! Reference: `research/testing/super-transformers/convbyte-stem/conv_stem.py`
//! and `research/findings/2026-12/super-transformers/methods/06-convbyte-stem.md`.
//! The stem is residual and identity at graft (zero weights, scale one), and
//! its `history` input vectors ride the decoder state so a call that starts
//! mid-stream sees exactly the context a single pass would have.

use super::*;

/// Apply the stem to `x_in` (n positions of width d), adding the residual into
/// `x_out` and advancing `buf` (history * d, oldest first).
///
/// `x_out` starts as the same values as `x_in`. The conv reads `x_in`, never
/// `x_out`, so the residual of an earlier position cannot leak into the
/// convolution input of a later one.
pub(super) fn conv_stem_apply(
    stem: &ConvStem,
    buf: &mut [f32],
    x_in: &[f32],
    x_out: &mut [f32],
    n: usize,
    d: usize,
) {
    let hist = stem.history;
    debug_assert_eq!(buf.len(), hist * d);
    debug_assert_eq!(x_in.len(), n * d);
    debug_assert_eq!(x_out.len(), n * d);
    for i in 0..n {
        for c in 0..d {
            let mut feat = 0f32;
            for br in &stem.branches {
                let mut y = 0f32;
                for j in 0..br.kernel {
                    let lag = (br.kernel - 1 - j) * br.dilation;
                    // Position in the logical stream [history, x_in].
                    let at = hist + i;
                    let v = if lag > at {
                        // Older than the carried history: a fresh stream is
                        // zero-padded, exactly like the reference's explicit
                        // left padding.
                        0.0
                    } else {
                        let idx = at - lag;
                        if idx < hist {
                            buf[idx * d + c]
                        } else {
                            x_in[(idx - hist) * d + c]
                        }
                    };
                    y += br.weight[c * br.kernel + j] * v;
                }
                feat += silu(y);
            }
            x_out[i * d + c] += stem.scale[c] * feat;
        }
    }
    if hist > 0 {
        if n >= hist {
            buf.copy_from_slice(&x_in[(n - hist) * d..n * d]);
        } else {
            buf.copy_within(n * d..hist * d, 0);
            buf[(hist - n) * d..].copy_from_slice(&x_in[..n * d]);
        }
    }
}
