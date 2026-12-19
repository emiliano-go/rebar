//! Inference-time thinking configuration.
use super::*;

impl ThinkCfg {
    pub fn off(layers: usize) -> ThinkCfg {
        let lo = layers / 4;
        ThinkCfg {
            mode: ThinkMode::Off,
            steps: 1,
            anchor: 0.0,
            lo,
            hi: lo + (layers / 2).max(1) - 1,
        }
    }
}

/// Resolve the C ABI's think arguments the way `model/v6.py` resolves
/// `think_mode`/`think_steps`/`think_anchor`/`think_lo`/`think_hi`.
///
/// `mode`: 0 off, 1 naive, 2 damped, 3 damped_layer. A negative `lo`/`hi`
/// selects the default. `steps >= 1` and `0 <= anchor <= 1` are required in
/// every mode, and `damped_layer` additionally needs `0 <= lo <= hi < layers`.
pub fn resolve_think(
    layers: usize,
    mode: i32,
    steps: u32,
    anchor: f32,
    lo: i32,
    hi: i32,
) -> Option<ThinkCfg> {
    let mode = match mode {
        0 => ThinkMode::Off,
        1 => ThinkMode::Naive,
        2 => ThinkMode::Damped,
        3 => ThinkMode::DampedLayer,
        _ => return None,
    };
    // NaN fails both bounds, which is the intended refusal.
    if steps < 1 || !(0.0..=1.0).contains(&anchor) {
        return None;
    }
    let lo = if lo < 0 { layers / 4 } else { lo as usize };
    let hi = if hi < 0 {
        lo + (layers / 2).max(1) - 1
    } else {
        hi as usize
    };
    if mode == ThinkMode::DampedLayer && !(lo <= hi && hi < layers) {
        return None;
    }
    Some(ThinkCfg {
        mode,
        steps,
        anchor,
        lo,
        hi,
    })
}

/// The mask a fresh handle starts with: every loaded optional feature on.
/// `features()` reports what was loaded; the mask says what is switched on.
pub fn default_active_features(
    pointer: bool,
    copy_gate: bool,
    index: bool,
    engram: bool,
    summaries: bool,
) -> u32 {
    let mut f = FEATURE_THINK
        | if pointer { FEATURE_POINTER } else { 0 }
        | if copy_gate { FEATURE_COPY_GATE } else { 0 }
        | if index { FEATURE_INDEX } else { 0 }
        | if engram { FEATURE_ENGRAM } else { 0 }
        | if summaries { FEATURE_SUMMARIES } else { 0 };
    if cfg!(feature = "cross-fusion") {
        f |= FEATURE_CROSS_FUSION;
    }
    f
}
