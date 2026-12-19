//! Checkpoint geometry parsing helpers.
use super::*;

pub(crate) fn geometry_value(w: &mut Weights, name: &str, default: usize) -> Result<usize, String> {
    match w.find(&format!("__geometry.{name}")) {
        Some(_) => {
            let value = w.need(&format!("__geometry.{name}"))[0] as usize;
            if value == 0 {
                return Err(format!("__geometry.{name} is zero"));
            }
            Ok(value)
        }
        None => Ok(default),
    }
}

/// One optional `__geometry.<name>` count, zero when the dump has none.
/// Unlike [`geometry_value`] a recorded zero is meaningful: it is how the
/// dump says "no summary slots" or "no sink tiles", which is the shipped
/// behavior and must stay bit-identical.
pub(crate) fn geometry_count(w: &mut Weights, name: &str) -> usize {
    match w.find(&format!("__geometry.{name}")) {
        Some(_) => w.need(&format!("__geometry.{name}"))[0].max(0.0) as usize,
        None => 0,
    }
}

/// One optional `__geometry.<name>` scalar, kept as f32. The dump's payload is
/// f32, so this copy of an index clock is exact only below 2^24; the exact
/// clock rides beside it as `__i64` limbs.
pub(crate) fn geometry_scalar(w: &mut Weights, name: &str) -> Option<f32> {
    if w.find(&format!("__geometry.{name}")).is_none() {
        return None;
    }
    Some(w.need(&format!("__geometry.{name}"))[0])
}

/// One persistent-index int64 field: the exact `__i64` limbs when the dump has
/// them, else the rounded f32 tensor, else the default.
///
/// The f32 copy stays in the dump for older readers; the limbs are what let an
/// 8-gram key near 2^60 survive the reload (see [`Weights::i64_limbs`]).
pub(crate) fn index_i64_field(
    w: &mut Weights,
    name: &str,
    size: usize,
    default: i64,
) -> Result<Vec<i64>, String> {
    let full = format!("index_state.{name}");
    let limb0 = format!("__i64.{full}.0");
    if let Some(dims) = w.find(&limb0).map(|t| t.dims.clone()) {
        if dims != [size] {
            return Err(format!("{limb0} is {dims:?}, expected [{size}]"));
        }
        let exact = w
            .i64_limbs(&full)?
            .ok_or_else(|| format!("{limb0} disappeared while loading"))?;
        if exact.len() != size {
            return Err(format!(
                "__i64.{full} has {} values, expected {size}",
                exact.len()
            ));
        }
        return Ok(exact);
    }
    if w.has(&full) {
        Ok(w.need(&full).into_iter().map(|v| v as i64).collect())
    } else {
        Ok(vec![default; size])
    }
}

/// The index/copy key width: `__geometry.key_order`, default 8, and only the
/// two widths `v6.pack_keys` defines. A wider or fractional value is refused
/// by name rather than served against a different key space.
pub(crate) fn geometry_key_order(w: &mut Weights) -> Result<usize, String> {
    match geometry_scalar(w, "key_order") {
        None => Ok(DEFAULT_KEY_ORDER),
        Some(order) if order == 8.0 => Ok(8),
        Some(order) if order == 16.0 => Ok(16),
        Some(order) => Err(format!(
            "key_order {order} is not supported: must be 8 or 16"
        )),
    }
}

/// What the persistent index stores (`__geometry.index_val`), default tile.
pub(crate) fn geometry_index_val(w: &mut Weights) -> Result<IndexVal, String> {
    match geometry_scalar(w, "index_val") {
        None => Ok(IndexVal::Tile),
        Some(v) => IndexVal::from_geometry(v),
    }
}

/// The index's logit-bonus weight (`__geometry.index_w`), default 4.0.
pub(crate) fn geometry_index_w(w: &mut Weights) -> Result<f32, String> {
    match geometry_scalar(w, "index_w") {
        None => Ok(4.0),
        Some(v) if v.is_finite() => Ok(v),
        Some(v) => Err(format!("index_w {v} is not finite")),
    }
}

/// The index's associativity (`__geometry.index_ways`), default 1-way.
pub(crate) fn geometry_index_ways(w: &mut Weights) -> Result<usize, String> {
    match geometry_scalar(w, "index_ways") {
        None => Ok(1),
        Some(v) if v == 1.0 => Ok(1),
        Some(v) if v == 2.0 => Ok(2),
        Some(v) => Err(format!("index_ways {v} is not supported: must be 1 or 2")),
    }
}

/// `torch.round` for a float: nearest integer, ties to even. The byte-mode
/// index value is a float id, and Rust's `round` breaks ties away from zero.
pub(crate) fn round_ties_even(x: f32) -> f32 {
    x.round_ties_even()
}
