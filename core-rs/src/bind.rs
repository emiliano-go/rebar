//! Schema-driven argument binding kernel (roadmap Phase 2).
//!
//! Function-per-function Rust port of the Python `extract()` semantics
//! in `tool_system/mcp_client.py`, generalized to full JSON Schema:
//! nested objects, arrays, enums, ranges, patterns, combinators and
//! `$ref`, with per-argument provenance. The Python side retains
//! policy (allowlist, refusal wording, fallback) and calls
//! `rb_bind_arguments`; ranking/catalogue code is untouched.

use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

const MAX_DEPTH: usize = 24;
const MAX_DIAGS: usize = 20;
const FUZZY_DICE_MIN: f32 = 0.4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Source {
    User,
    Prev,
    Default,
}

impl Source {
    fn as_str(&self) -> &'static str {
        match self {
            Source::User => "user_text",
            Source::Prev => "previous_result",
            Source::Default => "approved_default",
        }
    }
}

struct Ctx {
    prevs: Vec<String>,
    allow_defaults: bool,
    today: (i64, i64, i64),
    used: HashSet<(usize, usize, usize)>,
    diags: Vec<(String, String)>,
    sources: HashMap<String, Source>,
    /// Total bind_value entries across all combinator trials: bounds
    /// work when nested oneOf/anyOf branches multiply attempts.
    visits: usize,
}

impl Ctx {
    fn diag(&mut self, path: &str, reason: &str) {
        if self.diags.len() < MAX_DIAGS {
            self.diags.push((path.to_string(), reason.to_string()));
        }
    }
    fn is_used(&self, text_id: usize, span: (usize, usize)) -> bool {
        self.used.contains(&(text_id, span.0, span.1))
    }
    fn mark_used(&mut self, text_id: usize, span: (usize, usize)) {
        self.used.insert((text_id, span.0, span.1));
    }
}


mod schema;
mod span;

use schema::*;
use span::*;

// ---------- binding ----------


mod array;
mod object;
mod scalar;

use array::*;
use object::*;
use scalar::*;

fn bind_value(
    schema: &Value,
    root: &Value,
    text: &str,
    text_id: usize,
    ctx: &mut Ctx,
    prop_name: &str,
    required: bool,
    path: &str,
    depth: usize,
) -> Option<Value> {
    if depth > MAX_DEPTH {
        ctx.diag(path, "schema depth exceeded");
        return None;
    }
    ctx.visits += 1;
    if ctx.visits > 20_000 {
        ctx.diag(path, "bind visit budget exceeded");
        return None;
    }
    let eff = effective(schema, root, depth);
    if let Some(anyof) = eff.get("anyOf").and_then(|v| v.as_array()) {
        for branch in anyof {
            let saved_used = ctx.used.clone();
            let saved_diags = ctx.diags.len();
            if let Some(v) = bind_value(branch, root, text, text_id, ctx, prop_name, required, path, depth + 1) {
                return Some(v);
            }
            ctx.used = saved_used;
            ctx.diags.truncate(saved_diags);
        }
        ctx.diag(path, "no anyOf branch matched");
        return None;
    }
    if let Some(oneof) = eff.get("oneOf").and_then(|v| v.as_array()) {
        let mut hits: Vec<(Value, HashSet<(usize, usize, usize)>, usize)> = Vec::new();
        for branch in oneof {
            let saved_used = ctx.used.clone();
            let saved_diags = ctx.diags.len();
            if let Some(v) = bind_value(branch, root, text, text_id, ctx, prop_name, required, path, depth + 1) {
                hits.push((v, ctx.used.clone(), saved_diags));
            }
            ctx.used = saved_used;
            ctx.diags.truncate(saved_diags);
        }
        if hits.len() == 1 {
            let (v, used, dlen) = hits.into_iter().next().unwrap();
            ctx.used = used;
            ctx.diags.truncate(dlen);
            return Some(v);
        }
        if hits.len() > 1 {
            ctx.diag(path, &format!("oneOf ambiguous ({} branches matched)", hits.len()));
        } else {
            ctx.diag(path, "no oneOf branch matched");
        }
        return None;
    }
    let typ = eff.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let is_object = typ == "object" || typ == "dict"
        || eff.get("properties").is_some();
    if is_object {
        return bind_object(&eff, root, text, text_id, ctx, path, depth).map(|(v, _)| v);
    }
    if typ == "array" || typ == "tuple" || eff.get("items").is_some()
        || eff.get("prefixItems").is_some() {
        return bind_array(&eff, root, text, text_id, ctx, prop_name, path, depth);
    }
    bind_scalar(&eff, text, text_id, ctx, prop_name, required)
}


#[no_mangle]
pub unsafe extern "C" fn rb_bind_arguments(
    spec: *const u8,
    spec_len: usize,
    text: *const u8,
    text_len: usize,
    prevs: *const u8,
    prevs_len: usize,
    prev_off: *const u32,
    n_prevs: usize,
    allow_defaults: u8,
    today: *const u8,
    today_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    // A panic across FFI is process UB; contain it and report failure
    // so the Python side falls back to its own extractor.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rb_bind_inner(
            spec, spec_len, text, text_len, prevs, prevs_len, prev_off,
            n_prevs, allow_defaults, today, today_len, out_buf, out_len,
        )
    })) {
        Ok(rc) => rc,
        Err(_) => -5,
    }
}

fn rb_bind_inner(
    spec: *const u8,
    spec_len: usize,
    text: *const u8,
    text_len: usize,
    prevs: *const u8,
    prevs_len: usize,
    prev_off: *const u32,
    n_prevs: usize,
    allow_defaults: u8,
    today: *const u8,
    today_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if spec.is_null() || text.is_null() || out_buf.is_null() || out_len.is_null() {
        return -1;
    }
    // Hard caps: beyond these the caller falls back to Python.
    if spec_len > 1_048_576
        || text_len > 262_144
        || prevs_len > 1_048_576
        || n_prevs > 64
        || today_len > 32
    {
        return -4;
    }
    let spec_bytes: &[u8] = unsafe { std::slice::from_raw_parts(spec, spec_len) };
    let text_bytes: &[u8] = unsafe { std::slice::from_raw_parts(text, text_len) };
    let root: Value = match serde_json::from_slice(spec_bytes) {
        Ok(v) => v,
        Err(_) => return -2,
    };
    let user_text = String::from_utf8_lossy(text_bytes).into_owned();
    let mut prev_strs: Vec<String> = Vec::new();
    if n_prevs > 0 {
        if prevs.is_null() || prev_off.is_null() {
            return -1;
        }
        let pblob: &[u8] = unsafe { std::slice::from_raw_parts(prevs, prevs_len) };
        let poff: &[u32] = unsafe { std::slice::from_raw_parts(prev_off, n_prevs + 1) };
        if poff[0] != 0
            || *poff.last().unwrap_or(&0) as usize != prevs_len
            || poff.windows(2).any(|w| w[0] > w[1])
        {
            return -4;
        }
        for i in 0..n_prevs {
            let (s, e) = (poff[i] as usize, poff[i + 1] as usize);
            prev_strs.push(String::from_utf8_lossy(&pblob[s..e]).into_owned());
        }
    }
    let today_str = if today.is_null() {
        String::new()
    } else {
        let tb: &[u8] = unsafe { std::slice::from_raw_parts(today, today_len) };
        String::from_utf8_lossy(tb).into_owned()
    };
    let today = parse_today(&today_str).unwrap_or((1970, 1, 1));
    let params_schema = root
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    let tool_name = root
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut ctx = Ctx {
        prevs: prev_strs,
        allow_defaults: allow_defaults != 0,
        today,
        used: HashSet::new(),
        diags: Vec::new(),
        sources: HashMap::new(),
        visits: 0,
    };
    let eff = effective(&params_schema, &root, 0);
    let (bound_obj, missing) = if eff.get("properties").is_some() || eff.get("type").and_then(|v| v.as_str()) == Some("object") {
        match bind_object(&eff, &root, &user_text, 0, &mut ctx, "", 0) {
            Some((v, m)) => (v, m),
            None => (json!({}), Vec::new()),
        }
    } else {
        match bind_value(&params_schema, &root, &user_text, 0, &mut ctx, "value", true, "", 0) {
            Some(v) => {
                let mut m = Map::new();
                m.insert("value".to_string(), v);
                (Value::Object(m), Vec::new())
            }
            None => (json!({}), Vec::new()),
        }
    };
    let mut violations: Vec<String> = Vec::new();
    validate(&bound_obj, &params_schema, &root, "", &mut violations, 0);
    let mut invalid: Vec<String> = Vec::new();
    for vio in &violations {
        let p = vio.split(':').next().unwrap_or("");
        let top = top_segment(p);
        if !top.is_empty() && !invalid.contains(&top) {
            invalid.push(top);
        }
    }
    let mut arguments = Map::new();
    if let Some(obj) = bound_obj.as_object() {
        for (k, v) in obj {
            let src = ctx
                .sources
                .get(k)
                .map(|s| s.as_str())
                .unwrap_or("user_text");
            arguments.insert(
                k.clone(),
                json!({"value": v.clone(), "source": src}),
            );
        }
    }
    let diagnostics: Vec<Value> = ctx
        .diags
        .iter()
        .map(|(p, r)| json!({"property": p, "reason": r}))
        .collect();
    let ir = json!({
        "tool": tool_name,
        "arguments": arguments,
        "missing_required": missing,
        "invalid": invalid,
        "violations": violations,
        "schema_valid": false, // patched below
        "diagnostics": diagnostics,
    });
    let mut ir = ir;
    let valid = ir["missing_required"].as_array().map_or(false, |a| a.is_empty())
        && ir["violations"].as_array().map_or(false, |a| a.is_empty());
    ir["schema_valid"] = json!(valid);
    let bytes = match serde_json::to_vec(&ir) {
        Ok(b) => b,
        Err(_) => return -3,
    };
    let mut boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    unsafe {
        *out_buf = ptr;
        *out_len = len;
    }
    0
}

fn parse_today(s: &str) -> Option<(i64, i64, i64)> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = s[0..4].parse().ok()?;
    let m: i64 = s[5..7].parse().ok()?;
    let d: i64 = s[8..10].parse().ok()?;
    if valid_date(y, m, d) {
        Some((y, m, d))
    } else {
        None
    }
}


#[cfg(test)]
mod tests;
