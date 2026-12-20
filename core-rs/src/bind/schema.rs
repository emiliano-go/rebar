//! Schema resolution (refs, allOf merge) and validation.
//! Split from bind.rs (see docs/phase2-rust-binding-plan.md).
use super::span::{re_email, valid_date};
use super::MAX_DEPTH;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// A JSON Schema type name folded to the family the binder understands.
///
/// Schemas come from many ecosystems and spell the same type differently:
/// a Java function doc says `String`, `Boolean`, `Integer` or `ArrayList`,
/// a hand-written schema may say `str`, `long` or `HashMap`.  Case and
/// dialect are not semantics, so every type decision goes through here.
pub(super) fn normalize_type(t: &str) -> String {
    match t.trim().to_ascii_lowercase().as_str() {
        "str" | "char" | "character" | "text" => "string".to_string(),
        "bool" => "boolean".to_string(),
        "int" | "long" | "short" | "byte" | "biginteger" => "integer".to_string(),
        "double" | "decimal" | "bigdecimal" => "number".to_string(),
        "arraylist" | "list" | "set" | "collection" => "array".to_string(),
        "map" | "hashmap" | "jsonobject" | "json" => "object".to_string(),
        other => other.to_string(),
    }
}

/// The effective type name of a schema, normalized; `""` when undeclared.
pub(super) fn type_name(schema: &Value) -> String {
    match schema.get("type") {
        Some(Value::String(s)) => normalize_type(s),
        Some(Value::Array(list)) => list
            .iter()
            .filter_map(|v| v.as_str())
            .map(normalize_type)
            .find(|t| t != "null")
            .unwrap_or_default(),
        _ => String::new(),
    }
}

/// Compiled-pattern cache: validation runs per call, schemas repeat.
fn cached_pattern(pat: &str) -> Option<regex::Regex> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<regex::Regex>>>> =
        OnceLock::new();
    let cell = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cell.lock().unwrap().get(pat) {
        return v.clone();
    }
    let compiled = regex::Regex::new(pat).ok();
    cell.lock().unwrap().insert(pat.to_string(), compiled.clone());
    compiled
}

// ---------- schema resolution ----------

pub(super) fn resolve_ref<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a Value> {
    let mut cur = schema;
    for _ in 0..32 {
        let r = match cur.get("$ref").and_then(|v| v.as_str()) {
            Some(r) => r,
            None => return Some(cur),
        };
        if r == "#" {
            return Some(root);
        }
        let path = r.strip_prefix("#/")?;
        let mut node = root;
        for seg in path.split('/') {
            let seg = seg.replace("~1", "/").replace("~0", "~");
            node = node.get(&seg)?;
        }
        cur = node;
    }
    None
}

pub(super) fn merge(a: &Value, b: &Value) -> Value {
    let mut out = a.clone();
    let (Some(om), Some(bm)) = (out.as_object_mut(), b.as_object()) else {
        return b.clone();
    };
    for (k, v) in bm {
        match k.as_str() {
            "properties" => {
                let dst = om.entry("properties").or_insert_with(|| json!({}));
                if let (Some(dm), Some(sm)) = (dst.as_object_mut(), v.as_object()) {
                    for (pk, pv) in sm {
                        dm.insert(pk.clone(), pv.clone());
                    }
                }
            }
            "required" => {
                let dst = om.entry("required").or_insert_with(|| json!([]));
                if let (Some(da), Some(sa)) = (dst.as_array_mut(), v.as_array()) {
                    for it in sa {
                        if !da.contains(it) {
                            da.push(it.clone());
                        }
                    }
                }
            }
            _ => {
                om.insert(k.clone(), v.clone());
            }
        }
    }
    out
}

pub(super) fn effective<'a>(
    schema: &'a Value,
    root: &'a Value,
    depth: usize,
) -> std::borrow::Cow<'a, Value> {
    if depth > MAX_DEPTH {
        return std::borrow::Cow::Borrowed(schema);
    }
    let resolved = resolve_ref(root, schema).unwrap_or(schema);
    if let Some(allof) = resolved.get("allOf").and_then(|v| v.as_array()) {
        let mut acc = resolved.clone();
        if let Some(o) = acc.as_object_mut() {
            o.remove("allOf");
        }
        for sub in allof {
            acc = merge(&acc, &effective(sub, root, depth + 1));
        }
        std::borrow::Cow::Owned(acc)
    } else {
        std::borrow::Cow::Borrowed(resolved)
    }
}

// ---------- validation ----------

pub(super) fn type_ok(v: &Value, t: &str) -> bool {
    let t = normalize_type(t);
    match (v, t.as_str()) {
        (Value::String(_), "string") => true,
        (Value::Bool(_), "boolean") => true,
        (Value::Object(_), "object") => true,
        (Value::Object(_), "dict") => true,
        (Value::Array(_), "array") => true,
        (Value::Array(_), "tuple") => true,
        (_, "any") => true,
        (Value::Null, "null") => true,
        (Value::Number(_), "float") => true,
        (Value::Number(_), "number") => true,
        (Value::Number(n), "integer") => {
            n.is_i64() || n.is_u64() || n.as_f64().map_or(false, |f| f.fract() == 0.0)
        }
        _ => false,
    }
}

pub(super) fn format_ok(s: &str, fmt: &str) -> bool {
    match fmt {
        "date" => {
            let p = |r: std::ops::Range<usize>| {
                s.get(r).and_then(|x| x.parse::<i64>().ok()).unwrap_or(0)
            };
            s.len() == 10
                && s.as_bytes()[4] == b'-'
                && s.as_bytes()[7] == b'-'
                && valid_date(p(0..4), p(5..7), p(8..10))
        }
        "date-time" => {
            // `get` rather than `&s[..10]`: a multibyte character can
            // straddle byte 10, and a slice there panics inside a char.
            s.len() >= 19
                && s.get(..10).is_some_and(|head| format_ok(head, "date"))
                && (s.as_bytes()[10] == b'T' || s.as_bytes()[10] == b' ')
        }
        "time" => {
            let parts: Vec<&str> = s.split(':').collect();
            parts.len() >= 2
                && parts[0].parse::<i64>().map_or(false, |h| (0..=23).contains(&h))
                && parts[1].chars().take(2).all(|c| c.is_ascii_digit())
        }
        "email" => re_email().is_match(s),
        "uri" | "uri-reference" | "url" => {
            s.contains("://") || s.starts_with('/')
        }
        "uuid" => {
            let re = regex::Regex::new(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$").unwrap();
            re.is_match(s)
        }
        _ => true,
    }
}

pub(super) fn validate(v: &Value, schema: &Value, root: &Value, path: &str, out: &mut Vec<String>, depth: usize) {
    if depth > MAX_DEPTH {
        out.push(format!("{}: schema depth exceeded", path));
        return;
    }
    let Some(sch) = resolve_ref(root, schema) else {
        out.push(format!("{}: unresolvable $ref", path));
        return;
    };
    if let Some(allof) = sch.get("allOf").and_then(|x| x.as_array()) {
        for sub in allof {
            validate(v, sub, root, path, out, depth + 1);
        }
    }
    if let Some(anyof) = sch.get("anyOf").and_then(|x| x.as_array()) {
        let ok = anyof.iter().any(|sub| {
            let mut tmp = Vec::new();
            validate(v, sub, root, path, &mut tmp, depth + 1);
            tmp.is_empty()
        });
        if !ok {
            out.push(format!("{}: matches no anyOf branch", path));
        }
    }
    if let Some(oneof) = sch.get("oneOf").and_then(|x| x.as_array()) {
        let n = oneof
            .iter()
            .filter(|sub| {
                let mut tmp = Vec::new();
                validate(v, sub, root, path, &mut tmp, depth + 1);
                tmp.is_empty()
            })
            .count();
        if n != 1 {
            out.push(format!("{}: matches {} oneOf branches (want exactly 1)", path, n));
        }
    }
    if let Some(en) = sch.get("enum").and_then(|x| x.as_array()) {
        if !en.iter().any(|e| e == v) {
            out.push(format!("{}: not in enum", path));
        }
    }
    let t = type_name(sch);
    if !t.is_empty() {
        if !type_ok(v, &t) {
            out.push(format!("{}: expected {}", path, t));
            return;
        }
    }
    if let Some(n) = v.as_f64() {
        if let Some(mn) = sch.get("minimum").and_then(|x| x.as_f64()) {
            let excl = sch.get("exclusiveMinimum").and_then(|x| x.as_bool()).unwrap_or(false);
            if n < mn || (excl && n == mn) {
                out.push(format!("{}: below minimum", path));
            }
        }
        if let Some(mx) = sch.get("maximum").and_then(|x| x.as_f64()) {
            let excl = sch.get("exclusiveMaximum").and_then(|x| x.as_bool()).unwrap_or(false);
            if n > mx || (excl && n == mx) {
                out.push(format!("{}: above maximum", path));
            }
        }
        if let Some(exmn) = sch.get("exclusiveMinimum").and_then(|x| x.as_f64()) {
            if n <= exmn {
                out.push(format!("{}: at or below exclusive minimum", path));
            }
        }
        if let Some(exmx) = sch.get("exclusiveMaximum").and_then(|x| x.as_f64()) {
            if n >= exmx {
                out.push(format!("{}: at or above exclusive maximum", path));
            }
        }
        if let Some(mult) = sch.get("multipleOf").and_then(|x| x.as_f64()) {
            if mult != 0.0 {
                let q = n / mult;
                if (q - q.round()).abs() > 1e-9 {
                    out.push(format!("{}: not a multiple of {}", path, mult));
                }
            }
        }
    }
    if let Some(s) = v.as_str() {
        let chars = s.chars().count() as i64;
        if let Some(mn) = sch.get("minLength").and_then(|x| x.as_i64()) {
            if chars < mn {
                out.push(format!("{}: shorter than minLength", path));
            }
        }
        if let Some(mx) = sch.get("maxLength").and_then(|x| x.as_i64()) {
            if chars > mx {
                out.push(format!("{}: longer than maxLength", path));
            }
        }
        if let Some(pat) = sch.get("pattern").and_then(|x| x.as_str()) {
            match cached_pattern(pat) {
                Some(re) => {
                    if !re.is_match(s) {
                        out.push(format!("{}: does not match pattern", path));
                    }
                }
                None => out.push(format!("{}: invalid pattern in schema", path)),
            }
        }
        if let Some(fmt) = sch.get("format").and_then(|x| x.as_str()) {
            if !format_ok(s, fmt) {
                out.push(format!("{}: not a valid {}", path, fmt));
            }
        }
    }
    if let Some(arr) = v.as_array() {
        if let Some(mn) = sch.get("minItems").and_then(|x| x.as_u64()) {
            if (arr.len() as u64) < mn {
                out.push(format!("{}: fewer than minItems", path));
            }
        }
        if let Some(mx) = sch.get("maxItems").and_then(|x| x.as_u64()) {
            if (arr.len() as u64) > mx {
                out.push(format!("{}: more than maxItems", path));
            }
        }
        if let Some(items) = sch.get("items") {
            for (i, it) in arr.iter().enumerate() {
                validate(it, items, root, &format!("{}[{}]", path, i), out, depth + 1);
            }
        }
    }
    if let Some(obj) = v.as_object() {
        if let Some(req) = sch.get("required").and_then(|x| x.as_array()) {
            for r in req {
                if let Some(rs) = r.as_str() {
                    if !obj.contains_key(rs) {
                        out.push(format!("{}: missing required property", join_path(path, rs)));
                    }
                }
            }
        }
        let props = sch.get("properties").and_then(|x| x.as_object());
        for (k, val) in obj {
            match props.and_then(|p| p.get(k)) {
                Some(ps) => validate(val, ps, root, &join_path(path, k), out, depth + 1),
                None => {
                    if sch.get("additionalProperties").and_then(|x| x.as_bool()) == Some(false) {
                        out.push(format!("{}: additional property not allowed", join_path(path, k)));
                    }
                }
            }
        }
    }
}

pub(super) fn join_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{}.{}", path, key)
    }
}

pub(super) fn top_segment(path: &str) -> String {
    path.split(|c| c == '.' || c == '[').next().unwrap_or(path).to_string()
}
