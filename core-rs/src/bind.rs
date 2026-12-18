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

fn enum_value(schema: &Value, text: &str) -> Option<(Value, (usize, usize))> {
    let en = schema.get("enum")?.as_array()?;
    let low = ascii_lower(text);
    for e in en {
        let rendered = match e {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Null => "null".to_string(),
            _ => continue,
        };
        let needle = ascii_lower(&rendered);
        if let Some((s, en2)) = find_word(&low, &needle).first() {
            return Some((e.clone(), (*s, *en2)));
        }
        if !rendered.contains(' ') && needle.len() >= 3 {
            if let Some(pos) = low.find(&needle) {
                return Some((e.clone(), (pos, pos + needle.len())));
            }
        }
    }
    None
}

fn bind_scalar(
    schema: &Value,
    text: &str,
    text_id: usize,
    ctx: &mut Ctx,
    prop_name: &str,
    required: bool,
) -> Option<Value> {
    let desc = schema.get("description").and_then(|v| v.as_str()).unwrap_or("");
    let hint = ascii_lower(&format!("{} {}", prop_name, desc));
    let typ = schema.get("type").and_then(|v| v.as_str()).unwrap_or("string");

    if let Some((v, span)) = enum_value(schema, text) {
        ctx.mark_used(text_id, span);
        return Some(v);
    }
    if typ == "number" || typ == "integer" || typ == "float" {
        let (v, span) = pick_number(text, text_id, ctx, prop_name, schema, desc)?;
        ctx.mark_used(text_id, span);
        return Some(if typ == "integer" && v.fract() == 0.0 {
            json!(v as i64)
        } else {
            json!(v)
        });
    }
    if typ == "boolean" {
        let low = ascii_lower(text);
        if ["no", "false", "not", "don't", "never"].iter().any(|w| !find_word(&low, w).is_empty()) {
            return Some(json!(false));
        }
        if ["yes", "true", "always", "do"].iter().any(|w| !find_word(&low, w).is_empty()) {
            return Some(json!(true));
        }
        return None;
    }
    // string (or untyped): typed spans by hint, then cues, then gates.
    // A hinted typed strategy that finds nothing must not fall through
    // to free-form spans below: typed_attempted gates prep_tail.
    let mut typed_attempted = false;
    if hint_contains(&hint, &["mail", "address"]) {
        typed_attempted = true;
        if let Some(m) = re_email().find(text) {
            ctx.mark_used(text_id, (m.start(), m.end()));
            return Some(json!(m.as_str()));
        }
    }
    if hint_contains(&hint, &["url", "link", "href", "site", "page"]) {
        typed_attempted = true;
        if let Some(m) = re_url().find(text) {
            if !ctx.is_used(text_id, (m.start(), m.end())) {
                ctx.mark_used(text_id, (m.start(), m.end()));
                return Some(json!(m.as_str()));
            }
        }
    }
    // The property's own name decides: a `path` whose description happens to
    // mention glob support is still a path, while `pattern` is a pattern even
    // though its description says "files".
    if hint_contains(&ascii_lower(prop_name), &["pattern", "glob", "wildcard", "match"]) {
        // A pattern argument takes the wildcard the person typed, not the
        // first path in the sentence: search_files' glob used to become the
        // search directory because its description mentions "files".
        typed_attempted = true;
        if let Some(caps) = re_glob().captures(text) {
            let g = caps.get(1).unwrap();
            let span = (g.start(), g.end());
            if !ctx.is_used(text_id, span) {
                ctx.mark_used(text_id, span);
                return Some(json!(g.as_str().trim_end_matches(|c| ",.;:".contains(c))));
            }
        }
    }
    if hint_contains(&hint, &["path", "file", "dir", "folder"]) {
        if let Some(caps) = re_pathish().captures(text) {
            let g = caps.get(1).unwrap();
            let span = (g.start(), g.end());
            if !ctx.is_used(text_id, span) {
                ctx.mark_used(text_id, span);
                return Some(json!(g.as_str().trim_end_matches(|c| ",.;:".contains(c))));
            }
        }
    }
    if hint_contains(&hint, &["repo", "repository", "project"]) {
        if let Some(caps) = re_repoish().captures(text) {
            let g = caps.get(0).unwrap();
            if !g.as_str().chars().next().map_or(false, |c| c.is_ascii_digit()) {
                ctx.mark_used(text_id, (g.start(), g.end()));
                return Some(json!(g.as_str()));
            }
        }
    }
    if hint_contains(&hint, &["date", "day", "when", "due", "deadline", "start", "end", "birthday", "schedul"]) {
        typed_attempted = true;
        if let Some((v, span)) = date_span(text, ctx.today) {
            ctx.mark_used(text_id, span);
            return Some(json!(v));
        }
    }
    if hint.contains("time") || hint.contains("hour") || hint.contains("clock") {
        typed_attempted = true;
        if let Some((v, span)) = time_span(text) {
            ctx.mark_used(text_id, span);
            return Some(json!(v));
        }
    }
    if hint_contains(&hint, &["amount", "price", "cost", "total", "budget", "value", "salary", "fee", "spend"]) {
        typed_attempted = true;
        if let Some(caps) = re_money().captures(text) {
            let m = caps.get(0).unwrap();
            ctx.mark_used(text_id, (m.start(), m.end()));
            return Some(json!(m.as_str()));
        }
    }
    if hint_contains(&hint, &["count", "number", "qty", "quantity", "limit", "size", "age", "year", "page", "top_k", "max"])
        || hint.ends_with("id")
    {
        typed_attempted = true;
        let cands = num_candidates(text, ctx, text_id);
        if let Some((_v, span, raw)) = cands.first() {
            ctx.mark_used(text_id, *span);
            return Some(json!(raw));
        }
    }
    if hint_contains(&hint, &["expression", "formula", "equation"]) {
        if let Some((v, span)) = expr_span(text, ctx, text_id) {
            ctx.mark_used(text_id, span);
            return Some(json!(v));
        }
    }
    // Property-proximity span, then strong discourse cues.
    if let Some((v, span)) = prop_proximity_span(text, prop_name, ctx, text_id) {
        ctx.mark_used(text_id, span);
        return Some(json!(v));
    }
    let strong: Vec<String> = ["titled", "called", "named", "saying",
                               "described as", "that says", "with body", "body"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    if let Some((v, span)) = cue_span(text, &strong, ctx, text_id) {
        ctx.mark_used(text_id, span);
        return Some(json!(v));
    }
    // Recipient/name props may take a proper-name span ("send Ana a
    // message" -> to=Ana): first capitalised sequence not at the
    // sentence start, unused so far.
    if hint_contains(&hint, &["recipient", "contact", "person"])
        || prop_name == "to"
        || prop_name.ends_with("_to")
    {
        for m in re_proper().find_iter(text) {
            if m.start() == 0 {
                continue;
            }
            let span = (m.start(), m.end());
            if !ctx.is_used(text_id, span) {
                ctx.mark_used(text_id, span);
                return Some(json!(m.as_str()));
            }
        }
    }
    // Required props may take a preposition tail ("in Berlin", "of AAPL"),
    // unless a typed hint already claimed this property and found nothing.
    if required && !typed_attempted {
        if let Some((v, span)) = prep_tail(text, ctx, text_id) {
            ctx.mark_used(text_id, span);
            return Some(json!(v));
        }
    }
    let weak: Vec<String> = ["for", "to", "about", "with", "regarding", "into"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    if let Some((v, span)) = cue_span(text, &weak, ctx, text_id) {
        ctx.mark_used(text_id, span);
        return Some(json!(v));
    }
    // Free-text gate (mirrors extract): required-or-named text fields
    // may take a quoted/path/repo span or a discourse-cue phrase.
    let text_like = hint_contains(&hint, &["title", "name", "summar", "label", "subject", "body", "content", "message", "query", "text", "note", "desc"]);
    let low = ascii_lower(text);
    let name_present = !find_word(&low, &prop_name.replace('_', " ")).is_empty();
    if required || name_present {
        if text_like {
            if let Some(caps) = re_quoted().captures(text) {
                let g = caps.get(1).unwrap();
                ctx.mark_used(text_id, (g.start(), g.end()));
                return Some(json!(g.as_str().trim().to_string()));
            }
            if hint_contains(&hint, &["path", "file", "dir", "folder"]) {
                if let Some(caps) = re_pathish().captures(text) {
                    let g = caps.get(1).unwrap();
                    let span = (g.start(), g.end());
                    if !ctx.is_used(text_id, span) {
                        ctx.mark_used(text_id, span);
                        return Some(json!(g.as_str().trim_end_matches(|c| ",.;:".contains(c))));
                    }
                }
            }
            if hint_contains(&hint, &["repo", "repository", "project"]) {
                if let Some(caps) = re_repoish().captures(text) {
                    let g = caps.get(0).unwrap();
                    // avoid binding a bare date's slashes as a repo
                    if !g.as_str().chars().next().map_or(false, |c| c.is_ascii_digit()) {
                        ctx.mark_used(text_id, (g.start(), g.end()));
                        return Some(json!(g.as_str()));
                    }
                }
            }
        }
    }
    None
}

fn expr_span(text: &str, ctx: &Ctx, text_id: usize) -> Option<(String, (usize, usize))> {
    let mut best: Option<(String, (usize, usize))> = None;
    for m in re_expr().find_iter(text) {
        let s = m.as_str();
        if s.len() < 3 || !s.contains(['+', '-', '*', '/']) {
            continue;
        }
        if ctx.is_used(text_id, (m.start(), m.end())) {
            continue;
        }
        let trimmed = s.trim_end_matches(|c: char| c.is_whitespace() || "+-*/().".contains(c));
        if trimmed.len() < 3 {
            continue;
        }
        if best.as_ref().map_or(true, |(bs, _)| trimmed.len() > bs.len()) {
            best = Some((trimmed.to_string(), (m.start(), m.start() + trimmed.len())));
        }
    }
    best
}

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

fn bind_object(
    schema: &Value,
    root: &Value,
    text: &str,
    text_id: usize,
    ctx: &mut Ctx,
    path: &str,
    depth: usize,
) -> Option<(Value, Vec<String>)> {
    let props = schema.get("properties").and_then(|v| v.as_object())?;
    let required: Vec<String> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let mut out = Map::new();
    let mut missing: Vec<String> = Vec::new();
    let join = |p: &str, k: &str| if p.is_empty() { k.to_string() } else { format!("{}.{}", p, k) };

    // between-pair pre-pass (user text only): min gets A, max gets B.
    if text_id == 0 {
        if let Some(caps) = re_between().captures(text) {
            let (ga, gb) = (caps.get(1).unwrap(), caps.get(2).unwrap());
            let mut min_prop: Option<String> = None;
            let mut max_prop: Option<String> = None;
            for (pname, ps) in props {
                let desc = ps.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let hay = ascii_lower(&format!("{} {}", pname, desc));
                if min_prop.is_none()
                    && hint_contains(&hay, &["minimum", "at least", "from", "start", "low"])
                    && !hint_contains(&hay, &["maximum", "at most"])
                {
                    min_prop = Some(pname.clone());
                }
                if max_prop.is_none()
                    && hint_contains(&hay, &["maximum", "max", "at most", "up to", "limit"])
                {
                    max_prop = Some(pname.clone());
                }
            }
            let num = |g: &regex::Match| g.as_str().parse::<f64>().ok();
            if let (Some(pn), Some(v)) = (&min_prop, num(&ga)) {
                let is_int = props[pn].get("type").and_then(|t| t.as_str()) == Some("integer");
                out.insert(pn.clone(), if is_int && v.fract() == 0.0 { json!(v as i64) } else { json!(v) });
                ctx.mark_used(text_id, (ga.start(), ga.end()));
                ctx.sources.insert(join(path, pn), Source::User);
            }
            if let (Some(px), Some(v)) = (&max_prop, num(&gb)) {
                if Some(px) != min_prop.as_ref() {
                    let is_int = props[px].get("type").and_then(|t| t.as_str()) == Some("integer");
                    out.insert(px.clone(), if is_int && v.fract() == 0.0 { json!(v as i64) } else { json!(v) });
                    ctx.mark_used(text_id, (gb.start(), gb.end()));
                    ctx.sources.insert(join(path, px), Source::User);
                }
            }
        }
    }

    // Required properties bind first so optional ones cannot steal
    // their spans (a free "body" must not take the titled span).
    let ordered: Vec<(&String, &Value)> = props
        .iter()
        .filter(|(n, _)| required.iter().any(|r| r == *n))
        .chain(props.iter().filter(|(n, _)| !required.iter().any(|r| r == *n)))
        .collect();
    for (pname, ps) in ordered {
        if out.contains_key(pname) {
            continue;
        }
        // Named key/value pairs ("width of 20ft", "'name': 'John Doe'"): a
        // property the sentence names explicitly takes the value that
        // follows its name, before the generic span heuristics run. The
        // value stays a span of the text, never an invented one.
        let key = pname.replace('_', " ");
        let eff_ps = effective(ps, root, depth + 1);
        let ptyp = eff_ps.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let scalar = matches!(ptyp, "string" | "number" | "integer" | "float")
            && eff_ps.get("properties").is_none()
            && eff_ps.get("items").is_none();
        let numeric = matches!(ptyp, "number" | "integer" | "float");
        let pat = if numeric {
            format!(r#"(?i)["']?\b{}\b["']?\s*(?::|=|is|of)?\s*(-?\d+(?:\.\d+)?)"#,
                    regex::escape(&key))
        } else {
            format!(r#"(?i)["']?\b{}\b["']?\s*(?::|=|is|of)\s*(?:["']([^"']+)["']|([^,;]+))"#,
                    regex::escape(&key))
        };
        if scalar {
        if let Ok(rx) = regex::Regex::new(&pat) {
            if let Some(caps) = rx.captures(text) {
                let vmatch = if numeric {
                    caps.get(1)
                } else {
                    caps.get(1).or_else(|| caps.get(2))
                };
                if let Some(vm) = vmatch {
                    let raw = vm.as_str().trim();
                    let val = if numeric {
                        raw.trim_matches(|c: char| !c.is_ascii_digit()
                                         && c != '.' && c != '-')
                            .parse::<f64>()
                            .ok()
                            .map(|v| if ptyp == "integer" && v.fract() == 0.0 {
                                json!(v as i64)
                            } else {
                                json!(v)
                            })
                    } else {
                        let head = raw.split(" and ").next().unwrap_or(raw);
                        let words: Vec<&str> =
                            head.split_whitespace().take(5).collect();
                        let v = words.join(" ").trim_matches(
                            |c: char| c.is_whitespace() || ",.;:?!'\"".contains(c))
                            .to_string();
                        if v.is_empty() { None } else { Some(json!(v)) }
                    };
                    if let Some(val) = val {
                        ctx.mark_used(text_id, (vm.start(), vm.end()));
                        ctx.sources.insert(join(path, pname), Source::User);
                        out.insert(pname.clone(), val);
                        continue;
                    }
                }
            }
        }
        }
        let req = required.iter().any(|r| r == pname);
        let ppath = join(path, pname);
        let mut bound: Option<Value> = None;
        let mut source = Source::User;
        if let Some(v) = bind_value(ps, root, text, text_id, ctx, pname, req, &ppath, depth + 1) {
            bound = Some(v);
        } else {
            for (i, prev) in ctx.prevs.clone().iter().enumerate() {
                if let Some(v) = bind_value(ps, root, prev, i + 1, ctx, pname, req, &ppath, depth + 1) {
                    bound = Some(v);
                    source = Source::Prev;
                    break;
                }
            }
        }
        if bound.is_none() && ctx.allow_defaults {
            if let Some(d) = ps.get("default") {
                bound = Some(d.clone());
                source = Source::Default;
            }
        }
        match bound {
            Some(v) => {
                ctx.sources.insert(ppath.clone(), source);
                out.insert(pname.clone(), v);
            }
            None => {
                if req {
                    ctx.diag(&ppath, "no value found");
                    missing.push(ppath);
                }
            }
        }
    }
    Some((Value::Object(out), missing))
}

fn array_clauses(text: &str, prop_name: &str) -> Vec<(String, (usize, usize))> {
    // Clauses before the property's own mention belong to sibling
    // arguments ("city Berlin, tags alpha, beta" - the city clause is
    // not a tag). When the property is named, start there.
    let clauses = split_clauses(text);
    let parts = stem_tokens(prop_name);
    if parts.is_empty() {
        return clauses;
    }
    for (i, (clause, _span)) in clauses.iter().enumerate() {
        let toks = stem_tokens(clause);
        if parts.iter().any(|p| toks.contains(p)) {
            return clauses[i..].to_vec();
        }
    }
    clauses
}

fn bind_array(
    schema: &Value,
    root: &Value,
    text: &str,
    text_id: usize,
    ctx: &mut Ctx,
    prop_name: &str,
    path: &str,
    depth: usize,
) -> Option<Value> {
    // Tuple form: items is a list of schemas (draft-4) or prefixItems is.
    let tuple: Option<Vec<Value>> = match schema.get("items") {
        Some(Value::Array(a)) => Some(a.clone()),
        _ => schema.get("prefixItems").and_then(|v| v.as_array()).cloned(),
    };
    if let Some(ts) = tuple {
        let clauses = array_clauses(text, prop_name);
        let mut out = Vec::new();
        for (i, (clause, _span)) in clauses.iter().enumerate() {
            let Some(sch) = ts.get(i).or_else(|| ts.last()) else {
                continue;
            };
            let saved_used = std::mem::take(&mut ctx.used);
            let v = bind_value(sch, root, clause, text_id, ctx, prop_name, true, path, depth + 1);
            ctx.used = saved_used;
            if let Some(v) = v {
                out.push(v);
            }
        }
        return if out.is_empty() { None } else { Some(Value::Array(out)) };
    }
    // Tuple of one item schema (BFCL's `tuple` with `items: {...}`): the
    // k-th tuple argument is the k-th parenthesized group, not every number
    // in the sentence. A group a sibling already consumed is skipped, so two
    // coordinate properties read the first and second group in turn.
    if schema.get("type").and_then(|v| v.as_str()) == Some("tuple") {
        if let Some(items) = schema.get("items") {
            let eff = effective(items, root, depth + 1);
            let itype = eff.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if itype == "number" || itype == "integer" || itype == "float" {
                for caps in re_paren_group().captures_iter(text) {
                    let whole = caps.get(0).unwrap();
                    let span = (whole.start(), whole.end());
                    if ctx.is_used(text_id, span) {
                        continue;
                    }
                    let gtext = caps.get(1).unwrap().as_str();
                    let saved_used = std::mem::take(&mut ctx.used);
                    let cands = num_candidates(gtext, ctx, text_id);
                    ctx.used = saved_used;
                    if cands.is_empty() {
                        continue;
                    }
                    let mut vals = Vec::new();
                    for (v, sp, _raw) in cands {
                        // a coordinate's hemisphere is its sign: 112.074 W
                        // is -112.074, 33.4484 N stays positive.
                        let tail = gtext[sp.1..].trim_start().to_ascii_lowercase();
                        let word: String =
                            tail.chars().take_while(|c| c.is_alphabetic()).collect();
                        let neg = matches!(word.as_str(), "w" | "s" | "west" | "south");
                        let val = if neg { -v } else { v };
                        vals.push(if itype == "integer" && val.fract() == 0.0 {
                            json!(val as i64)
                        } else {
                            json!(val)
                        });
                    }
                    ctx.mark_used(text_id, span);
                    return Some(Value::Array(vals));
                }
            }
        }
    }
    let items = schema.get("items")?;
    let eff_items = effective(items, root, depth + 1);
    let itype = eff_items.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let is_object = itype == "object" || itype == "dict"
        || eff_items.get("properties").is_some();
    if is_object {
        let clauses = array_clauses(text, prop_name);
        let mut out = Vec::new();
        for (clause, span) in &clauses {
            let saved_used = std::mem::take(&mut ctx.used);
            let v = bind_value(&eff_items, root, clause, text_id, ctx, prop_name, true, path, depth + 1);
            ctx.used = saved_used;
            if let Some(v) = v {
                ctx.mark_used(text_id, *span);
                out.push(v);
            }
        }
        if out.is_empty() {
            return None;
        }
        return Some(Value::Array(out));
    }
    if itype == "array" || eff_items.get("items").is_some() {
        // Nested arrays: one element per clause, bound by the item schema.
        let clauses = array_clauses(text, prop_name);
        let mut out = Vec::new();
        for (clause, _span) in &clauses {
            let saved_used = std::mem::take(&mut ctx.used);
            let v = bind_value(&eff_items, root, clause, text_id, ctx, prop_name, true, path, depth + 1);
            ctx.used = saved_used;
            if let Some(v) = v {
                out.push(v);
            }
        }
        return if out.is_empty() { None } else { Some(Value::Array(out)) };
    }
    // Scalar items: every candidate of the item's own type in the
    // property's region, in text order. One item per clause was the old
    // ceiling - "stops at Santa Barbara and Monterey" is two stops.
    let clauses = array_clauses(text, prop_name);
    if clauses.is_empty() {
        return None;
    }
    let (rs, re_) = (clauses.first().unwrap().1 .0, clauses.last().unwrap().1 .1);
    let region = &text[rs..re_];
    let mut out: Vec<Value> = Vec::new();
    // 1. enum items: every declared value the text mentions, in order.
    if let Some(en) = eff_items.get("enum").and_then(|v| v.as_array()) {
        let low = ascii_lower(region);
        let mut hits: Vec<(usize, Value)> = Vec::new();
        for e in en {
            let rendered = match e {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => continue,
            };
            if rendered.is_empty() {
                continue;
            }
            for (s, _e) in find_word(&low, &ascii_lower(&rendered)) {
                hits.push((s, e.clone()));
            }
        }
        hits.sort_by_key(|h| h.0);
        for (_, v) in hits {
            if !out.contains(&v) {
                out.push(v);
            }
        }
        if !out.is_empty() {
            ctx.mark_used(text_id, (rs, re_));
            return Some(Value::Array(out));
        }
    }
    // 2. quoted spans are explicit items ("'Age', 'Income' and 'Education'").
    if itype == "string" || itype.is_empty() {
        let mut quoted: Vec<(usize, String)> = Vec::new();
        for caps in re_quoted().captures_iter(region) {
            if let Some(g) = caps.get(1) {
                let v = g.as_str().trim();
                if !v.is_empty() {
                    quoted.push((g.start(), v.to_string()));
                }
            }
        }
        if !quoted.is_empty() {
            quoted.sort_by_key(|q| q.0);
            for (_, q) in quoted {
                let q = q.trim_matches(|c: char| c.is_whitespace()
                    || ",.;:?!".contains(c)).to_string();
                if q.is_empty() {
                    continue;
                }
                let v = json!(q);
                if !out.contains(&v) {
                    out.push(v);
                }
            }
            ctx.mark_used(text_id, (rs, re_));
            return Some(Value::Array(out));
        }
    }
    // 3. numeric items: every number in the region, clause order.
    if itype == "number" || itype == "integer" || itype == "float" {
        let saved_used = std::mem::take(&mut ctx.used);
        for (clause, _span) in &clauses {
            for (v, _sp, _raw) in num_candidates(clause, ctx, text_id) {
                out.push(if itype == "integer" && v.fract() == 0.0 {
                    json!(v as i64)
                } else {
                    json!(v)
                });
            }
        }
        ctx.used = saved_used;
        if out.is_empty() {
            return None;
        }
        ctx.mark_used(text_id, (rs, re_));
        return Some(Value::Array(out));
    }
    // 4. string/free items: every delimited segment is one item.
    for (clause, _span) in &clauses {
        for seg in re_item_sep().split(clause) {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            let saved_used = std::mem::take(&mut ctx.used);
            let v = bind_value(&eff_items, root, seg, text_id, ctx, prop_name, true, path, depth + 1);
            ctx.used = saved_used;
            let val = match v {
                Some(Value::String(s)) => json!(s.trim_matches(|c: char| {
                    c.is_whitespace() || ",.;:?!".contains(c)
                }).to_string()),
                Some(v) => v,
                None if seg.split_whitespace().count() <= 4 => {
                    json!(seg.trim_matches(|c: char| c.is_whitespace()
                        || ",.;:?!\"'".contains(c)).to_string())
                }
                None => continue,
            };
            if matches!(&val, Value::String(s) if s.is_empty()) {
                continue;
            }
            if !out.contains(&val) {
                out.push(val);
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        ctx.mark_used(text_id, (rs, re_));
        Some(Value::Array(out))
    }
}

// ---------- FFI entry ----------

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
mod bind_tests {
    use super::*;

    fn spec(props: Value, required: &[&str]) -> Value {
        json!({"name": "t", "parameters": {"type": "object", "properties": props, "required": required}})
    }

    fn bind(spec_v: &Value, text: &str, prevs: &[&str], allow_def: bool) -> Value {
        let spec_bytes = serde_json::to_vec(spec_v).unwrap();
        let mut prev_blob: Vec<u8> = Vec::new();
        let mut prev_off: Vec<u32> = vec![0];
        for p in prevs {
            prev_blob.extend_from_slice(p.as_bytes());
            prev_off.push(prev_blob.len() as u32);
        }
        let mut out_buf: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let today = b"2026-12-13";
        let rc = unsafe {
            rb_bind_arguments(
                spec_bytes.as_ptr(), spec_bytes.len(),
                text.as_ptr(), text.len(),
                prev_blob.as_ptr(), prev_blob.len(), prev_off.as_ptr(), prevs.len(),
                if allow_def { 1 } else { 0 },
                today.as_ptr(), today.len(),
                &mut out_buf, &mut out_len,
            )
        };
        assert_eq!(rc, 0);
        let bytes = unsafe { std::slice::from_raw_parts(out_buf, out_len) }.to_vec();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        v
    }

    fn arg<'a>(ir: &'a Value, k: &str) -> &'a Value {
        &ir["arguments"][k]
    }

    #[test]
    fn binds_typed_scalars_with_provenance() {
        let s = spec(json!({"city": {"type": "string"}, "count": {"type": "integer"}}), &["city", "count"]);
        let ir = bind(&s, "weather in Berlin for 3 days", &[], false);
        assert_eq!(arg(&ir, "city")["value"], json!("Berlin"));
        assert_eq!(arg(&ir, "city")["source"], json!("user_text"));
        assert_eq!(arg(&ir, "count")["value"], json!(3));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn refs_and_combinators() {
        let s = json!({"name": "t", "$defs": {"n": {"type": "integer", "minimum": 1}},
                       "parameters": {"type": "object", "properties": {
                           "n": {"$ref": "#/$defs/n"},
                           "kind": {"oneOf": [{"type": "string", "enum": ["a"]}, {"type": "string", "enum": ["b"]}]}
                       }, "required": ["n"]}});
        let ir = bind(&s, "n is 5 and kind is a", &[], false);
        assert_eq!(arg(&ir, "n")["value"], json!(5));
        assert_eq!(arg(&ir, "kind")["value"], json!("a"));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn oneof_ambiguous_refuses() {
        let s = spec(json!({"x": {"oneOf": [{"type": "string"}, {"type": "string", "minLength": 1}]}}), &["x"]);
        let ir = bind(&s, "x is hello", &[], false);
        assert!(ir["missing_required"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir);
    }

    #[test]
    fn nested_and_array() {
        let s = spec(json!({
            "addr": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            "tags": {"type": "array", "items": {"type": "string"}}
        }), &["addr"]);
        let ir = bind(&s, "city Berlin, tags alpha, beta", &[], false);
        assert_eq!(arg(&ir, "addr")["value"]["city"], json!("Berlin"));
        assert_eq!(arg(&ir, "tags")["value"], json!(["alpha", "beta"]));
    }

    #[test]
    fn range_validation_and_multi_number() {
        let s = spec(json!({
            "lo": {"type": "integer", "description": "minimum value"},
            "hi": {"type": "integer", "description": "maximum value"}
        }), &[]);
        let ir = bind(&s, "between 2 and 9", &[], false);
        assert_eq!(arg(&ir, "lo")["value"], json!(2));
        assert_eq!(arg(&ir, "hi")["value"], json!(9));
        let s2 = spec(json!({"n": {"type": "integer", "minimum": 10}}), &["n"]);
        let ir2 = bind(&s2, "n is 3", &[], false);
        assert_eq!(ir2["schema_valid"], json!(false));
        assert!(ir2["invalid"].as_array().unwrap().iter().any(|m| m == "n"), "{}", ir2);
    }

    #[test]
    fn previous_result_source_and_default_gate() {
        let s = spec(json!({"code": {"type": "string"}}), &["code"]);
        let ir = bind(&s, "what is the code", &["result code: ZX42"], false);
        assert_eq!(arg(&ir, "code")["value"], json!("ZX42"));
        assert_eq!(arg(&ir, "code")["source"], json!("previous_result"));
        let s2 = spec(json!({"x": {"type": "string", "default": "fallback"}}), &["x"]);
        let ir2 = bind(&s2, "nothing here", &[], false);
        assert!(ir2["missing_required"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir2);
        let ir3 = bind(&s2, "nothing here", &[], true);
        assert_eq!(arg(&ir3, "x")["value"], json!("fallback"));
        assert_eq!(arg(&ir3, "x")["source"], json!("approved_default"));
    }

    #[test]
    fn ffi_caps_reject_oversize_before_reading() {
        let spec = b"{}";
        let text = b"hi";
        let today = b"2026-12-13";
        let mut out_buf: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc = unsafe {
            rb_bind_arguments(
                spec.as_ptr(), spec.len(),
                text.as_ptr(), 300_000,
                std::ptr::null(), 0, std::ptr::null(), 0,
                0,
                today.as_ptr(), today.len(),
                &mut out_buf, &mut out_len,
            )
        };
        assert_eq!(rc, -4);
    }

    #[test]
    fn unicode_text_binds_without_panic() {
        let s = spec(json!({"city": {"type": "string"}}), &["city"]);
        let ir = bind(&s, "café in Berlin for 3 days", &[], false);
        assert_eq!(arg(&ir, "city")["value"], json!("Berlin"));
    }

    #[test]
    fn ref_cycle_terminates() {
        let s = json!({"name": "t",
                       "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
                       "parameters": {"type": "object", "properties": {
                           "x": {"$ref": "#/$defs/a"}}, "required": ["x"]}});
        let ir = bind(&s, "x is 1", &[], false);
        // Terminates with a refusal (missing/invalid), never hangs.
        assert_eq!(ir["schema_valid"], json!(false));
    }

    #[test]
    fn dates_match_ctl_semantics() {
        // 2026-12-13 is a Sunday.
        assert_eq!(weekday_mon0(2026, 12, 13), 6);
        let s = spec(json!({"d": {"type": "string", "description": "due date"}}), &["d"]);
        let ir = bind(&s, "due friday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-11")); // this week's Friday (ctl week semantics)
        let ir = bind(&s, "due next friday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-18"));
        let ir = bind(&s, "due next sunday", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-20"));
        let ir = bind(&s, "due 25/12/2026", &[], false);
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-25"));
    }

    #[test]
    fn anyof_first_match_and_validation() {
        let s = spec(json!({"x": {"anyOf": [
            {"type": "string", "enum": ["a"]},
            {"type": "integer", "minimum": 5}]}}), &["x"]);
        let ir = bind(&s, "x is a", &[], false);
        assert_eq!(arg(&ir, "x")["value"], json!("a"));
        assert_eq!(ir["schema_valid"], json!(true));
        // Binds the integer branch, but validation rejects it (minimum).
        let ir = bind(&s, "x is 3", &[], false);
        assert_eq!(arg(&ir, "x")["value"], json!(3));
        assert_eq!(ir["schema_valid"], json!(false));
        assert!(ir["invalid"].as_array().unwrap().iter().any(|m| m == "x"), "{}", ir);
    }

    #[test]
    fn allof_merges_properties_and_required() {
        let s = json!({"name": "t",
                       "$defs": {"base": {"type": "object",
                                          "properties": {"x": {"type": "string"}},
                                          "required": ["x"]}},
                       "parameters": {"type": "object", "properties": {
                           "cfg": {"allOf": [
                               {"$ref": "#/$defs/base"},
                               {"type": "object",
                                "properties": {"y": {"type": "integer"}},
                                "required": ["y"]}]}},
                                      "required": ["cfg"]}});
        let ir = bind(&s, "x: hello, y: 4", &[], false);
        assert_eq!(arg(&ir, "cfg")["value"]["x"], json!("hello"));
        assert_eq!(arg(&ir, "cfg")["value"]["y"], json!(4));
        assert_eq!(ir["schema_valid"], json!(true));
    }

    #[test]
    fn array_of_objects_clause_wise() {
        let s = spec(json!({"items": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "qty": {"type": "integer"}},
            "required": ["name"]}}}), &[]);
        let ir = bind(&s, "items \"apples\" qty 2; \"pears\" qty 3", &[], false);
        let items = arg(&ir, "items")["value"].as_array().expect("array");
        assert_eq!(items.len(), 2, "{}", ir);
        assert_eq!(items[0]["name"], json!("apples"));
        assert_eq!(items[0]["qty"], json!(2));
        assert_eq!(items[1]["name"], json!("pears"));
        assert_eq!(items[1]["qty"], json!(3));
    }

    #[test]
    fn array_scalar_items_collect_every_candidate() {
        // "and" inside one clause is two items, not one.
        let s = spec(json!({"stops": {"type": "array",
                                      "items": {"type": "string"}}}), &[]);
        let ir = bind(&s, "drive with stops at Santa Barbara and Monterey", &[], false);
        let vals: Vec<String> = arg(&ir, "stops")["value"].as_array().unwrap()
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        assert!(vals.iter().any(|v| v.contains("Santa Barbara")), "{:?}", vals);
        assert!(vals.iter().any(|v| v.contains("Monterey")), "{:?}", vals);
        // quoted spans are the items when present.
        let s2 = spec(json!({"predictors": {"type": "array",
                                            "items": {"type": "string"}}}), &[]);
        let ir2 = bind(&s2, "model with predictors 'Age', 'Income' and 'Education'", &[], false);
        assert_eq!(arg(&ir2, "predictors")["value"],
                   json!(["Age", "Income", "Education"]), "{}", ir2);
        // numeric items take every number in the region, in order.
        let s3 = spec(json!({"nums": {"type": "array",
                                      "items": {"type": "integer"}}}), &[]);
        let ir3 = bind(&s3, "average of [12, 15, 18]", &[], false);
        assert_eq!(arg(&ir3, "nums")["value"], json!([12, 15, 18]), "{}", ir3);
        // enum items match declared values only.
        let s4 = spec(json!({"diet": {"type": "array",
                                      "items": {"type": "string",
                                                "enum": ["vegan", "kosher"]}}}), &[]);
        let ir4 = bind(&s4, "a restaurant with a vegan menu, kosher too", &[], false);
        assert_eq!(arg(&ir4, "diet")["value"], json!(["vegan", "kosher"]), "{}", ir4);
    }

    #[test]
    fn bfcl_container_type_names_bind() {
        // `float` is a number in the dataset's vocabulary.
        let s = spec(json!({"interval": {"type": "array",
                                         "items": {"type": "float"}}}), &[]);
        let ir = bind(&s, "integrate over the interval [0, 2.5, 10]", &[], false);
        assert_eq!(arg(&ir, "interval")["value"], json!([0.0, 2.5, 10.0]), "{}", ir);
        // `dict` is an object; its declared properties bind, and validation
        // must accept the object under the non-standard type name.
        let s2 = spec(json!({"conditions": {"type": "dict",
                                            "properties": {"department": {"type": "string"},
                                                           "school": {"type": "string"}}}}), &[]);
        let ir2 = bind(&s2, "department is computer science and school is Berkeley",
                       &[], false);
        assert_eq!(arg(&ir2, "conditions")["value"]["department"],
                   json!("computer science"), "{}", ir2);
        assert_eq!(ir2["schema_valid"], json!(true), "{}", ir2);
        // `any` accepts whatever was bound and never invalidates the call.
        let s3 = spec(json!({"data": {"type": "any"}}), &["data"]);
        let ir3 = bind(&s3, "train the model on data from the survey", &[], false);
        assert!(ir3["invalid"].as_array().unwrap().is_empty(), "{}", ir3);
        // tuple positional form: items is a list of schemas.
        let s4 = spec(json!({"point": {"type": "tuple",
                                       "items": [{"type": "float"},
                                                 {"type": "float"}]}}), &[]);
        let ir4 = bind(&s4, "the point (37.7749, -122.4194)", &[], false);
        assert_eq!(arg(&ir4, "point")["value"], json!([37.7749, -122.4194]), "{}", ir4);
    }

    #[test]
    fn dict_named_pairs() {
        let s = spec(json!({"info": {"type": "dict",
            "properties": {"name": {"type": "string"},
                           "email": {"type": "string"}}}}), &[]);
        let text = "Update my information with 'name':'John Doe', 'email':'johndoe@email.com' in the database";
        let ir = bind(&s, text, &[], false);
        println!("{}", ir);
        assert_eq!(arg(&ir, "info")["value"]["name"], json!("John Doe"));
        assert_eq!(arg(&ir, "info")["value"]["email"], json!("johndoe@email.com"));
    }

    #[test]
    fn tuple_group_reads_one_parenthesized_argument() {
        let s = spec(json!({"coord1": {"type": "tuple", "items": {"type": "float"}},
                            "coord2": {"type": "tuple", "items": {"type": "float"}}}), &[]);
        let ir = bind(&s, "distance between (33.4484 N, 112.0740 W) and (34.0522 N, 118.2437 W)",
                      &[], false);
        assert_eq!(arg(&ir, "coord1")["value"], json!([33.4484, -112.074]), "{}", ir);
        assert_eq!(arg(&ir, "coord2")["value"], json!([34.0522, -118.2437]), "{}", ir);
    }

    #[test]
    fn pattern_failure_binds_but_invalidates() {
        let s = spec(json!({"code": {"type": "string",
                                     "pattern": "^[A-Z]{2}[0-9]{2}$"}}), &["code"]);
        let ir = bind(&s, "code xyz", &[], false);
        assert_eq!(arg(&ir, "code")["value"], json!("xyz"));
        assert_eq!(ir["schema_valid"], json!(false));
        assert!(ir["invalid"].as_array().unwrap().iter().any(|m| m == "code"), "{}", ir);
    }

    #[test]
    fn additional_properties_violation() {
        let schema = json!({"type": "object",
                            "properties": {"a": {"type": "integer"}},
                            "additionalProperties": false});
        let mut out = Vec::new();
        validate(&json!({"a": 1, "b": 2}), &schema, &schema, "", &mut out, 0);
        assert!(out.iter().any(|v| v.contains("additional property")), "{:?}", out);
    }

    #[test]
    fn bool_money_time_and_slipped_weekday() {
        let s = spec(json!({
            "ok": {"type": "boolean"},
            "amount": {"type": "number", "description": "amount"},
            "at": {"type": "string", "description": "time of the reminder"},
            "d": {"type": "string", "description": "due date"}}), &[]);
        let ir = bind(&s, "ok yes amount $42 at 3pm due frday", &[], false);
        assert_eq!(arg(&ir, "ok")["value"], json!(true), "{}", ir);
        assert_eq!(arg(&ir, "amount")["value"], json!(42.0));
        assert_eq!(arg(&ir, "at")["value"], json!("15:00"));
        assert_eq!(arg(&ir, "d")["value"], json!("2026-12-11"));
    }

    #[test]
    fn number_from_previous_result() {
        let s = spec(json!({"n": {"type": "integer"}}), &["n"]);
        let ir = bind(&s, "what is n", &["result n is 7"], false);
        assert_eq!(arg(&ir, "n")["value"], json!(7));
        assert_eq!(arg(&ir, "n")["source"], json!("previous_result"));
    }

    #[test]
    fn required_title_not_stolen_by_optional_body() {
        let s = spec(json!({
            "title": {"type": "string", "description": "issue title"},
            "body": {"type": "string", "description": "issue body"},
            "assignee": {"type": "string", "description": "who owns it"}}), &["title"]);
        let ir = bind(&s, "open an issue titled login bug, assign to sam", &[], false);
        assert_eq!(arg(&ir, "title")["value"], json!("login bug"), "{}", ir);
        assert_eq!(arg(&ir, "assignee")["value"], json!("sam"));
        assert!(arg(&ir, "body").is_null(), "{}", ir);
    }

    #[test]
    fn clause_split_survives_multibyte_text() {
        // En-dash (3-byte UTF-8) before the separator: byte-wise
        // iteration must not slice inside the character.
        let s = spec(json!({"tags": {"type": "array",
                                     "items": {"type": "string"}}}), &[]);
        let ir = bind(&s, "tags alpha – beta, gamma", &[], false);
        let vals = arg(&ir, "tags")["value"].as_array().expect("array");
        let texts: Vec<String> = vals.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        assert!(texts.iter().any(|t| t.contains("alpha")), "{:?}", texts);
        assert!(texts.iter().any(|t| t.contains("gamma")), "{:?}", texts);
    }

    #[test]
    fn empty_schema_is_valid() {
        let s = spec(json!({}), &[]);
        let ir = bind(&s, "anything at all", &[], false);
        assert_eq!(ir["schema_valid"], json!(true));
        assert_eq!(ir["arguments"].as_object().unwrap().len(), 0);
    }

    #[test]
    fn pattern_argument_takes_the_glob_not_the_directory() {
        let s = spec(json!({
            "path": {"type": "string",
                     "description": "Starting directory for the search"},
            "pattern": {"type": "string",
                        "description": "Glob pattern for the files to match"}}),
            &["path", "pattern"]);
        let ir = bind(&s, "search for *.py files in /tmp", &[], false);
        assert_eq!(arg(&ir, "path")["value"], json!("/tmp"), "{}", ir);
        assert_eq!(arg(&ir, "pattern")["value"], json!("*.py"), "{}", ir);
    }
}
