use super::*;

pub(crate) fn enum_value(schema: &Value, text: &str) -> Option<(Value, (usize, usize))> {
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

pub(crate) fn bind_scalar(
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

pub(crate) fn expr_span(text: &str, ctx: &Ctx, text_id: usize) -> Option<(String, (usize, usize))> {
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

pub(crate) fn bind_value(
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

