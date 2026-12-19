use super::*;

/// Top-level bracketed groups: each balanced `[ ... ]` run's inner text and
/// span. Nested brackets stay inside their outer group, so the literal is
/// parsed as the structure the caller wrote rather than as a flat run.
fn top_bracket_groups(text: &str) -> Vec<(String, (usize, usize))> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let start = i;
            let mut depth = 0usize;
            let mut j = i;
            while j < bytes.len() {
                match bytes[j] {
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if j < bytes.len() {
                out.push((text[start + 1..j].to_string(), (start, j + 1)));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// The leading figure of a literal item ("10 kg" -> 10), if it starts with one.
fn leading_number(s: &str) -> Option<f64> {
    let t = s.trim();
    let mut end = 0;
    for (i, c) in t.char_indices() {
        if c.is_ascii_digit() || c == '.' || c == '-' || c == '+' {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    t[..end].parse::<f64>().ok()
}

/// A parsed literal takes the schema's own scalar types: an `integer`
/// item is an integer even though every literal figure was read as f64.
fn coerce_literal(v: &Value, schema: &Value, root: &Value, depth: usize) -> Value {
    let eff = effective(schema, root, depth);
    match v {
        Value::Array(a) => {
            let Some(items) = eff.get("items") else { return v.clone() };
            Value::Array(a.iter()
                .map(|x| coerce_literal(x, items, root, depth + 1))
                .collect())
        }
        Value::Number(n) => {
            if eff.get("type").and_then(|x| x.as_str()) == Some("integer") {
                if let Some(f) = n.as_f64() {
                    if f.fract() == 0.0 {
                        return json!(f as i64);
                    }
                }
            }
            v.clone()
        }
        _ => v.clone(),
    }
}

/// One bracketed literal as JSON: numbers keep their unit's figure, quoted or
/// bare words stay strings, and nested brackets stay nested arrays.
fn parse_literal(s: &str) -> Option<Value> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, c) in s.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    let mut out = Vec::new();
    for p in parts {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        if p.starts_with('[') {
            if !p.ends_with(']') {
                return None;
            }
            out.push(parse_literal(&p[1..p.len() - 1])?);
        } else if let Some(n) = leading_number(p) {
            out.push(json!(n));
        } else {
            let q = p.trim_matches(|c: char| c.is_whitespace() || "\"'`".contains(c));
            if q.is_empty() {
                return None;
            }
            out.push(json!(q));
        }
    }
    Some(Value::Array(out))
}

pub(crate) fn array_clauses(text: &str, prop_name: &str) -> Vec<(String, (usize, usize))> {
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

pub(crate) fn bind_array(
    schema: &Value,
    root: &Value,
    text: &str,
    text_id: usize,
    ctx: &mut Ctx,
    prop_name: &str,
    path: &str,
    depth: usize,
) -> Option<Value> {
    // An explicit bracketed literal is the structure the caller wrote:
    // "[10, 15]" is one array, "[[10, 20], [30, 40]]" a nested one. It is
    // taken when it satisfies this schema; a literal that does not fit
    // (or was consumed by an earlier property) falls through to the
    // item-type readers below.
    for (inner, span) in top_bracket_groups(text) {
        if ctx.is_used(text_id, span) {
            continue;
        }
        let Some(lit) = parse_literal(&inner) else { continue };
        let lit = coerce_literal(&lit, schema, root, depth + 1);
        let mut errs = Vec::new();
        validate(&lit, schema, root, "", &mut errs, depth + 1);
        if !errs.is_empty() {
            continue;
        }
        ctx.mark_used(text_id, span);
        return Some(lit);
    }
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
        // An explicit bracketed literal is the array the caller wrote:
        // "[10, 15, 12, 14, 11] and [18, 16, 17, 20, 22]" is two array
        // arguments, taken in declaration order, not every number twice.
        for caps in re_bracket_group().captures_iter(text) {
            let whole = caps.get(0).unwrap();
            let span = (whole.start(), whole.end());
            if ctx.is_used(text_id, span) {
                continue;
            }
            let inner = caps.get(1).unwrap().as_str();
            let saved_used = std::mem::take(&mut ctx.used);
            let cands = num_candidates(inner, ctx, text_id);
            ctx.used = saved_used;
            if cands.is_empty() {
                continue;
            }
            let mut vals = Vec::new();
            let mut ok = true;
            for (v, _sp, _raw) in cands {
                if itype == "integer" && v.fract() != 0.0 {
                    ok = false;
                    break;
                }
                vals.push(if itype == "integer" {
                    json!(v as i64)
                } else {
                    json!(v)
                });
            }
            if !ok || vals.is_empty() {
                continue;
            }
            ctx.mark_used(text_id, span);
            return Some(Value::Array(vals));
        }
        // A range frame states a numeric array's endpoints directly:
        // "from x=1 to x=3" is the interval [1, 3], not every figure.
        let rangeish = schema.get("maxItems").and_then(|v| v.as_u64()) == Some(2)
            || stem_tokens(prop_name).iter().any(|t| {
                ["interval", "range", "limit", "bound", "span", "window", "pair"]
                    .contains(&t.as_str())
            });
        if rangeish {
            if let Some(caps) = re_range_frame().captures(text) {
            let whole = caps.get(0).unwrap();
            if !ctx.is_used(text_id, (whole.start(), whole.end())) {
                let a = caps.get(1).unwrap().as_str().parse::<f64>().unwrap_or(0.0);
                let b = caps.get(2).unwrap().as_str().parse::<f64>().unwrap_or(0.0);
                ctx.mark_used(text_id, (whole.start(), whole.end()));
                let val = |v: f64| {
                    if itype == "integer" && v.fract() == 0.0 {
                        json!(v as i64)
                    } else {
                        json!(v)
                    }
                };
                return Some(Value::Array(vec![val(a), val(b)]));
            }
            }
        }
        let saved_used = std::mem::take(&mut ctx.used);
        for (clause, _span) in &clauses {
            for (v, sp, _raw) in num_candidates(clause, ctx, text_id) {
                // an exponent is part of the expression, not a value:
                // "x^2" contributes one item, not the 2
                if clause[..sp.0].trim_end().ends_with('^') {
                    continue;
                }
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
