use super::*;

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

