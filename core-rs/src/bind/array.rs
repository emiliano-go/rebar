use super::*;

/// Count and container words that lead an item but are not its name:
/// "three bottles of olive oil" is olive oil, "a five pound bag of rice"
/// is rice, "12 pack of bottled water" is bottled water.
const ITEM_COUNT_WORDS: &[&str] = &[
    "a", "an", "the", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "eleven", "twelve", "dozen",
    "of",
    "pack", "packs", "bottle", "bottles", "bag", "bags", "box", "boxes",
    "can", "cans", "piece", "pieces", "slice", "slices", "set", "sets",
    "pair", "pairs", "cup", "cups", "pound", "pounds", "kg", "g",
    "gallon", "gallons", "liter", "liters", "litre", "litres", "oz",
];

pub(crate) fn cut_item_tail<'a>(seg: &'a str, prop_name: &str) -> &'a str {
    let cues = stem_tokens(prop_name);
    let toks: Vec<&str> = seg.split_whitespace().collect();
    let mut positions = Vec::new();
    let mut off = 0;
    for tok in &toks {
        let p = seg[off..].find(tok).map(|x| off + x).unwrap_or(off);
        positions.push(p);
        off = p + tok.len();
    }
    // When the property itself is named, only text after that mention can
    // be its value: "travel time by car ... with stops at Santa Barbara"
    // must not be cut at "from San Francisco" before "stops" is reached.
    let cue_at = toks.iter().position(|tok| {
        let low = tok.to_ascii_lowercase();
        cues.iter().any(|c| low.starts_with(c.as_str()) || c.starts_with(&low))
    });
    for i in 1..toks.len().saturating_sub(1) {
        if let Some(c) = cue_at {
            if i < c {
                continue;
            }
        }
        let prep = toks[i].to_ascii_lowercase();
        let next = toks[i + 1];
        let next_low = next.to_ascii_lowercase();
        let candidate = match prep.as_str() {
            "at" | "in" | "from" | "near" => {
                next.chars().next().is_some_and(|c| c.is_uppercase())
                    || matches!(next_low.as_str(), "the" | "a" | "an")
            }
            "for" => next.chars().next().is_some_and(|c| c.is_ascii_digit()),
            _ => false,
        };
        if !candidate {
            continue;
        }
        // "stops at Santa Barbara": the preposition introduces this
        // property's value, it does not end it.
        let last = toks[i - 1].to_ascii_lowercase();
        if cues.iter().any(|c| last.starts_with(c.as_str()) || c.starts_with(&last)) {
            continue;
        }
        return seg[..positions[i]].trim();
    }
    seg
}
pub(crate) fn strip_item_prefix(seg: &str) -> &str {
    let mut start = 0;
    let mut seen = 0;
    for tok in seg.split_whitespace() {
        let pos = seg[start..].find(tok).map(|p| start + p).unwrap_or(start);
        let end = pos + tok.len();
        let count = ITEM_COUNT_WORDS
            .contains(&tok.to_ascii_lowercase().as_str())
            || tok.chars().all(|c| c.is_ascii_digit());
        if !count {
            // only strip when a name follows the count run
            return if seen > 0 { seg[pos..].trim() } else { seg.trim() };
        }
        seen += 1;
        start = end;
    }
    seg.trim()
}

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
            if type_name(&eff) == "integer" {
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

/// The first word in `low` that starts with `tok`, or shares its first five
/// characters: the declared value's morphology is not the sentence's.
fn find_stem(low: &str, tok: &str) -> Option<usize> {
    if let Some((s, _e)) = find_word(low, tok).first() {
        return Some(*s);
    }
    // The prefix is five characters, not five bytes: a declared enum
    // value is external schema input and may be any Unicode, and slicing
    // a multibyte token at byte 5 panics inside a character.
    let stem = match tok.char_indices().nth(5) {
        Some((i, _)) => &tok[..i],
        None => tok,
    };
    let b = low.as_bytes();
    let sb = stem.as_bytes();
    let mut i = 0;
    while i + sb.len() <= b.len() {
        if &b[i..i + sb.len()] == sb {
            let before_ok = i == 0
                || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
            if before_ok {
                return Some(i);
            }
        }
        i += 1;
    }
    None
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

fn sibling_props(root: &Value, path: &str) -> Vec<String> {
    let segs: Vec<&str> = path.split('.').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return Vec::new();
    }
    let mut cur: Value = match root.get("parameters") {
        Some(v) => v.clone(),
        None => return Vec::new(),
    };
    for seg in &segs[..segs.len() - 1] {
        let next = {
            let eff = effective(&cur, root, 0);
            eff.get("properties").and_then(|p| p.get(*seg)).cloned()
        };
        match next {
            Some(next) => cur = next,
            None => return Vec::new(),
        }
    }
    let eff = effective(&cur, root, 0);
    eff.get("properties")
        .and_then(|p| p.as_object())
        .map(|o| o.keys().cloned().collect())
        .unwrap_or_default()
}

/// Position of a property-name token in `low`, treating any non-alphanumeric
/// character (including `_`) as a boundary and allowing a shared stem.
/// `find_word` cannot see the `b` of `dataset_b` because `_` is a word
/// character to `\b`; property names are identifiers, so their parts are
/// separated by underscores as well as spaces.
fn find_part_exact(low: &str, tok: &str) -> Option<usize> {
    let bytes = low.as_bytes();
    let mut runs: Vec<(usize, &str)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        runs.push((start, &low[start..i]));
    }
    if let Some((s, _)) = runs.iter().find(|(_, r)| r.eq_ignore_ascii_case(tok)) {
        return Some(*s);
    }
    None
}

fn find_part(low: &str, tok: &str) -> Option<usize> {
    if let Some(s) = find_part_exact(low, tok) {
        return Some(s);
    }
    if tok.chars().count() < 4 {
        return None;
    }
    let bytes = low.as_bytes();
    let mut runs: Vec<(usize, &str)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        runs.push((start, &low[start..i]));
    }
    let stem: String = tok.chars().take(5).collect();
    runs.iter()
        .find(|(_, r)| r.starts_with(&stem))
        .map(|(s, _)| *s)
}

pub(crate) fn array_clauses(
    text: &str,
    prop_name: &str,
    siblings: &[String],
) -> Vec<(String, (usize, usize))> {
    // Clauses before the property's own mention belong to sibling
    // arguments ("city Berlin, tags alpha, beta" - the city clause is
    // not a tag). The region starts at the property's mention and ends
    // where a sibling argument is named next ("group1 ... group2"), so
    // one argument never collects another's values.
    let clauses = split_clauses(text);
    // Property names are identifiers: keep short parts ("dataset_B" is
    // "dataset" + "b", and the b is what distinguishes it from A).
    let mut parts: Vec<String> = Vec::new();
    for w in split_words(prop_name) {
        if STOP.contains(&w.as_str()) {
            continue;
        }
        let st = stem(&w);
        if !parts.contains(&st) {
            parts.push(st);
        }
    }
    if parts.is_empty() {
        return clauses;
    }
    let sib_parts: Vec<Vec<String>> = siblings
        .iter()
        .filter(|n| n.as_str() != prop_name)
        .map(|n| {
            let mut v: Vec<String> = Vec::new();
            for w in split_words(n) {
                if STOP.contains(&w.as_str()) {
                    continue;
                }
                let st = stem(&w);
                if !v.contains(&st) {
                    v.push(st);
                }
            }
            v
        })
        .filter(|p| !p.is_empty())
        .collect();
    // A token shared with a sibling does not identify this property:
    // dataset_A and dataset_B both stem to "dataset", so only the
    // remaining token ("a"/"b") says which region is meant. When every
    // token is shared, fall back to the whole set.
    let shared: HashSet<String> = parts
        .iter()
        .filter(|p| sib_parts.iter().any(|sp| sp.contains(p)))
        .cloned()
        .collect();
    let own: Vec<String> = parts
        .iter()
        .filter(|p| !shared.contains(*p))
        .cloned()
        .collect();
    let key: Vec<String> = if own.is_empty() { parts.clone() } else { own };
    let start_idx = clauses
        .iter()
        .position(|(c, _)| {
            let low = ascii_lower(c);
            key.iter().all(|p| find_part_exact(&low, p).is_some())
        })
        .or_else(|| {
            clauses.iter().position(|(c, _)| {
                let low = ascii_lower(c);
                key.iter().any(|p| find_part_exact(&low, p).is_some())
            })
        })
        .or_else(|| {
            clauses.iter().position(|(c, _)| {
                let low = ascii_lower(c);
                key.iter().all(|p| find_part(&low, p).is_some())
            })
        })
        .or_else(|| {
            clauses.iter().position(|(c, _)| {
                let low = ascii_lower(c);
                key.iter().any(|p| find_part(&low, p).is_some())
            })
        });
    let Some(mut start_idx) = start_idx else {
        return clauses;
    };
    // The property's own label often follows the values ("apples, rice and
    // water ... show the product list"). When no sibling is named earlier,
    // an earlier enumeration is this property's, so keep it.
    if start_idx > 0 {
        let before = &text[..clauses[start_idx].1 .0];
        let sibling_before = sib_parts.iter().any(|sp| {
            let low = ascii_lower(before);
            sp.iter().any(|p| find_part(&low, p).is_some())
        });
        if !sibling_before && (before.matches(',').count() >= 2
            || before.contains(" and ")) {
            start_idx = 0;
        }
    }
    let (first, fspan) = &clauses[start_idx];
    let low = ascii_lower(first);
    // Trim the start clause to the property's own exact mention: text
    // before it belongs to a sibling or to the request. A stem-only
    // mention ("traits" for property "trait") is not a boundary, because
    // the values may be stated before that word ("strength and weakness
    // traits").
    let start_pos = key.iter().filter_map(|p| find_part_exact(&low, p)).min();
    let mut out: Vec<(String, (usize, usize))> = Vec::new();
    match start_pos {
        Some(sp) => out.push((first[sp..].to_string(), (fspan.0 + sp, fspan.1))),
        None => out.push((first.clone(), *fspan)),
    }
    for (later, lspan) in clauses.iter().skip(start_idx + 1) {
        let llow = ascii_lower(later);
        // A sibling mention ends this property's region, even when the
        // same clause also repeats this property's own stem.
        let mut cut: Option<usize> = None;
        for sparts in &sib_parts {
            let sib_shared: HashSet<String> = sparts
                .iter()
                .filter(|p| parts.contains(*p))
                .cloned()
                .collect();
            let sib_own: Vec<&String> = sparts
                .iter()
                .filter(|p| !sib_shared.contains(*p))
                .collect();
            let sib_key: Vec<&String> = if sib_own.is_empty() {
                sparts.iter().collect()
            } else {
                sib_own
            };
            for p in sib_key {
                if let Some(s) = find_part(&llow, p) {
                    cut = Some(cut.map_or(s, |c: usize| c.min(s)));
                }
            }
        }
        if let Some(c) = cut {
            let piece = later[..c].trim();
            if !piece.is_empty() {
                out.push((piece.to_string(), (lspan.0, lspan.0 + c)));
            }
            return out;
        }
        out.push((later.clone(), *lspan));
    }
    out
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
    let sibs = sibling_props(root, path);
    // Tuple form: items is a list of schemas (draft-4) or prefixItems is.
    let tuple: Option<Vec<Value>> = match schema.get("items") {
        Some(Value::Array(a)) => Some(a.clone()),
        _ => schema.get("prefixItems").and_then(|v| v.as_array()).cloned(),
    };
    if let Some(ts) = tuple {
        let clauses = array_clauses(text, prop_name, &sibs);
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
    if type_name(schema) == "tuple" {
        if let Some(items) = schema.get("items") {
            let eff = effective(items, root, depth + 1);
            let itype = type_name(&eff);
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
    let itype = type_name(&eff_items);
    let is_object = itype == "object" || itype == "dict"
        || eff_items.get("properties").is_some();
    if is_object {
        let clauses = array_clauses(text, prop_name, &sibs);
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
        let clauses = array_clauses(text, prop_name, &sibs);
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
    let clauses = array_clauses(text, prop_name, &sibs);
    if clauses.is_empty() {
        return None;
    }
    let (rs, re_) = (clauses.first().unwrap().1 .0, clauses.last().unwrap().1 .1);
    let region = &text[rs..re_];
    let mut out: Vec<Value> = Vec::new();
    // 1. declared items: the schema's enum, or the values its description
    // quotes as examples ("Supported indexes are 'S&P 500', 'Dow Jones'").
    let mut declared: Vec<Value> = eff_items
        .get("enum")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if declared.is_empty() {
        let desc = eff_items
            .get("description")
            .and_then(|v| v.as_str())
            .or_else(|| schema.get("description").and_then(|v| v.as_str()))
            .unwrap_or("");
        for caps in re_quoted().captures_iter(desc) {
            if let Some(g) = caps.get(1) {
                let v = g.as_str().trim();
                if v.len() >= 2 && !declared.iter().any(|d| d.as_str() == Some(v)) {
                    declared.push(json!(v));
                }
            }
        }
    }
    if !declared.is_empty() {
        let mut hits: Vec<(usize, Value)> = Vec::new();
        // The property's own mention can sit after the values
        // ("Retrieve Personal Info and Job History data of ..."): when the
        // bounded region finds no declared value, the whole sentence is
        // still evidence, because a declared value is a specific string.
        for scope in 0..2 {
            if scope == 1 {
                if !hits.is_empty() || region.len() == text.len() {
                    break;
                }
                hits.clear();
            }
            let scope_text = if scope == 0 { region } else { text };
            let low = ascii_lower(scope_text);
            for e in &declared {
            let rendered = match e {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => continue,
            };
            if rendered.is_empty() {
                continue;
            }
            // A one-letter enum ("A"/"T"/"C"/"G") is a symbol, not a
            // stem: only a standalone token with the same case counts.
            // Stem matching would read the article "a" as nucleotide A.
            let single = {
                let mut it = rendered.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => Some(c),
                    _ => None,
                }
            };
            let mut found: Option<usize> = None;
            for (s, _e) in find_word(&low, &ascii_lower(&rendered)) {
                if let Some(ch) = single {
                    if scope_text[s..].chars().next() != Some(ch) {
                        continue;
                    }
                }
                if found.is_none() {
                    found = Some(s);
                }
            }
            if found.is_none() && single.is_none() {
                // The declared value is often a plural or a compound the
                // sentence states another way: "strengths" for "strength",
                // "opening_hours" for "opening hours". Every token must
                // share a stem with a sentence word.
                let toks: Vec<String> = ascii_lower(&rendered)
                    .split(|c: char| c == '_' || c == ' ' || c == '-' || c == '/')
                    .filter(|x| !x.is_empty())
                    .map(String::from)
                    .collect();
                if !toks.is_empty() {
                    let mut first = None;
                    let mut all = true;
                    for tok in &toks {
                        match find_stem(&low, tok) {
                            Some(pos) => {
                                if first.is_none() {
                                    first = Some(pos);
                                }
                            }
                            None => {
                                all = false;
                                break;
                            }
                        }
                    }
                    if all {
                        found = first;
                    }
                }
            }
            if let Some(s) = found {
                hits.push((s, e.clone()));
            }
            }
            if !hits.is_empty() {
                break;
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
        // A parenthesized figure group is a literal list too: the
        // coordinates "(40.7128, -74.0060)" are one point, and the next
        // group is the next point. Taken when its length fits the schema.
        let max_items = schema.get("maxItems").and_then(|v| v.as_u64())
            .unwrap_or(u64::MAX);
        let min_items = schema.get("minItems").and_then(|v| v.as_u64())
            .unwrap_or(0);
        for caps in re_paren_group().captures_iter(text) {
            let whole = caps.get(0).unwrap();
            let span = (whole.start(), whole.end());
            if ctx.is_used(text_id, span) {
                continue;
            }
            let inner = caps.get(1).unwrap().as_str();
            let saved_used = std::mem::take(&mut ctx.used);
            let cands = num_candidates(inner, ctx, text_id);
            ctx.used = saved_used;
            let n = cands.len() as u64;
            if n < 2 || n > max_items || n < min_items {
                continue;
            }
            let mut vals = Vec::new();
            for (v, _sp, _raw) in cands {
                vals.push(if itype == "integer" && v.fract() == 0.0 {
                    json!(v as i64)
                } else {
                    json!(v)
                });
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
        // A percent sign is part of the value: when the schema says its
        // numbers are fractions ("must sum to 1", "between 0 and 1"), 40%
        // is 0.4. A field that says percent keeps the number 40.
        let fraction_hint = {
            let d = ascii_lower(schema.get("description")
                .and_then(|v| v.as_str()).unwrap_or(""));
            d.contains("fraction") || d.contains("ratio")
                || d.contains("probability") || d.contains("decimal")
                || d.contains("sum to 1") || d.contains("between 0 and 1")
        };
        for (clause, _span) in &clauses {
            for (v, sp, _raw) in num_candidates(clause, ctx, text_id) {
                // an exponent is part of the expression, not a value:
                // "x^2" contributes one item, not the 2
                if clause[..sp.0].trim_end().ends_with('^') {
                    continue;
                }
                let v = if fraction_hint
                    && clause[sp.1..].trim_start().starts_with('%') {
                    v / 100.0
                } else {
                    v
                };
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
            let seg = strip_item_prefix(cut_item_tail(seg.trim(), prop_name));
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
