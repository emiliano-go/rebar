use super::*;

pub(crate) fn bind_object(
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
                let is_int = type_name(&props[pn]) == "integer";
                out.insert(pn.clone(), if is_int && v.fract() == 0.0 { json!(v as i64) } else { json!(v) });
                ctx.mark_used(text_id, (ga.start(), ga.end()));
                ctx.sources.insert(join(path, pn), Source::User);
            }
            if let (Some(px), Some(v)) = (&max_prop, num(&gb)) {
                if Some(px) != min_prop.as_ref() {
                    let is_int = type_name(&props[px]) == "integer";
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
        let ptyp = type_name(&eff_ps);
        let scalar = matches!(ptyp.as_str(), "string" | "number" | "integer" | "float")
            && eff_ps.get("properties").is_none()
            && eff_ps.get("items").is_none();
        let numeric = matches!(ptyp.as_str(), "number" | "integer" | "float");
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
        // A required value the person quoted but no cue reached: take the
        // next quoted span nobody has claimed, in the order they wrote it.
        // Only for plain scalar properties, so a container is never
        // satisfied with a piece of text, and only when required, so an
        // optional property cannot steal the value of a later one.
        if bound.is_none() && req && ps.get("properties").is_none()
            && ps.get("items").is_none()
        {
            let typ = type_name(&effective(ps, root, depth + 1));
            if typ.is_empty() || typ == "string" {
                if let Some((v, span)) = first_unused_quoted(text, text_id, ctx) {
                    ctx.mark_used(text_id, span);
                    bound = Some(json!(v));
                }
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
