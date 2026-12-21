//! Minimal JSONL reader for the Rebar intent corpus (flat string fields only).

#[derive(Clone, Debug)]
pub struct Row {
    pub text: Vec<u8>,
    pub target: Vec<u8>,
    pub tool: String,
    pub action: String,
    pub intent: String,
    pub family: String,
}

/// Extract a flat JSON string field from one line. Returns None when absent.
pub fn json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let mut i = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    while i < bytes.len() && bytes[i] != b':' {
        i += 1;
    }
    i += 1;
    while i < bytes.len() && (bytes[i] as char).is_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'"' {
            return Some(out);
        }
        if c == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'r' => out.push('\r'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'u' => {
                    // \uXXXX -> char (BMP only; the corpus is ASCII/UTF-8 text)
                    if i + 4 < bytes.len() {
                        let hex = &line[i + 1..i + 5];
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        i += 4;
                    }
                }
                other => out.push(other as char),
            }
        } else {
            // Copy UTF-8 bytes verbatim.
            let end = line[i..]
                .char_indices()
                .next()
                .map(|(_, ch)| i + ch.len_utf8())
                .unwrap_or(bytes.len());
            out.push_str(&line[i..end]);
            i = end;
            continue;
        }
        i += 1;
    }
    None
}

pub fn load_jsonl(path: &str) -> Vec<Row> {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", path, e));
    let mut rows = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let text = json_str(line, "text").unwrap_or_default();
        let target = json_str(line, "target").unwrap_or_default();
        let tool = json_str(line, "tool").unwrap_or_else(|| "none".into());
        let action = json_str(line, "action").unwrap_or_else(|| "none".into());
        let intent = json_str(line, "intent").unwrap_or_else(|| "positive".into());
        let family = json_str(line, "template_family").unwrap_or_default();
        rows.push(Row {
            text: text.into_bytes(),
            target: target.into_bytes(),
            tool,
            action,
            intent,
            family,
        });
    }
    rows
}

/// Build (tool, action) class table from the training rows. Deterministic order.
pub fn class_table(train: &[Row]) -> Vec<(String, String)> {
    let mut set: Vec<(String, String)> = train
        .iter()
        .map(|r| (r.tool.clone(), r.action.clone()))
        .collect();
    set.sort();
    set.dedup();
    set
}

pub fn class_id(table: &[(String, String)], tool: &str, action: &str) -> usize {
    table
        .iter()
        .position(|(t, a)| t == tool && a == action)
        .unwrap_or_else(|| panic!("unknown class {}:{}", tool, action))
}
