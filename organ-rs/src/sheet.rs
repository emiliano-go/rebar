//! Structured spreadsheet organ: geometry-preserving CSV/TSV/XLSX ingest,
//! workbook/sheet/table/cell references, simple formula evaluation, and
//! deterministic whole-table operations with completeness reporting.

use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, PartialEq)]
pub enum CellValue {
    Empty,
    Number(f64),
    Text(String),
    Bool(bool),
    Error(String),
}

impl CellValue {
    pub fn as_number(&self) -> Option<f64> {
        match self {
            CellValue::Number(n) => Some(*n),
            CellValue::Text(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        }
    }
    pub fn to_display(&self) -> String {
        match self {
            CellValue::Empty => String::new(),
            CellValue::Number(n) => {
                if n.fract() == 0.0 && n.abs() < 9.0e15 { format!("{}", *n as i64) } else { format!("{n}") }
            }
            CellValue::Text(s) => s.clone(),
            CellValue::Bool(b) => if *b { "TRUE".into() } else { "FALSE".into() },
            CellValue::Error(e) => e.clone(),
        }
    }
    pub fn is_empty(&self) -> bool { matches!(self, CellValue::Empty) }
}

#[derive(Clone, Debug)]
pub struct Cell {
    pub row: usize, // 1-based
    pub col: usize, // 1-based
    pub value: CellValue,
    pub formula: Option<String>,
    pub number_format: String,
}
impl Cell {
    pub fn new(row: usize, col: usize, value: CellValue) -> Self {
        Cell { row, col, value, formula: None, number_format: String::new() }
    }
    pub fn a1(&self) -> String { format!("{}{}", col_letters(self.col), self.row) }
}

pub fn col_letters(col: usize) -> String {
    let mut n = col;
    let mut s = String::new();
    while n > 0 {
        let r = ((n - 1) % 26) as u8;
        s.push((b'A' + r) as char);
        n = (n - 1) / 26;
    }
    s.chars().rev().collect()
}
pub fn col_from_letters(s: &str) -> usize {
    let mut n = 0usize;
    for c in s.chars() { n = n * 26 + (c as usize - 'A' as usize + 1); }
    n
}
pub fn parse_a1(a1: &str) -> Option<(usize, usize)> {
    let a1 = a1.trim().trim_start_matches('$');
    let split = a1.find(|c: char| c.is_ascii_digit())?;
    let (letters, digits) = a1.split_at(split);
    if letters.is_empty() || !letters.bytes().all(|b| b.is_ascii_alphabetic()) { return None; }
    let row: usize = digits.trim_end_matches('$').parse().ok()?;
    Some((row, col_from_letters(&letters.to_uppercase())))
}

#[derive(Clone, Debug)]
pub struct Sheet {
    pub name: String,
    pub cells: BTreeMap<(usize, usize), Cell>, // (row,col)
}
impl Sheet {
    pub fn new(name: &str) -> Self { Sheet { name: name.into(), cells: BTreeMap::new() } }
    pub fn set(&mut self, cell: Cell) { self.cells.insert((cell.row, cell.col), cell); }
    pub fn get(&self, row: usize, col: usize) -> Option<&Cell> { self.cells.get(&(row, col)) }
    pub fn get_a1(&self, a1: &str) -> Option<&Cell> {
        let (r, c) = parse_a1(a1)?;
        self.get(r, c)
    }
    pub fn max_row(&self) -> usize { self.cells.keys().map(|k| k.0).max().unwrap_or(0) }
    pub fn max_col(&self) -> usize { self.cells.keys().map(|k| k.1).max().unwrap_or(0) }
    pub fn cell_count(&self) -> usize { self.cells.values().filter(|c| !c.value.is_empty() || c.formula.is_some()).count() }
}

#[derive(Clone, Debug)]
pub struct Workbook {
    pub id: String,
    pub version: u32,
    pub sheets: Vec<Sheet>,
    pub named_ranges: Vec<(String, String)>,
}
impl Workbook {
    pub fn sheet(&self, name: &str) -> Option<&Sheet> { self.sheets.iter().find(|s| s.name == name) }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColType { Number, Date, Bool, Text, Empty }

#[derive(Clone, Debug)]
pub struct Column {
    pub name: String,
    pub col: usize, // 1-based
    pub typ: ColType,
}

#[derive(Clone, Debug)]
pub struct Table {
    pub name: String,
    pub sheet_name: String,
    pub first_row: usize,
    pub header_row: usize,
    pub last_row: usize,
    pub first_col: usize,
    pub last_col: usize,
    pub columns: Vec<Column>,
}
impl Table {
    pub fn range(&self) -> String {
        format!("{}{}:{}{}", col_letters(self.first_col), self.first_row,
                col_letters(self.last_col), self.last_row)
    }
    pub fn col_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().find(|c| c.name.eq_ignore_ascii_case(name)).map(|c| c.col - self.first_col)
    }
}

fn infer_type(values: &[CellValue]) -> ColType {
    let mut non_empty = 0;
    let mut all_num = true;
    let mut all_bool = true;
    let mut all_date = true;
    for v in values {
        if v.is_empty() { continue; }
        non_empty += 1;
        if v.as_number().is_none() { all_num = false; }
        if !matches!(v, CellValue::Bool(_)) { all_bool = false; }
        let is_date = matches!(v, CellValue::Text(s) if crate::token::extract_dates(s).len() == 1
            && (s.contains('-') || s.contains('/') || s.contains('.')));
        if !is_date { all_date = false; }
    }
    if non_empty == 0 { return ColType::Empty; }
    if all_num { return ColType::Number; }
    if all_bool { return ColType::Bool; }
    if all_date { return ColType::Date; }
    ColType::Text
}

/// Infer a table from a sheet's bounding box with row 1 as header when
/// all its non-empty cells are text; otherwise columns are A, B, ...
pub fn infer_table(sheet: &Sheet, name: &str) -> Table {
    let last_row = sheet.max_row();
    let last_col = sheet.max_col().max(1);
    let first_row = 1;
    let mut header_row = 1;
    let row1: Vec<CellValue> = (1..=last_col).map(|c| sheet.get(1, c).map(|cell| cell.value.clone()).unwrap_or(CellValue::Empty)).collect();
    let row1_all_text = row1.iter().any(|v| !v.is_empty())
        && row1.iter().all(|v| matches!(v, CellValue::Empty | CellValue::Text(_)));
    if !row1_all_text { header_row = 0; }
    let data_start = if header_row == 1 { 2 } else { 1 };
    let mut columns = Vec::new();
    for c in 1..=last_col {
        let cname = if header_row == 1 {
            match sheet.get(1, c) { Some(cell) if !cell.value.to_display().is_empty() => cell.value.to_display(), _ => col_letters(c) }
        } else { col_letters(c) };
        let vals: Vec<CellValue> = (data_start..=last_row.max(data_start))
            .map(|r| sheet.get(r, c).map(|cell| cell.value.clone()).unwrap_or(CellValue::Empty)).collect();
        let typ = infer_type(&vals);
        columns.push(Column { name: cname, col: c, typ });
    }
    Table { name: name.into(), sheet_name: sheet.name.clone(), first_row, header_row,
        last_row: last_row.max(first_row), first_col: 1, last_col, columns }
}

#[derive(Clone, Debug)]
pub struct TableData {
    pub table: Table,
    pub rows: Vec<Vec<CellValue>>, // data rows only (header excluded when header_row==1)
    pub row_numbers: Vec<usize>,  // absolute sheet rows
}
impl TableData {
    pub fn from_sheet(sheet: &Sheet, table: &Table) -> Self {
        let start = if table.header_row >= 1 { table.header_row + 1 } else { 1 };
        let mut rows = Vec::new();
        let mut row_numbers = Vec::new();
        for r in start..=table.last_row {
            let row: Vec<CellValue> = (table.first_col..=table.last_col)
                .map(|c| sheet.get(r, c).map(|cell| cell.value.clone()).unwrap_or(CellValue::Empty)).collect();
            rows.push(row);
            row_numbers.push(r);
        }
        TableData { table: table.clone(), rows, row_numbers }
    }
    pub fn col_idx(&self, name: &str) -> Option<usize> { self.table.col_index(name) }
    pub fn total_rows(&self) -> usize { self.rows.len() }
}

#[derive(Clone, Debug)]
pub struct OpMeta {
    pub rows_considered: usize,
    pub rows_matched: usize,
    pub complete_population: bool,
}

#[derive(Clone, Debug)]
pub struct FilterOutcome {
    pub row_numbers: Vec<usize>,
    pub meta: OpMeta,
}
pub fn filter_table(data: &TableData, col: &str, op: &str, value: &str) -> FilterOutcome {
    let idx = data.col_idx(col);
    let mut matched_rows = Vec::new();
    if let Some(ci) = idx {
        for (ri, row) in data.rows.iter().enumerate() {
            let cell = &row[ci];
            let hit = match op {
                "=" | "==" => cell_matches_eq(cell, value),
                "!=" | "<>" => !cell_matches_eq(cell, value),
                "<" | "<=" | ">" | ">=" => {
                    match (cell.as_number(), value.parse::<f64>()) {
                        (Some(a), Ok(b)) => cmp_op(a, b, op),
                        _ => cmp_op_str(&cell.to_display(), value, op),
                    }
                }
                "contains" => cell.to_display().to_lowercase().contains(&value.to_lowercase()),
                _ => false,
            };
            if hit { matched_rows.push(data.row_numbers[ri]); }
        }
    }
    let matched = matched_rows.len();
    FilterOutcome { row_numbers: matched_rows,
        meta: OpMeta { rows_considered: data.total_rows(), rows_matched: matched, complete_population: true } }
}
fn cell_matches_eq(cell: &CellValue, value: &str) -> bool {
    if let (Some(a), Ok(b)) = (cell.as_number(), value.parse::<f64>()) { return (a - b).abs() < 1e-9; }
    cell.to_display() == value
}
fn cmp_op(a: f64, b: f64, op: &str) -> bool {
    match op { "<" => a < b, "<=" => a <= b, ">" => a > b, ">=" => a >= b, _ => false }
}
fn cmp_op_str(a: &str, b: &str, op: &str) -> bool {
    match op { "<" => a < b, "<=" => a <= b, ">" => a > b, ">=" => a >= b, _ => false }
}

#[derive(Clone, Debug)]
pub struct GroupAggregates {
    pub key: String,
    pub count: usize,
    pub sum: Option<f64>,
    pub avg: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct GroupOutcome {
    pub groups: Vec<GroupAggregates>,
    pub meta: OpMeta,
}
pub fn group_by(data: &TableData, key_col: &str, val_col: Option<&str>) -> GroupOutcome {
    let ki = data.col_idx(key_col);
    let vi = val_col.and_then(|c| data.col_idx(c));
    let mut map: BTreeMap<String, (usize, Vec<f64>)> = BTreeMap::new();
    if let Some(ki) = ki {
        for row in &data.rows {
            let key = row[ki].to_display();
            let e = map.entry(key).or_insert((0, Vec::new()));
            e.0 += 1;
            if let Some(vi) = vi {
                if let Some(n) = row[vi].as_number() { e.1.push(n); }
            }
        }
    }
    let mut groups = Vec::new();
    for (key, (count, vals)) in map {
        let (sum, avg, min, max) = if vals.is_empty() {
            (None, None, None, None)
        } else {
            let s: f64 = vals.iter().sum();
            (Some(s), Some(s / vals.len() as f64),
             vals.iter().copied().fold(f64::INFINITY, f64::min).into(),
             vals.iter().copied().fold(f64::NEG_INFINITY, f64::max).into())
        };
        groups.push(GroupAggregates { key, count, sum, avg, min, max });
    }
    let matched = data.total_rows();
    GroupOutcome { groups,
        meta: OpMeta { rows_considered: data.total_rows(), rows_matched: matched, complete_population: true } }
}

pub fn sum_col(data: &TableData, col: &str) -> (f64, OpMeta) {
    let mut s = 0.0;
    if let Some(ci) = data.col_idx(col) {
        for row in &data.rows { if let Some(n) = row[ci].as_number() { s += n; } }
    }
    (s, OpMeta { rows_considered: data.total_rows(), rows_matched: data.total_rows(), complete_population: true })
}

#[derive(Clone, Debug)]
pub struct DiffRow {
    pub key: String,
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub diff: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct CompareOutcome {
    pub diffs: Vec<DiffRow>,
    pub meta: OpMeta,
}
pub fn compare_tables(a: &TableData, b: &TableData, key_col: &str, val_col: &str) -> CompareOutcome {
    let build = |d: &TableData| -> BTreeMap<String, Option<f64>> {
        let mut m = BTreeMap::new();
        if let (Some(ki), Some(vi)) = (d.col_idx(key_col), d.col_idx(val_col)) {
            for row in &d.rows { m.insert(row[ki].to_display(), row[vi].as_number()); }
        }
        m
    };
    let ma = build(a); let mb = build(b);
    let mut keys: Vec<&String> = ma.keys().chain(mb.keys()).collect();
    keys.sort_unstable(); keys.dedup();
    let mut diffs: Vec<DiffRow> = keys.iter().map(|k| {
        let va = ma.get(*k).copied().flatten();
        let vb = mb.get(*k).copied().flatten();
        let diff = match (va, vb) { (Some(x), Some(y)) => Some(x - y), _ => None };
        DiffRow { key: (*k).clone(), a: va, b: vb, diff }
    }).collect();
    diffs.sort_by(|x, y| {
        let ax = x.diff.map(|d| d.abs()).unwrap_or(f64::NEG_INFINITY);
        let ay = y.diff.map(|d| d.abs()).unwrap_or(f64::NEG_INFINITY);
        ay.total_cmp(&ax).then(x.key.cmp(&y.key))
    });
    let considered = a.total_rows() + b.total_rows();
    CompareOutcome { diffs,
        meta: OpMeta { rows_considered: considered, rows_matched: considered, complete_population: true } }
}

pub fn missing_rows(data: &TableData, col: &str) -> FilterOutcome {
    let mut rows = Vec::new();
    if let Some(ci) = data.col_idx(col) {
        for (ri, row) in data.rows.iter().enumerate() {
            if row[ci].is_empty() { rows.push(data.row_numbers[ri]); }
        }
    }
    let matched = rows.len();
    FilterOutcome { row_numbers: rows,
        meta: OpMeta { rows_considered: data.total_rows(), rows_matched: matched, complete_population: true } }
}

#[derive(Clone, Debug)]
pub struct ReconcileOutcome {
    pub sum: f64,
    pub expected: f64,
    pub diff: f64,
    pub reconciled: bool,
    pub meta: OpMeta,
}
pub fn reconcile(data: &TableData, col: &str, expected: f64) -> ReconcileOutcome {
    let (sum, meta) = sum_col(data, col);
    let diff = sum - expected;
    let tol = 0.005 * expected.abs().max(1.0);
    ReconcileOutcome { sum, expected, diff, reconciled: diff.abs() <= tol, meta }
}

// ---------- formula evaluation ----------

pub fn eval_cell_formula(sheet: &Sheet, cell: &Cell) -> Result<f64, String> {
    let f = cell.formula.as_ref().ok_or_else(|| "not a formula cell".to_string())?;
    let expr = f.strip_prefix('=').unwrap_or(f);
    let mut p = FormulaParser { sheet, chars: expr.chars().collect(), pos: 0, depth: 0 };
    let v = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.chars.len() { return Err(format!("trailing input in formula {f}")); }
    Ok(v)
}

struct FormulaParser<'a> {
    sheet: &'a Sheet,
    chars: Vec<char>,
    pos: usize,
    depth: usize,
}
impl<'a> FormulaParser<'a> {
    fn skip_ws(&mut self) { while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() { self.pos += 1; } }
    fn peek(&mut self) -> Option<char> { self.skip_ws(); self.chars.get(self.pos).copied() }
    fn eat(&mut self, c: char) -> bool {
        self.skip_ws();
        if self.chars.get(self.pos) == Some(&c) { self.pos += 1; true } else { false }
    }
    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut v = self.parse_term()?;
        loop {
            if self.eat('+') { v += self.parse_term()?; }
            else if self.eat('-') { v -= self.parse_term()?; }
            else { break; }
        }
        Ok(v)
    }
    fn parse_term(&mut self) -> Result<f64, String> {
        let mut v = self.parse_factor()?;
        loop {
            if self.eat('*') { v *= self.parse_factor()?; }
            else if self.eat('/') {
                let d = self.parse_factor()?;
                if d == 0.0 { return Err("#DIV/0!".into()); }
                v /= d;
            } else { break; }
        }
        Ok(v)
    }
    fn parse_factor(&mut self) -> Result<f64, String> {
        if self.depth > 64 { return Err("formula too deep".into()); }
        if self.eat('-') { self.depth += 1; let v = -self.parse_factor()?; self.depth -= 1; return Ok(v); }
        if self.eat('+') { return self.parse_factor(); }
        if self.eat('(') {
            self.depth += 1;
            let v = self.parse_expr()?;
            self.depth -= 1;
            if !self.eat(')') { return Err("expected )".into()); }
            return Ok(v);
        }
        // number?
        self.skip_ws();
        let start = self.pos;
        if self.chars.get(self.pos).map(|c| c.is_ascii_digit() || *c == '.').unwrap_or(false) && !self.looks_like_cellref() {
            while self.pos < self.chars.len() && (self.chars[self.pos].is_ascii_digit() || self.chars[self.pos] == '.') { self.pos += 1; }
            let s: String = self.chars[start..self.pos].iter().collect();
            return s.parse::<f64>().map_err(|_| format!("bad number {s}"));
        }
        // identifier: function or cellref [A-Z]+[0-9]+ (optional $ and :range)
        let mut letters = String::new();
        while self.pos < self.chars.len() && (self.chars[self.pos].is_ascii_alphabetic() || self.chars[self.pos] == '$') {
            if self.chars[self.pos] != '$' { letters.push(self.chars[self.pos]); }
            self.pos += 1;
        }
        if letters.is_empty() { return Err(format!("unexpected token at {}", self.pos)); }
        if self.peek() == Some('(') {
            // function
            self.eat('(');
            let fname = letters.to_uppercase();
            let mut vals: Vec<f64> = Vec::new();
            if self.peek() != Some(')') {
                loop {
                    // range A1:B5 as single arg
                    let save = self.pos;
                    if let Ok(range_vals) = self.try_parse_range() {
                        vals.extend(range_vals);
                    } else {
                        self.pos = save;
                        vals.push(self.parse_expr()?);
                    }
                    if self.eat(',') { continue; }
                    break;
                }
            }
            if !self.eat(')') { return Err("expected ) in function".into()); }
            return agg_fn(&fname, &vals);
        }
        // cell ref: digits after letters
        let mut digits = String::new();
        while self.pos < self.chars.len() && (self.chars[self.pos].is_ascii_digit() || self.chars[self.pos] == '$') {
            if self.chars[self.pos] != '$' { digits.push(self.chars[self.pos]); }
            self.pos += 1;
        }
        if digits.is_empty() { return Err("expected function or cell ref".into()); }
        let a1 = format!("{letters}{digits}");
        let (r, c) = parse_a1(&a1).ok_or_else(|| format!("bad ref {a1}"))?;
        match self.sheet.get(r, c) {
            Some(cell) => match &cell.value {
                CellValue::Number(n) => Ok(*n),
                CellValue::Empty => Ok(0.0),
                CellValue::Text(s) => s.trim().parse::<f64>().map_err(|_| "#VALUE!".to_string()),
                CellValue::Error(e) => Err(e.clone()),
                CellValue::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            },
            None => Ok(0.0),
        }
    }
    fn looks_like_cellref(&self) -> bool {
        // digits starting token that is followed by letters is not a plain number
        let mut i = self.pos;
        while i < self.chars.len() && (self.chars[i].is_ascii_digit() || self.chars[i] == '.') { i += 1; }
        i < self.chars.len() && self.chars[i].is_ascii_alphabetic()
    }
    fn try_parse_range(&mut self) -> Result<Vec<f64>, String> {
        let save = self.pos;
        let read_ref = |p: &mut FormulaParser<'a>| -> Result<(usize, usize), String> {
            p.skip_ws();
            let mut letters = String::new();
            while p.pos < p.chars.len() && (p.chars[p.pos].is_ascii_alphabetic() || p.chars[p.pos] == '$') {
                if p.chars[p.pos] != '$' { letters.push(p.chars[p.pos]); }
                p.pos += 1;
            }
            let mut digits = String::new();
            while p.pos < p.chars.len() && (p.chars[p.pos].is_ascii_digit() || p.chars[p.pos] == '$') {
                if p.chars[p.pos] != '$' { digits.push(p.chars[p.pos]); }
                p.pos += 1;
            }
            if letters.is_empty() || digits.is_empty() { return Err("no ref".into()); }
            parse_a1(&format!("{letters}{digits}")).ok_or_else(|| "bad ref".to_string())
        };
        let (r1, c1) = read_ref(self)?;
        if !self.eat(':') { self.pos = save; return Err("not a range".into()); }
        let (r2, c2) = read_ref(self)?;
        let mut out = Vec::new();
        for r in r1.min(r2)..=r1.max(r2) {
            for c in c1.min(c2)..=c1.max(c2) {
                if let Some(cell) = self.sheet.get(r, c) {
                    if let Some(n) = cell.value.as_number() { out.push(n); }
                }
            }
        }
        Ok(out)
    }
}
fn agg_fn(name: &str, vals: &[f64]) -> Result<f64, String> {
    match name {
        "SUM" => Ok(vals.iter().sum()),
        "AVERAGE" => if vals.is_empty() { Err("#DIV/0!".into()) } else { Ok(vals.iter().sum::<f64>() / vals.len() as f64) },
        "MIN" => vals.iter().copied().fold(None::<f64>, |a, b| Some(a.map_or(b, |x: f64| x.min(b)))).ok_or("#VALUE!".to_string()),
        "MAX" => vals.iter().copied().fold(None::<f64>, |a, b| Some(a.map_or(b, |x: f64| x.max(b)))).ok_or("#VALUE!".to_string()),
        "COUNT" => Ok(vals.len() as f64),
        _ => Err(format!("unsupported function {name}")),
    }
}

#[derive(Clone, Debug)]
pub struct FormulaErrorRow {
    pub cell_ref: String,
    pub cached: String,
    pub evaluated: Result<f64, String>,
}
pub fn formula_errors(sheet: &Sheet) -> Vec<FormulaErrorRow> {
    let mut out = Vec::new();
    for cell in sheet.cells.values() {
        if cell.formula.is_none() { continue; }
        let ev = eval_cell_formula(sheet, cell);
        let bad = match (&cell.value, &ev) {
            (CellValue::Error(_), _) => true,
            (CellValue::Number(n), Ok(v)) => (n - v).abs() > 1e-6 * (1.0 + n.abs()),
            (_, Err(_)) => true,
            _ => false,
        };
        if bad {
            out.push(FormulaErrorRow { cell_ref: cell.a1(), cached: cell.value.to_display(), evaluated: ev });
        }
    }
    out
}

// ---------- CSV ----------

pub fn parse_delimited(bytes: &[u8], delim: u8) -> Vec<Vec<String>> {
    let text = String::from_utf8_lossy(bytes);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_q = false;
    let mut chars = text.chars().peekable();
    let mut field_started = false;
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') { chars.next(); field.push('"'); }
                else { in_q = false; }
            } else { field.push(c); }
            continue;
        }
        match c {
            '"' if field.is_empty() && !field_started => { in_q = true; field_started = true; }
            c if c as u32 == delim as u32 => { row.push(std::mem::take(&mut field)); field_started = false; }
            '\r' => {}
            '\n' => { row.push(std::mem::take(&mut field)); field_started = false; rows.push(std::mem::take(&mut row)); }
            _ => { field.push(c); field_started = true; }
        }
    }
    if field_started || !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    while rows.last().map(|r| r.iter().all(|f| f.is_empty())).unwrap_or(false) { rows.pop(); }
    rows
}

pub fn value_from_str(s: &str) -> CellValue {
    let t = s.trim();
    if t.is_empty() { return CellValue::Empty; }
    if t.starts_with('=') { return CellValue::Text(s.to_string()); }
    if let Ok(n) = t.parse::<f64>() {
        // keep date-like 2026-01-15 as text (parse fails anyway); plain numbers numeric
        if (!t.contains(['-', '/']) || t.starts_with('-'))
            && t.matches(|c: char| c.is_ascii_digit()).count() > 0 && !t.contains(':') {
                return CellValue::Number(n);
            }
    }
    match t.to_uppercase().as_str() {
        "TRUE" => return CellValue::Bool(true),
        "FALSE" => return CellValue::Bool(false),
        _ => {}
    }
    if t.starts_with('#') && (t.ends_with('!') || t.ends_with('?')) {
        return CellValue::Error(t.to_string());
    }
    CellValue::Text(s.to_string())
}

pub fn workbook_from_grid(id: &str, sheet_name: &str, grid: Vec<Vec<String>>) -> Workbook {
    let mut sheet = Sheet::new(sheet_name);
    for (ri, row) in grid.iter().enumerate() {
        for (ci, raw) in row.iter().enumerate() {
            let mut cell = Cell::new(ri + 1, ci + 1, value_from_str(raw));
            if raw.trim_start().starts_with('=') {
                cell.formula = Some(raw.trim().to_string());
                cell.value = CellValue::Empty;
            }
            sheet.set(cell);
        }
    }
    Workbook { id: id.into(), version: 1, sheets: vec![sheet], named_ranges: Vec::new() }
}

// ---------- persistence (escaped text) ----------

fn esc(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '%' => o.push_str("%25"),
            '\t' => o.push_str("%09"),
            '\n' => o.push_str("%0A"),
            '\r' => o.push_str("%0D"),
            _ => o.push(c),
        }
    }
    o
}
fn unesc(s: &str) -> String {
    let mut o = String::new();
    let mut cs = s.chars().peekable();
    while let Some(c) = cs.next() {
        if c == '%' {
            let h: String = cs.by_ref().take(2).collect();
            if let Ok(n) = u32::from_str_radix(&h, 16) {
                if let Some(ch) = char::from_u32(n) { o.push(ch); continue; }
            }
            o.push('%'); o.push_str(&h);
        } else { o.push(c); }
    }
    o
}

pub fn save_workbook(wb: &Workbook, path: &std::path::Path) -> Result<(), String> {
    let mut buf = String::new();
    buf.push_str(&format!("WB\t{}\t{}\n", esc(&wb.id), wb.version));
    for (name, refr) in &wb.named_ranges {
        buf.push_str(&format!("NR\t{}\t{}\n", esc(name), esc(refr)));
    }
    for sh in &wb.sheets {
        buf.push_str(&format!("SHEET\t{}\n", esc(&sh.name)));
        for cell in sh.cells.values() {
            let (code, val) = match &cell.value {
                CellValue::Empty => ("0", String::new()),
                CellValue::Number(n) => ("1", n.to_string()),
                CellValue::Text(s) => ("2", s.clone()),
                CellValue::Bool(b) => ("3", if *b { "TRUE".into() } else { "FALSE".into() }),
                CellValue::Error(e) => ("4", e.clone()),
            };
            buf.push_str(&format!("CELL\t{}\t{}\t{}\t{}\t{}\t{}\n",
                cell.row, cell.col, code, esc(&val),
                esc(cell.formula.as_deref().unwrap_or("")), esc(&cell.number_format)));
        }
        buf.push_str("ENDSHEET\n");
    }
    buf.push_str("END\n");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, buf).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{e}"))?;
    Ok(())
}

pub fn load_workbook(path: &std::path::Path) -> Result<Workbook, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut wb = Workbook { id: String::new(), version: 1, sheets: Vec::new(), named_ranges: Vec::new() };
    let mut cur: Option<Sheet> = None;
    for (ln, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        match f.first().copied().unwrap_or("") {
            "WB" => {
                if f.len() < 3 { return Err(format!("{}:{} bad WB", path.display(), ln+1)); }
                wb.id = unesc(f[1]);
                wb.version = f[2].parse().map_err(|_| "bad version".to_string())?;
            }
            "NR" => { if f.len() >= 3 { wb.named_ranges.push((unesc(f[1]), unesc(f[2]))); } }
            "SHEET" => { cur = Some(Sheet::new(&unesc(f.get(1).copied().unwrap_or("")))); }
            "CELL" => {
                if f.len() < 7 { return Err(format!("{}:{} bad CELL", path.display(), ln+1)); }
                let row: usize = f[1].parse().map_err(|_| "bad row".to_string())?;
                let col: usize = f[2].parse().map_err(|_| "bad col".to_string())?;
                let valstr = unesc(f[4]);
                let value = match f[3] {
                    "0" => CellValue::Empty,
                    "1" => CellValue::Number(valstr.parse().map_err(|_| "bad number".to_string())?),
                    "2" => CellValue::Text(valstr),
                    "3" => CellValue::Bool(valstr == "TRUE"),
                    "4" => CellValue::Error(valstr),
                    _ => return Err(format!("{}:{} bad cell code", path.display(), ln+1)),
                };
                let formula = unesc(f[5]);
                let mut cell = Cell::new(row, col, value);
                if !formula.is_empty() { cell.formula = Some(formula); }
                cell.number_format = unesc(f[6]);
                cur.as_mut().ok_or("CELL outside SHEET")?.set(cell);
            }
            "ENDSHEET" => { if let Some(s) = cur.take() { wb.sheets.push(s); } }
            "END" => {}
            "" => {}
            other => return Err(format!("{}:{} unknown record {other}", path.display(), ln+1)),
        }
    }
    Ok(wb)
}

// ---------- ZIP + DEFLATE (for XLSX) ----------

fn find_eocd(buf: &[u8]) -> Option<usize> {
    if buf.len() < 22 { return None; }
    let start = buf.len().saturating_sub(65557);
    let mut i = buf.len() - 22;
    loop {
        if &buf[i..i+4] == b"PK\x05\x06" { return Some(i); }
        if i == start { return None; }
        i -= 1;
    }
}
fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o+1]]) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o+1], b[o+2], b[o+3]]) }

pub fn unzip_entries(buf: &[u8]) -> Result<HashMap<String, Vec<u8>>, String> {
    let eocd = find_eocd(buf).ok_or("zip: EOCD not found")?;
    let count = u16le(buf, eocd + 10) as usize;
    let cd_off = u32le(buf, eocd + 16) as usize;
    let mut out = HashMap::new();
    let mut p = cd_off;
    for _ in 0..count {
        if p + 46 > buf.len() || &buf[p..p+4] != b"PK\x01\x02" { return Err("zip: bad central directory".into()); }
        let method = u16le(buf, p + 10);
        let comp_size = u32le(buf, p + 20) as usize;
        let name_len = u16le(buf, p + 28) as usize;
        let extra_len = u16le(buf, p + 30) as usize;
        let comment_len = u16le(buf, p + 32) as usize;
        let local_off = u32le(buf, p + 42) as usize;
        let name = String::from_utf8_lossy(&buf[p+46..p+46+name_len]).into_owned();
        if local_off + 30 > buf.len() || &buf[local_off..local_off+4] != b"PK\x03\x04" {
            return Err(format!("zip: bad local header for {name}"));
        }
        let ln = u16le(buf, local_off + 26) as usize;
        let le = u16le(buf, local_off + 28) as usize;
        let data_start = local_off + 30 + ln + le;
        if data_start + comp_size > buf.len() { return Err(format!("zip: truncated {name}")); }
        let comp = &buf[data_start..data_start+comp_size];
        let data = match method {
            0 => comp.to_vec(),
            8 => inflate(comp)?,
            _ => return Err(format!("zip: unsupported method {method} for {name}")),
        };
        out.insert(name, data);
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}

struct BitReader<'a> { data: &'a [u8], pos: usize, bit: u32 }
impl<'a> BitReader<'a> {
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..n {
            if self.pos >= self.data.len() { return Err("deflate: unexpected EOF".into()); }
            let b = (self.data[self.pos] >> self.bit) & 1;
            v |= (b as u32) << i;
            self.bit += 1;
            if self.bit == 8 { self.bit = 0; self.pos += 1; }
        }
        Ok(v)
    }
    fn align_byte(&mut self) {
        if self.bit != 0 { self.bit = 0; self.pos += 1; }
    }
}

struct Huffman { counts: [u16; 16], symbols: Vec<u16> }
impl Huffman {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0u16; 16];
        for &l in lengths { if l > 0 { counts[l as usize] += 1; } }
        let mut offs = [0u16; 16];
        for i in 1..16 { offs[i] = offs[i-1] + counts[i-1]; }
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        // place symbols in order (canonical)
        let mut next = offs;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                symbols[next[l as usize] as usize] = sym as u16;
                next[l as usize] += 1;
            }
        }
        Huffman { counts, symbols }
    }
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("deflate: bad huffman code".into())
    }
}

pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut br = BitReader { data, pos: 0, bit: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                if br.pos + 4 > data.len() { return Err("deflate: truncated stored block".into()); }
                let len = u16le(data, br.pos) as usize;
                br.pos += 4;
                if br.pos + len > data.len() { return Err("deflate: truncated stored data".into()); }
                out.extend_from_slice(&data[br.pos..br.pos+len]);
                br.pos += len;
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    ll[0..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    (Huffman::new(&ll), Huffman::new(&[5u8; 30]))
                } else {
                    let hlit = br.bits(5)? as usize + 257;
                    let hdist = br.bits(5)? as usize + 1;
                    let hclen = br.bits(4)? as usize + 4;
                    const ORDER: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];
                    let mut clen = [0u8; 19];
                    for i in 0..hclen { clen[ORDER[i]] = br.bits(3)? as u8; }
                    let chuff = Huffman::new(&clen);
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0;
                    while i < total {
                        let sym = chuff.decode(&mut br)?;
                        match sym {
                            0..=15 => { lengths[i] = sym as u8; i += 1; }
                            16 => {
                                if i == 0 { return Err("deflate: repeat with no prev".into()); }
                                let prev = lengths[i-1];
                                let rep = 3 + br.bits(2)? as usize;
                                for _ in 0..rep { if i >= total { return Err("deflate: lengths overflow".into()); } lengths[i] = prev; i += 1; }
                            }
                            17 => { let rep = 3 + br.bits(3)? as usize; i += rep; }
                            18 => { let rep = 11 + br.bits(7)? as usize; i += rep; }
                            _ => return Err("deflate: bad length symbol".into()),
                        }
                    }
                    if i > total { return Err("deflate: lengths overflow".into()); }
                    let lit = Huffman::new(&lengths[..hlit]);
                    let dist = Huffman::new(&lengths[hlit..]);
                    (lit, dist)
                };
                loop {
                    let sym = lit.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        const LB: [usize; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
                        const LE: [u32; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
                        const DB: [usize; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
                        const DE: [u32; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
                        let li = (sym - 257) as usize;
                        if li >= 29 { return Err("deflate: bad length".into()); }
                        let length = LB[li] + br.bits(LE[li])? as usize;
                        let dsym = dist.decode(&mut br)? as usize;
                        if dsym >= 30 { return Err("deflate: bad distance".into()); }
                        let distance = DB[dsym] + br.bits(DE[dsym])? as usize;
                        if distance > out.len() { return Err("deflate: distance too far".into()); }
                        let start = out.len() - distance;
                        for k in 0..length { let b = out[start + k]; out.push(b); }
                    }
                }
            }
            _ => return Err("deflate: reserved block type".into()),
        }
        if bfinal == 1 { break; }
    }
    Ok(out)
}

// ---------- XLSX XML-lite ----------

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos+1..];
        if let Some(ep) = after.find(';') {
            let ent = &after[..ep];
            let decoded = match ent {
                "amp" => Some("&".to_string()),
                "lt" => Some("<".to_string()),
                "gt" => Some(">".to_string()),
                "quot" => Some("\"".to_string()),
                "apos" => Some("'".to_string()),
                _ => {
                    if let Some(num) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(num, 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                    } else if let Some(num) = ent.strip_prefix('#') {
                        num.parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                    } else { None }
                }
            };
            match decoded {
                Some(d) => { out.push_str(&d); rest = &after[ep+1..]; continue; }
                None => { out.push('&'); rest = after; continue; }
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let pat = format!("{name}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')? + start;
    Some(decode_entities(&tag[start..end]))
}

fn strip_inner_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        if c == '<' { in_tag = true; }
        else if c == '>' { in_tag = false; }
        else if !in_tag { out.push(c); }
    }
    decode_entities(&out)
}

fn extract_between<'a>(s: &'a str, open: &str, close: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(a) = rest.find(open) {
        let after = &rest[a+open.len()..];
        match after.find(close) {
            Some(b) => { out.push(&after[..b]); rest = &after[b+close.len()..]; }
            None => break,
        }
    }
    out
}

fn builtin_fmt(id: u32) -> &'static str {
    match id {
        0 => "General", 1 => "0", 2 => "0.00", 3 => "#,##0", 4 => "#,##0.00",
        9 => "0%", 10 => "0.00%", 14 => "mm-dd-yy", 15 => "d-mmm-yy", 16 => "d-mmm",
        17 => "mmm-yy", 18 => "h:mm AM/PM", 19 => "h:mm:ss AM/PM", 20 => "h:mm",
        21 => "h:mm:ss", 22 => "m/d/yy h:mm", 37 => "#,##0 ;(#,##0)", 38 => "#,##0 ;[Red](#,##0)",
        39 => "#,##0.00;(#,##0.00)", 40 => "#,##0.00;[Red](#,##0.00)", 44 => "_(\"$\"* #,##0.00_)",
        45 => "mm:ss", 46 => "[h]:mm:ss", 47 => "mmss.0", 48 => "##0.0E+0", 49 => "@",
        _ => "General",
    }
}

pub fn parse_xlsx(bytes: &[u8], id: &str, version: u32) -> Result<Workbook, String> {
    let entries = unzip_entries(bytes)?;
    let get = |name: &str| -> Result<String, String> {
        entries.get(name).map(|b| String::from_utf8_lossy(b).into_owned())
            .ok_or_else(|| format!("xlsx: missing {name}"))
    };
    // shared strings
    let mut shared: Vec<String> = Vec::new();
    if let Some(b) = entries.get("xl/sharedStrings.xml") {
        let xml = String::from_utf8_lossy(b);
        for si in extract_between(&xml, "<si>", "</si>").into_iter().chain(extract_between(&xml, "<si ", "</si>")) {
            let mut text = String::new();
            for t in extract_between(si, "<t>", "</t>").into_iter().chain(extract_between(si, "<t ", "</t>")) {
                let close = t.find('>').map(|g| &t[g+1..]).unwrap_or(t);
                text.push_str(&decode_entities(close));
            }
            if text.is_empty() { text = strip_inner_tags(si); }
            shared.push(text);
        }
        // the chained double-scan can duplicate; rebuild deterministically:
        if !shared.is_empty() && xml.contains("<si>") && xml.contains("<si ") {
            shared.clear();
            let mut rest: &str = &xml;
            while let Some(a) = rest.find("<si") {
                let after = &rest[a+3..];
                let (inner, next) = match after.find("</si>") {
                    Some(b) => (&after[..b], &after[b+5..]),
                    None => break,
                };
                let mut text = String::new();
                let mut r2 = inner;
                while let Some(ta) = r2.find("<t") {
                    let seg = &r2[ta+2..];
                    if let Some(gt) = seg.find('>') {
                        let after_gt = &seg[gt+1..];
                        if let Some(lt) = after_gt.find('<') {
                            text.push_str(&decode_entities(&after_gt[..lt]));
                            r2 = &after_gt[lt..];
                            continue;
                        }
                    }
                    break;
                }
                if text.is_empty() { text = strip_inner_tags(inner); }
                shared.push(text);
                rest = next;
            }
        }
    }
    // styles -> xf index -> format string
    let mut xf_fmts: Vec<String> = Vec::new();
    if let Some(b) = entries.get("xl/styles.xml") {
        let xml = String::from_utf8_lossy(b);
        let mut custom: HashMap<u32, String> = HashMap::new();
        for seg in xml.split("<numFmt") {
            if let Some(id) = seg.find("numFmtId=\"") {
                let rest = &seg[id+10..];
                if let Some(q) = rest.find('"') {
                    if let Ok(nid) = rest[..q].parse::<u32>() {
                        if let Some(code) = attr(seg, "formatCode") { custom.insert(nid, code); }
                    }
                }
            }
        }
        if let Some(start) = xml.find("<cellXfs") {
            let seg = &xml[start..];
            let end = seg.find("</cellXfs>").unwrap_or(seg.len());
            for xf in seg[..end].split("<xf") {
                if let Some(fid_s) = attr(xf, "numFmtId") {
                    let fid: u32 = fid_s.parse().unwrap_or(0);
                    xf_fmts.push(custom.get(&fid).cloned().unwrap_or_else(|| builtin_fmt(fid).to_string()));
                }
            }
        }
    }
    // workbook + rels
    let wbxml = get("xl/workbook.xml")?;
    let relsxml = entries.get("xl/_rels/workbook.xml.rels").map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default();
    let mut rel_map: HashMap<String, String> = HashMap::new();
    for seg in relsxml.split("<Relationship") {
        if let (Some(idv), Some(tgt)) = (attr(seg, "Id"), attr(seg, "Target")) {
            rel_map.insert(idv, tgt);
        }
    }
    let mut named_ranges = Vec::new();
    {
        let mut rest: &str = &wbxml;
        while let Some(a) = rest.find("<definedName ") {
            let seg = &rest[a+"<definedName ".len()..];
            if let Some(name) = attr(seg, "name") {
                if let Some(gt) = seg.find('>') {
                    if let Some(lt) = seg[gt..].find('<') {
                        let refr = seg[gt+1..gt+lt].trim().to_string();
                        named_ranges.push((name, refr));
                    }
                }
            }
            rest = seg;
        }
    }
    let mut sheets = Vec::new();
    for seg in wbxml.split("<sheet") {
        let (Some(sname), rid) = (attr(seg, "name"), attr(seg, "r:id").or_else(|| attr(seg, "id"))) else { continue };
        let target = rid.and_then(|r| rel_map.get(&r).cloned()).unwrap_or_else(|| "worksheets/sheet1.xml".into());
        let path = if target.starts_with('/') { target.trim_start_matches('/').to_string() }
            else if let Some(stripped) = target.strip_prefix("xl/") { format!("xl/{stripped}") }
            else { format!("xl/{target}") };
        let path = path.replace('\\', "/");
        let xmlb = entries.get(&path).ok_or_else(|| format!("xlsx: missing sheet part {path}"))?;
        let xml = String::from_utf8_lossy(xmlb);
        sheets.push(parse_sheet_xml(&xml, &sname, &shared, &xf_fmts));
    }
    if sheets.is_empty() { return Err("xlsx: no sheets".into()); }
    Ok(Workbook { id: id.into(), version, sheets, named_ranges })
}

fn parse_sheet_xml(xml: &str, name: &str, shared: &[String], xf_fmts: &[String]) -> Sheet {
    let mut sheet = Sheet::new(name);
    let mut rest = xml;
    while let Some(a) = rest.find("<c") {
        let after = &rest[a+2..];
        // must be a cell tag: next char space, /, > or end of tag name (but not <col etc handled by attr presence)
        let gt = match after.find('>') { Some(g) => g, None => break };
        let tag = &after[..gt];
        if !(tag.is_empty() || tag.starts_with(' ') || tag.starts_with('\t') || tag.starts_with('/')) {
            rest = &after[gt+1..];
            continue;
        }
        let (inner, next) = if tag.ends_with('/') {
            ("", &after[gt+1..])
        } else {
            match after[gt+1..].find("</c>") {
                Some(b) => (&after[gt+1..gt+1+b], &after[gt+1+b+4..]),
                None => break,
            }
        };
        let rref = attr(tag, "r").unwrap_or_default();
        let Some((row, col)) = parse_a1(&rref) else { rest = next; continue };
        let t = attr(tag, "t").unwrap_or_default();
        let sidx: usize = attr(tag, "s").and_then(|s| s.parse().ok()).unwrap_or(0);
        let fmt = xf_fmts.get(sidx).cloned().unwrap_or_else(|| "General".into());
        // formula
        let mut formula = None;
        if let Some(fa) = inner.find("<f") {
            let seg = &inner[fa+2..];
            if let Some(g) = seg.find('>') {
                let after_gt = &seg[g+1..];
                if let Some(lt) = after_gt.find('<') {
                    formula = Some(format!("={}", decode_entities(after_gt[..lt].trim())));
                }
            }
        }
        let kval = extract_between(inner, "<v>", "</v>").first().map(|s| s.to_string());
        let mut value = match t.as_str() {
            "s" => kval.and_then(|v| v.trim().parse::<usize>().ok())
                .and_then(|i| shared.get(i).cloned()).map(CellValue::Text).unwrap_or(CellValue::Empty),
            "inlineStr" => {
                let mut text = String::new();
                if let Some(ta) = inner.find("<t") {
                    let seg = &inner[ta+2..];
                    if let Some(g) = seg.find('>') {
                        let ag = &seg[g+1..];
                        if let Some(lt) = ag.find('<') { text = decode_entities(&ag[..lt]); }
                    }
                }
                if text.is_empty() { text = strip_inner_tags(inner); }
                CellValue::Text(text)
            }
            "str" => kval.map(|v| CellValue::Text(decode_entities(&v))).unwrap_or(CellValue::Empty),
            "b" => CellValue::Bool(kval.map(|v| v.trim() == "1").unwrap_or(false)),
            "e" => kval.map(|v| CellValue::Error(decode_entities(&v))).unwrap_or(CellValue::Error("#VALUE!".into())),
            _ => kval.and_then(|v| {
                let v = v.trim();
                v.parse::<f64>().map(CellValue::Number).ok().or_else(|| {
                    if v.is_empty() { CellValue::Empty.into() }
                    else if v.starts_with('#') && (v.ends_with('!') || v.ends_with('?')) { CellValue::Error(decode_entities(v)).into() }
                    else { CellValue::Text(decode_entities(v)).into() }
                })
            }).unwrap_or(CellValue::Empty),
        };
        if formula.is_some() && matches!(value, CellValue::Empty) {
            // keep cached-empty; formula evaluation on demand
        }
        let mut cell = Cell::new(row, col, std::mem::replace(&mut value, CellValue::Empty));
        cell.formula = formula;
        cell.number_format = fmt;
        sheet.set(cell);
        rest = next;
    }
    sheet
}

pub fn parse_workbook_bytes(bytes: &[u8], id: &str, version: u32, hint_name: &str) -> Result<Workbook, String> {
    let lower = hint_name.to_lowercase();
    if lower.ends_with(".xlsx") || lower.ends_with(".xlsm") || bytes.starts_with(b"PK\x03\x04") {
        return parse_xlsx(bytes, id, version);
    }
    if lower.ends_with(".tsv") {
        return Ok(workbook_from_grid(id, "Sheet1", parse_delimited(bytes, b'\t')));
    }
    // csv default (also .csv / no extension sniff)
    Ok(workbook_from_grid(id, "Sheet1", parse_delimited(bytes, b',')))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn csv_geometry_and_ops() {
        let csv = b"Region,Revenue,Qtr\nNorth,100,2026-01-01\nSouth,50,2026-01-01\nNorth,25,2026-02-01\n";
        let wb = parse_workbook_bytes(csv, "sales", 1, "sales.csv").unwrap();
        let sh = &wb.sheets[0];
        assert_eq!(sh.get(2, 1).unwrap().value, CellValue::Text("North".into()));
        assert_eq!(sh.get(2, 2).unwrap().value, CellValue::Number(100.0));
        let table = infer_table(sh, "sales_by_region");
        assert_eq!(table.range(), "A1:C4");
        assert_eq!(table.columns[1].typ, ColType::Number);
        assert_eq!(table.columns[2].typ, ColType::Date);
        let data = TableData::from_sheet(sh, &table);
        let (total, meta) = sum_col(&data, "Revenue");
        assert_eq!(total, 175.0);
        assert!(meta.complete_population && meta.rows_considered == 3);
        let g = group_by(&data, "Region", Some("Revenue"));
        let north = g.groups.iter().find(|x| x.key == "North").unwrap();
        assert_eq!(north.sum, Some(125.0));
        assert_eq!(north.count, 2);
        let f = filter_table(&data, "Revenue", ">", "60");
        assert_eq!(f.row_numbers, vec![2]);
        let r = reconcile(&data, "Revenue", 175.0);
        assert!(r.reconciled && r.diff.abs() < 1e-9);
        let r2 = reconcile(&data, "Revenue", 999.0);
        assert!(!r2.reconciled);
    }
    #[test]
    fn quoted_csv_and_formula_eval() {
        let csv = b"Name,Qty,Price,Total\n\"Widget, large\",3,2.5,=B2*C2\nGadget,2,10,=SUM(B2:B3)\n";
        let wb = parse_workbook_bytes(csv, "w", 1, "w.csv").unwrap();
        let sh = &wb.sheets[0];
        assert_eq!(sh.get(2, 1).unwrap().value.to_display(), "Widget, large");
        assert_eq!(eval_cell_formula(sh, sh.get(2, 4).unwrap()).unwrap(), 7.5);
        assert_eq!(eval_cell_formula(sh, sh.get(3, 4).unwrap()).unwrap(), 5.0);
        assert!(formula_errors(sh).is_empty());
    }
    #[test]
    fn compare_and_missing() {
        let a = parse_workbook_bytes(b"K,V\nx,10\ny,20\nz,\n", "a", 1, "a.csv").unwrap();
        let b = parse_workbook_bytes(b"K,V\nx,13\ny,20\nz,1\n", "b", 1, "b.csv").unwrap();
        let ta = TableData::from_sheet(&a.sheets[0], &infer_table(&a.sheets[0], "t"));
        let tb = TableData::from_sheet(&b.sheets[0], &infer_table(&b.sheets[0], "t"));
        let cmp = compare_tables(&ta, &tb, "K", "V");
        assert_eq!(cmp.diffs[0].key, "x");
        assert_eq!(cmp.diffs[0].diff, Some(-3.0));
        assert!(cmp.meta.complete_population);
        let miss = missing_rows(&ta, "V");
        assert_eq!(miss.row_numbers, vec![4]);
    }
    #[test]
    fn inflate_known_streams() {
        // zlib raw-deflate of "Hello, Rebar organ spreadsheet world! 0123456789"
        let hex = "f348cdc9c9d751084a4d4a2c52c82f4a4fcc53282e284a4d4c29ce484d2d5128cf2fca4951543030343236313533b7b00400";
        let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i+2], 16).unwrap()).collect();
        assert_eq!(inflate(&bytes).unwrap(), b"Hello, Rebar organ spreadsheet world! 0123456789");
        let hex2 = "7374240e2894e6651696a62ae4a5a6a6e4a42a94a456940000";
        let b2: Vec<u8> = (0..hex2.len()).step_by(2).map(|i| u8::from_str_radix(&hex2[i..i+2], 16).unwrap()).collect();
        let mut want = vec![b'A'; 40];
        want.extend_from_slice(b" unique needle text");
        assert_eq!(inflate(&b2).unwrap(), want);
    }
    fn stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut centrals: Vec<Vec<u8>> = Vec::new();
        for (name, data) in entries {
            let off = out.len() as u32;
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);
            let mut c = Vec::new();
            c.extend_from_slice(b"PK\x01\x02");
            c.extend_from_slice(&20u16.to_le_bytes());
            c.extend_from_slice(&20u16.to_le_bytes());
            c.extend_from_slice(&0u16.to_le_bytes());
            c.extend_from_slice(&0u16.to_le_bytes());
            c.extend_from_slice(&0u16.to_le_bytes());
            c.extend_from_slice(&0u16.to_le_bytes());
            c.extend_from_slice(&0u32.to_le_bytes());
            c.extend_from_slice(&(data.len() as u32).to_le_bytes());
            c.extend_from_slice(&(data.len() as u32).to_le_bytes());
            c.extend_from_slice(&(name.len() as u16).to_le_bytes());
            c.extend_from_slice(&0u16.to_le_bytes()); // extra
            c.extend_from_slice(&0u16.to_le_bytes()); // comment
            c.extend_from_slice(&0u16.to_le_bytes()); // disk
            c.extend_from_slice(&0u16.to_le_bytes()); // int attr
            c.extend_from_slice(&0u32.to_le_bytes()); // ext attr
            c.extend_from_slice(&off.to_le_bytes());
            c.extend_from_slice(name.as_bytes());
            centrals.push(c);
        }
        let cd_off = out.len() as u32;
        let mut cd_len = 0u32;
        for c in &centrals { out.extend_from_slice(c); cd_len += c.len() as u32; }
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(centrals.len() as u16).to_le_bytes());
        out.extend_from_slice(&(centrals.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }
    #[test]
    fn xlsx_stored_zip_geometry_formulas_formats() {
        let wbxml = r#"<workbook xmlns:r="x"><sheets><sheet name="Regional Sales" sheetId="1" r:id="rId1"/></sheets><definedNames><definedName name="sales_by_region">Regional Sales!$A$1:$B$3</definedName></definedNames></workbook>"#;
        let rels = r#"<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>"#;
        let shared = r#"<sst count="3"><si><t>Region</t></si><si><t>North</t></si><si><t>Revenue</t></si></sst>"#;
        let styles = r#"<styleSheet><numFmts count="1"><numFmt numFmtId="164" formatCode="&quot;$&quot;#,##0"/></numFmts><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="164"/></cellXfs></styleSheet>"#;
        let sheet1 = r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>2</v></c></row><row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" s="1"><f>B2</f><v>100</v></c></row><row r="3"><c r="B3" s="1"><v>#DIV/0!</v></c></row></sheetData></worksheet>"#.replace("<f>B2</f><v>100</v>", "<v>100</v>");
        let zip = stored_zip(&[
            ("xl/workbook.xml", wbxml.as_bytes()),
            ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
            ("xl/sharedStrings.xml", shared.as_bytes()),
            ("xl/styles.xml", styles.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
        ]);
        let wb = parse_xlsx(&zip, "quarterly-sales", 7).unwrap();
        assert_eq!(wb.version, 7);
        assert_eq!(wb.sheets.len(), 1);
        assert_eq!(wb.sheets[0].name, "Regional Sales");
        assert_eq!(wb.sheets[0].get(2, 1).unwrap().value, CellValue::Text("North".into()));
        assert_eq!(wb.sheets[0].get(2, 2).unwrap().value, CellValue::Number(100.0));
        assert_eq!(wb.sheets[0].get(2, 2).unwrap().number_format, "\"$\"#,##0");
        assert_eq!(wb.named_ranges, vec![("sales_by_region".to_string(), "Regional Sales!$A$1:$B$3".to_string())]);
        let table = infer_table(&wb.sheets[0], "sales_by_region");
        assert_eq!(table.range(), "A1:B3");
        assert_eq!(table.columns[1].name, "Revenue");
    }
    #[test]
    fn workbook_persist_roundtrip() {
        let wb = parse_workbook_bytes(b"A,B\n1,\"x\ty\"\n", "_rt", 3, "x.csv").unwrap();
        let mut wb2 = wb.clone();
        wb2.sheets[0].set({ let mut c = Cell::new(3, 1, CellValue::Number(9.0)); c.formula = Some("=A2*3".into()); c.number_format = "0.00".into(); c });
        let p = std::env::temp_dir().join(format!("rebar-sheet-rt-{}.sheet", std::process::id()));
        save_workbook(&wb2, &p).unwrap();
        let back = load_workbook(&p).unwrap();
        assert_eq!(back.id, "_rt");
        assert_eq!(back.sheets[0].get(2, 2).unwrap().value.to_display(), "x\ty");
        assert_eq!(back.sheets[0].get(3, 1).unwrap().formula.as_deref(), Some("=A2*3"));
        assert_eq!(back.sheets[0].get(3, 1).unwrap().number_format, "0.00");
        let _ = std::fs::remove_file(&p);
    }
}
