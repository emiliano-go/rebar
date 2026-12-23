//! Rust port of the Python `CallGrammar` token-level FSM.
//!
//! The Python reference lives in `model/pointer_copy_gen_head.py` and walks
//! every vocabulary piece character by character for every decode step, which
//! costs 0.15-1.3 s per step on a 50k vocabulary. This module keeps the exact
//! same state machine (five public phases, six internal sub-phases) but runs
//! the per-token walk in Rust and writes a blocked-token mask directly.
//!
//! The grammar semantics are:
//!
//! - function names are limited to the offered tools (`@0..@k-1` and/or exact
//!   names),
//! - parameter keys are limited to unused parameters of the selected tool,
//! - values are limited by type (enum/boolean/null literals, query-only
//!   numbers, quoted strings, free-form any),
//! - `)` is blocked until every required parameter is present,
//! - a structural whitespace run is capped at one character.
//!
//! Enum/bool literal sets and value kinds are computed on the Python side and
//! passed in, so the two implementations cannot drift on schema semantics;
//! only the FSM itself is duplicated here (and covered by parity tests).

use std::collections::{HashMap, HashSet};

/// Value kind of a parameter, mirroring `CallGrammar._value_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Any = 0,
    Literal = 1,
    Number = 2,
    String = 3,
}

impl ValueKind {
    pub fn from_u8(v: u8) -> Option<ValueKind> {
        match v {
            0 => Some(ValueKind::Any),
            1 => Some(ValueKind::Literal),
            2 => Some(ValueKind::Number),
            3 => Some(ValueKind::String),
            _ => None,
        }
    }
}

/// One JSON-schema parameter offered to the grammar.
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub kind: ValueKind,
    pub literals: Vec<String>,
    pub required: bool,
}

/// One tool offered to the grammar; its position is the `@i` index.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub params: Vec<Param>,
}

/// Internal grammar phases. Public phases are the five-way projection below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Start,
    StartLit,
    NoneDone,
    AfterBlock,
    NextCallLit,
    AfterCall,
    Fn,
    KeyOrClose,
    Key,
    AfterEq,
    ValLiteral,
    ValNumber,
    ValString,
    ValAfter,
    ValAny,
    NextOrEnd,
    CloseLit,
}

impl Phase {
    /// Projection onto the five public phases:
    /// `EXPECT_CALL_OR_NONE`, `EXPECT_FN`, `EXPECT_KEY_OR_CLOSE`,
    /// `EXPECT_VAL`, `EXPECT_NEXT_OR_END`.
    pub fn public_index(self) -> u32 {
        match self {
            Phase::Start | Phase::StartLit | Phase::NoneDone | Phase::AfterBlock
            | Phase::NextCallLit => 0,
            Phase::AfterCall | Phase::Fn => 1,
            Phase::KeyOrClose | Phase::Key => 2,
            Phase::AfterEq | Phase::ValLiteral | Phase::ValNumber | Phase::ValString
            | Phase::ValAfter | Phase::ValAny => 3,
            Phase::NextOrEnd | Phase::CloseLit => 4,
        }
    }
}

const WS: &str = " \t\r\n";

#[inline]
fn is_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\r' | '\n')
}

/// Mutable grammar state, mirroring Python `_GState`.
#[derive(Clone, Debug)]
struct GState {
    phase: Phase,
    buf: String,
    fn_name: String,
    tool: i32,
    key: String,
    used: Vec<String>,
    param: String,
    val: String,
    num: Vec<String>,
    quote: char,
    esc: bool,
    depth: i32,
    started: bool,
    calls: i32,
    ws_run: i32,
}

impl GState {
    fn new(phase: Phase) -> Self {
        GState {
            phase,
            buf: String::new(),
            fn_name: String::new(),
            tool: -1,
            key: String::new(),
            used: Vec::new(),
            param: String::new(),
            val: String::new(),
            num: vec![String::new()],
            quote: '\0',
            esc: false,
            depth: 0,
            started: false,
            calls: 0,
            ws_run: 0,
        }
    }

    fn start() -> Self {
        GState::new(Phase::Start)
    }

    fn fn_state() -> Self {
        GState::new(Phase::Fn)
    }

    fn after_call(calls: i32) -> Self {
        let mut st = GState::new(Phase::AfterCall);
        st.calls = calls;
        st
    }

    fn none_done() -> Self {
        GState::new(Phase::NoneDone)
    }

    fn key_or_close(tool: usize) -> Self {
        let mut st = GState::new(Phase::KeyOrClose);
        st.tool = tool as i32;
        st
    }

    fn close_lit(calls: i32) -> Self {
        let mut st = GState::new(Phase::CloseLit);
        st.calls = calls;
        st
    }

    fn after_block(calls: i32) -> Self {
        let mut st = GState::new(Phase::AfterBlock);
        st.calls = calls;
        st
    }

    /// Copy `base` into `self` for a mask probe. `val` is skipped for the two
    /// phases that never read it (they only append), which keeps the per-token
    /// copy cheap even inside a long string value.
    fn copy_for_probe(&mut self, base: &GState) {
        self.phase = base.phase;
        self.buf.clone_from(&base.buf);
        self.fn_name.clone_from(&base.fn_name);
        self.tool = base.tool;
        self.key.clone_from(&base.key);
        self.used.clone_from(&base.used);
        self.param.clone_from(&base.param);
        if !matches!(base.phase, Phase::ValString | Phase::ValAny) {
            self.val.clone_from(&base.val);
        }
        self.num.clone_from(&base.num);
        self.quote = base.quote;
        self.esc = base.esc;
        self.depth = base.depth;
        self.started = base.started;
        self.calls = base.calls;
        self.ws_run = base.ws_run;
    }
}

/// Numeric-prefix trie mirroring Python `AllowedNumTrie`'s set logic.
#[derive(Clone, Debug, Default)]
struct NumTrie {
    allowed: HashSet<String>,
    prefixes: HashSet<String>,
}

impl NumTrie {
    fn from_source(text: &str) -> Self {
        let mut allowed = HashSet::new();
        for num in scan_numbers(text) {
            allowed.insert(num);
        }
        let mut prefixes = HashSet::new();
        for num in &allowed {
            for (i, _) in num.char_indices().skip(1) {
                prefixes.insert(num[..i].to_string());
            }
            prefixes.insert(num.clone());
            prefixes.insert(String::new());
        }
        NumTrie { allowed, prefixes }
    }

    /// Mirror of `_transition_piece` for one character.
    fn transition_char(&self, states: &[String], ch: char) -> Vec<String> {
        let mut nxt: Vec<String> = Vec::new();
        let push_unique = |v: &mut Vec<String>, s: String| {
            if !v.contains(&s) {
                v.push(s);
            }
        };
        if ch.is_numeric() {
            for st in states {
                let mut cand = st.clone();
                cand.push(ch);
                if self.prefixes.contains(&cand) {
                    push_unique(&mut nxt, cand);
                }
            }
        } else if ch == '.' || ch == ',' {
            for st in states {
                let last_digit = st.chars().last().map(|c| c.is_numeric()).unwrap_or(false);
                if last_digit {
                    let mut cand = st.clone();
                    cand.push(ch);
                    if self.prefixes.contains(&cand) {
                        push_unique(&mut nxt, cand.clone());
                    }
                    if self.allowed.contains(st) {
                        push_unique(&mut nxt, String::new());
                    }
                } else if st.is_empty() || self.allowed.contains(st) {
                    push_unique(&mut nxt, String::new());
                }
            }
        } else {
            for st in states {
                if st.is_empty() || self.allowed.contains(st) {
                    push_unique(&mut nxt, String::new());
                }
            }
        }
        nxt
    }

    fn transition(&self, states: &[String], piece: &str) -> Vec<String> {
        let mut cur: Vec<String> = states.to_vec();
        for ch in piece.chars() {
            cur = self.transition_char(&cur, ch);
            if cur.is_empty() {
                break;
            }
        }
        cur
    }

    fn accepts_end(&self, states: &[String]) -> bool {
        states
            .iter()
            .any(|st| st.is_empty() || self.allowed.contains(st))
    }
}

/// Extract `\d+(?:[.,]\d+)*` spans, the ASCII/Unicode shape of
/// `NUM_SPAN_RE` in the Python module. `\d` there means a Unicode decimal
/// digit; `char::is_numeric` is the closest standard-library predicate.
fn scan_numbers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_numeric() {
            let start = i;
            while i < chars.len() && chars[i].is_numeric() {
                i += 1;
            }
            // (?:[.,]\d+)* -- a separator only continues the span when at
            // least one digit follows it.
            loop {
                if i + 1 < chars.len()
                    && (chars[i] == '.' || chars[i] == ',')
                    && chars[i + 1].is_numeric()
                {
                    i += 2;
                    while i < chars.len() && chars[i].is_numeric() {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            out.push(chars[start..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

/// Token-level call grammar. One handle per request, advanced once per
/// generated token.
pub struct CallGrammar {
    pieces: Vec<String>,
    /// Token ids grouped by their piece's first character. The first FSM
    /// step is shared per group, so a restrictive state pays one step per
    /// first character instead of one per token.
    first_groups: Vec<(char, Vec<u32>)>,
    tools: Vec<Tool>,
    /// (literal, tool index) in insertion order: `@i` first, then exact names.
    fn_literals: Vec<(String, usize)>,
    allow_none: bool,
    eos: Option<usize>,
    num_trie: NumTrie,
    state: GState,
}

impl CallGrammar {
    pub fn new(
        pieces: Vec<String>,
        tools: Vec<Tool>,
        allow_none: bool,
        allow_exact_names: bool,
        query_text: &str,
        eos: Option<usize>,
    ) -> Self {
        let mut fn_literals: Vec<(String, usize)> = Vec::new();
        for (i, _tool) in tools.iter().enumerate() {
            fn_literals.push((format!("@{i}"), i));
        }
        if allow_exact_names {
            for (i, tool) in tools.iter().enumerate() {
                if !tool.name.is_empty() && !fn_literals.iter().any(|(l, _)| l == &tool.name) {
                    fn_literals.push((tool.name.clone(), i));
                }
            }
        }
        let mut by_first: HashMap<char, Vec<u32>> = HashMap::new();
        for (tid, piece) in pieces.iter().enumerate() {
            if let Some(ch) = piece.chars().next() {
                by_first.entry(ch).or_default().push(tid as u32);
            }
        }
        let mut first_groups: Vec<(char, Vec<u32>)> = by_first.into_iter().collect();
        first_groups.sort_by_key(|(ch, _)| *ch);
        CallGrammar {
            pieces,
            first_groups,
            tools,
            fn_literals,
            allow_none,
            eos,
            num_trie: NumTrie::from_source(query_text),
            state: GState::start(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn reset(&mut self) {
        self.state = GState::start();
    }

    pub fn is_complete(&self) -> bool {
        matches!(self.state.phase, Phase::NoneDone | Phase::AfterBlock)
    }

    pub fn phase_index(&self) -> u32 {
        self.state.phase.public_index()
    }

    pub fn state_phase(&self) -> Phase {
        self.state.phase
    }

    /// Consume one generated token, keeping the state unchanged if the token
    /// cannot be consumed.
    pub fn advance(&mut self, token_id: usize) {
        if token_id >= self.pieces.len() {
            return;
        }
        let piece = &self.pieces[token_id];
        if piece.is_empty() {
            return;
        }
        let mut st = self.state.clone();
        let mut ok = true;
        for ch in piece.chars() {
            if !self.step(&mut st, ch, true) {
                ok = false;
                break;
            }
        }
        if ok {
            self.state = st;
        }
    }

    /// Fill `out` (length must be `vocab_size`) with 1 for blocked tokens and
    /// 0 for allowed ones. `eos_override` wins over the EOS stored at
    /// construction; a negative value means "use the stored EOS".
    pub fn blocked_mask(&self, eos_override: i64, out: &mut [u8]) {
        let v = self.pieces.len().min(out.len());
        out[..v].fill(1);

        // Inside an open string/any value any character is accepted until the
        // closing quote, so pieces without that quote take a shortcut and the
        // rest fall through to the FSM.
        let fast_quote: Option<char> = match self.state.phase {
            Phase::ValString => {
                if self.state.quote != '\0' {
                    Some(self.state.quote)
                } else {
                    None
                }
            }
            Phase::ValAny => {
                if self.state.quote != '\0' {
                    Some(self.state.quote)
                } else {
                    None
                }
            }
            _ => None,
        };
        let mut scratch = self.state.clone();
        if let Some(q) = fast_quote {
            for (tid, piece) in self.pieces.iter().enumerate().take(v) {
                // The Python reference leaves empty pieces blocked.
                if piece.is_empty() {
                    continue;
                }
                if !piece.contains(q) {
                    out[tid] = 0;
                    continue;
                }
                scratch.copy_for_probe(&self.state);
                let mut ok = true;
                for ch in piece.chars() {
                    if !self.step(&mut scratch, ch, false) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    out[tid] = 0;
                }
            }
        } else {
            let mut group_state = self.state.clone();
            for (ch, ids) in &self.first_groups {
                group_state.copy_for_probe(&self.state);
                if !self.step(&mut group_state, *ch, false) {
                    continue;
                }
                for &tid in ids {
                    let tid = tid as usize;
                    if tid >= v {
                        continue;
                    }
                    let mut rest = self.pieces[tid].chars();
                    rest.next();
                    if rest.clone().next().is_none() {
                        out[tid] = 0;
                        continue;
                    }
                    scratch.copy_for_probe(&group_state);
                    let mut ok = true;
                    for ch in rest {
                        if !self.step(&mut scratch, ch, false) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        out[tid] = 0;
                    }
                }
            }
        }

        let eos = if eos_override >= 0 {
            Some(eos_override as usize)
        } else {
            self.eos
        };
        if let Some(eos) = eos {
            if eos < v {
                out[eos] = if self.is_complete() { 0 } else { 1 };
            }
        }
    }

    /// Convenience wrapper returning allowed token ids (allocates).
    pub fn allowed_token_ids(&self, eos_override: i64) -> Vec<u32> {
        let mut mask = vec![0u8; self.pieces.len()];
        self.blocked_mask(eos_override, &mut mask);
        mask.iter()
            .enumerate()
            .filter_map(|(i, &b)| if b == 0 { Some(i as u32) } else { None })
            .collect()
    }

    // -- state helpers ------------------------------------------------------

    fn params(&self, tool: i32) -> &[Param] {
        if tool >= 0 && (tool as usize) < self.tools.len() {
            &self.tools[tool as usize].params
        } else {
            &[]
        }
    }

    fn param(&self, st: &GState) -> Option<&Param> {
        if st.tool < 0 {
            return None;
        }
        self.params(st.tool)
            .iter()
            .find(|p| p.name == st.param)
    }

    fn required_ok(&self, st: &GState) -> bool {
        self.params(st.tool)
            .iter()
            .filter(|p| p.required)
            .all(|p| st.used.contains(&p.name))
    }

    fn unused_params<'a>(&'a self, st: &'a GState) -> impl Iterator<Item = &'a Param> + 'a {
        self.params(st.tool)
            .iter()
            .filter(move |p| !st.used.contains(&p.name))
    }

    fn fn_index(&self, name: &str) -> Option<usize> {
        self.fn_literals
            .iter()
            .find(|(lit, _)| lit == name)
            .map(|(_, idx)| *idx)
    }

    fn fn_prefix_exists(&self, prefix: &str) -> bool {
        self.fn_literals.iter().any(|(lit, _)| lit.starts_with(prefix))
    }

    fn literal_set(&self, st: &GState) -> &[String] {
        match self.param(st) {
            Some(p) => &p.literals,
            None => &[],
        }
    }

    fn value_kind(&self, st: &GState) -> ValueKind {
        match self.param(st) {
            Some(p) => p.kind,
            None => ValueKind::Any,
        }
    }

    fn param_exists(&self, tool: i32, key: &str) -> bool {
        self.params(tool).iter().any(|p| p.name == key)
    }

    // -- character-level transition ----------------------------------------

    /// One character of the FSM. `track` keeps the full value buffer (real
    /// advance); probes skip it where it is never read.
    fn step(&self, st: &mut GState, ch: char, track: bool) -> bool {
        let phase = st.phase;

        // Structural whitespace runs are capped at one character. Inside
        // string/any values whitespace is content and left alone.
        if !matches!(phase, Phase::ValString | Phase::ValAny) {
            if is_ws(ch) {
                if st.ws_run >= 1 {
                    return false;
                }
                st.ws_run += 1;
            } else if st.ws_run != 0 {
                st.ws_run = 0;
            }
        }

        match st.phase {
            Phase::Start => {
                if is_ws(ch) {
                    return true;
                }
                if ch == '<' {
                    st.phase = Phase::StartLit;
                    st.buf.push('<');
                    return true;
                }
                false
            }
            Phase::StartLit => {
                st.buf.push(ch);
                let ok = if self.allow_none {
                    "<call>".starts_with(&st.buf) || "<none>".starts_with(&st.buf)
                } else {
                    "<call>".starts_with(&st.buf)
                };
                if !ok {
                    return false;
                }
                if st.buf == "<call>" {
                    *st = GState::after_call(0);
                } else if st.buf == "<none>" {
                    *st = GState::none_done();
                }
                true
            }
            Phase::NoneDone => is_ws(ch),
            Phase::AfterCall => {
                if is_ws(ch) {
                    return true;
                }
                // The Python reference steps a fresh EXPECT_FN state here.
                *st = GState::fn_state();
                self.step(st, ch, track)
            }
            Phase::Fn => {
                if ch == '(' {
                    if let Some(idx) = self.fn_index(&st.fn_name) {
                        *st = GState::key_or_close(idx);
                        return true;
                    }
                    return false;
                }
                st.fn_name.push(ch);
                self.fn_prefix_exists(&st.fn_name)
            }
            Phase::KeyOrClose => {
                if is_ws(ch) {
                    return true;
                }
                if ch == ')' {
                    if self.required_ok(st) {
                        let calls = st.calls;
                        *st = GState::close_lit(calls);
                        return true;
                    }
                    return false;
                }
                if self
                    .unused_params(st)
                    .any(|p| p.name.starts_with(ch))
                {
                    st.phase = Phase::Key;
                    st.key.clear();
                    st.key.push(ch);
                    return true;
                }
                false
            }
            Phase::Key => {
                if ch == '=' {
                    if !st.key.is_empty()
                        && !st.used.contains(&st.key)
                        && self.param_exists(st.tool, &st.key)
                    {
                        st.used.push(st.key.clone());
                        st.param = st.key.clone();
                        let tool = st.tool;
                        let used = std::mem::take(&mut st.used);
                        let param = st.param.clone();
                        let calls = st.calls;
                        let mut fresh = GState::new(Phase::AfterEq);
                        fresh.tool = tool;
                        fresh.used = used;
                        fresh.param = param;
                        fresh.calls = calls;
                        *st = fresh;
                        return true;
                    }
                    return false;
                }
                st.key.push(ch);
                let key = st.key.clone();
                self.unused_params(st).any(|p| p.name.starts_with(&key))
            }
            Phase::AfterEq => {
                let kind = self.value_kind(st);
                st.phase = match kind {
                    ValueKind::Any => Phase::ValAny,
                    ValueKind::Literal => Phase::ValLiteral,
                    ValueKind::Number => Phase::ValNumber,
                    ValueKind::String => Phase::ValString,
                };
                st.val.clear();
                st.num.clear();
                st.num.push(String::new());
                st.quote = '\0';
                st.esc = false;
                st.depth = 0;
                st.started = false;
                self.step(st, ch, track)
            }
            Phase::ValLiteral => {
                let mut cand = st.val.clone();
                cand.push(ch);
                if self.literal_set(st).iter().any(|l| l.starts_with(&cand)) {
                    st.val = cand;
                    return true;
                }
                let complete = self.literal_set(st).iter().any(|l| l == &st.val);
                if complete && is_ws(ch) {
                    st.phase = Phase::NextOrEnd;
                    st.val.clear();
                    return true;
                }
                if complete && (ch == ',' || ch == ')') {
                    st.phase = Phase::NextOrEnd;
                    st.val.clear();
                    return self.step(st, ch, track);
                }
                false
            }
            Phase::ValNumber => {
                if ch.is_numeric() {
                    let nxt = self.num_trie.transition_char(&st.num, ch);
                    if nxt.is_empty() {
                        return false;
                    }
                    st.num = nxt;
                    st.num.sort();
                    st.val.push(ch);
                    return true;
                }
                if ch == '.' || ch == ',' {
                    let nxt: Vec<String> = self
                        .num_trie
                        .transition_char(&st.num, ch)
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !nxt.is_empty() {
                        st.num = nxt;
                        st.num.sort();
                        st.val.push(ch);
                        return true;
                    }
                }
                if ch == '-' && st.val.is_empty() {
                    st.val.push('-');
                    return true;
                }
                let has_digits = !st.val.trim_matches('-').is_empty();
                if is_ws(ch) && has_digits && self.num_trie.accepts_end(&st.num) {
                    st.phase = Phase::NextOrEnd;
                    st.num.clear();
                    st.num.push(String::new());
                    st.val.clear();
                    return true;
                }
                if (ch == ',' || ch == ')') && has_digits && self.num_trie.accepts_end(&st.num) {
                    st.phase = Phase::NextOrEnd;
                    st.num.clear();
                    st.num.push(String::new());
                    st.val.clear();
                    return self.step(st, ch, track);
                }
                false
            }
            Phase::ValString => {
                if st.quote == '\0' {
                    if ch == '\'' || ch == '"' {
                        st.quote = ch;
                        st.val.clear();
                        if track {
                            st.val.push(ch);
                        }
                        return true;
                    }
                    return false;
                }
                if st.esc {
                    st.esc = false;
                    if track {
                        st.val.push(ch);
                    }
                    return true;
                }
                if ch == '\\' {
                    st.esc = true;
                    if track {
                        st.val.push(ch);
                    }
                    return true;
                }
                if ch == st.quote {
                    st.phase = Phase::ValAfter;
                    st.quote = '\0';
                    if track {
                        st.val.push(ch);
                    }
                    return true;
                }
                if track {
                    st.val.push(ch);
                }
                true
            }
            Phase::ValAfter => {
                if is_ws(ch) {
                    st.phase = Phase::NextOrEnd;
                    st.val.clear();
                    return true;
                }
                if ch == ',' || ch == ')' {
                    st.phase = Phase::NextOrEnd;
                    st.val.clear();
                    return self.step(st, ch, track);
                }
                false
            }
            Phase::ValAny => {
                if st.quote != '\0' {
                    if st.esc {
                        st.esc = false;
                    } else if ch == '\\' {
                        st.esc = true;
                    } else if ch == st.quote {
                        st.quote = '\0';
                    }
                    return true;
                }
                if ch == '\'' || ch == '"' {
                    st.quote = ch;
                    st.started = true;
                    return true;
                }
                if ch == '(' || ch == '[' || ch == '{' {
                    st.depth += 1;
                    st.started = true;
                    return true;
                }
                if ch == ')' || ch == ']' || ch == '}' {
                    if st.depth > 0 {
                        st.depth -= 1;
                        st.started = true;
                        return true;
                    }
                    if ch == ')' && st.started {
                        st.phase = Phase::NextOrEnd;
                        return self.step(st, ch, track);
                    }
                    return false;
                }
                if st.depth > 0 {
                    st.started = true;
                    return true;
                }
                if is_ws(ch) || ch == ',' {
                    if !st.started {
                        return false;
                    }
                    st.phase = Phase::NextOrEnd;
                    return self.step(st, ch, track);
                }
                st.started = true;
                true
            }
            Phase::NextOrEnd => {
                if is_ws(ch) {
                    return true;
                }
                if ch == ',' {
                    if self.unused_params(st).next().is_some() {
                        st.phase = Phase::KeyOrClose;
                        st.key.clear();
                        return true;
                    }
                    return false;
                }
                if ch == ')' {
                    if self.required_ok(st) {
                        let calls = st.calls;
                        *st = GState::close_lit(calls);
                        return true;
                    }
                    return false;
                }
                false
            }
            Phase::CloseLit => {
                if st.buf.is_empty() {
                    if is_ws(ch) {
                        return true;
                    }
                    if ch == '<' {
                        st.buf.push('<');
                        return true;
                    }
                    return false;
                }
                st.buf.push(ch);
                if !"</call>".starts_with(&st.buf) {
                    return false;
                }
                if st.buf == "</call>" {
                    let calls = st.calls;
                    *st = GState::after_block(calls + 1);
                }
                true
            }
            Phase::AfterBlock => {
                if is_ws(ch) {
                    return true;
                }
                if ch == '<' {
                    st.phase = Phase::NextCallLit;
                    st.buf.clear();
                    st.buf.push('<');
                    return true;
                }
                false
            }
            Phase::NextCallLit => {
                st.buf.push(ch);
                if !"<call>".starts_with(&st.buf) {
                    return false;
                }
                if st.buf == "<call>" {
                    let calls = st.calls;
                    *st = GState::after_call(calls);
                }
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIECES: &[&str] = &[
        "<pad>", "<bos>", "<eos>", " ", "<call>", "</call>", "<none>", "@0", "@1", "(",
        ")", "=", ",", "get_weather", "location", "units", "exact", "count", "'Paris'",
        "'c'", "'f'", "True", "False", "42", "9", "'x'", "other_tool",
    ];

    fn pieces() -> Vec<String> {
        PIECES.iter().map(|s| s.to_string()).collect()
    }

    fn grammar() -> CallGrammar {
        let tools = vec![
            Tool {
                name: "get_weather".to_string(),
                params: vec![
                    Param { name: "location".into(), kind: ValueKind::String, literals: vec![], required: true },
                    Param { name: "units".into(), kind: ValueKind::Literal, literals: vec!["'c'".into(), "'f'".into()], required: false },
                    Param { name: "exact".into(), kind: ValueKind::Literal, literals: vec!["True".into(), "False".into()], required: false },
                    Param { name: "count".into(), kind: ValueKind::Number, literals: vec![], required: false },
                ],
            },
            Tool { name: "other_tool".into(), params: vec![] },
        ];
        CallGrammar::new(
            pieces(),
            tools,
            true,
            true,
            "weather in Paris at 42 degrees",
            Some(2),
        )
    }

    fn take(g: &mut CallGrammar, text: &str) {
        let tid = PIECES.iter().position(|p| *p == text).expect(text);
        let allowed = g.allowed_token_ids(2);
        assert!(allowed.contains(&(tid as u32)), "{text:?} should be allowed");
        g.advance(tid);
    }

    #[test]
    fn close_is_blocked_until_required_and_used_keys_hide() {
        let mut g = grammar();
        for text in ["<call>", " ", "@0", "("] {
            take(&mut g, text);
        }
        assert!(!g.allowed_token_ids(2).contains(&10));
        for text in ["location", "=", "'Paris'"] {
            take(&mut g, text);
        }
        assert!(g.allowed_token_ids(2).contains(&10));
        take(&mut g, ",");
        let allowed = g.allowed_token_ids(2);
        assert!(!allowed.contains(&14));
        assert!(allowed.contains(&15));
        assert!(allowed.contains(&16));
    }

    #[test]
    fn enum_boolean_and_query_only_numbers() {
        let mut g = grammar();
        for text in ["<call>", " ", "@0", "(", "units", "="] {
            take(&mut g, text);
        }
        let allowed = g.allowed_token_ids(2);
        assert!(allowed.contains(&19));
        assert!(allowed.contains(&20));
        assert!(!allowed.contains(&25));
        assert!(!allowed.contains(&21));
        for text in ["'c'", ",", "exact", "="] {
            take(&mut g, text);
        }
        let allowed = g.allowed_token_ids(2);
        assert!(allowed.contains(&21));
        assert!(allowed.contains(&22));
        assert!(!allowed.contains(&23));
        for text in ["True", ",", "count", "="] {
            take(&mut g, text);
        }
        let allowed = g.allowed_token_ids(2);
        assert!(allowed.contains(&23));
        assert!(!allowed.contains(&24));
        assert!(!allowed.contains(&10));
        take(&mut g, "42");
        take(&mut g, ",");
        assert!(g.allowed_token_ids(2).contains(&14));
        assert!(!g.allowed_token_ids(2).contains(&10));
    }

    #[test]
    fn indices_and_exact_names_are_the_only_spellable_functions() {
        let mut g = grammar();
        take(&mut g, "<call>");
        take(&mut g, " ");
        let allowed = g.allowed_token_ids(2);
        let set: HashSet<&str> = allowed
            .iter()
            .map(|&i| PIECES[i as usize])
            .collect();
        assert_eq!(set, HashSet::from(["@0", "@1", "get_weather", "other_tool"]));
    }

    #[test]
    fn multi_char_pieces_cross_state_boundaries() {
        let pieces: Vec<String> = [
            "<pad>", "<bos>", "<eos>", " <call>", " @0(", "location", "=",
            "'Paris'", " )", " </call>", "<none>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let tools = vec![Tool {
            name: "fn".into(),
            params: vec![Param {
                name: "location".into(),
                kind: ValueKind::String,
                literals: vec![],
                required: true,
            }],
        }];
        let mut g = CallGrammar::new(pieces, tools, true, true, "Paris", Some(2));
        for text in [" <call>", " @0(", "location", "=", "'Paris'", " )", " </call>"] {
            let tid = [
                "<pad>", "<bos>", "<eos>", " <call>", " @0(", "location", "=",
                "'Paris'", " )", " </call>", "<none>",
            ]
            .iter()
            .position(|p| *p == text)
            .unwrap();
            assert!(g.allowed_token_ids(2).contains(&(tid as u32)), "{text}");
            g.advance(tid);
        }
        assert!(g.is_complete());
        assert!(g.allowed_token_ids(2).contains(&2));
    }

    #[test]
    fn empty_pieces_stay_blocked_and_eos_follows_completion() {
        let mut pieces = pieces();
        pieces.push(String::new());
        let n = pieces.len() - 1;
        let tools = vec![Tool { name: "fn".into(), params: vec![] }];
        let mut g = CallGrammar::new(pieces, tools, true, true, "", Some(2));
        assert!(!g.allowed_token_ids(2).contains(&(n as u32)));
        assert!(!g.allowed_token_ids(2).contains(&2));
        for text in ["<call>", "@0", "(", ")", "</call>"] {
            let tid = PIECES.iter().position(|p| *p == text).unwrap();
            g.advance(tid);
        }
        assert!(g.is_complete());
        assert!(g.allowed_token_ids(2).contains(&2));
    }

    #[test]
    fn numeric_scan_matches_python_regex_shape() {
        assert_eq!(scan_numbers("x 12, 3.14 and 7,8"), vec!["12", "3.14", "7,8"]);
        assert_eq!(scan_numbers("no digits"), Vec::<String>::new());
        assert_eq!(scan_numbers("1."), vec!["1"]);
    }
}
