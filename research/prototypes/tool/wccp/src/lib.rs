//! WCCP: witness-carrying call plans.
//!
//! A turn plan is a multiset of calls plus a dependency partial order and a
//! provenance witness for every argument.  `certify` is a deterministic
//! checker: it either returns a certificate (parallel batches, exact multiset)
//! or the list of defects, before any call is executed.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub type CallId = usize;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Value {
    Str(String),
    Num(i64),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Argument copied from a span of the user utterance.
    User { start: usize, end: usize },
    /// Argument produced by an earlier call in this plan (or a prior turn).
    Observation { call: CallId, field: String },
    /// Argument fixed by the task or the registry.
    Constant,
    /// Optional parameter left at its schema default.
    Default,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundArg {
    pub value: Value,
    pub source: Source,
}

#[derive(Clone, Debug)]
pub struct PlannedCall {
    pub tool: String,
    pub args: BTreeMap<String, BoundArg>,
    pub confirmed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub calls: Vec<PlannedCall>,
    pub deps: Vec<(CallId, CallId)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ty {
    Str,
    Num,
    Bool,
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub ty: Ty,
    pub required: bool,
}

#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub params: Vec<ParamSpec>,
    /// Output fields this tool can produce, consumed by later arguments.
    pub outputs: Vec<String>,
    /// Destructive tools need an explicit confirmation in the plan.
    pub destructive: bool,
}

#[derive(Clone, Debug)]
pub struct Requirement {
    pub tool: String,
    pub count: usize,
}

fn fnv(prev: u64, bytes: &[u8]) -> u64 {
    let mut h = prev;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub const FNV_OFFSET: u64 = 0xcbf29ce484222325;

#[derive(Clone, Debug)]
pub struct LedgerEntry {
    pub call: CallId,
    pub tool: String,
    pub fields: BTreeMap<String, Value>,
    pub prev_hash: u64,
    pub hash: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Ledger {
    pub entries: Vec<LedgerEntry>,
}

impl Ledger {
    pub fn append(&mut self, call: CallId, tool: &str, fields: BTreeMap<String, Value>) {
        let prev_hash = self.entries.last().map(|e| e.hash).unwrap_or(FNV_OFFSET);
        let mut h = fnv(prev_hash, call.to_string().as_bytes());
        h = fnv(h, tool.as_bytes());
        for (k, v) in &fields {
            h = fnv(h, k.as_bytes());
            h = fnv(h, format!("{v:?}").as_bytes());
        }
        self.entries.push(LedgerEntry {
            call,
            tool: tool.to_string(),
            fields,
            prev_hash,
            hash: h,
        });
    }

    /// True when every entry's prev_hash matches its predecessor and the
    /// stored hash matches a recomputation.
    pub fn chain_valid(&self) -> bool {
        let mut prev = FNV_OFFSET;
        for e in &self.entries {
            if e.prev_hash != prev {
                return false;
            }
            let mut h = fnv(prev, e.call.to_string().as_bytes());
            h = fnv(h, e.tool.as_bytes());
            for (k, v) in &e.fields {
                h = fnv(h, k.as_bytes());
                h = fnv(h, format!("{v:?}").as_bytes());
            }
            if h != e.hash {
                return false;
            }
            prev = h;
        }
        true
    }

    fn field(&self, call: CallId, field: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|e| e.call == call)
            .and_then(|e| e.fields.get(field))
    }
}

#[derive(Clone, Debug)]
pub struct Task {
    pub utterance: String,
    pub tools: Vec<ToolSpec>,
    pub required: Vec<Requirement>,
    pub ledger: Ledger,
}

impl Task {
    pub fn tool(&self, name: &str) -> Option<&ToolSpec> {
        self.tools.iter().find(|t| t.name == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertError {
    UnknownTool(String),
    WrongCount { tool: String, expected: usize, actual: usize },
    ExtraCall { tool: String },
    DepOutOfRange(usize),
    DepSelfLoop(usize),
    DepCycle,
    MissingDep { from: CallId, to: CallId },
    UnresolvedObservation { call: CallId, field: String },
    ForwardObservation { at: CallId, source: CallId },
    UserSpanOutOfRange { start: usize, end: usize },
    WitnessValueMismatch { call: CallId, arg: String },
    MissingArg { call: CallId, arg: String },
    UnknownArg { call: CallId, arg: String },
    TypeMismatch { call: CallId, arg: String },
    UnconfirmedDestructive { call: CallId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    pub counts: BTreeMap<String, usize>,
    /// Dependency levels: every call in batch b depends only on batches < b.
    pub batches: Vec<Vec<CallId>>,
}

/// Kahn levelisation. Returns None on a cycle.
pub fn batches(n: usize, deps: &[(CallId, CallId)]) -> Option<Vec<Vec<CallId>>> {
    let mut indeg = vec![0usize; n];
    let mut succ: Vec<Vec<CallId>> = vec![Vec::new(); n];
    let mut seen = BTreeSet::new();
    for &(a, b) in deps {
        if a >= n || b >= n || a == b || !seen.insert((a, b)) {
            continue;
        }
        succ[a].push(b);
        indeg[b] += 1;
    }
    let mut level = vec![0usize; n];
    let mut q: VecDeque<CallId> = (0..n).filter(|i| indeg[*i] == 0).collect();
    let mut done = 0;
    while let Some(u) = q.pop_front() {
        done += 1;
        for &v in &succ[u] {
            level[v] = level[v].max(level[u] + 1);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if done != n {
        return None;
    }
    let depth = level.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let mut out = vec![Vec::new(); depth];
    for (i, l) in level.into_iter().enumerate() {
        out[l].push(i);
    }
    Some(out)
}

fn reachable(deps: &[(CallId, CallId)], from: CallId, to: CallId) -> bool {
    if from == to {
        return true;
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![from];
    while let Some(u) = stack.pop() {
        for &(a, b) in deps {
            if a == u && seen.insert(b) {
                if b == to {
                    return true;
                }
                stack.push(b);
            }
        }
    }
    false
}

fn type_ok(ty: &Ty, v: &Value) -> bool {
    matches!(
        (ty, v),
        (Ty::Str, Value::Str(_)) | (Ty::Num, Value::Num(_)) | (Ty::Bool, Value::Bool(_))
    )
}

/// Deterministic certifier. Accepts exactly when the plan is a well-formed,
/// fully witnessed, dependency-ordered instance of the required multiset.
pub fn certify(task: &Task, plan: &Plan) -> Result<Certificate, Vec<CertError>> {
    let mut errs = Vec::new();
    let n = plan.calls.len();

    // 1. Exact multiset of tools.
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &plan.calls {
        *counts.entry(c.tool.clone()).or_default() += 1;
    }
    for r in &task.required {
        let actual = counts.get(&r.tool).copied().unwrap_or(0);
        if actual != r.count {
            errs.push(CertError::WrongCount {
                tool: r.tool.clone(),
                expected: r.count,
                actual,
            });
        }
    }
    for (tool, _) in &counts {
        if !task.required.iter().any(|r| &r.tool == tool) {
            errs.push(CertError::ExtraCall { tool: tool.clone() });
        }
    }

    // 2. Dependency indices, acyclicity, batch schedule.
    for &(a, b) in &plan.deps {
        if a >= n || b >= n {
            errs.push(CertError::DepOutOfRange(a.max(b)));
        } else if a == b {
            errs.push(CertError::DepSelfLoop(a));
        }
    }
    let batch_schedule = batches(n, &plan.deps);
    if batch_schedule.is_none() {
        errs.push(CertError::DepCycle);
    }

    // 3. Per-call schema, provenance witnesses and ordering.
    for (i, c) in plan.calls.iter().enumerate() {
        let Some(spec) = task.tool(&c.tool) else {
            errs.push(CertError::UnknownTool(c.tool.clone()));
            continue;
        };
        if spec.destructive && !c.confirmed {
            errs.push(CertError::UnconfirmedDestructive { call: i });
        }
        for p in &spec.params {
            if p.required && !c.args.contains_key(&p.name) {
                errs.push(CertError::MissingArg { call: i, arg: p.name.clone() });
            }
        }
        for (name, bound) in &c.args {
            let Some(p) = spec.params.iter().find(|p| &p.name == name) else {
                errs.push(CertError::UnknownArg { call: i, arg: name.clone() });
                continue;
            };
            if !type_ok(&p.ty, &bound.value) {
                errs.push(CertError::TypeMismatch { call: i, arg: name.clone() });
            }
            match &bound.source {
                Source::User { start, end } => {
                    if start > end || *end > task.utterance.len() {
                        errs.push(CertError::UserSpanOutOfRange { start: *start, end: *end });
                    } else {
                        match (&bound.value, task.utterance.get(*start..*end)) {
                            (Value::Str(v), Some(cited)) if v == cited => {}
                            _ => errs.push(CertError::WitnessValueMismatch {
                                call: i,
                                arg: name.clone(),
                            }),
                        }
                    }
                }
                Source::Observation { call, field } => {
                    if *call >= i {
                        errs.push(CertError::ForwardObservation { at: i, source: *call });
                    } else if !reachable(&plan.deps, *call, i) {
                        errs.push(CertError::MissingDep { from: *call, to: i });
                    }
                    let produced = plan.calls.get(*call).map(|pc| {
                        task.tool(&pc.tool)
                            .map(|t| t.outputs.iter().any(|f| f == field))
                            .unwrap_or(false)
                    });
                    let in_ledger = task.ledger.field(*call, field).is_some();
                    if produced != Some(true) && !in_ledger {
                        errs.push(CertError::UnresolvedObservation {
                            call: *call,
                            field: field.clone(),
                        });
                    }
                }
                Source::Constant => {}
                Source::Default => {
                    if p.required {
                        errs.push(CertError::MissingArg { call: i, arg: name.clone() });
                    }
                }
            }
        }
    }

    if errs.is_empty() {
        Ok(Certificate { counts, batches: batch_schedule.unwrap_or_default() })
    } else {
        Err(errs)
    }
}

// ---------------------------------------------------------------------------
// Deterministic benchmark: certify-then-execute vs execute-then-retry.
// ---------------------------------------------------------------------------

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn s(x: &str) -> Value {
    Value::Str(x.to_string())
}

pub fn registry() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "search".into(),
            params: vec![ParamSpec { name: "query".into(), ty: Ty::Str, required: true }],
            outputs: vec!["id".into(), "title".into()],
            destructive: false,
        },
        ToolSpec {
            name: "update".into(),
            params: vec![
                ParamSpec { name: "id".into(), ty: Ty::Str, required: true },
                ParamSpec { name: "field".into(), ty: Ty::Str, required: true },
            ],
            outputs: vec!["ok".into()],
            destructive: false,
        },
        ToolSpec {
            name: "send".into(),
            params: vec![
                ParamSpec { name: "to".into(), ty: Ty::Str, required: true },
                ParamSpec { name: "body".into(), ty: Ty::Str, required: true },
            ],
            outputs: vec!["message_id".into()],
            destructive: true,
        },
        ToolSpec {
            name: "lookup".into(),
            params: vec![ParamSpec { name: "key".into(), ty: Ty::Str, required: true }],
            outputs: vec!["value".into()],
            destructive: false,
        },
    ]
}

fn call(tool: &str, args: &[(&str, Value, Source)], confirmed: bool) -> PlannedCall {
    let mut m = BTreeMap::new();
    for (k, v, src) in args {
        m.insert(k.to_string(), BoundArg { value: v.clone(), source: src.clone() });
    }
    PlannedCall { tool: tool.into(), args: m, confirmed }
}

/// A task plus its gold plan.
pub struct GoldTask {
    pub task: Task,
    pub gold: Plan,
}

pub fn generate(seed: u64) -> GoldTask {
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1);
    let utterance = "update the record found for alpha and send the summary to bob".to_string();
    let sp = |needle: &str| {
        let i = utterance.find(needle).expect("entity in utterance");
        Source::User { start: i, end: i + needle.len() }
    };
    let kind = rng.below(3);
    match kind {
        0 => {
            // Parallel: same tool three times, distinct entities.
            let k = 2 + rng.below(3) as usize;
            let words = ["alpha", "record", "summary", "bob"];
            let calls: Vec<PlannedCall> = (0..k)
                .map(|i| {
                    let w = words[i % words.len()];
                    call("lookup", &[("key", s(w), sp(w))], false)
                })
                .collect();
            let plan = Plan { calls, deps: vec![] };
            GoldTask {
                task: Task {
                    utterance,
                    tools: registry(),
                    required: vec![Requirement { tool: "lookup".into(), count: k }],
                    ledger: Ledger::default(),
                },
                gold: plan,
            }
        }
        1 => {
            // Chain: search produces id, update consumes it.
            let plan = Plan {
                calls: vec![
                    call("search", &[("query", s("alpha"), sp("alpha"))], false),
                    call(
                        "update",
                        &[
                            ("id", s("id-7"), Source::Observation { call: 0, field: "id".into() }),
                            ("field", s("status"), Source::Constant),
                        ],
                        false,
                    ),
                ],
                deps: vec![(0, 1)],
            };
            GoldTask {
                task: Task {
                    utterance,
                    tools: registry(),
                    required: vec![
                        Requirement { tool: "search".into(), count: 1 },
                        Requirement { tool: "update".into(), count: 1 },
                    ],
                    ledger: Ledger::default(),
                },
                gold: plan,
            }
        }
        _ => {
            // Destructive call plus two independent lookups.
            let plan = Plan {
                calls: vec![
                    call("lookup", &[("key", s("alpha"), sp("alpha"))], false),
                    call("lookup", &[("key", s("record"), sp("record"))], false),
                    call(
                        "send",
                        &[("to", s("bob"), sp("bob")), ("body", s("summary"), Source::Constant)],
                        true,
                    ),
                ],
                deps: vec![],
            };
            GoldTask {
                task: Task {
                    utterance,
                    tools: registry(),
                    required: vec![
                        Requirement { tool: "lookup".into(), count: 2 },
                        Requirement { tool: "send".into(), count: 1 },
                    ],
                    ledger: Ledger::default(),
                },
                gold: plan,
            }
        }
    }
}

/// Mutate a gold plan the way an imperfect model would.
pub fn noisy(gold: &Plan, rng: &mut Rng) -> Plan {
    let mut p = gold.clone();
    match rng.below(6) {
        0 if !p.calls.is_empty() => {
            p.calls.pop();
        }
        1 if !p.calls.is_empty() => {
            let c = p.calls[rng.below(p.calls.len() as u64) as usize].clone();
            p.calls.push(c);
        }
        2 if !p.calls.is_empty() => {
            let i = rng.below(p.calls.len() as u64) as usize;
            if let Some((_, a)) = p.calls[i].args.iter_mut().next() {
                a.value = s("wrong");
            }
        }
        3 => p.deps.clear(),
        4 => {
            if let Some(c) = p.calls.iter_mut().find(|c| c.tool == "send") {
                c.confirmed = false;
            }
        }
        _ => {
            if let Some((_, a)) = p.calls.iter_mut().flat_map(|c| c.args.iter_mut()).next() {
                a.source = Source::User { start: 0, end: 999 };
            }
        }
    }
    p
}

#[derive(Clone, Debug, Default)]
pub struct ExecOutcome {
    pub calls_run: usize,
    pub invalid_calls: usize,
    pub destructive_unconfirmed: usize,
    pub success: bool,
    /// Committed state produced by this plan (suffix after the initial ledger).
    pub final_fields: Vec<(String, BTreeMap<String, Value>)>,
}

fn effective_value(ledger: &Ledger, b: &BoundArg) -> Option<Value> {
    match &b.source {
        Source::Observation { call, field } => ledger.field(*call, field).cloned(),
        _ => Some(b.value.clone()),
    }
}

fn produced_fields(tool: &ToolSpec, args: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    let get = |k: &str| match args.get(k) {
        Some(Value::Str(s)) => s.clone(),
        Some(v) => format!("{v:?}"),
        None => String::new(),
    };
    let mut out = BTreeMap::new();
    for f in &tool.outputs {
        let v = match (tool.name.as_str(), f.as_str()) {
            ("search", "id") => format!("{}-id", get("query")),
            ("search", "title") => get("query"),
            ("update", "ok") => format!("{}:{}", get("id"), get("field")),
            ("send", "message_id") => format!("{}-msg", get("to")),
            ("lookup", "value") => format!("{}-v", get("key")),
            _ => f.clone(),
        };
        out.insert(f.clone(), Value::Str(v));
    }
    out
}

/// The witness checks that need no dependency analysis: every user-span
/// argument is literally the cited substring, every observation field exists,
/// and destructive calls are confirmed.
pub fn witness_ok(task: &Task, plan: &Plan) -> bool {
    for (i, c) in plan.calls.iter().enumerate() {
        let Some(spec) = task.tool(&c.tool) else { return false };
        if spec.destructive && !c.confirmed {
            return false;
        }
        for (name, b) in &c.args {
            let Some(p) = spec.params.iter().find(|p| &p.name == name) else { return false };
            if !type_ok(&p.ty, &b.value) {
                return false;
            }
            match &b.source {
                Source::User { start, end } => {
                    let cited = task.utterance.get(*start..*end);
                    let want = match &b.value {
                        Value::Str(s) => s.as_str(),
                        _ => return false,
                    };
                    if cited != Some(want) {
                        return false;
                    }
                }
                Source::Observation { call, field } => {
                    if *call < i {
                        match task.tool(&plan.calls[*call].tool) {
                            Some(t) if t.outputs.iter().any(|f| f == field) => {}
                            _ => return false,
                        }
                    } else if task.ledger.field(*call, field).is_none() {
                        return false;
                    }
                }
                Source::Constant => {}
                Source::Default => {
                    if p.required {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Execute a plan with real parallel semantics: calls in one dependency batch
/// cannot see each other's outputs. Defects are counted, not prevented.
pub fn execute(task: &Task, plan: &Plan) -> ExecOutcome {
    let mut out = ExecOutcome::default();
    let mut ledger = task.ledger.clone();
    let start = ledger.entries.len();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let schedule = batches(plan.calls.len(), &plan.deps)
        .unwrap_or_else(|| (0..plan.calls.len()).map(|i| vec![i]).collect());
    for batch in schedule {
        let mut pending: Vec<(CallId, String, BTreeMap<String, Value>)> = Vec::new();
        for i in batch {
            let c = &plan.calls[i];
            out.calls_run += 1;
            *seen.entry(c.tool.clone()).or_default() += 1;
            let Some(spec) = task.tool(&c.tool) else {
                out.invalid_calls += 1;
                continue;
            };
            let mut ok = true;
            if spec.destructive && !c.confirmed {
                out.destructive_unconfirmed += 1;
                ok = false;
            }
            for p in &spec.params {
                if p.required && !c.args.contains_key(&p.name) {
                    ok = false;
                }
            }
            let mut eff = BTreeMap::new();
            for (name, b) in &c.args {
                match spec.params.iter().find(|p| &p.name == name) {
                    Some(p) if type_ok(&p.ty, &b.value) => {}
                    _ => {
                        ok = false;
                        continue;
                    }
                }
                match effective_value(&ledger, b) {
                    Some(v) => {
                        eff.insert(name.clone(), v);
                    }
                    None => ok = false,
                }
            }
            if ok {
                pending.push((i, c.tool.clone(), produced_fields(spec, &eff)));
            } else {
                out.invalid_calls += 1;
            }
        }
        for (i, tool, fields) in pending {
            ledger.append(i, &tool, fields);
        }
    }
    out.success = out.invalid_calls == 0
        && task.required.iter().all(|r| seen.get(&r.tool).copied().unwrap_or(0) == r.count);
    out.final_fields = ledger.entries[start..]
        .iter()
        .map(|e| (e.tool.clone(), e.fields.clone()))
        .collect();
    out
}

#[derive(Clone, Debug, Default)]
pub struct ArmStats {
    pub tasks: usize,
    pub successes: usize,
    pub calls_run: usize,
    pub invalid_calls: usize,
    pub destructive_unconfirmed: usize,
    pub attempts: usize,
    pub rejections: usize,
    pub budget_spent: usize,
}

/// Compare commit policies on the same candidate stream. An invalid execution
/// costs two budget units (the failed call plus recovery); a pre-execution
/// rejection costs one.
pub fn run_benchmark(tasks: usize, budget: usize, seed: u64) -> (ArmStats, ArmStats) {
    let mut base = ArmStats::default();
    let mut wccp = ArmStats::default();
    for t in 0..tasks {
        let g = generate(seed.wrapping_add(t as u64));
        let gold = execute(&g.task, &g.gold);
        let mut rng = Rng(seed ^ (t as u64).wrapping_mul(0x2545f4914f6cdd1d) | 1);
        let pool: Vec<Plan> = (0..12).map(|_| noisy(&g.gold, &mut rng)).collect();
        base.tasks += 1;
        wccp.tasks += 1;
        let mut base_left = budget;
        let mut wccp_left = budget;
        let mut base_done = false;
        let mut wccp_done = false;
        for cand in &pool {
            if !base_done && base_left > 0 {
                base_left -= 1;
                base.attempts += 1;
                base.budget_spent += 1;
                let o = execute(&g.task, cand);
                base.calls_run += o.calls_run;
                base.invalid_calls += o.invalid_calls;
                base.destructive_unconfirmed += o.destructive_unconfirmed;
                if o.success && o.final_fields == gold.final_fields && witness_ok(&g.task, cand) {
                    base.successes += 1;
                    base_done = true;
                } else if o.invalid_calls > 0 && base_left > 0 {
                    base_left -= 1;
                    base.budget_spent += 1;
                }
            }
            if !wccp_done && wccp_left > 0 {
                wccp_left -= 1;
                wccp.attempts += 1;
                wccp.budget_spent += 1;
                match certify(&g.task, cand) {
                    Ok(_) => {
                        let o = execute(&g.task, cand);
                        wccp.calls_run += o.calls_run;
                        if o.success && o.final_fields == gold.final_fields {
                            wccp.successes += 1;
                            wccp_done = true;
                        }
                    }
                    Err(_) => wccp.rejections += 1,
                }
            }
        }
    }
    (base, wccp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain_task() -> GoldTask {
        generate(1)
    }

    #[test]
    fn gold_plan_certifies() {
        for seed in 0..30 {
            let g = generate(seed);
            assert!(certify(&g.task, &g.gold).is_ok(), "seed {seed} gold rejected: {:?}", certify(&g.task, &g.gold));
        }
    }

    #[test]
    fn count_mismatch_is_rejected() {
        let g = generate(0);
        let mut p = g.gold.clone();
        p.calls.pop();
        let errs = certify(&g.task, &p).unwrap_err();
        assert!(errs.iter().any(|e| matches!(e, CertError::WrongCount { .. })));
    }

    #[test]
    fn missing_dependency_is_rejected() {
        let mut g = generate(1);
        if g.gold.deps.is_empty() {
            return;
        }
        g.gold.deps.clear();
        let errs = certify(&g.task, &g.gold).unwrap_err();
        assert!(errs.iter().any(|e| matches!(e, CertError::MissingDep { .. })));
    }

    #[test]
    fn cycle_is_rejected() {
        let g = generate(0);
        let mut p = g.gold.clone();
        if p.calls.len() >= 2 {
            p.deps = vec![(0, 1), (1, 0)];
            let errs = certify(&g.task, &p).unwrap_err();
            assert!(errs.iter().any(|e| matches!(e, CertError::DepCycle)));
        }
    }

    #[test]
    fn unconfirmed_destructive_is_rejected() {
        let mut found = false;
        for seed in 0..40 {
            let g = generate(seed);
            if g.gold.calls.iter().any(|c| c.tool == "send") {
                let mut p = g.gold.clone();
                for c in &mut p.calls {
                    if c.tool == "send" {
                        c.confirmed = false;
                    }
                }
                let errs = certify(&g.task, &p).unwrap_err();
                assert!(errs.iter().any(|e| matches!(e, CertError::UnconfirmedDestructive { .. })));
                found = true;
                break;
            }
        }
        assert!(found, "no destructive task generated");
    }

    #[test]
    fn bad_user_span_is_rejected() {
        let g = generate(0);
        let mut p = g.gold.clone();
        if let Some((_, a)) = p.calls.iter_mut().flat_map(|c| c.args.iter_mut()).next() {
            a.source = Source::User { start: 5, end: 4 };
        }
        let errs = certify(&g.task, &p).unwrap_err();
        assert!(errs.iter().any(|e| matches!(e, CertError::UserSpanOutOfRange { .. })));
    }

    #[test]
    fn batches_respect_dependencies() {
        let b = batches(3, &[(0, 2), (1, 2)]).unwrap();
        assert_eq!(b, vec![vec![0, 1], vec![2]]);
        assert_eq!(batches(3, &[(0, 1), (1, 0)]), None);
        let par = batches(3, &[]).unwrap();
        assert_eq!(par.len(), 1);
        assert_eq!(par[0].len(), 3);
    }

    #[test]
    fn ledger_chain_detects_tampering() {
        let mut l = Ledger::default();
        let mut f = BTreeMap::new();
        f.insert("id".to_string(), s("a"));
        l.append(0, "search", f.clone());
        f.insert("id".to_string(), s("b"));
        l.append(1, "search", f);
        assert!(l.chain_valid());
        l.entries[0].fields.insert("id".into(), s("tampered"));
        assert!(!l.chain_valid());
    }

    #[test]
    fn wccp_prevents_invalid_side_effects() {
        let (base, wccp) = run_benchmark(200, 6, 42);
        assert_eq!(wccp.invalid_calls, 0, "certified commit ran an invalid call");
        assert!(base.invalid_calls > 0, "baseline should execute invalid plans");
        assert!(wccp.successes >= base.successes, "wccp {} base {}", wccp.successes, base.successes);
    }

    #[test]
    fn witness_value_must_match_span() {
        let g = generate(0);
        let mut p = g.gold.clone();
        if let Some((_, a)) = p.calls.iter_mut().flat_map(|c| c.args.iter_mut()).next() {
            a.value = s("not-the-span");
        }
        let errs = certify(&g.task, &p).unwrap_err();
        assert!(errs.iter().any(|e| matches!(e, CertError::WitnessValueMismatch { .. })));
    }
}
