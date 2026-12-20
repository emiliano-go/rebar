//! SSR: speculative state replay with transactional batch commit.
//!
//! A multi-turn tool session is a world state plus a hash-free value ledger.
//! A turn is a batch of calls; calls may consume ids produced earlier in the
//! same batch. The baseline executes each call eagerly and keeps the effects of
//! the ones that succeeded. SSR simulates the whole batch on a copy and commits
//! the simulated world only when every call succeeds; otherwise it rolls back
//! and re-plans with the failure as evidence.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct World {
    pub next_id: u64,
    pub records: BTreeMap<u64, String>,
    pub balances: BTreeMap<String, i64>,
}

impl World {
    pub fn seed() -> World {
        World {
            next_id: 10,
            records: BTreeMap::from([(1, "alpha".into()), (2, "beta".into())]),
            balances: BTreeMap::from([("acct-a".into(), 100), ("acct-b".into(), 50)]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdArg {
    Lit(u64),
    /// Id produced by an earlier call of this batch.
    Prev(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Create { name: String },
    Rename { id: IdArg, to: String },
    Delete { id: IdArg },
    Transfer { from: String, to: String, amount: i64 },
    Get { id: IdArg },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Obs {
    Id(u64),
    Name(String),
    Ok,
    Balance(i64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Err {
    MissingId(u64),
    UnknownAccount(String),
    Insufficient(String),
    Negative,
    Unresolved(usize),
}

pub type Outcome = Result<Obs, Err>;

fn resolve(id: &IdArg, produced: &[Option<Obs>]) -> Result<u64, Err> {
    match id {
        IdArg::Lit(n) => Ok(*n),
        IdArg::Prev(j) => match produced.get(*j) {
            Some(Some(Obs::Id(n))) => Ok(*n),
            _ => Err(Err::Unresolved(*j)),
        },
    }
}

impl World {
    fn step_resolved(&mut self, op: &Op, produced: &[Option<Obs>]) -> Outcome {
        match op {
            Op::Create { name } => {
                let id = self.next_id;
                self.next_id += 1;
                self.records.insert(id, name.clone());
                Ok(Obs::Id(id))
            }
            Op::Rename { id, to } => {
                let id = resolve(id, produced)?;
                match self.records.get_mut(&id) {
                    Some(r) => {
                        *r = to.clone();
                        Ok(Obs::Ok)
                    }
                    None => Err(Err::MissingId(id)),
                }
            }
            Op::Delete { id } => {
                let id = resolve(id, produced)?;
                if self.records.remove(&id).is_some() {
                    Ok(Obs::Ok)
                } else {
                    Err(Err::MissingId(id))
                }
            }
            Op::Transfer { from, to, amount } => {
                if *amount < 0 {
                    return Err(Err::Negative);
                }
                let f = *self.balances.get(from).ok_or(Err::UnknownAccount(from.clone()))?;
                if !self.balances.contains_key(to) {
                    return Err(Err::UnknownAccount(to.clone()));
                }
                if f < *amount {
                    return Err(Err::Insufficient(from.clone()));
                }
                *self.balances.get_mut(from).unwrap() -= amount;
                *self.balances.get_mut(to).unwrap() += amount;
                Ok(Obs::Balance(f - amount))
            }
            Op::Get { id } => {
                let id = resolve(id, produced)?;
                match self.records.get(&id) {
                    Some(n) => Ok(Obs::Name(n.clone())),
                    None => Err(Err::MissingId(id)),
                }
            }
        }
    }

    /// Execute one call, mutating the world only if it succeeds.
    pub fn step(&mut self, op: &Op, produced: &[Option<Obs>]) -> Outcome {
        let out = self.step_resolved(op, produced);
        if out.is_err() {
            // A call is atomic: a failed call leaves no partial effect. The
            // implementation above mutates only after all checks pass.
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sim {
    pub observations: Vec<Option<Obs>>,
    pub failure: Option<(usize, Err)>,
    pub final_world: World,
    pub all_ok: bool,
}

/// Replay a whole batch on a copy. The original world is never touched.
pub fn simulate(world: &World, plan: &[Op]) -> Sim {
    let mut w = world.clone();
    let mut obs: Vec<Option<Obs>> = Vec::with_capacity(plan.len());
    let mut failure = None;
    for (i, op) in plan.iter().enumerate() {
        let r = w.step(op, &obs);
        match r {
            Ok(o) => obs.push(Some(o)),
            Err(e) => {
                failure = Some((i, e));
                obs.push(None);
                break;
            }
        }
    }
    let all_ok = failure.is_none();
    Sim { observations: obs, failure, final_world: w, all_ok }
}

#[derive(Clone, Debug, Default)]
pub struct BatchStats {
    pub calls_run: usize,
    pub failed_calls: usize,
    pub orphan_records: usize,
    pub balance_drift: i64,
}

/// Eager baseline: run calls in order, keep every successful effect.
pub fn execute_eager(world: &mut World, plan: &[Op]) -> BatchStats {
    let mut st = BatchStats::default();
    let mut obs: Vec<Option<Obs>> = Vec::new();
    for op in plan {
        st.calls_run += 1;
        match world.step(op, &obs) {
            Ok(o) => obs.push(Some(o)),
            Err(_) => {
                st.failed_calls += 1;
                obs.push(None);
            }
        }
    }
    st
}

/// Transactional arm: commit the whole simulated batch or nothing.
pub fn execute_transactional(world: &mut World, plan: &[Op]) -> (Boundaries, BatchStats) {
    let sim = simulate(world, plan);
    let mut st = BatchStats { calls_run: plan.len(), ..Default::default() };
    if let Some((i, _)) = &sim.failure {
        st.failed_calls = 1;
        (
            Boundaries::RolledBack { at: *i, discarded_effects: sim.final_world != *world },
            st,
        )
    } else {
        let before = world.clone();
        *world = sim.final_world.clone();
        (
            Boundaries::Committed { changed: before != *world },
            st,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Boundaries {
    Committed { changed: bool },
    /// `discarded_effects` records whether the speculative copy had diverged
    /// from the committed world; a rollback always leaves the world as it was.
    RolledBack { at: usize, discarded_effects: bool },
}

/// Deterministic candidate pool for a task.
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

pub fn gold_plan() -> Vec<Op> {
    vec![
        Op::Create { name: "gamma".into() },
        Op::Rename { id: IdArg::Prev(0), to: "gamma2".into() },
        Op::Transfer { from: "acct-a".into(), to: "acct-b".into(), amount: 30 },
        Op::Get { id: IdArg::Prev(0) },
    ]
}

pub fn goal_world() -> World {
    let mut w = World::seed();
    let mut obs = Vec::new();
    for op in gold_plan() {
        obs.push(Some(w.step(&op, &obs).unwrap()));
    }
    w
}

pub fn noisy_pool(seed: u64, n: usize) -> Vec<Vec<Op>> {
    let gold = gold_plan();
    let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut p = gold.clone();
        match rng.below(6) {
            0 => {
                p.remove(rng.below(p.len() as u64) as usize);
            }
            1 => {
                let i = rng.below(p.len() as u64) as usize;
                let j = rng.below(p.len() as u64) as usize;
                p.swap(i, j);
            }
            2 => {
                for op in &mut p {
                    if let Op::Rename { id, .. } = op {
                        *id = IdArg::Lit(99);
                    }
                }
            }
            3 => {
                for op in &mut p {
                    if let Op::Transfer { amount, .. } = op {
                        *amount = 300;
                    }
                }
            }
            4 => {
                let c = p[rng.below(p.len() as u64) as usize].clone();
                p.push(c);
            }
            _ => {
                p.insert(0, Op::Create { name: "junk".into() });
            }
        }
        out.push(p);
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct Arm {
    pub tasks: usize,
    pub successes: usize,
    pub calls: usize,
    pub failed_calls: usize,
    pub orphan_records: usize,
    pub balance_drift: i64,
    pub rollbacks: usize,
    pub plans: usize,
    pub dirty_end_states: usize,
    /// Batches that failed and still changed the world (uncommitted effects).
    pub leaky_failures: usize,
}

fn drift(w: &World, goal: &World) -> (usize, i64) {
    let mut orphan = 0;
    for id in w.records.keys() {
        if !goal.records.contains_key(id) {
            orphan += 1;
        }
    }
    let mut bal = 0;
    for k in w.balances.keys().chain(goal.balances.keys()) {
        let a = w.balances.get(k).copied().unwrap_or(0);
        let b = goal.balances.get(k).copied().unwrap_or(0);
        bal += (a - b).abs();
    }
    (orphan, bal / 2)
}

/// Compare eager autocommit with transactional commit on the same plan pool.
pub fn run(tasks: usize, pool_size: usize, seed: u64) -> (Arm, Arm) {
    let mut eager = Arm::default();
    let mut txn = Arm::default();
    let goal = goal_world();
    for t in 0..tasks {
        let pool = noisy_pool(seed.wrapping_add(t as u64), pool_size);
        let init = World::seed();
        let mut we = init.clone();
        let mut wt = init.clone();
        eager.tasks += 1;
        txn.tasks += 1;
        let mut de = false;
        let mut dt = false;
        for plan in &pool {
            if !de {
                eager.plans += 1;
                let before = we.clone();
                let st = execute_eager(&mut we, plan);
                eager.calls += st.calls_run;
                eager.failed_calls += st.failed_calls;
                if st.failed_calls > 0 && we != before {
                    eager.leaky_failures += 1;
                }
                if we == goal {
                    eager.successes += 1;
                    de = true;
                }
            }
            if !dt {
                txn.plans += 1;
                let before = wt.clone();
                let (b, st) = execute_transactional(&mut wt, plan);
                txn.calls += st.calls_run;
                txn.failed_calls += st.failed_calls;
                if matches!(b, Boundaries::RolledBack { .. }) {
                    txn.rollbacks += 1;
                    if wt != before {
                        txn.leaky_failures += 1;
                    }
                }
                if wt == goal {
                    txn.successes += 1;
                    dt = true;
                }
            }
        }
        let (oe, be) = drift(&we, &goal);
        eager.orphan_records += oe;
        eager.balance_drift += be;
        if we != goal {
            eager.dirty_end_states += 1;
        }
        let (ot, bt) = drift(&wt, &goal);
        txn.orphan_records += ot;
        txn.balance_drift += bt;
        if wt != goal {
            txn.dirty_end_states += 1;
        }
        let _ = t;
    }
    (eager, txn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulation_does_not_mutate_world() {
        let w = World::seed();
        let before = w.clone();
        let sim = simulate(&w, &gold_plan());
        assert!(sim.all_ok);
        assert_eq!(w, before);
        assert_ne!(sim.final_world, before);
    }

    #[test]
    fn failed_batch_rolls_back() {
        let mut w = World::seed();
        let before = w.clone();
        let bad = vec![
            Op::Create { name: "orphan".into() },
            Op::Rename { id: IdArg::Lit(999), to: "x".into() },
        ];
        let (b, _) = execute_transactional(&mut w, &bad);
        assert!(matches!(b, Boundaries::RolledBack { at: 1, .. }));
        assert_eq!(w, before, "transaction must not leak the create");
    }

    #[test]
    fn eager_leaks_partial_effects() {
        let mut w = World::seed();
        let bad = vec![
            Op::Create { name: "orphan".into() },
            Op::Rename { id: IdArg::Lit(999), to: "x".into() },
        ];
        let st = execute_eager(&mut w, &bad);
        assert_eq!(st.failed_calls, 1);
        assert!(w.records.values().any(|n| n == "orphan"), "eager must leak");
    }

    #[test]
    fn unresolved_prev_id_fails() {
        let mut w = World::seed();
        let plan = vec![
            Op::Rename { id: IdArg::Prev(0), to: "x".into() },
            Op::Create { name: "late".into() },
        ];
        let st = execute_eager(&mut w, &plan);
        assert_eq!(st.failed_calls, 1);
    }

    #[test]
    fn transactional_avoids_orphans() {
        let (eager, txn) = run(100, 12, 7);
        assert_eq!(txn.leaky_failures, 0, "a rollback must never change the world");
        assert!(eager.leaky_failures > 0, "eager arm should leak on failed batches");
        assert!(txn.orphan_records < eager.orphan_records);
        assert!(txn.successes >= eager.successes);
    }
}
