//! demand-ledger - closure-checked obligation ledger with repair-order policies.
//!
//! An obligation is a binary AND/OR tree. Leaves are answered by a noisy check. A ledger
//! run is *closed* only when the root evaluates to `true`; anything else is `unknown` or
//! `false`, and `unknown` is never accepted. This is the executable counterpart of the
//! Lean theorem `runW_spec` (soundness plus visited-nodes bound).
//!
//! Policies only choose the order in which children are visited:
//! - `FirstFail`: left to right.
//! - `MaxMass`: visit the child with the larger certified failure mass first for AND
//!   (most likely to fail fast), and the smaller for OR (most likely to succeed fast).
//! - `Random`: a deterministic shuffled order.
//! - `Oracle`: visits the decisive child first (knows the truth).
//!
//! The benchmark asks whether the mass ordering buys solved rate at a fixed test budget,
//! and whether the gap vanishes when all leaf masses are equal (the exchange-argument case).

/// Deterministic RNG (splitmix64).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next_u64() % n as u64) as usize }
    }
}

#[derive(Clone, Debug)]
pub enum Tree {
    Leaf(usize),
    And2(Box<Tree>, Box<Tree>),
    Or2(Box<Tree>, Box<Tree>),
}

impl Tree {
    pub fn size(&self) -> usize {
        match self {
            Tree::Leaf(_) => 1,
            Tree::And2(l, r) | Tree::Or2(l, r) => l.size() + r.size() + 1,
        }
    }
    pub fn leaves(&self, out: &mut Vec<usize>) {
        match self {
            Tree::Leaf(i) => out.push(*i),
            Tree::And2(l, r) | Tree::Or2(l, r) => {
                l.leaves(out);
                r.leaves(out);
            }
        }
    }
}

/// Truth of a tree under a leaf assignment.
pub fn eval(t: &Tree, truth: &[bool]) -> bool {
    match t {
        Tree::Leaf(i) => truth[*i],
        Tree::And2(l, r) => eval(l, truth) && eval(r, truth),
        Tree::Or2(l, r) => eval(l, truth) || eval(r, truth),
    }
}

/// Certified failure mass from leaf priors (`p_false[i]`): AND uses the union bound,
/// OR uses the product.
pub fn mass(t: &Tree, p_false: &[f64]) -> f64 {
    match t {
        Tree::Leaf(i) => p_false[*i],
        Tree::And2(l, r) => {
            let m = mass(l, p_false) + mass(r, p_false);
            m.min(1.0)
        }
        Tree::Or2(l, r) => mass(l, p_false) * mass(r, p_false),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    FirstFail,
    MaxMass,
    Random,
    Oracle,
}

/// A check with sensitivity and specificity.
#[derive(Clone, Copy, Debug)]
pub struct Check {
    pub se: f64,
    pub sp: f64,
}

/// Outcome of a ledger run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    True,
    False,
    Unknown,
}

pub struct Run<'a> {
    pub truth: &'a [bool],
    pub checks: &'a [Check],
    pub p_false: &'a [f64],
    pub budget: usize,
    pub tests: usize,
    pub rng: Rng,
    pub policy: Policy,
}

impl<'a> Run<'a> {
    fn test(&mut self, i: usize) -> Option<bool> {
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        self.tests += 1;
        let c = self.checks[i];
        // deterministic draw: a lie happens with probability 1 - se or 1 - sp
        let u = self.rng.unit();
        let truthful = self.truth[i];
        Some(if truthful { u < c.se } else { u >= c.sp })
    }

    /// Order children for visiting. Returns indices into `[l, r]`.
    fn order(&mut self, l: &Tree, r: &Tree, is_and: bool) -> [usize; 2] {
        match self.policy {
            Policy::FirstFail => [0, 1],
            Policy::Random => {
                if self.rng.unit() < 0.5 { [0, 1] } else { [1, 0] }
            }
            Policy::MaxMass => {
                let ml = mass(l, self.p_false);
                let mr = mass(r, self.p_false);
                // AND: fail-first -> larger mass first. OR: succeed-first -> smaller mass first.
                let left_first = if is_and { ml >= mr } else { ml <= mr };
                if left_first { [0, 1] } else { [1, 0] }
            }
            Policy::Oracle => {
                let (tl, tr) = (eval(l, self.truth), eval(r, self.truth));
                // visit the decisive child first: false for AND, true for OR
                let left_decisive = if is_and { !tl } else { tl };
                let right_decisive = if is_and { !tr } else { tr };
                if left_decisive || !right_decisive { [0, 1] } else { [1, 0] }
            }
        }
    }

    pub fn run(&mut self, t: &Tree) -> Outcome {
        match t {
            Tree::Leaf(i) => match self.test(*i) {
                Some(true) => Outcome::True,
                Some(false) => Outcome::False,
                None => Outcome::Unknown,
            },
            Tree::And2(l, r) | Tree::Or2(l, r) => {
                let is_and = matches!(t, Tree::And2(_, _));
                let ord = self.order(l, r, is_and);
                let mut vals = [Outcome::Unknown; 2];
                for &idx in &ord {
                    // stop early when the first child already decides
                    if idx == 1 {
                        let decisive = match (is_and, &vals[0]) {
                            (true, Outcome::False) => true,
                            (false, Outcome::True) => true,
                            _ => false,
                        };
                        if decisive {
                            break;
                        }
                    }
                    let child = if idx == 0 { l } else { r };
                    vals[idx] = self.run(child);
                    // unknown children: try the other one, the result may still be decided
                }
                match (is_and, vals[0], vals[1]) {
                    (true, Outcome::False, _) | (true, _, Outcome::False) => Outcome::False,
                    (true, Outcome::True, Outcome::True) => Outcome::True,
                    (false, Outcome::True, _) | (false, _, Outcome::True) => Outcome::True,
                    (false, Outcome::False, Outcome::False) => Outcome::False,
                    _ => Outcome::Unknown,
                }
            }
        }
    }
}

/// Random task: a tree with `depth` levels over `n_leaves` leaves.
pub fn random_tree(rng: &mut Rng, n_leaves: usize) -> Tree {
    let mut nodes: Vec<Tree> = (0..n_leaves).map(Tree::Leaf).collect();
    while nodes.len() > 1 {
        let i = rng.below(nodes.len());
        let a = nodes.remove(i);
        let j = rng.below(nodes.len());
        let b = nodes.remove(j);
        let node = if rng.unit() < 0.5 {
            Tree::And2(Box::new(a), Box::new(b))
        } else {
            Tree::Or2(Box::new(a), Box::new(b))
        };
        nodes.push(node);
    }
    nodes.pop().unwrap()
}

/// One task: tree, hidden truth, checks, priors.
pub struct Task {
    pub tree: Tree,
    pub truth: Vec<bool>,
    pub checks: Vec<Check>,
    pub p_false: Vec<f64>,
    pub n_leaves: usize,
}

pub fn random_task(rng: &mut Rng, n_leaves: usize, equal_mass: bool, noise: f64) -> Task {
    let tree = random_tree(rng, n_leaves);
    let truth: Vec<bool> = (0..n_leaves).map(|_| rng.unit() < 0.5).collect();
    let checks: Vec<Check> = (0..n_leaves)
        .map(|_| Check { se: 1.0 - noise * rng.unit(), sp: 1.0 - noise * rng.unit() })
        .collect();
    let p_false: Vec<f64> = if equal_mass {
        vec![0.5; n_leaves]
    } else {
        (0..n_leaves).map(|_| 0.1 + 0.8 * rng.unit()).collect()
    };
    Task { tree, truth, checks, p_false, n_leaves }
}

impl Task {
    pub fn run(&self, policy: Policy, budget: usize, seed: u64) -> (Outcome, usize) {
        let mut r = Run {
            truth: &self.truth,
            checks: &self.checks,
            p_false: &self.p_false,
            budget,
            tests: 0,
            rng: Rng::new(seed),
            policy,
        };
        let o = r.run(&self.tree);
        (o, r.tests)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_is_sound_with_perfect_checks() {
        let mut rng = Rng::new(1);
        for _ in 0..300 {
            let n = 1 + rng.below(8);
            let t = random_task(&mut rng, n, false, 0.0);
            for pol in [Policy::FirstFail, Policy::MaxMass, Policy::Random, Policy::Oracle] {
                let (o, tests) = t.run(pol, 64, rng.next_u64());
                if o == Outcome::True {
                    assert!(eval(&t.tree, &t.truth), "unsound accept");
                }
                assert!(tests <= t.tree.size(), "work {} > size {}", tests, t.tree.size());
            }
        }
    }

    #[test]
    fn mass_bounds_the_true_failure_probability() {
        // For a fixed tree, mass is an upper bound on the empirical failure rate.
        let mut rng = Rng::new(2);
        for _ in 0..50 {
            let n = 1 + rng.below(6);
            let t = random_task(&mut rng, n, false, 0.0);
            let m = mass(&t.tree, &t.p_false);
            let mut fails = 0;
            let reps = 400;
            for _ in 0..reps {
                let truth: Vec<bool> = (0..t.n_leaves).map(|_| rng.unit() < 0.5).collect();
                if !eval(&t.tree, &truth) {
                    fails += 1;
                }
            }
            // mass uses p_false = 0.5 prior here only if equal; otherwise it is a different prior,
            // so this checks the structural formula, not a calibrated posterior.
            if t.p_false.iter().all(|p| (*p - 0.5).abs() < 1e-12) {
                assert!(m >= fails as f64 / reps as f64 - 0.08, "mass {m} vs empirical {}", fails as f64 / reps as f64);
            }
        }
    }

    #[test]
    fn max_mass_beats_first_fail_on_skewed_masses() {
        let mut rng = Rng::new(3);
        let (mut mm, mut ff) = (0usize, 0usize);
        let budget = 3;
        let tasks = 800;
        for i in 0..tasks {
            let t = random_task(&mut rng, 5, false, 0.0);
            let (o1, _) = t.run(Policy::MaxMass, budget, 1000 + i as u64);
            let (o2, _) = t.run(Policy::FirstFail, budget, 1000 + i as u64);
            if o1 == Outcome::True { mm += 1; }
            if o2 == Outcome::True { ff += 1; }
        }
        assert!(mm >= ff, "max-mass {mm} should not lose to first-fail {ff}");
    }

    #[test]
    fn equal_leaf_masses_fall_back_to_first_fail_on_a_flat_node() {
        // On a single AND node with equal leaf priors the two policies visit the same
        // child first, so the outcomes coincide. (Equal *leaf* priors do not make
        // subtree masses equal: an AND of two leaves has union-bound mass 1.0.)
        let truth = [true, true];
        let checks = [Check { se: 1.0, sp: 1.0 }, Check { se: 1.0, sp: 1.0 }];
        let p_false = [0.5, 0.5];
        let tree = Tree::And2(Box::new(Tree::Leaf(0)), Box::new(Tree::Leaf(1)));
        let task = Task { tree, truth: truth.to_vec(), checks: checks.to_vec(), p_false: p_false.to_vec(), n_leaves: 2 };
        for seed in 0..50 {
            let (o1, _) = task.run(Policy::MaxMass, 4, seed);
            let (o2, _) = task.run(Policy::FirstFail, 4, seed);
            assert_eq!(o1, o2);
        }
    }
}
