//! Deterministic CPU benchmark for demand-ledger.
//!
//! Run from the crate root: `cargo run --release`.
//! Writes `results/bench.json` and `results/bench.md`.

use demand_ledger::*;
use std::fmt::Write as _;
use std::fs;

fn main() {
    let mut rng = Rng::new(2026);
    let reps = 2000;
    let policies = [Policy::FirstFail, Policy::MaxMass, Policy::Random, Policy::Oracle];
    let budgets = [1usize, 2, 3, 4, 6, 8];
    let mut out = String::new();
    let mut json = String::from("[\n");
    writeln!(out, "demand-ledger: {} tasks per cell, 5 leaves, check noise as noted", reps).unwrap();
    writeln!(out, "solved = closure returned true and the root really is true; unsound = returned true while the root is false.").unwrap();
    writeln!(out, "  regime      budget  policy      solved   unsound  mean_tests").unwrap();
    let mut first = true;
    for (regime, equal, noise) in [("skewed", false, 0.0), ("equal", true, 0.0), ("skewed_noisy", false, 0.25)] {
        for &budget in &budgets {
            for (pi, &pol) in policies.iter().enumerate() {
                let mut solved = 0usize;
                let mut unsound = 0usize;
                let mut tests = 0usize;
                for i in 0..reps {
                    let t = random_task(&mut rng, 5, equal, noise);
                    let (o, n) = t.run(pol, budget, 7_000 + i as u64);
                    if o == Outcome::True {
                        if eval(&t.tree, &t.truth) { solved += 1; } else { unsound += 1; }
                    }
                    tests += n;
                }
                let mean_tests = tests as f64 / reps as f64;
                writeln!(out, "  {:>11}  {:>6}  {:<10}  {:>6.3}  {:>7}  {:>10.2}", regime, budget, format!("{pol:?}"), solved as f64 / reps as f64, unsound, mean_tests).unwrap();
                if !first { json.push_str(",\n"); }
                first = false;
                write!(json, "  {{\"regime\": \"{regime}\", \"budget\": {budget}, \"policy\": \"{pol:?}\", \"solved\": {:.4}, \"unsound\": {unsound}, \"mean_tests\": {:.3}}}", solved as f64 / reps as f64, mean_tests).unwrap();
                let _ = pi;
            }
        }
    }
    json.push_str("\n]\n");
    fs::create_dir_all("results").unwrap();
    fs::write("results/bench.md", &out).unwrap();
    fs::write("results/bench.json", &json).unwrap();
    print!("{out}");
    println!("\nwrote results/bench.md and results/bench.json");
}
