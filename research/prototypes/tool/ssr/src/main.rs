use ssr::*;

fn main() {
    let (eager, txn) = run(1000, 12, 7);
    println!("SSR benchmark: 1000 tasks x 12 candidate plans, seed 7 (deterministic)\n");
    println!("{:<30}{:>14}{:>14}", "metric", "eager autocommit", "transactional");
    let rows: [(&str, usize, usize); 8] = [
        ("tasks", eager.tasks, txn.tasks),
        ("task successes", eager.successes, txn.successes),
        ("plans executed", eager.plans, txn.plans),
        ("calls executed", eager.calls, txn.calls),
        ("failed calls", eager.failed_calls, txn.failed_calls),
        ("orphan records left", eager.orphan_records, txn.orphan_records),
        ("dirty end states", eager.dirty_end_states, txn.dirty_end_states),
        ("batches that failed and leaked", eager.leaky_failures, txn.leaky_failures),
    ];
    for (name, a, b) in rows {
        println!("{name:<30}{a:>14}{b:>14}");
    }
    println!("{:<30}{:>14}{:>14}", "balance drift", eager.balance_drift, txn.balance_drift);
    println!("{:<30}{:>14}{:>14}", "rollbacks", 0, txn.rollbacks);
    println!(
        "\nsuccess rate: {:.1}% vs {:.1}%",
        100.0 * eager.successes as f64 / eager.tasks as f64,
        100.0 * txn.successes as f64 / txn.tasks as f64
    );
}
