use wccp::*;

fn main() {
    let (base, wccp) = run_benchmark(1000, 6, 42);
    println!("WCCP benchmark: 1000 tasks, retry budget 6, seed 42 (deterministic)\n");
    println!("{:<28}{:>12}{:>12}", "metric", "execute-then-retry", "certify-then-exec");
    let rows: [(&str, usize, usize); 6] = [
        ("task successes", base.successes, wccp.successes),
        ("calls executed", base.calls_run, wccp.calls_run),
        ("invalid calls executed", base.invalid_calls, wccp.invalid_calls),
        ("unconfirmed destructive", base.destructive_unconfirmed, wccp.destructive_unconfirmed),
        ("candidate attempts", base.attempts, wccp.attempts),
        ("plans rejected pre-exec", 0, wccp.rejections),
    ];
    for (name, a, b) in rows {
        println!("{name:<28}{a:>12}{b:>12}");
    }
    println!(
        "\nsuccess rate: {:.1}% vs {:.1}%",
        100.0 * base.successes as f64 / base.tasks as f64,
        100.0 * wccp.successes as f64 / wccp.tasks as f64
    );
}
