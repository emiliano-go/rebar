//! Deterministic CPU benchmark for recall-cert.
//!
//! Run from the crate root: `cargo run --release`.
//! Writes `results/bench.json` and `results/bench.md`.

use recall_cert::*;
use std::fmt::Write as _;
use std::fs;

fn main() {
    let mut rng = Rng::new(2026);
    let n = 2000usize;
    let reps = 300usize;
    let alphas = [0.0, 0.5, 1.0, 2.0, 4.0];
    let qs = [0.01, 0.05, 0.2];
    let (beta1, beta2) = (-0.4, -0.4);

    let mut out = String::new();
    let mut json = String::from("[\n");
    writeln!(out, "recall-cert: N={n}, {} replicates, beta1=beta2={beta1}", reps).unwrap();
    writeln!(out, "alpha = detectability dispersion (alpha=0: homogeneous & independent).").unwrap();
    writeln!(out, "lp_bias / chapman_bias / audit_bias are mean(estimate - N); coverage is the Wilson count interval for N at 95%;").unwrap();
    writeln!(out, "sign_acc = how often the audited determinant ad-hat-bc matches the true sign; d0_acc = how often assuming d=0 does.").unwrap();
    writeln!(out, "  alpha    q    lp_bias  chapman_bias  audit_bias  coverage  sign_acc  d0_acc  frac_det_pos").unwrap();

    let mut first = true;
    for &alpha in &alphas {
        for &q in &qs {
            let mut lp_b = 0.0;
            let mut ch_b = 0.0;
            let mut au_b = 0.0;
            let mut cover = 0usize;
            let mut sign_ok = 0usize;
            let mut d0_ok = 0usize;
            let mut det_pos = 0usize;
            let mut used = 0usize;
            for _ in 0..reps {
                let r = replicate(&mut rng, n, alpha, beta1, beta2, q);
                if !r.lp.is_finite() {
                    continue;
                }
                used += 1;
                lp_b += r.lp - r.n_true;
                ch_b += r.chapman - r.n_true;
                au_b += r.audit_n - r.n_true;
                if r.audit_lo <= r.n_true && r.n_true <= r.audit_hi {
                    cover += 1;
                }
                if r.sign_audited == r.sign_true {
                    sign_ok += 1;
                }
                // assuming d = 0 always claims LP overestimates (det = -b*c <= 0)
                if !r.sign_true {
                    d0_ok += 1;
                }
                if r.sign_true {
                    det_pos += 1;
                }
            }
            let u = used as f64;
            let (lp_b, ch_b, au_b) = (lp_b / u, ch_b / u, au_b / u);
            let (cov, sa, d0, dp) = (cover as f64 / u, sign_ok as f64 / u, d0_ok as f64 / u, det_pos as f64 / u);
            writeln!(out, "  {alpha:>5.1}  {q:>4.2}  {lp_b:>8.2}  {ch_b:>11.2}  {au_b:>10.2}  {cov:>7.3}  {sa:>7.3}  {d0:>6.3}  {dp:>11.3}").unwrap();
            if !first { json.push_str(",\n"); }
            first = false;
            write!(json, "  {{\"alpha\": {alpha}, \"q\": {q}, \"lp_bias\": {lp_b:.4}, \"chapman_bias\": {ch_b:.4}, \"audit_bias\": {au_b:.4}, \"coverage\": {cov:.4}, \"sign_acc\": {sa:.4}, \"d0_acc\": {d0:.4}, \"frac_det_pos\": {dp:.4}, \"replicates\": {used}}}").unwrap();
        }
    }
    json.push_str("\n]\n");
    fs::create_dir_all("results").unwrap();
    fs::write("results/bench.md", &out).unwrap();
    fs::write("results/bench.json", &json).unwrap();
    print!("{out}");
    println!("\nwrote results/bench.md and results/bench.json");
}
