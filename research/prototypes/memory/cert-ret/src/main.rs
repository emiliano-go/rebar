//! Deterministic CPU benchmark for certified retrieval and budgeted packing.
//!
//! Run with `cargo run --release --bin cert-ret-bench`. All randomness is a
//! fixed-seed LCG, so the numbers are reproducible on any CPU.

use std::time::Instant;

use cert_ret::packing::{self, PackItem};
use cert_ret::search::{brute_topk, certified_threshold, certified_topk};
use cert_ret::shadow::{error_bound, quantize};
use cert_ret::tree::VectorStore;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn i8(&mut self) -> i8 {
        (self.next() % 255) as i8 - 127
    }
    fn vec(&mut self, d: usize) -> Vec<i8> {
        (0..d).map(|_| self.i8()).collect()
    }
}

fn noisy(rng: &mut Lcg, base: &[i8], sigma: i64) -> Vec<i8> {
    base.iter()
        .map(|&x| {
            let n = (rng.next() % (2 * sigma as u64 + 1)) as i64 - sigma;
            (x as i64 + n).clamp(-127, 127) as i8
        })
        .collect()
}

fn main() {
    let n = 100_000usize;
    let d = 64usize;
    let clusters = 64usize;
    let n_queries = 40usize;
    let mut rng = Lcg(20261220);

    let centers: Vec<Vec<i8>> = (0..clusters).map(|_| rng.vec(d)).collect();
    let keys: Vec<Vec<i8>> = (0..n)
        .map(|i| noisy(&mut rng, &centers[i % clusters], 10))
        .collect();
    let queries: Vec<Vec<i8>> = (0..n_queries)
        .map(|i| noisy(&mut rng, &centers[(i * 7) % clusters], 14))
        .collect();

    let t0 = Instant::now();
    let store = VectorStore::build(keys.clone());
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Shadow error table.
    let mut shadow_rows: Vec<String> = Vec::new();
    for bits in [2u32, 4, 6, 8] {
        let mut e2 = 0u64;
        let mut max_eps = 0u64;
        for (i, k) in keys.iter().enumerate().take(2000) {
            let sh = quantize(k, bits);
            e2 += sh.err2;
            let eps = error_bound(&queries[i % n_queries], &sh);
            max_eps = max_eps.max(eps);
        }
        shadow_rows.push(format!(
            "{{\"bits\":{bits},\"mean_err2\":{:.3},\"max_eps\":{max_eps}}}",
            e2 as f64 / 2000.0
        ));
    }

    // Top-k certification.
    let mut topk_rows: Vec<String> = Vec::new();
    let mut k_metrics = Vec::new();
    for k in [1usize, 10, 50] {
        let mut scored = 0usize;
        let mut violations = 0usize;
        let mut valid = true;
        let t = Instant::now();
        let mut runs: Vec<(Vec<i8>, Vec<(i64, usize)>, cert_ret::search::SearchCert)> = Vec::new();
        for q in &queries {
            let (got, cert) = certified_topk(&store, q, k);
            scored += cert.exact_scored;
            valid &= cert.is_valid();
            runs.push((q.clone(), got, cert));
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for (q, got, cert) in runs {
            let want = brute_topk(&store, &q, k);
            assert_eq!(got, want, "certified top-k disagrees with brute force");
            let tau = want.last().unwrap().0;
            // Every pruned node bound must be below the returned k-th score,
            // otherwise an excluded item could have crossed it.
            if cert.pruned_ub.iter().any(|&ub| ub >= tau) {
                violations += 1;
            }
        }
        let frac = scored as f64 / (n_queries * n) as f64;
        k_metrics.push((k, frac, ms));
        topk_rows.push(format!(
            "{{\"k\":{k},\"scored_fraction\":{frac:.6},\"speedup\":{:.2},\"cert_valid\":{valid},\"violations\":{violations},\"ms\":{ms:.2}}}",
            1.0 / frac
        ));
    }

    // Threshold certification at a fixed absolute threshold.
    let tau = 1200i64;
    let mut th_scored = 0usize;
    let mut th_ret = 0usize;
    let mut th_valid = true;
    let t = Instant::now();
    for q in &queries {
        let (got, cert) = certified_threshold(&store, q, tau);
        th_scored += cert.exact_scored;
        th_ret += got.len();
        th_valid &= cert.is_valid();
    }
    let th_ms = t.elapsed().as_secs_f64() * 1e3;
    let th_frac = th_scored as f64 / (n_queries * n) as f64;

    // Budgeted packing: heuristic vs exact on small instances, and vs naive.
    let mut ratios_rgm = Vec::new();
    let mut ratios_naive = Vec::new();
    for _ in 0..60 {
        let items: Vec<PackItem> = (0..16)
            .map(|_| PackItem {
                cost: 1 + (rng.next() % 8) as u32,
                relevance: (rng.next() % 100) as i64,
                covers: 1u64 << (rng.next() % 12),
            })
            .collect();
        let budget = 12u32;
        let lambda = 10i64;
        let (_, eo) = packing::exact(&items, budget, lambda);
        let (_, go) = packing::rgm(&items, budget, lambda);
        let (_, no) = packing::naive_density(&items, budget);
        if eo > 0 {
            ratios_rgm.push(go as f64 / eo as f64);
            ratios_naive.push(no as f64 / eo as f64);
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let min = |v: &[f64]| v.iter().cloned().fold(f64::INFINITY, f64::min);

    let json = format!(
        "{{\n  \"config\": {{\"n\": {n}, \"d\": {d}, \"clusters\": {clusters}, \"queries\": {n_queries}, \"seed\": 20261220}},\n  \"build_ms\": {build_ms:.2},\n  \"shadow\": [{}],\n  \"topk\": [{}],\n  \"threshold\": {{\"tau\": {tau}, \"scored_fraction\": {th_frac:.6}, \"returned_per_query\": {:.1}, \"cert_valid\": {th_valid}, \"ms\": {th_ms:.2}}},\n  \"packing\": {{\"instances\": {}, \"rgm_ratio_mean\": {:.4}, \"rgm_ratio_min\": {:.4}, \"naive_ratio_mean\": {:.4}, \"naive_ratio_min\": {:.4}}}\n}}\n",
        shadow_rows.join(","),
        topk_rows.join(","),
        th_ret as f64 / n_queries as f64,
        ratios_rgm.len(),
        mean(&ratios_rgm),
        min(&ratios_rgm),
        mean(&ratios_naive),
        min(&ratios_naive),
    );
    std::fs::create_dir_all("results").ok();
    std::fs::write("results/bench.json", &json).expect("write results/bench.json");
    println!("{json}");
    eprintln!("shadow bits 2/4/6/8 rows written; build {build_ms:.1} ms");
    for (k, frac, ms) in k_metrics {
        eprintln!("k={k}: scored {:.2}% of items, {ms:.1} ms", frac * 100.0);
    }
    eprintln!("threshold tau={tau}: scored {:.2}%", th_frac * 100.0);
    eprintln!("packing RGM ratio mean {:.3} min {:.3}", mean(&ratios_rgm), min(&ratios_rgm));
}
