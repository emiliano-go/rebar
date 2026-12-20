//! Deterministic CPU benchmark for CPQI: certified best-first search vs an
//! exhaustive ADC scan. Reports latency, code evaluations, recall@10 against
//! exact float distances, and index size. Fixed seed, no wall-clock decisions.

use cpqi::PqIndex;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn median(v: &mut [u128]) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn run(name: &str, uniform: bool, m: usize, k: usize, n: usize, dim: usize) {
    let mut rng = Rng(0x5EED);
    let mut data = vec![0f32; n * dim];
    for i in 0..n {
        let c = (i % 50) as f32;
        for j in 0..dim {
            data[i * dim + j] = if uniform {
                rng.unit() * 3.0
            } else {
                c * 0.5 + (rng.unit() - 0.5) * 2.0
            };
        }
    }
    let t0 = Instant::now();
    let idx = PqIndex::build(&data, n, dim, m, k);
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    let qn = 200;
    let (mut ex_lat, mut cer_lat, mut exh_lat) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ex_ev, mut cer_ev, mut cert, mut miss, mut cand) = (0u64, 0u64, 0usize, 0usize, 0usize);
    for qi in 0..qn {
        let q = &data[(qi * 97 % n) * dim..(qi * 97 % n + 1) * dim];
        let s = Instant::now();
        let r = idx.query_bounded(q, 10, false, 1_000_000);
        ex_lat.push(s.elapsed().as_nanos());
        ex_ev += r.code_evals as u64;

        let s = Instant::now();
        let rc = idx.query_bounded(q, 10, true, 1_000_000);
        cer_lat.push(s.elapsed().as_nanos());
        cer_ev += rc.code_evals as u64;
        if rc.certified {
            cert += 1;
        }
        cand += rc.candidate_ids;

        let s = Instant::now();
        let _ = idx.query_exhaustive(q, 10);
        exh_lat.push(s.elapsed().as_nanos());

        // True recall of the exact-ADC search result.
        let mut truth: Vec<(u32, f32)> = (0..n)
            .map(|i| {
                let d: f32 = (0..dim).map(|j| (data[i * dim + j] - q[j]).powi(2)).sum();
                (i as u32, d)
            })
            .collect();
        truth.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let tset: std::collections::HashSet<u32> = truth.iter().take(10).map(|x| x.0).collect();
        miss += r.topk.iter().filter(|x| !tset.contains(&x.0)).count();
        if rc.certified {
            let ids = idx.candidates(q, 10, true);
            assert!(
                tset.iter().all(|t| ids.contains(t)),
                "{name}: certificate missed a true top-k"
            );
        }
    }
    println!(
        "{name},{m},{k},{n},{dim},{:.1},{:.0},{:.0},{:.0},{:.1},{:.1},{:.1},{cert},{:.3},{:.0},{:.0}",
        idx.bytes_per_vector(),
        median(&mut ex_lat) as f64,
        median(&mut cer_lat) as f64,
        median(&mut exh_lat) as f64,
        ex_ev as f64 / qn as f64,
        cer_ev as f64 / qn as f64,
        cand as f64 / qn as f64,
        1.0 - miss as f64 / (qn * 10) as f64,
        idx.index_bytes() as f64 / 1024.0,
        build_ms
    );
}

fn main() {
    println!("workload,m,k,n,dim,bytes_per_vec,exact_ns,cert_ns,exhaustive_ns,exact_evals,cert_evals,cert_candidates,certified_of_200,recall_at_10,index_kib,build_ms");
    for (name, uniform) in [("clustered", false), ("uniform", true)] {
        for (m, k) in [(8usize, 16usize), (8, 256), (16, 256)] {
            run(name, uniform, m, k, 20_000, 64);
        }
    }
}
