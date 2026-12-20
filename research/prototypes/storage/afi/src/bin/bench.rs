//! Deterministic CPU benchmark: AFI interval index vs a naive linear scan.
//!
//! Two regimes:
//!   sparse - short validity intervals, the memory-store case: few versions
//!            overlap any time point, so the index should win big.
//!   dense  - long intervals, adversarial overlap: many versions contain t.
//!
//! The isolated comparison is `stab_only` (tree traversal + matching) against
//! `scan_only` (linear pass with the same predicate, no map). Full query
//! latency (including per-key resolution) and the naive full query are also
//! reported. Fixed seeds; no wall-clock-dependent decisions.

use afi::Afi;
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
    fn range(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn median(v: &mut [u128]) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn regime(name: &str, n: usize, span_div: u64) {
    let mut rng = Rng(0xDEAD_BEEF ^ n as u64);
    let mut afi = Afi::new();
    let keys = (n / 8) as u64;
    let horizon = 1_000_000u64;
    for _ in 0..n {
        let key = rng.range(keys);
        let from = rng.range(horizon);
        let len = 1 + horizon / span_div;
        let auth = rng.range(6) as u32;
        let parent = if !afi.versions.is_empty() && rng.range(20) == 0 {
            Some(rng.range(afi.versions.len() as u64) as u32)
        } else {
            None
        };
        afi.write(key, from, from + len, auth, rng.range(1000), parent);
    }
    let mut revoke_work = 0u64;
    for _ in 0..(n / 50) {
        let v = rng.range(afi.versions.len() as u64) as u32;
        revoke_work += afi.revoke(v);
    }

    let q = 5_000;
    let (mut qtimes, mut ntimes, mut stimes, mut ctimes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut visits, mut cands, mut scanned) = (0u64, 0u64, 0u64);
    for i in 0..q {
        let t = rng.range(horizon);
        let v0 = afi.stat_visits;
        let s = Instant::now();
        let _ = afi.query(t);
        qtimes.push(s.elapsed().as_nanos());
        visits += afi.stat_visits - v0;

        let s = Instant::now();
        let got = afi.stab(t);
        stimes.push(s.elapsed().as_nanos());
        cands += got.len() as u64;

        let s = Instant::now();
        let cnt = afi
            .versions
            .iter()
            .filter(|v| !v.tainted && v.valid_from <= t && t < v.valid_to)
            .count();
        ctimes.push(s.elapsed().as_nanos());
        scanned += cnt as u64;

        if i % 5 == 0 {
            let s = Instant::now();
            let _ = afi.query_naive(t);
            ntimes.push(s.elapsed().as_nanos());
        }
    }
    let (mq, mn, ms, mc) = (
        median(&mut qtimes),
        median(&mut ntimes),
        median(&mut stimes),
        median(&mut ctimes),
    );
    let speedup = mc as f64 / ms.max(1) as f64;
    println!(
        "{name},{n},{keys},{mq},{mn},{ms},{mc},{speedup:.2},{visits},{cands},{scanned},{revoke_work}"
    );
    afi.check_invariants().unwrap();
}

fn main() {
    println!("regime,versions,keys,query_ns,naive_query_ns,stab_ns,scan_ns,stab_speedup,visits,stab_candidates,scan_candidates,revoke_work");
    for &n in &[1_000usize, 5_000, 20_000, 80_000, 200_000] {
        regime("sparse", n, 4_000); // len ~ horizon/4000 = 250, ~2 versions per key overlap
    }
    for &n in &[1_000usize, 5_000, 20_000, 80_000] {
        regime("dense", n, 20); // len ~ 50k, heavy overlap
    }
}
