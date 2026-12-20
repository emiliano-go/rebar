use crate::{allocate_bits, PqIndex};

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
    fn normal(&mut self) -> f32 {
        // Box-Muller, deterministic.
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn clustered(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut centers = vec![0f32; clusters * dim];
    for c in centers.iter_mut() {
        *c = rng.normal() * 3.0;
    }
    let mut data = vec![0f32; n * dim];
    for i in 0..n {
        let c = (rng.next() % clusters as u64) as usize;
        for j in 0..dim {
            // Anisotropic: later dims have smaller variance.
            let scale = 1.0 / (1.0 + j as f32 * 0.1);
            data[i * dim + j] = centers[c * dim + j] + rng.normal() * scale;
        }
    }
    data
}

fn exact_topk(data: &[f32], n: usize, dim: usize, q: &[f32], k: usize) -> Vec<u32> {
    let mut all: Vec<(u32, f32)> = (0..n)
        .map(|i| {
            let mut s = 0f32;
            for j in 0..dim {
                let d = data[i * dim + j] - q[j];
                s += d * d;
            }
            (i as u32, s)
        })
        .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all.into_iter().map(|x| x.0).collect()
}

#[test]
fn lower_bound_is_admissible() {
    let (n, dim, m, k) = (800, 32, 8, 16);
    let data = clustered(n, dim, 12, 7);
    let idx = PqIndex::build(&data, n, dim, m, k);
    let q = &data[3 * dim..4 * dim];
    let t = idx.table_for_test(q);
    let bits = idx.bits;
    for prefix_len in 0..=m {
        for code in 0..(1u128 << (bits * prefix_len as u32)).min(4096) {
            let lb = idx.lb_for_test(&t, prefix_len, code as u128);
            // Every full code extending this prefix.
            for full in 0..4u128 {
                let mut c = code;
                for l in prefix_len..m {
                    c |= ((full >> (l - prefix_len)) & 1) << (l as u32 * bits);
                }
                let adc = idx.adc_for_test(&t, c as u128);
                assert!(
                    lb <= adc + 1e-3,
                    "lb {lb} > adc {adc} at prefix_len {prefix_len} code {code}"
                );
            }
        }
    }
}

#[test]
fn best_first_matches_exhaustive_adc() {
    let (n, dim, m, k) = (2000, 32, 8, 16);
    let data = clustered(n, dim, 20, 11);
    let idx = PqIndex::build(&data, n, dim, m, k);
    let mut rng = Rng(99);
    for _ in 0..40 {
        let qi = (rng.next() % n as u64) as usize;
        let q = &data[qi * dim..(qi + 1) * dim];
        let ex = idx.query_exhaustive(q, 10);
        let got = idx.query(q, 10, false);
        let a: Vec<u32> = ex.iter().map(|x| x.0).collect();
        let b: Vec<u32> = got.topk.iter().map(|x| x.0).collect();
        assert_eq!(a, b, "query {qi}");
    }
}

#[test]
fn certificate_contains_true_topk() {
    let (n, dim, m, k) = (2000, 32, 8, 32);
    let data = clustered(n, dim, 20, 13);
    let idx = PqIndex::build(&data, n, dim, m, k);
    let mut rng = Rng(5);
    let mut checked = 0;
    for _ in 0..30 {
        let qi = (rng.next() % n as u64) as usize;
        let q = &data[qi * dim..(qi + 1) * dim];
        let truth = exact_topk(&data, n, dim, q, 10);
        let res = idx.query(q, 10, true);
        assert!(res.certified);
        // Recover the candidate set to test the superset guarantee.
        let cand = idx.candidates_for_test(q, 10);
        for t in &truth {
            assert!(cand.contains(t), "true top-k id {t} missing from certificate");
        }
        checked += 1;
    }
    assert_eq!(checked, 30);
}

#[test]
fn residual_bound_holds() {
    let (n, dim, m, k) = (500, 16, 4, 8);
    let data = clustered(n, dim, 6, 3);
    let idx = PqIndex::build(&data, n, dim, m, k);
    for i in 0..n {
        let mut s = 0f32;
        for sub in 0..m {
            let v = &data[i * dim + sub * idx.dsub..i * dim + (sub + 1) * idx.dsub];
            let c = idx.codes[i * m + sub] as usize;
            let cent = &idx.codebooks[sub * k * idx.dsub + c * idx.dsub
                ..sub * k * idx.dsub + (c + 1) * idx.dsub];
            for j in 0..idx.dsub {
                let d = v[j] - cent[j];
                s += d * d;
            }
        }
        assert!(s.sqrt() <= idx.residual_max + 1e-4);
    }
}

#[test]
fn rate_allocation_respects_budget() {
    let (n, dim, m) = (512, 32, 8);
    let data = clustered(n, dim, 10, 21);
    let bits = allocate_bits(&data, n, dim, m, 32);
    assert_eq!(bits.iter().sum::<u32>(), 32);
    assert!(bits.iter().all(|&b| b >= 1 && b <= 8));
}

#[test]
fn deterministic_build() {
    let (n, dim, m, k) = (300, 16, 4, 8);
    let data = clustered(n, dim, 5, 8);
    let a = PqIndex::build(&data, n, dim, m, k);
    let b = PqIndex::build(&data, n, dim, m, k);
    assert_eq!(a.codes, b.codes);
    assert_eq!(a.residual_max.to_bits(), b.residual_max.to_bits());
}
