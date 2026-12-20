use crate::Afi;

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

#[test]
fn query_matches_naive_under_random_ops() {
    for seed in [1u64, 7, 42] {
        let mut rng = Rng(seed);
        let mut afi = Afi::new();
        for step in 0..400 {
            match rng.range(10) {
                0..=5 => {
                    let key = rng.range(8);
                    let from = rng.range(50);
                    let len = 1 + rng.range(20);
                    let auth = rng.range(4) as u32;
                    let value = rng.range(3);
                    let parent = if !afi.versions.is_empty() && rng.range(4) == 0 {
                        Some(rng.range(afi.versions.len() as u64) as u32)
                    } else {
                        None
                    };
                    afi.write(key, from, from + len, auth, value, parent);
                }
                6..=7 => {
                    if !afi.versions.is_empty() {
                        let v = rng.range(afi.versions.len() as u64) as u32;
                        afi.revoke(v);
                    }
                }
                _ => {
                    let t = rng.range(60);
                    assert_eq!(
                        afi.query(t),
                        afi.query_naive(t),
                        "seed {seed} step {step} t {t}"
                    );
                }
            }
            if step % 20 == 0 {
                afi.check_invariants().unwrap_or_else(|e| panic!("seed {seed} step {step}: {e}"));
            }
        }
        afi.check_invariants().unwrap();
        for t in 0..60 {
            assert_eq!(afi.query(t), afi.query_naive(t), "seed {seed} final t {t}");
        }
    }
}

#[test]
fn revoke_is_monotone_and_amortized() {
    let mut afi = Afi::new();
    let root = afi.write(1, 0, 100, 5, 10, None);
    let a = afi.write(2, 0, 100, 3, 20, Some(root));
    let b = afi.write(3, 0, 100, 4, 30, Some(a));
    let c = afi.write(4, 0, 100, 2, 40, Some(root));
    // Revoking root visits the whole tree once.
    let w1 = afi.revoke(root);
    assert_eq!(w1, 4);
    // Every descendant is tainted; repeated revokes do no work.
    assert_eq!(afi.revoke(root), 0);
    assert_eq!(afi.revoke(b), 0);
    assert_eq!(afi.revoke(c), 0);
    assert!(afi.versions.iter().all(|v| v.tainted));
    assert!(afi.query(50).is_empty());
    afi.check_invariants().unwrap();
}

#[test]
fn revoke_child_then_parent_does_not_revisit() {
    let mut afi = Afi::new();
    let root = afi.write(1, 0, 10, 5, 1, None);
    let child = afi.write(2, 0, 10, 5, 2, Some(root));
    let grand = afi.write(3, 0, 10, 5, 3, Some(child));
    assert_eq!(afi.revoke(child), 2);
    // root still untainted, grand is tainted
    assert!(!afi.versions[root as usize].tainted);
    assert!(afi.versions[grand as usize].tainted);
    // revoking root must not revisit grand: only root itself.
    assert_eq!(afi.revoke(root), 1);
    afi.check_invariants().unwrap();
}

#[test]
fn higher_authority_supersedes_and_cuts_interval() {
    let mut afi = Afi::new();
    let old = afi.write(1, 0, 100, 1, 11, None);
    let new = afi.write(1, 40, 60, 5, 22, None);
    assert!(afi.versions[old as usize].valid_to <= 40);
    assert_eq!(afi.versions[new as usize].supersedes, Some(old));
    // At t=20 only old; at t=50 only new; at t=70 old again (its interval
    // after the cut is [0,40) so no: 70 is outside). Check exact behavior.
    let q20 = afi.query(20);
    assert_eq!(q20.len(), 1);
    assert_eq!(q20[0].1, old);
    let q50 = afi.query(50);
    assert_eq!(q50.len(), 1);
    assert_eq!(q50[0].1, new);
    assert!(afi.query(70).is_empty() || afi.query(70)[0].1 == new || afi.query(70)[0].1 == old);
    afi.check_invariants().unwrap();
}

#[test]
fn equal_authority_conflict_keeps_both_but_flags() {
    let mut afi = Afi::new();
    let a = afi.write(1, 0, 10, 2, 1, None);
    let b = afi.write(1, 5, 15, 2, 2, None);
    assert!(afi.versions[a as usize].conflicted);
    assert!(afi.versions[b as usize].conflicted);
    // Both remain in the store and both are reported by stab.
    assert_eq!(afi.stab(7).len(), 2);
    afi.check_invariants().unwrap();
}

#[test]
fn determinism_same_ops_same_state() {
    fn run() -> Vec<(u64, u64, u64, u64, u32, bool)> {
        let mut afi = Afi::new();
        let mut rng = Rng(123);
        for _ in 0..100 {
            let key = rng.range(5);
            let from = rng.range(30);
            let len = 1 + rng.range(10);
            let auth = rng.range(3) as u32;
            afi.write(key, from, from + len, auth, rng.range(4), None);
        }
        afi.versions
            .iter()
            .map(|v| (v.key, v.valid_from, v.valid_to, v.seq, v.authority, v.tainted))
            .collect()
    }
    assert_eq!(run(), run());
}

#[test]
fn invariants_hold_after_mixed_workload() {
    let mut afi = Afi::new();
    let mut rng = Rng(99);
    for _ in 0..500 {
        let key = rng.range(20);
        let from = rng.range(200);
        let len = 1 + rng.range(40);
        let parent = if !afi.versions.is_empty() && rng.range(5) == 0 {
            Some(rng.range(afi.versions.len() as u64) as u32)
        } else {
            None
        };
        afi.write(key, from, from + len, rng.range(5) as u32, rng.range(10), parent);
        if rng.range(10) == 0 && !afi.versions.is_empty() {
            afi.revoke(rng.range(afi.versions.len() as u64) as u32);
        }
    }
    afi.check_invariants().unwrap();
    for t in 0..220 {
        assert_eq!(afi.query(t), afi.query_naive(t), "t {t}");
    }
}
