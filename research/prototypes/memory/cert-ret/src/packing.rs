//! Budgeted set-level packing over certified candidates.
//!
//! Utility is monotone submodular: weighted coverage of demand types plus a
//! modular relevance term. Cost is modular (tokens). The regularized objective
//! is `U(S) - lambda * cost(S)`, the same shape as PC-SubMax (arXiv:2609.32474).
//!
//! `rgm` is a regularized greedy-plus-max heuristic: it runs a density greedy
//! and a best-singleton start and keeps the better one. `exact` enumerates all
//! subsets for small instances, used only to measure the heuristic's empirical
//! ratio.

pub const COVER_W: i64 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackItem {
    pub cost: u32,
    pub relevance: i64,
    /// Bitmask of demand types this item supports.
    pub covers: u64,
}

pub fn utility(items: &[PackItem], chosen: &[usize]) -> i64 {
    let mut cov = 0u64;
    let mut rel = 0i64;
    for &i in chosen {
        cov |= items[i].covers;
        rel += items[i].relevance;
    }
    cov.count_ones() as i64 * COVER_W + rel
}

pub fn cost(items: &[PackItem], chosen: &[usize]) -> u32 {
    chosen.iter().map(|&i| items[i].cost).sum()
}

pub fn objective(items: &[PackItem], chosen: &[usize], lambda: i64) -> i64 {
    utility(items, chosen) - lambda * cost(items, chosen) as i64
}

fn greedy_from(items: &[PackItem], budget: u32, lambda: i64, seed: Option<usize>) -> Vec<usize> {
    let mut chosen: Vec<usize> = seed.into_iter().collect();
    let mut used: u32 = chosen.iter().map(|&i| items[i].cost).sum();
    let mut cov = chosen.iter().fold(0u64, |c, &i| c | items[i].covers);
    let mut taken = vec![false; items.len()];
    for &i in &chosen {
        taken[i] = true;
    }
    loop {
        let mut best: Option<(f64, usize, i64)> = None;
        for (i, it) in items.iter().enumerate() {
            if taken[i] || used + it.cost > budget || it.cost == 0 {
                continue;
            }
            let new_cov = (cov | it.covers).count_ones() as i64 - cov.count_ones() as i64;
            let gain = new_cov * COVER_W + it.relevance - lambda * it.cost as i64;
            if gain <= 0 {
                continue;
            }
            let density = gain as f64 / it.cost as f64;
            if best.map_or(true, |(d, _, _)| density > d) {
                best = Some((density, i, gain));
            }
        }
        match best {
            None => break,
            Some((_, i, _)) => {
                chosen.push(i);
                taken[i] = true;
                used += items[i].cost;
                cov |= items[i].covers;
            }
        }
    }
    chosen
}

/// Regularized greedy-plus-max.
pub fn rgm(items: &[PackItem], budget: u32, lambda: i64) -> (Vec<usize>, i64) {
    let g = greedy_from(items, budget, lambda, None);
    let mut best = (g.clone(), objective(items, &g, lambda));
    // Best singleton start.
    for i in 0..items.len() {
        if items[i].cost > budget {
            continue;
        }
        let s = greedy_from(items, budget, lambda, Some(i));
        let o = objective(items, &s, lambda);
        if o > best.1 {
            best = (s, o);
        }
    }
    best
}

/// Exhaustive optimum; only for small n.
pub fn exact(items: &[PackItem], budget: u32, lambda: i64) -> (Vec<usize>, i64) {
    assert!(items.len() <= 22 );
    let n = items.len();
    let mut best = (Vec::new(), 0i64);
    for mask in 0u32..(1u32 << n) {
        let mut chosen = Vec::new();
        let mut c = 0u32;
        for i in 0..n {
            if mask & (1 << i) != 0 {
                chosen.push(i);
                c += items[i].cost;
            }
        }
        if c > budget {
            continue;
        }
        let o = objective(items, &chosen, lambda);
        if o > best.1 {
            best = (chosen, o);
        }
    }
    best
}

/// Naive baseline: highest relevance per cost until the budget is spent.
pub fn naive_density(items: &[PackItem], budget: u32) -> (Vec<usize>, i64) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let da = items[a].relevance as f64 / items[a].cost.max(1) as f64;
        let db = items[b].relevance as f64 / items[b].cost.max(1) as f64;
        db.partial_cmp(&da).unwrap().then(a.cmp(&b))
    });
    let mut chosen = Vec::new();
    let mut used = 0u32;
    for i in order {
        if used + items[i].cost <= budget {
            used += items[i].cost;
            chosen.push(i);
        }
    }
    let o = objective(items, &chosen, 0);
    (chosen, o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn instance(seed: &mut u64, n: usize) -> Vec<PackItem> {
        (0..n)
            .map(|_| PackItem {
                cost: 1 + (lcg(seed) % 8) as u32,
                relevance: (lcg(seed) % 100) as i64,
                covers: 1u64 << (lcg(seed) % 12),
            })
            .collect()
    }

    #[test]
    fn greedy_is_feasible_and_never_beats_exact() {
        let mut seed = 123u64;
        let mut ratios = Vec::new();
        for _ in 0..40 {
            let items = instance(&mut seed, 16);
            let budget = 12;
            let lambda = 10;
            let (g, go) = rgm(&items, budget, lambda);
            let (e, eo) = exact(&items, budget, lambda);
            assert!(cost(&items, &g) <= budget);
            assert!(go <= eo, "heuristic {go} beat exact {eo}");
            if eo > 0 {
                ratios.push(go as f64 / eo as f64);
            }
        }
        let min = ratios.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(min >= 0.5, "empirical worst-case ratio {min} below 1/2");
    }

    #[test]
    fn rgm_dominates_naive_density_on_average() {
        let mut seed = 9u64;
        let mut rgm_sum = 0i64;
        let mut naive_sum = 0i64;
        for _ in 0..40 {
            let items = instance(&mut seed, 30);
            let budget = 20;
            let (_, r) = rgm(&items, budget, 5);
            let (_, n) = naive_density(&items, budget);
            rgm_sum += r;
            naive_sum += n;
        }
        assert!(rgm_sum > naive_sum);
    }
}
