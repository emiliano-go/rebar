//! Closed-form ridge probe and retrieval / collapse metrics.

/// Per-dimension mean and std over n rows of d features.
pub fn standardizer(x: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut mean = vec![0.0; d];
    for i in 0..n {
        for j in 0..d {
            mean[j] += x[i * d + j];
        }
    }
    for j in 0..d {
        mean[j] /= n as f32;
    }
    let mut var = vec![0.0; d];
    for i in 0..n {
        for j in 0..d {
            let e = x[i * d + j] - mean[j];
            var[j] += e * e;
        }
    }
    for j in 0..d {
        var[j] = (var[j] / n as f32 + 1e-8).sqrt();
    }
    (mean, var)
}

pub fn apply_standardizer(
    x: &[f32],
    n: usize,
    d: usize,
    mean: &[f32],
    std: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            out[i * d + j] = (x[i * d + j] - mean[j]) / std[j];
        }
    }
    out
}

/// Solve a x = b in place (Gauss-Jordan with partial pivoting). n is small.
pub fn solve(a: &mut [f32], b: &mut [f32], n: usize) {
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r * n + col].abs() > a[piv * n + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for j in 0..n {
                a.swap(col * n + j, piv * n + j);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for j in 0..n {
            a[col * n + j] /= diag;
        }
        b[col] /= diag;
        for r in 0..n {
            if r != col {
                let f = a[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        a[r * n + j] -= f * a[col * n + j];
                    }
                    b[r] -= f * b[col];
                }
            }
        }
    }
}

/// Ridge regression with intercept. x: [n,d] raw; y: [n,classes] one-hot.
/// Returns (feature mean, feature std, weights [d,classes], bias [classes]).
pub fn ridge_fit(
    x: &[f32],
    y: &[f32],
    n: usize,
    d: usize,
    classes: usize,
    lambda: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mean, std) = standardizer(x, n, d);
    let xs = apply_standardizer(x, n, d, &mean, &std);
    let p = d + 1;
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p * classes];
    for i in 0..n {
        let mut row = vec![0.0; p];
        row[..d].copy_from_slice(&xs[i * d..(i + 1) * d]);
        row[d] = 1.0;
        for a in 0..p {
            for b in 0..p {
                xtx[a * p + b] += row[a] * row[b];
            }
            for c in 0..classes {
                xty[a * classes + c] += row[a] * y[i * classes + c];
            }
        }
    }
    for j in 0..d {
        xtx[j * p + j] += lambda;
    }
    let mut w = vec![0.0; p * classes];
    for c in 0..classes {
        let mut col = vec![0.0; p];
        for a in 0..p {
            col[a] = xty[a * classes + c];
        }
        let mut a = xtx.clone();
        solve(&mut a, &mut col, p);
        for a2 in 0..p {
            w[a2 * classes + c] = col[a2];
        }
    }
    let mut bias = vec![0.0; classes];
    for c in 0..classes {
        bias[c] = w[d * classes + c];
    }
    let mut wout = vec![0.0; d * classes];
    for j in 0..d {
        for c in 0..classes {
            wout[j * classes + c] = w[j * classes + c];
        }
    }
    (mean, std, wout, bias)
}

pub fn ridge_scores(
    x: &[f32],
    n: usize,
    d: usize,
    mean: &[f32],
    std: &[f32],
    w: &[f32],
    b: &[f32],
    classes: usize,
) -> Vec<f32> {
    let mut s = vec![0.0; n * classes];
    for i in 0..n {
        for c in 0..classes {
            let mut acc = b[c];
            for j in 0..d {
                acc += ((x[i * d + j] - mean[j]) / std[j]) * w[j * classes + c];
            }
            s[i * classes + c] = acc;
        }
    }
    s
}

pub fn top1(scores: &[f32], labels: &[usize], n: usize, classes: usize) -> f32 {
    let mut correct = 0;
    for i in 0..n {
        let mut best = 0;
        for c in 1..classes {
            if scores[i * classes + c] > scores[i * classes + best] {
                best = c;
            }
        }
        if best == labels[i] {
            correct += 1;
        }
    }
    correct as f32 / n as f32
}

pub fn recall_at_k(scores: &[f32], labels: &[usize], n: usize, classes: usize, k: usize) -> f32 {
    let mut hit = 0;
    for i in 0..n {
        let mut idx: Vec<usize> = (0..classes).collect();
        idx.sort_by(|&a, &b| {
            scores[i * classes + b]
                .partial_cmp(&scores[i * classes + a])
                .unwrap()
        });
        if idx[..k.min(classes)].contains(&labels[i]) {
            hit += 1;
        }
    }
    hit as f32 / n as f32
}

pub fn cosine(a: &[f32], b: &[f32], d: usize) -> f32 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for j in 0..d {
        dot += a[j] * b[j];
        na += a[j] * a[j];
        nb += b[j] * b[j];
    }
    dot / ((na.sqrt() * nb.sqrt()).max(1e-12))
}

/// R@1 for paired (query, key) rows: fraction whose own key is the nearest key.
pub fn pair_r1(query: &[f32], key: &[f32], n: usize, d: usize) -> f32 {
    let mut hit = 0;
    for i in 0..n {
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for j in 0..n {
            let s = cosine(&query[i * d..(i + 1) * d], &key[j * d..(j + 1) * d], d);
            if s > bestv {
                bestv = s;
                best = j;
            }
        }
        if best == i {
            hit += 1;
        }
    }
    hit as f32 / n as f32
}

/// Participation ratio (trace^2 / Frobenius^2): effective-rank proxy in [1, d].
pub fn participation_ratio(z: &[f32], n: usize, d: usize) -> f32 {
    let (mean, _) = standardizer(z, n, d);
    let mut cov = vec![0.0; d * d];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                cov[a * d + b] += (z[i * d + a] - mean[a]) * (z[i * d + b] - mean[b]);
            }
        }
    }
    for v in cov.iter_mut() {
        *v /= n as f32;
    }
    let mut trace = 0.0;
    let mut frob = 0.0;
    for a in 0..d {
        trace += cov[a * d + a];
        for b in 0..d {
            frob += cov[a * d + b] * cov[a * d + b];
        }
    }
    trace * trace / frob.max(1e-12)
}

pub fn min_dim_std(z: &[f32], n: usize, d: usize) -> f32 {
    let (_, std) = standardizer(z, n, d);
    std.iter().cloned().fold(f32::INFINITY, f32::min)
}
