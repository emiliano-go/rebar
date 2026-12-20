# Experiments

## Hypothesis
Centroid-based assignment gives lower load imbalance at equal or better
specialization than a router trained with an auxiliary balancing loss.

## Test plan on Rebar
- Datasets: BFCL v3 (tool-selection accuracy per category), LME, held-out text for
  perplexity.
- Arms: (a) dense; (b) top-k router + aux loss; (c) top-k router, no aux loss;
  (d) centroid router; (e) centroid + learned residual.
- Metrics: validation loss, load CV, max/mean load, expert-slot mutual information
  with token class, and task accuracy.
- Controls: same expert count and active experts; same parameter count; identical
  data order.
- Leakage: the token-class probe uses a held-out split.
- Kill criterion: if (d) matches (b) on loss and imbalance, drop the aux loss.

## Executed CPU experiment (E2, inconclusive)
Command: `python3 e2_routing.py`.
Setup: 8 Gaussian clusters in 32 dims (400 points each), 16 experts, linear router
trained 800 steps with cross-entropy to 20%-noisy labels, Switch-style aux weight in
{0, 0.01, 0.1, 1.0}; k-means centroid router.

Results:

| router | load CV | max/mean load | purity | experts used |
|---|---|---|---|---|
| linear, aux 0.0 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 0.01 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 0.1 | 1.00 | 2.00 | 1.000 | 8/16 |
| linear, aux 1.0 | 0.95 | 1.99 | 0.997 | 16/16 |
| centroid (k-means) | 0.83 | 2.00 | 1.000 | 11/16 |

Interpretation: clusters are linearly separable, so aux loss mostly splits clusters
across experts rather than improving balance. The centroid router reaches perfect
purity with lower load CV without any balancing loss. The toy does not test the
geometric-coupling claim; that needs a trained MoE with expert input weights.

## Next experiment (not run)
Train a 2-layer char-level MoE (8 experts, ~3M parameters, CPU, under an hour) with
three routers and measure validation loss, load imbalance, and the cosine similarity
between router rows (the paper's 3x prediction).

## Script
```python
import numpy as np
rng = np.random.default_rng(2)
C, E, d, per = 8, 16, 32, 400
centers = rng.normal(size=(C, d)) * 2.5
X = np.concatenate([centers[c] + rng.normal(size=(per, d)) for c in range(C)])
y = np.repeat(np.arange(C), per)
noise = rng.random(len(y)) < 0.2
y_noisy = np.where(noise, rng.integers(0, C, len(y)), y)
perm = rng.permutation(len(X)); X, y, y_noisy = X[perm], y[perm], y_noisy[perm]
mu, sd = X.mean(0), X.std(0); Xn = (X - mu) / sd
N = len(Xn)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def train(aux_w, steps=800, lr=0.2):
    W = rng.normal(size=(E, d)) * 0.01
    for _ in range(steps):
        idx = rng.integers(0, N, 256); xb, yb = Xn[idx], y_noisy[idx]
        p = softmax(xb @ W.T)
        g = p.copy(); g[np.arange(len(yb)), yb] -= 1; g /= len(yb)
        if aux_w > 0:
            f = np.bincount(p.argmax(1), minlength=E) / len(yb)
            P = p.mean(0)
            g += aux_w * (E / len(yb)) * (f[None, :] * p - p * (f * P).sum())
        W -= lr * (g.T @ xb)
    return W

def report(name, a):
    load = np.bincount(a, minlength=E).astype(float)
    print(f"{name:26s} load_cv={load.std()/load.mean():4.2f} max/mean={load.max()/load.mean():4.2f} "
          f"purity={np.mean([np.bincount(y[a==e], minlength=C).max()/max((a==e).sum(),1) for e in range(E) if (a==e).sum()>0]) * 0 + sum((a==e).sum()*np.bincount(y[a==e],minlength=C).max()/max((a==e).sum(),1) for e in range(E) if (a==e).sum())/len(a):.3f} "
          f"used={(load>0).sum():2d}/{E}")

for aux in (0.0, 0.01, 0.1, 1.0):
    W = train(aux)
    report(f"linear router aux={aux}", (Xn @ W.T).argmax(1))
Kc = Xn[rng.choice(N, E, replace=False)].copy()
for _ in range(10):
    a = (Xn @ Kc.T).argmax(1)
    for e in range(E):
        if (a == e).sum() > 0: Kc[e] = Xn[a == e].mean(0)
report("centroid router (k-means)", (Xn @ Kc.T).argmax(1))
```
