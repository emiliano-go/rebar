# Experiments for 06-abstention-verifier-organ

## Goal
Measure how much of Rebar's BFCL irrelevance accuracy is lost when its tool head is trained, and
whether a separate deterministic abstention organ prevents the loss.

## Design
- Arm A: base Rebar.
- Arm B: tool SFT/LoRA on positives only (the standard recipe).
- Arm C: B + 10% negative replay.
- Arm D: B + frozen separate abstention organ (rule-based Rust veto: unknown tool, bad arg types,
  no source, plan cycle).
- Arm E: B + calibrated threshold on a probabilistic verifier head.
- Metrics: BFCL irrelevance accuracy, tool-call recall, BFCL overall, false-call rate on no-tool probes, harm rate (invalid calls executed).

## Procedure
1. Build a no-tool probe set from BFCL irrelevance + synthetic "no tool fits" requests.
2. Train B-E on the same positive stream; only the protection mechanism differs.
3. Evaluate before/after; report deltas with seeds >=3 and paired tests.
4. For D, ablate each veto rule to see which ones fire and which ones are dead.

## Controls and leakage checks
- Irrelevance eval questions must not appear in training or in the organ's rule table.
- Count a "correct abstention" only if no tool is called AND the answer is non-empty natural language.
- Check the verifier cannot see the gold label or the BFCL checker state.
- Report over-calling and under-calling separately (precision/recall of the call decision).

## Cheap CPU pre-check (ran now, results below)
Toy logistic-regression classifier on 8-d Gaussian features (tool vs no-tool), trained balanced, then
adapted on tool-only examples. Script: `abstention_erosion.py`. Sigma=1.0 version (easy task):
```
base:            tool recall=0.994  no-tool correct=0.987
tool-only adapt: tool recall=0.999  no-tool correct=0.976
adapt+replay10%: tool recall=0.999  no-tool correct=0.981
frozen abst head: tool recall=0.994  no-tool correct=0.987
threshold@90pct:  tool recall=1.000  no-tool correct=0.900
```
Sigma=2.5 version (hard task, overlapping classes):
```
base:            tool recall=0.778  no-tool correct=0.772
tool-only adapt: tool recall=1.000  no-tool correct=0.000
adapt+replay10%: tool recall=0.990  no-tool correct=0.252
frozen abst head: tool recall=0.778  no-tool correct=0.772
threshold@90pct:  tool recall=0.625  no-tool correct=0.900
```
Interpretation: tool-only adaptation can collapse abstention completely (0.772 -> 0.000) when classes
overlap; 10% replay recovers only a quarter of it (0.252); a frozen abstention head fully preserves it
but gives no tool-head gain; threshold calibration recovers abstention at a large recall cost. The
qualitative pattern matches 2612.28037 (-31 to -75 points).

## Expected outcome
On Rebar, B should lose 20-60 points of irrelevance accuracy; D should keep it within a few points
while preserving B's tool gains; C should sit in between. If D caps tool recall, add verifier features
rather than unfreezing it.

## Script used (numpy only, CPU)

```python
"""Toy: tool-only continued training erodes 'no-tool' abstention."""
import numpy as np
D = 8; rng = np.random.default_rng(0)
mu1 = np.r_[np.ones(4) * 1.0, np.zeros(4)]; mu0 = -mu1
def sample(n, cls):
    y = np.repeat([0, 1], n // 2) if cls is None else np.full(n, cls)
    X = np.array([rng.normal(mu1, 2.5, D) if t == 1 else rng.normal(mu0, 2.5, D) for t in y])
    return X, y.astype(float)
Xtr, ytr = sample(4000, None); Xte, yte = sample(2000, None); Xtool, ytool = sample(4000, 1)
def fit(X, y, epochs=1500, lr=0.5, w=None):
    w = np.zeros(D + 1) if w is None else w.copy(); Xb = np.c_[X, np.ones(len(X))]
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-Xb @ w)); w -= lr * Xb.T @ (p - y) / len(X)
    return w
def acc(w, X, y):
    p = 1 / (1 + np.exp(-(np.c_[X, np.ones(len(X))] @ w))); return ((p > 0.5) == y).mean(), p
w0 = fit(Xtr, ytr)
w_adapt = fit(Xtool, ytool, w=w0)
w_rep = fit(np.r_[Xtool, Xtr[ytr == 0][:400]], np.r_[ytool, np.zeros(400)], w=w0)
# frozen abstention head: call only if adapted head AND frozen head agree
_, p_tool = acc(w_adapt, Xte, yte); _, p_frozen = acc(w0, Xte, yte)
pred = (p_tool > 0.5) & (p_frozen > 0.5)
_, p = acc(w_adapt, Xte, yte); thr = np.quantile(p[yte == 0], 0.9)
```
Run: `python3 abstention_erosion.py`. Reported metrics: no-tool correct = `(~pred[yte==0]).mean()`,
tool recall = `pred[yte==1].mean()`.
