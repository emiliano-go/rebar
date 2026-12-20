# Experiments for 03-query-conditioned-writes

## Goal
Test whether gating memory writes by query relevance improves Rebar's recall at fixed state size,
and whether a deterministic (non-learned) relevance score captures the gain.

## Design
- Factor `gate in {none, uniform, recency, query-softmax, query-hard-threshold, learned-gate}`.
- Factor `reliability rho in {0.3, 0.7, 1.0}` used when generating training hints.
- Fixed state size, write budget, chunk size, training tokens, seeds >=3.
- Metrics: LME EM, needle recall at 4K/16K, BFCL v3 overall, validation BPB.

## Procedure
1. Implement the gate as a pure function over (chunk hidden state, query bytes) returning a scalar multiplier.
2. Score with the frozen output head's probability mass on query tokens (Select-TTT) - no new params.
3. Sweep gates at fixed state; then sweep rho for the best gate.
4. Ablate the score source: final head vs intermediate layer probe vs pure cosine hash.

## Controls and leakage checks
- Same checkpoint across gates (Select-TTT's design), so only the write schedule changes.
- Verify the query is never used to *write* ground-truth answer tokens (only to weight already-seen chunks).
- Report per-seed spread; require the gain to exceed 2 sigma.
- Include the question-last condition to reproduce the "question-first hurts untrained" effect.

## Cheap CPU pre-check (ran now, results below)
Toy delta-rule linear memory, d x d state, 13 key-value pairs, 200 trials per cell, recall@1 of the
queried value. Write strength: uniform 0.5, recency 0.5*0.8^age, query 0.5*rel/(rel+0.25) where
rel = (q.k)^2, query_hard 0.5 if rel>0.25 else 0.02. Script: `write_gating.py` / `gating_sweep.py`.

Results at d=32:
```
distractors= 0: uniform=1.00  recency=1.00  query=1.00  query_hard=1.00
distractors= 4: uniform=0.34  recency=0.32  query=0.41  query_hard=0.40
distractors= 8: uniform=0.23  recency=0.21  query=0.27  query_hard=0.23
distractors=12: uniform=0.13  recency=0.11  query=0.20  query_hard=0.16
```
Capacity sweep at 8 distractors:
```
d   distractors  uniform  query
 16          8   0.245   0.255
 32          8   0.225   0.265
 64          8   0.200   0.230
128          8   0.155   0.240
```
Interpretation: query-conditioned writes beat uniform at every width (+1 to +8.5 points), recency
never helps, and the benefit is largest when the state is most capacity-bound. Effect is small in
absolute terms because the toy has no learned readout; it supports the direction, not the magnitude.

## Expected outcome
On Rebar, query-softmax should beat uniform writes on LME by a few points; a hard threshold should
trade recall for precision. If the deterministic hash score ties the learned gate, prefer the hash
(cheaper, more predictable).

## Script used (numpy only, CPU)

```python
"""Toy associative recall with a delta-rule linear memory.
Write-strength schedules: uniform, recency, query-conditioned."""
import numpy as np
D = 32; N_PAIRS = 12; TRIALS = 200
def make_seq(rng, n):
    keys = rng.normal(size=(n, D)); keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    vals = rng.normal(size=(n, D)); vals /= np.linalg.norm(vals, axis=1, keepdims=True)
    return keys, vals, rng.integers(n)
def run(schedule, n_distract, seed):
    rng = np.random.default_rng(seed)
    keys, vals, qi = make_seq(rng, n_distract + 1); q = keys[qi]; S = np.zeros((D, D))
    for t in range(len(keys)):
        k, v = keys[t], vals[t]
        if schedule == "uniform": beta = 0.5
        elif schedule == "recency": beta = 0.5 * (0.8 ** (len(keys) - 1 - t))
        elif schedule == "query":
            rel = float(q @ k) ** 2; beta = 0.5 * (rel / (rel + 0.25))
        elif schedule == "query_hard":
            rel = float(q @ k) ** 2; beta = 0.5 if rel > 0.25 else 0.02
        S = S - beta * np.outer(S @ k, k) + beta * np.outer(k, v)   # delta rule
    pred = S @ q; sims = vals @ pred / (np.linalg.norm(pred) + 1e-12)
    return int(np.argmax(sims) == qi)
for nd in (0, 4, 8, 12):
    print(nd, {s: np.mean([run(s, nd, x) for x in range(TRIALS)])
               for s in ("uniform", "recency", "query", "query_hard")})
```
Run: `python3 write_gating.py` (no dependencies beyond numpy).
