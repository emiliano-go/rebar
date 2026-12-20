# Experiments

## Hypothesis
At fixed parameter budget, explicit token-addressable memory improves identity
recall more than enlarging a recurrent state, and the gap grows with memory load.

## Test plan on Rebar
- Datasets: LongMemEval (LME) full set, plus a synthetic multi-fact recall set
  (K = 1, 4, 16, 64 facts in one context) and BFCL v3 multi-turn.
- Arms: (a) baseline; (b) +addressable slots (64/128/256); (c) +recurrent state
  width matched for parameters; (d) slots with delta-rule writes; (e) slots with
  additive writes.
- Metrics: LME EM/F1; synthetic recall by K; BFCL overall and per category;
  latency and peak memory.
- Controls: parameter-matched arms; same training tokens; frozen backbone
  ablation (read-only memory vs trained memory).
- Leakage: the synthetic set is generated with disjoint entity pools per split;
  LME question/answer overlap is checked with n-gram dedup before training.
- Expected: (b) > (c) on recall at K>=16, with the gap growing in K.

## Executed CPU experiment (E1)
Script: `e1b_assoc_recall.py` (numpy only; d=64, 100 trials).
Command: `python3 e1b_assoc_recall.py`

Setup: K random unit keys and unit values; three memories are written in sequence:
additive `S += v k^T`, delta at lr 1.0 and lr 0.5 `S += lr (v - S k) k^T`, and an
explicit softmax-KV readout. Metric: `1 - mean cosine(readout, true value)` over all
K queries (lower is better).

Results:

| K | additive | delta lr 1 | delta lr .5 | softmax-KV |
|---|---|---|---|---|
| 4 | 0.022 | 0.012 | 0.014 | 0.000 |
| 16 | 0.098 | 0.071 | 0.071 | 0.000 |
| 32 | 0.177 | 0.158 | 0.139 | 0.000 |
| 64 | 0.288 | 0.326 | 0.256 | 0.000 |
| 128 | 0.420 | 0.554 | 0.427 | 0.000 |
| 256 | 0.552 | 0.754 | 0.622 | 0.000 |

Interpretation: KV is exact at all loads; recurrent error grows monotonically;
delta at lr 1.0 wins at low load but loses to additive at K>=64, while lr 0.5 is the
best recurrent rule up to K=128 and still worse at 256. The lesson for Rebar is to
learn a per-slot write gate/step size rather than hard-coding a delta rule.

Limitations: random non-orthogonal keys, no sequence structure, no learned read
path, and nearest-value decoding is not a language task. This measures interference
geometry only, not downstream LME.

## Script
```python
import numpy as np
rng = np.random.default_rng(1)

def run(K, d=64, trials=100):
    err_add, err_d1, err_d05, err_kv = [], [], [], []
    for _ in range(trials):
        k = rng.normal(size=(K, d)); k /= np.linalg.norm(k, axis=1, keepdims=True)
        v = rng.normal(size=(K, d)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        S_add = np.zeros((d, d)); S1 = np.zeros((d, d)); S05 = np.zeros((d, d))
        for i in range(K):
            S_add += np.outer(v[i], k[i])
            S1 += np.outer(v[i] - S1 @ k[i], k[i])
            S05 += 0.5 * np.outer(v[i] - S05 @ k[i], k[i])
        def cos_err(S):
            r = S @ k.T
            r /= np.linalg.norm(r, axis=0, keepdims=True) + 1e-9
            return 1 - (r * v.T).sum(0).mean()
        err_add.append(cos_err(S_add)); err_d1.append(cos_err(S1)); err_d05.append(cos_err(S05))
        logits = (k @ k.T) * 8.0
        p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        r = p @ v; r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-9
        err_kv.append(1 - (r * v).sum(1).mean())
    return map(np.mean, (err_add, err_d1, err_d05, err_kv))

for K in [4, 16, 32, 64, 128, 256]:
    print(K, *[f"{x:.3f}" for x in run(K)])
```
