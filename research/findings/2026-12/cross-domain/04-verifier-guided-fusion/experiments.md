# Experiments

## Hypothesis
Stochastic verifier-guided decoding with a calibrated verifier beats both deterministic
beam search and plain self-consistency on Rebar's tool-calling and QA tasks, and the
crossover under verifier noise can be predicted from a small calibration set.

## Test plan on Rebar
- Datasets: BFCL v3 (multi-turn and parallel), LME, and a held-out math/logic set for
  step-level verification.
- Arms: (a) greedy; (b) self-consistency k=8; (c) beam with verifier; (d) VGSC-style
  bounded rejection-resampling with alpha in {2, 5, 10}; (e) (d) with the step head
  removed; (f) (d) with the future-outcome head removed.
- Metrics: accuracy, tokens consumed, verifier calibration (AUC of verifier score
  vs correctness), and accuracy as a function of verifier AUC.
- Controls: same compute budget for (b) and (d); verifier trained on a disjoint
  split; no test-set tuning of alpha.
- Leakage: verifier training data and evaluation prompts are deduplicated by exact
  and near-duplicate matching.
- Kill criterion: if (d) does not beat (b) at equal tokens on a verifier with
  AUC >= 0.8, drop the mechanism.

## Executed CPU experiment (E4)
Command: `python3 e4_verifier.py` (numpy only, 4000 problems, 8 candidates).
Setup: 4 answer identities; generator puts 0.45 on the correct identity and
0.1833 on each distractor; verifier score = `1[correct] + N(0, sigma)`; strategies:
beam (argmax), softmax-weighted vote, majority, stochastic resampling with
alpha in {2, 5, 10} followed by majority.

Results:

| sigma | beam | w-vote | majority | stoch a=2 | stoch a=5 | stoch a=10 |
|---|---|---|---|---|---|---|
| 0.00 | 0.992 | 0.941 | 0.772 | 0.980 | 0.992 | 0.992 |
| 0.25 | 0.991 | 0.945 | 0.772 | 0.965 | 0.989 | 0.992 |
| 0.50 | 0.936 | 0.913 | 0.772 | 0.929 | 0.942 | 0.941 |
| 0.75 | 0.855 | 0.890 | 0.772 | 0.878 | 0.869 | 0.863 |
| 1.00 | 0.783 | 0.835 | 0.772 | 0.810 | 0.796 | 0.792 |
| 1.50 | 0.673 | 0.731 | 0.772 | 0.710 | 0.685 | 0.678 |
| 2.00 | 0.625 | 0.663 | 0.772 | 0.650 | 0.636 | 0.629 |

Interpretation: verifier guidance is worth ~+20 points when the verifier is clean,
but deterministic beam becomes worse than ignoring the verifier at sigma ~ 1.0.
Weighted vote is the most robust guided strategy in this toy. The practical rule:
measure verifier calibration first, and cap the guidance strength.

Limitations: synthetic i.i.d. candidates, no sequential step structure, verifier
noise is homoscedastic Gaussian.

## Script
See `e4_verifier.py` in the session log: ~25 lines of numpy generating candidates,
scoring, and comparing the six selection rules.

## Script
```python
import numpy as np
rng = np.random.default_rng(4)
N, M, A = 4000, 8, 4   # problems, sampled candidates, answer identities
# generator: correct identity (0) has 0.45, others 0.1833
gen = np.array([0.45] + [0.55/ (A-1)] * (A-1))
cands = np.array([rng.choice(A, size=M, p=gen) for _ in range(N)])  # (N,M)

def acc(ids): return np.mean(ids == 0)

print(f"{'sigma':>6} {'beam':>6} {'w-vote':>7} {'maj(SC)':>8} {'stoch_a2':>9} {'stoch_a5':>9} {'stoch_a10':>10}")
for sigma in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
    score = (cands == 0) * 1.0 + rng.normal(0, sigma, size=(N, M))
    beam = acc(cands[np.arange(N), score.argmax(1)])
    w = np.exp(score - score.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    wv = np.array([np.bincount(cands[i], weights=w[i], minlength=A).argmax() for i in range(N)])
    maj = np.array([np.bincount(row, minlength=A).argmax() for row in cands])
    res = {}
    for a in (2, 5, 10):
        p = np.exp(a * (score - score.max(1, keepdims=True))); p /= p.sum(1, keepdims=True)
        picks = np.stack([rng.choice(M, size=M, p=p[i]) for i in range(N)])
        sel = np.array([np.bincount(cands[i, picks[i]], minlength=A).argmax() for i in range(N)])
        res[a] = acc(sel)
    print(f"{sigma:>6.2f} {beam:>6.3f} {acc(wv):>7.3f} {acc(maj):>8.3f} {res[2]:>9.3f} {res[5]:>9.3f} {res[10]:>10.3f}")
```
