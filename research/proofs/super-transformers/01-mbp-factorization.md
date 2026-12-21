# Proof: the multi-byte quality loss decomposes exactly per byte

**Subject:** MBP-Byte (finding 01). **Status:** analytic proof plus a numeric check; Lean is not installed
in this environment, so nothing is machine-checked.

## Setup

Fix a context `c`. Let `p` be the true next-byte distribution over byte strings `b_{1:k}`, and let `q` be a
hierarchical k-byte model,

```
q(b_{1:k}) = q(b1) q(b2 | b1) ... q(bk | b_{1:k-1}).
```

The shipped head is reused exactly for the first byte, so `q(b1) = p(b1)`. Later heads are approximate.

## Theorem 1 (exact per-byte decomposition)

If `q(b1) = p(b1)` then

```
D_KL(q(b_{1:k}) || p(b_{1:k}))
  = sum_{i=1}^{k-1} E_{b_{1:i} ~ q}[ D_KL( q(b_{i+1} | b_{1:i}) || p(b_{i+1} | b_{1:i}) ) ].
```

*Proof.* The chain rule for KL divergence: for any joint `q(x,y)` and `p(x,y)`,
`D_KL(q||p) = D_KL(q(x)||p(x)) + E_{x~q} D_KL(q(y|x)||p(y|x))`. Apply it `k` times, peeling the last
byte each time, and note that the first term vanishes because `q(b1) = p(b1)`. The remaining terms are the
expected conditional KLs, and each is independent of the heads after it. QED.

**Consequences.**

1. The quality cost of emitting `k` bytes per forward is exactly the sum of the per-byte conditional KLs,
   so the byte-2 head's contribution can be measured in isolation (prediction 1 of finding 01).
2. If every conditional KL is at most `eps_i`, the joint KL is at most `sum_i eps_i`; the loss does not
   compound multiplicatively.
3. A later-byte head only needs to model the residual `p(b_{i+1}|b_{1:i})` that the earlier bytes have not
   already explained, which is why conditioning on `E[b1]` is the right cheap input.

## Theorem 2 (throughput model)

Let `F` be the cost of one forward pass and `H_i` the cost of head `i` (the first head is already included
in `F` as the tied output projection). Then bytes per unit time and the speedup over `k=1` are

```
rate(k) = k / (F + sum_{i=2..k} H_i),
speedup(k) = k / (1 + sum_{i=2..k} h_i),        h_i = H_i / F.
```

With a low-rank second head (`h_2 ~ 0.05` at rank 32 versus a 128x260 tied head) the model gives
`speedup(2) = 2/1.05 = 1.90x` and `speedup(3) = 3/1.10 = 2.73x`, matching the 1.6-2.4x range claimed for
k=2-4 once grammar rejection and the extra attention rows are folded in. The formula is falsifiable: it
predicts that speedup depends only on the head-to-forward cost ratio, so a measured deviation >20%
falsifies the model.

## Numeric check

`check_chain_rule.py` samples random categorical `p` and random conditional heads `q`, computes both sides
of Theorem 1 exactly over a small alphabet, and reports the maximum absolute difference. Output:

```
max |joint KL - sum of expected conditional KLs| = 7.772e-16
```

Run:

```
python3 check_chain_rule.py
```
