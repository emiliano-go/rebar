# 14 - SelectorFirst: the 3M arm as a cross-encoder, not a generator

**Status:** proxy measured (intent corpus), LME-side test not run. **Promise:** very high for LME.
**Confidence:** medium-high on the proxy, medium on transfer.

## Claim

For LME the binding computation is selection, not generation. Sibling scans measured: gold answer
verbatim in the evidence 46.6%, exact recall of the manufactured pool 51.4%, r@25 under a rule prior
9.8%, EM given present 38.6%. The model can often *have* the answer and not *pick* it. A 3M
cross-encoder that scores (question, evidence, candidate) triples spends all of its capacity on the
comparison, and candidate manufacture is already deterministic.

## Proxy measurement (this cycle)

Intent val corpus, 80 rows, 25 candidates per row (gold + 24 distractors), scored by the frozen arm's
teacher-forced next-byte CE of the candidate given the user text.

| Candidate pool | r@1 | r@5 | mean rank | random mean rank |
|---|---|---|---|---|
| Random distractors | 0.9125 | 0.95 | 2.16 | 13.0 |
| Hard distractors (nearest by string similarity) | **0.8625** | **0.95** | **2.19** | 13.0 |

Absence detection (same rows, the gold removed from the pool): the best candidate CE is 0.046 with the
gold present vs 0.285 without, but pairwise AUC is only **0.6375**, so a CE threshold detects absence
weakly. Abstention needs a better calibrated signal than the raw best score.

Reading: when the arm scores instead of generating, it picks the right answer first 86% of the time even
among confusable candidates. The same hidden states fail at generation (the arm's own next-byte CE is ~9
nats on this data). Selection and generation are different readouts of the same representation, and
selection is the one that works.

## Mechanism

- Encode question + evidence once (prefix cache).
- Score each candidate: pooled bilinear head over `[h_last; mean(h_candidate)]` or the CE readout above.
- Output a ranking; generate only if the top margin is below a threshold.
- Rust: batch candidates through the existing forced-run path; the score is one dot product per
  candidate.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| LME EM | .2617 -> .35-.45 | move toward the 46.6% presence ceiling |
| BFCL | +2-5pp | argument selection among schema-valid values |
| decode cost | -30% to -60% | scoring K short candidates is cheaper than generating one |
| parameters | 0 to +32k | the CE readout needs no head; a trained margin head is small |

## Falsifiable predictions

1. On saved LME rows, cross-encoder r@25 >= 0.25 (rule prior 0.098) and r@5 >= 0.15.
2. LME EM improves >=3pp over the shipped arm at equal evidence.
3. Hard-negative r@1 stays >= 0.6 on LME (the proxy's 0.86 is optimistic because intent targets differ
   by tool, not just by value).
4. A margin threshold abstains on the absent-gold rows with precision >= 0.6; if AUC stays near 0.64 this
   fails and abstention must come from the verifier organ instead.

Kill: r@25 < 0.15, or EM gain < 1pp.

## Why not incremental

It changes what the network computes - a score over a candidate set instead of a byte - and it targets the
measured wall (ranking 9.8% vs recall 51.4%) rather than a wiring detail.

## Next novel mechanism: Selector-as-Critic self-training (18)

The selector is already a better judge than the generator is a producer (r@1 0.86 vs generation CE ~9).
Use it as the critic in a best-of-N self-training loop: sample N targets from the arm, rank them with the
selector, fine-tune the generator on the winner. This is STaR/rejection-sampling with the *same* 3M model
as both policy and critic - no larger teacher, no benchmark data. Falsifiable: intent exact match after
one round improves >=5pp over the base; the gain disappears if the selector's ranking is randomized
(control). Risk: self-training collapses to the selector's bias; keep a held-out exact-match gate.
