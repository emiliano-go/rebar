# Decorrelated readings, not more candidates

## Claim

A memory system that fails silently cannot be repaired by looking at the same
reading twice. The useful label-free signal is *agreement between readings that
fail differently*: structured facts, raw turns and whole sessions err on
different cases. Agreement certifies low risk, joint failure certifies high
risk, and repair is spent only where the readings disagree. Adding more
candidates from one reading is not a second opinion.

## Mechanism

- A check is informative exactly when its outcome differs between wrong and
  right answers, measured by the likelihood ratio
  `Lambda(w) = P(w | err) / P(w | not err)`; the admissible band is outside
  `[0.5, 2]` (DGMA).
- Introspective signals (self-agreement, confidence, entropy) sit near
  `Lambda = 1`; two copies of one view agree on wrong answers almost as often as
  on right ones (86% vs 92%) (DGMA).
- Heterogeneous representations of one frozen store manufacture the separation:
  fact view vs turn view vs session view. Error went from 14.5% under agreement
  to 70.9% under joint failure (DGMA).
- Repair must be gated by a verifier with a precondition that is causally
  upstream of the intervention (date cited, entity present, coverage). A repair
  that cannot show the precondition afterwards is discarded (DGMA).
- The same decomposition appears inside the reader: encoding fidelity,
  allocation of influence, and supervision resolution are non-substitutable.
  With stored states unchanged, allocation control moved LongMemEval 31.2 ->
  38.4 (EASE-KV).
- Reading and using evidence are separable skills; training them with separate
  objectives (SFT for reading, preference/RL for use) beats joint training
  (MemRU).
- Entropy-based selection is an anti-signal on misleading passages: a
  confidently wrong answer has *lower* entropy. A learned prompt polarizer cut
  misleading reads from 30.3% to 26.0% (LODESTAR).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2612.21999 DGMA | LoCoMo error 14.5% (agree) / 70.9% (joint failure); 72.6 -> 80.3 at 22.6k tokens (+1.8 reader stabilization, +5.9 gated layer); 80.5 after pruned triggers; LongMemEval +5.8 unchanged; improves six other readers; all label-free store edits lose 3.5-3.9 at full scale. |
| 2611.11299 EASE-KV | Causal vs block-diagonal encoding +25.0 compositional accuracy; evidence-guided allocation 31.2 -> 38.4 LME with unchanged KV states; temporal-conflict recency recovers 19.5 of the 20.9-point text-latent gap; binary correctness gives reward contrast in 53.0% of groups vs 73.6% shaped. |
| 2611.33687 MemRU | Read SFT then Use GRPO; the 8B model generalizes to three unseen memory systems and outperforms Qwen3-VL-32B, approaching GPT-5-mini. |
| 2608.11922 LODESTAR | Lowest-entropy selection F1 .4769 -> .5148; polarizer .5339, macro EM .4136; misleading-passage reads 26.0% vs 30.3%. |
| 2610.13821 | Learned selector: TriviaQA coverage 20.2 -> 30.9, pooled error 23.0 -> 14.5; NQ-Open still worse than always abstaining. |
| Local probe (120-case sample) | Local judge `Lambda = 0.02` (precision 43/44 = .977, recall 43/59 = .729); session coverage `Lambda = 0.85` (flat); candidate-set agreement `Lambda = 1.07` (flat); fused-answer verified `Lambda = 0.81` (flat). |
| Local probe (120-case sample) | Error by local judge x coverage: yes/yes 2.8% (n=36), yes/no 0% (n=8), no/yes 75.9% (n=54), no/no 86.4% (n=22). |

## Recurring pattern and effect sizes

- Multi-view gating: +5 to +8 points on memory QA, without training or store
  writes (DGMA +5.9 LoCoMo from the gate, +5.8 LME).
- Allocation alone: +7.2 points (EASE-KV).
- Read/use split: an 8B model beating a 32B one on unseen memory systems
  (MemRU).
- Rebar's own candidate set is *not* decorrelated: `Lambda = 1.07`, while the
  answer-level judge is `Lambda = 0.02` and coverage is flat at `0.85`.

## Contradictions and limits

- Agreement is not truth: the agree tier still carries 14.5% error, the
  shared-failure mass. It is a risk stratifier, not a verifier.
- DGMA's gains depend on a verifier and a citation-constrained reader; without
  that, arbitration can flip correct answers (ungated debate flips up to 14%).
- EASE-KV's allocation gain is a diagnostic oracle, not a deployable policy;
  learned allocation showed limited transfer over the evidence-guided
  reference.
- The local probe uses one independent judge, 120 cases, and no human
  adjudication; the candidate features are read from one saved run.

## Transfer to Rebar

**Organ:** a `second_opinion` stage after the deterministic readers. Views are
existing representations, not new candidates: the episodic verbatim span
reader, the structured fact/claim ledger, and the whole-session view. The tier
map is: lock on agreement; on disagreement run a gated repair (re-read the
missing view, re-extract with the demand slot, or arbitrate by cited evidence);
on joint failure abstain unless a grounded rescue exists.

**Expected effect:** the local probe puts 54 of 120 cases in the
covered-but-local-judge-no tier at 75.9% error. Even a 30% rescue rate there is
about +12 points on the sample. The gate protects the 36 agree-tier cases at
2.8% error from being broken.

**Risks:** correlated views (Rebar's current candidates) give no signal; the
repair must be cheaper than the loss it prevents; every action needs a
post-condition or it becomes unverified editing.
