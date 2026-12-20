# 03 - Query-conditioned memory writes: gate what enters fast weights

**Confidence:** medium-high (2 papers with direct ablations + 1 supporting theory paper)
**Promise for Rebar:** high - a cheap deterministic rule that can be added to any memory organ.

## Claim

When a model writes context into a fixed-size memory (fast weights, recurrent state, archive),
uniform write strength is the wrong default: irrelevant chunks are written as strongly as relevant
ones and dilute the memory. Scaling each write by its relevance to the current query - a signal that
can be read for free from the frozen output head - improves long-context QA, and training on
question-first data installs the selectivity. Recency decay is not a substitute.

## Cross-paper evidence

- **Select-TTT (2610.36794)** - In-Place TTT on LongMemEval-S moves Llama-3.1-8B-Instruct only
  33.4% -> 33.6% and *hurts* Qwen3-4B (27.2 -> 25.4) and Llama (39.55 -> 38.90 in another protocol).
  Replacing the uniform schedule with query-conditioned multipliers on the same checkpoint gives
  +3.8 (Llama) and +3.4 (Qwen) over IP-TTT, and +4.0/+1.6 over baseline; LoCoMo reaches 40.42 / 26.19.
  The relevance signal is "the probability mass that a chunk's hidden states assign to the query
  tokens", read from the frozen output head - no supervision, no new parameters.
- **Selective memory (2612.25687)** - An advance question should help selection but off-the-shelf
  models recall *less* when the question precedes the context (RWKV-7 7.2B and Qwen3.5 0.8B).
  LoRA on question-first data reverses this, generalizes beyond the training length and beyond the
  pretrained context window, and makes state writing/erasing/decay depend on question relevance.
  Recall stays above 0.91 through 64 distractors; a hint-reliability mixture around rho=0.3 maximizes
  overall recall; selectivity arises mainly by *suppressing distractor writes*.
- **NoteBank (2610.15715)** - addressing notes with the backbone's own query features is what makes
  question-independent writes readable later; the archive is written before the question is known,
  but the *read* is query-conditioned.
- **SpecDrop (2608.04084)** - a caution from the routing side: category-conditioned routing only beats a matched no-routing control when the partition is aligned with categories (+4.75 CIFAR-100,
  +6.53 ImageNet-1K); on fuzzy language partitions it ties (SlimPajama 45.38 +/- 0.02 PPL vs
  matched-SE +0.10; SuperNI 0.5106 +/- 0.003 ROUGE-L within seed noise).

## Synthesis

Three papers converge: a relevance signal exists in the model's own answer distribution, using it at
*write* time is better than using it at read time alone, and the benefit comes from suppressing
irrelevant writes rather than amplifying relevant ones. But the signal must be trusted: an untrained
model given a question first performs worse, so the gate needs either training or an explicit
reliability calibration (rho).

## Applicability to Rebar

- Rebar's Rust organs can compute the relevance score deterministically from the frozen output head's
  probability mass on query tokens, then set `beta_t = softmax_t(tau * score)` as a write multiplier.
  This is a few lines of deterministic code, not a new learned module.
- For a byte-level model the "query tokens" are byte n-grams; use the query span's bytes.
- Add a reliability knob rho: during training mix hints that are correct with probability rho, so the
  organ learns when to trust the query. rho~0.3 was best in the one paper that swept it.
- Do not use recency as a proxy: my toy experiment (below) shows recency decay is neutral-to-worse
  while relevance gating helps.

## Expected gain / risk

- Gain: +1.5 to +4 points on long-context QA-style tasks over a uniform-write memory at equal state;
  no parameter cost if the score uses the existing head.
- Risk: if the query signal is unreliable, gating can hurt (the untrained question-first result). Must
  be paired with reliability training or a threshold.
- Risk: gains may be task-specific to QA-style retrieval; Select-TTT's own motivation experiment
  shows TTT can be neutral on realistic web QA.

## Open questions
- Does the score need the final head or would an intermediate-layer probe be cheaper/more robust?
- Can a deterministic rule (e.g. cosine between query and chunk hash) capture most of the gain?
  SpecDrop's null on fuzzy partitions suggests routing gains may vanish when the relevance signal is
  noisy - the gate's calibration is the whole game.
