# 21 - Decorrelated binding protocol: the set head does not bind held-out synonyms

**Claim.** Once the three leaks of the voided set-pointer probe are removed -
balanced mention counts, permutation as training augmentation, and held-out
entity pairs - the head fails. Permuted-test set F1 is **.3217**, below the
pre-registered kill line of .45 and below the select-all baseline of .40. The
earlier .8978/.8601 results were not evidence of semantic operand binding.

**Why this is the right protocol.** The voided probe trained and tested on the
same entity pairs, so a head could memorize the pair table; it kept the same
mention-count distribution, so density was informative; and it trained only on
canonical order, so position could be learned. The decorrelated protocol fixes
all three at once:

1. **Balanced counts:** every entity appears exactly twice, so mention density
   is identical across target and distractors.
2. **Permutation augmentation:** every training example is seen in canonical
   and entity-permuted form, so position cannot be learned.
3. **Held-out pairs:** six entity pairs appear only in test, so the synonym
   mapping cannot be memorized.

**Pre-registered (stated before the run).**
- Survive if permuted-test set F1 >= .60.
- Kill if permuted-test set F1 < .45.
- Otherwise inconclusive.
- Baselines on the same rows: select-all F1 = .40, first-two F1 = .40, random
  expected F1 ~ .20.

**Measured.**

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python set_pointer_decorrelated.py
# exit 0, 148.6 s, one torch thread
```

| Quantity | Value |
|---|---|
| tasks | 300 (240 train / 60 test), held-out pairs |
| head | bilinear, 32,768 params, layer L7, frozen backbone |
| threshold | .05 (tuned on train by set F1) |
| original test | precision .2674, recall .3833, F1 **.3151**, count exact .10 |
| permuted test | precision .2771, recall .3833, F1 **.3217**, count exact .1167 |
| select-all baseline | F1 .40 |
| first-two baseline | F1 .40 |
| random expected | F1 ~.20 |

The kill line is crossed: .3217 < .45. The head is worse than selecting every
mention, on both views. It cannot identify the asked entity's mentions when the
synonym pair was not seen in training.

**What this closes.** The pointer-cardinality branch is closed as a *semantic
binding* mechanism. It does not close the possibility of a lexical binder (where
question and memory share the word) or a much larger model that knows the
synonyms. It does close the claim that a 32k bilinear head over the 3.08M arm's
frozen states binds held-out synonym operands.

**What is still open.**
- Lexical held-out binding (same word in question and memory) was not run. It
  would test identity binding without the synonym-knowledge confound.
- The pairwise shortlist reranker (parent job `ac7b7cb7`) is the live LME
  selection lever; its output is not yet in the reranker worktree.
- A set head trained on a larger synonym corpus could learn the relation, but
  that is training-time knowledge, not a readout of the frozen arm.

**Residual.**
- N=300, 60 test rows: the F1 95% interval is wide (roughly .20-.44), but the
  kill line .45 is outside it.
- One layer, one query position, one head family.
- The permutation keeps sentence lengths and the `the <word>` pattern; with
  balanced counts those cannot distinguish target from distractor, but a
  word-frequency prior could still contribute.
- The held-out synonym pairs may simply be unknown to a 3M byte model; this is
  a statement about the arm's semantic knowledge as much as about the head.
