# Cycle 5: methodology, the measured bottleneck, and ExactSpan Selector

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product edits, no main edits, no restarts. Every entry is tagged **measured**,
**modelled** or **open**.

## 1. The bottleneck, and why existing methods fail there

**The bottleneck is selection, not generation** (**measured**, sibling scans plus this scan):

| LME quantity | Value |
|---|---|
| Exact recall of the manufactured candidate pool | .514 |
| r@25 under a rule prior | .098 |
| Gold answer verbatim in the evidence | .466 |
| EM given the gold string is present | .386 |
| EM given present, multi-session | .182 |

The model can *have* the answer and not *pick* it, by a factor of five. BFCL has the same shape: multi-turn
is 26/800 and the loss is the joint prefix (turn 0 exact 38/200, turns 0-1 exact 4/200), while an oracle
prefix reaches 4.5/33.5/59/77/93.5% for k = 0..5 exact turns.

Why the methods tried so far fail at that bottleneck:

1. **Capacity re-wiring inside the 3M network is null** (**measured**, 7 of 8 first-pass candidates):
   loops -0.08..+0.03% PPL; SGAT pool cosine 0.665 vs 0.842; FFN profile sign reversed; RoPE reallocation
   worse than uniform; conv stem -1.64% PPL mostly recalibration.
2. **Learned localization does not transfer** (**measured**, SchemaSpanDecode 15): pointer top-1 94.9% on
   intent falls to **11.57%** on BFCL; span length accuracy 0%; the intent template trie falls back on
   48.7% of BFCL bytes.
3. **Learned generation does not transfer** (**measured**, 15): the head-driven argument EM is **0/20**
   against a .900 baseline.
4. **Proxy rankings overestimate transfer** (**measured**, this scan): a 32k pointer head ranks hard
   negatives at r@1 .8625 on intent, and the same kind of head is at .116 on BFCL. Intent proxies are
   upper bounds, not estimates, and should be used only to kill or to size a mechanism, never to claim
   transfer.

## 2. The clue: what has actually transferred

Only deterministic, non-learned mechanisms have transferred across domains (**measured**):

| Mechanism | Where it transferred | Number |
|---|---|---|
| Exact n-gram copy drafting | real intent traces (CopySpec) | acceptance .73-.91, 1.12-1.23x, byte-exact parity |
| Schema-derived grammar alphabet | BFCL | fallback **8.71%** (schema+prompt) vs 48.74% (intent trie) |
| Learned pointer / length heads | BFCL | 11.57% top-1, 0% length |

The transferable part of every mechanism so far is the exact matching; the learned part is what fails.

## 3. Next mechanism: ExactSpan Selector (19)

**Claim.** Manufacture the candidate spans deterministically, then let the 3M arm only *choose* among
them. Localization becomes non-parametric and transfers by construction; the learned function shrinks
from "point into 64 positions" to "pick one of ~5-20 spans".

**Mechanism.**

1. The schema-derived FSM already emits the literal prefix of each slot (15's validated alphabet).
2. At a slot, manufacture spans: every distinct substring of the user's bytes that (a) matches the slot's
   type (digits, date/time shapes, quoted run, identifier run, capitalized run) or (b) follows an anchor
   literal of the slot. Deduplicate, cap at 20.
3. Score each span with the arm's teacher-forced CE of the span given the prompt+decoded prefix (no new
   head, no pointer weights).
4. Emit the argmax under the grammar; byte fallback only if the set is empty.

**Novelty versus specific prior work.**

- Versus 15 SchemaSpanDecode: there the pointer *localizes* among positions and failed at 11.57%; here
  localization is exact matching and the model only ranks a small set.
- Versus 09 SpanDecode: no learned template trie (which fell back on 48.7%).
- Versus the repo's hybrid slot repair: that re-picks a span post hoc by proximity to the model's value,
  with no scoring model; this is a scored selection over a manufactured set.
- Versus the copy gate: that verifies groundedness after generation; this is the generator.

**Falsifiable massive-gain prediction and kill criterion (stated before testing).**

- P1: the correct span is in the manufactured set for >=80% of BFCL argument slots (evidence in favour:
  schema+prompt byte fallback was only 8.71%, so ~91% of bytes are coverable; on intent val, value words
  are verbatim in the text 63.5% of the time - **measured** here).
- P2: the CE scorer picks the correct span at >=55% (vs the 11.57% pointer).
- P3: official BFCL argument score improves >=3pp over the shipped arm.
- Kill: span-in-set < 50%, or scorer top-1 < 25%. The first is measurable with no model at all.

**Why not incremental.** It moves the learned function from localization to choice - the only part of the
pipeline that has not already failed to transfer - and it reduces the parameter count of the span path to
zero.

## 4. Running in this cycle

**Incoming test results used here (measured, from the delegated tests):**

- **SpanDecode 09: killed.** Pointer head 94.30/99.64 reproduces; 100% template cover with 2,005 4-grams;
  the trained head reaches pointer 94.78/99.64 but type 86.37%, length 29.41%; BFCL argument EM **0/20**
  against a 90% baseline; oracle fallback 48.4% (intent trie) / 45.5% (prompt) against the <5%
  prediction; LME zero/limited. A domain-conditioned trie/head is a new candidate, not validation.
- **SchemaSpanDecode 15: partial.** Schema alphabet passes the fallback criterion (8.71% vs 48.74%), but
  the pointer/length heads do not transfer (11.57% top-1, 0% length) and head-driven argument EM is 0/20
  vs .900. Keep the alphabet for the FSM; EM is blocked on the heads.

This is why ExactSpan (19) removes both failing learned parts: no pointer localization (exact matching
does it) and no length head (span ends are set-constructed). Its remaining learned part is the CE
scorer, and P2 is explicitly the risky one.

ContrastiveSelector (**open**, running): InfoNCE fine-tune of the 3M arm as a reranker over 25-candidate
hard-negative sets, 50 train rows, 30 held-out rows, 120 steps, tau 0.5, AdamW 1e-4. Success criterion set
in advance: held-out hard-negative r@1 > .90 and absence AUC > .75; kill if r@1 does not improve.

## 5. Status by category

## 6. ExactSpan probe results (P1 and P2), and ContrastiveSelector

**P1 - span-in-set, no model (kill < 50%): PASS.** BFCL v3 simple gold argument slots, exact
case-insensitive or typed match against the user text: **810/1143 = 70.9%**. By type: string .836,
integer .825, float .266, boolean .000, array .077, dict .000. The scalar slots are manufacturable;
booleans (gold is Python `True`/`False`, text says "yes"/"true" or nothing) and arrays/dicts are not yet.
`probe_exactspan_p1.py`, exit 0.

**P2 - CE scorer top-1 (kill < 25%, target >= 55%): SURVIVES THE KILL, MISSES THE TARGET.** Numeric slots
on simple rows, candidates = every number substring of the text (<= 20), prompt = user text + function.arg
prefix: **top-1 .392, top-3 .934, n = 227**. `probe_exactspan_p2.py`, exit 0. Single-shot selection is
weak, but the right span is in the top 3 almost always, so a backtracking or 3-way branch decode is the
natural next form - P3 (BFCL argument >= +3pp) is **not yet justified** under the pre-registered rule
top-1 >= 55%.

**ContrastiveSelector: KILL.** InfoNCE fine-tune (50 rows, 25 hard candidates, 120 steps, tau .5, AdamW
1e-4, all parameters): held-out r@1 **.90 -> .10**, r@5 .967 -> .40, mean rank 1.23 -> 8.03, absence AUC
.533 -> .000; the training loss oscillated 1.97 -> 0.009 -> 3.48 -> 8.66. Full-model contrastive
fine-tuning at this budget destroys the arm. A frozen-trunk variant with a small trained scorer is the
only rescue worth trying, and it is a different mechanism (`probe_selector_ft.py`, exit 0).

**Measured:** bottleneck asymmetry (recall .514 vs r@25 .098); null capacity re-wiring; pointer non-transfer
(94.9% -> 11.57%); schema alphabet transfer (8.71% fallback); proxy inflation (.8625 intent vs .116 BFCL);
exact-copy transfer (.73-.91 acceptance); value-word exact coverage 63.5% on intent.

**Modelled:** ExactSpan's P1-P3 above; the contrastive selector's effect on absence AUC.

**Open:** ContrastiveSelector rescue (frozen trunk + small head); ExactSpan top-3 branch decode; 15's pointer/length heads (blocked);
16 BlockRefine; 17 PrefixLedger; SelectorFirst LME-side (blocked on saved rows). 09 is **closed** (killed).
