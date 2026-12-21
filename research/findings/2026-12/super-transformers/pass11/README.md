# Cycle 11: STaR re-test (3 seeds, correct prefix), Lean best-of-N bound, recent ingestion

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + citation follow)

4 self-training/rejection-sampling queries under the six-month window: corpus **1766 -> 1901**.
`papers-read.md` regenerated. Citation-follow records from cycle 9 remain in the corpus.

## 2. STaR re-test with the correct control prefix

Cycle 10 retracted the earlier no-bootstrap conclusion because that probe encoded EOT as bytes `[0, 1]`
instead of id 256. This is the substantive re-test.

**Setup** (`probe_star2.py`, exit 0): 3 seeds; 50 intent train rows per seed; N = 3 sampled
continuations per row (temperature 0.8, max 24 bytes, real prompt `[256] text "\\ntool> "`); the selector
(teacher-forced CE) picks the winner; two arms are fine-tuned for 120 steps (AdamW, lr 5e-5, wd 0.01,
grad clip 1.0) - one on the selector's winner, one on a random sample (the pre-registered control);
exact match is measured by greedy decode on 40 held-out val rows.

**Pre-registered:** pass if the selector arm gains >= 5 EM points and >= 2 points over the control; kill
below 2.

| Arm | EM change (mean over 3 seeds) | sd | Per seed |
|---|---|---|---|
| Selector winner fine-tune | **-5.0 points** | 0.0 | .125 / .125 / .125 (base .175) |
| Random-sample fine-tune (control) | -10.8 points | 5.2 | .025 / .125 / .050 |
| Selector minus control | **+5.8 points** | - | - |

**Verdict: KILL as a gain mechanism.** The primary prediction (+5 points absolute) fails with the
opposite sign: 120 supervised steps on the critic's own winner already cost 5 EM points. The critic is
better than chance at choosing (+5.8 over random), but at this scale any fine-tuning step moves the
policy away from its greedy behavior faster than the better sample helps.

Caveats: `MAX_NEW = 24` truncates long targets, so absolute EM is lower than the .625 measured in the
decode probe with 32 bytes; all arms share the truncation, so the deltas are comparable. One seed's
random arm tied the selector arm.

## 3. Lean validation

`research/proofs/super-transformers/07_star_bound.lean`: `~/.elan/bin/lean 07_star_bound.lean` ->
**exit 0** (core Lean, no Mathlib).

- `selector_le_oracle`: any selector's pick is at most the oracle best-of-N score - no critic can beat
  best-of-N.
- `no_gain_at_oracle`: if every candidate is already at most the greedy value, best-of-N cannot raise the
  score, so the self-training gain is zero.

That bound is exactly what the measurement shows: the selector can only choose among what was sampled,
and fine-tuning on that choice does not add capability.

## 4. External result recorded (not run here)

BlockRefine follow-up (merged by the owning test agent): committed-byte accuracy at B=16 is 8.30/8.89/8.59%
(R1, 1k/4k/ss4k), 8.01/8.69/8.69 (R2), 7.81/9.28/8.40 (R4) against AR greedy 4.00% and AR teacher-forced
17.97%; 4x training moves < 1pp at R1/R2; FSM-constrained commit is 19/19 valid but replaces 12.4-13.3 of
16 bytes; scheduled sampling gives no free-running gain and oracle-prefix accuracy halves, so exposure
bias is not the bottleneck; the honest AR comparison puts the block ahead by ~3.4pp on its own prefix.

## 5. Measured / modelled / open

**Measured:** corpus 1901; STaR selector -5.0 points (sd 0), random -10.8 (sd 5.2), selector - random
+5.8; Lean 07 exit 0.

**Modelled:** best-of-N is an upper bound on any critic-driven self-training, and the fine-tuning drift
dominates it at 3M.

**Open:** whether a much smaller learning rate or a rank-limited adapter changes the drift/gain balance
(but LoRA also failed in cycle 9); BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
