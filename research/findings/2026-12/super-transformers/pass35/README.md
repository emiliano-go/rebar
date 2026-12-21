# Cycle 35: probe as an auxiliary training loss (kill, -2.5 points), Lean aux trade-off

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 auxiliary-loss/probing queries under the six-month window: corpus **4389 -> 4518**. Citation follow was
attempted on 2612.08990 (already followed, 0 new) and 2612.30695 (S2 404, not indexed), so no new cited
works this cycle; the fresh-query growth is recorded in `papers-read.md` (4518 rows, 41 full-text).

## 2. Hypothesis: the family probe is a useful auxiliary training loss

**Mechanism.** Two fine-tunes of the shipped 3M arm on 120 intent rows, same seed/steps/lr (5e-5, 120
steps, wd 0.01): `ce` = next-byte CE only; `aux` = CE + 0.5 x CE(14-way family probe on the last hidden,
trained jointly). Greedy exact match on 40 held-out rows every 30 steps, best checkpoint kept.

**Pre-registered:** aux must beat ce by >= 3 EM points; otherwise the probe is not a training signal.

**Result: KILL** (`probe_aux_family.py`, exit 0):

| Arm | Best EM | Trajectory (step 30/60/90/120) |
|---|---|---|
| CE only | **.400** | .275 / .400 / .300 / .325 |
| CE + 0.5 family | **.375** | .375 / .350 / .200 / .200 |
| Delta | **-2.5 points** | - |

Both arms are far below the un-finetuned .625 (fine-tuning at this budget hurts, consistently with
cycles 9, 11 and 23), and the auxiliary loss does not help: it adds a competing gradient that costs 2.5
points. The probe is a good readout of the representation but not a good training objective.

## 3. Lean validation

`research/proofs/super-transformers/30_aux.lean`: `~/.elan/bin/lean 30_aux.lean` -> **exit 0**
(core Lean, no Mathlib).

- `ce_le_total`: the auxiliary term never lowers the total loss below the CE.
- `aux_tradeoff`: an explicit two-point counterexample where the total-loss minimizer has the *worse* CE
  (ce 0/aux 10 vs ce 1/aux 0 at lambda 1) - the trade-off the measurement tested.

## 4. Measured / modelled / open

**Measured:** corpus 4518; best EM .400 (ce) vs .375 (aux); delta -2.5 points; Lean 30 exit 0.

**Modelled:** the probe consumes information the decoder needs (the family is derivable from the target bytes), so its gradient competes rather than complements at 3M.

**Open:** a much smaller auxiliary weight or a probe on a detached hidden state (no gradient into the trunk); SelectorFirst LME-side (blocked).
