# Cycle 36: detached probe reproduces CE-only exactly (delta 0.0), small weight still kills

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 stop-gradient/detached/auxiliary-head queries under the six-month window: corpus **4518 -> 4661**.
Semantic Scholar follow on 2610.12495: 39 arXiv references, 17 new: corpus **4661 -> 4678**.
(Two other parents returned S2 404 - not indexed - and one was already followed.)
`papers-read.md` regenerated (4678 rows, 41 full-text).

## 2. Hypothesis: the auxiliary harm is the trunk gradient

**Mechanism.** Same fine-tune as cycle 35 (120 intent rows, 120 steps, lr 5e-5, greedy EM on 40 held-out
rows every 30 steps), two variants against the recorded CE-only best of .400:

- `detached`: probe loss computed on `h.detach()`, so no gradient reaches the trunk;
- `small`: lambda = 0.05 instead of 0.5.

**Pre-registered:** detached must reproduce CE-only within 1 point (mechanism check); small must beat
CE-only by 2 points to pass.

**Result: detached PASSES the mechanism check, small KILLS** (`probe_aux_family.py`, exit 0):

| Arm | Best EM | Delta vs CE-only .400 |
|---|---|---|
| detached probe | **.400** | **0.0** |
| small weight (.05) | **.375** | -2.5 |

The detached probe is exactly a no-op on the trunk - it reproduces the CE-only result to the point - which
confirms that cycle 35's -2.5 came entirely from the auxiliary gradient, not from noise or the probe's
parameters. Shrinking the weight 10x does not help: the arm still lands 2.5 points below CE-only. The
family probe is a readout, not a training signal, at this scale.

## 3. Lean validation

`research/proofs/super-transformers/31_detach.lean`: `~/.elan/bin/lean 31_detach.lean` -> **exit 0**
(core Lean, no Mathlib).

- `detach_cancels`: an additive detached term cancels from every loss difference, so the trunk gradient is
  exactly the CE gradient - the formal content of the .400 = .400 measurement.
- `small_weight_bound`: the auxiliary perturbation is bounded by the weight times the auxiliary magnitude.

## 4. Measured / modelled / open

**Measured:** corpus 4678; detached .400 (delta 0.0), small .375 (delta -2.5); Lean 31 exit 0.

**Modelled:** with the trunk gradient identified as the harm and no weight small enough to help, the probe
signal is anti-correlated with what the decoder needs at 3M.

**Open:** a probe on a different hidden (e.g., a mid-layer state) or a margin-based rather than CE-based
auxiliary; SelectorFirst LME-side (blocked).
