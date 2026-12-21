# Cycle 28: refinement head with in-block byte conditioning (47.5% vs AR 95.2%, kill), Lean conditioning bound

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 refinement/self-conditioning queries under the six-month window: corpus **3567 -> 3639**. Semantic
Scholar follow on 2612.04520: 23 arXiv references, 17 new: corpus **3639 -> 3656**. `papers-read.md`
regenerated (3656 rows, 41 full-text).

## 2. Hypothesis: in-block byte conditioning closes the parallel-vs-AR gap

**Mechanism.** Extends cycle 27's head: after each round the softmax byte distribution is projected
through the arm's own tied embedding and added back to the position state, so later rounds condition on
the block's own predictions (the BlockDiffuse refinement mechanism). Trained with CE at every round,
60 rows, 300 steps, evaluated on 30 held-out rows by raw top-1 and frontier-committed accuracy.

**Pre-registered:** in-block R=2 must reach >= 55% committed and >= 50% of AR; kill if < 50%.

**Result: KILL** (`probe_block_refine.py`, exit 0):

| Arm | Raw top-1 | Frontier-committed |
|---|---|---|
| Position-only, R=1 | 26.0% | 27.3% |
| Position-only, R=2 | 33.3% | 45.8% |
| In-block conditioning, R=2 | 35.2% | **42.5%** |
| In-block conditioning, R=3 | 38.8% | **47.5%** |
| AR greedy per byte | 95.2% | - |

In-block conditioning does not beat the position-only head at R=2 (42.5% vs 45.8%, within noise) and only
reaches 47.5% at R=3, below the 50% kill. The gap to AR stays about 2x. Caveat: the head is capacity
limited (64-d, 60 rows, 300 steps); this bounds a minimal refinement, not a fully trained BlockDiffuse.

## 3. Lean validation

`research/proofs/super-transformers/23_conditioning.lean`: `~/.elan/bin/lean 23_conditioning.lean` ->
**exit 0** (core Lean, no Mathlib).

- `snd_mem_of_pair_mem`: the second component of an observed pair is in the marginal support.
- `pair_count_le`: the count of a specific pair is at most the marginal count of its second component -
  conditioning can only redistribute mass inside the marginal support, which is consistent with the
  measured failure of self-conditioning to add much.

## 4. Measured / modelled / open

**Measured:** corpus 3656; in-block R=2 35.2/42.5%, R=3 38.8/47.5%; position-only R=2 33.3/45.8%; AR 95.2%;
Lean 23 exit 0.

**Modelled:** refinement rounds help monotonically (R=1 -> 2 -> 3 on committed accuracy in the
position-only and in-block families) but the head, not the mechanism, is the limit at this size; a wider
head trained on more rows would be needed to test BlockDiffuse's actual ceiling.

**Open:** a capacity-matched refinement head with frontier-commit BPB; SelectorFirst LME-side (blocked).
