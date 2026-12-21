# Cycle 23: contrastive decoding with a byte unigram amateur (kill), Lean shift invariance

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 contrastive/prior-correction decoding queries under the six-month window: corpus **3058 -> 3140**.
Semantic Scholar follow on 2612.20456: 34 arXiv references, 28 new: corpus **3140 -> 3168**.
`papers-read.md` regenerated (3168 rows, 41 full-text).

## 2. Hypothesis: contrastive decoding against a byte unigram sharpens the argmax

**Mechanism.** `score(b) = log p_model(b) - alpha * log p_unigram(b)`, amateur estimated on intent train
text, greedy decode on 40 intent val rows.

**Pre-registered:** pass if exact match improves >= 5 points over alpha = 0; kill if < 2.

**Result: KILL** (`probe_cd.py`, exit 0):

| alpha | EM |
|---|---|
| 0.0 | .625 |
| 0.25 | .625 |
| 0.5 | .600 |
| 1.0 | .450 |

A unigram amateur is nearly uniform over the bytes that matter, so subtracting it is close to a constant
shift of the logits: the ranking is unchanged at low alpha and distorted at high alpha. This is the same
reason the NgramMix calibration gain (cycle 10) never changed an argmax.

## 3. Lean validation

`research/proofs/super-transformers/18_contrast.lean`: `~/.elan/bin/lean 18_contrast.lean` ->
**exit 0** (core Lean, no Mathlib).

- `sub_const_le` / `sub_const_lt`: subtracting a common constant preserves both weak and strict order.
- `sub_const_eq`: equal scores stay equal after a common shift, so a uniform amateur cannot even break ties.

## 4. Measured / modelled / open

**Measured:** corpus 3168; EM .625 / .625 / .600 / .450 at alpha 0 / .25 / .5 / 1; Lean 18 exit 0.

**Modelled:** with the amateur near-uniform, contrastive decoding is a no-op until it is harmful; a
non-uniform amateur (e.g., the model on a degraded context) is the only untested form.

**Open:** contrastive decoding with a strong amateur (degraded-context model) - not tested here;
BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).

## 5. Where the line stands after 23 cycles

Every mechanism that re-wires or re-scores inside the 3M network has come back null or negative except:
conv stem (-1.64% PPL), RoPE 64-pair budget (-0.54%), CopySpec (1.23x, regime-dependent), grammar
masking (free validity) and the selector's ranking ability (r@1 .86-.91 on the proxy, LME side blocked).
The measured large effects in this project are at the interface - organs, harness, output space - not in
the transformer.
