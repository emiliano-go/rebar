# 10 - Qualified speculation: branch instead of reject when the verifier margin is small

**Second pass. Rank 1 of the new set. Expected: +20-40% accepted bytes per verify sweep at exact parity.**

## Claim
Speculative decoding treats verification as accept/reject. The memory findings argue that answer formation is a four-act policy (answer, update, qualify, abstain), and the same applies to a verifier: when the margin between the top two continuations is small but the grammar allows both, the right act is *qualify* - expand a two-wide branch, commit the primary, keep the alternative as a qualified draft - rather than rejecting the whole suffix after the first mismatch.

## Cross-domain evidence
- `super-memory` AAP: `qualify` returns a structured object (primary, conditions, alternatives, confidence); the action simulation shows four-act utility .24-.45 vs -.04-.31 forced when conflicts are real, but forced answering wins when they are not.
- `cross-domain` finding 04 (verifier-guided fusion) and pattern 3: a verifier helps only while its error is below the crossover; calibrate it.
- super-decode 04 (branch-tree grammar verify): the grammar frontier supplies the candidate set and the tree verifies all of it exactly.
- super-decode 03 (regime-gated speculation): band-major verify is the precondition; Nightjar (2512.22420) shows speculation flips sign with load.
- RegLUT (2612.08817): for a small model, speculation was slower (0.41-0.62x) - the cost of wasted verify rows is real.
- Local specbench: prompt-lookup k=8 gives 0.52x; verify chunks only amortize at >=64.

## New conclusion
The accept/reject binary is the reason speculation loses at low acceptance: one wrong draft discards all later correct rows. A margin-triggered *qualify* act keeps the alternative alive at the cost of one extra row and converts a rejection into a branch commit. This is distinct from multi-candidate speculation (2409.10644) because the branch is triggered by calibrated verifier margin, not by a fixed candidate set, and distinct from AAP because the action is applied to a decode step, not a memory answer.

## Novelty vs prior work
Multi-candidate speculative decoding (2409.10644) verifies a fixed candidate set; GaaD (2611.28349) fills the draft with grammar-forced tokens; AAP decides answer acts over a memory support graph. None applies a margin-triggered qualify act to the verifier's reject decision while retaining the alternative KV path.

## Mechanism
After the verify forward, compute `margin = p1 - p2` at the first mismatch position. If `margin < tau` and both bytes are grammar-allowed, run a depth-1 tree with both children (2 rows), commit the primary, store the alternative with its KV handle for the next step. If `margin >= tau`, standard reject. Gate on acceptance calibration: enable only if the observed branch-accept rate exceeds the extra-row cost.

## Expected effects
- Accepted bytes per sweep +20-40% at the same exact output, if trigger rate is 10-30%.
- Verify compute +1 row per trigger; net win while bandwidth-bound (finding 03's gate).
- CPU/RSS unchanged except one retained KV row per qualified branch.

## Falsifiable predictions
1. At `tau` chosen on held-out prompts, qualified speculation accepts >=1 more byte than greedy reject in >=30% of triggered cases.
2. Output is byte-identical to sequential decoding on the battery.
3. If verifier margin is uncalibrated (reliability diagram slope far from 1), the gain disappears or reverses; calibrate first.
4. After row packing makes the step compute-bound, the extra branch row costs more than it saves - the same substitute relation as finding 03.

## Implementation sketch and risks
Margin computation from verify logits, grammar check on the two children, one retained KV handle, a commit rule. Risks: margin is not a calibrated probability; retaining an alternative complicates KV refcounts; branch rows inflate the batch; a wrong commit is a correctness bug, so gate on exact parity.
