# Experiments

## Prototype: suppress vs add on saved wrong rows

**Purpose.** Test the subtraction hypothesis where Rebar can run it without a model: on rows whose cited evidence contains the answer but the emitted value is wrong.

**Design.**

1. Select the rows where gold is in the cited evidence but the answer is wrong (from the 241-row evidence probe).
2. Identify the distractor source: the record that supplied the emitted value and is not in the gold session.
3. Arm A (add): append one span from the gold session to the evidence package and re-run the deterministic answer path.
4. Arm B (suppress): mask the distractor record and re-run.
5. Arm C (both): mask the distractor and add the gold span.

**Metrics.** Accuracy per arm; how often the answer flips to a gold-compatible value; token cost; cases where suppression removes the only answer.

**Controls.** Random suppression of a non-gold record; random added span; the unchanged baseline.

**Leakage.** Gold is used only to score and to pick the diagnostic subset, not to build the arms; the added span is selected from the gold session by retrieval rank, not by gold match.

**Falsifiable prediction.** Arm B > Arm A and Arm C >= Arm B, matching DGMA's dilution result. If Arm A wins, Rebar's reader can use a correct added span and the repair path should be additive.

## Prototype: route-complete revocation audit

**Purpose.** Check that a revoked record cannot be reconstructed from Rebar's derived stores.

**Design.**

1. Pick 20 facts with multiple derived records (imprint, merge, summary, cached answer).
2. Revoke one fact with the current delete path.
3. Try to reconstruct it by: retrieval over raw text, retrieval over summaries, the merged record, and a candidate answer from the fused pool.
4. Report reconstruction routes still alive.

**Metrics.** Route coverage (0 alive is a pass), collateral damage (did revocation remove unrelated facts?).

**Controls.** A no-op revocation; a single-record delete.

**Falsifiable prediction.** The current delete path leaves at least one route alive for most facts (as Uproot found), and route-complete revocation costs more records but passes. If the current path already passes, the finding is about read-time suppression only.
