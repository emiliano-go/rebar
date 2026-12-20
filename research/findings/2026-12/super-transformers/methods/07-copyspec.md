# 07 - CopySpec: n-gram-drafted speculative decoding with no draft model

**Status:** measured, negative upper bound. **Evidence:** local acceptance probe (`probe_copy.py`) crossed
with super-decode's negative CPU speculation result. **Promise:** low. **Confidence:** high that it loses.

## Measurement (this scan)

On 6,967 bytes of docs, code and template sentences, the exact copy candidate predicts the next byte with
precision 0.39 (n=2), 0.58 (n=3), 0.70 (n=4), and the *chained* draft - the number of bytes accepted per
verification when the draft is extended greedily - averages only **0.47 / 0.44 / 0.31** bytes for n=2/3/4.
This is an upper bound on target acceptance because it compares the draft with the true continuation, not
with the model's own prediction. One verification forward costs about one normal forward, so <1 accepted
byte per verify is a loss before any implementation detail.

## Claim

The copy path already computes, exactly and for free, the byte that followed the last occurrence of each
n-gram. That is a draft distribution with zero parameters and zero extra forwards. Draft 2-4 bytes from it
and verify them in one target forward; accept the longest matching prefix.

## Mechanism

- At position t, compute `copy_candidates(ids, n)` for n = 2..6 (already implemented in `model/carry.py`).
- Draft: take the candidate from the longest matching n-gram, then re-apply on the extended draft to get
  the next byte, up to `m = 4` bytes.
- Verify: one forward over the m drafted bytes; accept the prefix where the target's greedy byte matches
  the draft; on mismatch, roll back the KV entries (the speculative verification path in `decoder-rs` is
  already implemented and parity-tested but disabled).
- No draft model, no extra parameters, no extra forward.

## Novelty versus prior work

- LoopMax (2612.11533) drafts from the target's own shallow recurrence; EAGLE/Medusa use trained draft heads;
  prompt-lookup drafts from the prompt. Here the drafter is the exact n-gram copy machinery the model
  already owns, and the verifier is the same forward that would have run anyway.
- Super-decode cross-reference: its finding 03 ("regime-gated speculation") and conclusion 2 ("row packing
  and speculation are substitutes") predict this only wins before row packing, and the repo's earlier CPU
  prompt-lookup measurement was 0.43-0.52x. That is the honest prior.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| decode bytes/s | **<1.0x** (measured upper bound 0.47 accepted bytes/verify) | a verify forward is only worth it above ~1 accepted byte |
| prefill | neutral | not applicable |
| quality | exactly 0 change | verification is exact |
| parameters | 0 | reuses the copy path |

## Falsifiable predictions

1. On tool-intent text, the true next byte is in the copy candidate set for n=3 at a rate >=0.6: **measured 0.37
   hit rate, 0.58 precision, 0.44 chained acceptance - fails.**
2. End-to-end CPU decode >=1.3x before row packing and <1.1x after (the substitution prediction).
3. Acceptance is higher on argument/copy spans (names, numbers) than on free-form template bytes; a span-level
   gate could still salvage it, but the aggregate is already below break-even.

## Implementation sketch

- Python: measurement only (acceptance, draft length distribution).
- Rust: enable the existing speculative path; the draft is a small function over the band buffer; rollback
  already exists. No new weights.

## Risks

- Verification costs a full forward even when nothing is accepted; at 5.6k bytes/s the target forward is the expensive unit.
- The grammar FSM may reject drafts early, reducing useful draft length.
- Already-covered ground in super-decode, and now locally negative: do not assign unless a span-restricted
  variant is proposed.
