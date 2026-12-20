# 14 - Linear memory supports exact record deletion without replay

**Confidence:** medium (one paper, three linear-attention models + one hybrid)
**Promise for Rebar:** medium - a deterministic "forget" organ is cheap and useful for correcting bad organ writes.

## Claim

In linear attention the state mixes every token, so no part of it belongs to one record; naive subtraction of a saved write misses the record's effect on later tokens. Maintaining a record-free state *alongside* the model while reading - running a copy of the state that skips the record and storing the low-rank difference - makes a single deletion one addition that equals full replay at full rank on purely recurrent models, at ~1.4 ms and up to 739x faster than checkpoint replay.

## Cross-paper evidence

- **Unwrite (2612.04321)** - on Gated DeltaNet 1.3B, in 100 needle contexts where a later sentence gives an earlier key a new value, Gated DeltaNet 1.3B returns the new value in only 32 contexts if the earlier sentence is kept, versus all 100 after replay. Unwrite matches replay on answers on three linear attention models and removes more of the record's effect than attention masking on a hybrid. Single deletion is one addition at full rank on purely recurrent models.
- **NoteBank (2610.15715)** - the complementary positive case: because the archive stores *text*, deletion is trivial (drop the note), while the recurrent state cannot be edited. This is an argument for storing raw spans, not only states.
- **PRECOG (2608.02560)** - state injection is exact and cheap to update *because* the state is position-agnostic; deleting a corpus chunk means replacing its state, not editing a KV cache.

## Synthesis

There is a trade-off between compressibility and editability. A state is compact but hard to edit; a text archive is bulky but trivially editable. Unwrite narrows the gap for states by paying a constant per-deletion cost. For a system with deterministic organs, the cheapest design is to keep the authoritative record in the archive (editable) and treat the state as a cache that can be rebuilt.

## Applicability to Rebar

- If Rebar writes organ results into a recurrent/fast-weight memory, keep the canonical record in the Rust archive and treat the state as a cache; on correction, delete the archive entry and either rebuild the state or apply Unwrite's low-rank subtraction.
- Unwrite's requirement - maintaining a record-free state during reading - costs a second state copy. At 3.08M that may be affordable; at scale it is 2x memory.
- For deterministic organs, deletion is exact by construction: remove the fact from the store. The hard case is only what the *model* has internalized.

## Expected gain / risk

- Gain: correctable memory without retraining; useful for user corrections and for removing poisoned organ writes.
- Risk: 2x state during reading; the low-rank difference is stored per record; the method is validated for answers, not for downstream reasoning.
- Risk: at Rebar's scale a full rebuild from the archive may be cheaper than maintaining the deletion machinery.

## Open questions
- How many deletions before the low-rank differences accumulate error?
- Is a rebuild-from-archive policy simpler and equally accurate for Rebar?
