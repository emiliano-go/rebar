# Sources for 14-linear-memory-deletion

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.04321 | Unwrite: Deleting Records from Linear Attention Memory without Replay | 2026-12-02 | https://arxiv.org/abs/2612.04321 |
| 2610.15715 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank) | 2026-10-11 | https://arxiv.org/abs/2610.15715 |
| 2608.02560 | Structured Memory for Edge Language Models ... O(1) SSM State Injection (PRECOG) | 2026-08-03 | https://arxiv.org/abs/2608.02560 |

## Exact quoted numbers

**2612.04321 Unwrite**
- Abstract: "In 100 needle contexts of Li et al. (2026b), a later sentence gives the key string of an earlier one a new value. With the earlier sentence kept, Gated DeltaNet 1.3B returns the new value in only 32 contexts, compared to all 100 after replay."; "a deletion takes about 1.4 ms and is up to 739x faster than checkpoint replay on Gated DeltaNet 1.3B."; "Unwrite matches replay on answers on three linear attention models and removes more of the record's effect than attention masking on a hybrid model."

**2610.15715 NoteBank**
- Sec. 3: notes store span text `z_i` (original token IDs) plus addresses, so a note can be dropped without touching the state.

**2608.02560 PRECOG**
- Sec. 1: "the SSM recurrence is time-translation invariant, so a state pre-computed by running the model over a chunk is identical to the state the model would reach by running over that chunk at the start of the query."

## Notes on reliability
- Unwrite is a two-author paper (NYU, Georgia Tech) with experiments on three linear attention models and a hybrid; the 739x is versus checkpoint replay, not versus a smarter incremental method.
- The comparison to attention masking on a hybrid is the most interesting claim and the least standard baseline.
