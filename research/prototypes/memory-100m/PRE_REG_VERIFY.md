# Pre-registration: verified/gated pointer copy to remove the text-bpc tax

Date 21/12/26. Worktree `/data/agent-work/wt-memory-100m`. Funded after the recall success:
PLE+copy recalls (1.00/.95/.85 at 128/192/256, controls 0) but costs text bpc
(2.4533 vs PLE 2.3890 at 2^16; 2.4375 vs 2.3640 at 2^20).

## Mechanism

`copy_mode=verified`: the copy bonus is applied only where the retrieval is a verified
exact match - the longest matched n-gram has a top-1 continuation with probability >= 0.5
(no-hit and ambiguous rows are masked). In addition the copy gate is supervised during
text training with BCE(gate, pointer-correct) at weight 0.5, so the gate is taught to open
only on correct pointers. Everything else is unchanged (pointer bonus 4.0, scalar PLE gate,
same tables).

## Arms (same corpus, same 4096 tokens/step, 600 steps, 2^20 buckets)

1. PLE only (2 seeds)
2. PLE + verified copy + gate supervision (2 seeds)
3. dense (2 seeds)
4. dense2x (1 seed, 21.4M active, same tokens)

Matched active parameters: dense keeps the gate budget as MLP width, as before.

## Pre-registered decision

SUCCESS: recall >= 0.80 exact at distance >= 192 (curriculum checkpoint, injection on,
20 heldout facts per distance) AND text bpc within <= 1% of PLE only (or <= dense2x).

FAILURE: either condition missed -> kill the copy integration in the text model and scale
PLE only. No 10-20M / 100M / Mamba-hybrid work until this passes.

Seeds: 2 for the headline arms; a mean gain inside the seed spread is noise.
