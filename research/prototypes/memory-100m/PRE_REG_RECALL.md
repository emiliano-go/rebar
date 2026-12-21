# Pre-registration: recall curriculum for the pointer-copy gate

Date 21/12/26. Worktree `/data/agent-work/wt-memory-100m`. This block is funded by the
parent: the copy gate never opened (0.0 exact at every distance), so teach it, then close
the mechanism if it still fails.

## Setup

- Training context 256 (was 128), so distances >= 128 are in-distribution.
- Recall examples: `the access code: NNNNN` planted, query ends with the same suffix.
  Curriculum over steps: max distance grows 8 -> 160 linearly; recall fraction 0.5.
- Copy-gate supervision: BCE(gate, pointer-correct) with weight 0.5, in addition to the LM
  loss. Gate bias initialized to -2 (closed), copy bonus 4.0.
- Arms (same corpus and tokens): `both` (PLE + copy), `dense` (active-parameter matched),
  `dense2x` (2x active params, same tokens), `shuffle` (copy with permuted table).
- 800 steps, batch 16, ctx 256 = 4096 tokens/step, d=384, L=6, H=8.
- Seeds: 2 for `both` and `dense`, 1 for `shuffle` and `dense2x`.
- Eval: heldout planted facts, 20 per distance (64/128/192/256), prompt injection ON,
  exact 5-digit match. Text bpc at ctx 256 reported as a secondary metric.

## Pre-registered decision

SUCCESS: `both` >= 50% exact at distance >= 128 (mean over 2 seeds), with `dense` and
`shuffle` <= 20%.

FAILURE: `both` = 0 at distance >= 128 across both seeds after the full budget -> the
copy-gate mechanism is closed and the negative is reported (timebox here is the remaining
session block, not the full 4 h).

If SUCCESS: the parameter-matched Mamba/hybrid ablation at >=10M is the next block
(pre-registered separately, kill if no >= 5-10% win).
