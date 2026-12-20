# Experiments for 04-sliding-window-baseline

## Goal
Compare Rebar's exact window against an equally sized recurrent summary on a controlled recall task, and
check that the window's advantage is where the evidence is near.

## Design
- Factor: memory type `M in {window_128, recurrent_state, window+state}` at equal bytes.
- Task: passkey and multi-key recall at distances 16-512 bytes, plus a multi-hop variant where the answer needs two spans.
- Primary: exact-match recall; secondary: bytes of state per token.

## Procedure
1. Build synthetic byte sequences with one or several passkeys at controlled distances.
2. Run Rebar (or a scratch byte model) with each memory configuration; record recall by distance and key count.
3. Repeat with distractor text to raise interference.
4. Report the crossover distance where the state stops being exact and the window stops covering.

## Controls and leakage checks
- Same model weights across memory configurations where possible (mask, not retrain).
- Random-key control: query a key that was never written (must be at chance).
- Vary sequence length independently of key distance to separate the two.

## Cheap CPU pre-check (run now)
A numpy simulation of rank-1 key-value memory vs an exact window, W=128, 400 trials per cell, sign read-out:

| state width m | d=16 | d=64 | d=128 | d=256 | d=512 |
|---|---|---|---|---|---|
| 16 | 0.865 | 0.748 | 0.642 | 0.552 | 0.570 |
| 64 | 0.978 | 0.830 | 0.775 | 0.685 | 0.623 |
| 256 | 1.000 | 0.983 | 0.905 | 0.802 | 0.750 |

The exact window scores 1.000 for d<=128 and 0.000 beyond it. The state degrades with distance and width
but never reaches zero for a single key; it is interference-limited, not distance-limited. This is the
mechanism behind "2-10x better NIAH for SWA" and behind the 767/768-head failure at 4B: many keys, not one,
is what breaks the state.

## Expected outcome
For Rebar, expect the window to win exactly inside 128 bytes and the state to win only for coarse/global
queries beyond it. If the state matches the window inside 128 bytes, the window is redundant; if the state
collapses at 2 keys, do not rely on it for multi-hop.
