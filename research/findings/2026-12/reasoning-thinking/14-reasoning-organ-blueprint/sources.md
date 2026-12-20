# Sources for 14-reasoning-organ-blueprint

This finding composes findings 01-13. The table lists the sources that each component rests on most directly; the
full quotes are in those findings' `sources.md` files.

| Component | arXiv ID | Title | Date |
|---|---|---|---|
| Verifier bus | 2611.38395 | Verification Beats Voting, If the Verifier Is Stronger | 2026-11-27 |
| Verifier bus | 2612.10167 | What Do Imperfect Verifiers Teach Models? | 2026-12-06 |
| Verifier bus | 2612.29403 | Curse of Corpus | 2026-12-17 |
| Ledger / decomposition | 2612.13022 | Encode Alone, Compose Together | 2026-12-08 |
| Ledger / decomposition | 2612.11363 | Successful Trajectories Are Not Enough | 2026-12-07 |
| Ledger / decomposition | 2612.02167 | Duet-PRM | 2026-12-01 |
| Heads | 2612.21468 | Do Reasoning Models Learn When to Revise, or Only How Often? | 2026-12-13 |
| Heads | 2612.00480 | Learning to Redirect and Stop | 2026-12-01 |
| Heads | 2612.12575 | LiTe: A Linear Probe Is Enough to Stop Latent Reasoning | 2026-12-08 |
| Heads | 2612.21529 | SteerNavy | 2026-12-14 |
| Planner | 2611.22301 | MCTS Is Counting the Wrong Thing | 2026-11-17 |
| Planner | 2610.22858 | Uncertainty-Aware Budget Allocation | 2026-10-15 |
| Planner | 2612.21581 | Circuit: Counterfactual Influence Routing | 2026-12-14 |
| Heads | 2612.18312 | Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning | 2026-12-11 |
| Training order | 2612.28037 | How Much Can Small Language Models Learn on the Job? | 2026-12-17 |
| Training order | 2612.19439 | One Model, Two Verdicts | 2026-12-15 |
| Training order | 2612.18022 | Budget-Distribution RL | 2026-12-11 |
| Training order | 2609.01274 | From Base Rollouts to RL Reasoning | 2026-09-01 |
| Training order | 2612.11691 | What Verified RL Cannot See | 2026-12-14 |
| Training order | 2612.11854 | When the Loop Closes | 2026-12-07 |
| Training order | 2612.10488 | Style, Not Capability | 2026-12-09 |
| Training order | 2611.39489 | Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock | 2026-11-29 |
| Training order | 2612.21617 | Beyond Teacher Preference | 2026-12-14 |

## Local anchors (Rebar's own measurements)

- `research/REASON_METHODS.md`: checked plan policy 11/12 vs 5/12 solved, 0 vs 5 false answers, 28 vs 21 calls;
  exact arithmetic, dependent chain and facts chain push the 25-case bench from 18/25 to 25/25.
- `research/THINK.md`: composed probe rules 26 -> frozen plain 35 -> trace arm 79 -> arm4b 83 -> arm5 gated 87 ->
  arm6 91 of 133; self-consistency voting +0-2; latent thinking trained in but no gain.
- `docs/architecture/reasoning.md`: the plan loop's checked policy and the before/after table.

## Notes on reliability

- The blueprint is a synthesis, not a measured system. Its components are individually evidenced, but the
  combination has never been run as a whole, and several interfaces (heads on a 3M hidden state, semantic plan keys)
  are speculative until measured.
- The training order is the most defensible part: it follows from the null-heavy small-model literature, where the
  burden of proof is on the more expensive stage.
