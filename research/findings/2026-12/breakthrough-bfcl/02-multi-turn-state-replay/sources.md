# Sources - multi-turn state replay

| ID | Date | Title | What it establishes | Key number |
|---|---|---|---|---|
| local harness | - | `tool_system/bfcl_official.py` docstring | Multi-turn drives one Rebar step per user turn, adds holdout functions, but does not feed tool results back | documented adaptation |
| data + simulator | - | `BFCL_v3_multi_turn_*.json`, `possible_answer/`, `bfcl_eval` `multi_turn_checker.py` | Checker executes calls and compares per-turn state and responses against gold execution | state + response check each turn |
| 2611.38108 | 2026-11-27 | StateForge | State-change targets ground synthesis, SFT filtering and RL reward | 27.25 BFCL-v3 MT at 4B |
| 2611.16304 | 2026-11-12 | StateAlign | Explicit task state + state-contrastive RL reduces tool hallucination | 45.5 -> 55.2 (BFCL v4 MT, Qwen3-8B) |
| 2609.26911 | 2026-09-22 | TwinCheck | Execution-boundary repair with a negative twin | +13.2 pp on 159 BFCL v4 MT tasks |
| 2610.40444 | 2026-10-29 | Prefix Executability | Terminal success can hide invalid prefixes; BFCL-v3 multi-turn used as one testbed | 200 stratified instances |
| 2612.07560 | 2026-12-04 | CORA | Learns an independent repair agent from counterfactual rollouts | repair as a separate capability |
| 2606.16215 | 2026-06-15 | PACT | Privileged expert traces as optimization signal, prompt-only rollouts | multi-turn SFT/RL |

URLs: https://arxiv.org/abs/2611.38108, https://arxiv.org/abs/2611.16304,
https://arxiv.org/abs/2609.26911, https://arxiv.org/abs/2610.40444,
https://arxiv.org/abs/2612.07560, https://arxiv.org/abs/2606.16215
