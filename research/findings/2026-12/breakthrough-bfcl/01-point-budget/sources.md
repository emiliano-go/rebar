# Sources - point budget

| ID | Date | Title | What it establishes | Key number |
|---|---|---|---|---|
| bfcl-eval 2025.6.11 | - | `eval_checker/eval_runner_helper.py` | Official v3 aggregation: overall = mean(non-live, live, multi-turn); simple_agg = mean(python, java, js); live is count-weighted | three equal thirds |
| data (local) | - | `bfcl_eval/data/BFCL_v3_*.json` | Category counts used for the weights | live_multiple 1053, live_irrelevance 882, multi-turn 800 |
| 2612.11826 | 2026-12-04 | Orthogonal Scaling in Agentic AI (YPipe, 0.8B, BFCL V4) | Scaling 1B -> 70B raises single-turn AST 75.0 -> 96.2 but degrades irrelevance 67.3 -> 40.38; 0.8B neuro-symbolic system scores 38.22 executed | scale is not monotone across sections |
| 2611.38108 | 2026-11-27 | StateForge | 4B SFT+RL reaches 27.25 BFCL-v3 multi-turn, above TOUCAN-32B 26.88 | multi-turn is hard even at 4B |
| 2610.16867 | 2026-10-12 | Davinci-Tool | 30B tool model: BFCL v4 multi-turn 30.4 -> 62.8 | multi-turn at 30B |
| 2611.16304 | 2026-11-12 | StateAlign | Qwen3-8B BFCL v4 multi-turn 45.5 -> 55.2 with state-contrastive RL | RL moves MT ~10 pp |
| 2610.04429 | 2026-10-03 | Asking Earns Nothing | BFCL multi-turn scorer does not score ask turns; official ranking is movable without decision quality | 13.5-23.5 official points from one prompt line |
| prior scan | 2026-12-19 | `tool-calling/INDEX.md` | Rebar funnel: route 97.0, action 69.0, args 19.5-23.2, irrelevance 95.4; wrong_args ~60% of failures | args are the bottleneck |

URLs: https://arxiv.org/abs/2612.11826, https://arxiv.org/abs/2611.38108,
https://arxiv.org/abs/2610.16867, https://arxiv.org/abs/2611.16304,
https://arxiv.org/abs/2610.04429
