# Sources - ask turns

| ID | Date | Title | What it establishes | Key number |
|---|---|---|---|---|
| bfcl_eval 2025.6.11 | - | `eval_runner.py`, `multi_turn_checker.py` | Irrelevance checker is imported but not called; empty-gold turns are skipped after execution | commented call at eval_runner.py:131 |
| data (local) | - | `BFCL_v3_multi_turn_miss_func.json`, `miss_param`, `possible_answer/` | Empty gold turns are 21.5% of turns and occur in every item of the two should-ask categories | 203/945 per category |
| 2610.04429 | 2026-10-03 | Asking Earns Nothing: Scoring the Decision to Act in BFCL Multi-Turn | Official score does not measure the ask/act decision; action-biased prompts raise it | +13.5 to +23.5 official points from one line |
| 2611.02978 | 2026-11-02 | CAREFUL-Bench | BFCL base expects destructive action without confirmation; confirming loses points | 322/734 turns; -1.5 points for a confirm-first adapter |

URLs: https://arxiv.org/abs/2610.04429, https://arxiv.org/abs/2611.02978
