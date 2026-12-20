# Experiments - Set-level selection

## E1 (run in-house) - deterministic set selector vs top-k

**Inputs:** LongMemEval-S and LoCoMo, Rebar's existing retrieval pool
(top-80), no new training.

**Conditions:**

| id | selection |
|---|---|
| A | top-k by fused score (current) |
| B | top-k + MMR redundancy penalty |
| C | requirement checklist + greedy set cover + knapsack |
| D | C + role labels + one bounded acquisition round for uncovered needs |

Match tokens per condition (pack to the same budget).

**Metrics:** answer EM/F1/judge; evidence coverage; requirement coverage
(annotation on a 60-item sample); tokens; latency.

**Controls:** same reader/judge; per-type table; equal token budget; no oracle
session ids.

**Prediction (from VERNIER/BFR):** C > A at equal tokens, D > C mostly on
multi-session and temporal items.

## E2 (run in-house) - budget curve

Sweep budget B in {512, 1k, 2k, 4k} for A and C. Report accuracy vs B. The
expectation from 2612.28614 (k=20->50 only +2.1-3.5) is that A saturates early
and C keeps improving with better selection, not more budget.

## E3 (plan) - ablation of requirement types

Remove one requirement type at a time (dates, updates, comparisons,
aggregations) and measure per-type accuracy. This shows which decomposition
rules earn their place and which are noise.

## E4 (plan) - packing oracle check

On 50 items, compare the packed set against an oracle minimal set (annotated).
Report precision/recall of selected turns. If the selector's recall is high but
accuracy is not, the reader is the bottleneck (see finding 10).
