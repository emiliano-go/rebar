# The point budget: multi-turn is a third of the score and live_multiple is half the live section

**Claim.** At BFCL v3's official weighting, no amount of single-turn work can
reach 80% overall while multi-turn stays at 0: the hard ceiling is 66.7%. The
observed 26.97% is therefore a *joint* statement about a non-live section of
about 35 points, a live section of about 46 points and a multi-turn section of
exactly 0. The target requires roughly 70-80 multi-turn points, which no
documented 3M-class model can supply, so it is a harness/model-class decision,
not a prompt-tuning decision.

## Mechanism

`bfcl_eval/eval_checker/eval_runner_helper.py` (2025.6.11, the last v3
evaluator) computes:

- `overall = mean(non_live, live, multi_turn)` - three equal thirds.
- `non_live = mean(simple_agg, multiple, parallel, parallel_multiple, irrelevance)`,
  where `simple_agg = mean(python_simple, java, javascript)`.
- `live = count-weighted mean(live_simple, live_multiple, live_parallel,
  live_parallel_multiple, live_irrelevance, live_relevance)`.
- `multi_turn = mean(base, miss_func, miss_param, long_context)`.

Category counts measured from the bundled v3 data:

| Section | Counts |
|---|---|
| non-live | simple 400, multiple 200, parallel 200, parallel_multiple 200, java 100, javascript 50, irrelevance 240 |
| live | live_simple 258, live_multiple 1053, live_parallel 16, live_parallel_multiple 24, live_irrelevance 882, live_relevance 18 |
| multi-turn | 200 x 4 categories |

## Evidence

Measured weights (overall pp per +10 pp in one category):

| Category | Overall pp per +10 |
|---|---|
| live_multiple (1053 cases) | 1.56 |
| live_irrelevance (882) | 1.31 |
| each multi-turn category | 0.83 |
| multiple / parallel / parallel_multiple / irrelevance | 0.67 |
| simple python / java / javascript | 0.22 each |

- Multi-turn as a block is worth up to 33.3 overall points; live is 33.3 but
  concentrated: `live_multiple + live_irrelevance` are 86.0% of it.
- `java` and `javascript` are small in weight but they sit inside
  `simple_agg`: at python 60, java 2, js 3 the aggregate is 21.7, not 60.
  Raising both to 60 is worth about +2.6 overall, comparable to a 39-point
  gain in `multiple` at its current weight.
- With multi-turn at 0 the ceiling is `(100+100+0)/3 = 66.7`; reaching 80
  requires the three sections to sum to 240, e.g. 85/85/70 or 90/90/60.
- The reported 26.97 overall with multi-turn 0 implies non-live + live = 80.9.
  If the local 400-case funnel (route 96.75, action 68.75, args 16.0,
  irrelevance 95.0) maps to a non-live near 35, live is near 46 already.
- Scale context for multi-turn: StateForge-4B reports 27.25 on BFCL-v3
  multi-turn (above TOUCAN-32B's 26.88); Davinci-Tool-30B reports 30.4 -> 62.8
  on BFCL v4 multi-turn; StateAlign-8B reports 45.5 -> 55.2 on v4 multi-turn.

## Why it matters for Rebar

The current 26.97 is not "we are bad at everything". It is "two thirds are
mediocre and one third is zero". The cheapest overall points are:

1. Multi-turn observation replay (finding 02): 0 -> 25 is +8.3 overall.
2. Live_multiple and live_irrelevance: +10 pp each is +1.6 and +1.3.
3. Parallel and parallel_multiple: +10 pp each is +0.67.
4. Java/JS: fixing the aggregate is +2.6 overall once.

Optimizing simple python alone is the lowest-leverage work on the board.

## What transfers to 3M Rebar+rules, what does not

- Transfers: the arithmetic itself. Put the official weights in the harness
  dashboard and rank work by overall pp, not by category pp.
- Transfers: treating multi-turn as a harness-owned state machine, because it
  is the only 33-point block where the model is currently doing nothing.
- Does not transfer: reaching 70+ multi-turn with a 3M byte-level model. Even a
  specialized 4B SFT+RL model reaches 27. If the harness cannot externalize
  state tracking, 80% requires a stronger model.

**Confidence:** high (formula and counts are read from the official code/data).
**Effort:** S (dashboard), L (multi-turn harness).
