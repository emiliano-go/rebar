# Experiments - point budget

## E1 (MEASURED) Official weights and ceiling

Script `/tmp/bfcl_scan/analysis.py` reads the v3 data counts and the official
aggregation, then computes the weight of each category in `overall`.

Result: multi-turn block 33.3 overall points; live_multiple 1.56 pp per +10;
live_irrelevance 1.31; each multi-turn category 0.83; simple/java/js 0.22 each.
Ceiling with multi-turn 0 is 66.67. To reach 80 the sections must sum to 240
(e.g. 85/85/70, 90/90/60, 90/85/65).

## E2 (MEASURED) Java/JS aggregate interaction

At python_simple 60, java 2, javascript 3, `simple_agg` = 21.67. Raising java and
javascript to 60 raises overall by 2.55 pp, assuming everything else fixed.

## E3 (MEASURED) Live concentration

live_multiple 46.8% and live_irrelevance 39.2% of the live section; live_parallel
is 0.7% (16 cases) and contributes 0.02 overall pp per +10.

## E4 (PROPOSED) Point-budget dashboard

After every harness change, recompute the official aggregate from the
per-category JSON already emitted by `tool_system/bfcl_official.py` and record
the delta per section. Decision rule: reject any change whose overall delta is
under 1 pp unless it is a prerequisite for a multi-turn change. Cost: minutes,
no model runs.

## E5 (PROPOSED) Cheapest-80 check

Solve the linear system for the minimum total category effort to reach 80 under
two assumptions: (a) multi-turn capped at 27 (best documented 4B result),
(b) multi-turn uncapped. Show that (a) is infeasible even with non-live and live
at 100, and that (b) needs multi-turn >= 70 given non-live/live ~85. This is the
formal statement that 80% is not a rules-only outcome at 3M.
