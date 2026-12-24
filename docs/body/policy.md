# What counts as a win

The body is the unit of measurement. A new head, organ or organelle has to earn its place with a **big win** on the failure class it attacks, measured on the full body through the production path.

## The bar

1. **Ten points, or ten percent of the failure class.** A new component must move its target metric by at least **10 percentage points**, or remove at least **10% of the failure class it names**, compared with the same body without it. Measure the target metric and the full-body metric; report both.
2. **Above 80%, the bar relaxes.** When the body is already above 80% on the target metric, the remaining failures are the tail. A smaller gain can be the whole remaining headroom; accept it when it is real, general and non-regressive.
3. **Below the bar, do not ship it as a new component.** A small gain on a metric below 80% means the mechanism is too narrow. Go back and find the more general solution that fits the failure class. A patch that moves one named case is a bug fix, not a new organelle.
4. **Never count a metric change as a win.** Normalising the scorer, widening a tolerance, taking the maximum of two scores or replacing the official metric with a friendlier one is changing the ruler, not the model. The official metric stays the floor; the model's output must improve.
5. **No per-question or per-gold rules.** A general mechanism works on a class of requests. If the fix only works because the benchmark case is named, it is not a mechanism.
6. **Measure the full body.** All active heads and organs, through `ToolCtl` and the production path. A single-head or single-organ run is an ablation, not a product measurement. Report the full slice; a 100-row slice is a probe, not a conclusion.
7. **Paired runs, same data, same host, same flags.** Baseline and component run on the same inputs; report wins and losses, not just net. A gain that loses more than it gains is not a win.

## What recent measurements look like

The table is the rule applied to current components. It is a working record, not a leaderboard.

| Component | Target and result | Verdict |
|---|---|---|
| Dialogue recall | 16-case recall slice EM 0.1875 → 0.5625 (+37.5 points) | Clears the bar. |
| Document reader | DocVQA first-100 ANLS 0.3148 → 0.4744 (+15.96 points), strict 28/100 → 43/100 | Clears the bar. |
| DocVQA full 500 (combined body) | ANLS 0.1728; 468/500 answered (6.4% abstain); latency p50 1.78s, p95 7.55s, mean 2.47s; peak RSS 3.0GB; 30 min | Full-slice number is far below the first-100 probe; compare slices and reader behavior before treating the probe as representative. |
| Event ledger | 25-case temporal slice EM 1/25 → 6/25 (+20 points); alt-gold 9/25; full 500 pending | Clears on the slice; full body still to measure. |
| CIFAR-100 head | 74.9% → 82.6% top-1 (+7.7 points, above 80%) | Above-80% exception; acceptable. |
| Schema-slot binder + tool-selection + tool-heads (full-body BFCL @ a0e36399) | overall 36.87% → 39.19% (+2.32pp); live 55.09% → 60.06%; live_multiple 25.55% → 34.47% (+8.92pp); `wrong_func_name` 263 → 213 (-19.0%); multiple 56.5% → 65.0% (-19.5% of failures); live_simple 33.3% → 40.3% (-10.5%); 141 gained / 0 lost | Target failure classes clear the 10% bar; overall +2.32pp is below the 10-point bar; zero regressions. |
| Chart reader + router | first-100 exact 3% → 16%, relaxed 12% → 25%; full-500 merged relaxed 8.8% → 13.6%, exact 2.6% → 8.2% (+4.8/+5.6pp; 5.3% of failures removed); combined best body full-500 (pre-visual-guard) relaxed 13.0%, exact 8.0% (455 answered, 9% abstain) | Probe clears; full-500 below the bar; combined body keeps the gain; the remaining bound is chart-reader answer accuracy. |
| Multi-call planner | parallel 16.5% → 23.0% (+6.5 points), parallel_multiple 8% → 10% (+2 points) | Below the bar; the planner is general, but the next gain needs decomposition and selection. |
| Multi-turn agenda | 11.12% → 13.38% (+2.26 points; +18 episodes over master; 2.5% of the 711 failure class removed) | Below the bar; blind `reconcile_calls` on MT regressed to 11.00%; needs MT-provenance integration with schema-binder/tool-selection, not a blind binder call. |
| Coverage-first | full-500 overall EM 0.238 → 0.252 (+1.4 points); gold-session evidence recall .562 → .847, but only 9 answerable cases fixed | Below the bar; evidence availability is no longer the binding constraint. Next lever: a general multi-span reader/synthesis. |
| Coverage + dialogue-recall (exp/dialogue b6a8a1f7) | full-500 overall .2380 → .2580 (+2.0pp), answerable .2532 → .2745; single-session-assistant .214 → .375 (20.5% of its 44 failures removed) | Failure class clears; overall below the 10-point bar. |
| Answer-select + state + event-ledger (b9c1cb32) | full-500 overall EM .2880, answerable .3064, F1 .3989, 144 correct (+24 vs master cf500_merge .2400/.2553); wrong non-empty non-preference answers 245 → 216 (-11.8% of the named failure class); multi-session .157 and temporal .236 recovered; default-on safe | Failure class clears the 10% bar; overall +4.8pp is below the 10-point bar; next lever is the multi-span reader/synthesis. |
| Answer-normalisation | DocVQA ANLS 0.3148 → 0.3175 (+0.27 points) | Below the bar; the metric must not be widened to make it look larger. |
| Combined best body (`integ/best-body`: tool-selection a0e36399 + answer-select b9c1cb32 + dialogue-recall 020c1e50 + fact-router 8a045b47 + rebar-mcp fact-router e15071f + vision/OCR branches) | BFCL v3 official full-body OVERALL 39.43% (non-live 46.62, live 60.55, multi-turn 11.12; live_multiple 35.23, wrong_func_name 209, multiple 65.0; simple 71.5); full-500 LME oracle overall EM .2940, answerable .3128 (147 correct), F1 .3929; vs answer-select alone .2860/.3043 (143 correct) dialogue-recall added single-session-assistant .2500 → .3393 (+5 correct) while multi-session .1570 → .1488 and temporal .2362 → .2283 each lost 1 | Core gains combine; BFCL +0.24pp over 39.19, LME +4 correct over paired answer-select; small multi-session/temporal losses remain. |
| Vision heads (opt/vision-heads 9e04a100) | VQAv2 val 28.47% → 37.67% (+9.2pp; 12.9% of failure class removed); CIFAR-100 full test 1000 zero-shot 74.6% → shipped head 82.4% (+7.8pp) | VQA failure class clears; +10pp absolute just short; CIFAR head improves the full test. |
| Tool selection (lexical) | live_multiple top-1 79.39% → 82.24%, top-4 98.29% → 98.77%; multiple top-1 96.5% → 97.0% | Supports the integrated full-body row; alone below the bar. |
| Neural gate | 0 EM delta on the paired LoCoMo and LME slices | A policy enabler, not a win; the heads still need to produce verified proposals. |
| OCR (HTR + scene-text) | IAM exact 4% → 50% (48% of IAM failures removed); ORAND 0 → 7 (14% of scene-text failures removed); projected full OCRBench 12.7% → 13.9%; fresh full-1000 not run | Target classes clear; overall below 10. |

The combined row used the rebar-mcp `opt/fact-router` tip e15071f (via `REBAR_MCP_HOME`).

## How to add a head, organ or organelle

1. **Name the failure class.** Count it, give three examples, and say how many requests it affects. "Wrong where-answer" is a class; "question 42 is wrong" is a bug.
2. **Choose the layer.**
   - A **head** if the missing thing is learned pattern recognition or judgment.
   - An **organ** if the missing thing is a whole job with its own state, evidence and gates.
   - An **organelle** if the missing thing is one mechanism inside an existing organ.
3. **Build the general mechanism.** No per-question rules, no gold lookups, no benchmark names. The mechanism should read like a contract: input, output, and the invariant it enforces.
4. **Write the unit tests** for the systematic patterns. A class that fails every time should have a deterministic test that fails without the organelle and passes with it.
5. **Measure the ablation** on the full body: baseline vs component, paired runs, same host and flags, official metric, target class and overall, wins and losses.
6. **Apply the bar.** If the gain is below 10 points and the metric is below 80%, go back to step 3. Do not ship a narrow patch; find the general mechanism or report why the class is already covered.
7. **Record and integrate.** Update this page and the organ's table, update the environment docs for any switch, commit on a branch, and keep the full-body result with the branch. The body is not finished until the component is in the body.

## What not to do

- Do not claim a ceiling. The body is a new multi-head architecture, not a 150M-parameter model; the 150M encoder is one head.
- Do not call a head an organelle or an organelle an organ.
- Do not ship an opt-in head and call it active. Say which switch, which checkpoint and which organ it attaches to.
- Do not measure a single head and call it the model.
- Do not tune the scorer to the benchmark; the official metric is the floor.
- Do not measure on a 100-row probe and call it a full-slice win.
- Do not hide losses in a net number. Report wins and losses.

## The full-body rule

The full model is the latest checkpoint of every active neural head plus the latest implementation of every organ, run together through the production runtime. A benchmark run that leaves out the active heads, the gates or the organelles is an ablation. A new component is shipped only when the full body, not the component in isolation, shows the win.
