# Cross-paper synthesis

Input: 505 papers scanned, 51 deep-read (see `papers-read.md`). This note is the
crossing, not a summary: each section states what several independent papers jointly
imply, and what none of them settles.

## 1. The judge is an instrument, and its agreement number has no fixed meaning

Four papers make agreement uninterpretable without a named target. One judge scores
r = .43-.61 against an expert panel and .03-.07 against a crowd panel on the same
1,600 summaries, and the crowd panel is not noise because the expert panel predicts
it no better than the judge does (`W7241940322`). For binary non-degenerate verdicts,
Pearson r, Spearman rho, Kendall tau-b, phi and MCC are literally the same statistic,
and kappa differs only by a marginal-mismatch factor (`W7163150035`). Judge accuracy
is predicted by the judge's own task accuracy (r >= .90) while directional leniency
toward stronger examinees is predicted inversely (r >= .83) (`2609.12002`). And a
judge validated at "almost perfect" agreement can still have a badly inflated
false-positive rate for a downstream comparison, because agreement is pooled over a
validation population while the comparison's error is condition-specific
(`W7241604711`).

Crossing these: an agreement coefficient is a property of the (judge, panel,
population) triple, and for binary verdicts most reported coefficients are the same
number under different names. The only reportable object is the measurement protocol
plus per-class error rates. This is why the Rebar numbers - EM .2511, F1 .3445, local
judge .3532, independent judge 51.3% - cannot be treated as estimates of one quantity.

## 2. Panels: more judges is a design choice, not a default

The panel literature has turned from "ensemble to reduce variance" to "identify what
each judge adds". Five-vendor majority trails a single cross-fitted judge by .084
balanced accuracy (`2612.11523`). A 32-judge panel is worth only 2.3-6.5 humans
depending on whether the matching target is mean-squared error or the spectrum
(`2609.21277`). Same-family judges give their own family 3.4-8.4 pp (`2609.17857`).
Reference-free panels have correlated false negatives, so consensus can be shared
blindness (`2608.20607`). Dawid-Skene can recover judge confusion matrices without
gold, but a self-consistency pair (kappa .962) silently inflates its own sensitivity
by up to .139 (`2612.28080`). Role-conditioned allocation formalizes the fix: drop
copies, add complements, route specialists, stop when the marginal gain saturates
(`2608.19802`).

What is not settled: no method assigns a *finite-sample* value to one more judge
call in the currency that matters (error of the final decision), and none integrates
a swap test - score against another system's reference - into the stopping rule,
even though swap-discounted specificity is the cheapest available defense against
generic credit (`2612.23106`).

## 3. Cascades: every router is really deciding under a counterfactual

Cascades have converged on the observation that the escalation decision is about the
*large model's* effect, not the small model's uncertainty. Signed rescue routing ranks
by P(large fixes) - P(large breaks) and is Bayes-optimal under a fixed budget
(`2609.07786`). Glance adds a cheap probe of the large model and escalates exactly
when value of information exceeds probe cost (`2612.21516`). Depth analysis finds
that a second model helps 2.1-8.2 pp but more than two helps in only 17 of 135
comparisons (`2605.06350`). Extra small-model responses improve the escalation
decision at matched strong-call rates but lose at equal cost (`2602.19509`).

The guarantees lag the policies. Conformal Cascade certifies the *accepted answer*
(`2607.25018`); CompCRC decomposes *accepted-error risk* across stages (`2611.11114`);
CascadeLedger audits *information integrity* (`2610.20668`); UCCI calibrates *error
probability* for cost (`2605.18796`). None certifies the signed gain of the escalation
decision itself, which is the quantity SRR optimizes and Glance estimates. A
distribution-free lower bound on that gain would convert a heuristic router into a
policy with a regret statement.

## 4. Statistics: the paired table is the object, and judge error is a second axis

Reported accuracies do not determine the paired overlap. All compatible tables are
indexed by one count and exact McNemar p-values are monotone in it, giving sharp
Impossible/Undetermined/Guaranteed verdicts; fewer than six net wins can never be
significant at two-sided .05 (`W7250273052`). Resolution diagnostics show 11 of 40
Open LLM Leaderboard and 4 of 9 MMLU-Pro adjacent pairs are underpowered at
(alpha, power) = (.05, .8) (`W7162802310`). `evalci` packages the standard tests plus
clustered errors and multiplicity (`W7167411761`).

The second axis is missing from all three: the labels being tested are produced by a
fallible judge. `2612.25066` shows a 34.0% attack success rate correcting to 27.0%
with a 95% CI of 15.1-39.0, and `2612.28080` shows judge error itself is only
estimable up to correlation assumptions. The compatibility region should therefore
be computed over *true-label uncertainty*, not only over the unknown overlap.

## 5. Answer equivalence is an operator, not a metric

EM punishes valid paraphrase, and one judge over-reports; the gap is neither pure
paraphrase nor pure leniency. Semantic UQ research separates the pairwise
equivalence operator from the aggregation rule and finds off-the-shelf NLI/encoders
are the bottleneck; a fact-isolating contrastive operator improves 120 of 126
settings (`W7214753533`). Validating minimal pairs with LLMs makes the benchmark
easier for the models it tests, removing items LMs fail but humans accept, in all 70
model-validator combinations (`2611.13788`).

What is not settled: there is no per-item, auditable *certificate* of equivalence
that a scorer can emit (which tier, on what evidence), and no risk control over the
certified set. A tiered scorer with abstention could separate "certified equivalent",
"certified different" and "residual", and the residual is exactly where a judge is
worth paying for.

## 6. Contamination and protocol are not footnotes; they change the measured object

Search agents find ~3% of HLE/SimpleQA/GPQA questions with labels on HuggingFace
(`W4414991262`). Related data generators and judges produce preference leakage
(`W4407176798`). Detectors degrade toward coin flips under fair conditions
(`W7249745123`). LongMemEval's per-question isolation turns memory retrieval into
keyword matching: the same BM25 system scores 94.0% R@5 in-protocol and 34.8%
globally, a 59.2 pp protocol effect (`W7202048664`). Tool-calling benchmarks show
18.5% evaluator-human disagreement and 18.9 pp run-to-run spread on one setup
(`W7167621924`), and pooled tool-calling accuracy is dominated by short cheap items so
that reported inversions reverse on the 1% multi-turn subset carrying ~75% of spend
(`W7225822208`).

The common structure: each is a *stratum* of items where the benchmark measures
something other than the intended capability. Current practice reports either a point
score or a detector, not an honest interval for the clean-population score.

## 7. What the crossing suggests building

Four gaps, each with a guarantee we can state and test:

1. **Signed escalation gain with a finite-sample lower bound** (cascade regret).
2. **Equivalence certification with per-item certificates and risk control** (a
   scorer that knows when it does not know).
3. **Significance verdicts that carry judge-error uncertainty** (a leaderboard
   certificate, not a p-value).
4. **Partial identification of a benchmark score under contamination** (an interval
   that names its assumption).

The four method notes in this directory develop these; the Rust prototypes under
`research/prototypes/eval/` measure them on synthetic and saved rows, and the Lean
development under `research/proofs/eval/` proves their finite-sample cores.
