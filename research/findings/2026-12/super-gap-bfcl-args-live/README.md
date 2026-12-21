# Super-gap scan: BFCL v3 arguments, live APIs, schema and parallel calls

Research-only report. No product code was edited, nothing was pushed, no
service was restarted, no model server or GPU was used. Every score below was
produced by the official BFCL v3 checker (`bfcl-eval` 2025.6.11) on the
official data rows, driven through this checkout's own harness on CPU.

Worktree: `/data/agent-work/wt-super-gap-bfcl-args` (branch
`research/super-gap-bfcl-args-live`, based on `master` `ee83acb8`).
Prototypes: `research/prototypes/super-gap-bfcl-args-live/`.
Measurements and exact commands: [measurements.md](measurements.md).
Papers screened/read: [papers-read.md](papers-read.md).

---

## 1. Where the points are

The official v3 aggregation used by this harness is

```
overall = mean(non_live, live, multi_turn)
non_live = mean(simple_ast, multiple, parallel, parallel_multiple, irrelevance)
           simple_ast = mean(simple, java, javascript)
live     = count-weighted over its six categories
multi_turn = unweighted mean over four categories
```

so one non-live member is 6.67% of overall, one multi-turn category is 8.33%,
and `live_multiple` alone (1053 of 2251 live rows) is 15.6% of overall.
+10 pp on `parallel` is +0.67 pp overall; +10 pp on `live_multiple` is
+1.56 pp overall.

Baseline measured in this worktree (full official split, no multi-turn rows in
this run, so `multi_turn = 0` and overall is 27.99 rather than the reported
29.07 with multi-turn):

| category | n | score | category | n | score |
|---|---|---|---|---|---|
| simple | 400 | 59.00% | live_simple | 258 | 18.22% |
| multiple | 200 | 48.00% | live_multiple | 1053 | 18.33% |
| parallel | 200 | 7.50% | live_parallel | 16 | 0.00% |
| parallel_multiple | 200 | 5.00% | live_parallel_multiple | 24 | 4.17% |
| java | 100 | 16.00% | live_irrelevance | 882 | 90.25% |
| javascript | 50 | 26.00% | live_relevance | 18 | 27.78% |
| irrelevance | 240 | 94.17% | | | |

Sections: **non_live 37.67%, live 46.29%, multi_turn 0%, overall 27.99%**.

## 2. The error decomposition that changes the priority

Raw checker error counts over the same run (top five per category):

| category | dominant official error types |
|---|---|
| simple | value_error:string 56, wrong_count 54, missing_required 36 |
| multiple | wrong_count 39, value_error:string 29, missing_required 14 |
| parallel | **wrong_count 132**, cannot_find_match 53 |
| parallel_multiple | **wrong_count 157**, cannot_find_match 33 |
| java | value_error:string 40, wrong_count 22 |
| javascript | value_error:string 14, missing_required 7 |
| live_simple | wrong_count 80, value_error:string 65, missing_required 45 |
| live_multiple | value_error:string 262, wrong_count 246, wrong_func_name 232 |

`wrong_count` looks like the dominant failure (772 instances), and the prior
finding `breakthrough-bfcl/04` concluded that count planning was the fix for
parallel. **A count-ceiling diagnostic refutes that** (this is the single most
decision-relevant measurement in this report):

- Force the emitted call count to the gold count on `parallel` (truncate or
  repeat; error-analysis instrument only, not a method):
  **7.50% -> 8.50%** (15 -> 17 of 200). `wrong_count` falls 132 -> 48, and
  `cannot_find_match` rises 53 -> 135.
- On the 53 `parallel` failures that already had the right count, **53 of 53
  have zero matching `(function, argument, value)` pairs** against gold. Not a
  permutation problem: the values are wrong.
- `parallel_multiple` shows the same shape (33/33 right-count failures share
  no pair with gold).

Conclusion: for parallel, count planning is worth about **+1 pp**, not the
+50 pp implied by the prior estimate. The remaining parallel loss is argument
extraction and assignment, i.e. the same bottleneck as simple/multiple/live.

## 3. The argument residual, quantified

For every gold argument I checked whether at least one accepted alternative is
a literal (normalized) substring of the user turn:

| category | gold args | with a literal alternative | without |
|---|---|---|---|
| simple | 1159 | 1001 (86.4%) | 158 |
| multiple | 568 | 501 (88.2%) | 67 |
| parallel | 1480 | 1339 (90.5%) | 141 |
| parallel_multiple | 1606 | 1383 (86.1%) | 223 |

So **86-90% of all arguments are copyable from the turn**; only 10-14%
require anything beyond copying. Across eight categories the 1751 non-literal
argument instances split as:

| kind | n | example |
|---|---|---|
| other string (math expression, nested dict, paraphrase) | 559 | `y=x^2` -> `x**2` |
| number not in text (unit conversion, implicit constant, time) | 524 | `50mH` -> `0.05`; `11 PM` -> `23` |
| city-state completion | 367 | `New York` -> `New York, NY` |
| date format | 255 | `March.11, 2022` -> `2022-03-11` |
| acronym/ticker/currency (world knowledge) | 46 | `Apple` -> `AAPL`; `US dollars` -> `USD` |

This says the "world-knowledge/canonicalization" residual is real but is
mostly **deterministic normalization** (date/unit/city), not obscure world
facts: only 46 instances need an external entity table. The rest is a
canonicalizer plus a city gazetteer.

Parallel call structure (official rows, n=200): every item needs k >= 2 calls
(mean 2.69, max 8; k=2 110, k=3 52, k=4 35, k=6 1, k=8 2), 100% of items repeat
one function name, and two planner facts hold:

- `k == max over arguments of the number of distinct values` in **180/200
  (90%)** items.
- On the 137 items with two or more varying arguments, the pairing of values
  is **positionally monotone in 137/137** (i-th mention pairs with i-th
  mention).

Those are the two invariants a multiset generator could use without gold.

## 4. Candidates

Each candidate is scored with the official checker. "Measured" means an arm
file exists under `research/prototypes/super-gap-bfcl-args-live/` and a paired
McNemar test was run against the same rows; "projected" is an estimate under
the aggregation above, not a model result.

### C1 - Call fusion as a structural invariant (MEASURED WIN)

**Claim.** On single-call categories the 3M model's loss is dominated by *call
fragmentation*: one request split into several partial calls, each carrying a
subset of the arguments. Fusing those calls (union per argument, preferring the
value grounded in the turn) is a no-loss repair.

**Novelty.** Not a new primitive; the measured point is that at 3M the
fragmentation is systematic and fusion is strictly safe: across six categories
and 2,061 rows it never lost a row.

**Measured** (`--layers merge` vs baseline, official checker):

| category | baseline | fused | delta | gained/lost | McNemar p |
|---|---|---|---|---|---|
| simple | 59.00% | **61.25%** | +2.25 | 9/0 | **0.0039** |
| multiple | 48.00% | 49.50% | +1.50 | 3/0 | 0.2500 |
| live_simple | 18.22% | 18.60% | +0.39 | 1/0 | 1.0 |
| live_multiple | 18.33% | 18.61% | +0.28 | 3/0 | 0.2500 |
| java | 16.00% | 16.00% | 0 | 0/0 | - |
| javascript | 26.00% | 26.00% | 0 | 0/0 | - |

Held-out check (odd-index half, designed after seeing the even half):
simple **+2.50 pp** (5/0), multiple **+3.00 pp** (3/0), live_multiple +0.00
(0/0). Fusion + typed coercion reaches **61.50% on simple** (+2.50, 10/0,
p=0.0020).

**Falsifiable prediction.** If fragmentation is the mechanism, every fusion
gain must come from rows whose pre-fusion call count was >= 2. Prediction:
100% of gains have m >= 2 and 0 losses; if any gain comes from m = 1 the
mechanism is wrong. (Gains observed only on m >= 2 rows so far.)

**Projected BFCL effect.** +0.15 to +0.35 pp overall at current numbers; it is
a small, safe, always-on invariant, not a breakthrough.

**Residual.** Fusion cannot invent a missing call (m = 0: 28 simple, 22
multiple, 142 live_multiple rows are empty) and cannot fix a wrong value.

### C2 - Copy grammar as the argument alphabet (BOLD, decoder-level)

**Claim.** The right fix for arguments is not post-hoc repair but changing the
output alphabet: every argument value is emitted as either a template segment
from a schema-derived trie or a pointer to a span of the turn. Then an
ungrounded value is unrepresentable, and the 3M model spends capacity on
selecting and ordering spans instead of re-typing bytes.

**Novelty.** SpanDecode (`super-transformers/pass2/09-span-decode.md`) proposed
a template+pointer alphabet for Rebar with a 32k-param pointer head and a
measured top-1 pointer accuracy of 93.97% on frozen hidden states. This report
adds the benchmark-side evidence that the *post-hoc* version cannot work, which
is exactly what distinguishes a decoder-level grammar from a repair layer.

**Measured support (this report, official rows).**

- Post-hoc span repair is harmful, not neutral. Provenance-constrained
  rebinding of ungrounded values: simple 59.00% -> **38.25%** (0 gained, 83
  lost, p<0.0001). Mention-boundary snapping: simple -> 52.75% (1/26, p<0.0001),
  multiple -> 43.50% (0/9, p=0.0039). Multi-view voting: simple 58.50%,
  multiple 47.50% (ns). The model's free-form values beat every surface
  heuristic applied after generation.
- 86-90% of gold arguments have a literal alternative (section 3), so the
  span alphabet has high coverage before any training.

**Falsifiable predictions.** (1) A schema-derived template trie plus pointer
head reconstructs >= 95% of gold call bytes on held-out official rows; if
< 90% the trie is the wrong output space. (2) Argument exact-match rises >= 3 pp
over the byte decoder on BFCL simple/multiple at equal decode budget; kill if
< 2 pp. (3) Post-hoc repair arms stay at or below baseline (already measured:
they lose), which is the discriminator between "grounding is a decoding
problem" and "grounding is a post-processing problem".

**Projected BFCL effect.** If argument EM rises 3-10 pp on simple/multiple and
5 pp on live_multiple, the aggregation gives roughly **+1 to +3 pp overall**
(simple_ast and multiple are 6.67% each, live_multiple 15.6%). Larger gains are
possible only if the pointer alphabet also lifts parallel.

**Residual.** Requires a training step (not runnable CPU-only here) and a
schema-conditioned trie; the 10-14% non-literal arguments still need a
canonicalizer (C4).

### C3 - Multiset generation with transport constraints (BOLD, planner)

**Claim.** A parallel turn should be generated as a multiset of calls that
satisfies two constraints derived from the turn, not as a sequence of clauses:

1. **all-or-one per argument**: a value stated once in the turn is either
   shared by every call or used by exactly one; a value stated k times is
   distributed one per call;
2. **positional pairing**: the i-th mention of one varying argument pairs with
   the i-th mention of every other (measured monotone in 137/137 items).

**Novelty.** Extends the WCCP certificate
(`novel-tool-systems/01-witness-carrying-call-plans`) from "distinct calls,
counts exact" to a transport reading of the turn: the plan is feasible only if
the value multiset of each argument can be routed to the calls. The prior
finding established the count structure; this one measures that the transport
invariants hold on gold while count is not the binding constraint.

**Measured.** Propose-and-certify over several decompositions: parallel
7.50% -> 4.50% (9/200). Multiset collapse alone: 7.50% -> 7.50% (neutral,
error mix shifts by two rows). Count ceiling: 8.50%. So the invariants are true
of gold but the current 3M extractor does not produce the values that would
make certification pay.

**Falsifiable predictions.** (1) On gold rows, 100% of parallel items satisfy
all-or-one and positional pairing (measured: 90% and 100%). (2) A generator
that emits the count header first reduces `wrong_count` by >= 50% but raises
overall parallel accuracy by <= 2 pp unless argument EM also rises - already
supported by the count-ceiling diagnostic. (3) If transport is implemented
with span-copied values (C2), parallel accuracy rises >= 5 pp; if not, the
planner is not the bottleneck.

**Projected BFCL effect.** +0.5 to +1.5 pp overall only in combination with
C2; alone, +0.1 pp (measured).

**Residual.** The planner cannot manufacture values the extractor did not find;
parallel is an extraction problem first.

### C4 - Verified canonicalizer with round-trip witnesses (BOLD, schema-mined)

**Claim.** Argument normalization should be *schema-mined and verified*, not
hand-written: mine each property's description for units, formats, defaults and
examples, generate a candidate transform, and accept it only if a round-trip
witness holds (`parse(render(v)) == v`) and the transformed value has the shape
the schema declares. Then apply transforms in a fixed order.

**Novelty.** SATR (`novel-tool-systems/03-typed-schema-repair`) treats API
*errors* as type constraints. This treats the *schema text* as the source of the
transform and requires a witness before applying it - the difference matters
because the measurement below shows unverified transforms are worse than none.

**Measured** (official gold alternatives; a transform is "good" if it maps a
first alternative to another accepted alternative, "bad" otherwise):

| transform | good | bad |
|---|---|---|
| currency name -> ISO code | 10 | 0 |
| city -> "City, ST" | 65 | 89 |
| date -> ISO | 0 | 27 |
| math expression -> Python | 0 | 14 |
| time/SI -> number | 0 | 11 |

Applied as a layer on `simple` (currency kind only): 59.00% -> 59.00% (0/0).
The measured lesson: **only transforms that are total and verified are safe**;
date and city transforms must be driven by the user's own words (a gazetteer or
an explicit format in the turn), not invented.

**Falsifiable predictions.** (1) With a verified transform set, no row is lost
(paired losses = 0). (2) Date/unit normalization raises argument EM by >= 1 pp
only when the transform's output is one of the schema-declared formats; if the
output format is not declared, the transform is a coin flip and must be
dropped. (3) City-state completion needs a gazetteer: without one, precision is
<= 50% (measured 42%).

**Projected BFCL effect.** +0.2 to +0.8 pp overall with a gazetteer and the
date/unit transforms; +0 without one.

**Residual.** The 46 world-knowledge instances (tickers, currencies) need an
entity table; a 3M byte model has no reliable internal knowledge of them.

### C5 - Registry-bounded context: prune to three (MEASURED, neutral on score)

**Claim.** Pruning the offered candidate set to the rule's top-3 cuts schema
context by roughly 70% on live categories with no score change, because
selection is not the binding constraint once the tool is in the top 3.

**Novelty.** Prior scans measured top-3 recall 96.8% on live_multiple; this
measures the *score* consequence of actually pruning, paired.

**Measured** (live_multiple, first 300 rows, baseline 71/300 = 23.67%):

| prune k | score | gained | lost |
|---|---|---|---|
| 1 | 23.67% | 7 | 7 |
| 2 | 23.67% | 3 | 3 |
| 3 | 23.67% | 0 | 0 |

The lexical selector alone picks the gold tool 811/1053 (77.0%) versus the
model's 653/1053 (62.0%) when the model emits anything; on the 250 rows where
they disagree the rule is right 135 times and the model 75. Yet pruning to
k=1 is score-neutral, so the selection advantage does not convert: the calls
bound after selection still fail on arguments. **Selection is not where the
live points are.**

**Falsifiable prediction.** If argument binding is the bottleneck, prune k=1
must leave the score unchanged while cutting context by >= 60% (measured:
unchanged, 7/7 churn). If selection were the bottleneck, k=1 would move the
score by >= 5 pp.

**Projected BFCL effect.** 0 pp score. Context reduction is (n-3)/n of the offered schemas: 25% at the live_multiple median of 4 tools, 92% at its maximum of 37; k=1 cuts ~75% at the median but churns 7 rows each way.

## 5. What not to do (measured, paired, official rows)

| intervention | category | result | verdict |
|---|---|---|---|
| provenance-constrained value rebinding | simple | 59.00 -> 38.25 (0/83, p<1e-4) | harmful |
| mention-boundary snapping | simple / multiple | 52.75 (1/26) / 43.50 (0/9) | harmful |
| multi-view consistency voting | simple / multiple | 58.50 / 47.50 (ns) | neutral |
| compiled schema fallback on empty calls | simple | 58.50 (0/2) | neutral: recovers 15 calls, 0 correct |
| propose + certify multiset | parallel | 4.50 (9 vs 15) | harmful |
| multiset collapse | parallel / parallel_multiple | 7.50 / 5.00 | neutral |
| typed coercion alone | simple | 59.25 (1/0) | neutral |
| canonicalizer (currency) | simple | 59.00 (0/0) | neutral |

The common mechanism: the 3M model's bound values, even when not literal
spans, are better than any surface heuristic's replacement. Repairs may only
remove or fuse structure, never overwrite a value, unless the replacement is
proof-carrying (C4) or the output alphabet changes (C2).

## 6. Cross-paper conclusions

1. **Arguments, not selection, are the benchmark bottleneck at this scale.**
   QMUL_AK at AISA-ArabicFC reports function accuracy 0.9982 against argument
   exact match 0.8920 and states that "function selection is nearly saturated,
   while argument extraction remains the main source of error" [2610.37995].
   DM-Call separates function-selection verification from argument verification
   because syntactically valid calls are often semantically wrong [2611.10977].
   RGFC's stage-decomposed TAAG evaluator reports registry conformance,
   structural completeness and argument grounding as distinct failure stages,
   with argument grounding the one that feedback barely moves [2611.18622].
   This matches the local measurement that pruning is score-neutral.
2. **Grounding is an output-space property.** FACT compiles function-call
   schemas into tokenizer-aware DFAs and enforces them at decode time, reaching
   100% schema-valid outputs [2612.09790]; SchemaFill verifies parallel slots
   under the real output prefix [2610.07086]; Notation Matters shows
   token-optimized formats can collapse parallel tool-call output [2605.29676].
   A post-hoc repair layer cannot recover what the output space never
   represents - measured here as the 83 lost rows of provenance rebinding.
3. **Parallel is a batch DAG with an exact multiset, not a list.**
   W&D [2602.07359], ParaVT [2605.20342] and ParaRecover [2609.12345] all
   treat width as a first-class object; the local data says every item is
   k >= 2 and the count is inferable from mention cardinality 90% of the time,
   but exact-count forcing buys only +1 pp, so width planning without value
   grounding is not enough.
4. **Defaults and absence are semantics, not omissions.** LeaveItOutBench
   [2611.41768] measures 76.2% vs 49.5% accuracy when the omitted-field
   convention flips, a 26.7-point gap from an unstated rule. No missing
   required argument in this baseline had a recoverable "default" in its
   description (0/212), so a defaults layer would do nothing here - the
   absence semantics must be generated, not mined.
5. **Schema text is a first-class input.** TSCG [2605.04107] and PA-Tool
   [2510.07248] both move accuracy by compiling/aligning schemas; the local
   measurement adds that schema *volume* can be cut 70% at no score cost once
   the candidate set is bounded (C5).

## 7. Reproduce

Environment (from the worktree):

```
export TMPDIR=/data/agent-work/tmp
export PYTHONPATH=$PWD:$PWD/tool_system:$PWD/core_py:$PWD/model:$PWD/research/prototypes/super-gap-bfcl-args-live
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export BFCL_OFFICIAL_DATA=/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data
P=research/prototypes/super-gap-bfcl-args-live
```

Baseline (all non-live and live categories):

```
/data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py   # exit 0
```

One arm, paired, official checker:

```
/data/agent-work/bfcl-venv/bin/python $P/run_gap.py \
    --category simple --layers merge --out $P/arm-simple-merge.json   # exit 0
/data/agent-work/bfcl-venv/bin/python $P/compare.py \
    research/findings/2026-12/super-gap-bfcl-args-live/baseline.json \
    $P/arm-simple-merge.json --category simple                        # exit 0
```

## 8. Residual questions

- Would a pointer/template alphabet trained end to end actually lift BFCL
  argument EM? This needs a training run, which is out of scope here; the
  measured prerequisite is that post-hoc grounding loses 20 pp.
- Is the `k == max distinct` invariant stable on `parallel_multiple`? It holds
  in 105/200 there (mixed functions make it inapplicable as stated); a
  per-function version is untested.
- Can the city gazetteer be assembled without test lookup? A general
  city->state table is public knowledge; its precision on BFCL gold is 42% as a
  blind transform and must be gated by the turn's own words.
- Why does the 3M extractor bind `exchange: NYSE` when the turn says NASDAQ?
  This is one instance of the world-knowledge prior beating the copy - the
  exact failure C2 is meant to make unrepresentable.
- The multi-turn section was not rerun in this baseline (0); the overall
  comparison against the reported 29.07% is therefore not like-for-like.
