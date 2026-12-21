# Judge calibration on real LME rows: the 21-point gap is 13 points of judge disagreement, 4 of tiering, 3 of composition

Date 2026-12-21. Worktree `/data/agent-work/wt-memory-next` (branch
`research/memory-next-judge-cal`, base `d8c7bac0`, uncommitted experiment
files). CPU only. This is one report with two attempts: the pre-registered
Dynamic Engram port (negative) and the judge-calibration study that followed
it.

## TL;DR

- **Dynamic Engram port: negative.** Exact n-gram recall + count memory +
  pointer copy over the real 500-row memory store never beats the reader:
  best standalone variant EM .0553 vs base .2617, and overriding the reader
  drops EM to .1830 (V1) / .0574 (V2). No gate for a gain passes.
- **Judge calibration: the local judge is a high-precision, low-recall
  committer, not an accuracy estimator.** PPV .9773 (43/44), sensitivity
  .7288, specificity .9815. McNemar on the 16-vs-1 discordance p = .00027.
- **The headline .357-vs-.566 gap decomposes exactly** (on the 500-row
  sem-final arm): judge disagreement .1327 [.0708, .2035], tier aggregation
  .0442, row-set composition .0319. Only the first is an instrument
  disagreement; .0442 of the headline is T2 counting and .0319 is comparing
  different runs.
- **No calibrator at the pre-registered bar.** 5-fold CV accuracy: local
  .8496, `local OR f1>=tau` .8407, logistic .7611; C1-C0 bootstrap
  [-.0885, .0708] includes zero. G4 fails.
- **Corrected estimate (modeled, not measured).** Measurement-error
  correction of the shipped arm's .3574 gives **.4772 [.3802, .5880]** for the
  independent judge's yes rate, inside its own Wilson interval [.4308, .6120]
  on the paired rows. The qa_bench run's .3170 corrects to .4203
  [.3331, .5273], just below that interval.

## Attempt 1 - Dynamic Engram port (pre-registered negative)

Pre-registration: `dyn-engram/PRE-REGISTRATION.md`. Code:
`dyn-engram/dyn_engram.py`. Data: `sem-final.json` (500 oracle rows) and the
exact ingested session documents
`/data/agent-work/tmp/sem-final-work/qa_XXXX/docs/sNNN.md`.

Ported half of the paper (Zenodo 23803703): unbounded text store, exact n-gram
recall, per-question count memory, pointer copy at the output. Not ported: the
Engram-style gates and token-embedding injection into the reader, which the
paper obtains by training the model to read memories in general.

Command (exit 0):

```
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/dyn-engram/dyn_engram.py
```

| Variant | EM | F1 | judge | answered |
|---|---|---|---|---|
| base (saved arm) | .2617 | .3497 | .3574 | 384/470 |
| V1 exact-context copy | .0000 | .0071 | .0043 | 163/470 |
| V2 window-recall copy | .0553 | .0792 | .0617 | 466/470 |
| base -> V1 override | .1830 | .2509 | .2489 | 424/470 |
| base -> V2 override | .0574 | .0813 | .0638 | 470/470 |

Gates: G0 reproduce pass (.2617/.3574 exactly); G1 ceiling pass (gold
verbatim in store 258/470 = .5489); G2 gain **fail** (best delta -7.9 points);
G3 harm **fail** (loses 7.9 and 20.4 points); G4 speed pass (3.5 ms/row, docs
already on disk). V1 produced 0 exact gold spans; 307/470 rows had no
question n-gram of length >= 2 in the store, and when it fired its
continuation was almost never the gold. V2 fired on 466/470 rows, so its
spans were effectively unconditional. Copy from an exact n-gram store is not
enough without the trained reading pathway; the reader's own answer is better
than any copy I can build.

## Attempt 2 - Judge calibration

Pre-registration: `jcal/PRE-REGISTRATION.md`. Code: `jcal/jcal.py`, results
`jcal/results.json`. Data: `research/lme_llm_judge/results_pass1.json` (120
stratified rows, 113 answerable, local + independent labels), the full-500
runs `sem-final.json` and `qa_bench_main_full_local.json`, and JAME's tier
rules (`tool_system/lme_equivalence_tiers.py`).

Command (exit 0):

```
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/jcal/jcal.py
```

### Same rows, three instruments

| Instrument | Correct/n | Rate | Wilson 95% |
|---|---|---|---|
| local conservative proxy | 44/113 | .3894 | [.3045, .4815] |
| independent LLM judge, yes/no | 59/113 | .5221 | [.4308, .6120] |
| independent judge, tiered E (T0/T1/T2) | 64/113 | .5664 | [.4743, .6541] |

Cohen's kappa local vs independent .7020. Discordant pairs: 1 local-yes /
independent-no, 16 local-no / independent-yes; exact McNemar p = .0002747.
The tiered E reproduces JAME's 64/113 exactly.

### Gap decomposition

Headline `.5664 - .3574 = .2089`:

| Component | Value | Meaning |
|---|---|---|
| judge disagreement | .1327 [.0708, .2035] | same rows, yes/no instruments differ |
| tier aggregation | .0442 | T2 counts 5 rows the yes/no judge rejects |
| composition vs sem-final | .0319 | 120-row sample local rate .3894 vs full .3574 |
| composition vs qa_bench | .0724 | same, against the run the sample came from |

The .0442 tiering term is the difference between `.5221` and `.5664`: five
rows are T2 (judge-certified residual). At 24% sampling, neither the .522 nor
the .566 number is "the" independent accuracy; both are aggregation choices.

### Local judge error profile (independent judge as reference)

| | Value | Wilson 95% |
|---|---|---|
| sensitivity | .7288 (43/59) | [.6040, .8256] |
| specificity | .9815 (53/54) | [.9023, .9967] |
| PPV | .9773 (43/44) | [.8819, .9960] |
| NPV | .7681 (53/69) | [.6560, .8519] |

Per type, sensitivity: user .900, knowledge-update .875, assistant .750,
multi-session .750, preference .688, temporal .444. Temporal is the worst
(5 false negatives of 9 positives); preference has the only false positive
and the lowest NPV (.375).

### Calibration candidates (5-fold CV stratified by type, seed 0)

| Candidate | CV accuracy | Delta to C0 [95%] |
|---|---|---|
| C0 local | .8496 | - |
| C1 local OR f1 >= tau | .8407 | -.0088 [-.0885, .0708] |
| C2 logistic [f1, em] | .7611 | -.0885 [-.1770, .0000] |

Leave-one-type-out C1 is .8584 vs C0 .8496 (+0.9 points, n=113, not
significant). **G4 fails**: no candidate reaches +.05 with a lower bound
above zero. Cheap surface features cannot recover the 16 paraphrases the
lexical judge misses; they mostly add false positives.

### Corrected estimate (modeled)

Rogan-Gladen with tpr = .7288, fpr = .0185 from the 113 paired rows:

| Full run | Observed local | Corrected | 95% bootstrap |
|---|---|---|---|
| sem-final (shipped arm) | .3574 | **.4772** | [.3802, .5880] |
| qa_bench_main_full_local | .3170 | .4203 | [.3331, .5273] |

The correction assumes the local judge's error rates transport from the
120-row sample to the full run and that the independent judge is the
reference. Both are assumptions, so this is modeled, not measured.

### Gates

| Gate | Verdict |
|---|---|
| G1 same-row gap >= .10 | pass (.1327) |
| G2 local-yes PPV >= .90 | pass (.9773) |
| G3 tiering <= .05 | pass (.0442, barely) |
| G4 calibration gain >= .05, CI > 0 | **fail** (best -.0088) |
| G5 corrected estimate inside [.4308, .6120] | pass for sem-final (.4772), marginal fail for qa_bench (.4203) |

## Measured / modeled / open

- **Measured:** the engram scores; the three same-row rates; kappa; McNemar;
  the decomposition components (arithmetic on saved labels); the error
  profile; the CV accuracies; the tiered E (reproduced).
- **Modeled:** the corrected estimates and their intervals (transport and
  reference assumptions); the bootstrap intervals; the tiered E as an
  accuracy claim.
- **Open:** the independent judge's own error against humans (self-consistency
  bound .095 from JAME is not truth); whether error rates transport across the
  two full runs; whether a type-aware judge prompt closes the temporal and
  preference recall gaps; a calibrator trained on more than 113 paired rows.

## Sources followed

Fresh (all within 6 months of 2026-12-21), searched with `web_search`:

- [Agreement Measurement for Rubric-based LLM Judges: What to Report and
  Why](https://arxiv.org/html/2606.00093v2) (arXiv 2606.00093, v2 2026-07-31):
  protocol choice alone moves reported accuracy .551 -> .899 and carries
  kappa across zero without changing a verdict. This is the same failure mode
  as the .522/.566 binary-vs-tiered split measured above.
- [Can We Trust LLM Judges: Capability-Dependent Biases](https://arxiv.org/html/2609.12002v1)
  (2026-09-10): introduces a disagreement-based estimator of judge error rates
  from inter-judge agreement with no ground truth - the ground-truth-free
  version of the correction I used with the independent judge as reference.
- Semantic Scholar citation follow on 2606.00093 (one hop, 14 citing works
  returned). The closest to this study: "Agreement Without Alignment:
  Label-Free Rubric Clarification Increases LLM-Judge Consensus but Not
  Agreement with Humans" (2026) - consensus between judges is not truth, the
  same distinction as local-vs-independent agreement above; "Right Order,
  Wrong Scale: Auditing LLM Judges for Occupational AI Measurement" (2026);
  "The First Token Is Not the Verdict: Hidden Costs of Reading LLM Judges
  Without Generating" (2026). The API was rate limited (HTTP 429) on the
  first attempts and returned 200 later; the exact error body pointed at
  `https://www.semanticscholar.org/product/api#api-key-form`.

## Recommendation

Keep the independent judge as the accuracy instrument and report it with an
interval and its aggregation rule (yes/no vs tiered). Use the local judge only
as a commit signal: a local yes is worth .977 precision at .389 coverage, a
local no says almost nothing (NPV .768). The next calibration step needs more
paired labels, not a better feature - the 113-row paired set is what limits
every interval above.

## Commit policy, operationalised in the QA path

`commit_policy.py` applies the policy to the saved QA rows: commit when the
local judge says yes (optionally also when f1 >= tau), escalate the rest to the
independent judge. Command exit 0:

```
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/jcal/commit_policy.py
```

Measured on the 113 paired rows (realised accuracy is against the independent
labels and is .5221 for every tau by construction, because every escalated row
is judged):

| tau | committed | coverage | committed precision | escalation cost | realised acc |
|---|---|---|---|---|---|
| local yes only | 44 | .389 | .9773 | .611 | .5221 |
| .7 | 46 | .407 | .9783 | .593 | .5221 |
| .5 | 50 | .442 | .9400 | .558 | .5221 |
| .2 | 62 | .549 | .8710 | .451 | .5221 |

Projected escalation cost on the full 470 answerable rows (local labels only,
so accuracy cannot be realised there): sem-final .643 at local-yes-only, .504
at tau .2, .606 at .5, .638 at .7; qa_bench .683 / .543 / .645 / .677.

Policy decision: commit on local yes only (precision .9773, coverage .389,
61.1% escalation on the paired sample; 64.3% projected on the shipped arm).
Lowering tau to .2 buys 16 points of escalation cost for 10.6 points of
committed precision. The realised accuracy is the independent judge's label
rate, not truth; the cost is measured, the full-500 projection is modeled.
