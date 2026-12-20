# Evaluation methodology and continual learning - index

Scan date: 2026-12-19. Window: 2025-12-19 to 2026-12-19, prioritizing 2026-09..12.
Outputs are research notes only; no product code was edited. 53 papers read (full
text or abstract plus results), 15 synthesized findings, each in its own folder with
`README.md`, `sources.md` and `experiments.md`. Three experiments were executed
(CPU, numpy/stdlib) - in findings 06, 12 and 15; the rest of `experiments.md` files
are specified plans.

Ranking is by expected value for Rebar (promise x confidence), not by paper
prestige. Promise is how much it could change a decision or a number at 3.08M
parameters; confidence is how well the evidence supports the claim.

## Ranked findings

| Rank | Finding | One-line claim | Confidence | Promise |
|---|---|---|---|---|
| 1 | [06 - Variance budget](06-variance-budget/README.md) | One run cannot separate a 2-point organ effect from noise; report paired per-item intervals, several seeds, and the judge's resolution. | High | Very high |
| 2 | [09 - Coverage/store/utilization](09-coverage-vs-utilization-instrumentation/README.md) | A benchmark row may measure a different system than the one shipped; log the store, the packed context and the reader separately. | High | Very high |
| 3 | [01 - Protocol, not property](01-protocol-not-property/README.md) | A score is the output of an instrument; report the instrument and bridge harnesses before comparing. | High | High |
| 4 | [02 - Validate the instrument](02-validate-the-instrument/README.md) | Raw judge numbers are biased and overconfident; correct with per-class error rates on blinded human labels. | High | High |
| 5 | [03 - Rubric underdetermination](03-rubric-underdetermination/README.md) | Judges silently complete missing trade-offs and follow numeric anchors; probe reversal, negation and irrelevant text. | High | High |
| 6 | [12 - Recoverable forgetting](12-recoverable-forgetting/README.md) | Bounded state is fine if the verbatim record is kept and the model knows when to re-read; loss hides memory collapse. | Medium-high | High |
| 7 | [13 - Reconstructability deletion](13-reconstructability-deletion/README.md) | Deleting a fact means cutting every derivation route and auditing by reconstruction, identity and path coverage. | High | High |
| 8 | [14 - Compositional admission](14-composition-breaks-admission/README.md) | Per-item admission passes systems that violate policy in combination; track provenance, authority and identity across artifacts. | High | High |
| 9 | [04 - Panels are not better](04-panels-not-better/README.md) | Majority-vote judge panels can trail one calibrated judge; aggregate agreement hides subpopulation failures. | High | Medium-high |
| 10 | [08 - Ranking validity](08-ranking-validity/README.md) | BT rankings are Borda-style voting systems: gap-stratified metrics, rank intervals, manipulation audits, adaptive allocation. | High | Medium-high |
| 11 | [05 - Contamination channels](05-contamination-channels/README.md) | Five leakage channels; retention is not inflation; uniform contamination inflates but rarely reorders. | High (taxonomy) / Medium-high (magnitudes) | High |
| 12 | [15 - Oversight and approval](15-oversight-and-approval/README.md) | Approval guardrails are ROC operating points, and the confidence that gates review can be forged; audit selective risk of the auto-approved region. | High | High |
| 13 | [10 - Non-stationarity regime](10-nonstationarity-regime/README.md) | Passive tracking does not transfer to reactive environments; evaluate continual adaptation in the deployment regime. | Medium-high | Medium-high |
| 14 | [07 - Attribution windows](07-attribution-windows/README.md) | Attribute a gain to a stage with matched entry artifacts and admissibility checks, not to the pipeline. | High (principle) / Medium (implementation) | High |
| 15 | [11 - Preference drift and personalization](11-preference-drift-personalization/README.md) | Separate intent from expression; evaluate personalization by regret on held-out users; audit drift per coordinate. | Medium-high | Medium |

## Cross-paper patterns

1. **The instrument is the finding.** In every cluster - judges, contamination,
   variance, ranking, memory audits - the largest reported effects came from
   changing the measurement, not the system: 34.1 points between two Gemma-2 BBH
   scores, 24.5% of answers rejected by a biased grader, a 1.00% lead becoming a
   1.43% deficit under consistent measurement, 9%-81% unsupported judge winners
   on conflicts. At 23-32% absolute scores, Rebar's measurement choices are bigger
   than its organ effects.

2. **Aggregate numbers hide the region that decides.** Aggregate calibration stays
   flat while selective risk in the auto-approved region rises fourfold
   (2612.26080); global geometry says "no interference" while 46.6-49.2% of
   coordinates are harmful (2612.23314); overall judge agreement hides language
   and criterion failures (2611.30925); a leaderboard rank hides a rank set
   spanning 1 to 29 (2611.13186). The remedy is always the same: report the
   stratum, the region, or the interval.

3. **A passing check certifies one stage.** The four-stage validity contract
   (detection, state transition, context construction, readout) is conjunctive:
   a memory can mark every supersession and still serve the stale value in 46% of
   conversations (2612.28115). Retrieval audits pass while raw database queries
   still return deleted facts (2612.21492). Per-item admission passes while
   composition violates policy (2610.35082). Coverage can be 100% while
   utilization is not.

4. **Shortcuts are the default, and they are directional.** Rule-based graders
   favour training (2612.09347); open-ended proxies reward style mimicry while the
   objective anchor falls (2611.37140); answer-only accuracy over-credits reasoning
   (2612.02543); panels amplify shared bias (2612.11523). Because the bias has a
   direction, it will be exploited by any selection loop.

5. **Retention, inflation and recoverability are three different quantities.**
   Exposure leaves an item-specific trace in every model while accuracy inflation
   depends on dose (2612.13256); a bounded state retains 10% of a stream but
   recovers 100% from a verbatim shelf (executed in finding 12); contamination
   inflates absolute scores but rarely reorders (2609.02899). Any single number
   conflates them.

6. **Composition, identity and time are relations, not attributes.** The failures
   that survive per-item checks are joins: two speakers' mothers merged
   (2612.25673), two skills jointly violating policy (2610.35082), an old value
   outranking its replacement (2612.28115). Stores must keep provenance, link
   confusable entities, preserve validity windows, and resolve at read time.

7. **Safety mechanisms have utility costs and attack surfaces.** A no-false-
   negative approval gate saves almost nothing (2612.21585); caution-first
   prompting raises over-abstention on fabricated warnings while clean accuracy is
   unchanged (2611.14864); a checklist increases unsafe actions for small models
   (2612.05236); confidence gates are forgeable through the advisory channel
   (2612.26080).

## Contradictions and tensions

- **Contamination reorders vs does not.** 2609.02899 finds rank correlation 0.997
  under uniform contamination, while 2611.23419 and 2612.11906 find reference and
  harness drift reordering pairs. Resolution: contamination is one source of
  score movement; differential contamination and protocol drift are the others.
- **Panels vs single judges.** 2612.11523 finds the majority behind one calibrated
  judge; classical jury theory says independent judges help. Resolution: the gain
  depends on error correlation and panel composition, which must be measured.
- **Rank order vs rank uncertainty.** 2610.19095 finds order robust while odds are
  wrong; 2611.13186 finds huge rank sets. Both hold: the point estimate is stable,
  the interval is wide.
- **Reasoning fixes rule execution but not specification.** 2611.28940 shows
  reasoning judges nearly eliminate vector violations, while 2611.25588 shows
  scale-direction failures persist. Resolution: missing premises are not a
  reasoning deficit.
- **Memory helps vs memory hurts.** 2612.24831 doubles LongMemEval for a long-
  context agent, while 2612.10884 finds 41-point seed swings and unvalidated reuse.
  Resolution: recoverable, curated memory helps; unchecked accumulation adds
  variance.

## How to measure and improve Rebar reliably

Current anchors: LongMemEval ~0.2489 EM / 0.3406 F1; official BFCL 23.96-24.46%.
All of the below are measurement changes first, mechanism changes second.

1. **Freeze and report the instrument.** For each run record judge model and
   version, scoring prompt and rubric hashes, scale and threshold, parser, harness
   commit, decoding settings, dataset revision, and repeat count (finding 01).
2. **Bridge before comparing.** Score one baseline and one candidate under both
   the old and new harness; report the difference-in-differences. If the harness
   effect exceeds the organ effect, the comparison is undecided (findings 01, 07).
3. **Use a paired, per-question interval with >= 3 seeds.** Pooled binomial
   intervals target the wrong object; the judge's 80%-power MDE at 144-400 items
   is several points (finding 06).
4. **Validate the judge on blinded human labels before using it as a gate.**
   Report per-class sensitivity/specificity and the corrected estimate with an
   interval that includes judge-error uncertainty (finding 02).
5. **Probe judge invariance.** Scale reversal, negation of gold claims, irrelevant
   addition, and conflict items with no specified trade-off. A judge that fails
   these cannot gate organs even if it agrees with humans on average (finding 03).
6. **Prefer an independent LLM judge, but audit the panel.** If several judges are
   used, estimate their error correlation on labelled items and compare the panel
   against the best single judge; never assume vendor diversity means independence
   (finding 04).
7. **Audit contamination per channel, with within-item controls.** Direct,
   derivative, temporal, distributional and acquired leakage; report retention and
   inflation separately; "unknown" fails closed (finding 05).
8. **Instrument the pipeline at organ boundaries.** Log store contents, retrieved
   set, packed context, and a gold-only reader ceiling. Report coverage, store
   currency, utilization, and final accuracy as four numbers (finding 09).
9. **Attribute at stage level.** Run the reader with and without the organ's
   output on the same items; run the organ with a frozen reader; report the
   interaction term and refuse comparisons with unmatched entry artifacts
   (finding 07).
10. **For BFCL, treat the 400-case subset as a survey.** Report per-category
    paired intervals, the power table, and the official aggregation; do not tune
    on a single overall percent (findings 06, 08).
11. **Gate on masked and shuffled controls.** Mask the evidence the mechanism is
    supposed to use (it should hurt), shuffle the order of evidence (it should not
    help), and swap the gold list with another item's (generic credit should not
    survive). These are the swap-test and anchor-invariance ideas of 2612.23106
    and 2609.02899 applied to LME.
12. **Before shipping a mechanism, run the adversarial audit of the metric it
    optimizes.** If the judge is the target, assume it will be gamed: test length,
    format, position, and scale perturbations on the same items.

## Residual / not settled

- **Scale transfer.** Almost every paper here is at 0.6B-35B or on synthetic
  testbeds; Rebar is 3.08M. Direction of effects should transfer, magnitudes
  should not. Every number in these notes is an upper bound until re-measured.
- **No Rebar model runs.** No local model serving was in scope, so no LME or BFCL
  prediction was generated for this scan. The three executed experiments are
  synthetic mechanism checks; the rest are specified plans.
- **Judge access.** The local judge was not available for probing; findings 02-04
  propose the probes but do not report Rebar-specific judge numbers.
- **Memory-organ internals.** I read the memory literature but did not inspect
  `.rebar` stores in this session; finding 09's audit is a plan, not a result.
- **Not covered deeply.** RL algorithms, speech/multimodal byte models, and
  long-form agent benchmarks beyond tool use. Several strong 2026-12 papers in the
  sweep (e.g., TOSS 2612.25962) were read only at abstract level and are not used.
- **Access notes.** The arXiv API was intermittently rate-limited (HTTP 429); two
  queries were served via HTTPS after backoff. Four papers had no HTML full text
  and were read at abstract level from metadata. Memory MCP timed out on the first
  call, so prior-session memories were not consulted; prior findings were read
  from `research/findings/2026-12/*/INDEX.md`.
