# 01 - A benchmark score is a protocol, not a model property

- **Date:** 2026-12-19
- **Confidence:** high (four independent audits, three of them multi-benchmark)
- **Promise for Rebar:** high for measurement; no direct accuracy gain

## Claim

A number labelled "LME 24.89" or "BFCL 23.96%" is the output of an instrument: prompt
set, scorer, judge model and version, scoring prompt, rubric, scale, threshold,
answer parsing, harness, and aggregation rule. Change any of those and the number
moves - often by more than the effect of the mechanism you are trying to evaluate.
The practical consequence is that comparisons are only valid between runs that share
the instrument, and a claim is only valid for the construct the instrument actually
measures. Report the instrument with the score, and never compare across harnesses
or judge versions without a bridging run.

## Cross-paper evidence

1. **Scorer choice contributes more variance than prompt set (2611.39000).** A fully
   crossed design - 5 safety benchmarks x 5 scorers x 13 open models, with each
   response generated once and reused across all scorers - finds scorer-swap
   variability above prompt-swap variability for 8 of 13 models. Model ranks at the
   extremes are stable (rank SD <= 0.78), but the seven middle-ranked models have
   rank SD 1.30-2.57; the worst are domain fine-tunes (one spans 9 rank positions).
   A near-ceiling scorer (ForbiddenQuestions) turned out to be the source of the
   ceiling, not its prompts: the same prompts scored far lower under other scorers.

2. **Published evaluation records do not record the instrument (2612.11906).**
   Harmonizing 46,559 records from 12 public sources (7,398 models, 1,954
   benchmarks): no source records the scoring mode as a field, and none of the ten
   leaderboard interfaces identifies the evaluation harness. Only 0.69% of
   model-benchmark pairs are reported by more than one source, and 58% of those
   differ by more than 5 points, sometimes by more than 30, with no metadata to
   explain the difference. Gemma-2-9B on BBH is 34.10 on Open LLM Leaderboard v2
   (3-shot log-likelihood, normalized) and 68.20 in the Gemma reports (chain-of-
   thought generation, raw scale). Re-running the leaderboard configuration
   reproduces its score within 0.11 points: both are reproducible, neither is
   comparable. In a controlled GSM8K experiment, prompt format alone explained 27%
   of score variance while sampling temperature explained less than 1%.

3. **Reference drift and undocumented conventions can reverse conclusions
   (2611.23419).** Across 353 released rate-distortion curves from 36 repositories
   and a re-measurement of 8 codec releases (28,193 encode-decode records),
   different reference-software runs change BD-rate by up to 3.56 points, and
   published numbers order 10 of 55 method pairs differently from a common
   computation. Under consistent measurement, one method's 1.00% lead becomes a
   1.43% deficit; changing only image padding reverses a comparison; most gaps
   narrow under a different perceptual metric. Aggregate curves also hide per-image
   variability: an optimistic assumption calls 12.0% of comparisons between equally
   good codecs significant at a nominal 5%, and calibrated planning numbers say
   aggregate curves cannot support differences below about 2.15%, 1.64% and 1.05%
   on the three test sets.

4. **Even a pre-specified comparison can be dominated by pipeline defaults
   (2612.09347).** Three pitfalls changed the size of every effect and the
   direction of one headline: a rule-based grader wrongly rejected up to 24.5% of
   the untouched model's answers and almost none of the trained models' (a bias in
   favour of training; after correction an apparent 50-point science gain fell
   below 3); one shared decode seed moved whole result sets beyond their confidence
   intervals (cost ratio 0.74 / 0.94 / 0.66 at three seeds against a half-width of
   0.03); and training examples ordered by source confounded targets with order
   (one cost ratio moved from 0.79 to 0.30 after shuffling). The pre-specified
   directions all held afterwards, but several effect sizes did not.

## Recurring mechanism

The instrument has many knobs, and the knobs interact. The three most consequential
classes seen across these papers are (i) the scorer/judge and its rubric, (ii) the
reference implementation or harness version, and (iii) the data-ordering and
decoding defaults that silently couple items together. None of them is visible in
the final score, and all of them are cheap to record.

## Contradictions and limits

- 2611.23419 finds reference drift can reorder 10 of 55 pairs, while 2612.11906
  finds most cross-source disagreements are untraceable rather than wrong. Both
  agree the problem is metadata, not necessarily bad faith.
- 2611.39000's crossed design does not separate judge model from rubric from scale;
  it shows the scorer-side bundle matters, not which part.
- 2612.09347's pre-specified plan hash was recorded by the authors but not publicly
  registered, so a reader cannot verify its timing.

## Implication for Rebar

Rebar's LME and BFCL numbers should always be reported with a protocol card: judge
model and version, scoring prompt, rubric, scale, parsing rules, harness commit,
decoding parameters, and number of repeats. Before attributing any delta to an
organ, re-run the baseline with the new harness and the old model (and vice versa).
At 23-32% absolute scores, a scorer-side swing of a few points is larger than most
organ effects.

