# 06 - Report the variance budget, not just the mean

- **Date:** 2026-12-19
- **Confidence:** high (multiple independent measurements of run-to-run and judge variance)
- **Promise for Rebar:** very high (decides which mechanism differences are real)

## Claim

At Rebar's scale, the dominant term in a benchmark delta is often not the mechanism
but the measurement: seed, decode configuration, judge noise, and the number of
items. A single run cannot distinguish a 2-point organ effect from noise. The
minimum credible report is a paired, per-item interval over questions (not a
pooled binomial interval over all rollouts), several seeds, and a statement of the
judge's resolution - the smallest effect it can detect at a given power. Agent
memory makes the problem worse: pass rates across seeds can have standard
deviations of up to 41 points with memory versus at most 5 without.

## Cross-paper evidence

1. **Pooled binomial intervals target the wrong object (2611.21266).** For a fixed
   benchmark the target is the empirical law over its problems; iid-calibrated
   intervals target a super-population and are conservative for the fixed set,
   while a pooled binomial interval is about twice too wide for the fixed problem
   set and about twice too narrow for new problems (Zhou et al. 2026, as cited).
   pass@k and "share solved" are only partially identified from m rollouts: for
   k > m only lower bounds are supported. The proposed variance-adaptive region has
   finite-sample simultaneous coverage and was narrower than a two-stage plug-in
   band at every n (median width ratio 0.60 at n=512) but not narrower than a
   pointwise asymptotic interval; a plug-in bootstrap undercovered in 41 of 135
   simulation cells.

2. **Seeds and pipeline defaults move whole result sets (2612.09347).** One shared
   decode seed shifted result sets by more than their confidence intervals: a cost
   ratio of 0.74 / 0.94 / 0.66 at three seeds against a CI half-width of at most
   0.03. Drawing a seed per request cut the cross-run accuracy range from 12.2
   points to at most 1.7. A blocked training order changed one cost ratio from 0.79
   to 0.30.

3. **A 144-item judge has a resolution ceiling (2611.37140).** With position-
   swapped pairwise judging and an indecisive rate that rises as candidates
   converge, the 80%-power minimum detectable effect of a 144-item benchmark is
   several points. A model that eliminated statistically significant forgetting
   (versus base, exact McNemar) was returned as an exact tie by that judge and
   discarded. The finding is not "the judge is biased" but "the judge cannot see
   the effect at this n".

4. **Certification separates measured from assumed variability (2612.04061).**
   RankSentry propagates audit, contamination and finite-sample bounds into
   clean-performance intervals, certified partial orders, and FDR-controlled
   deployment gates, certifying no-go decisions and abstaining otherwise. Across
   code, instruction-following and judge leaderboards, coarse tiers are certified
   but close comparisons are not: "too close to decide" is the correct output.

5. **Memory makes agent outcomes path-dependent (2612.10884).** Across 9 models
   with in-context carryover, an agent-managed file store and Mem0, pass rates
   varied across seeds with standard deviations up to 41 points with memory versus
   at most 5 without. A memory audit of over 10k read/write events found agents
   storing task-specific or incorrect conclusions and reapplying them without
   checking whether they still hold.

## Recurring mechanism

Variance enters through several independent channels (item sampling, seed/decode,
training order, judge), and they do not cancel. Pooling rollouts as if they were
iid hides the between-question term; a single seed hides a shared shock; a small
judge set hides the resolution floor. Paired designs (same items, both systems) are
the only ones that remove the item term, and multiple seeds are the only ones that
estimate the seed term.

## Contradictions and limits

- 2611.21266 is a statistics paper: it argues coverage properties, and its own
  width comparisons are mixed (better than a plug-in band, worse than a pointwise
  asymptotic interval on real pools).
- 2612.09347's variance magnitudes come from small models and a single training
  recipe; the direction of the lesson transfers, the exact sizes do not.
- The 41-point memory seed SD (2612.10884) is on hard agent workflows, not LME;
  it is an upper warning, not an estimate for Rebar.

## Implication for Rebar

For every organ comparison: >= 3 seeds (5 for small effects), paired per-question
bootstrap intervals, the same judge version across arms, and a power statement for
the judge. Report a table of variance components (item, seed, judge) alongside the
mean. Treat any delta whose interval crosses zero as undecided, and never promote a
mechanism on one run - the 24.89 EM / 34.06 F1 point estimate itself has an
interval of several points at LME's size.
