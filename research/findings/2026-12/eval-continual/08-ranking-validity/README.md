# 08 - Pairwise rankings are voting systems with a difficulty structure

- **Date:** 2026-12-19
- **Confidence:** high (six papers: theory, a 1.8M-vote audit, and manipulation studies)
- **Promise for Rebar:** medium-high for BFCL-style pairwise comparisons; high for judge design

## Claim

A Bradley-Terry leaderboard compresses pairwise evidence into one number per item,
and that number makes strong promises: it fixes all pairwise odds (Luce's product
rule). Those promises fail in measurable ways. Near-copies are more decisive than
their scores imply, so odds between related models are systematically wrong even
when the order is right. The standard judge-quality proxies (position bias,
transitivity, agreement) are dominated by close pairs where inconsistency is
cheap, so they correlate weakly with ranking accuracy. And because BT aggregation
is equivalent to a Borda count, leaderboards are manipulable by strategic voting,
nomination, and prompting - each worth up to 15-20 places, combined up to 45.
Rankings should be reported with uncertainty sets, gap-stratified metrics, and
manipulation audits, and adaptive allocation should be used to spend comparisons
where they resolve something.

## Cross-paper evidence

1. **Luce's axiom fails for near-copies (2610.19095).** On 1.8M Arena votes,
   votes between versions of one model are 1.37x as decisive as Bradley-Terry
   predicts; between sizes of one generation 1.26x; between models of one lab
   1.12x. The effect survives tie, prompt, topic and timing checks and tracks
   wording/format similarity. Plain scores leave relatives' odds about 9% too close
   to even on held-out votes; a 4-6 parameter correction roughly halves this and
   predicts held-out votes better, mostly by modelling ties, while the leaderboard
   order barely moves. Frozen and carried to new releases, the odds gains were too
   small to establish.

2. **Proxies measure close pairs (2609.37577).** Under BT, a flipped close pair
   changes log-likelihood little and aggregate ranking little; a flipped far pair
   is strong evidence of error but barely moves the standard proxies. Empirically
   the proxies correlate only weakly with ranking accuracy against gold, so judge
   selection should use rank-gap-conditional metrics against human rankings.

3. **Leaderboards are hackable (2611.14769).** Because BT reduces to Borda,
   strategic voting (including votes on irrelevant models), strategic nomination
   (inserting copies of irrelevant models), and strategic prompting (choosing
   prompts where the target excels) each boost a model by up to 15-20 places;
   combined, up to 45. Anonymity is also easy to break.

4. **Adaptive allocation buys precision (2611.36603).** Formulating pairwise
   evaluation as sequential hypothesis testing with e-processes, and adaptively
   selecting both pairs and prompts, ranks LLMs using only 7-22% of the total
   evaluation budget while controlling Type-I error.

5. **Prediction-powered ranking under adaptive sampling (2611.13186).** Combining
   judge predictions on unlabelled prompts with adaptively collected human labels
   gives valid, tighter ranking inference (martingale CLT; weights shrink judge
   contribution when uninformative). If the judge is perfect, random sampling can
   vanish; if imperfect, continued random sampling is necessary for any regular
   estimator. An October 2026 Arena math snapshot had the top model's rank set
   spanning 1 to 29, and the top five's rank sets contained 27 possible ranks on
   average.

6. **Continuous evaluation needs accounting discipline (2611.28368).** An adaptive
   BT scheduler plus a game-balanced unified leaderboard with bootstrap intervals.
   The deployed scheduler saved 61.7% of episodes, but it counted each team-game
   episode as four records, overstating savings; the other eight games saved 61.9%.

## Recurring mechanism

Preference aggregation assumes a low-dimensional utility that generates pairwise
comparisons. Real comparisons violate it in a structured way (near-copies,
position, prompt distribution, strategic actors), and the violations concentrate
exactly where decisions are made. More votes reduce variance but do not restore
the model's assumptions; the fixes are better targets (gap-conditional), better
allocation (adaptive), and better uncertainty (rank sets).

## Contradictions and limits

- 2610.19095 finds order robust while odds are wrong; 2611.13186 finds rank sets
  huge. Both can hold: the point estimate of order is stable, the uncertainty
  around it is large.
- Manipulation magnitudes (2611.14769) assume an adversarial actor; they are upper
  bounds on what a benign leaderboard suffers, not estimates.
- Adaptive allocation (2611.36603) assumes the e-process can be evaluated quickly;
  at Rebar's scale the cost is the judge, not the generation.

## Implication for Rebar

For any pairwise judge data: stratify by score gap before reporting position bias
or agreement; report rank intervals rather than ranks; keep a random-sampling
floor if the judge is imperfect; and audit for nomination/voting effects when
comparing systems that were added at different times. For BFCL, prefer per-category
paired comparisons with intervals over a single overall percent.
