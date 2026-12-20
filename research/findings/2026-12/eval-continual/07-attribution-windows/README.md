# 07 - Attribute a gain to a stage, not a pipeline

- **Date:** 2026-12-19
- **Confidence:** high on the principle, medium on how to implement it at Rebar's scale
- **Promise for Rebar:** high (tells you which organ actually earned the gain)

## Claim

A final-score difference between two agent pipelines does not identify which stage
caused it: a better report can come from better retrieval, better writing, or both,
and the stages feed each other. The sound procedure is to define a comparison
window (one stage, several stages, or the whole agent), hold the entry distribution
and the observation channel fixed, and ask whether the comparison is admissible
before looking at scores. If nuisance outside the window cannot be bounded, the
comparison is refused; if the score gap does not exceed the combined sampling and
nuisance radii, it is undecided. This is more conservative than a conventional
significance test and it changes conclusions: in one study the top-ranked pipeline
was the only one given the target review's bibliography, and every comparison
involving it was inadmissible.

## Cross-paper evidence

1. **Compositional controllability (2609.32318).** A bound on the gap between the
   observed and controlled score difference depending only on nuisance outside the
   window (entry mismatch, exit-observation difference, protocol imbalance), plus
   an admissibility test applied before scores are inspected. In the BioLitBench
   case study, a conventional clustered, multiplicity-corrected analysis declared
   winners among seven published literature-review pipelines; the admissibility
   test refused a large fraction of pairs, including every comparison involving
   the top-ranked system, and seven of the conventional significant conclusions
   fell inside refused pairs. Under matched evidence, a stage-trained system had a
   certified rank interval above all evaluated published pipelines and the
   evaluated Claude and OpenAI agents, while its comparison with its own untrained
   harness remained undecided. An evidence-ablation control showed content
   readouts do not establish how a system used its evidence.

2. **Global geometry hides coordinate-level conflict (2612.23314).** In six
   phases of benign or preference-conflicting continual training on Qwen3-8B/14B
   LoRA, 46.6-49.2% of coordinates carried positive local risk while 93.6-95.4% of
   opposing contributions canceled globally. A global norm or cosine says "no
   interference" while half the coordinates are harmful. Projecting the update
   onto the preference-safe cone improved held-out preference accuracy by 6.07
   points (benign) and 4.22 (conflict) over unconstrained training, and a
   direction-preserving norm-matched control did not reproduce it (5.91 / 3.93
   points). The evaluator caution is equally important: an independently
   calibrated reward model did not consistently reproduce the likelihood gains,
   and at 14B the behavioural contrast was unfavourable despite a likelihood gain.

3. **Proxy inversion in a real adaptation pipeline (2611.37140).** Validation loss
   diverged from generation quality after epoch 1, and the model with the highest
   character F1 had the worst objective knowledge loss. Chained incremental
   adapters lost to the base model on 1,359 uncontaminated objective items, while
   the open-ended proxies rewarded textbook-style mimicry. The structural fix
   (fresh start, higher rank, larger effective batch, grounded verification gate)
   eliminated the loss - but the 144-item judge called it a tie and it was
   discarded. Attribution by proxy picked the wrong stage and the wrong model.

4. **Certified partial orders (2612.04061).** Propagating audit, contamination and
   finite-sample bounds yields clean-performance intervals and certified partial
   orders; coarse tiers are certified while close comparisons are not. A ranking
   with an explicit "undecided" set is the honest output of a pipeline comparison.

## Recurring mechanism

Stages are coupled through their inputs, so a final score is a sum of stage effects
plus cross-terms that do not cancel. Holding inputs fixed (a sealed entry artifact)
and scoring at the stage exit removes the cross-terms; global summary statistics
(norm, cosine, average score) then hide whatever is left at the coordinate or item
level. Attribution therefore needs both a matched entry and a fine-grained readout.

## Contradictions and limits

- Compositional controllability can refuse so many comparisons that little is
  certified; its value is honesty, not power.
- Coordinate Mortality is an objective-specific control: it improves the
  likelihood-based preference metric but was not reproduced by an independent
  behavioural evaluator at 14B.
- Window definitions require a semantic interface between systems; for Rebar this
  is easiest at the organ boundary (retrieval output, reader input).

## Implication for Rebar

Instrument the pipeline at organ boundaries and log the intermediate artifacts.
When claiming "the memory organ gave +X", run the reader with and without the
organ's output on the same items, and run the organ with a frozen reader. Report
stage-level effects with intervals, and state which comparisons are inadmissible
because the arms saw different evidence. A whole-pipeline number is a product
statement, not an attribution.
