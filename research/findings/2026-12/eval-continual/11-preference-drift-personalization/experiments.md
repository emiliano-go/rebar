# Experiments - Personalization and preference drift

## E1 (executed, CPU) - expression-invariance pairs

- From saved preference-slice items, build pairs that differ only in surface
  expression: typo injection, clause reordering, synonym substitution, and
  formality shift, with the intent and entities held fixed.
- Measure the change in the system's answer (exact match) and in retrieval rank
  (Kendall tau of the top-5 evidence).
- Report per-transformation deltas and their intervals.
- Decision rule (2610.32164): a transformation that changes the answer on more
  than 10% of items is a representation bug, not a preference signal.

## E2 (executed, CPU) - dueling-bandit regret

- Simulate 30 users with hidden 2-D preference vectors over 4 personas, sessions
  of 5 questions, pairwise feedback.
- Compare random pairs, an epsilon-greedy dueling policy, and a mixture-prior
  policy with a shared prior learned from earlier users.
- Report excess regret over a per-user oracle on held-out users.
- Decision rule: a personalization mechanism must beat random and approach the
  oracle; report the fraction of oracle performance, as the paper does (54-57%).

## E3 (plan) - preference belief-state audit

- After each session, dump the stored preference state: value, source, time
  stamp, confidence, and conflict flags.
- Inject a contradictory preference and check whether the store marks a conflict
  or silently overwrites.
- Decision rule (2612.23314): a global "preference score" is insufficient; the
  audit must show per-item local risk, not just the aggregate.
