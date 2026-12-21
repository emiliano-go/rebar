# Pre-registration - span selection on the gold-in-store subset

Date 2026-12-21, worktree `/data/agent-work/wt-memory-next`. CPU, saved rows.
Baseline: saved arm EM .2617 on 470 answerable rows. Target: >= .36 (+.10).
Data: `sem-final.json` and the ingested documents. Population: the 258/470
answerable rows where the normalised gold is verbatim in the store.

Candidate extraction is gold-blind: top-4 question-overlap windows (32 tokens),
all stopword-bounded token spans of length 1-8 inside them. Selector: L2
logistic on 7 cheap features (length, question IDF overlap, window score,
distance to anchor, answer-shape match, capitalised, has digit), 5-fold CV by
row, threshold tau chosen inside each training fold for EM with fallback to
the saved prediction.

Gates: G1 candidate recall >= .80; G2 selector top-1 EM on the subset >=
subset baseline + .10; G3 overall EM with fallback >= .36; G4 override policy
must not drop judge accuracy below the baseline and must report answered
rate. A failure of G2/G3 is an exact negative, reported as such.
