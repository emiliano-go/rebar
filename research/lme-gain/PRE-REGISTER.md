# PRE-REGISTER: semantic span reader with abstention + attested copy

Date 2026-12-21. Worktree /data/agent-work/wt-lme-gain, CPU only.

## Question

Does a pretrained semantic span reader with abstention, reading verbatim
session memory (the same haystack the pipeline ingests) and copying only
attested spans, materially improve LongMemEval (oracle slice) EM/F1 when
composed with the existing Rebar pipeline?

## Why this and not another selector

The measured decomposition says selection inside the fact pool is already
perfect (`EM | pool = 1.0`) and the pool holds the gold for ~27% of rows.
Turn-level retrieval is not the binding limit either: BM25 turn-4000 already
puts the answer turn in evidence for ~44% of cases (saved ceiling report,
wt-lme-reader-model `ceiling500.json`). The binding limit is that no component
turns evidence into the exact value. A semantic reader that copies a span is a
different capability from the closed ranker/view/certificate families.

## Fixed a priori (no tuning on LME)

- Reader: `deepset/roberta-base-squad2` (primary; stronger SQuAD2 dev score
  than the secondary `deepset/minilm-uncased-squad2`), both reported.
- Evidence: turn-level TF-IDF over the case's own sessions, top turns up to
  4000 characters (the budget of the saved ceiling report).
- Decode: best start+end logit span, <= 16 tokens, must beat the model's own
  null (CLS) score.
- Value attestation: the copied span must be non-empty, <= 12 tokens, not all
  stopwords, and not a substring of the question.
- Composition: the reader answer replaces the pipeline answer only when the
  pipeline produced no answer at all (`pred == ""`).
- No training on LME of any kind; inference only. The reader never sees
  `answer_session_ids`, the evidence labels, or the gold answer.

## Primary metric and target

Official harness EM/F1 over the 500 oracle rows (answerable 470).

- Baseline (measured this session, `bench/lme-baseline.json`):
  EM 0.2362, F1 0.3204.
- Target: composed EM >= baseline + 0.05 (>= 0.286) with composed F1 no
  lower than baseline.
- Secondary confirmation: the harness's stable 20% held-out split
  (`split_cases(..., "heldout")`), reported separately.
- Kill: composed EM gain < 0.02, or any per-type EM drop > 0.02 on heldout.
- Judge: local conservative proxy (the only judge available offline); EM and
  judge agreement are reported together, and the proxy is labelled an
  approximation.

## What a positive would mean

The gain is a memory capability: verbatim episodic memory plus a semantic
span extractor that abstains and only copies attested values. It says nothing
about the fact-extraction pipeline, and a reader that fails on counting /
temporal aggregation is the expected residual.
