# 09 - Instrument coverage and utilization; a benchmark row may measure another system

- **Date:** 2026-12-19
- **Confidence:** high (four papers, one direct gold-in-context audit)
- **Promise for Rebar:** very high (the first thing to fix before any organ work)

## Claim

Two decompositions are needed before attributing a failure to a model. First,
coverage (is the necessary evidence in the context?) versus utilization (given the
evidence, does the reader answer?). Second, whether the benchmark run measured the
system you ship: a leaderboard row can come from a different harness, a different
reader, or a context that never contained the gold evidence. In one audit, a text
matcher found none of one benchmark category's 509 dev gold turns in the delivered
context, and only one was verbatim in the ingested histories. In another, all
revisions reached the store yet only 2 of 37 fully-marked conversations answered
correctly. Coverage is necessary but not sufficient; store correctness and context
construction are separate stages that must be measured separately.

## Cross-paper evidence

1. **A leaderboard row can be evidence about a different system (2612.25039).**
   The rows carrying a memory plugin's name came from an adapter that wrote the
   store directly, with no host: no compaction, no host ingest path, and they
   tested full-text plus vector retrieval over raw messages and a 1,200-character
   session prefix - not the plugin. Among reproduced scores it placed 2nd of 13 on
   a benchmark used in development, led another by 1.08 and 3.57 points whose
   uncertainty those data cannot estimate, and placed 5th-8th on three others. The
   gold-in-context check is the killer: none of 509 dev gold turns of one
   PersonaMem-v2 category were present in the delivered context.

2. **Hidden forgetting behind open-ended proxies (2611.37140).** Six chained
   incremental adapters lost to the base model on 1,359 uncontaminated objective
   items (exact McNemar) while validation loss and character F1 rewarded style
   mimicry. Chained adaptation also drifted format compliance (probability mass on
   option tokens). The structural fix eliminated the loss but was rejected by a
   low-resolution judge.

3. **Inputs must be matched for a comparison to mean anything (2609.32318).**
   Compositional controllability refuses comparisons whose entry distributions
   differ. In the case study the top-ranked pipeline was the only one given the
   target review's bibliography, so its advantage does not isolate pipeline
   quality; the admissibility test refused every comparison involving it.

4. **Validity is a four-stage contract (2612.28115).** Preserving current validity
   requires detection, state transition, context construction (no unresolved stale
   assertion enters as current evidence), and readout - conjunctively. An LLM
   extraction memory met the supersession marker on all 30 single-event items yet
   served a superseded value in 46% of eight-relation conversations; a snapshot
   arm where all 400 revisions reached the store answered only 2 of 37 fully-marked
   conversations correctly. Passing one stage certifies nothing about the rest.

## Recurring mechanism

Scores are computed on the context that was actually delivered, not on the store
the designer imagines. Failures can enter at ingestion, at retrieval, at packing,
at reading, or at scoring, and the final number conflates them. The only way to
separate them is to log the intermediate artifacts (store contents, retrieved set,
packed prompt) and score each stage, plus a gold-in-context check.

## Contradictions and limits

- Coverage being "solved" on one benchmark (DISCERN's ENT-310, finding 14) does not
  generalize: it was saturated there and the remaining failures were resolution.
  On LME-style multi-session data, coverage is often not saturated.
- Gold-in-context audits depend on a matcher; a strict matcher can under-count
  paraphrased gold. The 2612.25039 audit reports exact/verbatim matching, so
  "none" means no verbatim turn, which is already damning for a long-context task.

## Implication for Rebar

Before changing any organ, run the three-way audit on 100 LME items: (i) is the
gold answer span in the packed context verbatim or by a defined paraphrase rule?
(ii) is the current value in the store (not just retrievable)? (iii) given a
gold-only context, does the reader answer? Report coverage, store currency,
utilization, and final accuracy as four numbers. Any failure attributed to the
reader without this table is a guess.
