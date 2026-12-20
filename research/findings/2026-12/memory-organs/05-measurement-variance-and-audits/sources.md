# Sources - Measurement variance and audits

## 2612.28614 - Proxiima (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Section 3: "swapping only the LLM judge between codex:gpt-6.2-astra@low and
  claude-haiku-5-5 shifts accuracy by 2.0-8.4 percentage points (kappa = 0.69-0.86),
  and does so differentially across arms (8.38 points on LoCoMo captioned full
  context vs. 6.43 points on 20-turn verbatim Fact retrieval)".
- Section 3: Haiku 5.5 -> Sonnet 5.5 reader "+2.4-4.8 points under the Codex judge
  (+2.7-8.6 under Haiku)"; k=20->50 "+2.1-3.5 points"; captions "+2.86 points on
  Codex (p = 0.0080)".
- Section 3: metric family "favor[s] full context by 6.9-8.1 points because
  Mem0's memory prompt elicits 2.36x longer Haiku replies ... whereas both LLM
  judges favor retrieval by 8.5-10.5 points".

## 2611.19199 - What Moves a LoCoMo Score? (2026-11-14)
- arXiv: https://arxiv.org/abs/2611.19199
- Abstract: "Changing only the judge moves a score by up to 7.2 points and
  changing only the answer prompt by up to 9.3."
- Abstract: "A blind human check of 150 answers finds the judges reliable when
  they agree, and the primary judge's errors on disputed answers working against
  Becos rather than for it."

## 2610.05343 - MemStrata (2026-10-04)
- arXiv: https://arxiv.org/abs/2610.05343
- Abstract: 475/500 (95.0%) LME-S and 1,400/1,540 (90.91%) LoCoMo source-aware vs
  463/500 (92.6%) and 1,205/1,540 (78.25%) reference-only "of the same answers".
- Abstract: "A same-seed replay of unchanged requests changed 1.5-2.3% of
  labels."

## 2610.22209 - Beyond Downstream QA: Rethinking How We Evaluate Agent Memory (2026-10-15)
- arXiv: https://arxiv.org/abs/2610.22209
- Abstract: "intrinsic and extrinsic evaluation diverge by an average of 16
  percentage points, with 44% of trajectories exceeding meaningful divergence
  thresholds."
- Abstract: false positives "(LLM compensation)" and false negatives "(retrieval
  bottleneck)".

## 2610.14952 - Do Personalized LLMs Need the Whole Conversation? (2026-10-10)
- arXiv: https://arxiv.org/abs/2610.14952
- Abstract: "for questions we generated ourselves from conversations, both judges
  answered about half correctly with no conversation at all, against a chance
  level of 25%."
- Abstract: "an oracle given only that evidence beats the full history by 15.6
  points".
- Abstract: retrieval "placing the relevant evidence in the context for only 61%
  of the questions".
- Abstract: "a relevance-filtered context ... with only 5% of the text, cutting
  the judge's input level by 20-fold".

## 2612.25039 - Lossless Is Not a Benchmark Score (2026-12-15)
- arXiv: https://arxiv.org/abs/2612.25039
- Abstract: "a text matcher found none of one PersonaMem-v2 category's 509 dev
  gold turns in the delivered context, and only one is verbatim in the ingested
  32k histories."
- Abstract: leaderboard rows "ran no compaction and no host ingest path".

## Why these papers

They provide independent, quantified sources of measurement variance (judges,
prompts, readers, captions, metrics, grading rubric), a framework for separating
intrinsic from extrinsic memory evaluation, an estimate of what is answerable
without any history, and a store/context audit that shows how far a leaderboard
row can be from what was actually delivered.
