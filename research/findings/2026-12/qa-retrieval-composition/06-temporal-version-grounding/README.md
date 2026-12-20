# Temporal grounding: version the evidence and stamp every unit with its date

## Claim

When the same identifier (article, fact, preference, session topic) has
different content at different times, retrieval that ignores time returns the
current version and fails confidently, no matter how good the reader is.
Making the index version-aware and conditioning retrieval on the query's time
is the largest single causal effect in this scan: about 3% -> 98% strict
accuracy. Two cheap sub-mechanisms matter independently: a date on every unit
(not once per session) and a deterministic date-equivalence policy at scoring.

## Mechanism

- **Aliasing:** the identifier is stable while content changes, so similarity
  search cannot distinguish versions.
- **Recency bias:** parametric memory and dense indexes over a current snapshot
  favour the newest version.
- **No temporal conditioning:** the query's implicit date is not used as a
  filter/feature.
- Fix: store versioned records with valid-from/valid-to, link supersession, retrieve
  with the date in the query context, and render dates per message.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2608.09393 FiscalQA Pro | 32,436 article-versions (1938-2031), 209 questions, 11 models. Parametric strict 3.0% (CI [1.4, 4.7]); static current-version RAG 2.7% ([1.3, 4.8]); static RAG retrieves the date-applicable version 0% of the time with 100% provenance (always cites a real, inapplicable version); oracle version 99.1%; end-to-end versioned retriever 98.3% ([95.9, 99.6]), gold version top-5 for 99%. Oracle-article vs end-to-end gap only 0.8 points, "concentrated on first-stage recall rather than version selection"; cross-encoder reranker adds nothing. |
| 2608.09393 | Query-windowed extract at 8,000 chars/article; uniform full-text prompting degrades oracle accuracy through long-context distraction. |
| 2602.04755 When Silence Is Golden | Time-relevant sub-context beats original context: GPT-4o TimeQA-Hard EM 39.95 -> 45.15; KGs extracted from context underperform putting context in the prompt. RL with CoT-SFT cold start on 1.5B beats GPT-4o by 3.46% / 5.80% EM on Easy/Hard; SFT induces overconfidence. |
| 2611.19199 LoCoMo score | Putting the session date on every message instead of once per session raises conv-47 from 67.3 to 73.3 overall and temporal 26.5 -> 44.1. A judge accepting dates within 7 days raises temporal 50.5 -> 58.3 (whole conversation) and 79.8 -> 81.9 (system). |
| 2611.40954 Vernier | Omitting session dates hurts dated dialogues by up to 2.74 pp. |
| 2609.09664 PRAGMA | Session-level retrieval beats turn-level for trajectory queries (Dense 45 -> 63 alignment; BM25 51 -> 68), while turn-level is better for corrective Event queries (Window grounding 24.33 -> 30.50). |
| 2612.28614 Substrate | Provenance-typed facts with retraction; deleting a fact retracts 165 listed descendants, yet judges still flag 28/23 disclosures among 69 responses - store-level deletion is not semantic silence. |

## Recurring pattern and effect sizes

- Version-aware retrieval: +95 points strict accuracy (2608.09393), the largest effect in the scan.
- Per-message dates: +6 points overall and +17.6 temporal on one conversation (2611.19199); up to +2.74 from date omission (2611.40954).
- Date leniency at judging: +2 to +8 temporal points, a scoring-policy effect, not a system improvement.
- Time-relevant sub-context: +5.2 EM over full context on hard temporal questions.

## Contradictions and limits

- The 98.3% result is a domain-specific, deterministic-nugget benchmark with a versioned corpus; generalizing to noisy conversational memory is not automatic.
- The residual error is first-stage article recall, not date resolution: versioning removes the temporal failure but not retrieval recall limits.
- Date leniency inflates scores; report the policy explicitly.

## Transfer to Rebar

**Organ:** add `valid_from`/`valid_to` and `supersedes` fields to memory
records, a version-aware retrieval channel that boosts records valid at the
query's implied time, per-message date rendering, and a deterministic temporal
answer normalizer (ISO + month/day/year + relative day counts).

**Expected LME effect:** the largest available on temporal reasoning and
knowledge updates; if Rebar's temporal coverage is .085 because of aliasing, a
version-aware channel could move it substantially. BFCL: date/time argument
validation and normalization for booking-style calls.

**Risks:** query-time inference (many LME questions have relative dates like
"last week"), version explosion, stale valid_to, and date leniency masking real
errors.
