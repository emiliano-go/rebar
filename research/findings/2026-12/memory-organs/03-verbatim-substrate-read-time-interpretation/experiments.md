# Experiments - Verbatim substrate

## E1 (plan) - irreversible transform vs retained substrate at equal read budget

**Question.** At the same number of tokens shown to the reader, does an
irreversible write-time summary/extraction beat retrieving the original turns?

**Data.** LongMemEval-S (500), LoCoMo (1,540), and a BEAM-1M subset if available.

**Conditions (same reader, prompt, judge, and token budget B = 4k):**

| id | write path | read path |
|---|---|---|
| A | none (raw records) | retrieval top-k, packed |
| B | LLM summary per session | summary retrieval |
| C | LLM fact extraction | fact retrieval |
| D | B, but summaries point to source turns | summary -> expand to sources |
| E | A + summary index | direct top-k, index used only as a pointer (equal slots) |

**Metrics.** Accuracy; evidence coverage (gold turns present); path coverage
(gold turns plus the turns that establish order/dependency); stale-value
leakage; tokens; write cost; latency.

**Controls / leakage checks.**

- Equal slot budget for D vs E (the Proxiima k=26 control). Without it, any
  index gets credit for extra slots.
- Same reader and judge; report two judges.
- No oracle session ids or answer strings in the prompt.
- Include a no-history and a random-history control to estimate what is guessable
  (2610.14952 found about half of PersonaMem-v2 questions were answerable with no
  conversation at all).

**Prediction.** A >= B and A >= C at equal budget; D ~ E; E may beat A only if
the index improves candidate recall.

## E2 (plan) - reader portability

Ingest once, then swap the answering model across two sizes with no re-ingestion.
Measure accuracy delta. Proxiima reports +2.4 to +4.8 points (Codex judge) from a
reader upgrade over frozen Facts; a system that rewrote history at write time
cannot isolate this.

## E3 (plan) - storage/cost scaling

Measure bytes and query latency as records grow 10x, 100x. Compare raw + compact
indexes vs summary-only. Expected: raw storage grows linearly but remains small
relative to model cost; summary-only grows sublinearly but loses evidence.
