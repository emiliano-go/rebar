# Known gaps

As of 2026-12-24:

- **Web search still needs fixing.** BFCL v4 web search is **9.00%** (200 rows; `agentic:answer_not_found` on 91/100 in both base and no-snippet). The search/retrieval and betterhtmlchunking work is in place; the extractive answer choice and grounding on web pages remain the bottleneck.
- **GAIA still needs fixing.** Full validation under the 4-turn scaffold run is **0/165** strict; 143 tasks abstained and 129 produced no tool call. The search/page fallback fixes are merged, but evidence extraction and answer answerability are not solved.
- **MT is the active focus.** BFCL v4 multi-turn is **10.00%** (80/800). The dedicated `organ/mt_plan.py` head/organ and its selectors are wired, but current checkpoints still produce empty/rejected proposals on real episodes; the retrained v2 head is installed; state-aware organ work (StateAlign/OODA candidates) is in progress; see docs/architecture/mt-candidates.md.
- **BFCL overall 41.40%** comes from the clean full run (memory fixed to 100%); the earlier 21.38% number was the missing-`overrides` memory-adapter failure.

Benchmark details: see `/data/agent-work/tmp/rebar_consolidated_results.md`.
