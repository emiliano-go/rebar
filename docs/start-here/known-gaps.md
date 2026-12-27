# Known gaps

As of 2026-12-25:

- **Web search still needs fixing.** BFCL v4 web search is **10.00%** official (200 rows: base 14/100, no-snippet 6/100). The actual selected primary answer is **18/200 (9.00%)**: base 13/100, no-snippet 5/100, up from 7/200 (3.50%). `organ/web_ircot.py` now resolves one focused subquestion per hop, including embedded and final subjects. Official no-snippet fell from 9 to 6 because the IRCoT report carries less alternative evidence text, while primary answer accuracy rose; the official checker still passes on any rendered evidence, not only the selected answer. `agentic:answer_not_found` is 86/100 base and 94/100 no-snippet. Multi-hop planning and extraction remain the bottleneck, not search connectivity. See `/home/eclipse/Documents/GitHub/rebar/bench/web_rerun/ircot_full.md` and `diagnosis.md`.
- **GAIA still needs fixing.** Full validation under the 4-turn scaffold run is **0/165** strict; 143 tasks abstained and 129 produced no tool call. The search/page fallback fixes are merged, but evidence extraction and answer answerability are not solved.
- **MT is the active focus.** BFCL v4 multi-turn is **11.00%** (88/800). The dedicated `organ/mt_plan.py` head/organ and its selectors are wired, but current checkpoints still produce empty/rejected proposals on real episodes; the retrained v2 head is installed; state-aware organ work (StateAlign/OODA candidates) is in progress; see docs/architecture/mt-candidates.md.
- **BFCL overall 41.40%** comes from the clean full run (memory fixed to 100%); the earlier 21.38% number was the missing-`overrides` memory-adapter failure.

Benchmark details: see `/data/agent-work/tmp/rebar_consolidated_results.md`.
