# HopSpec annotation + oracle hop-query probe (Round 27)

Artifacts: bench/web_rerun/hop_annotations.json (18 rows: chain target type,
answer, relation, query), bench/web_rerun/hop_query_probe.py/.json.
Probe uses only injected search/fetch, top-4 fetch; annotated intermediate
answers / final gold are searched as literal regex (case-insensitive) in fetched
passages + cleaned pages. This is the retrieval ceiling for a deterministic
HopSpec organ, not a parser implementation.

## Result

- Hops total: 60; found in top-4 fetched pages: 45.
- Intermediate hops: 31/42 found in top-4 (74%).
- Rows with **all** annotated hops hit: 7/18 (threshold >=6/18).
  ids: web_search_12, web_search_22, web_search_28, web_search_29, web_search_32, web_search_33, web_search_34
- Rows with final target hit: 14/18.
  ids: web_search_11, web_search_12, web_search_15, web_search_17, web_search_21, web_search_22, web_search_28, web_search_29, web_search_30, web_search_31, web_search_32, web_search_33, web_search_34, web_search_39

## Misses / caveats

- Missed intermediate hops: row30 artist Magritte (query "artwork highest price auction 2024 artist" missed top4; next hop only hits because it includes Magritte), row31 Forbes youngest billionaire / Liberal Party, row37 Delhi University, row39 Inside Out 2, plus some hops in rows with partial matches.
- row18 Palantir is inferred from Milo the Lynx = CU Denver and Denver S&P 500 chain; verify ranking source before relying on it.
- row37 is a BFCL data anomaly: question asks where, gold is 2003; Vaibhav Taneja BCom Delhi University 1999. Do not optimize to gold.
- row39 company is UNKNOWN_COMPANY (Kelsey Mann started in a small Minneapolis studio; 1992 link not yet verified); skipped in all-hop count.
- row15/row11 gold matches are from annotated query pages; literal match may be incidental (verify relation).

## Next

Implement deterministic HopSpec parser/type lexicon producing these hop
queries from the question alone (no gold/intermediate injection), starting with
relative-clause order + verbatim relation preservation + expected-type gate,
then measure the same probe without annotations and run dev/guard gate.


## Prototype 2 — parser without annotations (oracle anchors)

Second probe (`hop_spec_probe.json`, 70s): deterministic parser generated all
queries from questions; oracle anchors used only for substitution/isolation.
- All annotated hops hit: **8/18** (threshold >=6): rows 12,15,22,28,29,32,33,34.
- Intermediate hops: **34/42 (81%)**; all hops 59 total, 48 found top4.
- Parser query count matched annotations for 17/18 (row17 collapsed).
This cleared the retrieval-ceiling acceptance threshold.

## End-to-end integration (dev/guard gate, `REBAR_WEB_HOP_SPEC=1`)

Implemented parser + deterministic type/chain gate + natural reader asks in
`organ/web_hop_spec.py` and `organ/web_ircot.py`; default remains OFF.
- Dev 20-40: primary **30% (6/20)** = baseline, no flips; passage_any 50%
  (baseline dev 40? actual baseline artifact 30 primary; no primary gain).
- Guard 0-20: primary **65% (13/20)** vs baseline 70% (14/20) — one regression
  (row16 exact date "2024-10-25" became "may 2024").
- HopSpec executed but reader/type selection picked wrong spans on its
  successful retrieval chains (e.g. row22 "Verstappen maintained his points" ->
  "dutch" -> "1930"; row29 historical mayor -> "georges danton"; row32
  "wikipedia" -> New York). On failures it fell back to baseline.
Conclusion: parser retrieval ceiling works, but end-to-end extraction is the
blocker; not accepted / not enabled. Do not run holdout. Next work should target
candidate extraction/selection (dual-head MiniLM reranker or stronger span
selection) before enabling HopSpec.
