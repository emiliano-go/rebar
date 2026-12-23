# Web reasoning

`organ/web_reasoning.py` is the reader between web search and an answer. Search finds pages; this organ decides *what to look up, in which order*, reads the pages it gets, and selects one answer with the sentence and URL that support it. It is deterministic and network-free: the caller supplies search and fetch, so the same organ runs in the BFCL v4 adapter, a research loop or a chat tool.

## Why it exists

`web_research` answers one query with one search and returns a research brief. Two things are missing for a question like *"who is the richest billionaire from the country that produces the most expensive tea?"*:

- **Dependent lookups.** The tea must be found before its country, and the country before the billionaire. One search over the whole question retrieves generic pages about tea, countries and billionaires, not the chain.
- **An answer, not a brief.** The official BFCL v4 web categories score whether the asked value appears in the reply. A brief lists findings; a reader must commit to a value.

The organ is a rule set over the question's grammar. It knows no dataset, question id or gold answer, and it never proposes a value that is not literally present in a passage it read.

## Pipeline

```text
question
  └─ plan_question        hop parts, innermost descriptor first, main clause last
       └─ per hop: search → pages/snippets → sentences → rank_passages
            └─ candidates_for(kind) → resolve entity → compose next query
       └─ final hop: planned query + attribute-shaped hedge query
            └─ candidates_for(final kind) over all evidence → answer selection
                 └─ render_brief   answer, evidence quote, hop trail, sources
```

### Planning

`plan_question` reads one question into a `HopPlan`:

1. **Ask vs context.** The last sentence that asks (a `?` or a wh-word) is the ask; earlier sentences become context that anchors the first hop.
2. **Scaffolding split off.** `Format your answer as …` hints, parentheticals (`(according to Forbes)`) and a leading time phrase (`In April 2025,`) are kept aside and re-attached to the query that needs them.
3. **Nested descriptors.** The ask splits at relative markers (`that`, `which`, `who`, …) and then at preposition + determiner boundaries (`from the`, `of the`, `at the`). A prepositional phrase inside a relative clause stays with it: it modifies the clause's verb, not a new referent.
4. **Order.** `main_index` is the part holding the governing wh-word; every other part is a descriptor, executed innermost (last written) first. `max_hops` caps the descriptors; the rest of the ask still rides in the final query.
5. **Expected kind per hop.** A relative clause resolves the kind of the noun it modifies (`the country that …` → place); a prepositional chain resolves the kind of its own head (`the birthplace` → place, `the performer` → person). The main part carries the question's answer kind.

### Queries

`hop_query` composes a descriptor query from: values resolved so far (first, so search follows the chain), the descriptor's own content words, the antecedent noun for a relative clause, and, for the innermost hop only, the context sentence's words (elliptical clauses like *"produces the most expensive tea"* need the context's *world*).

`final_query` keeps the ask as written, prepends the time anchors and appends the resolved values and parenthetical modifiers.

`_sanitize_query` removes `?`, `!` and quotes: a question mark is meaningful to a reader, not to a search engine, and some backends answer a query containing one with the requester's locale home page (observed with FreeSearch). That is the only query rewriting; no engine-specific syntax is emitted.

### Evidence

Each hit becomes `Passage` sentences. In fetch mode the page body is read through `web_research.clean_html_to_text`; in snippet mode the hit summary is read. Citation markers (`[ 12 ]`, `[a]`) are stripped and `_readable_sentence` rejects table/markup debris (symbol density, `[[…]]`, embedded `\uXXXX`, more than twelve digits) so a Wikipedia infobox cannot outvote prose.

`rank_passages` scores a hop's passages by IDF-weighted coverage of the hop query, whether a span of the expected kind is present, and the hit's rank.

### Candidates and composition

`extract_spans(text, kind, unit)` is the typed extractor:

| kind | spans |
|---|---|
| person / place / org / name | capitalized name spans, merged across connectors (`of`, `de`, `van`), never across a sentence boundary |
| number | digits and small word-numbers, with a bonus that decays with distance to the asked unit |
| date | month dates and years; a bare year is preferred when the question asks "which year" |
| money | currency amounts |

Each span gets a prior from its surroundings: copula position (*"the capital of China **is** Beijing"* favours `Beijing`, not `China`), kind cue words (`university`, `city`, `billionaire`), place/org head words, sentence-start discount for bare capitalized words, and web-chrome rejection (`Explore`, `Whether`, `Learn` are capitalised only because a menu item or sentence starts with them).

`candidates_for` aggregates spans over passages. A candidate's score is its best passage score (boosted for the asking hop), plus support across distinct sources and passages, plus the prior, plus a bonus for the asked clause's own words appearing beside it. Values copied from the question are penalized; values an earlier hop resolved are mildly penalized so the chain moves forward instead of repeating itself.

After each descriptor hop the top values enter a cumulative pool; a hop that finds nothing new does not erase what the chain already knows. The next query leads with that pool.

### Answer selection and provenance

The final hop runs the planned query and one attribute-shaped hedge (`richest billionaire China`), so a wrong intermediate entity can still be bypassed by the asked attribute. Candidates of the final kind are scored over all passages; confidence is `high`/`medium`/`low` from the margin over the runner-up. `render_brief` emits:

```text
Answer: Zhang Yiming
Evidence: "Among mainland China's 450 billionaires, the richest is Zhang Yiming ..." [S1]
Other candidates: ...            (only when scores are close)
Hop trail:
  1. <query> -> <resolved values>
Sources:
[S1] <title> - <url>
```

Citations are `[S1]`-style on purpose: BFCL's checker matches word-bounded numbers, so a bare `[7]` citation would satisfy a numeric ground truth of `7` by accident. Every alternative carries its URL, and every candidate comes from a span that a supporting sentence contains.

## Official BFCL v4 support

`tool_system/bfcl_v4_official.py::run_web_search` runs this organ for `web_search_base` and `web_search_no_snippet`:

- `web_search_base` is the snippet condition: search hits carry their summaries and no page body is fetched (`fetch_fn=None`).
- `web_search_no_snippet` is the fetch condition: hit summaries are withheld and each page is fetched and read.
- The official `agentic_checker` scores the rendered reply unchanged. Rows also record `primary_valid` (the `Answer:` line alone) so selection quality is visible separately from the checker's whole-reply match, and `latency_s`.
- `REBAR_BFCL_WEB_READER=legacy` restores the previous research-brief path; `BFCL_WEB_MAX_HOPS` and `BFCL_WEB_MAX_PAGES` bound the work per question.

## Measured results

Official BFCL v4 with the official `agentic_checker`, full 100 entries per category, same machine and local FreeSearch backend. "Before" is the research-brief path (`REBAR_BFCL_WEB_READER=legacy`); "after" is this organ. Primary counts the `Answer:` line alone, without alternatives or the hop trail.

| Category | Before | After | After, primary only | Before latency | After latency |
|---|---|---|---|---|---|
| web_search_base | 0/100 | **12/100** | 5/100 | 0.8 s/entry | 1.6 s/entry |
| web_search_no_snippet | 11/100 | **11/100** | 2/100 | 3.6 s/entry | 9.6 s/entry (subset) |

The honest reading: the reader turns the snippet category from 0% into 12%, and leaves the fetch category exactly where it was. The primary-only column says why the second number should not be celebrated: in fetch mode only 2 of 11 matches are the committed answer, the rest are the official checker finding a right value elsewhere in the reply (an alternative or the hop trail). The answer selection, not the retrieval, is still the bottleneck when pages are fetched. It is also slower: each hop runs its own search and fetches up to `max_pages`, so no_snippet costs roughly three times the legacy path for the same score. The snippet path is cheap enough that the trade is clearly positive there, and it is not yet justified in fetch mode.

## What remains

- **Fetch-mode answer selection.** With full pages the organ matches the brief path (11/100) but commits the right answer only twice. Extra hops buy no accuracy there yet, and they cost latency; until selection improves, the fetch path should keep the legacy reader or a cheaper hop budget.
- **Chains that need world knowledge to choose between resolved values.** When a hop resolves several entities, the next query leads with all of them; a wrong first value is only recovered by the hedge query.
- **Counting questions over long pages.** The right number is often in a table or a season record the reader cannot parse; it does extract the asked unit correctly when prose states it (`77 floors`) but cannot reconcile `70`.
- **Dates with a named era.** `B.C.` is kept as text and the asked unit becomes `b.c`; years still rank correctly but the era is not normalized.
- **Latency in fetch mode.** Each hop fetches up to `max_pages`; the full no_snippet run is the slow path.
