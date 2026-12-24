<!-- description: Research reports and explicit web search: how reports compose a cited document from your files first and the web second, and how asking for the web runs the lookup path. -->

# Research reports and web lookup

Two web-flavoured shapes exist, and they are different products. **Research reports** compose a cited document from your files first and the web second. **Explicit web search** answers a question from the web when you ask for the web. Both are policy-gated and explicit about where every claim came from.

## Research reports

Triggers: the word `report` anywhere in the turn, or text starting with `research`. Examples: `research about tide clocks, 500 words`, `report on spreadsheet imports, 2 pages`.

| Piece | Behaviour |
|---|---|
| Size | Default target is 2 pages at 500 words per page (1,000 words). Explicit sizes parse as digits or number words (`a`/`one` to `ten`) with `pages` or `words`. |
| Topics | The imperative tail is cut first (`and give me/write/produce/compose ...`), then the lead verb (`research about/on`), then trailing size/report words. Remaining text splits on ` and ` into topics. |
| Per-topic budget | `max(50, target // number_of_topics)` words each. |
| Local first | Each topic fills its budget from your documents first; the first local pick is always included even if it alone exceeds the budget. |
| Web second | Only when local material covers less than half the topic budget does web research run (and only when the web policy check passes): the pluggable search chain (`tool_system/search_backend.py`; default FreeSearch on `127.0.0.1:8899`, then SearXNG on `localhost:8888`; select providers with `REBAR_SEARCH_PROVIDERS` or URLs with `REBAR_SEARCH_URLS`) plus page text, claims keeping their URLs. |
| Gaps | A topic with no picks records a gap line (`no local material ... and research unavailable (<reason>)` or `found nothing usable`), never filler. |
| Policy | Both the docs query and the web query go through the access policy; a denied web check is reported as `web research denied by the access policy` in the gap, and a denied docs check abstains. |
| Output | `<workspace>/reports/<slug>-<target>.md`: a header with sought words, pages at 500 words/page, and the local-versus-research word split, then composed or per-topic sections with `[citation]` URLs after each claim. |

With no topic at all (a bare `report`), the turn abstains naming the shape it wanted, for example `research about tide clocks, 500 words`. (`research what?` is not empty: `what` is taken as the topic.)

### Composition

When at least two topics produced picked material and the decoder is runnable, `organ/compose.py` composes the sections into a connected report (hierarchical composition over the same local/web picks). Otherwise the report is the per-topic sections in order, with empty topics as gap sections. Composition failure falls back to the per-topic rendering silently in structure but never in citations: every claim keeps its source URL either way.

## Explicit web search and auto-web

Asking for the web directly ("search the web for world cup 2022 winner", "google <question>", "find <thing> online") runs the web lookup path (`web_fetch.condense`) behind the same web policy gate. A question-shaped turn is remembered, so "search the web for it" after a question searches for that question, not for the literal word "it".

Separately, `autoweb on|off|status` flips a persisted setting (also seeded by `REBAR_AUTO_WEB=1`, also reachable from the composer chip). Default is off. With it on, a question that neither the rules nor the decoder can answer may fall through to web search as a last resort. Personal questions are guarded from that fallthrough. The setting is a persisted, write-locked settings change, never a silent behavior change.
