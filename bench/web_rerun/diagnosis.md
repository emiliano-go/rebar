# BFCL v4 web-search rerun and diagnosis

Run date: 2026-12-25 (America/Montevideo).

Data: `/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data`
`BFCL_v4_web_search.json` (100 entries; both categories share the file).

## Result

| Category | Official valid | Primary answer | Sources present | Error |
|---|---:|---:|---:|---|
| `web_search_base` | 13/100 (13.00%) | 5/100 (5.00%) | 99/100 | `agentic:answer_not_found` 87 |
| `web_search_no_snippet` | 9/100 (9.00%) | 2/100 (2.00%) | 99/100 | `agentic:answer_not_found` 91 |
| Web Search Summary | 22/200 (11.00%) | 7/200 (3.50%) | 198/200 | |

Official agentic score: **5.50%** (11.00% web search + memory N/A).
The official BFCL v4 overall formula reports **2.20%** on this web-only run.

Artifacts: `bench/web_rerun/full.json`, `bench/web_rerun/full.md`.

## What the numbers mean

The official `agentic_checker` searches the whole rendered reply for any
ground-truth string. The reply includes `Answer:`, `Evidence:`, and
`Other candidates:`. It therefore passes when the gold value appears in
evidence or an alternative even if the selected `Answer:` is wrong:

- base: 8 of the 13 official passes have a wrong primary answer;
- no-snippet: 7 of the 9 official passes have a wrong primary answer.

Actual answer selection is **7/200**, not 22/200. Report both numbers so a
loose-response pass does not hide answer-choice errors.

## Failure classes

I instrumented 10 failing rows (5 base, 5 no-snippet) with the same reader and
recorded every passage and candidate list. Results:

- **8/10 retrieval/planning misses**: the gold value never reached a retrieved
  passage;
- **1/10 selection miss**: the gold value was in fetched passage text but
  never became a candidate (`web_search_1` no-snippet);
- **1/10 valid**.

Search connectivity is not the failure. 99/100 rows in each category had
search sources. The failures are in subquestion planning, entity propagation,
and answer extraction.

### 1. Hop planner does not build dependency-aware subquestions

Current `plan_question`, `hop_query`, and `final_query` produce fragments such
as `of the author`, `birthplace`, and `business school`, then append up to
three previous candidate values. The final query remains the full original
question.

Example `web_search_1` base (gold `7` / `seven`):

```
hop 1: 2024 super bowl halftime show win one anticipated
       -> Allegiant Stadium, Super Bowl LVIII, Usher
hop 2: ... Usher performer -> Las Vegas
hop 3: ... Usher birthplace -> Paradise, Nevada
final: 2024 how many games did the NFL team from the birthplace ...
selected: 11
```

The chain needed `Usher -> Dallas -> Dallas Cowboys -> 2024 wins = 7`.
Instead the reader carries a polluted `pool` of stadium, event, and city
strings and never asks "Dallas Cowboys 2024 wins".

Example `web_search_4` no-snippet (gold `Candlewood Lake`):

```
hop 1: novel won 2024 goodreads choice award fiction ...
       -> Alison Espach, Goodreads Choice Awards, ...
hop 3: ... birth state -> Rhode Island, Newport, R.I
final: What is the largest lake in the birth state ... Alison Espach's ...
selected: Rhode Island
```

It resolved the author and birth state but never queried the largest lake in
Connecticut. The answer was one relation short and the final query was still
the original, over-long question.

Code points:

- `organ/web_reasoning.py:413` `plan_question`
- `organ/web_reasoning.py:521` `hop_query`
- `organ/web_reasoning.py:538` `final_query`
- `organ/web_reasoning.py:1043` hop query built from `hop_query`
- `organ/web_reasoning.py:1058-1060` keeps up to 5 resolved values and keeps
  6 in `pool`

### 2. Candidate extraction is not reading comprehension

`candidates_for` extracts capitalized spans and question-kind-shaped tokens
from sentences. It has no extractive QA model and no relation/unit check
beyond the broad kind. Consequences:

- numeric questions pick any nearby number (`58` from "Super Bowl 58";
  `20` from "20 years after"); the gold was `7`;
- title/navigation text wins over answer text (`Award Winners`, `Achieving`,
  `Rhode Island`);
- in `web_search_1` no-snippet the gold `7`/`seven` was in fetched passages
  but did not become a candidate; the reader selected `24`.

Code point: `organ/web_reasoning.py:921` `candidates_for`.

### 3. The hook is not the bottleneck

`run_web_search` reaches real search results and fetches pages in
`web_search_no_snippet`. The local search chain returned sources for 99/100
rows in both conditions. Fixing the planner and reader is higher value than
changing the search backend.

## Recommended fix order

1. **Dependency-aware hop plan.** Represent each hop as a subquestion with its
   resolved entity explicitly substituted:
   `Usher -> Where was Usher born? -> Dallas -> Which NFL team is based in
   Dallas? -> Dallas Cowboys -> How many games did Dallas Cowboys win in
   2024? -> 7`. Add four-hop tests for the examples above.
2. **Resolve one entity per hop.** Use the best candidate only when its
   confidence is calibrated; keep alternatives, not four extra entities, out
   of the next query. Remove the `pool[:3]` query pollution.
3. **Use an extractive QA reader per hop.** Score each passage span against
   the hop subquestion, then enforce answer kind/unit. This directly fixes the
   selection misses; the repo already has SQuAD-style models and data in
   research/training.
4. **Track primary accuracy separately.** Add it to every report alongside
   the official valid score; do not treat a pass caused by evidence text as a
   correct selected answer.

No production reader code was changed in this diagnostic run.
