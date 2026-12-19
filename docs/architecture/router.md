# The router

The router (`core_py/routing.py`, with compiled kernels in `core-rs`) is the deterministic doorman. It decides which tool, if any, a request names, from grammar and vocabulary in the registry. It never guesses past an exact tie, and it never lets tolerance mechanisms invent a tool that nothing named.

## Evidence: one scoring pass, three sources

`route(text)` lowercases, tokenizes on `[^a-z0-9:/]+`, and asks for evidence in this order:

1. **`rb_route_core`** (`_rust_route_core`): one FFI call returns per-tool hits computed in Rust (exact keyword evidence and slip evidence). When it answers, Python adds its punctuated-keyword regex scores and stored-title hits over the core candidates, then applies tie and policy rules (`_route_core_hits`, `_route_finish`).
2. **Separate Rust helpers**, when the core library is absent or older: indexed keyword matches (`rb_route_match_idx`, preferred over the bitmap form `rb_route_match`), slip checks (`rb_slip_strings`, preferred over the index form `rb_slip_batch`, returning matched queries as strings so identical slips are computed once), and exact scores (`rb_route_score`).
3. **Pure Python scoring**, the reference implementation the kernels are parity-tested against.

Weights in the Python reference (the Rust core computes the same evidence): plain keywords `1.0 * len(k)`, distinctive keywords (unique to one tool) `1.5 * len(k)`, strong keywords (the tool's own signature words) `2.0 * len(k)`, and the tool's own name forms `2.5 * len(form)`. Hits are boolean per keyword; repetition does not inflate a score. Length weighting is deliberate: a 30-character handle such as `geometry_calculate_area_circle` is far more specific than a 4-character token like `unit`, and a tool's own name outranks its strong keywords because a name is as close as a sentence gets to an instruction about where to look ("how much did I spend in my expenses" names the expenses tool).

## Slip evidence is gated, never free-standing

A one-edit slip (Damerau distance, transposition counts as one edit, so `sepnt` repairs to `spent`) only counts where the tool is otherwise named, by an exact keyword or by one of its own nouns. The reason is in the code: `does` is one slip from `dose`, and a question about giraffes must not reach the medicine cabinet on that alone. The gate is applied first, which also skips the edit-matrix scan for tools the answer cannot be about; that scan was measured at 38% of the whole turn before the gate.

## When nothing matched exactly: fuzzy tiers

Tolerance inside an otherwise-unmatched tool is gated (below), and only when nothing matched exactly anywhere may the two fuzzy tiers in `_route_finish` speak:

- **Long tier.** Keywords of 7+ characters: one slip against a token of 7+ characters scores `len(k)`, but the tier only fires when exactly one tool claims it (`shoppng` repairs to shopping).
- **Short tier.** Keywords of 4 to 6 characters score `0.5 * len(k)` and only count when the tool is also named by one of its own specific nouns. At short lengths ordinary words collide everywhere (`rules` is one slip from `roles`), so a short near-miss alone routes nowhere. Multi-word and colon keywords never participate in either tier.

When both tiers are empty and nothing matched, a **routine** may answer: a learned habit remembers where a word went before. Routines only speak where the stated vocabulary is silent; where a keyword or noun already answered, the stated vocabulary decides and a habit must not overrule it.

## Ties: BM25 over specs, then abstain

An exact top-score tie is broken by evidence before it is allowed to abstain: BM25 over the tied tools' spec texts (name with underscores split, description, keywords, field names) against the turn's tokens, with the router-local `k1=1.2`, `b=0.75` shape, requiring the top score to strictly exceed the second and the second to be positive. Only when the BM25 scores do not separate does the router return `ambiguous_tools` with the tied list. A tie is only a tie when the turn could not tell the records apart, so the turn text is carried into resolution (see [Consumer and resolution](consumer.md)).

## Compound turns and caching

`_split_commands` breaks multi-command text into clauses; each clause routes and executes as its own stage, and mixed outcomes report honest partial status. Questions are never split whatever they contain, and an "and" whose halves reach the same tool stays one request. The assembled routing keyword index is cached under a cheap fingerprint (tool names plus keyword counts), and name forms are cached per tool name (last underscore segment, plus/minus a trailing s), so the per-turn cost stays in the evidence calls. Bugs in this area have names in the test suite: ambiguous-route crashes in splitting and duplicate Rust matches were both found by the fastpath suites and fixed by restoring ambiguous-whole splits and deduping core hits.

Environment: the Rust path is required (`REBAR_FASTPATH_LIB` is a second library candidate tried after the conventional build output path; see [The Rust boundary](rust-boundary.md)), and `REBAR_ROUTE_DEBUG` re-raises exceptions thrown inside a loaded route-core call instead of degrading, so a broken library is loud during development.
## Reference: route() entry, as code

```python
# core_py/routing.py:route (trimmed)
low = text.lower()
toks = [w for w in re.split(r"[^a-z0-9:/]+", low) if w]
self._turn_titles = {}      # per-turn title answers, carried into resolution
self._turn_text = low       # a tie is only a tie when the turn could not tell records apart
_core = self._rust_route_core(low, toks)
if _core is not None:
    return self._route_finish(toks, self._route_core_hits(low, _core), low)
_matched = self._rust_kw_matches(low)
_slip = self._rust_slip(toks)
_rs = self._rust_route_scores(low)
...                          # python scoring fallback below
```

## Worked scoring example (illustrative arithmetic)

Turn: `how much did i spend in my ledger`. The expenses tool declares `spend` both as a plain keyword and as a strong keyword (length 5): the keyword pass scores `1.0 * 5 = 5` (not `1.5`, because the uniqueness count sees the word twice in the same tool's vocabulary and does not call it distinctive) and the strong pass `2.0 * 5 = 10`, for 15. `ledger` is not a name form of any registered tool (name forms are the tool name's last underscore segment plus or minus a trailing `s`: `expenses`, `expense`), so the topic word adds nothing. The point of the weights still holds in general: names outrank strong keywords, strong outrank distinctive, distinctive outranks shared, and length scales each tier so a full handle beats a coincidental short token.

## Fuzzy tiers, summarized

| Tier | Condition | Score | Fires only when |
|---|---|---|---|
| Slip (gated) | One Damerau edit; slipped strong verbs weigh full `2.0 * len(k)`, other slipped strong keywords `1.0 * len(k)` (half their exact weight), keyword at least 4 chars | (inside main scoring) | The tool is otherwise named (exact keyword or own noun); a slipped specific noun of 7+ chars can itself open the gate |
| Long fuzzy | Keyword and token both 7+ characters, one edit | `len(k)` | Exactly one tool claims it; zero exact hits overall |
| Short fuzzy | Keyword 4 to 6 characters, one edit, token 4+ | `0.5 * len(k)` | Zero exact hits, and the tool is named by a specific noun |
| Routine | Nothing matched at all | decided by the routine | No keyword/noun evidence exists anywhere |

Multi-word and colon keywords are excluded from both fuzzy tiers: their length would let one slip outweigh exact short evidence elsewhere.

## After routing: is the turn a call at all?

Routing names the tool; the action layer then decides whether the turn is a
call or an abstention. The original evidence gate counted shared words
(`core_py/spec_evidence.py`: one name hit plus three content hits). A count is
not a probability: it weighs a rare, distinctive term like a generic one,
ignores how much of the request is left unexplained, and cannot use the rest
of the catalogue as context.

`core_py/relevance.py` replaces the count with a calibrated score over the
tool's declared contract:

- Each spec is a document of weighted parts: name (3), field names and their
  anchors, parameter descriptions and enums (2.5), declared verbs (1.5), and
  prose description (1). Terms are stemmed with a small Porter-style stemmer.
- Terms are weighted by inverse document frequency over the **live
  catalogue** (`log(1 + N/(1+df))`). A word every tool shares carries little;
  a word only this tool declares carries much. A one-tool registry does not
  make real matches worthless, and a 369-tool stress catalogue still
  distinguishes the owner of a rare term.
- Features are coverage of the request, coverage of the tool's name
  (`name_frac`, the strongest single signal), description and spec coverage,
  schema support (can the declared field types consume what the request
  states), concrete-value count, question shape, and character n-gram
  similarity for morphology the stemmer misses.
- The features become a probability through a logistic with frozen weights
  (`WEIGHTS`). The weights were fitted once on a development split
  (instance-id parity) of the BFCL v3 official simple+irrelevance protocols
  and never on the measured test split; no benchmark term, tool or answer
  appears in the module.
- The call is taken when the probability reaches `TAU` (0.9 by default;
  `REBAR_RELEVANCE_TAU` moves it). The threshold is an expected-utility
  operating point, not a tuned count: 0.5 is the symmetric-cost point, and a
  higher value is chosen because a false call costs a benchmark's
  irrelevance rung while a missed call only leaves the existing abstention.

The score is a decision at the margin only: `handle_exec.py` consults it when
the verb and CRUD readings produced no usable action, so a decision the rules
already made is never overridden. The action itself is chosen by
`select_action` from the tool's own verb family and declared fields, not from
the model-wide CRUD classifier that just failed to apply.

Measured on BFCL v3 official (400 simple, 240 irrelevance) at three
thresholds, everything else unchanged:

| `REBAR_RELEVANCE_TAU` | action | args | irrelevance |
|---|---|---|---|
| (off / baseline) | 75.8 | 39.2 | 94.6 |
| 0.95 | 76.5 | 39.8 | 94.6 |
| 0.9 (default) | 77.8 | 40.0 | 93.3 |
| 0.8 | 81.2 | 40.2 | 91.2 |

The curve is the honest result: lexical evidence separates most calls from
irrelevance, but the irrelevance set deliberately contains requests that are
lexically about the offered function and still expect no call, so precision
is bounded without a learned semantic model. The stress catalogue, SNIPS,
rigidity and the held-out suite are unchanged at the default threshold; see
`tool_system/relevance_test.py` for the gate.
