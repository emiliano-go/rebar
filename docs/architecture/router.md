# The router

The router is the deterministic doorman. It decides which tool, if any, a
request names, using grammar and vocabulary from the registry. It never
guesses past a tie: when two tools score equally, the turn abstains with
`tool_ambiguous` rather than picking the louder one.

## Keyword scoring

Routing reads the registry contract first (see
[Tools and policy](tools-and-policy.md)). Each tool declares nouns, verbs,
and keywords; scoring is a weighted sum over hits:

- plain keywords score `1.0 * len(keyword)`;
- distinctive keywords score `1.5 * len(keyword)`;
- strong keywords score `2.0 * len(keyword)`;
- hits are boolean per keyword, so repetition does not inflate a score.

Length weighting is deliberate: a full snake-case handle such as
`geometry_calculate_area_circle` dominates short token collisions, which
is what makes identifier-style requests route exactly.

## Stages and the Rust route core

The exact stage runs first. Evidence that needs tolerance (a misspelled
noun, a slipped token) is gathered by slip checks, bucketed by token
length so short words do not pay for long ones. A SymSpell-style
delete-hash prefilter narrows candidates before edit-distance scoring
runs; Damerau rows are computed on stack buffers with zero-copy rotation.

These kernels live in `core-rs` and are called as one FFI operation
(`rb_route_core`): exact scores, slip evidence, and candidate sets return
together instead of crossing the boundary per check. Python then applies
policy and tie rules over the returned evidence, looping only over hits.
The Python implementation remains the reference the Rust core is tested
against; results are compared by the fastpath suites.

Environment switches:

- `REBAR_FASTPATH`: master switch for the Rust route path;
- `REBAR_FASTPATH_LIB`: path to the shared library;
- `REBAR_ROUTE_DEBUG`: when set, Rust route-core load failures raise
  instead of degrading, so a broken library is loud during development.

## Ambiguity, splits, and abstention

- **Ties abstain.** Equal top scores produce `tool_ambiguous`, and the
  answer names the tied tools instead of asking vaguely.
- **Compound turns split.** Multi-command requests are split into stages;
  an ambiguous whole must not be force-split, and a split that only works
  by guessing is refused. Mixed outcomes report honest partial status.
- **No name, no route.** A request that names no tool, action, subject, or
  value abstains with the matching reason (`no_tool`, `no_action`,
  `no_subject`, `no_value`). Those abstentions are exactly the inputs the
  decoder repair path is allowed to see (see [The decoder](decoder.md)).

## Caching

Routing decisions are cached under a cheap fingerprint (tool names plus
keyword counts), so repeat turns skip rescoring while any registry or
vocabulary change invalidates the entry. Learned nouns (confirmed by the
user) enter the same scoring table through `learn.json`; they are data,
not code, and they never outrank a registry declaration on a tie.
