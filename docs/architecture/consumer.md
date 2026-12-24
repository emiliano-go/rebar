<!-- description: How the consumer turns archive retrieval into an answer: dispatcher order, gates, handlers, aggregates, and resolution. -->

# Consumer and resolution

The consumer (`organ/consumer/`) turns retrieval into answers over documents.
Its dispatcher folds the question, classifies its shape, and runs at most one
handler. Outcomes are a grounded answer, a conflict, an abstention with a named
reason, or a fall-through to the caller. Record tools (expenses, meetings,
facts) run in the engine core; this page covers the document side and the
cross-source resolution before routing.

## Retrieval into the consumer

`ranked_spans(query, L, ctx, k=10)` is the retrieval path. It calls the Rust
organ through `ctx["rust"]`, scoped to `ctx["rust_doc_ids"]`, and wraps hits in
the Python span shape used by the downstream handlers. If the organ is absent
or fails, retrieval returns empty and the turn abstains; there is no Python
fallback index.

Two gates run over the local stem vocabulary before the main handlers:

- **Stem presence.** Anchor stems must substantially exist in the archive.
  No overlap, or fewer than half the stems present, abstains with a subject
  reason.
- **Join gate.** For multi-stem questions outside the exempt shapes (`diff`,
  `sum`, `verify`, `count`), `join_on_record` must find the stem combination
  together in at least one span. Otherwise the turn abstains instead of
  answering from whichever half matched.

## The dispatcher

`answer(q, L, ctx)` normalizes the question, applies typo rewrites, and
short-circuits in this order:

1. **Arithmetic-only** questions abstain here; the calculator tool owns pure
   arithmetic before the archive is consulted.
2. **What-is with a bare number** resolves the number against the archive first.
3. **Ident and document shapes** (`doc`, `diagram`) answer from the defining
   section directly. `_answer_doc` prefers definitions over usage sites.
4. **Lists** (`_answer_list`) handle enumeration shapes before retrieval.
5. **Retrieval** (`k=20`), then by question type: `verify`, `choice`, `diff`,
   `date`, `money`, `count`, `sum`, `expire`, `name`, `whatis`. Anything else
   abstains `unknown question type`.

Handlers worth naming:

- **Withheld-question and what-is**: definitions, renames, dispositions, and
  ask-backs. Answers quote the section text; they do not paraphrase.
- **Diagrams**: return a diagram envelope instead of prose describing structure.
- **Choice (temporal)**: collects dated candidate sections and answers over the
  dated set rather than blending conflicting dates.
- **Money, expire, name, date**: read values only from spans that also carry the
  anchor stems.

## Aggregates and their guards

Record-side aggregates compute money sums for queries and report the aggregate
kind when one was asked. Document-side aggregates (`_answer_sum`,
`_answer_count`) apply two guards:

- **All retrieved documents contribute**, not just the top-ranked subset.
- **A one-item total is refused.** Presenting a partial sum as a total is a
  confident wrong answer; the abstention says so.

Bare aggregates with no topic noun take every amount in the retrieved spans as
the subject. Answers list their addends, and `/v1/rebar/verify` recomputes the
arithmetic server-side. Counts count mentions in sections that cover the topic
stems and abstain when no section carries the topic.

## Resolution before routing

Resolution runs in `handle()` after the hostile screen and before clause
splitting.

1. **Multihop sales walk.** Questions shaped "the sales|revenue|turnover|income
   of X's provider" resolve as a facts graph walk. Possessive titles in facts
   are relation edges; plain titles are alias edges. Relation synonyms fold
   while stored and while asked. The walk is bounded, cycles abstain citing the
   cycle, and a link recorded two ways abstains as ambiguous. File evidence
   merges into the same edge list; a fact and a file disagreeing is ambiguous.
   An untaught final entity can resolve by name similarity when there is a
   unique best candidate; inferred hops are labeled and never recorded as facts.
2. **General context resolution** (`REBAR_RESOLVE=1`) expands aliases and
   possessive chains from the facts store and record vocabulary before routing.
   Teaching turns are never rewritten; unresolved aliases stay untouched.
3. **Clause splitting**, then routing per clause.

## Answer shapes

The dispatcher returns one of:

- a value plus its span and citation;
- a record/query result;
- a conflict result naming the conflicting evidence;
- an abstention with a machine-readable reason.

The consumer never writes a record. Record mutations belong to the engine's
tool path and its confirmation gates.

## See also

- [Organs and organelles](../body/organs.md)
- [Organ retrieval](organ-retrieval.md)
- [Memory and records](memory.md)
- [Reasons](../reference/reasons.md)
