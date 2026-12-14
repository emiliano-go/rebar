# Consumer and resolution

The consumer (`organ/consumer/`) turns retrieval into answers. It receives
ranked spans and record rows, assembles a [Context package](context-package.md),
runs the handler the question shape calls for, and either answers from the
assembled evidence or abstains with the reason named.

## Ranking over spans

`ranked_spans` is Rust-backed and doc-id scoped: the consumer passes the
documents it may cite, and spans outside that scope cannot reach the
package. Structure words are not topics: transaction verbs ("paid",
"sent") and quantifiers are treated as structure in anchor extraction, so
"how much did I pay the dentist" searches for the dentist, not for "pay".
Half-stems-present proceeds to the anchored handlers; a query with no stem
overlap at all abstains instead of retrieving by vibes.

## Handlers

- **Definition.** The docs model answers only with proof-of-definition: a
  stem-lexicon gate over the candidate section, the definition sentence
  cited, and a conflict-of-definition abstention when two sections define
  the term differently. Possessive questions never reach this handler.
- **Aggregates.** Sum and count questions compute over the retrieved
  spans or the whole archive (mention counting). The arithmetic is
  repeatable by anyone: the answer names the spans summed, so a reviewer
  can redo it.
- **Temporal choice.** When several dated sections match, the handler
  answers over the dated set (latest, on a day, between dates) instead of
  blending them.
- **Lookup and enumeration.** "Where is X" reads the archive index;
  list-shaped answers render as lists (thing first, day as a day), and
  superlatives speak the aggregate the question asked for, with a named
  refusal when the shape is unsupported.
- **Joins.** `join_on_record` matches rows across archives on a shared
  key inside the organ; the consumer receives matched rows with both
  provenances intact.

## Resolution across sources

Questions rarely name their source. Resolution runs before routing:

1. **Unified source reader.** Files, the databases directory, ingested
   spreadsheets, and harness-provided databases present one source
   interface, so resolution logic is written once against the reader, not
   per format.
2. **Alias and possessive expansion.** A facts-graph expansion rewrites
   surface mentions to canonical entities before routing, with the
   rationale recorded. Teaching turns ("remember that...") are never
   rewritten.
3. **Similarity inference.** When an entity is still unresolved, a
   similarity-based inference proposes candidates with a labelled
   rationale; a labelled guess can be questioned or refused, an unlabelled
   one cannot.
4. **Spreadsheet edges.** Ingested CSV and XLSX sources contribute
   provider edges, so multihop questions over sheets (sales sums across
   files) resolve through the same machinery as document hops.

Mismatch warnings are part of the contract: when two sources disagree
about a resolved entity, the answer carries the warning instead of
silently preferring one.
