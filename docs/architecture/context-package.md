# The context package

Layer 4 is the bounded working set for one operation: the request, the
evidence spans retrieved for it, any computed values, and the verification
flags that say what was checked. It is a typed structure
(`organ-rs/src/context.rs`, `ContextPackage`), not a concatenation of
strings that happens to fit in a window.

## What a package carries

| Field | Meaning |
|---|---|
| Request | The normalized turn text and its routing verdict. |
| Evidence spans | Exact spans fetched from the archive or record store, each with provenance (document id, section, anchor) and the stored bytes they were cut from. |
| Computed values | Aggregates and derived numbers (sums, counts, comparisons) computed by handlers over the spans, with the operation named. |
| Verification | Flags recording which gates ran: copy gate, replay, definition proof, conflict check. A missing flag is visible, not assumed. |

## Why typed, not textual

- **Verification is structural.** `verify` checks the package shape before
  use; a package that fails is refused rather than repaired, so a broken
  assembly cannot degrade into a plausible answer.
- **Provenance survives.** Every span names where it came from, so the
  answer can cite the section instead of the file, and a reviewer can
  re-fetch the exact bytes.
- **The bound is explicit.** The working set is sized by the operation
  (a definition lookup needs one section; an aggregate needs the matched
  rows), which is how the archive can grow without bound while each turn
  stays small.

## Assembly

The Python consumer assembles packages from organ responses: ranked spans
(retrieval, doc-id scoped), record rows (store reads), and computed values
(handlers in [Consumer and resolution](consumer.md)). Fetching is exact:
spans are sliced from stored blobs, so assembly never re-tokenizes or
summarizes its way to the evidence. If a required span cannot be fetched,
the package is incomplete and the turn abstains with the reason named;
partial evidence is reported as partial, never rounded up to whole.
