# The context package

Layer 4 is the bounded working set for one operation. In Rust it is a typed structure (`organ-rs/src/context.rs`, `ContextPackage`); in Python the consumer assembles the same shape from spans and handler results (see [Consumer and resolution](consumer.md)). The contract matters more than the language: computed values are kept separate from evidence, and verification is explicit data, never an assumption.

## The structure

| Field | Contents |
|---|---|
| `task` | `intent` (what was asked, as a string) and `scope` (the scope label the query ran under). |
| `evidence` | `EvidenceItem`s: a `SourceRef` (doc id, version, byte range, section header), the excerpt bytes fetched for it (latin-1, one char per stored byte, so offsets stay character offsets), a role (`Input`, `Output`, or `Evidence`), the retrieval score, `excerpt_start` (where the excerpt begins inside the section), and `truncated` when the excerpt is only part of a longer section. |
| `computed` | `ComputedValue`s: name, string value, whether the population was complete, the source refs it was computed from, and whether its arithmetic was verified. |
| `verification` | `complete_population`, `source_versions_valid`, `arithmetic_reconciled`, `conflicts` (list of strings), `abstained`, and `dropped_by_budget` (count). |

An abstention is a first-class package (`ContextPackage::abstain`): no evidence, no computed values, `abstained: true`, and the version and arithmetic flags at their vacuous values, so a caller can distinguish "checked, nothing found" from "never assembled".

## Build rules (`ContextPackage::build`)

- **Dedup by identity.** Hits dedup on `(doc_id, version, start, end)`; the same span arriving from two channels enters once.
- **Budget with a floor, shared fairly.** Evidence fetches exact bytes per hit. The first pass gives every hit a fixed 2 KiB share (or the whole budget when it is smaller), so a larger budget never admits fewer hits than a smaller one: 32 KiB keeps at least as many sources as 16 KiB. After every hit has had its share, the unspent budget is redistributed evenly to the truncated items. Once the budget is exhausted, further items are dropped and counted in `dropped_by_budget`; the first item is always admitted, so a single oversized section still produces a package with its drop visible downstream rather than an empty one.
- **Per-item cap and match window.** Each section is read under a cap: a 60 MB single-section document cannot become a 60 MB excerpt just because it ranked first. When a section is longer than its share and the query text is known, the excerpt is a window around the densest matching region (lines carrying query stems, weighted by inverse line frequency) instead of the section prefix: a needle at 90% of a 5 MB document is unreachable from a prefix. The item keeps the section's full `SourceRef`, records `excerpt_start`, and is marked `truncated`, so a partial read is visible rather than inferred. Scanning is bounded per section (32 MiB) and per package (64 MiB); when the scan budget is gone, the prefix is used.
- **Conflicts are detected, not resolved.** Two items from the same document and section header but different versions produce a conflict string (`doc#section versions X vs Y`). The package carries both; the caller decides. Nothing silently picks the newer version.
- **Versions are re-verified.** Every evidence ref and every computed ref is re-checked against the archive (`verify_ref`); one bad ref flips `source_versions_valid` for the whole package.
- **Completeness is conjunctive.** `complete_population` requires at least one computed value and every computed value flagged complete; with no computed values it is false, while `arithmetic_reconciled` stays vacuously true. An aggregate over a partial population therefore cannot masquerade as a total.

Serialization is hand-rolled JSON (`to_json`): task, evidence (source, excerpt, role, score), computed (name, value, flags, refs), and the verification block.

## Where it is used, and where it is not

The Rust `context` CLI command builds packages over the archive (`rebar-organ context <archive> <intent> <query...>`), the `context` daemon op builds them over the serving archive (`query` or explicit `refs`, optional scope, budget and per-item cap), and Rust tests exercise build, dedup, budget, cap, conflict and JSON-validity rules directly. The Python serving consumer consumes the daemon package in `ranked_spans` (`organ/consumer/consumer_text.py`), keeping the package on `ctx["_context_package"]` for citation code; an organ binary without the `context` op abstains instead of substituting plain search hits. Handlers still assemble their own per-turn traces on the result dict.

## Why typed, not textual

- **Verification is structural.** Flags travel with the data, so an unverified computed value is labelled, never silently promoted to a fact (the module docstring states exactly this rule).
- **Provenance survives.** Every span names its source ref, so answers cite the section instead of the file, and a reviewer can re-fetch the exact bytes by `(doc_id, version, start, end)`.
- **The bound is explicit.** The working set is sized by the operation (a definition needs one section; an aggregate needs the matched rows), which is how the archive can grow without bound while each turn stays small. Drops are counted, so truncation is visible in the package rather than inferred from a shorter answer.
## Reference: the JSON shape

```json
{"task":{"intent":"quarterly sales for Helios Energy","scope":"doc:ledger-q3,doc:report"},
 "evidence":[{"doc_id":"ledger-q3","version":2,"start":4096,"end":5120,"section":"Finance > Q3","role":"evidence","score":0.031250,"excerpt_start":0,"excerpt":"...","truncated":false}],
 "computed":[{"name":"sales_total","value":"4200","complete_population":true,"arithmetic_verified":true,"refs":[{"doc_id":"ledger-q3","version":2,"start":4096,"end":5120,"section":"Finance > Q3"}]}],
 "verification":{"complete_population":true,"source_versions_valid":true,"arithmetic_reconciled":true,"abstained":false,"dropped_by_budget":0,"conflicts":[]}}
```

Field order is the `to_json` emitter order (task, evidence, computed, verification); scores print at six decimals; excerpts are the fetched stored bytes decoded latin-1 (the archive's own convention), so a character offset is a byte offset and offsets, not regenerated text, are the identity of an item.

## Reference: build rules as code

```rust
// organ-rs/src/context.rs:assemble (trimmed)
let share = (budget_bytes as u64).clamp(1, FAIR_SHARE);    // fixed first pass
for h in hits {
    let key = (h.source.doc_id.clone(), h.source.version, h.source.start, h.source.end);
    if seen.contains(&key) { continue; }                    // dedup by identity
    let (start, end) = excerpt_range(arch, &h.source, item_cap, stems, &mut scan)?;
    let bytes = arch.fetch(&window(start, end))?;           // exact bytes
    if used + bytes.len() > budget_bytes && !evidence.is_empty() {
        dropped += 1;                                        // counted, never silent
        continue;
    }
    ...
}
// then redistribute the leftover evenly over truncated items
// conflicts: same doc + same section heading, different versions
if a.doc_id == b.doc_id && a.section == b.section && a.version != b.version { ... }
```

Note the budget floor in the condition: the first item is admitted even if it alone exceeds `budget_bytes`, because an empty package with `dropped_by_budget: 0` would be indistinguishable from an empty archive; admitting one and counting the rest makes truncation visible.
