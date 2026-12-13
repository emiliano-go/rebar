# Phase 2 plan: schema-driven argument binding in Rust

Status: implemented 2026-12-13 (kernel + glue landed; see roadmap Phase 2).
Companion to the roadmap
(`~/Documents/Rebar-consolidated-implementation-testing-product-direction.md`,
§2.2 and Phase 2).

## Layout decision: the core is `core-py` + `core-rs`

The engine core is split by language, and named accordingly:

- `core_py/`; the Python core (formerly `system/`; the underscore is
  required for a valid Python package name). All `system.*` imports
  become `core_py.*`.
- `core-rs/`; the Rust core (formerly `core-rs/`). Crate
  `rebar-core`, library `librebar_core.so`. Loader paths updated in
  `core_py/route_rs.py`, `organ/spanselect.py`, `organ/compose.py`,
  `tool_system/mcp_client.py`.
- `decoder-rs/` is untouched: it is the organ (serving) layer, not core.
- Configuration names (`REBAR_FASTPATH`, `REBAR_FASTPATH_LIB`) are kept
  for compatibility; only directory/crate/library names change.

Both cores keep the established pattern: Rust owns hot kernels,
Python owns policy/glue and remains the fallback.

## Goal

Replace `mcp_client.extract()`'s regex/cue basics with a schema-driven
binder in Rust that:

1. Binds typed arguments for arbitrary JSON Schemas: nested objects,
   arrays, enums, ranges, patterns, `oneOf`/`anyOf`/`allOf`, `$ref`.
2. Records provenance per argument (`user_text`, `previous_result`,
   `approved_default`) in a typed IR.
3. Validates the result against the schema before any call is proposed.
4. Refuses rather than guesses: unbound required arguments, invalid
   values, ambiguous combinators, and values absent from their claimed
   source are all refusals with diagnostics.

## FFI contract

`rb_bind_arguments(spec_json, user_text, previous_results[], allow_defaults, today_iso)
-> IR JSON bytes` (leaked buffer freed via `rb_free_u8`, the compose
precedent). New crate dependencies: `serde_json` (schema parsing) and
`regex` (span patterns + `pattern` validation). Hand-rolling a JSON
parser for arbitrary harness schemas is the wrong risk.

IR shape:

```json
{"tool": "github.compare_commits",
 "arguments": {"repository": {"value": "emiliano-go/rebar", "source": "user_text"}},
 "missing_required": [], "invalid": [], "schema_valid": true,
 "diagnostics": [{"property": "head", "reason": "..."}]}
```

## Function-per-function mapping (Python today -> Rust)

| Python | Rust |
|---|---|
| `_money`, `_bool` | `money_span`, `bool_span` |
| `_phrase` / `_after` + `FIELD_CUES` | `span_for_property`: proximity to the property's own name/description tokens, then generic discourse cues. The per-name cue table is deleted. |
| `QUOTED/EMAIL/URL/PATHISH/REPOISH` | same patterns via `regex` |
| `ctl.ex_date` / `ctl.ex_time` | `date_span`/`time_span` anchored on the passed-in today |
| `extract()` loop | `bind_value` recursion |
| copy-gate `refused` records | IR diagnostics, mapped back in Python |

## Binding engine

`bind_value(schema, root, ctx, path)`:

- `$ref` resolution against the root spec, depth-capped, cycle-safe
- `allOf`: merge subschemas, bind once. `anyOf`: first fully-binding
  branch. `oneOf`: exactly one branch may fully bind; ambiguity refuses
- Objects recurse per property; arrays bind per clause (split on
  `,`/`;`/`and`): scalars first-typed-token per clause, objects one
  per clause; indeterminate item counts refuse
- Numbers: candidates scored by proximity to property cues, consumed
  once (used-span set), filtered by range; `between A and B` binds
  min/max properties pair-wise
- Strings: enum span, typed spans (email/url/path/repo/quoted),
  date/time when the property hints it, expression span
  (operator-bearing digit run) when the property hints expression,
  then cue spans
- Sources in order: `user_text`, then `previous_result` (candidate
  must occur in a prior tool result; searched, never reconstructed),
  then schema `default` only when the caller approves defaults
- Validation pass over the bound IR: types, ranges, patterns, enums,
  required, `additionalProperties`; `schema_valid` gates the call

## Python glue

- `bind_arguments(ctl, text, f, previous_results, allow_defaults) -> IR | None`
- `extract()` becomes a compatibility wrapper (plain args + missing),
  falling back to the current Python implementation when the kernel is
  unavailable or `REBAR_RUST_BIND=0`
- `turn()` consumes the IR: refuses on missing/invalid, trace reports
  per-argument sources; previous results come from tool messages

## Phasing and gates

1. Rename `system/` -> `core_py/`, `core-rs/` -> `core-rs/`
   (crate `rebar-core`, `librebar_core.so`); import smoke + layering +
   gen_docs green. *This document lands with this step.*
2. Kernel skeleton + scalar binders + `user_text` provenance; parity
   on existing `mcp_client_test` extract cases through the wrapper.
3. Objects/arrays/combinators + validation pass.
4. `previous_result` + `approved_default` sources; `turn()` IR wiring.
5. Bench gates + roadmap update.

Acceptance gates (no step merges below these): Rust unit tests per
binder (refs, combinators incl. ambiguous-`oneOf` refusal, nested and
array binding, range/pattern rejection, multi-number disambiguation,
provenance absence refusal); fake-harness args accuracy 6/13 -> >=10/13;
discovery/pick and MCP-Atlas counts unchanged; `mcp_client_test`,
`agent_bench_test`, layering and gen_docs suites green throughout.

## Risks and decisions

- Date semantics parity is the main drift risk: mitigated by a phrase
  corpus test comparing Rust output to `ctl.ex_date`/`ex_time`.
- Arrays of objects from prose are genuinely ambiguous: policy is
  refuse-when-indeterminate (correctness over coverage).
- Two new crate dependencies (`serde_json`, `regex`): compile time
  only, no runtime cost.
- Float formatting differs between Rust/serde and Python json: tests
  compare parsed values, never strings.
