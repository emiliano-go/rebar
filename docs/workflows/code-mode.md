# Code mode: scaffold, generate, review

Code turns are deterministic handlers built on copy and substitute (`tool_system/rebar_code.py`, `tool_system/skeleton.py`, wired through the fallback and gates in `core_py/`). The doctrine is the same as everywhere else in the engine: findings are engine-emitted with line numbers, never model prose; every layer degrades to an honest `na` when its tool or tests are missing; and nothing is repaired silently.

## Commands

| Turn shape | What runs |
|---|---|
| `scaffold <app> from <docs_src/...> renaming <old> to <new> everywhere` | Whole-app scaffolding from a template tree with systematic renames (the shipped help example: `scaffold reviews_app from docs_src/bigger_applications renaming users to reviews everywhere`). |
| `generate <name> from <path> renaming <old> to <new>` | Stamp one file from a template with renames (help example: `generate audit_cmd from commands/check_cmd.py renaming check to audit`). |
| `review <file>` / `review the app` | The review handler (below) over one file or the loaded archive. |
| PR/maintainer turns (`what changed since HEAD~1` family) | Change summaries over the diff, through the same grounded-findings path. |

## How review works

`review <file>` runs ruff, pyflakes, and `node --check` where applicable, plus structural AST checks: long functions, deep nesting, duplicate function shapes, and mutable defaults. Findings return with line numbers, ranked by deterministic severity; no comment is ever generated, so the engine's message is the whole message. A shape fingerprint (`shape_fp`) decides when two files are structurally the same modulo identifiers, strings, and constants (Python via `ast`; JS/TS via token-kind sequences), which is the adaptation-threshold doctrine operationalized: near-duplicate shapes are found by structure, not by text similarity.

Template choice for generation is ranked deterministically, never by pool order: exact-name match, then stem, then derivation coherence with the requested new name, then shape-family size (clone families are the idiomatic pick), then shallower path; ties break alphabetically. The ranking was measured against `sorted(pool)[0]` on a leave-one-out bench before wiring and is admitted only because it won.

## Verification gates

Scaffolding and generation pass a gate ladder before anything is presented as done:

1. **Tree gate**: the generated tree must parse and satisfy the template's structural checks.
2. **CEGIS repair loop**: when the tree gate fails and its error names a renamed token, the offending segment is dropped and the scaffold re-verified. Each iteration removes at least one segment, so the loop terminates over a finite segment space; every drop is recorded in the ledger, and nothing is repaired silently.
3. **Test verification (L5)**: `verify_tests` runs the tree's own pytest suite in a materialized copy, with a bounded timeout. Missing pytest or missing tests degrade to `na`, honestly reported, never to a pass.

## Degradation contract

Every layer degrades to `na` when its inputs are absent: no linter installed, no tests in the tree, no template pool match, no parser for the file kind. The answer names the missing layer instead of approximating it, which is the same abstain-with-reason contract as the record tools, applied to code.

Code mode can be switched off for a deployment with `REBAR_CODE=0`: scaffold, generate, review, and outline turns then fall through to normal routing instead of the code handlers (PR review stays available, it is a separate handler). The toggle is read from the service environment at turn time, so restarting the service with the variable unset re-enables it.
