<!-- description: Code mode turns: scaffold, generate, and review, run as deterministic handlers over the external rebar-code MCP server with an explicit compatibility fallback and verification gates. -->

# Code mode: scaffold, generate, review

Code turns are deterministic handlers wired through the fallback and gates in `core_py/`. Command recognition lives in `core_py/code_commands.py`, so outline, review, scaffold and generate turns are still recognised when the local compatibility copy is absent. The executor is the external **rebar-code** MCP server when one is configured; `tool_system/rebar_code.py` and `tool_system/skeleton.py` in this checkout are a labelled compatibility copy, used only as an explicit fallback for execution and verification. The doctrine is the same as everywhere else in the engine: findings are engine-emitted with line numbers, never model prose; every layer degrades to an honest `na` when its tool or tests are missing; and nothing is repaired silently.

## Where code mode executes

Code mode speaks MCP (JSON-RPC 2.0 over stdio) to the rebar-code server, one persistent session per process. The external tools are `code_status`, `code_review`, `code_outline`, `code_explain`, `code_scaffold` and `code_generate`; review, outline, explain, scaffold and generate turns map onto the matching tool and their Markdown/structured result is rendered by the existing code-mode answer path.

The server is located in this order:

1. `REBAR_CODE_CMD` - a full command line.
2. `REBAR_CODE_SERVER` - the server executable or script.
3. `$REBAR_CODE_HOME/codegen/serve`, with `REBAR_CODE_HOME` defaulting to the sibling `rebar-code` checkout of the shared repository's **main worktree** first (a linked worktree under `/var/tmp` still finds the checkout next to the main one), then of this checkout's own parent.

`REBAR_CODE_TIMEOUT` bounds one reply (default 30 s). A server that is configured but times out, refuses or crashes is reported as an error; the local copy is never substituted for it silently. When no server is configured or available, rebar answers from the local compatibility copy and says so in the answer; `REBAR_CODE_LOCAL=0` turns that downgrade into an honest refusal instead.

The server's stderr is kept with bounded memory: the last `REBAR_CODE_STDERR_LINES` lines (default 200) in a ring, each line capped at 4096 characters, plus an optional spill file (`REBAR_CODE_STDERR_LOG`, capped at `REBAR_CODE_STDERR_LOG_MAX` bytes). An error quotes the last `REBAR_CODE_STDERR_TAIL` lines (default 20) and says how many earlier lines were dropped, so a traceback keeps its context without growing without bound.

## Commands

| Turn shape | What runs |
|---|---|
| `scaffold <app> from <docs_src/...> renaming <old> to <new> everywhere` | Whole-app scaffolding from a template tree with systematic renames (the shipped help example: `scaffold reviews_app from docs_src/bigger_applications renaming users to reviews everywhere`). |
| `generate <name> from <path> renaming <old> to <new>` | Stamp one file from a template with renames (help example: `generate audit_cmd from commands/check_cmd.py renaming check to audit`). |
| `review <file>` / `review the app` | The review handler (below) over one file or the loaded archive. |
| PR/maintainer turns (`what changed since HEAD~1` family) | Change summaries over the diff, through the same grounded-findings path. |

## Reading a messy command

Recognition is copy, not generation. The strict grammar in `core_py/code_commands.py` is always tried first on the sentence as written; only when it does not match does the copy gate in `core_py/code_ground.py` repair the command part:

- a lost space is split against the keywords the grammar owns (`ledgerfrom` -> `ledger from`, `frompkg/reader.rs` -> `from pkg/reader.rs`, `handlerto` -> `handler to`);
- a dropped, doubled or transposed byte in a keyword or verb is repaired to the keyword it is one edit from (`frrom`, `tto`, `outlnie`, `scafold`);
- a path or name is resolved against the loaded archive's own file vocabulary - every file path, its suffixes, stems and identifier pieces. Only an unambiguous nearest entry is used; a token too far from every entry, or equally near two, is kept as written rather than guessed.

Two things are never repaired. Code after `code:`/`snippet:` is the user's payload and is copied verbatim. Rename values (`renaming <old> to <new>`) are literal substitution keys: a typo in one is ambiguous, so rewriting it would rename a different identifier. If the sentence carries no target at all, the turn does not become a code command; it falls through to the rest of the pipeline (or abstains with the reason), exactly as before.

`bench/code/code_grounding_probe.py` measures the three modes (`strict`, `grounded`, `grounded+vocab`) on saved rows: exact, done, abstain and latency per row, with optional extra perturbations and an optional general-intent file to count false code routes. `tool_system/code_grounding_test.py` pins the parsers and `tool_system/code_grounding_mcp_test.py` pins the MCP calls they produce.

## Spec-aware generation

A `generate` request can carry the contract the copied file has to meet, after
the command:

```
generate price from textfmt.py renaming money to price \
    signature: price(cents, symbol="$") example: price(250, "\u20ac") == "\u20ac2.50"
```

`tool_system/code_spec.py` splits that tail off before the rename clause is
parsed, runs the template executor on the command part, then applies four
deterministic, recorded post-passes to the generated file:

| Pass | What it does | Why |
|---|---|---|
| import repair | `from ids import invoice_id` when `ids.py` defines `order_id` becomes `from ids import order_id as invoice_id` (inverse rename first, then a unique shared suffix; no candidate means no change and a recorded reason); an external import keeps its original name and gains the rename as an alias (`from collections import Counter as Tally`) | a renamed reference still compiles and dies at import time |
| attribute guard | a renamed attribute is reverted when its object is not owned by the file: `self.items.get(k)` keeps `get` under `{get: fetch}`, while `self.get(k)` and `mod.get(k)` rename | a segment rename is blind to ownership and renames dict methods by accident |
| signature merge | the requested `signature:` is adopted on the generated definition (new parameters appended with their annotation/default, function renamed when the spec names it) | the template's signature is not the requested one |
| example-verified parameterization | with `example:` lines, the bounded candidates that replace a new parameter's default literal in the body (including a string prefix: `"$%d.%02d"` becomes `symbol + "%d.%02d"`) are run in a subprocess against the archive, and the first candidate that passes every example is kept | a default that the body hard-codes is a silent contract break |

Every pass is reported in the reply (`repairs`, `spec`, `examples`,
`candidates`); a failed example is reported, never hidden, and the file is
still returned so the reader can see what ran. Without an archive or an
interpreter the examples are `na` with the reason. With no spec tail the
template path is unchanged.

The measurement for this layer is `tool_system/codegen_eval.py`: a task
corpus (function, class, script, multi-file scaffold, config, SQL, web and
honesty tasks, each with executable checks), an `identity` control, the
`legacy` and `template` generate paths and the `scaffold`/`mcp_scaffold`
executors, with per-family pass/compile/check counts and latency. It grades
by materializing the submission into the corpus and running it - never by
matching words. `--corpus fastapi` adds adaptation tasks over fastapi's public
`docs_src` (a cached shallow clone, or `REBAR_FASTAPI`), pairing files only when
their differing top-level names share a trailing segment so the rename clause
is a real one. `tool_system/codegen_eval_test.py` pins the harness itself
(a known-good submission passes, the identity control fails, an expected
abstain rejects an answer, a raising check is a failed check) and the
`code_spec` passes.

## How review works

`review <file>` runs ruff, pyflakes, and `node --check` where applicable, plus structural AST checks: long functions, deep nesting, duplicate function shapes, and mutable defaults. Findings return with line numbers, ranked by deterministic severity; no comment is ever generated, so the engine's message is the whole message. A shape fingerprint (`shape_fp`) decides when two files are structurally the same modulo identifiers, strings, and constants (Python via `ast`; JS/TS via token-kind sequences), which is the adaptation-threshold doctrine operationalized: near-duplicate shapes are found by structure, not by text similarity.

When the review target is one file and other files are loaded, the structural
pass also reports **cross-file near-clones** using 3-gram Jaccard over the
shape-token sequence. The report is advisory (`near-clone`, with the matching
file and overlap percentage); it never blocks a review or rewrites code.

The same review reads the files an operator edits by hand: shell scripts (unquoted expansions, `rm -rf` on a variable, downloads piped into an interpreter, `docker run --privileged` or with the Docker socket mounted), Dockerfiles (unpinned base image, credentials in `ENV`/`ARG`, root `USER`), Kubernetes and Compose YAML (privileged pods, host namespaces, hostPath mounts, unconfined profiles), CI workflows (untrusted event data in `run:`, `pull_request_target` checking out the PR head, `write-all` permissions, actions tracking a branch), Terraform (public storage, world-open ingress, hardcoded keys), Make recipes and SQL (a password in the statement). Each DevOps rule is lexical and anchored to its line, so a finding can be checked by opening the file; danger is reported as `security`, hygiene (an unpinned image, a missing `USER`) as `maintainability`. `tool_system/code_review_test.py` keeps a labeled corpus of these files and gates recall and precision on it.

Template choice for generation is ranked deterministically, never by pool order: exact-name match, then stem, then derivation coherence with the requested new name, then shape-family size (clone families are the idiomatic pick), then shallower path; ties break alphabetically.

## Verification gates

Scaffolding and generation pass a gate ladder before anything is presented as done:

1. **Tree gate**: the generated tree must parse and satisfy the template's structural checks.
2. **CEGIS repair loop**: when the tree gate fails and its error names a renamed token, the offending segment is dropped and the scaffold re-verified. Each iteration removes at least one segment, so the loop terminates over a finite segment space; every drop is recorded in the ledger, and nothing is repaired silently.
3. **Test verification (L5)**: `verify_tests` runs the tree's own pytest suite in a materialized copy, with a bounded timeout. Missing pytest or missing tests degrade to `na`, honestly reported, never to a pass.

## Degradation contract

Every layer degrades to `na` when its inputs are absent: no external server, no linter installed, no tests in the tree, no template pool match, no parser for the file kind. The answer names the missing layer instead of approximating it, which is the same abstain-with-reason contract as the record tools, applied to code.

Code mode can be switched off for a deployment with `REBAR_CODE=0`: scaffold, generate, review, and outline turns then fall through to normal routing instead of the code handlers (PR review stays available, it is a separate handler). The toggle is read from the service environment at turn time, so restarting the service with the variable unset re-enables it.
