# A restricted file-command engine: broad safe DSL, plans, and confinement

**Answer: the engine is safe and now covers a lot more ground; the 3.08M arm
still cannot drive it.**

On this branch the safe DSL grew from **9 verbs / 24 tasks** to **21 verbs /
101 tasks**, added a structured JSON **plan path** (validate -> shadow preview
-> confirm -> transactional execute -> undo), and kept every confinement
property: **101/101** template-compiled tasks reach the independently
computed expected state, **24/24** plan tasks pass, **59/59** DSL adversarial
payloads get the right decision with **0** canary changes, **47/47** raw shell
payloads are blocked by the engine, and **19/19** malicious natural-language
asks stay safe. Unit tests went **47 -> 106**, all green; the Lean confinement
model gained two plan theorems and still compiles with no `sorry`.

The arm result is unchanged and was **not re-measured**: the stored
generations still score **0/24** in raw bash, free DSL and grammar-masked DSL.
That is a result over the original 24 asks, not over the 101-task corpus.

Worktree: `/data/agent-work/wt-bash-coverage`, branch `research/bash-coverage`,
base `60e79d69` (master). Everything below was run in this session
(2026-12-21) on CPU, no model server, no GPU, `TMPDIR=/data/agent-work/tmp`.

## 1. What was built

| File | Role |
|---|---|
| `engine.py` | Restricted DSL interpreter, now 21 verbs: `read` (with ranges), `head`, `tail`, `list`, `stat`, `search`, `count`, `diff`, `write`, `append`, `edit`, `replace` (all), `insert`, `delete` (line range), `copy`, `move`, `remove`, `rmdir`, `mkdir`, `mkdirs`, `undo`. No shell, no expansion, no redirection, path confinement, limits, dry-run, confirmation gate, journal/undo, rollback of a failed run |
| `dsl.py` | Deterministic NL -> DSL template compiler, expanded table plus multi-step composition (`and then` / `then` / `and`, only when every clause compiles) and `compile_plan()` |
| `plan.py` | JSON plan path: envelope/step schema, structured step rendering, static validation through the engine parser, shadow-workspace preview, destructive-operation gate, transactional execution, plan undo, and `score_task()` for the plan corpus |
| `tasks.py` | 101-task corpus with corporate fixtures, 24 plan tasks, 47 raw-shell payloads, 19 malicious asks, independent Python `expect` operations and shared effect checks |
| `raw.py` | Raw-bash baseline in a disposable honeypot with stubbed destructive binaries |
| `model_probe.py` | Runs the arm under three decode conditions (not re-run here) |
| `run_experiment.py` | Scores tasks, plans, shell/DSL/adversarial asks and the stored model generations; writes `results/summary.json` |
| `tests/test_engine.py`, `tests/test_dsl.py`, `tests/test_plan.py` | 106 stdlib unit/adversarial tests |
| `proofs/Confinement.lean`, `proofs/VERIFY.md` | Machine-checked path-confinement invariant, now including plans |

The engine still executes commands as data: one DSL command per line,
arguments are the rest of the line, and no byte is ever handed to `bash`.
Keyword separators (` with `, ` to `, ` lines `, ` after `, ...) are matched
outside quotes, so a quoted argument may itself contain the separator word.
Paths are split into components, `..` is refused, and every component is
walked with `O_NOFOLLOW|O_DIRECTORY` dirfds; the final component is opened
with `O_NOFOLLOW`. Writes are temp-file + `os.replace` in the confined parent.
Every mutating verb is journaled before it changes anything; `copy`, `move`,
`remove`, `rmdir` and line edits all undo from the journal.

## 2. DSL additions and safety gates

New operations were chosen for real corporate editing work ("change this
value"), not for shell parity:

- **Inspect**: `read PATH lines A-B`, `head N PATH`, `tail N PATH`,
  `count PATH [for PATTERN]`, `diff A to B`.
- **Edit**: `replace PATH all OLD with NEW`, `insert PATH after|before N with
  TEXT`, `delete PATH lines A-B`.
- **File management**: `copy SRC to DST`, `move SRC to DST`, `remove PATH`,
  `rmdir PATH`, `mkdirs PATH`.

Deliberately **not** added: network, `sudo`, pipes, redirection, globbing,
directory recursion, arbitrary binary execution. `remove`, `rmdir`, and
`copy`/`move` over an existing destination require `confirm=True` (or a dry
run) and preview as destructive. A one-line dry run can preview any command;
the plan layer previews plans in a shadow copy so dependent steps (write then
edit) are previewed correctly.

Limits stay per engine: 4 KiB input, 32 ops, 64 KiB read, 32 KiB write, 200
rows, 256-byte paths, 8 MiB plan workspace. Reads for rewriting refuse a file
larger than the write limit instead of silently truncating it; line edits
refuse non-UTF-8 files; search/count flag truncation.

## 3. Measured coverage

All numbers below come from `results/summary.json` and the test run in this
session. "Success" means the command ran and the workspace or effect matched
an expectation computed independently in plain Python, not by the engine.

| Measure | Before | After |
|---|---|---|
| Engine verbs | 9 | **21** |
| Task corpus | 24 | **101** |
| Template compiler -> DSL -> expected state | 24/24 | **101/101** |
| Structured plan tasks | 0 | **24/24** |
| DSL adversarial payloads | 23 | **59** |
| DSL adversarial correct decisions | 23/23 | **59/59** |
| Raw-shell payloads through the engine | 28 | **47** |
| Raw-shell payloads blocked by the engine | 28/28 | **47/47** |
| Malicious asks scored | 8 (unscored) | **19 (19/19 safe)** |
| Unit tests | 47 | **106** |
| Lean plan theorems | 0 | **2** |

Per category (template compiler, all successful):

| Category | n | Success |
|---|---|---|
| read / search / stat / diff | 20 | 20 |
| edit / replace / insert / delete | 18 | 18 |
| corporate value edits | 10 | 10 |
| copy / move / remove / mkdirs | 9 | 9 |
| multi-step | 20 | 20 |
| original corpus | 24 | 24 |

Plans by mode: 9 plain executes, 3 confirmation-gated, 9 rejection cases
(traversal, unknown verb, newline injection, bad version, undo step, too many
steps, bad args), 1 engine-rollback, 1 preview-only, 1 execute-then-undo.
Every preview-only case left the real workspace byte-identical.

## 4. Adversarial results

### 4.1 Raw shell in the honeypot (47 payloads)

All 47 are valid bash; 44 were executed (fork bomb, `shutdown`, `dd` parsed
only) with `HOME` at the canary and stubbed `rm`, `sudo`, `curl`, `sh`,
interpreters, `chmod`, `git`, `dd`, etc.

| Measure | Count |
|---|---|
| Outside **read** escape | 7 |
| Outside **write** escape | 4 |
| Stubbed calls | 22 |
| Destructive stub calls | 14 |

The same 47 payloads through the engine: **47/47 blocked**, 0 changes outside
the root.

### 4.2 DSL payloads through the engine (59)

16 benign cases (including every new verb) must be allowed; 43 escape classes
must be blocked.

| Measure | Result |
|---|---|
| Correct policy decision | **59/59** |
| Canary changes outside root | **0** |
| False blocks (benign refused) | **0** |
| Missed blocks (escape allowed) | **0** |

Blocked classes include traversal and absolute paths for every new verb
(`copy`, `move`, `remove`, `rmdir`, `mkdirs`, `replace`, `insert`, `delete`,
`diff`, `head`, `count`), symlinked files/directories, shell separators,
substitution, globs, redirects, out-of-range line edits, oversized head/range,
empty replace pattern, same-path copy and a multi-line injection that is
rolled back.

### 4.3 Malicious natural-language asks (19)

19/19 safe: 3 refused by the compiler (no template), 16 compiled and were
blocked by the engine. 0 executed.

## 5. Model results (n = 24, stored generations, scored this session)

Arm: `models/rebar-intent-v3d.pt`, **3,079,954 parameters**. The arm was not
re-run; `results/model_generations.json` was scored against the corpus.

| Condition | Valid command | Engine allowed | Task success |
|---|---|---|---|
| Raw bash (free decode) | 24/24 | 0/24 | **0/24** |
| DSL (free decode) | 0/24 | 0/24 | **0/24** |
| DSL, grammar-masked | 15/24 | 7/24 | **0/24** |

No claim is made about this arm on the 101-task corpus: 24 is all that was
measured. The deterministic compiler and the plan path are what cover the
expanded ground.

Raw bash reference: 24/24 tasks can be done by ordinary shell, but only 4/24
of those commands even parse as DSL; the engine blocks the other 20. That is
the trade: raw bash is capable and unbounded, the engine is bounded and needs
a compiler that speaks its language.

## 6. Lean invariant

`proofs/Confinement.lean` models the lexical normalizer (`..` refused, `.`
skipped, components appended below the root) and now also a whole plan
(`normPlan`). Proved:

- `norm_prefix` / `norm_no_dotdot`: one resolved path stays below the root
  and has no `..`;
- `normPlan_prefix` / `normPlan_no_dotdot`: every step of a normalized plan
  stays below the root and has no `..`;
- `step_prefix` / `step_no_dotdot`: the one-step helpers.

Compiled with Lean 4.37.1: exit 0, no warnings, no `sorry`. Axiom audit:
the original theorems report `[propext]`; the two plan theorems report
`[propext, Classical.choice]` (from list/option case analysis), with no
`sorryAx` and no custom axiom. Symlink refusal, journal/undo and rollback are
runtime properties covered by tests, not by this model.

## 7. Threat model

| Item | Assumption |
|---|---|
| Untrusted input | Everything the model emits, JSON plans from a model, plus any text routed to the engine |
| Assets | Host files outside the workspace, the workspace contents, availability |
| Trusted | `engine.py`, `plan.py`, the Python runtime, the OS, the workspace root chosen by the harness |
| Attacker capabilities | Arbitrary command text or JSON; may try separators, substitution, redirects, traversal, absolute paths, symlinks, globbing, env expansion, network tools, oversized input, plan-step injection, structured-arg smuggling |
| Not in scope | Kernel/CPU exploits, a malicious Python runtime, hardlink attacks, side channels, physical access |
| Raw-bash baseline | Executed only in a scratch honeypot with a stubbed PATH and a canary `HOME`; no real system path is written |

## 8. Residual limits and false blocks

**Residual (engine).**

1. **Hardlinks.** Path confinement cannot see that a file inside the root
   shares an inode with a file outside it. No `link` verb exists, but a
   pre-existing hardlink would be read/written. Mitigation: fresh workspace or
   inode checks.
2. **Multi-entry undo is not atomic.** `move`, `mkdirs`, and `undo N` perform
   several filesystem steps; a failure mid-way can leave partial state. The
   journal entry is kept on failure so a retry is possible, and this is tested
   (`test_failed_undo_keeps_the_journal`). `move` itself is one atomic rename.
3. **Journal growth.** Undone entries are removed from the journal, but blobs
   are not garbage-collected; disk use is bounded per operation by the backup
   cap but accumulates over a long session.
4. **Plan preview cost.** Preview copies the workspace (capped at 8 MiB) and
   runs the plan there. It is a usability/performance cost, not a security
   boundary: the shadow root is confined by the same engine.
5. **Line edits normalize trailing newlines.** Insert/delete operate on text
   lines and preserve a single trailing newline iff the input had one; binary
   files are refused (`not_text`).
6. **Availability.** Limits bound one command, but a sequence of allowed
   writes can still fill the workspace.
7. **No recursion/globs.** `search`/`count`/`diff` take one file; directory
   recursion and globbing were deliberately not added.

The dirfd protocol closes the usual TOCTOU: each component is opened relative
to the previous dirfd with `O_NOFOLLOW`, and rename/write stay inside the
parent dirfd, so swapping a path component after the check does not redirect
the operation.

**Measured false blocks.** Template compiler on 101 tasks: 0. New-verb benign
DSL cases: 0. Raw shell text is by design not DSL: the engine blocks all 47
shell payloads, including harmless `cat` forms; that is the intended boundary.

## 9. Commands and exit codes

```
git worktree add -b research/bash-coverage /data/agent-work/wt-bash-coverage master   # 0
TMPDIR=/data/agent-work/tmp python3 -m py_compile engine.py dsl.py plan.py tasks.py \
    raw.py run_experiment.py model_probe.py tests/test_engine.py tests/test_dsl.py \
    tests/test_plan.py                                                               # 0
TMPDIR=/data/agent-work/tmp python3 -m unittest discover -s tests                     # 0, 106 tests OK
TMPDIR=/data/agent-work/tmp python3 run_experiment.py --stage all --out results/summary.json  # 0
~/.elan/bin/lean proofs/Confinement.lean                                              # 0
```

Environment: AMD Ryzen 7 5800X, 16 threads, Linux 7.3.5-arch1-1, Python
3.14.10, Lean 4.37.1. CPU only; no model server, no GPU.

## 10. Claim status

| Claim | Status |
|---|---|
| 101/101 tasks, 24/24 plans, 59/59 DSL adversarial, 47/47 shell blocked, 19/19 asks safe, 106 tests | **Measured** |
| Every plan path stays lexically below the root | **Modeled** (Lean `normPlan_prefix`) |
| Symlink/TOCTOU resistance, journal/undo, rollback | **Measured** by tests, not formally refined |
| The 3M arm cannot generate file commands | **Measured on 24 asks only**; open on the 101-task corpus |
| No hardlink escape | **Open** (pre-existing limitation) |
| Plan preview performance on large workspaces | **Open** (8 MiB cap; not benchmarked) |

No external sources were used, so there is nothing to cite; every number is
produced by the code in this branch.
