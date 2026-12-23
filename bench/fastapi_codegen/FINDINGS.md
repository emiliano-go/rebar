# Findings: FastAPI code generation through rebar-code

Date: 2026-12-22. Worktree `/data/agent-work/wt-opt-codegen2` (`opt/codegen2`).
Harness: `bench/fastapi_codegen/run.py`. Raw rows:
`results/fastapi_codegen_model.json`. Tables: `results/RESULTS_MODEL.md`.

## Verdict

**rebar-code's code generation is copy-first and deterministic, not generational.**
The component that generates code is the template/scaffold path
(`skeleton.generate` / `rebar_code.scaffold_cegis`, served by the rebar-code MCP
`code_generate`/`code_scaffold` tools). `PointerCopyGenHead` is not in that path
at all - it realizes natural-language spans. The byte model inside rebar-code's
`code_generate` is a *slot filler* over a shape already in context, and on
FastAPI it produced **0 effective passes in 12 tasks** because its copy gate is
nearly closed and its base model writes whitespace.

## Test bed

- FastAPI checkout `/var/tmp/lc_fa_0omgd1ep` (docs_src + tests).
- FastAPI venv `/tmp/fa_probe_venv` (fastapi 0.168.4, httpx, pytest,
  inline_snapshot).
- 12 `docs_src` tutorial modules with their upstream pytest files as the
  oracle: GET, POST+Pydantic, path/query/header params, error handlers,
  in-memory updates, security dependency. All 12 upstream tests pass on the
  untouched files (verified before the run).
- rebar-code checkout `/home/eclipse/Documents/GitHub/rebar-code`, checkpoints
  and index under `/data/ornith-byte` (`rebar8_v7.pt`, `rebar8_copygate2.pt`,
  `plain/fa-full`).

## Results

| arm | n | file parse | FastAPI test pass | effective pass (file changed) | shapes | shape parse | structure | slots | empty fills | errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| copy (`skeleton.generate`) | 12 | 12 | 1 | 1 | - | - | - | - | - | - |
| identity control | 12 | 12 | 1 | - | - | - | - | - | - | - |
| hybrid (gate, in-process) | 12 | 3 | 3 | **0** | 10 | 9 | 0 | 12 | 4 | 8 shape crashes |
| genhead-only (`gforce=0`) | 12 | 2 | 0 | **0** | 18 | 5 | 0 | 30 | 30 | 0 |
| copyfill-only (`gforce=1`) | 12 | 3 | 3 | **0** | 10 | 9 | 0 | 12 | 4 | 8 shape crashes |
| MCP `code_generate` (hybrid) | 12 | 0 | 0 | **0** | 5 | 4 | 0 | 6 | 2 | 7 tool errors |
| raw PointerCopyGenHead | 12 | 0 | 0 | **0** | - | - | - | - | - | - |

The three "test pass" rows in the hybrid/copyfill arms are **trivial**: a fill
crashed before changing the file, so the original file passed its own test. The
effective count is zero. Copy and identity are identical because for 10 of 12
tasks the best sibling template has the same top-level names, so the copy path
is a plain copy; the one pass (`security/tutorial001.py` copied from its
`_non_an` sibling) is a pure copy where annotations do not change behaviour.
Two tasks got real renames (`update_item -> create_item`, and the error handler
pair) and both failed the upstream tests.

## Representative failures

- Hybrid, `query_params/tutorial001.py` (MCP and in-process):
  slot `return fake_items_db[skip : skip + limit]` filled with `""`, so the
  function body is empty and the module no longer parses:
  `expected an indented block after function definition`.
- Hybrid, `body/tutorial001.py`: the fill raised
  `ValueError: bytes must be in range(0, 256)` inside
  `slot_editor.gen_span` (`return bytes(out)`). The retrieval index stores
  260-symbol entries; when the copy gate retrieves BOS/EOS/EOT (id >= 256) and
  `gforce` forces the copy, `bytes()` rejects it. Through MCP this becomes
  `RebarCodeError: code_generate failed: ValueError...` and 7 of 12 calls fail
  this way.
- genhead-only: every one of 30 slots filled with `""`; 5 of 18 shapes still
  parse (the docstring remains the body) but 0 preserve structure.
- Raw PointerCopyGenHead with the FastAPI file in context:
  `"In simple terms, the key fact isRepositoryRepository contextapi Fast Fast."`
  - prose with copied fragments, no parseable Python in 12/12.

## Why the hybrid fails (measured, not assumed)

1. **The copy gate is nearly closed.** `hotpath` records retrieval hit
   `mean=1.0` but gate `mean=0.054` over the first 16 decode steps of a real
   slot. `g_eff = g * hit` stays around 0.05, so `(1-g_eff)*p_base` dominates
   and the copy mechanism is effectively off. Retrieval is not the wall.
2. **The base model writes whitespace.** With the gate nearly closed the byte
   model's top prediction after the anchor is a space, which the fill strips to
   an empty string. The model has no code intent beyond the shape prefix.
3. **The conditioning reach is ~128-192 bytes** (rebar-code README), while a
   FastAPI module is several KB. `shapegen.condition` gives the model the
   ticket plus the shape prefix, not the repository context, so the endpoint's
   purpose is mostly out of reach.
4. **Special symbols crash the decoder.** `gen_span` assumes every argmax is a
   byte (`bytes(out)`); the 260-symbol vocabulary includes BOS/EOS/EOT.
5. **The MCP tool reloads everything per call.** `codeinspect.generate` builds
   `_model_session` (model + gate + index prefill) inside every
   `code_generate` request: 5.26 s mean per measured MCP call, versus 3.6 s once
   for the in-process session load.

## Hot path and the Rust directive

`hotpath` on one slot fill (16 steps, CPU): **model forward 99.0%** (45.7 ms
p50), retrieval 0.6%, gate 0.4%, argmax 0.1%. The production hot path is the
PyTorch `Rebar7` forward loop in Python (`model/rebarloop_fast.py`,
`codegen/slot_editor.py` per-byte loop, `model/obindex.py` V2 retrieval).

Rust coverage in this stack: the base `decoder-rs` has a Rust byte decoder
(`abi_core.rs`, 260-vocab) and a port of copyfix2's 8-gram `ByteIndex` + copy
gate (`decoder-rs/src/copy.rs`, table_bits=18). It does **not** implement
rebar-code's `ByteIndexV2` (table_bits=20, k in {8,16,32}, 16 candidates,
16-byte pre-context) nor `Rebar7`'s Python gate mixing, and nothing in
rebar-code calls it. So there is no matching Rust path to switch to today; the
speed-bound work would be a Rust port of the Rebar7 forward + ByteIndexV2
retrieval, not a harness rewrite. The harness itself stays Python.

## What would need to change

| Blocker | Component |
|---|---|
| `bytes()` crash on special symbols | `rebar-code/codegen/slot_editor.py::gen_span` (mask ids >= 256 or map to stop) |
| Copy gate ~0.05 on code prompts | gate checkpoint / `model/core.py::load_gate` calibration, or `shapegen` slot `gforce` policy |
| Conditioning too short | `codegen/shapegen.py::condition` and the model's context training |
| Cannot compose logic | base `Rebar7` is copy+substitute only; needs a code-trained generator |
| Per-call model load | `codegen/codeinspect.py::generate` / `_model_session` (cache the session) |
| No Rust path | port `rebarloop_fast` forward + `obindex` V2 retrieval into `decoder-rs` style Rust |

## Caveats

12 tasks, one greedy fill per slot, at most 3 shapes per file, CPU only. The
FastAPI checkout and venv are host artifacts and are not committed. The raw
PointerCopyGenHead arm uses the 5th-head checkpoint from the main checkout; it
is a contrast arm only.

## codegen_eval FastAPI corpus (the required baseline command)

`tool_system/codegen_eval.py --corpus fastapi --engine identity --engine
template` (logged in `results/codegen_eval_fastapi.log`) finds only 2 pairable
public `docs_src` tasks under its stricter pairing rule:

| engine | n | pass | compile | checks |
|---|---:|---:|---:|---:|
| template (`skeleton.generate`) | 2 | 2/2 | 2/2 | 4/4 |
| identity control | 2 | 0/2 | 0/0 | 0/0 |

On the tasks its pairing admits, the copy path works and the control fails.
The broader 12-task run above shows how narrow that admission is: with the
oracle being FastAPI's own tests, copy adaptation passes 1/12 - the same as
copying the template unchanged.
