# FastAPI code generation through rebar-code

Which component in REBAR actually generates code, and does it work on
realistic FastAPI tasks when FastAPI itself is installed and its own tutorial
tests are the oracle?

This directory complements `bench/codegen_gen_head/` (the raw generative-head
probe). Here the subject is the code-generation path, not the realization head.

## What the path is

- `tool_system/skeleton.py` + `tool_system/rebar_code.py` in this checkout are
  the **compatibility copy**: deterministic template stamping with identifier
  renames, spec-aware post-passes, and CEGIS scaffolding. No model.
- The **rebar-code MCP server** (sibling checkout) is the primary executor.
  Its `code_generate` tool discovers shapes in a Python tree, derives slots
  from each shape's own statements, and fills them with the REBAR byte model
  plus copy gate when torch, a checkpoint and the retrieval index are present.
- `PointerCopyGenHead` (the 5th head) is **not** wired into code generation.
  It realizes grounded natural-language spans. It is measured here only as a
  contrast arm.

## Arms

| arm | what runs |
|---|---|
| `copy` | `skeleton.generate`: stamp a sibling `docs_src` template with a rename map derived from the two files' top-level names |
| `identity` | control: the template copied unchanged |
| `hybrid` | rebar-code `shapegen` fill with the checkpoint's copy gate (`gforce = slot.gforce`) |
| `genhead` | same fill with `gforce=0.0`: byte model alone, copy gate off |
| `copyfill` | same fill with `gforce=1.0`: retrieval copy only |
| `mcp` | the hybrid through the real `code_generate` MCP tool (`use_model=true`) |
| `raw` | PointerCopyGenHead v2 given the FastAPI file as context (contrast only) |
| `hotpath` | per-step time split of one fill: model forward / retrieval / gate / argmax |

## Grading

Every generated module is written into a disposable copy of the FastAPI
checkout's `docs_src` and graded by FastAPI's own pytest for that tutorial,
which imports the module in a FastAPI venv and exercises its endpoints with
`TestClient`. A missing test or missing dependency is `na`, never a pass.

The copy arm's template and rename map are derived at run time from the corpus;
no expected implementation is stored in the prompt or the task file.

## Setup and run

```bash
# a FastAPI checkout (docs_src + tests)
export REBAR_FASTAPI=/path/to/fastapi

# a venv with fastapi, httpx, pytest, inline_snapshot
python3 -m venv /tmp/fa_codegen_venv
/tmp/fa_codegen_venv/bin/pip install fastapi httpx pytest inline_snapshot
export FASTAPI_PYTHON=/tmp/fa_codegen_venv/bin/python

# copy-only arms (no torch needed)
python3 bench/fastapi_codegen/run.py --arms copy,identity

# model arms (torch; the sibling rebar-code checkout and /data/ornith-byte)
python3 bench/fastapi_codegen/run.py --arms hybrid,genhead,copyfill,mcp,raw,hotpath
```

Optional: `REBAR_CODE_HOME` (rebar-code checkout), `REBAR_MODEL_DIR`
(checkpoints + retrieval index, default `/data/ornith-byte`), and the
`REBAR_GEN_HEAD_*` / `REBAR_DECODER_SO` variables for the raw-head arm.

## Limits

- 12 tutorial modules, one greedy fill per slot, at most 3 shapes per file.
- The byte model has a ~128-192 byte effective conditioning reach; FastAPI
  files exceed it.
- The copy arm can only adapt when a sibling's top-level names are pairable;
  otherwise it is a plain copy and is recorded as such (`renames: {}`).
- CPU only. The FastAPI checkout and venv are host artifacts, not committed.
