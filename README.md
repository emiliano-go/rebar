# REBAR

A byte-level language model (3,104,220 parameters) with a deterministic
personal-tool organ on top. The model never stores facts in its weights:
all user ground truth lives in the organ's JSON archives, and the model is
only ever a translator between messy human phrasing and canonical tool
commands.

The organ assembly is named **REBAR** — Rules-first, Echo-gated,
Byte-masked, Abstain-triggered Repair. REBAR is the tiny engine; REBAR is
the frame that makes it production-safe: the deterministic doorman decides
everything it can, the model is only ever a repair organ that fires on the
doorman's abstain, it can only emit grammar-legal bytes, it may only echo
the user's own words, and its proposal must survive the full doorman
replay before it counts. (Prose shorthand for the doctrine: RAR —
Repair-Augmented Rules, the RAG inversion.)

Two repos carry the REBAR research:

- **this repo** — the standard branch: the model, the tool organ, the
  intent decoder, benchmark harnesses, training arms, and the viability
  research lineage (521 probe scripts under `research/`).
- **`../rebar-code/`** — the codegen branch: codebase-conditioned
  generation, open-book retrieval, and the attention-reach experiments
  (`mem_tokens`).

## Layout

| Path | What it is |
|---|---|
| `v6.py` | The model: `Rebar6` + `PersistentIndex` (byte identity vocab 260, d=128, 8 layers, 64-byte tiles, block64 anchors, RoPE, MoE, trained gates) |
| `runv6.py` | Base trainer pattern (packed EOT-delimited streams) |
| `tool_system/tool_ctl.py` | The organ: registry contract, routing, create/edit/delete, confirm gates, novel + learned nouns, docs organ, facts, multi-user isolation (4,183 lines) |
| `tool_system/tools_registry.json` | The shipped tool registry (15 personal tools + smalltalk) |
| `tool_system/intent_decoder.py` | Byte-model fallback: proposes canonical rephrasings on doorman abstention |
| `tool_system/grammar.py` | FSM decoders (battery templates + bench grammar, strict UTF-8) constraining decoder output |
| `tool_system/paraphrase_battery.py` + `.json` | The frozen 162+18 battery (recall + precision) |
| `tool_system/{args,pair}_battery.py` | Slot-extraction and pair-join batteries |
| `tool_system/slot_extractor.py` + `train_slot.py`, `extract_slot_data.py` | The args-wall front: copy-only span tagger (REBAR_SLOT=1) + its trainer/data-gen (full SNIPS corpora, 13.5k rows) |
| `tool_system/dense_route.py` | Closed-form hashed n-gram tool router (calibrated; NOT integrated — 40% wrong on the 369-tool BFCL registry, see megaplan) |
| `tool_system/bfcl_run.py`, `snips_run.py`, `longmemeval_run.py` | External benchmark harnesses |
| `tool_system/rebar_api.py` | OpenAI-compatible HTTP server (production, port 8791) |
| `tool_system/rebar_mcp.py`, `rebar_access.py`, `rebar_plan.py`, `rebar_pr.py`, `rebar_code.py`, `rebar_dev.py`, `rebar_hunt.py` | Organ surfaces: MCP server, access control, planning, PR review, code mode, dev tooling, knowledge hunt |
| `train_intent.py`, `intent_data.py`, `extract_data.py`, `eval_intent.py` | Decoder-arm training: data generation (battery arm, cross-tool arm), fine-tuning, evaluation |
| `tool_system/*_test.py` | The regression suites (run from `tool_system/`) |
| `research/` | 521 one-off research probes + 44 run artifacts (the viability research lineage; cwd-relative — run from inside `research/`) |

## Where data lives (outside this repo)

- `/data/rebar/tool_data/` — production user state (the organ's archives).
  Pinned with `REBAR_DATA_ROOT` in `tool_system/launch_rebar.sh`.
- `/data/ornith-byte/` — checkpoints (`rebar8_v6_clean.pt` base, intent
  arms) and generated training data.
- `/data/bfcl_v3/` — durable BFCL v3 benchmark inputs.

## Running

```bash
# production API (port 8791, Totem mirror on, decoder fallback on)
bash tool_system/launch_rebar.sh

# regression suites (isolated envs; never touch real tool_data)
cd tool_system && python3 tools10.py && python3 tool_eval.py && python3 holes_test.py

# frozen battery (decoder arm under test)
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  python3 tool_system/paraphrase_battery.py     # venv python (needs torch)

# external benchmarks (decoder on)
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_x.pt \
  python3 tool_system/bfcl_run.py
```

The interpreter matters: the decoder fallback needs torch, so use
`/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python` wherever
`REBAR_DECODER=1` is set. A torch-less interpreter silently degrades to
doorman-only behavior.

## Measured status (07/12/26)

| Gate | Result |
|---|---|
| Frozen battery | 154/162 recall @ 18/18 precision (v3d decoder) |
| BFCL v3 action | 94/399 = 23.6% (bar 22.3%) — route 40.3%, args 31/399 = 7.8% with slot extractor (pre-trim run) |
| SNIPS action | 191/700 = 27.3% (bar 26.7%) — route 91.3%, args 60/700 = 8.6% with slot extractor |
| LongMemEval | 76.7% abstention-first correctness |
| tau2 (entity slice) | 168/200 (session probes; recorded in the research megaplan) |

Slot-extractor and anchor-proximity runs are in flight (07/12/26); the
megaplan (`research/investigate-if-this-model-is-viable/rebar/MEGAPLAN.md`)
is the primary record for the current round's numbers.

## Doctrine

- The deterministic doorman is the source of truth; the model only
  proposes, and every proposal replays through the full gate stack
  (secret scan, validators, confirm gates, copy gate).
- Abstention-first: no fabrication, proof-of-definition for docs
  answers, citations required.
- Facts live in the organ layer, never in weights (closed negative for
  closed-book QA).
- All mutations pass confirm gates; every mutation journals before/after
  state.
- See `AGENTS.md` for working conventions and `docs/ARCHITECTURE.md`
  for the detailed design.
