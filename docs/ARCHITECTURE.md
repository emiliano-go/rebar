# REBAR architecture

Rebar is a model: one system that takes text in and returns an answer. Inside it
three parts share the work. The **network** is the byte-level transformer, the
only part with weights. The **rules layer** is the deterministic doorman that
routes, validates and stores. The **tools** are the record handlers the rules
route to.

The name is a backronym: Rules-first, Echo-gated, Byte-masked, Abstain-triggered
Repair. The doctrine: rules decide everything they can; the network only repairs
refusals; every byte it emits is grammar-masked during decode; every value it
proposes must echo the user's own words; and every proposal replays through the
same doorman before it counts. The network has no trusted path. (Prose
shorthand: RAR, Repair-Augmented Rules, the RAG inversion.)

**Layers** (10/12/26): `model/` is the base architecture only.
`organ/` is the serving organ between architecture and tools -
decoder, grammar FSMs, KV stepper, span selection, dense routing,
the document consumer - and imports no tool implementations.
`system/` is the tool-agnostic engine core (registry contract,
routing, handle pipeline, fallback/repair, storage, policy, MCP
surface; contract in `system/protocol.py`). `tools/` holds the
capability implementations (docs, plans, databases, research, CRUD,
learning, routines, jobs) composed onto the core by the composition
root `tool_system/rebartools/tool_ctl.py`. `tool_system/` is the
shipped deployment: HTTP API, benches, suites, and compatibility
shims at every pre-split module path. Retargeting the engine at a
new tool set means replacing `tools/` (and its registry), not the layers below it.

## 1. The network (`model/v6.py`)

Byte-level transformer, 3,079,826 parameters (3,096,340 with the optional
index columns).

- **Vocab 260**: byte identity (0-255), EOT=256, BOS=257, EOS=258,
  PAD=259. No tokenizer, text is bytes; UTF-8 works by construction.
- **Shape**: d=128, 8 layers, tiles of 64 bytes, `block64` anchors every
  4th layer, attention window 128, RoPE positions, MoE experts with
  trained gates (`ck["gates"]`), zero-point normalization (`zp=True`).
- **`PersistentIndex`**: a session-time anchor store. Doctrine: train
  and infer with `use_index=False`, skill lives in weights, not in a
  session index. The index exists for analysis, not for production
  answering.
- **Loader pattern**:
  `Rebar6(d=128, layers=8, levels=4, gdn2=True, use_index=True, exact_every=4, moe=True, zp=True)`
  then `load_state_dict(ck["model"], strict=False)` and open the gates
  from `ck["gates"]`.

Why the window is measured in bytes rather than in millions, why the corpus is
not in it, and why the work is done on the processor while a graphics card sits
idle, are all measurements rather than preferences: [why.md](why.md) gives the
number behind each.

Training: cross-entropy on `logits[:, :-1]` vs `ids[:, 1:]` over
EOT-delimited packed streams (seq 1024). The base checkpoint is
`/data/ornith-byte/rebar8_v6_clean.pt`.

## 2. The rules layer (`system/` core + `tools/` capabilities, composed at `tool_system/rebartools/tool_ctl.py`)

A deterministic controller. `ToolCtl(user, data)` where `data` is the
users ROOT, the engine appends `/users/<user>`. One instance never
touches another user's directory.

**Registry contract** (`tools_registry.json`): each tool declares its
name, archive filename, actions, fields (with types and anchored
`value@slot` patterns), nouns, and confirm-gate policy. The shipped
registry has 27 tools plus a smalltalk section. New tools are
registered through the model's `register_tool` API (see `TOOL_API.md`);
registrations are validated and never silently trusted.

**Routing** is keyword scoring over the spec set: plain keywords score
`1.0 * len(k)`, distinctive `1.5 * len(k)`, strong keywords
`2.0 * len(k)`, hits are boolean per keyword. Length weighting makes a
full snake-case name handle (e.g. `geometry_calculate_area_circle`)
dominate short token collisions. Ties abstain (`tool_ambiguous`).

**Actions**: create / edit / delete / query per tool, gated:
- every create needs a name candidate in noun position (novel-noun
  rule) or a registry/learned noun; novel items propose behind a
  pending-confirm
- every mutation requires a bare confirm (`yes`), never "wait"
- every mutation journals before/after state to
  `tool_data/journal_<tool>`
- deletes resolve records and refuse true ambiguity

**Nouns**: registry nouns ship with the spec; learned nouns appear
when a user confirms a novel create (`learn.json`). Unicode-safe: the
novel scan, create capture, and who/person patterns accept UTF-8
(`José`, `Beyoncé` store byte-exact).

**Facts tool**: personal ground truth. Teach with
`remember that my <topic> is <value>`. Possessive questions are
answered from facts first, never from the docs archive. Mirrors to
Totem when `REBAR_TOTEM=1`, into its own store at
`~/.rebar/memory/.totem/totem.db` (see `REBAR_TOTEM_PROJECT`), never into
the coding agent's engineering memory.

**Docs model**: answers only with proof-of-definition, a stem-lexicon
gate, citations, and conflict-of-definition abstention. Possessive
(`my`/`our`) questions are model territory, the archive never
answers them (a typo'd personal query must not become a document
citation).

## 3. The intent decoder (`organ/decoder.py` + `organ/grammar.py`)

The byte model as a repair loop, never as an authority:

1. The doorman handles the text; on **abstain** with reason in
   `("no_tool", "no_action", "no_subject", "no_value",
   "action_not_allowed", "ambiguous", "unsupported_field")` the
   fallback fires (`REBAR_DECODER=1`).
2. The model decodes a canonical rephrasing, **constrained by an FSM**
   (`organ/grammar.py`): battery templates for personal tools, a bench
   grammar for cross-tool canonicals (`verb handle anchor value, ...`
   pairs). Strict UTF-8 continuation tracking; broken sequences are
   unrepresentable. The decode carries a confidence score (mean token
   probability); proposals below the floor (default 0.98) are treated
   as no proposal. Serving may also render candidate tool specs into
   the prompt (schema-conditioned v2, env-gated).
3. The proposal passes the **copy gate**: numeric tokens must be
   exact; alpha tokens within edit distance 1 (len<6) / 2 (len>=6);
   registry grammar tokens are exempt.
4. The proposal **replays through the full pipeline**, secret scan,
   validators, confirm gates. A blocked or failed proposal keeps the
   original refusal. Failures degrade to the doorman's answer.

**Arms** (checkpoints in `/data/ornith-byte/`):
- `rebar8_intent_v3d.pt`, battery arm (personal tools): 154/162 @ 18/18.
- `rebar8_intent_x.pt`, cross-tool arm (BFCL/SNIPS canonicals):
  BFCL action 23.1%, SNIPS action 28.7%.
- `rebar8_intent_v4z.pt`, 201-family cross-tool dataset, undertrained
  at 3,000 steps (val exact 0.300).
- `rebar8_intent_v3e.pt`, accented-value coverage (facts, items,
  names) + expense-query canonicals; first bake used the 800-step
  default (undertrained: decodes `none` on battery-shaped ASCII
  repairs), 4,000-step retrain in flight to match the v3d recipe.

**The slot extractor (args wall)** (`slot_extractor.py`, `REBAR_SLOT=1`):
a copy-only span tagger (same byte model class, no generation) that
marks value spans in the request text. `_slot_fill` in the composition root
fills only the fields the deterministic extractor missed, in two
passes: anchor-proximity first (a span binds to the nearest missing
field whose anchor word precedes it within 40 bytes, "base 10,
height 5"), order-based only as fallback (SNIPS-style text without
anchors). String spans never cross commas (bench pair separator);
numeric spans parse to int/float. Spans are copies, never generations
, the hallucination class cannot occur by construction. `REBAR_SLOT_CKPT`
defaults to `/data/ornith-byte/rebar8_slot_v1.pt`; a wrong path makes
the fill silently inert (measured trap: a gate run attributed a
regression to a filter change when in fact the tagger never loaded, 
`available()` checks file existence).

**Training** (`training/train_intent.py`, data from `training/intent_data.py` /
`extract_data.py`): every training pair is verified through the model
before emission; the doorman is the arbiter of what counts as a
canonical command. Cross-tool data derives specs (name-token claiming
with substring guard, anchored fields) mirroring the bench runners
exactly.

## 4. Surfaces

- `rebar_api.py`, OpenAI-compatible HTTP (chat completions, Bearer
  auth), production on 127.0.0.1:8791 via `launch_rebar.sh`
  (venv python: torch + sklearn live there).
- `rebar_mcp.py`, MCP server over the model.
- `system/rebar_access.py`, access control; `rebar_plan.py`, plan model;
  `rebar_pr.py`, PR review; `rebar_code.py`, code mode;
  `rebar_dev.py`, dev tooling; `rebar_hunt.py`, knowledge hunt.

**Environment**: `REBAR_API_PORT`, `REBAR_API_KEY`, `REBAR_DATA_ROOT`
(production pins `/data/rebar/tool_data`), `REBAR_REGISTRY_FILE`,
`REBAR_TOTEM`, `REBAR_TOTEM_PROJECT`, `REBAR_DECODER`,
`REBAR_INTENT_CKPT`, `REBAR_CONSTRAIN`, `REBAR_SLOT`,
`REBAR_SLOT_CKPT`.

**Testing discipline**: every suite runs in an isolated env, tmp
registry copy, tmp data root, `REBAR_TOTEM=0`, explicit tmp `data=`.
Suites: `tools10.py`, `tool_eval.py`, `holes_test.py`,
`injection_test.py`, `plan*_test.py`, `docs_test.py`,
`multiuser_test.py`, `registry_*_test.py`, `smalltalk_smoke.py`,
`hardening_test.py`, and the batteries
(`paraphrase_battery.py`, `args_battery.py`, `pair_battery.py`).

## 5. Benchmarks

- `bfcl_run.py`, BFCL v3 simple (399) + irrelevance (239), durable
  data in `/data/bfcl_v3`. Ladder: route -> action -> args, doorman
  first, decoder proposals through gates.
- `snips_run.py`, SNIPS NLU 2017 custom-intent engines (700
  utterances, 7 intents), same ladder.
- `longmemeval_run.py`, LongMemEval over the facts/model memory.
- The args wall (trained slot extractor) is the open front: SNIPS
  args 60/700 = 8.6% with the tagger (was 1.1%); BFCL args 31/399 =
  7.8% on the pre-trim run. Anchor-proximity runs in flight.
- Dense router (`dense_route.py`): closed-form hashed n-gram
  retrieval, calibrated but NOT integrated, 2% wrong on SNIPS's 7
  intents but 38-43% wrong on BFCL's 369 near-duplicate tools at
  every threshold. ToolRet's finding live: untrained retrievers are
  not tool-savvy; the trained contrastive embedder (self-verified
  pairs as training data) is the justified path.
