# Multi-turn controller (P0-P3)

The controller is a non-generative stack: typed belief ledger -> schema world
-> optional learned organelles -> contract verifier -> fallback -> execution
-> ledger update.  It is benchmark-agnostic and never emits free-form text.

## Components

- `organ/dialogue_state.py` + `organ/mt_state_contract.*`: versioned
  `DialogueState` with goal slots, per-slot provenance, revision invalidation,
  pending status/expiry, availability, bounded planner summary, clarify
  budget, revision counter, and `tool_history`.
- `organ/mt_schema_world.py`: normalizes offered tool docs into `ToolCard`s
  (required/typed/enum params, output fields, read-only/mutating, stable
  signature) and validates calls.
- `model/mt_controller_head.py`: composes the structured planner
  (schema/method/call selector + pointer argument binder) with user-act and
  uncertainty heads.
- `organ/mt_verifier.py`: contract-only pass/abstain/reject checks.  Missing
  required args abstain so the controller can route to a fallback; unknown
  tools/types/duplicate writes reject.  Optional strict grounding is opt-in.
- `organ/mt_controller.py`: chains state -> candidate -> verifier -> fallback
  -> execution; tracks clarify budget and logs interventions.

## Feature flags

- `REBAR_MT_CONTROLLER=1`: opt-in controller filter hook in the BFCL MT agent.
  It binds state references, repairs schema/type issues, rescues typed
  empty-turn content requests, and routes rejected/abstained candidates
  through the terminal legacy safety net.  Schema retrieval is opt-in with
  `REBAR_MT_CONTROLLER_FALLBACK=1`; strict drop mode is
  `REBAR_MT_CONTROLLER_STRICT=1`.
- `REBAR_MT_DECODER_PRIMARY=1`: promote the learned state-conditioned
  FunctionPlanner decoder to primary candidate producer; legacy planner
  remains the fallback when the decoder abstains or its calls fail replay.
  The balanced planner checkpoint is
  `models/mt_state_planner/mt_state_planner_balanced.pt` (auto-selected when
  present unless `REBAR_MT_STATE_PLANNER_CKPT` is set).
- `REBAR_MT_CONTROLLER_LOG=1`: print controller interventions.

## Data and evaluation

- Open audited rows: `/data/agent-work/open_mt/controller_train.jsonl`
  (10,247), `controller_valid.jsonl` (1,305); zero eval overlap.
- Long-conversation sample: `/data/agent-work/open_mt/longconv_sample.jsonl`
  (80 verified rows covering revisions, goal switches, stale references,
  missing slots/tools, tool errors).
- Split manifest: `/data/agent-work/open_mt/splits/manifest.json`.
- Controller checkpoint: `models/mt_controller/mt_controller.pt`.
- Balanced training rows: `/data/agent-work/open_mt/controller_train_balanced.jsonl`
  (15,247 rows: 9,727 call, 2,407 no_call, 1,563 need_slot, 1,550
  need_method; 0 eval overlap).
- Decoder-primary is an experiment, not the default: `REBAR_MT_DECODER_PRIMARY=1`
  with the schema-aware checkpoint regressed dev (20/100 or 31/100 vs
  31/100 legacy).  The 384-token checkpoint truncates tool schemas to 10-22
  tokens; use `REBAR_MT_STATE_MAX_LEN=768` with
  `mt_controller_balanced768_planner.pt` to preserve schemas.
- Pipeline/multi-tool NN: `model/pipeline_planner.py` emits an ordered tool
  sequence plus dependency DAG; trained on open synthetic + real open
  blueprints with supervised warm start + GRPO.  Inference is
  `organ/mt_pipeline.py`; enable with `REBAR_MT_PIPELINE=1`.  Deterministic
  lexical retrieval (`organ/mt_retrieval.py`) narrows the candidate schemas
  before the pipeline head.  Not default until transfer to BFCL-style
  requests is proven.

## Known limitation

The P3 dev gate is not met, but the flag now improves dev: 33/100 versus
31/100 legacy baseline, with empty turns 15 vs 18.  The gain comes from
generic state binding/empty-turn fallback, not tool-specific rules.  The
flag stays off until the learned controller and fallback reach the >=41/100
gate on held-out tasks.
