# Schema-conditioned actionability head

`organ/actionability_head.py` is a top-level decision head that decides,
for one request unit and the **currently offered** method schemas:

- `action`: `call`, `no_call`, or `clarify`
- `capability`: `satisfiable`, `missing_method`, or `missing_param`

It is the generalized replacement for lexical missing-capability gates
(`_VERB_FAMILY`, `_file_requested_methods`) in MT turn planning. The head
does not pick a fixed method label; offered schemas are part of its input,
so unseen tool names are handled through their descriptions and parameters.

## Data (open only)

Builder: `training/build_actionability_dataset.py`

Sources:
- open function-calling rows (`Glaive`/`Hermes` exports under
  `/data/agent-work/tmp/`)
- open conversation rows already built for the conversation head, restricted
  to social / preference / statement turns as `no_call`
- public tool schema documents only, for synthetic call, missing-parameter,
  and missing-method rows (`multi_turn_func_doc`, no episode text or gold
  calls); missing-method rows offer same-API sibling tools as hard negatives

The builder never reads BFCL episode files or BFCL gold answers. Capability
labels come from counterfactual schema removal:
- full offered schema -> `call/satisfiable`
- required method removed -> `clarify/missing_method`
- required parameter value omitted -> `clarify/missing_param`
- social/preference/statement open conversation -> `no_call/satisfiable`

Splits hold out whole method-name families (`meta["eval_families"]`) and
exclude held-out method names from training candidate schemas.

## Model

- hashed text encoder over current unit + serialized offered schemas
- numeric aggregate features from `method_choice_head.features` over every
  offered method (max, mean, top-2, min)
- fine-tuned MiniLM cross-encoder relevance scores
  (`training/train_actionability_pair_encoder.py`) for request <-> schema
- two output heads: action (3 classes) and capability (3 classes)

Training always requires CUDA and reports `device: cuda`:
- `training/train_actionability_pair_encoder.py`
- `training/train_actionability_head.py`

## Planner integration

`tool_system/bfcl_mt_agent.py` calls the head once per request unit before
planning:
- `no_call` above the no-call threshold skips the unit
- `missing_method` above the capability threshold queues one structured commitment and emits zero calls (action may be call or clarify)
- `clarify + missing_param` lets the schema preflight identify the missing slots
- the old `_file_requested_methods` / holdout gate is no longer in `_plan`

Thresholds are env-tunable during the open gate:
`REBAR_ACTIONABILITY_NO_CALL_THRESHOLD`, `REBAR_ACTIONABILITY_MISSING_THRESHOLD`.

## Current acceptance status

- Best clean-loop integration measured **97/800** vs the 100/800 baseline:
  base 34, miss_func 18, miss_param 19, long 26. The only regressions are 4
  withheld-method turns where the head says satisfiable.
- Earlier held-out open gate passed on the pre-pair-retrain checkpoint at
  threshold 0.90 (missing-method recall 0.414, precision 0.814, false-block
  0.037), but the current retrained checkpoint does not pass that gate.
- Training/runtime schema description mismatch was fixed in
  `training/build_actionability_dataset.py`; same-API sibling and full
  catalogue experiments are still in progress.
- Registry entry remains opt-in (`default: off`).
