<!-- description: How every REBAR model is trained, organ by organ, with data sources and what is needed to reproduce it. -->

# Training

How each model in REBAR is trained, grouped by head and organ.

| Page | Models |
|---|---|
| [Input head](input-head.md) | request understanding, call head, turn classifiers |
| [Loop and decision](decision.md) | next-step ranker, tool selectors |
| [Reasoner](reasoner.md) | fact extractor and question planner |
| [Memory and judging](memory.md) | assistant intent, memory gate, core models |
| [Output head](output-head.md) | copy head, composer, answer generator |
| [Visual head](visual-head.md) | vision encoder and heads |
| [Web](web.md) | rankers, readers, planners |
| [Multi-turn](multi-turn.md) | planners, routers, controllers |
| [Datasets and attribution](datasets.md) | every external source and base model |

See the [organ map](../architecture/organ-map.md) for which modules the engine loads.
A trained checkpoint is not necessarily used by the engine.

## Environment

| Part | Version used |
|---|---|
| Python | 3.12.16 |
| torch | 2.16.0 |
| transformers | 5.27.1 |
| tokenizers | 0.23.3 |
| numpy | 2.5.5 |
| safetensors | 0.8.0 |
| Rust | 1.100.0 |
| GPU | RTX 3070, 8 GB |

## Data policy

- Benchmark episodes and answers (BFCL, GAIA, LongMemEval) are never intended training
  data. `training/bfcl_eval_firewall.json` stores only BFCL function names and schema
  hashes so loaders can exclude them without opening a benchmark directory by default.
- Tool descriptions for training come from [ToolACE](datasets.md), built with
  `python -m training.open_tool_docs`. Savant rows are quarantined because they contain
  verbatim BFCL schemas; see [Savant data](datasets.md#savant-data).
- Generated data is produced locally and is not published yet.

## Status of each page

"Recorded" means the result comes from a report file or log next to the checkpoint.
"Script defaults" means the command is what the script does by default, but the run
that made the current checkpoint was not logged.

## Known reproducibility gaps

- **Hard-coded paths.** Many scripts read from `/data/agent-work/...` or `/data/gorilla/...`.
  On another machine, pass the path options or edit the constants.
- **Unrecorded runs.** Most checkpoints have no saved command, seed or data hash.
- **Unpublished data.** Generated files cannot be rebuilt bit for bit: the local model
  that phrases them is sampled.
- **BFCL-schema-derived Savant data is quarantined.** The method selector, function
  planner, value completion and multi-turn planner were trained or documented on Savant
  files whose `functions` entries match BFCL eval schemas verbatim (for example
  `savant_fc_10k/live_multiple.jsonl`: 500/500 rows). Training loaders now refuse
  Savant/benchmark paths and skip rows whose function schema matches the committed
  firewall manifest. Until those checkpoints are retrained on open ToolACE schema rows
  from `training/rebuild_open_schema_rows.py`, scores involving them are not clean.
- **Older checkpoints read BFCL tool descriptions.** The method choice, clause scope,
  reference source and actionability heads were trained from tool schemas in
  `bfcl_eval/data/multi_turn_func_doc` (no questions or gold calls). Their scripts now
  use open tool descriptions and refuse benchmark folders; the four checkpoints still
  need replacing.
- **BFCL defaults removed from training/builder scripts.** Multi-turn scripts now default
  `--eval-data` / `--exclude-bfcl-names-from` to `None`; the firewall uses the committed
  manifest unless an explicit live BFCL root is supplied for regeneration.
- **Unmerged code.** The call head scripts live on the branch `train/call-head`.
