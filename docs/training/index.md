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

- Benchmark episodes and answers (BFCL, GAIA, LongMemEval) are never training data.
- Tool descriptions for training come from [ToolACE](datasets.md), built with
  `python -m training.open_tool_docs`. Older checkpoints differ: see
  [known gaps](#known-reproducibility-gaps).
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
- **Older checkpoints read BFCL tool descriptions.** The method choice, clause scope,
  reference source and actionability heads were trained from the tool schemas in
  `bfcl_eval/data/multi_turn_func_doc` (no questions or gold calls). The scripts now use
  open tool descriptions and refuse benchmark folders. Until those four heads are
  replaced by retrained ones, scores that involve them are not clean. Several `mt_*`
  scripts still default to the BFCL data folder; what they take from it is not verified.
- **Unmerged code.** The call head scripts live on the branch `train/call-head`.
