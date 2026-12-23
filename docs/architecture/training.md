# Training

Training is the slow half of the Songe loop: journaled encounters and
registry-derived pairs become verified rows, verified rows fine-tune the
150M stack, and every exported arm is scored by the same gates that guard
serving. Nothing trains on raw user text by default; the only user text that
can become training rows is opt-in capture the gates accepted.

The stack has four separable pieces, each with its own trainer and exporter:

| piece | trainer | exporter |
|---|---|---|
| ModernBERT 4-head discriminative core | `training/train_modernbert_4head.py`, `training/train_discriminative_core.py` | `training/export_modernbert_cq.py`, `training/export_cq_core.py` |
| pointer-copy 5th head | `training/train_pointer_copy_head.py` | `training/export_pointer_copy_cq.py` |
| FunctionPlanner | `training/train_function_planner.py`, `training/train_mt_planner.py` | served from its own head weights |
| value-completion gate | `training/train_value_completion.py` | `organ/value_completion_weights.json` |
| vision encoder | `training/qat_vision_cq.py` | `training/export_vision_cq.py` |

`training/run_discriminative_pipeline.py` runs the discriminative core's
training, hard-negative calibration and `RBCQ1` export end to end.

## Data

Rows are schema-grounded function-calling examples built from the registry
and from open datasets (`training/function_planner_data.py`,
`training/mt_planner_data.py`, `training/build_planner_augment.py`,
`training/composition_data.py`). `training/fetch_open_datasets.py` downloads
the open corpora; `training/text_norm.py` is the shared normalizer.
`training/holdout_audit.py` checks that no evaluation row leaked into a train
split.

## Records and gates

Every run appends to a ledger (`training/ledger.py`, `training/run_record.py`)
with its configuration and measured scores. `training/eval_guard.py` and
`training/gate_stats.py` turn those records into a pass/fail decision, so a
checkpoint is promoted on evidence rather than on the fact that a run
finished. The self-improvement loop (`training/loop_*.py`, described in
`training/loop_README.md`) proposes, mines, verifies and promotes work in
separate journaled steps.

## Serving formats

Serving never loads PyTorch. The exporters write the `RBCQ1` (ModernBERT and
vision) and `RBCQPCG1` (pointer-copy) formats that `decoder-rs` reads; the
Python organ loads the same files through `ctypes`. A model that cannot be
exported to one of those formats is not a serving arm.

## Running the suites

`python3 run_suites.py -k training` discovers the `*_test.py` gates in this
directory. They are hermetic where they can be: a suite that needs a
checkpoint or a GPU says so and skips rather than failing.
