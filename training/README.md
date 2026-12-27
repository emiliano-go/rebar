# training

Scripts that produce the arms of the 150M stack. None of them run as part of
serving.

| Script | What it does |
|---|---|
| `train_modernbert_4head.py`, `train_discriminative_core.py` | Trains the frozen-base 4-head discriminative core (relevance, span, verification, abstention) |
| `train_pointer_copy_head.py` | Trains the pointer-copy 5th head on grounded realization data |
| `train_pointer_copy_longform.py` | Trains the style-conditioned long-form pointer-copy head (v2 warm-start or ~25M variant) on 2–4 sentence grounded answers with a source line |
| `train_function_planner.py`, `train_mt_planner.py` | Trains the single-turn and multi-turn FunctionPlanner heads |
| `train_value_completion.py` | Trains the value-completion gate |
| `train_schema_call_decoder.py`, `train_schema_call_decoder_cq.py` | Schema-conditioned call decoding, then its CQ adaptation |
| `qat_vision_cq.py` | CQ2/CQ3 quantization-aware training for the vision encoder |
| `export_modernbert_cq.py`, `export_cq_core.py`, `export_pointer_copy_cq.py`, `export_vision_cq.py` | Write the `RBCQ1` / `RBCQPCG1` files that `decoder-rs` serves |
| `run_discriminative_pipeline.py` | Training, hard-negative calibration and export in one CLI |
| `function_planner_data.py`, `mt_planner_data.py`, `build_planner_augment.py`, `composition_data.py` | Planner and composition data builders |
| `ledger.py`, `run_record.py`, `holdout_audit.py`, `eval_guard.py`, `gate_stats.py` | Run records and the gates a checkpoint must pass |
| `loop_*.py` | The self-improvement loop (`loop_README.md`) |

`*_test.py` files are the suites `run_suites.py` discovers through the
`training` suite directory. Every script prints its own `--help`; this table
is the map, not the manual.
