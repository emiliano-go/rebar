<!-- description: Training the multi-turn planners, routers and controllers. -->

# Multi-turn

The engine does not load any of these today. They are kept for reference.

| Model | Script | Data | Settings (script defaults) |
|---|---|---|---|
| Tool pipeline | `train_mt_pipeline.py` | generated tool sets | 1 supervised epoch, 30 reward steps, seed 17 |
| Planner head | `train_mt_planner.py` | Savant multi-turn rows (quarantined; BFCL-derived) | 6 epochs, batch 8, lr 1e-3, seed 42 |
| State planner | `train_mt_state_planner.py` | open state rows | 3 epochs, batch 4, lr 8e-4, seed 42 |
| Controller | `train_mt_controller.py` | audited open rows | 1 epoch, batch 4, lr 3e-4 |
| Tool reranker | `train_tool_reranker.py` | generated and open rows | 1 epoch, batch 16, lr 2e-4, seed 17 |
| Turn and mode routers | `train_turn_router.py`, `train_mode_router.py` | generated and open rows | 1 epoch, batch 32, lr 2e-4 |

Data builders: `build_mt_controller_balanced.py`, `build_mt_pointer_dataset.py`,
`build_mt_splits.py` and the `mt_*_data.py` files.

The current multi-turn planner checkpoint is contaminated by BFCL-derived Savant
multi-turn rows. Retrain it on `training/rebuild_open_schema_rows.py` output. Training and
builder scripts no longer default to the BFCL eval directory; `--eval-data` /
`--exclude-bfcl-names-from` is explicit opt-in for name exclusion.
