<!-- description: Training the input head: request understanding, the call head and the older turn classifiers. -->

# Input head

The input head reads a message and names the tool, the action and the words that give
each value. Its encoder is `intfloat/e5-small-v2`.

## Request understanding (`understand/input.pt`)

Data: requests sampled from the tool registry, phrased by a local model (labels come from
code), plus [MASSIVE](datasets.md) English messages. The tools `books` and `subscriptions`
are never trained on, to measure new tools.

```bash
python -m training.understand.data     # needs a local OpenAI-style server on port 8810
python -m training.understand.train
```

Status: script defaults.

## Records and operations head (`understand/ops_loop3.pt`)

One head, three weight-shared passes (LoRA rank 16). The recorded run used 8,548 record
rows and 6,760 operation rows.

```bash
python training/understand/operations_data.py 2400     # local server on 8810
python -m training.understand.train_ops --loops 3 --rank 16 --steps 4000 --seed 2 --out models/understand/ops_loop3.pt
```

Status: data counts recorded; steps and seed are script defaults.

## Call head (branch `train/call-head`)

One score per offered tool and a span per value. Trained on
[xLAM](datasets.md), with rows that share a question or function name with BFCL removed
(3,198 of 60,000), leaving 49,022 training and 7,780 test rows. Whole tools are held out.

```bash
python -m training.understand.call_data --out DIR
python -m training.understand.gaps_data --out DIR --hours 3.5        # local server on 8810
python -m training.understand.train_call --data DIR --rows 40000 --steps 12000 --out SCRATCH_DIR  # no --out: replaces the served model
```

It saves every 1,000 steps and resumes from that file.

## Turn classifiers

| Head | Script | Data | Settings (script defaults) |
|---|---|---|---|
| Conversation type | `build_conversation_head_data.py`, `train_conversation_head.py` | MASSIVE, MRDA | 4 epochs, hidden 64, dim 4096 |
| Actionability | `build_actionability_dataset.py`, `train_actionability_head.py`, `train_actionability_pair_encoder.py` | Glaive, Hermes, conversation rows | head: 8 epochs, lr 3e-3, seed 7; pair encoder (MiniLM): 3 epochs, lr 2e-5 |
| Clause scope | `train_clause_scope_head.py` | templates, method names | 5 epochs, seed 7 |
| Reference source | `train_reference_source_head.py` | generated, 24,000 rows | 5 epochs, seed 7 |

Actionability, clause scope and reference source read tool descriptions, now from
ToolACE (`python -m training.open_tool_docs`). The current checkpoints predate this: see
[known gaps](index.md#known-reproducibility-gaps).
