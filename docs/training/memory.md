<!-- description: Training the assistant-intent classifier, the memory gate and the core judging models. -->

# Memory and judging

## Assistant intent (`assistant_intent/intent.pt`)

Recognises questions about the assistant itself (12 labels). `intfloat/e5-small-v2`,
fine-tuned with a linear head, on the phrases in `training/assistant/phrases.json` and
ToolACE messages. About six passes over the data, texts cut at 48 tokens.

```bash
python -m training.assistant.train
python scripts/export_assistant_intent_rust.py      # Rust serving form, branch feat/rust-serving
```

## Memory gate (`memory_gate/`)

Labels a message as fact statement, correction, chit-chat or other. Frozen
`intfloat/e5-small-v2` (snapshot `ffb93f3b...`), mean pooling, one hidden layer of 128,
25 epochs. Thresholds allow about 0.05% false positives.

Recorded development recall is low: 9% of fact statements and 56% of corrections
(precision 100% and 83%). The training code is being reworked and is not committed.

## Core models

| Model | Script | Data | Recorded result |
|---|---|---|---|
| ModernBERT, four heads (150M) | `fetch_open_datasets.py`, `train_modernbert_4head.py` | SQuAD 2.0, SNLI, generated tool rows | span EM 0.570, NLI 0.868, rerank 0.962 |
| Same, 2-bit aware | same script with `--cq-bits 2` | same | span EM 0.509, NLI 0.841, rerank 0.942 |
| Discriminative core (50M, 2-bit) | `build_distill_corpus.py`, `run_discriminative_pipeline.py` | generated corpus | abstain precision 1.0 (calibration set only) |

```bash
python -m training.fetch_open_datasets --train-per-task 20000 --val-per-task 1500 --seed 42
python -m training.train_modernbert_4head --epochs 2 --batch-size 12 --lr 3e-5 --seed 42
python -m training.build_distill_corpus
python -m training.run_discriminative_pipeline --preset base_50m --cq-bits 2 --epochs 3 --batch-size 16 --bf16
```

Two-bit weights cost about six points of span accuracy in the table above.
