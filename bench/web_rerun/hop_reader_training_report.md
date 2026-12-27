# Hop reader fine-tune (open data, CPU) — rejected

## Data
- `bench/build_hop_reader_data.py` -> `data/open_plan/hop_reader_train.jsonl`
  (40,000 rows: 26,000 positive / 14,000 negative; 37,485 MuSiQue, 2,515 HotpotQA)
  and `hop_reader_val.jsonl` (2,000: 1,300 positive / 700 negative).
- MuSiQue decomposition subquestions + supporting paragraph spans; HotpotQA bridge
  final questions over supporting paragraphs; one distractor paragraph negative.
- Leakage filter vs dev/guard 0-40 (content-word Jaccard > 0.6): 0 pairs dropped.
- CPU training used 8,000 train rows, 2 epochs, batch 32, lr 3e-5, max_len 256,
  dynamic padding + length buckets, best checkpoint saved.

## Reader val (500-row held-out open set)
- Base `deepset/minilm-uncased-squad2`: EM 49.23, none_acc 88.14.
- `models/web_reader_hop_v1` epoch 1: EM 73.07, none_acc 93.79; epoch 2:
  EM 77.40, none_acc 94.35. The labeled val improved strongly.

## Offline 18-row eval (eval-only; oracle anchors, parser asks/queries)
- Base: hops strict/loose 21/23 of 58; intermediate 15/18 of 41; final 6/5 of 18;
  rows all-hops strict/loose 0/1 of 18.
- New: hops 23/24; intermediate 16/18; final 7/6; rows all-hops 0/1. New barely
  moves hop extraction and remains far from the deterministic retrieval ceiling
  (8/18 all-hops in oracle page probe).

## BFCL dev gate 20-40 (no guard, no holdout)
- Baseline: primary 30% (6/20), official 30%.
- New reader + `REBAR_WEB_HOP_SPEC=1`: primary 25% (5/20), official 30%.
- New reader only (`REBAR_WEB_HOP_SPEC=0`): primary 20% (4/20), official 25%.
- Decision: rejected/killed. Val improvement did not transfer; default remains
  `deepseek/minilm-uncased-squad2` (no env override), `REBAR_WEB_HOP_SPEC` default 0.
- No guard run for the rejected candidate; holdout never read/run.

Artifacts:
- `models/web_reader_hop_v1`
- `bench/web_rerun/reader_hop_metrics.json`, `reader_hop_train.log`
- `bench/web_rerun/hop_reader_eval_new.json`, `hop_reader_eval_base.json`
- `bench/web_rerun/oracle_topic_direct_dev_hop_spec_newreader.json`
- `bench/web_rerun/oracle_topic_direct_dev_newreader_only.json`
