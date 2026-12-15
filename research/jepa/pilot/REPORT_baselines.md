# Pilot phase 1 - baseline comparison on the shared split

Split: `research/jepa/data/val.jsonl` - 700 rows (600 positives, 100 negatives), train `research/jepa/data/train.jsonl` (3064 rows). Label tools: books, expenses, facts, meds, meetings, shopping; registry has 27 tools.

Command:

```
OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/baselines.py
```

## Main table

| router | target | top-1 pos | recall@3 pos | abstain pos | false-route neg | abs. precision | abs. recall | median ms/query |
|---|---|---|---|---|---|---|---|---|
| keyword | tool | 52.2% (313/600) | n/a | 34.7% | 24.0% | 26.8% | 76.0% | 0.447 |
| dense_route | tool | 8.7% (52/600) | 19.8% | 86.2% | 24.0% | 12.8% | 76.0% | 0.324 |
| ngram_logistic | tool | 87.3% (524/600) | 96.4% | 9.3% | 51.0% | 46.7% | 49.0% | 0.083 |
| ngram_logistic | tool:action | 64.3% (386/600) | 78.0% | 10.5% | 59.0% | 39.4% | 41.0% | 0.083 |
| keyword_then_dense | tool | 52.3% (314/600) | n/a | 33.2% | 25.0% | 27.4% | 75.0% | 0.560 |

Keyword ambiguous count: 0. Keyword router predicts no action; only tool-level rows are reported for it.
Dense recall over raw cosine ranking: {'recall@1': 0.1333, 'recall@3': 0.1983, 'recall@5': 0.315}.

## Reconciliation and failure notes

- Probe (agent 4) reported hashed n-gram logistic 0.8186 tool / 0.610 tool:action over all 700 rows (negatives included); positives-only figures here are 0.8733 / 0.6433. They reconcile: 524 positives + 49 negatives correct (tool) = 573/700 = 0.8186; 386 + 41 = 427/700 = 0.61 (tool:action).
- The keyword router misroutes 69/100 `meetings` positives to `books`: the held-out meetings templates phrase the request as "book time with X" and the books keyword `book` fires. That is a phrasing/keyword collision in the split, not an ambiguous router result (ambiguous count 0).
- The n-gram tool head abstains on all 40 `facts` positives (predicts `none`); it also false-routes 51/100 negatives, so its high positive top-1 comes with poor calibration on the none class (abstention precision 0.47, recall 0.49).
- Data classes: the shared split carries 14 tool:action classes (`none:none` plus 13 actions across 6 tools), not the 21 quoted in the pilot brief; train and val have the identical 14 and all are present in train. The tool level has 7 classes (6 tools + none).
- No setup failure occurred: all 700 rows scored, every val label is present in train.

## Per-tool breakdown (positives, tool level)

| router | tool | n | correct | accuracy | abstain | wrong |
|---|---|---|---|---|---|---|
| keyword | books | 40 | 17 | 42.5% | 23 | 0 |
| keyword | expenses | 100 | 76 | 76.0% | 24 | 0 |
| keyword | facts | 40 | 7 | 17.5% | 23 | 10 |
| keyword | meds | 70 | 66 | 94.3% | 4 | 0 |
| keyword | meetings | 100 | 10 | 10.0% | 21 | 69 |
| keyword | shopping | 250 | 137 | 54.8% | 113 | 0 |
| dense_route | books | 40 | 0 | 0.0% | 40 | 0 |
| dense_route | expenses | 100 | 0 | 0.0% | 100 | 0 |
| dense_route | facts | 40 | 0 | 0.0% | 40 | 0 |
| dense_route | meds | 70 | 42 | 60.0% | 28 | 0 |
| dense_route | meetings | 100 | 10 | 10.0% | 72 | 18 |
| dense_route | shopping | 250 | 0 | 0.0% | 237 | 13 |
| keyword_then_dense | books | 40 | 17 | 42.5% | 23 | 0 |
| keyword_then_dense | expenses | 100 | 76 | 76.0% | 24 | 0 |
| keyword_then_dense | facts | 40 | 7 | 17.5% | 23 | 10 |
| keyword_then_dense | meds | 70 | 67 | 95.7% | 3 | 0 |
| keyword_then_dense | meetings | 100 | 10 | 10.0% | 21 | 69 |
| keyword_then_dense | shopping | 250 | 137 | 54.8% | 105 | 8 |
| ngram_logistic_tool | books | 40 | 29 | 72.5% | 11 | 0 |
| ngram_logistic_tool | expenses | 100 | 97 | 97.0% | 3 | 0 |
| ngram_logistic_tool | facts | 40 | 0 | 0.0% | 40 | 0 |
| ngram_logistic_tool | meds | 70 | 69 | 98.6% | 1 | 0 |
| ngram_logistic_tool | meetings | 100 | 99 | 99.0% | 1 | 0 |
| ngram_logistic_tool | shopping | 250 | 230 | 92.0% | 0 | 20 |

## Confusion of the worst tool per router

- **keyword** worst tool `meetings` (n=100): {'meetings': 10, 'books': 69, 'abstain': 21}
- **dense_route** worst tool `books` (n=40): {'abstain': 40}
- **keyword_then_dense** worst tool `meetings` (n=100): {'meetings': 10, 'books': 69, 'abstain': 21}
- **ngram_logistic_tool** worst tool `facts` (n=40): {'abstain': 40}

## Setup notes

- Keyword router: `tool_system/rebartools ToolCtl.route` on a temp data dir, `REBAR_TOTEM=0 REBAR_DECODER=0`; returns None, tool name, or `{'ambiguous_tools': [...]}`.
- Dense router: `organ/dense_route.build_index` over the full 27-tool registry, `route()` defaults tau1=0.22, tau2=0.045; `recall@k` uses the raw cosine ranking over the registry.
- Learned head: features are `probe.py`'s `ngram_feat` (4096-d hashed byte 3/4-grams from `organ.dense_route.embed_text`, L2-normalised), standardized with train mean/std, linear softmax trained 800 full-batch Adam steps, lr 0.05, wd 1e-3, seed 0; abstention = argmax `none` (`none:none` for joint head).
- No setup failure occurred: all 700 rows scored, all val tool and tool:action labels appeared in train.

