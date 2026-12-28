<!-- description: Training the web rankers, readers and planners. -->

# Web

All use open data only. Status: script defaults. The engine does not load most of these.

| Model | Script | Base | Data | Settings |
|---|---|---|---|---|
| Span extractor | `train_web_extractor.py`, `rl_web_extractor.py` | `deepset/minilm-uncased-squad2` | MuSiQue | 2 epochs, batch 16, lr 3e-5, seed 47 |
| Looped extractor | `train_looped_web_extractor.py` | same | MuSiQue | 3 layers, 4 passes, 1 epoch |
| Paragraph reranker | `train_web_paragraph_reranker.py` | MiniLM cross-encoder | HotpotQA | 3 epochs, batch 32, lr 2e-5, seed 17 |
| Passage reranker | `train_web_passage_reranker.py` | MiniLM cross-encoder | HotpotQA | 3 epochs, batch 16, lr 2e-5 |
| Chunk ranker | `train_chunk_ranker.py` | MiniLM cross-encoder | built by `bench/build_chunk_ranker_data.py` | 2 epochs, batch 32, lr 2e-5 |
| Candidate selector | `train_web_selector.py` | small network | open teacher runs | 30 epochs, lr 0.05, seed 7 |
| Subquestion planner | `train_web_planner_t5.py` | `google-t5/t5-small` | open and generated | 4 epochs, batch 16, lr 3e-4 |
| Reader | `train_web_reader_t5.py` | `google-t5/t5-small` | HotpotQA | 3 epochs, batch 8, lr 3e-4 |
| Query rewriter | `rl_query_rewriter.py` | `google-t5/t5-small` | MuSiQue chains | 1 epoch, lr 1e-5, seed 47 |

Data files are built by the scripts in `bench/` named `build_*_data.py`. The query
rewriter's reward runs live web searches, so its runs cannot be repeated exactly.
