# Set-level tool selection (organ-settool)

**Question.** The deployed shortlist already finds the right tool 97-100% of
the time, yet `live_multiple` still spends 165 answers on
`wrong_func_name`: the loss is in choosing among the shortlist, not in
retrieving it. Can a *set-level* selector - the unit of decision being the
tool set a request needs - make a better joint choice than per-tool scores?

**Paper.** HYSET, *Tools Are Not Islands* (arXiv:2607.25718): tool retrieval
as query-conditioned hyperedge prediction over a tool co-invocation
hypergraph, cardinality-specific interactions, zero/few-shot transfer.
Implemented here as a std-only Rust organ with a Python consumer, not as a
neural re-implementation: the graph, the joint set score and the
cardinality-specific weights are the paper's shape; the scorer is a small
hashed linear model so it trains in-crate without a framework.

## What was built

- `organ-rs/src/toolset.rs` - co-invocation hypergraph (pairs/triples/full
  sets), query-conditioned joint scorer:
  `score(q,S) = sum unary + pair_w[k]*mean pair + triple_w[k]*mean triple
  + hyper_w[k]*<q,set_repr(S)> + card_bias[k] + supp_w*ln(1+support(S))`,
  in-crate training (pairwise margin + unary BCE over menu-sampled
  negatives), `RBSET1` persistence, beam-search set selection and
  set-aware tool ranking.
- `organ-rs/src/ffi_toolset.rs` - C ABI (`rb_toolset_*`), opaque handle,
  checked pointers, no panic across the boundary.
- `organ/toolset_select.py` - ctypes consumer + pure-Python fallback that
  reads the same saved model.
- `training/train_toolset.py` - trains on open MCP-Atlas only, hash split
  80/20, evaluates held-out and zero-shot.
- `training/eval_toolset_external.py` - BFCL menus as an external test
  (no training).
- `tool_system/bfcl_toolset.py` - opt-in lever in the BFCL path
  (`REBAR_TOOLSET_SELECT=1`): reorders the neural shortlist by joint set
  evidence and may add at most one strongly-supported tool.
- Model fixture: `tool_system/fixtures/toolset_model.bin` (318 KB).

## Data and training

- Training: public MCP-Atlas, 495 usable tasks, 387 train / 108 held out by
  task hash. Each trajectory is one hyperedge (distinct tools called) and
  one example (prompt, enabled menu, gold set). 220 tools.
- No BFCL training; BFCL is read only after the model is frozen.
- 60 epochs, lr 0.35, beta 0.6, seed 7; ~5 s on one CPU core.

## Numbers

MCP-Atlas held-out (108 tasks; organ vs. lexical baseline over the same
tokenisation):

| metric | organ | lexical |
|---|---|---|
| MRR | **0.8253** | 0.6070 |
| recall@1 | **0.1885** | 0.1083 |
| recall@4 | **0.6294** | 0.3948 |
| recall@6 | **0.8150** | 0.5421 |
| set exact match | **0.2222** | 0.0556 |

Zero-shot slice (gold contains a tool never called in training, 8 tasks):
MRR 0.750 vs 0.643 lexical; recall@4 0.513 vs 0.358. Small n, directional.

External BFCL menus (no training, organ vs. lexical):

| category | tasks | organ MRR | lexical MRR | organ recall@4 | lexical recall@4 |
|---|---|---|---|---|---|
| simple | 400 | 0.9975 | 0.9975 | 0.9975 | 0.9975 |
| multiple | 200 | 0.6300 | 0.6300 | 1.0000 | 1.0000 |
| parallel | 200 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| parallel_multiple | 200 | **0.9658** | 0.9558 | 1.0000 | 1.0000 |
| live_multiple | 1053 | 0.5869 | 0.5885 | 0.8395 | 0.8433 |

Cross-domain transfer is therefore comparable to lexical, not better - the
held-out gain does not carry to a differently-written catalogue.

BFCL v3 official, full categories, measured in this checkout:

| category | baseline | lever on | delta |
|---|---|---|---|
| simple | 62.00 | 62.00 | 0 |
| multiple | 49.50 | 49.50 | 0 |
| parallel | 17.50 | 17.50 | 0 |
| parallel_multiple | 8.00 | 7.50 | -0.50 |
| live_multiple | 20.13 | 20.23 | +0.09 |
| OVERALL | 13.09 | 13.09 | 0 |

Lever activity: 2053 attempts, 1092 reorders, 184 extensions, 0 failures.
The stated baseline in the brief (64.5/52.5/20.89) is higher than this
checkout's measured baseline (62.0/49.5/20.13); comparisons above are
against the measured baseline from the same environment.

## Latency

Median per call on this CPU: `rank` 0.55-0.67 ms on MCP-Atlas menus,
0.009-0.020 ms on BFCL menus; `select` 0.49-1.23 ms. Python fallback parity
with the Rust kernel: max abs score difference 2e-6.

## What this says

Set-level scoring is a clear win when the catalogue and the requests look
like its training distribution (MRR +0.22, set exact 4x). It is not a
drop-in fix for BFCL's downstream choice: on BFCL the zero-shot ranking only
matches lexical, and reordering the already-good shortlist changed 1-2
instances out of 2053. That is consistent with the premise that the
shortlist is not the bottleneck; the remaining headroom is in binding and
call multiplicity, which this organ scores only as set cardinality.

## Limits

- The scorer is linear over hashed features, not a neural hyperedge
  predictor; argument slots are outside it (the planner still binds values).
- Zero-shot evidence on MCP-Atlas is 8 tasks; BFCL is the stronger external
  check but only at shortlist level.
- The Python fallback scores from a saved model; training needs the Rust
  library.

## Reproduce

```bash
cargo test --offline --manifest-path organ-rs/Cargo.toml toolset
python -m pytest organ/toolset_select_test.py tool_system/bfcl_toolset_test.py -q
python training/train_toolset.py --epochs 60 --lr 0.35 --beta 0.6
REBAR_TOOLSET_SELECT=1 python tool_system/bfcl_official.py   # in the bfcl env
```
