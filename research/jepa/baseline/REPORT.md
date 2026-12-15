# Router baselines (agent 2/9)

Measured 15/12/26, CPU-only, `taskset -c 0`, host loaded. Evaluation script:
`research/jepa/baseline/eval_routers.py`; JSON: `eval_routers.json`.

## 1. Data available offline

| benchmark | local data | runs offline? | result |
|---|---|---|---|
| BFCL v3 | `/data/bfcl_v3/{BFCL_v3_simple.json,BFCL_v3_irrelevance.json,gold_simple.json}` | yes, `REBAR_DECODER=0`, CPU | route 169/399 = 42.4%; action 94/399 = 23.6%; args 20/399 = 5.0%; irrelevance 220/240 = 91.7%; registered 369 (1 refusal) |
| SNIPS | `/data/nlu-benchmark/2017-06-custom-intent-engines` | yes with `PYTHONPATH=training` | **registered=0/7** in this layout, so route 0/700 is a registration failure of the runner, not a router measurement |
| JEPA val set | `research/jepa/data/val.jsonl` (700 rows: 600 positive, 100 `none`; 27-tool registry) | yes | used for the held-out router table below |
| `unseen_tool_bench.py` | needs sibling `../rebar-mcp/rebartools/tool_ctl.py` (absent) | **no** — FileNotFoundError | not run |
| `metamorphic_route_test.py` | bundled | yes | 10/10 ok, 0 FAIL |
| `all_tools_test.py` | bundled | yes | 32/32 ok, 0 tool(s) failed |

`/tmp/bfcl_rebar/data` contains only an empty `users/` tree, no dataset.

## 2. Held-out routers on `research/jepa/data/val.jsonl`

Registry: 27 tools from `tool_system/rebartools` bundled registry (includes the 6 JEPA tools).
`none` rows must abstain.

| router | top-1 (600 pos) | recall@1 / @3 / @5 | abstain on positive | false-route on negative (100) | latency/query (core 0, loaded) | memory |
|---|---|---|---|---|---|---|
| deterministic keyword (`ToolCtl.route`) | 313/600 = **52.2%** | n/a (returns one tool, or ambiguity set; 0 ambiguous here) | 208/600 = 34.7% | 24/100 = **24.0%** | 1.16–2.98 ms | process max RSS 33.5 MB |
| hashed-n-gram dense (`organ/dense_route.py`, defaults tau1=0.22 tau2=0.045) | 52/600 = **8.7%** | 80 (13.3%) / 119 (19.8%) / 189 (31.5%) | 517/600 = 86.2% | 24/100 = 24.0% | 0.48–1.30 ms (ranking ~1.16 ms) | sparse index 85 KB Python bytes |

Note: in production dense_route is an **augment-only fallback** — it only fires where the keyword router abstains (the 34.7% above), so its standalone top-1 is not its production role; its role is coverage on abstentions at a 0.48–1.3 ms cost.

## 3. Learned routing artifacts in research/

`research/neuron_route_v1.log` and `research/route.log` (script `research/scripts/neuron_route.py`):
- new-tool 0/4, old-unchanged 4/4, final ce 6.004 at 900 fit steps (~138–159 s CPU), gate own_min 147.04 vs other_max 69.38 (gap 77.66), switched_off false.
- No held-out top-1 / recall numbers were recorded for it; the artifact's only decision numbers are the 0/4 new-tool and 4/4 preserved results.

## 4. What a new router must beat

On the JEPA val set (600 positive / 100 negative, 27 tools):
1. **Top-1 accuracy > 52.2%** (keyword baseline) and **recall@5 > 31.5%** (dense baseline) if used as a candidate generator.
2. **Positive abstention < 34.7%** (keyword); any router replacing the doorman must also keep negatives clean: **false-route on negatives ≤ 24%**, ideally near 0.
3. **Latency ≤ 1.2 ms/query** (keyword baseline on core 0, measured range 1.2–3.0 under load) and **≤ 0.5–1.3 ms** (dense baseline), or it cannot sit on the per-turn hot path.
4. **Memory budget**: index ≤ 85 KB Python objects and no process-RSS growth above the 33.5 MB baseline; a learned head must not add torch import cost to routing.
5. **Preserve local invariants**: metamorphic 10/10, all_tools 32/32, BFCL irrelevance 91.7% and route 42.4%.
6. **New-tool uptake**: learned neuron router scored 0/4 on unseen tools while preserving 4/4 old ones; a replacement must improve new-tool routing above 0/4 without dropping preserved old-tool behavior.
7. **SNIPS** cannot be scored until the runner registers its 7 tools (registered=0/7); re-run before using SNIPS as an acceptance gate.
