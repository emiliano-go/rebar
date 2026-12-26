# BFCL v4 results for Rebar

Model: `rebar`  
Official data: `/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data`  
Entries per category limit: `none`

## How to run

```bash
export PYTHONPATH=tool_system:.
export BFCL_OFFICIAL_DATA=/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export REBAR_BFCL_FUNCTION_PLANNER=1
export REBAR_BFCL_SCHEMA_DECODER_MODE=fallback
export REBAR_FUNCTION_PLANNER_CKPT=/data/agent-work/tmp/function_planner_gpu2.pt
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/bfcl_v4_official.py
```

Use `--categories` for an exact subset, `--limit N` for a documented
subset, or `--from-json FILE --md OUT.md` to rebuild this report.

## Per-category

| Category | Correct | Total | Accuracy | Top errors |
|---|---:|---:|---:|---|
| simple_python | - | - | N/A | - |
| simple_java | - | - | N/A | - |
| simple_javascript | - | - | N/A | - |
| multiple | - | - | N/A | - |
| parallel | - | - | N/A | - |
| parallel_multiple | - | - | N/A | - |
| irrelevance | - | - | N/A | - |
| live_simple | - | - | N/A | - |
| live_multiple | - | - | N/A | - |
| live_parallel | - | - | N/A | - |
| live_parallel_multiple | - | - | N/A | - |
| live_irrelevance | - | - | N/A | - |
| live_relevance | - | - | N/A | - |
| multi_turn_base | - | - | N/A | - |
| multi_turn_miss_func | - | - | N/A | - |
| multi_turn_miss_param | - | - | N/A | - |
| multi_turn_long_context | - | - | N/A | - |
| web_search_base | 13 | 100 | 13.00% | agentic:answer_not_found (87) |
| web_search_no_snippet | - | - | N/A | - |
| memory_kv | - | - | N/A | - |
| memory_vector | - | - | N/A | - |
| memory_rec_sum | - | - | N/A | - |
| format_sensitivity | - | - | N/A | - |

## Official v4 columns

| Column | Accuracy | Total |
|---|---:|---:|
| Non-Live Simple AST | N/A | 0 |
| Non-Live AST Summary | N/A | 0 |
| Non-Live Overall Acc | 0.00% | 0 |
| Live AST Summary | N/A | 0 |
| Live Overall Acc | 0.00% | 0 |
| Multi-Turn Overall Acc | 0.00% | 0 |
| Web Search Summary | N/A | 100 |
| Memory Summary | N/A | 0 |
| Agentic Overall Acc | 3.25% | 100 |
| Irrelevance Detection | N/A | 0 |
| Relevance Detection | N/A | 0 |
| Overall Acc | 1.30% | 100 |

The official v4 overall is
`10/10/10/30/40` over non-live, live, relevance+irrelevance,
multi-turn and agentic. Every scoring column here has a measured
value, but web search is Rebar's research organ (not the official
WebSearchAPI loop) and memory is adapter-driven official MemoryAPI
plus Rebar's span reader. The overall is therefore an
official-formula adapter score, not a leaderboard-comparable BFCL
v4 score.

## Unsupported

- **simple_python**: not run
- **simple_java**: not run
- **simple_javascript**: not run
- **multiple**: not run
- **parallel**: not run
- **parallel_multiple**: not run
- **irrelevance**: not run
- **live_simple**: not run
- **live_multiple**: not run
- **live_parallel**: not run
- **live_parallel_multiple**: not run
- **live_irrelevance**: not run
- **live_relevance**: not run
- **multi_turn_base**: not run
- **multi_turn_miss_func**: not run
- **multi_turn_miss_param**: not run
- **multi_turn_long_context**: not run
- **web_search_no_snippet**: not run
- **memory_kv**: not run
- **memory_vector**: not run
- **memory_rec_sum**: not run
- **format_sensitivity**: non-scoring prompt-variation harness; Rebar consumes tool schemas directly and does not take BFCL's rendered prompt/document formats
