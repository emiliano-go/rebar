# Reasoning context injection

Status: implemented on `feat/reason-context` (rebar) and
`feat/reason-context` (rebar-mcp). Opt-in: `REBAR_REASON_CONTEXT=1`.

## The problem

A turn is answered from four different memories at once: typed records, the
turns already spoken in this session (and earlier sessions), documents in the
archive, and the organ's own state. The same store also holds other users'
rows. Two failures follow from handing all of it to reasoning:

1. **Flooding.** Most of the store is irrelevant to this question. Long-context
   readers use the middle of a context worst ([Lost in the Middle](https://arxiv.org/abs/2307.03172),
   Liu et al., 6 Jul 2023), and a memory system that re-sends everything pays
   the latency it exists to avoid ([Mem0](https://arxiv.org/abs/2504.19413),
   Chhikara et al., 28 Apr 2025).
2. **Leakage and stale beliefs.** A shared file is not a permission system, and
   an old assertion is not a current one. Context engineering treats retrieval,
   processing and management as one discipline
   ([Survey of Context Engineering](https://arxiv.org/abs/2507.13334), Mei et
   al., 17 Jul 2025); memory surveys make the same split between forms,
   functions and dynamics ([Memory in the Age of AI Agents](https://arxiv.org/abs/2512.13564),
   Hu et al., 15 Dec 2025).

## The shape

[`core_py/reason_context.py`](../../core_py/reason_context.py) builds one
bounded envelope per turn:

```
collect(ctl, query, user, session_id)   one ContextItem per candidate
select(query, items, user, limit)        privacy, freshness, rank, pack
render(envelope)                        [S1] record:facts:3 "wifi is net7"
answer(query, envelope)                 the value, cited, or a refusal
```

Every item carries `source_id`, `kind`, `owner`, `ts`, `key`, `value` and
`stale` ([`ContextItem`](../../core_py/reason_context.py#L149)). The envelope
keeps the dropped counts, the superseded map and the rendered size
([`ContextEnvelope`](../../core_py/reason_context.py#L180)), so a caller can
inspect what was left out and why.

### Sources and source ids

| source | id shape | collector |
|---|---|---|
| typed record / taught fact | `record:<tool>:<id>` | [`_record_items`](../../core_py/reason_context.py#L513) |
| current or earlier session turn | `memory:<session>:<index>` | [`_session_items`](../../core_py/reason_context.py#L550) |
| document passage | `doc:<file>:<chunk>` | [`_document_items`](../../core_py/reason_context.py#L607) |
| organ / semantic state | `organ:<name>` | [`_organ_items`](../../core_py/reason_context.py#L644) |

Documents are read from the loaded archive (`ctl.docs["files"]`), chunked on
paragraph boundaries and capped (8 files, 30 chunks). Organ state is the
window description, the date, and - only when the question is about routing -
whether the semantic head and checkpoint are present, without loading torch.

### Ranking

Lexical, deterministic, and explainable: idf-weighted query overlap, a phrase
bonus, a key-match bonus, a 30-day recency decay and a small kind prior
([`select`](../../core_py/reason_context.py#L316)). Relevance is a gate, not a
tie-breaker: an item that shares nothing with the question is dropped even if
it is the most recent row. Then per-kind caps and a character budget pack the
envelope. This is the cheap, single-step end of the retrieval-reasoning
spectrum surveyed in [Agentic RAG with Deep Reasoning](https://arxiv.org/abs/2507.09477)
(Li et al., 13 Jul 2025); it deliberately does not iterate, because a local
turn has no second model call to spend.

### Freshness, conflicts, corrections

A newer assertion for the same key supersedes an older one, but the older value
is retained in `envelope.superseded` so the answer can say what it corrected
([`_resolve_freshness`](../../core_py/reason_context.py#L247)). Two undated
sources that disagree are refused as `conflicting_sources`, never resolved by
guessing. This follows the provenance-and-displacement argument of
[MoM: Memory of Memory](https://arxiv.org/abs/2609.25054) (Qin and Lu,
7 Sep 2026) and the conflict-scope problem in
[RegimeCouncil](https://arxiv.org/abs/2611.22113) (Kang et al., 17 Nov 2026).

### Privacy

An owned item whose `owner` is not the current user is never a candidate; the
drop is counted as `private`, and the source id is not echoed. Session rows
carry an owner now ([`record_turn`](../../tool_system/session_context.py#L327)),
and only rows owned by the reader are read from other sessions
([`rows_by_session`](../../tool_system/session_context.py#L373)). In rebar-mcp,
`get_session_context` (`tools/learn_cmd.py:249`) reads the caller's session, or
the newest bucket when no session is named - it no longer merges every session
in a shared store.

### Budget and prompt

| env | default | meaning |
|---|---|---|
| `REBAR_REASON_CONTEXT` | off | enable the lane |
| `REBAR_REASON_CONTEXT_BUDGET` | 1200 | envelope characters |
| `REBAR_REASON_CONTEXT_PROMPT` | 400 | characters handed to the decoder prompt |
| `REBAR_REASON_CONTEXT_TRACE` | off | attach the envelope summary to results |
| `REBAR_SESSION_STORE` | checkout `.rebar` | where the durable session log lives |

## Integration points

| where | what changes | no-context behaviour |
|---|---|---|
| [`handle_core.py:440`](../../core_py/handle_core.py#L440) | builds `self._reason_ctx` once per turn when the lane is on | lane off: nothing is built |
| [`handle_core.py:452`](../../core_py/handle_core.py#L452) | `answer_turn` consults the envelope only after an abstention | a done answer is never second-guessed |
| [`fallback.py:218`](../../core_py/fallback.py#L218) | appends the bounded context line to the decoder facts block | empty envelope: prompt byte-identical |
| [`session_context.py:327`](../../tool_system/session_context.py#L327) | rows carry the owner | old rows without an owner still read for the same session |
| [`rebar_api.py:803`](../../tool_system/rebar_api.py#L803) | the API records the authenticated owner | same call, one extra field |

The lane answers only abstentions in `no_tool`, `no_action`, `no_subject`,
`no_value`, `nonexistent`, `no_record`. It returns a normal done result with
`tool: "context"`, `context_sources` and `evidence` citing the selected source
id ([`answer_turn`](../../core_py/reason_context.py#L704)). An honest refusal
stays a refusal: no relevant item means no answer.

## Benchmark: baseline vs context injection

`python3 tool_system/reason_context_bench.py` (rebar worktree). E2E cases are
live `ToolCtl` turns over the same scratch memory; layer cases are a
four-document corpus. Baseline is `REBAR_REASON_CONTEXT=0`, treatment `=1`.

```
case                     kind   baseline treatment citation ctx chars  base ms   treat ms  gate
-----------------------------------------------------------------------------------------------
prior preference         e2e    fail     pass      pass     191        401.6     433.1     -
correction override      e2e    fail     pass      pass     188        447.5     353.4     -
no relevant memory       e2e    pass     pass      pass     0          272.0     305.7     honest
foreign session row      e2e    pass     pass      pass     0          313.9     168.8     private
flooded memory           e2e    fail     pass      pass     190        434.1     413.8     -
document evidence        layer  fail     pass      pass     229        0.0       0.4       -
cross-file evidence      layer  fail     pass      pass     173        0.0       0.5       -
conflicting documents    layer  fail     pass      pass     276        0.0       1.2       conflicting_sources
no document evidence     layer  fail     pass      pass     229        0.0       0.2       no_relevant_memory
document flooding        layer  fail     pass      pass     149        0.0       1.0       budget

accuracy   baseline 0.00  treatment 1.00  (n=8)
citations  10/10 correct
context    1625 chars total, 1678.2 ms total
gates      correction=pass conflict=pass honesty=pass privacy=pass budget=pass
REASON-CONTEXT-BENCH: PASS (treatment 10/10, baseline 2/10, leaks=0)
EXIT:0
```

The two baseline passes are the honesty and privacy cases, where the correct
behaviour is to refuse. Treatment context is 149-276 characters per case
against a 300-character budget; the 40-turn flooded memory still answers with
a 190-character envelope.

## Verification

New:

| suite | exit | result |
|---|---|---|
| `tool_system/test_reason_context.py` | 0 | 23 checks, 0 fail |
| `tool_system/reason_context_bench.py` | 0 | 10/10 treatment, 2/10 baseline, no leak |
| `tests/test_mcp_roundtrip.py` (rebar-mcp) | 0 | MCP-ROUNDTRIP-DONE fails=0 |
| `tests/test_all_tools.py` (rebar-mcp) | 0 | 0 tool(s) failed |
| `tests/test_tools_only.py`, `test_calculator.py`, `test_currency.py`, `test_export.py`, `test_docs_showcase.py` | 0 | each prints its DONE line |

Existing (rebar worktree, `REBAR_MCP_HOME` pointing at the rebar-mcp worktree):

| suite | exit | result |
|---|---|---|
| `tool_system/multiturn_test.py` | 0 | MULTITURN-TEST-DONE fails=0 |
| `tool_system/api_edge_test.py` | 0 | 46 passed, 0 failed |
| `tool_system/memory_contract_test.py` | 0 | 0 unexpected |
| `tool_system/memory_surface_test.py` | 0 | MEMORY-SURFACE-OK |
| `tool_system/memory_systems_test.py` | 0 | MEMORY-SYSTEMS-OK |
| `tool_system/episodic_memory_test.py` | 0 | EPISODIC-DONE |
| `tool_system/procedural_memory_test.py` | 0 | FAILS: 0 |
| `tool_system/qa_memory_test.py` | 0 | QA-MEMORY-OK |
| `tool_system/docs_save_test.py` | 0 | DOCS-SAVE-DONE: 0 |
| `tool_system/docs_layer_test.py` | 0 | all gates pass |
| `tool_system/mcp_unified_test.py` | 0 | 0 case(s) failed |
| `tool_system/mcp_trace_test.py` | 0 | MCP-TRACE-OK |
| `tool_system/test_session_context.py` | 1 | 1 fail: C11 compares tuples against lists returned over the MCP wire; C13 passes |
| `tool_system/render_specs_test.py` | 1 | reads `tool_system/rebartools/tools_registry.json`, which lives in rebar-mcp after the split |
| `tool_system/memory_recall_test.py` | 1 | baseline identical (0/7 recall; totem store unavailable here) |
| `tool_system/fact_history_test.py` | 1 | baseline identical (`'str' has no attribute memory_search`) |
| `tool_system/cited_material_test.py` | 1 | baseline identical (`NoneType` subscript) |
| `tool_system/documentary_memory_test.py` | 1 | baseline identical (`ToolCtl` has no `_doc_tags`) |
| `tool_system/docs_test.py` | 1 | 86/88; baseline identical (same two whatis gates) |
| `tool_system/provenance_test.py` | 1 | baseline identical (weak-evidence gate) |
| `tool_system/trace_test.py` | 1 | baseline identical (IndexError) |

The baseline column was measured in a pristine `origin/master` worktree with
its own rebar-mcp worktree, same environment, so a failure listed as
"baseline identical" is not caused by this change.

## Limitations

- Lexical retrieval misses paraphrase: "the last thing i bought" does not
  reach "olive oil" without a shared word. The survey above and the memory
  recall suite both name this gap; a dense or hybrid retriever is the next
  step, not something this layer claims.
- The layer answers only simple key/value and single-passage questions. It is
  not a multi-hop reasoner; rebar's existing facts-graph walk remains the
  multihop path.
- Cross-session memory is limited to owner-tagged rows. Legacy rows without an
  owner are readable only in their own session, never from another one.
- `REBAR_WINDOW` is the model's attention reach, not this context budget; the
  two are documented separately in `docs/architecture/decoder.md`.
- The E2E latency includes MCP turn overhead; the context build itself is
  sub-millisecond (`ms` in the envelope summary).

## Running

```
# new unit suite
python3 tool_system/test_reason_context.py

# A/B benchmark (rebar worktree; rebar-mcp and organ binary reachable)
REBAR_MCP_HOME=/path/to/rebar-mcp \
REBAR_ORGAN_RS_BIN=/path/to/rebar-organ \
python3 tool_system/reason_context_bench.py
```
