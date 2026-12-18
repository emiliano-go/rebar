# Reasoning context injection

Status: rebased on current `master` as `feat/reason-context-rebase` (rebar)
and `feat/reason-context-rebase-mcp` (rebar-mcp). Opt-in:
`REBAR_REASON_CONTEXT=1` (only `1`, `on`, `true` or `yes` enable it; unset and
any other value leave the turn unchanged).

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
`stale` ([`ContextItem`](../../core_py/reason_context.py#L202)). The envelope
keeps the dropped counts, the superseded map and the rendered size
([`ContextEnvelope`](../../core_py/reason_context.py#L233)), so a caller can
inspect what was left out and why.

### Sources and source ids

| source | id shape | collector |
|---|---|---|
| typed record / taught fact | `record:<tool>:<id>` | [`_record_items`](../../core_py/reason_context.py#L658) |
| distilled memory imprint | `imprint:<id>` | [`_imprint_items`](../../core_py/reason_context.py#L753) |
| current or earlier session turn | `memory:<session>:<index>` | [`_session_items`](../../core_py/reason_context.py#L695) |
| document passage | `doc:<file>:<chunk>` | [`_document_items`](../../core_py/reason_context.py#L810) |
| organ / semantic state | `organ:<name>` | [`_organ_items`](../../core_py/reason_context.py#L790) |

Documents are read from the loaded archive (`ctl.docs["files"]`), chunked on
paragraph boundaries and capped (8 files, 30 chunks). Organ state is the
window description, the date, and - only when the question is about routing -
whether the semantic head and checkpoint are present, without loading torch.

### Ranking

Lexical, deterministic, and explainable: idf-weighted query overlap, a phrase
bonus, a key-match bonus, a 30-day recency decay and a small kind prior
([`select`](../../core_py/reason_context.py#L427)). Relevance is a gate, not a
tie-breaker: an item that shares nothing with the question is dropped even if
it is the most recent row. Then per-kind caps and a character budget pack the
envelope. This is the cheap, single-step end of the retrieval-reasoning
spectrum surveyed in [Agentic RAG with Deep Reasoning](https://arxiv.org/abs/2507.09477)
(Li et al., 13 Jul 2025); it deliberately does not iterate, because a local
turn has no second model call to spend.

Paraphrase recall is widened by `_CONCEPTS`, a small data table of general
word groups (network/wifi/internet, doctor/physician, home/address, ...).
`_hit` accepts a token when its group shares a word with the item, so
"how do i get on the internet" reaches a stored `wifi` fact. The table is
inspectable, needs no checkpoint, and is applied only after the owner filter,
so it cannot widen what a user is allowed to see. It is a lexical aid, not a
dense retriever: a synonym outside the table still misses.

### Freshness, conflicts, corrections

A newer assertion for the same key supersedes an older one, but the older value
is retained in `envelope.superseded` so the answer can say what it corrected
([`_resolve_freshness`](../../core_py/reason_context.py#L358)). Two undated
sources that disagree are refused as `conflicting_sources`, never resolved by
guessing. This follows the provenance-and-displacement argument of
[MoM: Memory of Memory](https://arxiv.org/abs/2609.25054) (Qin and Lu,
7 Sep 2026) and the conflict-scope problem in
[RegimeCouncil](https://arxiv.org/abs/2611.22113) (Kang et al., 17 Nov 2026).

Document passages are treated as evidence rather than competing assertions:
chunks of the same file, or passages with different keys, corroborate each
other (the best passage answers, the rest are listed in `supporting`), while
two documents asserting the same key with different values still conflict.
When an imprint is in the group the same rule is stronger: the imprint is the
consolidated view of what was said and written, so raw document passages are
listed as `supporting` rather than allowed to outvote it. A duplicate value
from a second source is corroboration and both are kept; only a different
value marks the older item stale. A standalone heading is an anchor for the
text under it, so it may ride in the envelope but never decides an answer.

### Multi-hop evidence

[`answer`](../../core_py/reason_context.py#L525) can take one bounded hop
([`_multihop`](../../core_py/reason_context.py#L289)): when the winning value
names the whole key of another selected item, and the question still asks for
something the first item cannot account for, the answer is taken from the
second item and both source ids are returned (`evidence`, `hops`). "What is my
dentist's phone number?" follows `dentist -> Dr. Ana Ruiz -> 555-0101`, while
"who is my dentist?" stops at the name. At most two hops are taken; this is not
a general graph walk, and the existing facts-graph path remains the deeper
multihop route.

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
| `REBAR_REASON_CONTEXT` | off | enable the lane (`1`, `on`, `true`, `yes`) |
| `REBAR_REASON_CONTEXT_BUDGET` | <!--m:document-context.budget_chars-->1,200<!--/m--> | envelope characters |
| `REBAR_REASON_CONTEXT_PROMPT` | <!--m:document-context.prompt_chars-->400<!--/m--> | characters handed to the decoder prompt |
| `REBAR_REASON_CONTEXT_TRACE` | off | attach the envelope summary to results |
| `REBAR_SESSION_STORE` | checkout `.rebar` | where the durable session log lives |
| `REBAR_IMPRINT` | off | enable distilled-memory writes and retrieval |
| `REBAR_IMPRINT_STORE` | owner workspace | imprint store file or per-owner directory |

## Integration points

| where | what changes | no-context behaviour |
|---|---|---|
| [`handle_core.py:442`](../../core_py/handle_core.py#L442) | builds `self._reason_ctx` once per turn when the lane is on | lane off: nothing is built |
| [`handle_core.py:453`](../../core_py/handle_core.py#L453) | `answer_turn` consults the envelope only after an abstention | a done answer is never second-guessed |
| [`fallback.py:226`](../../core_py/fallback.py#L226) | appends the bounded context line to the decoder facts block | empty envelope: prompt byte-identical |
| [`session_context.py:327`](../../tool_system/session_context.py#L327) | rows carry the owner | old rows without an owner still read for the same session |
| [`rebar_api.py:805`](../../tool_system/rebar_api.py#L805) | the API records the authenticated owner | same call, one extra field |

The lane answers only abstentions in `no_tool`, `no_action`, `no_subject`,
`no_value`, `nonexistent`, `no_record`. It returns a normal done result with
`tool: "context"`, `context_sources` and `evidence` citing the selected source
id ([`answer_turn`](../../core_py/reason_context.py#L850)). An honest refusal
stays a refusal: no relevant item means no answer.

## Benchmark: baseline vs context injection

`python3 tool_system/reason_context_bench.py` (rebar worktree). E2E cases are
live `ToolCtl` turns over the same scratch memory; layer cases are a
four-document corpus. Baseline is `REBAR_REASON_CONTEXT=0`, treatment `=1`.

```
case                     kind   baseline treatment citation ctx chars  base ms   treat ms  gate
-----------------------------------------------------------------------------------------------
prior preference         e2e    fail     pass      pass     191        210.2     154.5     -
correction override      e2e    fail     pass      pass     188        178.6     151.2     -
paraphrased memory       e2e    fail     pass      pass     285        179.2     149.7     -
no relevant memory       e2e    pass     pass      pass     0          142.0     134.0     honest
foreign session row      e2e    pass     pass      pass     0          139.9     137.9     private
flooded memory           e2e    fail     pass      pass     190        137.6     136.1     -
document evidence        layer  fail     pass      pass     229        0.0       0.4       -
cross-file evidence      layer  fail     pass      pass     173        0.0       0.5       -
conflicting documents    layer  fail     pass      pass     276        0.0       0.2       conflicting_sources
no document evidence     layer  fail     pass      pass     229        0.0       0.3       no_relevant_memory
document flooding        layer  fail     pass      pass     149        0.0       1.0       budget
paraphrase evidence      layer  fail     pass      pass     59         0.0       0.1       -
multihop evidence        layer  fail     pass      pass     148        0.0       0.2       -
multi-passage evidence   layer  fail     pass      pass     143        0.0       0.2       -

accuracy   baseline 0.00  treatment 1.00  (n=12)
citations  14/14 correct
context    2260 chars total, 866.4 ms total
gates      correction=pass conflict=pass honesty=pass privacy=pass budget=pass
REASON-CONTEXT-BENCH: PASS (treatment 14/14, baseline 2/14, leaks=0)
EXIT:0
```

The two baseline passes are the honesty and privacy cases, where the correct
behaviour is to refuse. Treatment context is 59-285 characters per case
against a 300-character budget; the 40-turn flooded memory still answers with
a 190-character envelope.

## Verification

New or changed in this rebase (all commands from the rebar worktree unless
noted, `REBAR_MCP_HOME` pointing at the rebar-mcp worktree):

| suite | exit | result |
|---|---|---|
| `tool_system/test_reason_context.py` | 0 | 34 checks, 0 fail (was 23; paraphrase, two-hop, multi-passage, legacy-row and opt-in checks added) |
| `tool_system/reason_context_bench.py` | 0 | <!--m:document-context.reason_context_pass-->14<!--/m-->/<!--m:document-context.reason_context_cases-->14<!--/m--> treatment, <!--m:document-context.reason_context_baseline_pass-->2<!--/m-->/<!--m:document-context.reason_context_cases-->14<!--/m--> baseline, no leak (was 10/10 vs 2/10, n=8) |
| `tool_system/test_session_context.py` | 0 | PASS, 0 fail (was 2 fail: C11 tuple/list over the MCP wire, C13 read a different store) |
| `tool_system/render_specs_test.py` | 0 | RENDER-SPECS-OK (was `FileNotFoundError` for `tool_system/rebartools/tools_registry.json`) |
| `tool_system/gen_docs_test.py` | 0 | 46 docs checked, 0 fail (after regenerating the reference pages) |
| `tests/test_mcp_roundtrip.py` (rebar-mcp, `REBAR_HOME` set) | 0 | MCP-ROUNDTRIP-DONE fails=0 |
| `tests/test_tools_only.py` (rebar-mcp) | 0 | TOOLS-ONLY-DONE fails=0 |
| `tests/test_mcp_security.py`, `test_all_tools.py`, `test_calculator.py`, `test_currency.py`, `test_export.py`, `test_docs_showcase.py` (rebar-mcp) | 0 | each prints its DONE line; `test_all_tools.py` reports 0 tool(s) failed |

Existing rebar suites:

| suite | exit | result |
|---|---|---|
| `tool_system/multiturn_test.py` | 0 | MULTITURN-TEST-DONE fails=0 |
| `tool_system/api_edge_test.py` | 0 | 46 passed, 0 failed |
| `tool_system/memory_asof_test.py` | 0 | MEMORY-ASOF-OK |
| `tool_system/memory_contract_test.py` | 0 | 0 unexpected |
| `tool_system/memory_paraphrase_test.py` | 0 | MEMORY-PARAPHRASE-OK |
| `tool_system/memory_surface_test.py` | 0 | MEMORY-SURFACE-OK |
| `tool_system/memory_systems_test.py` | 0 in the main checkout, 1 in this worktree | MEMORY-SYSTEMS-OK from `/home/eclipse/Documents/GitHub/rebar`; the worktree has no `organ-rs` build artifact, so its ingest reports `rust organ binary not found` |
| `tool_system/memory_import_test.py` | 1 | baseline identical in the main checkout (totem import returns no items) |
| `tool_system/memory_recall_test.py` | 1 | baseline identical (0/7 recall; the same environmental store/organ gaps) |

The two failing memory suites were re-run in the main checkout at the same
commit and fail there too, so they are not caused by this change.

## Limitations

- Paraphrase recall is improved, not solved: the `_CONCEPTS` table covers
  common word groups, but a synonym outside it still misses ("the last thing
  i bought" does not reach "olive oil"). A dense or hybrid retriever is the
  next step, not something this layer claims.
- The layer answers key/value and passage questions and takes at most two
  hops; it is not a general multi-hop reasoner. The existing facts-graph walk
  remains the deeper multihop path.
- Cross-session memory is limited to owner-tagged rows by design. Legacy rows
  without an owner are readable only in their own session, never from another
  one, because an unattributed row cannot be safely handed to a named user.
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
