# Harness caps and settings

Every bounded resource a turn spends has one name, one schema and one settings document (`core_py/harness_caps.py`). A cap that is not in that schema is a constant, and a constant is a decision nobody can revisit without a patch. This page is the contract: what the caps are, what they default to, how to change them, and where they are enforced.

## The two windows

They are different things and the names are kept apart on purpose.

| Window | Setting | Unit | What it bounds |
|---|---|---|---|
| **Attention window** | `REBAR_WINDOW_PROFILE`, `REBAR_ATTENTION_WINDOW`, `settings.json` `"attention_window"` | tokens | How far back the byte network looks. A property of the weights, fixed when the model is built: the trained 2k arm is the default, and a missing checkpoint or Rust dump is refused rather than replaced by the 128 shipped arm. 128 remains an explicit override for an arm trained at 128. Raising it past the trained value is extrapolation, measured per arm (`core_py/rebar_window.py`). |
| **Document context window** | `REBAR_DOC_CONTEXT_WINDOW`, `settings.json` `"harness_caps".doc_context_window` | tokens (bytes) | How much document evidence, session memory and retrieval output one harness turn may carry. A harness budget, not a model property. Defaults to 32k; 16k stays selectable. |

The model is byte-level, so one token is one byte; `CHARS_PER_TOKEN` is 1 and exists so the unit is stated rather than implied. The two windows are independent: retrieval selects a few spans out of a corpus that is megabytes larger than either, so a 32k document working set (16k still selectable) can be presented to a network whose attention reaches 2k by default or 128 on the shipped arm. `attention <= document` is the normal case.

## Defaults and hardware awareness

Resolution order, first hit wins:

1. the environment variable (one-off runs, deployments, tests);
2. `settings.json` under `"harness_caps"` (the owner's choice, next to their records);
3. the built-in default, which is hardware-aware where the cap says `auto`.

`auto` (also `0` or an empty value) means:

| Cap | Below 16 GiB RAM | 16 GiB or more |
|---|---|---|
| `doc_context_window` | 32768 | 32768 |
| `serving_cache_bytes` | 128 MiB | 256 MiB |

The document budget is a retrieval envelope spent on selected spans, so 32k is the default on every machine; only the serving cache still follows RAM. Memory is read with `os.sysconf` (`/proc/meminfo` as a fallback), never torch: unknown memory resolves to the conservative cache default.

## The caps

Groups are the owner's: document context, memory stores, retrieval caches, serving.

```text
python -m core_py.harness_caps show           # every cap, value, source
python -m core_py.harness_caps schema         # the declarative schema (JSON)
python -m core_py.harness_caps hardware       # what this machine reports
python -m core_py.harness_caps windows        # attention and document windows
python -m core_py.harness_caps budgets        # derived budgets and cache split
python -m core_py.harness_caps set doc_context_window 32k retrieval_k 12
python -m core_py.harness_caps set attention_window 2k
python -m core_py.harness_caps reset doc_context_window
python -m core_py.harness_caps reset attention_window
```

| Cap | Default | Unit | Bounds |
|---|---|---|---|
| `attention_window` | auto (2k) | tokens | 64..32768, trained 128/2048 |
| `doc_context_window` | auto (32k) | tokens/bytes | 2048..131072 |
| `retrieval_k` | 20 | sections | 1..64 |
| `reason_context_budget` | 1200 | chars | 120..8192, also at most half the document window |
| `session_max_turns` | 20 | turns | 1..256 |
| `session_max_sessions` | 512 | sessions | 1..100000 |
| `imprint_max_entries` | 2000 | entries | 1..1000000 |
| `imprint_max_per_document` | 40 | entries | 1..10000 |
| `imprint_max_scan_chars` | 20000 | chars | 1000..10000000 |
| `imprint_max_seen` | 2000 | keys | 100..10000000 |
| `imprint_retention_days` | 180 | days | 0..3650 |
| `organ_chunk_cache_entries` / `_bytes` | 64 / 8 MiB | entries / bytes | 1..100000 / 0..1 GiB |
| `organ_doc_cache_bytes` | 8 MiB | bytes | 0..1 GiB |
| `organ_fetch_cache_entries` / `_bytes` | 128 / 8 MiB | entries / bytes | 1..100000 / 0..1 GiB |
| `organ_search_cache_entries` | 16 | entries | 1..100000 |
| `organ_join_cache_entries` | 64 | entries | 1..100000 |
| `ctl_cache_entries` | 16 | controllers | 1..1024 |
| `serving_cache_bytes` | auto (128/256 MiB) | bytes | 16 MiB..8 GiB |

Every cap carries its environment name, unit, range and a one-line meaning in the schema; the table above is the summary, not a second source.

## Validation

Writes are strict, reads are defensive:

- `set_caps`/`set` validates the whole batch first and writes nothing if one row is bad: unknown names, non-numbers and out-of-range values are refused with the range in the message. A half-applied settings document is how a process ends up running a combination nobody chose.
- an environment variable is *read* by processes that did not validate it, so `get` clamps to the declared range instead of trusting a typo. The report's `source` says `env:NAME`, and a clamped value is visibly the maximum, not an allocation the size of a planet.

## Enforcement and honest reporting

A setting that is only stored is not a cap. Each one bounds a real allocation and reports what it dropped:

- **Document context** (`organ/consumer/consumer_text.py::ranked_spans`): `retrieval_k` bounds the requested sections, then the document window admits spans until their characters are spent. The first span is always admitted (the context-package floor rule: an empty result with nothing dropped is indistinguishable from an empty archive), and the rest are counted. The report lands in `ctx["document_context"]` as `{budget, used, kept, found, dropped, unit}` and rides through `ModelAPI.retrieve`/`document_context`.
- **Reasoning envelope** (`core_py/reason_context.py::budget`): the envelope is at most half the document window, including when an explicit `REBAR_REASON_CONTEXT_BUDGET` asks for more. The facts line handed to the decoder is never wider than the envelope.
- **Session store** (`tool_system/session_context.py`): turns per conversation are trimmed on write, conversations past `session_max_sessions` are evicted oldest-first (by their newest turn, so an active conversation is not evicted ahead of an idle one), and `stats(user)` reports `{sessions, turns, max_turns, max_sessions, evicted_sessions}`.
- **Imprint store** (`core_py/memory_imprint.py`): capacity marks the lowest-scored claims `forgotten` with `forgotten_reason: "capacity"` (never deletes them silently), the dedupe key set is trimmed, and the retention window prunes tombstones. `usage(owner)` reports entries, tombstones, active claims and the caps.
- **Retrieval caches** (`organ/consumer/rust_organ.py`): entry and byte budgets come from the caps; `serving_cache_bytes` is the shared ceiling and scales the byte budgets down proportionally when their sum exceeds it. `cache_budgets()` returns `{cap_bytes, requested_bytes, effective_bytes, scale, trimmed, budgets}`, so a smaller number is a stated decision, not a mystery.
- **Controller cache** (`tool_system/api_views.py::_ctl_cache_max`): `ctl_cache_entries` bounds cached workspaces; eviction skips controllers a live turn holds.

Cache sizes are read when their module loads, so a changed retrieval-cache cap applies on the next start; the report says so rather than implying a running process changed its allocation. The document window, session turns, imprint caps and controller cap are read at call time and apply to the next turn.

## Relation to retrieval and the context package

One turn's document budget is split by what needs it:

```text
document context window (32k default; 16k selectable)
  retrieval_k sections from the organ
    -> ranked spans admitted up to the window (dropped counted)
  reasoning envelope (default 1200 chars, at most half the window)
  session carry-over (bounded turns)
```

The Rust context package (`organ-rs/src/context.rs`) implements the same discipline for the CLI: dedup by identity, admit evidence until the byte budget, count `dropped_by_budget`, keep the first item as a floor, and re-verify versions. Its `context` command takes `--budget` in bytes (default 8192); the serving path's byte budget is the document context window, and both are the same quantity expressed at different layers. See [Context package](context-package.md).

## The stable model API

`tool_system/model_api.py` embeds Rebar in process (no MCP, no HTTP) for another harness or product. It is versioned (`ModelAPI.api_version = "1.0"`) and its compatibility contract is in the module docstring: names and documented keys stay across 1.x, additions are allowed, removals need a major version.

```python
from model_api import ModelAPI

with ModelAPI(user="default") as model:
    model.ingest("notes/")                       # documents into the archive
    answer = model.ask("when does the lease renew?")
    print(answer.get("answer") or answer.get("detail"))

    print(model.window()["document"]["window"])  # 32k default, 16k selectable
    model.set_document_window(32768)             # persisted, next turn
    print(model.document_context("renewal")["retrieval"]["document_context"])
    print(model.health()["caps"]["session_max_turns"])
```

The method groups are `ask`/`turn`/`ingest`; `records`/`memory`/`retrieve`/`document_context`; `window`/`set_window`/`set_document_window`/`profile`/`set_profile`; `caps`/`set_caps`/`reset_caps`; `health`/`metrics`. `api_info()` returns the version, stability and method list for a host to check at startup. `in_process=False` falls back to the MCP proxy for a deployment that has only the proxy installed.

## Surfaces

| Surface | How |
|---|---|
| Environment | the `REBAR_*` names in the schema and the [environment reference](../reference/env.md) |
| Config | `settings.json` → `"harness_caps": {...}` |
| CLI | `python -m core_py.harness_caps ...` |
| HTTP | `GET`/`POST /v1/rebar/harness/caps`, `POST /v1/rebar/harness/caps/reset` |
| Chat / UI | `doc window 32k`, `doc window status` (the attention window stays `window 2048`) |
| In-process | `ModelAPI.caps()` / `set_caps()` / `reset_caps()` |
