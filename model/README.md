# model

The network: the part with weights, plus the machinery that turns bytes into
next-byte scores.

| Module | What it is |
|---|---|
| `v2.py`, `v4.py`, `v5.py`, `v6.py`, `v7.py` | The lineage. `v6.py` defines `Rebar6`, the architecture every published arm uses; each generation subclasses the last, and `v7.py` folds the copy gate into the model |
| `kvcache.py` | Compatibility alias to `organ.kvcache`: carry-window attention. With the shipped 128-byte window and 64-byte band the carry holds 200 keys, so a byte sees at most 193 whatever the context length |
| `index2.py` | Rolling n-gram snapshot index. The tile and lexical index monoliths were removed when the Rust organ replaced them |
| `ingest.py` | Compatibility alias to `organ.consumer.ingest`: file ingestion and format decoding |
| `rebarloop.py`, `rebarloop_fast.py` | Generation loops, plain and graph-captured |
| `rebar_system.py` | Compatibility alias to `organ.hybrid`: hybrid slot filling (the model proposes the template, the organ picks the value as a verbatim span) |
| `copyfix2.py` | Copy-path decoding fixes |
| `../organ/consumer/consumer_extract.py` | Typed extraction for consumer questions (consumer layer) |
| `../organ/consumer/bench_data.py` | Shared consumer corpus fixture (replaces the retired `consumer_bench.py`) |
| `ingest_test.py`, `kvcache_test.py` | Unit suites for `ingest.py` and `kvcache.py` |

## Import convention

These modules import each other by bare name (`import v6`), so the directory
itself has to be on `sys.path`. The compatibility aliases (`kvcache.py`,
`ingest.py`, `rebar_system.py`) import from `organ` and replace themselves in
`sys.modules`. Anything under `tool_system/` or `training/` adds the directory
with the shim at the top of the file:

```python
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
```

No `__init__.py` on purpose: the modules are loaded flat, exactly as the
training runs and the engine load them.

## One module reads source files as data

`organ/grammar.py` (re-exported by `tool_system/grammar.py`) builds its decode
state machines from the canonical templates in `training/intent_data.py`. The
reader is `organ/decoder.py`, which parses the source instead of importing it:
the grammar must stay identical to the generator, and `intent_data.py` has heavy
import side effects. Moving `training/intent_data.py` breaks that reader, so
change both together.

The consumer corpus fixture moved to `organ/consumer/bench_data.py`; the old
`model/consumer_bench.py` and `model/compression.py` modules are retired.
