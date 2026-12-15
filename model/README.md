# model

The network: the part with weights, plus the machinery that turns bytes into
next-byte scores.

| Module | What it is |
|---|---|
| `v2.py`, `v4.py`, `v5.py`, `v6.py`, `v7.py` | The lineage. `v6.py` defines `Rebar6`, the architecture that ships; each generation subclasses the last |
| `kvcache.py` | Carry-window attention cache, capped at 128 keys |
| `index2.py`, `tile_index.py`, `lexical_index.py`, `lexical_index_sk.py` | Optional anchor stores and lexical recall |
| `ingest.py` | Document ingestion for the docs layer |
| `rebarloop.py`, `rebarloop_fast.py` | Generation loops, plain and graph-captured |
| `rebar_system.py` | The engine assembled from the parts above |
| `copyfix2.py` | Copy-path decoding fixes |
| `../organ/consumer/consumer_extract.py` | Typed extraction for consumer questions (consumer layer) |
| `../organ/consumer/bench_data.py` | Shared consumer corpus fixture (replaces the retired `consumer_bench.py`) |
| `ingest_test.py`, `lexical_parity_test.py` | Unit suites for the two modules above |

## Import convention

These modules import each other by bare name (`import v6`), so the directory
itself has to be on `sys.path`. Anything under `tool_system/` or `training/`
adds it with the shim at the top of the file:

```python
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
```

No `__init__.py` on purpose: the modules are loaded flat, exactly as the
training runs and the engine load them.

## One module reads source files as data

`tool_system/grammar.py` parses `CANONICALS` out of `training/intent_data.py`.
This is deliberate: the grammar must stay identical to the generator, so it
reads the source instead of importing something with side effects. Moving
`training/intent_data.py` breaks that reader, so change both together.

The consumer corpus fixture moved to `organ/consumer/bench_data.py`; the old
`model/consumer_bench.py` and `model/compression.py` modules are retired.
