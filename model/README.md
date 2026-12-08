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
| `consumer_extract.py` | Typed extraction for consumer questions |
| `consumer_bench.py` | The corpus `consumer_extract.py` reads as its fixture |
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

## Two modules read source files as data

`consumer_extract.py` execs a block out of `consumer_bench.py`, and
`tool_system/grammar.py` parses `CANONICALS` out of `training/intent_data.py`.
Both are deliberate: the fixture and the grammar must stay identical to the
generator, so both read the source instead of importing something with side
effects. Moving either file breaks a reader, so change both together.
