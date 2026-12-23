# model

The network: the part with weights, plus the machinery that turns bytes into
next-byte scores.

| Module | What it is |
|---|---|
| `v2.py`, `v4.py`, `v5.py`, `v6.py`, `v7.py` | The lineage. `v6.py` defines `Rebar6`, the architecture every published arm uses; each generation subclasses the last, and `v7.py` folds the copy gate into the model |
| `blocks.py` | Layer primitives (`RMSNorm`, `SwiGLU`) used when `byte_agent.model` is not importable |
| `carry.py` | Compressed carry: pooling, conv summaries and the reconstruction loss, split out of `v6.py` |
| `constants.py` | The byte vocabulary boundary (`EOT = 256`) in one place |
| `engram.py` | Residual hashed n-gram prior added to the residual stream |
| `kvcache.py` | Compatibility alias to `organ.kvcache`: carry-window attention. With the shipped 128-byte window and 64-byte band the carry holds 200 keys, so a byte sees at most 193 whatever the context length |
| `index2.py` | Rolling n-gram snapshot index. The tile and lexical index monoliths were removed when the Rust organ replaced them |
| `ingest.py` | Compatibility alias to `organ.consumer.ingest`: file ingestion and format decoding |
| `loader.py` | `load_arm`: builds the model an arm records in `arm_kw`; the published arm counts 3,079,826 parameters |
| `rebarloop.py`, `rebarloop_fast.py` | Generation loops, plain and graph-captured |
| `rebar_system.py` | Compatibility alias to `organ.hybrid`: hybrid slot filling (the model proposes the template, the organ picks the value as a verbatim span) |
| `copyfix2.py` | Copy-path decoding fixes |
| `schema_call_decoder.py` | Schema-conditioned Pointer-Copy call decoder for BFCL |
| `consumer_answer.py`, `consumer_arch.py`, `consumer_extract.py`, `consumer_text.py` | Compatibility aliases to the matching `organ.consumer` modules |
| `rebar_lang/` | Answer-language packs (`en.py`, `es.py`); an install speaks one |
| `../organ/consumer/consumer_extract.py` | Typed extraction for consumer questions (consumer layer) |
| `../organ/consumer/bench_data.py` | Shared consumer corpus fixture (replaces the retired `consumer_bench.py`) |
| `ingest_test.py`, `kvcache_test.py` | Unit suites for `ingest.py` and `kvcache.py` |
| `lang_test.py`, `model_audit_test.py`, `pool_dense_test.py`, `ptr_head_test.py`, `think_test.py` | Further unit suites: language pack, audit regressions, pool host sync, pointer head, think modes |

## Import convention

These modules import each other by bare name (`import v6`), so the directory
itself has to be on `sys.path`. The compatibility aliases (`kvcache.py`,
`ingest.py`, `rebar_system.py`) import from `organ` and replace themselves in
`sys.modules`. A file under `tool_system/` or `training/` that imports these
modules adds the directory with a shim like this one:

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
