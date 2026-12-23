# model

The 150M stack: the part with weights, plus the machinery that turns a
request into a plan, a call or a copied value.

| Module | What it is |
|---|---|
| `discriminative_core.py`, `discriminative_tokenizer.py` | The frozen `ModernBERT-base` 4-head discriminative core (relevance, span extraction, verification, abstention) |
| `pcg_model.py`, `pointer_copy_gen_head.py`, `pcg_call_grammar.py`, `pcg_numeric.py` | The 5th head: cross-attention + pointer-copy generation, its call grammar and the numeric trie |
| `function_planner.py` | FunctionPlanner: tool/action planning over the registry |
| `schema_call_decoder.py` | Schema-conditioned Pointer-Copy call decoder for BFCL |
| `call_grammar_rust.py` | The Rust call-grammar ABI (`decoder-rs`) |
| `consumer_answer.py`, `consumer_arch.py`, `consumer_extract.py`, `consumer_text.py` | Compatibility aliases to the matching `organ.consumer` modules |
| `ingest.py` | Compatibility alias to `organ.consumer.ingest`: file ingestion and format decoding |
| `rebar_lang/` | Answer-language packs (`en.py`, `es.py`); an install speaks one |
| `ingest_test.py`, `lang_test.py` | Unit suites for `ingest.py` and the language packs |

## Import convention

These modules import each other by bare name (`import consumer_text`), so the
directory itself has to be on `sys.path`. The compatibility aliases
(`ingest.py`) import from `organ` and replace themselves in `sys.modules`. A
file under `tool_system/` that imports these modules adds the directory with a
shim like this one:

```python
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
```

No `__init__.py` on purpose: the modules are loaded flat, exactly as the
training runs and the engine load them.
