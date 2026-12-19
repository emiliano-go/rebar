<!-- hand written -->

# Language packs

Language knowledge is data. One JSON file in
[`data/languages`](https://github.com/emiliano-go/rebar/tree/master/data/languages)
describes one language, and the same file is read by the Rust organ, the claim
splitter, the locale scope and the answer-template selector.

The shipped packs are `en`, `es`, `fr`, `de`, `pt`, `it` and `nl`.
[`_base.json`](https://github.com/emiliano-go/rebar/blob/master/data/languages/_base.json)
has no language code: it holds the language-independent stem/cognate rules,
currency aliases, number separators and shared sentence punctuation. The
machine-readable contract is
[`schema.json`](https://github.com/emiliano-go/rebar/blob/master/data/languages/schema.json)
(`rebar-language-pack/v1`).

## What a pack carries

| Field | Read by | Meaning |
|---|---|---|
| `code`, `aliases`, `name` | every reader | Primary subtag and alternate/full locale codes (`es-UY` resolves to `es`). |
| `script`, `analyzer` | organ | Writing system and tokenization family: `unicode`, `latin`, `space` or `cjk`. Unknown analyzers are refused; unknown languages use generic Unicode. |
| `function_words` | organ | Closed-class words scored by detection and used as that language's query stopwords. |
| `stopwords` | organ | Extra closed-class words for the global stopword union. |
| `stem`, `cognate` | organ | Suffix rules, gates and post-processing for additive token variants. `_base.json` owns the shared Latinate rules. |
| `currency` | organ | Canonical `@c:` tag to folded words and symbols. |
| `numbers` | organ | Decimal and thousands separators accepted in numeric runs. |
| `months`, `date` | organ, consumers | Month names/abbreviations and preferred numeric date order (`dmy`, `mdy`, `ymd`). |
| `sentence` | claims | Terminators, sentence-start regex fragments and abbreviations whose period is not a sentence end. |
| `templates`, `locale` | API/answer path | Answer prose and whether a locale is accepted, and whether that prose is shipped. |

Every pack's sentence fields are unioned. A wrong split turns a name into the
next sentence; a wrong merge only keeps two sentences together, so the
abbreviation list stays conservative.

## Add a language

1. Copy an existing pack, for example `data/languages/nl.json`, to
   `data/languages/xx.json`.
2. Set `code`, `name`, `aliases`, `script` and `analyzer`, then translate
   `function_words`, `stopwords`, `months`, `sentence.abbreviations` and
   `date.order`. Add `stem`/`cognate` rules only when they are safe for every
   language: variants are applied symmetrically to all tokens, and a rule may
   only add a form, never remove the surface token.
3. Add `data/languages/golden/xx.json` with at least one detection sentence,
   folded spelling, stem, cognate pair, month date, numeric/currency case and
   sentence split.
4. Leave `locale.supported` false unless the agent may answer in that language.
   Leave `locale.answer_templates` false until the answer prose is
   quality-checked: an unsupported template set falls back to English rather
   than producing a half-translated answer. Spanish is supported as a locale
   today but ships no answer templates.
5. Run the gates:

   ```bash
   cd organ-rs && cargo test --release
   cd .. && python3 tool_system/language_packs_test.py
   python3 tool_system/claims_test.py
   python3 tool_system/locale_scope_test.py
   python3 organ/consumer/multilingual_eval.py
   ```

No engine file changes for a new language. A rebuild is needed for an embedded
pack; for a pack outside the checkout, set `REBAR_LANGUAGE_PACKS` to a platform
path list of JSON files or directories and restart the process.

## Validation and diagnostics

- A shipped pack that violates the schema fails loudly: Rust panics with the
  file and field, and Python raises `LanguagePackError`.
- An external pack is never trusted blindly. Rust exposes
  `lang::diagnostics()`; Python exposes
  `core_py.language_packs.diagnostics()`. A malformed file is named there and
  skipped, while the remaining packs keep loading.
- Duplicate codes or aliases are diagnosed and the first pack wins.
- An unknown language has no stopwords, no month names and the generic Unicode
  analyzer. Retrieval still runs: the surface token and generic variants are
  kept.

The locale scope is per request context, never a process global. Retrieval
never reads it: what an archive returns for a query is a property of the
archive and the query, not of who asked. Only the agent's wording selects a
template bundle.
