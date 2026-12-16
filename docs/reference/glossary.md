<!-- hand written -->

# Glossary

Every term the docs use, defined once. Where a term has an owning file, the file is named, because a definition that lives in two places drifts.

**abstain**: the result saying what stopped it: one of the reasons listed in [reference/reasons.md](reasons.md). Not a refusal.

**archive**: the JSON file holding one tool's records, for example `shopping.json`. Owned by the registry entry for that tool.

**battery**: a fixed set of cases run to measure one part of the system instead of describing it. The paraphrase battery is the routing one, scored on recall and precision.

**checkpoint**: a set of model weights on disk. The decoder loads one, named by `REBAR_INTENT_CKPT`, then the checkpoint the pointer names, then a built in default.

**constituent**: a modifier that names what a product is made of or an actual different product, so a bare noun already on your list may be a second line and the engine asks: `olive` in `olive oil`.

**copy gate**: the check that a repair only echoes your words, never invents one and never drops one.

**decoder**: the small intent model that proposes a canonical request when the doorman cannot parse yours. Never writes directly; its proposal is replayed through every gate.

**doorman**: the deterministic router: it decides which tool, if any, a request names, from grammar and vocabulary in the registry. Not a model.

**field**: a named slot on a record, with a type from [reference/fields.md](fields.md).

**hard field**: a field where an explicit mismatch excludes a record, so it is never inferred from prose.

**intent**: a request's meaning rather than its wording: the canonical command the decoder is trained to emit, which the engine then replays as if you had typed it.

**journal**: an append only record. Each record tool keeps a mutation journal of before and after states; `REBAR_CAPTURE` adds the decoder journal of encounters and verdicts, off unless set.

**label verdict**: your answer to whether a longer name is a second line, stored in `label_verdicts.json` as `separate` or `same`. A `kind:<word>` key records that the modifier itself means a separate line.

**lineage**: the people whose use justified a promoted organisation word.

**moment**: a journal row that carries a request, a proposal and a hard verdict, so it can be replayed and scored later.

**near miss**: a candidate that came close without matching: a name one slip from a word you used, a table missing one column, a condition that almost holds. Reported so a person can choose or reword instead of guessing.

**organ**: the serving layer between the network and the tools: decoder, grammar, KV stepper, span selection, hybrid repair and the document consumer, named by `organ/`. Prose often says "the organ" for the running system as a whole; [Architecture overview](../architecture/index.md) owns the layer.

**organisation layer**: phrasing that crosses people in one organisation. Needs three people and five uses, and is promoted by review.

**pointer**: `intent_ckpt.json`, which names the serving checkpoint and the one before it. Promotion and rollback are one write to it.

**promotion**: moving a reviewed organisation word into service, or making a candidate checkpoint serve.

**qualifier**: a modifier that says how much or what state of the same product rather than naming a different one, so it never earns a question of its own: `large` in `large eggs`.

**record**: one entry in an archive, with an id prefixed by the tool's `id_prefix`.

**repair**: the rewrite the decoder proposes for a request it could not parse, which must pass the copy gate.

**replay**: running a proposal through the same engine path as a typed request, so the proposal earns nothing a typed request would not get.

**revocation**: removing a promoted word from the layer.

**routine**: where a word has been filed before, learned from records: three consistent filings, most of the evidence on one tool, fresh enough, and consulted only where nothing else named a tool.

**slip**: a typing error close enough to be read as the intended word, usually one edit with an adjacent transposition counting as one.

**strong keyword**: a tool keyword that counts double and survives one slip.

**tool**: a named capability with an archive, an action set and a field set, as listed in [reference/tools.md](tools.md).

**turn**: one request and its outcome: the dict `handle()` returns, whose `status` names the kind (a record or answer, an abstain, a question, a pending confirmation, smalltalk, and so on).
