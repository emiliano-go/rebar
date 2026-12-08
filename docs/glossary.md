<!-- hand written -->

# Glossary

Every term the docs use, defined once. Where a term has an owning file, the file
is named, because a definition that lives in two places drifts.

**abstain**: the organ saying what stopped it. Carries one of sixteen reasons.
Not a refusal.

**archive**: the JSON file holding one tool's records, for example
`shopping.json`. Owned by the registry entry for that tool.

**battery**: the paraphrase suite that measures routing recall and precision.

**checkpoint**: a set of model weights on disk. The decoder loads one, named by
`REBAR_INTENT_CKPT`, then the pointer file, then a built in default.

**constituent**: a modifier that names a kind rather than a property, so it can
be its own line. `olive` in `olive oil`.

**copy gate**: the check that a repair only echoes your words, never invents one
and never drops one.

**decoder**: the small model that turns an abstain into a canonical request.
Never writes directly; its proposal is replayed through every gate.

**doorman**: the deterministic part that decides a turn is a tool call, a
question, or conversation. Grammar and vocabulary, not a model.

**field**: a named slot on a record, with a type from
[reference/fields.md](reference/fields.md).

**hard field**: a field where an explicit mismatch excludes a record, so it is
never inferred from prose.

**intent**: the canonical request the decoder proposes, which the engine replays
as if you had typed it.

**journal**: the append only record of decoder encounters and their verdicts. Off
unless `REBAR_CAPTURE` is set.

**label verdict**: your answer to whether a longer name is a second line. Stored
in `label_verdicts.json`, one of `separate` or `same`.

**lineage**: the people whose use justified a promoted organisation word.

**moment**: a journal row that carries a request, a proposal and a hard verdict,
so it can be replayed and scored later.

**near miss**: a label within two edits of one already on the list, or one word
which is a slip from a word in use.

**organ**: the whole system. A small model plus a deterministic tool system, on
your machine.

**organisation layer**: phrasing that crosses people in one organisation. Needs
three people and five uses, and is promoted by review.

**pointer**: `intent_ckpt.json`, which names the serving checkpoint and the one
before it. Promotion and rollback are one write to it.

**promotion**: moving a reviewed organisation word into service, or making a
candidate checkpoint serve.

**qualifier**: a modifier that says how much or what state, so it describes the
record already there rather than naming a new one. `large` in `large eggs`.

**record**: one entry in an archive, with an id prefixed by the tool.

**repair**: the substitution the decoder proposes for a request it could not
parse, which must pass the copy gate.

**replay**: running a proposal through the same engine path as a typed request,
so the proposal earns nothing a typed request would not get.

**revocation**: removing a promoted word from the layer.

**routine**: where a word has been filed before, learned from records. Three
consistent filings, and it is consulted only where nothing else named a tool.

**strong keyword**: a tool keyword that counts double and survives one slip.

**tool**: a named capability with an archive, an action set and a field set, as
listed in [reference/tools.md](reference/tools.md).

**turn**: one request and its outcome, which is a record, an abstain, or a
question.
