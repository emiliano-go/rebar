# REBAR

Rebar is a model, in the plain sense: one thing that takes text in and returns an
answer. What separates it from a standard language model is not size but the
division of labour. A deterministic rules layer routes, validates and stores.
Fifteen record tools hold what the person actually owns. A 3.08 million
parameter byte-level network repairs only the requests the rules cannot parse,
and nothing it proposes is trusted because it proposed it.

Three words carry the rest of this document, so they are worth fixing here. The
**model** is the whole thing. The **network** is the 3.08 million parameter
byte-level part, the only component with weights. The **rules layer** is the
deterministic half, and the **tools** are the fifteen record handlers it routes
to.

The architecture is called Rebar, and the name is a backronym: **R**ules-first,
**E**cho-gated, **B**yte-masked, **A**bstain-triggered **R**epair. Each word names
a property of the model rather than a marketing claim:

- **Rules first.** A deterministic doorman parses routing, actions, nouns and
  values. It answers everything it can, and it is the source of truth.
- **Echo-gated.** Anything the model proposes must echo the user's own words.
  Numbers must match exactly; words must match within a small edit distance.
  A proposal may not invent a value.
- **Byte-masked.** Every byte the model emits is constrained during decoding by
  a finite state machine. Malformed output is unrepresentable, not filtered.
- **Abstain-triggered repair.** The model is only consulted after the doorman
  abstains, and never in place of a doorman answer.

The prose shorthand for the doctrine is RAR, Repair-Augmented Rules, which is RAG
(Retrieval-Augmented Generation) inverted. Instead of a large model that may
invent with a retriever supplying text, a small model is allowed to speak only
where the rules are stuck, and only in a form the rules can verify.

## Why the network is small on purpose

3,079,826 parameters fit in a few megabytes, decode on CPU, and cost nothing per
user. The project's question is not how large a model can be; it is how small a
model can be while every one of its outputs remains checkable. The answer turns
out to be a model that never answers anything, and is only allowed to rewrite a
refusal into a command that the deterministic layer can then vouch for.

The practical consequences are the design:

- no tokenizer, so no vocabulary can be missing a word, and UTF-8 text, code,
  names with diacritics and emoji all enter the model identically;
- no facts in the weights, so personal ground truth is inspectable, editable and
  auditable as ordinary records;
- no sampling in production decode, so the same input produces the same command;
- no trusted network path, so a compromised or manipulated input still has to
  pass the same gates.

## The network

`v6.py` defines `Rebar6`, which extends `Rebar5`, `Rebar4` and `RebarBlock`.

| Property | Value |
|---|---|
| Parameters | 3,079,826 in the shipped configuration (3,096,340 with the optional index columns) |
| Vocabulary | 260: bytes 0 to 255 by identity, EOT 256, BOS 257, EOS 258, PAD 259 |
| Width | d = 128 |
| Depth | 8 layers |
| Feed forward | 4x expansion, gated SiLU, no bias |
| Normalization | RMSNorm |
| Positions | RoPE, computed on the fly |
| Attention | window of 128 bytes with carried keys across tiles |
| Tiling | 64 byte tiles, `block64` anchors every fourth layer |
| Experts | pooled mixture of experts with trained gate values |
| Index | optional `PersistentIndex` anchor store, off in the shipped arm |
| Training | cross entropy over packed EOT delimited byte streams, sequence 1024 |

Three details matter more than the rest.

**Bytes, not tokens.** A vocabulary of raw bytes cannot fail to encode a word, so
the model never has to guess at an unknown token. The cost is a longer sequence,
which is the reason the model is trained on 64 byte tiles and can carry attention
keys between them.

**Gated feed forward without bias.** The feed forward block is
`w2(silu(w1(x)) * w3(x))` with no bias terms. The gate path gives the block a
multiplicative unit that a plain MLP lacks at this width, and the absent bias
means every activation is a function of the input direction alone, which keeps
copy behaviour honest: a neuron either reads the input or it does not.

**Trained gates, not fixed ones.** The mixture of experts and the pooled bank are
opened by values stored beside the weights, so an arm can be rebalanced without
retraining the trunk. The shipped base checkpoint is `rebar8_v6_clean.pt`.

## The rules layer and the tools

The rules layer is a deterministic controller over a registry of personal tools. Each
tool declares its archive file, its actions, its fields with anchored value
patterns, its nouns and its confirm policy. Routing is keyword scoring over that
declaration, weighted by keyword length so that a specific handle outranks a
short collision, and a tie abstains rather than guesses.

Actions are create, edit, delete and query. Every mutation needs a bare confirm,
never a hesitant one. Every mutation journals before and after state. Deletes
resolve a record and refuse true ambiguity. Nouns come from the registry, and a
noun the user confirms during a create becomes learned and available afterwards.
Unicode is preserved byte for byte, so a name with diacritics is stored exactly
as typed.

Two tools carry most of the personal ground truth. The facts tool stores
single-topic values taught with a plain statement, and possessive questions are
answered from facts before any archive is consulted. The documentation layer
answers only with proof of definition, a stem lexicon gate, citations and an
abstention when two definitions conflict.

The rules layer and the tools live in a separate package (`rebartools`); this
repository holds the network, the decoder, the grammars, the surfaces and the
suites that measure them. The design is documented in `docs/ARCHITECTURE.md`,
which is the reference for this section.

## The repair loop

When the doorman abstains for a reason in the repair set (`no_tool`,
`no_action`, `no_subject`, `no_value`, `action_not_allowed`, `ambiguous`,
`unsupported_field`), the decoder is consulted. Four steps, in order:

| Step | What it does | What it prevents |
|---|---|---|
| 1. Abstain | The doorman decides everything it can and reports why it stopped | The model never sees a request the rules already handled |
| 2. Constrain | The model decodes under a finite state machine for the target family, with strict UTF-8 continuation tracking | Malformed commands, broken byte sequences, free text |
| 3. Echo | The copy gate checks the proposal against the user's words: numbers exact, words within edit distance 1 under six characters and 2 at or above, grammar tokens exempt | Invented items, invented people, invented amounts |
| 4. Replay | The proposal runs through the full pipeline again: secret scan, validators, confirm gates, access rules, journaling | A repair that the doorman itself would refuse |

A proposal that fails any step leaves the original refusal in place. Degradation
is toward saying less, never toward saying something unverified.

## The argument wall

Filling arguments is the hard part, and it is solved by refusing to generate. A
copy-only span tagger marks value spans in the request text and the fields are
filled with those spans, in two passes: first by anchor proximity, where a span
binds to the nearest missing field whose anchor word precedes it within a short
distance, and then by order as a fallback for text with no anchors. Spans are
copies, so the hallucination class cannot occur by construction rather than by
filtering.

## Where the data lives

Nothing about the user is in the weights. The model's state is JSON under a data
root: one archive per tool, a journal, `learn.json` for learned nouns,
`label_verdicts.json` for label questions the user has answered, `phrasing.json`
for words an accepted repair showed to be mere phrasing rather than values, and a
settings file. Personal memory can be mirrored to a local Totem database.

This is the point of the architecture: when the model is wrong, the correction is
a text edit to a record you own, not a fine tune.

## Surfaces

| Surface | Purpose |
|---|---|
| `tool_system/rebar_api.py` | OpenAI compatible HTTP server with Bearer authentication |
| `tool_system/rebar_mcp.py` | MCP server over the model |
| `tool_system/rebar_access.py` | Access control, including a capability model that reads arguments |
| `tool_system/rebar_plan.py` | Planning model, with structural refusals |
| `tool_system/rebar_pr.py` | Pull request review |
| `tool_system/rebar_code.py` | Code mode |
| `tool_system/rebar_hunt.py` | Knowledge hunt |

## Running it

Requirements: Python 3, PyTorch and NumPy for the model and the decoder. Two
packages are dependencies and are not vendored here: `rebartools`, the model, and
`byte_agent`, which supplies the normalized layer and the gated feed forward that
`v2.py` imports. Without them the suites and the surfaces will not import, and
that is a deliberate split rather than an oversight.

The interpreter matters. A torch-less interpreter silently degrades to
doorman-only behaviour, which looks like a quality regression rather than a
missing dependency, so always run the decoder with an interpreter that has torch.

```bash
# production API, port 8791
bash tool_system/launch_rebar.sh

# regression suites, each in an isolated environment
cd tool_system && python3 learn_test.py && python3 holes_test.py

# the frozen battery, decoder arm under test
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  python3 tool_system/paraphrase_battery.py
```

| Variable | Effect |
|---|---|
| `REBAR_DECODER` | Enable the repair loop |
| `REBAR_INTENT_CKPT` | Which decoder arm to load |
| `REBAR_CONSTRAIN` | Which grammar family to constrain output with |
| `REBAR_SLOT` | Enable the copy-only span tagger |
| `REBAR_SLOT_CKPT` | Which tagger checkpoint to load |
| `REBAR_DATA_ROOT` | Where the model's archives live |
| `REBAR_REGISTRY_FILE` | Which tool registry to read |
| `REBAR_TOTEM` | Mirror personal memory to a local Totem database |
| `REBAR_API_PORT` | HTTP port |
| `REBAR_API_KEY` | Bearer token for the HTTP surface |

## Measured status

Recorded 07/12/26 on the current tree. The frozen battery is 188 cases: 170
recall cases where the decoder must reach a target answer, and 18 precision cases
where it must refuse to act at all.

| Gate | Result |
|---|---|
| Frozen battery, decoder arm `v3d` | 159 of 170 recall, 18 of 18 precision |
| Regression suites | 56 suites, all green, including injection, access control, planning, multiuser isolation, documentation proof of definition and the batteries |

External harnesses for BFCL v3, SNIPS and LongMemEval are included, and their
recorded runs live in the research record rather than in this file, because the
numbers move with each data change and a stale table is worse than none. Broad
shape, at the last recorded runs: routing is the strong layer, action selection
lands near a quarter of the cases on BFCL v3 and a little better on SNIPS, and
argument filling was the weakest layer until the copy-only tagger replaced
generation with selection.

## Limits, stated plainly

- The decoder is not a general assistant and is not trained as one. It repairs
  refusals for a fixed family of personal tools.
- Action accuracy on external tool benchmarks is low in absolute terms, near a
  quarter of cases. That is the honest state of a three million parameter model,
  and the architecture is built so that the failure mode is abstention.
- Facts are single topic. Multi-hop questions are outside the design.
- Multi-user isolation exists and is tested, but this is not a tenancy system.
- The model package is separate, so this repository alone is not a working agent.

## Layout

| Path | What it is |
|---|---|
| `v2.py`, `v4.py`, `v5.py`, `v6.py`, `v7.py` | The model lineage, each generation extending the last |
| `index2.py`, `tile_index.py`, `kvcache.py` | Anchor store, tile bookkeeping, key and value cache |
| `train_intent.py`, `intent_data.py`, `extract_data.py`, `train_slot.py` | Decoder and tagger training, with data generated from self-verified pairs |
| `tool_system/grammar.py` | Finite state machines for constrained decode |
| `tool_system/intent_decoder.py` | The repair loop |
| `tool_system/paraphrase_battery.py`, `paraphrase_battery.json` | The frozen battery |
| `tool_system/args_battery.py`, `pair_battery.py` | Argument and pair batteries |
| `tool_system/bfcl_run.py`, `snips_run.py`, `longmemeval_run.py` | External benchmark harnesses |
| `tool_system/*_test.py` | The regression suites, run from `tool_system/` |
| `docs/ARCHITECTURE.md` | The detailed design of every layer |
| `AGENTS.md` | Working conventions for this tree |
| `research/` | The research lineage: probes, run artifacts and the decision record |

## Reading order

Start with `docs/ARCHITECTURE.md` for the design, then
`tool_system/intent_decoder.py` for the repair loop and `tool_system/grammar.py`
for the constraint that makes the loop safe. The batteries are the shortest path
to understanding what the project considers a correct answer.

## Licence

No licence file is included yet, so the default applies: all rights reserved.
