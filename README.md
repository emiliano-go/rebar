<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="Rebar" width="380" height="152">
  </picture>
</p>

<p align="center">
  <b>Rules-first, Echo-gated, Byte-masked, Abstain-triggered Repair.</b>
</p>

# REBAR

A personal agent that cannot make things up. 3,079,954 parameters, 11.8 MB of
weights, CPU only, and every value it writes has to appear in your own words.

Rebar is the opposite bet from a large model with tools bolted on. A
deterministic rules layer routes, validates and stores. Fifteen record tools
hold what you own. A small byte-level network repairs only the requests the
rules cannot parse, and it is never allowed to answer in their place.

The weights are one file on the [release
page](https://github.com/emiliano-go/rebar/releases/tag/v0.1.0):
`rebar-intent-v3d.pt`, 11.8 MB, MIT. `bash scripts/bootstrap.sh` installs it
and runs it in about five minutes.

## Why this exists

Rebar is not trying to beat a frontier model. A frontier model with enough
parameters solves nearly every request this thing attempts, and it solves them
better. Racing it on capability means spending other people's money to arrive
later.

The bet is about where the model lives and who gets to hold it.

A 3.08M parameter network fits in 12 MB, runs on a laptop CPU, answers in
milliseconds, costs nothing per token, and never sends your grocery list, your
medication schedule or your bank totals to a stranger's datacentre. That is the
product. Five things follow from it:

1. **Compute you already own.** No accelerator, no API key, no per token bill.
   The flat cost is the point: the tenth question of the day costs exactly what
   the first one did.
2. **Privacy by construction, not by policy.** Records are JSON in a directory
   you can read with `ls`. Nothing leaves the machine unless a tool you
   configured reaches out.
3. **Adaptable in an afternoon.** A record tool is a declaration, not a
   distributed system change. Your shops, your medications, your expense
   categories: adding one is a file, and the model routes to it without
   retraining.
4. **Consumer first, not provider first.** A provider builds capacity and sells
   access. This builds a thing that belongs to the person using it, and
   deliberately trades away ceiling to keep it that way.
5. **It learns you, and the learning stays home.** What you state becomes a fact
   with provenance: the words you used, and that you were the one who said them.
   Credential-shaped text is refused before it is stored. With the journal on,
   the phrasings you actually reach for are recorded with the verdict each one
   earned, so the next round of training learns your language instead of a
   benchmark's. A lesson is a record, which makes it instant, reversible,
   auditable, and yours.

Both halves of that were measured rather than assumed. Sthiti-style fact neurons,
two neurons per fact with a frozen base, were built here and then rejected for
facts: 52 to 66 percent recall on unseen wording loses to a citable record at
100 percent. The piece of that work that needs no weights, a threshold read off
the negative scores so the detector can switch itself off, survives in the
routing experiments. The journal is the other half, because no benchmark invents
the phrasing a person actually reaches for.

What the size does not cost you, because it is not carried in the weights:

- **Context that is not a window.** The store holds your history, so "how much
  did I spend on coffee this year" is a lookup over every expense you ever
  logged, not whatever survived inside a context limit. Context grows with your
  records, not with a token budget.
- **Multi step work.** Plans compile, dispatch and report per step, so a chain
  of five is five lines with five statuses rather than one opaque success.
- **Looping outside the weights.** The network answers one step; the loop lives
  in the calling agent, which can run for hundreds of steps, retry a refusal and
  keep state in the store. A small model with a loop and a store reaches further
  than a large one with neither.

## What it is good at

- **Nothing invented.** A proposed value must be a copy of something you typed:
  numbers exact, words within a small edit distance. A repair that fails the
  check leaves the refusal standing. The hallucination class is excluded by
  construction rather than filtered afterwards.
- **Small.** 3,079,954 parameters, 11.8 MB on disk, a 256 byte vocabulary. This
  is a model you can email, on a device with no accelerator.
- **Fast where it counts.** A routed request takes 1.2 ms because it never
  touches the network. A repair costs about 200 ms on one CPU core.
- **Almost no memory.** The rules layer runs in 15 MB. The decoder adds about
  39 MB on top of PyTorch, which is the 518 MB you see on this machine.
- **No GPU, no tokenizer.** CPU only, bytes 0 to 255 by identity, so a name with
  diacritics, a line of code and an emoji all enter the model the same way, and
  no vocabulary can be missing a word.
- **Deterministic.** No sampling in production decode. The same input produces
  the same command.
- **Auditable.** Facts live in JSON you can read and edit, and the weights hold
  no personal data, so a correction is a text edit rather than a fine tune.

## Quick start

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

That is the whole install: a virtual environment, a CPU build of torch, the
record tools from GitHub, the arm from the release page, a sha256 check, and a
demo that repairs a typo'd request into a command. Most of the five minutes is
the 200 MB torch download. Nothing goes system-wide, and re-running skips
whatever already worked.

Then, in the same checkout:

```bash
.venv/bin/python scripts/demo.py "add mlik to my shopping list"
.venv/bin/python run_suites.py                    # every suite, own data root
REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python tool_system/rebar_api.py       # port 8791
```

Use an interpreter with torch. A torch-less one silently degrades to rules only,
which reads as a quality regression rather than a missing dependency.

Step by step in [docs/QUICKSTART.md](docs/QUICKSTART.md). What the file is, and
how to load it in your own code, in [docs/MODEL.md](docs/MODEL.md).

## How to use this

Three ways in, one engine underneath.

| Way in | Call |
|---|---|
| Python | `ToolCtl(user="default").handle("add milk to my shopping list")` |
| Command line | `.venv/bin/python scripts/demo.py "add mlik to my shopping list"` |
| HTTP | `POST /v1/chat/completions` on port 8791, OpenAI compatible |

Over HTTP, with `REBAR_API_KEY` set at launch:

```bash
REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python tool_system/rebar_api.py &

curl -s http://127.0.0.1:8791/v1/chat/completions \
  -H "Authorization: Bearer $REBAR_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"add milk to my shopping list"}]}'
```

The reply is the pipeline's own JSON in `message.content`, with the decision
trace in `reasoning_content`. `"stream": true` emits the same trace as it
happens. `GET /v1/models` lists the model, `GET /v1/rebar/records` returns the
store, and an unset `REBAR_API_KEY` accepts any local request.

Five things worth knowing:

- **Your data is a directory.** Records live in `~/.rebar/data/users/<user>/`,
  one JSON file per tool, readable and editable. `REBAR_DATA_ROOT` moves the
  tree, `REBAR_CHAT_USER` picks which user the API serves, and `settings.json`
  holds the switches such as `auto_web`.
- **Teaching it about you is one sentence.** `remember my sister's birthday is
  14 march` stores a fact with its source; text shaped like a credential is
  refused before it is stored. `REBAR_TOTEM=1` also mirrors facts into a local
  memory database.
- **A new tool is a declaration.** Add an entry to
  `rebartools/tools_registry.json` in `rebar-mcp`: keywords, actions, fields,
  nouns, validators. The rules layer routes to it and nothing is retrained.
- **The journal is how it learns your phrasing.** `REBAR_CAPTURE=journal.jsonl`
  records each decoder encounter with its verdict; `capture.export()` turns the
  accepted repairs into training rows. Off by default, and local.
- **Nothing is silent.** Every reply carries a status, and when a value was
  copied, where from. The contract is
  [`tool_system/TOOL_API.md`](tool_system/TOOL_API.md).

## What a turn looks like

Verbatim output of `ToolCtl.handle`, one call per line:

```text
> add olive oil to my shopping list
  {"status": "done", "tool": "shopping", "action": "create",
   "record": {"id": "s1", "item": "olive oil"}}

> add olive bread to my shopping list
  {"status": "pending_confirm", "tool": "shopping", "action": "create",
   "note": "'olive' already names a kind on your list - is 'olive bread' its
            own line? say confirm to add it as its own entry"}

> confirm
  {"status": "done", "tool": "shopping", "action": "create",
   "record": {"id": "s2", "item": "olive bread"}}

> what is on my shopping list
  {"status": "done", "tool": "shopping", "action": "query",
   "records": [{"id": "s1", "item": "olive oil"},
               {"id": "s2", "item": "olive bread"}]}

> delete the milk please
  {"status": "pending_confirm", "tool": "shopping", "action": "delete",
   "record": {"id": "s3", "item": "milk"}, "echo": "Delete 'milk'? say confirm"}
```

Answers are records, not prose. Nothing in that exchange was generated, and the
material question was asked once: a confirmation settles what `olive` means for
every later line built on it.

## How it is built

| | |
|---|---|
| Parameters | 3,079,954 measured from the released file, plus the optional index columns when enabled |
| Vocabulary | 260: bytes 0 to 255, EOT 256, BOS 257, EOS 258, PAD 259 |
| Width, depth | d = 128, 8 layers |
| Feed forward | 4x expansion, gated SiLU, no bias |
| Attention | window of 128 bytes with keys carried across 64 byte tiles |
| Experts | pooled mixture of experts, gate values stored beside the weights |
| Training | cross entropy over packed EOT delimited byte streams, sequence 1024 |

This is a trained network rather than a lookup table. The released file is 129
tensors trained from scratch by cross entropy over packed byte streams, and
inference contains no sampling: decode is argmax under the constrained grammar,
so the same request produces the same command every time.

Three choices carry most of the behaviour. Bytes instead of tokens means
encoding cannot fail. The gated feed forward without bias keeps every activation
a function of the input direction alone, so copy behaviour stays honest. Trained
gate values mean an arm can be rebalanced without retraining the trunk.

The repair loop, in order:

| Gate | What it enforces |
|---|---|
| Abstain | The rules answer everything they can, and the network never replaces them |
| Constrain | Decode runs under a finite state machine with strict UTF-8 continuation tracking, so malformed output is unrepresentable |
| Echo | Proposed values must copy your words: numbers exact, words within edit distance 1 below six characters and 2 at or above |
| Replay | The proposal re-runs the full pipeline: secret scan, validators, confirm gates, access rules, journaling |

Instrument filling is selection, not generation: a copy-only span tagger marks
value spans in your request and fields are filled from those spans, nearest
anchor first.

Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Measured

On this machine, 08/12/26, current tree. The frozen battery is 188 cases: 170
recall cases where the decoder must reach a target answer, 18 precision cases
where it must refuse to act at all.

| Gate | Result |
|---|---|
| Frozen battery, arm `v3d` | 159 of 170 recall, 18 of 18 precision |
| Regression suites | 56 suites green: injection, access control, multiuser isolation, planning, documentation proof, the batteries |
| Routed request | 1.2 ms |
| Repair decode | 200 ms median, CPU, 27 byte command |
| Rules layer RSS | 14.8 MB |
| Decoder RSS | 39 MB above a 518 MB PyTorch baseline |

External harnesses for BFCL v3, SNIPS and LongMemEval are in the tree. Their
runs live in the research record rather than here, because the numbers move with
each data change and a stale table is worse than none.

## What it does not do

- It is not a general assistant. It repairs refusals for a fixed family of
  personal tools.
- Action accuracy on external tool benchmarks is near a quarter of cases. That
  is the honest state of a three million parameter model, and the architecture
  makes the failure mode abstention.
- Facts are single topic. Multi-hop questions are outside the design.
- Multi-user isolation exists and is tested, but this is not a tenancy system.
- This repository alone is not a working agent: the tools are in `rebar-mcp`.

## Repositories

| Repo | What is in it |
|---|---|
| [rebar](https://github.com/emiliano-go/rebar) | This one: the network, the decoder, the grammars, the batteries |
| [rebar-mcp](https://github.com/emiliano-go/rebar-mcp) | The fifteen record tools, standard library only, no weights |
| [dsh-rebar](https://github.com/emiliano-go/dsh-rebar) | Harness fork with the chips, records drawer and trace view |

## Layout

| Path | What it is |
|---|---|
| `model/v2.py` to `model/v7.py` | The network lineage, each generation extending the last |
| `model/kvcache.py`, `model/index2.py`, `model/tile_index.py` | Cache and the optional anchor store |
| `model/lexical_index.py`, `model/ingest.py` | Lexical recall and document ingestion |
| `model/rebarloop.py`, `model/rebar_system.py` | Generation loop and the assembled engine |
| `model/loader.py` | Loads an arm without knowing its shape; `python3 model/loader.py <file>` prints what it is |
| `training/` | `train_intent.py`, `train_slot.py`, `intent_data.py` |
| `tool_system/grammar.py` | Finite state machines for constrained decode |
| `tool_system/intent_decoder.py` | The repair loop |
| `tool_system/*_test.py`, `model/*_test.py` | Regression suites |
| `tool_system/paraphrase_battery.py` | The frozen battery |
| `scripts/bootstrap.sh` | Install and demo, from a bare checkout |
| `scripts/demo.py` | Text in, proposal out, and what the pipeline did with it |
| `research/` | The probes the record cites, and their artifacts |
| `run_suites.py` | Runs every suite against its own data root |

## Configuration

| Variable | Effect |
|---|---|
| `REBAR_DECODER` | Enable the repair loop |
| `REBAR_INTENT_CKPT` | Which decoder arm to load |
| `REBAR_DATA_ROOT` | Where records live |
| `REBAR_TOTEM` | Mirror personal memory to a local Totem database |
| `REBAR_API_PORT`, `REBAR_API_KEY` | HTTP surface |

## Licence

MIT. See [LICENSE](LICENSE).
