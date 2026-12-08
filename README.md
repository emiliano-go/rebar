# REBAR

A personal agent that cannot make things up. 3,079,826 parameters, 11.8 MB of
weights, CPU only, and every value it writes has to appear in your own words.

Rebar is the opposite bet from a large model with tools bolted on. A
deterministic rules layer routes, validates and stores. Fifteen record tools
hold what you own. A small byte-level network repairs only the requests the
rules cannot parse, and it is never allowed to answer in their place.

The name: **R**ules-first, **E**cho-gated, **B**yte-masked,
**A**bstain-triggered **R**epair.

## What it is good at

- **Nothing invented.** A proposed value must be a copy of something you typed:
  numbers exact, words within a small edit distance. A repair that fails the
  check leaves the refusal standing. The hallucination class is excluded by
  construction rather than filtered afterwards.
- **Small.** 3,079,826 parameters, 11.8 MB on disk, a 256 byte vocabulary. This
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

The rules layer ships separately, as the `rebartools` package in
[rebar-mcp](https://github.com/emiliano-go/rebar-mcp).

```bash
git clone https://github.com/emiliano-go/rebar-mcp
pip install -e rebar-mcp

cd rebar
python3 run_suites.py        # every suite, each with its own data root
```

Serve it:

```bash
REBAR_API_KEY=something bash tool_system/launch_rebar.sh    # port 8791
```

Turn on the repair network:

```bash
REBAR_DECODER=1 REBAR_INTENT_CKPT=/path/to/rebar8_intent_v3d.pt \
  bash tool_system/launch_rebar.sh
```

Use an interpreter with torch. A torch-less one silently degrades to rules only,
which reads as a quality regression rather than a missing dependency.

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
| Parameters | 3,079,826 shipped (3,096,340 with the optional index columns) |
| Vocabulary | 260: bytes 0 to 255, EOT 256, BOS 257, EOS 258, PAD 259 |
| Width, depth | d = 128, 8 layers |
| Feed forward | 4x expansion, gated SiLU, no bias |
| Attention | window of 128 bytes with keys carried across 64 byte tiles |
| Experts | pooled mixture of experts, gate values stored beside the weights |
| Training | cross entropy over packed EOT delimited byte streams, sequence 1024 |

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
| `training/` | `train_intent.py`, `train_slot.py`, `intent_data.py` |
| `tool_system/grammar.py` | Finite state machines for constrained decode |
| `tool_system/intent_decoder.py` | The repair loop |
| `tool_system/*_test.py`, `model/*_test.py` | Regression suites |
| `tool_system/paraphrase_battery.py` | The frozen battery |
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
