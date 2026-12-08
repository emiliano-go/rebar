<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="Rebar" width="380" height="152">
  </picture>
</p>

<p align="center">
  <b>A rules-first agent with a byte-level repair model.</b>
</p>

# REBAR

A deterministic rules layer routes, validates and stores. Fifteen record tools
hold the data. A 3,079,954 parameter byte-level network repairs only the
requests the rules cannot parse, and never answers in their place. 11.8 MB of
weights, CPU only, and every value written has to appear in the user's own
words.

The weights are one file on the [release
page](https://github.com/emiliano-go/rebar/releases/tag/v0.1.0):
`rebar-intent-v3d.pt`, 11.8 MB, MIT. `bash scripts/bootstrap.sh` installs it and
runs a demo.

## Design constraints

- **No accelerator, no per-token cost.** Inference runs on a laptop CPU, so the
  tenth question of the day costs what the first one did.
- **Records are files.** The store is JSON in a directory, readable with `ls`
  and editable with an editor. Nothing leaves the machine unless a configured
  tool reaches out.
- **A tool is a declaration.** Shops, medications and expense categories are
  entries in `tools_registry.json`; routing follows without retraining.
- **Learning is stored as records.** A fact carries the wording it came from and
  who stated it. Credential-shaped text is refused before storage.
- **Answers are records, not prose.** Every reply carries a status and, when a
  value was copied, where it came from.

State not carried in the weights:

- **Context is a store, not a window.** `how much did I spend on coffee this
  year` is a lookup over every logged expense, not a context limit.
- **Multi-step work is planned.** Plans compile, dispatch and report per step,
  with one status per step.
- **The loop is outside the model.** The network answers one step; the calling
  agent retries a refusal and keeps state in the store.

## Memory

Memory is written outside the weights, so a correction is an edit rather than a
fine tune:

| Mechanism | Holds | Source |
|---|---|---|
| Record store | Facts, items, expenses, schedules | Stated by the user, with provenance |
| `label_verdicts.json` | Whether a modifier names a separate line (`olive oil` beside `oil`) | One confirm or decline, reused afterwards |
| `phrasing.json` | Words a repair dropped where that repair was accepted | Repairs, without asking |
| `orgs/<org>/phrasing.json` | Value-free words an organisation agreed were phrasing | `rebar consolidate`, reviewed one word at a time |
| `routines.json` | Where a word gets filed, so a word the registry does not know still reaches its tool | Derived from records; the organisation half is written by `rebar consolidate` |
| Journal | Each decoder encounter and the verdict it earned | `REBAR_CAPTURE=journal.jsonl`, off by default |

Record-derived classes are computed at read time: a word the user's own records
use to name a kind counts as a material, so vocabulary comes from the data
rather than from a shipped list.

A routine is the only habit the engine applies, and it answers which tool, never
what a field says. Every field in the registry is a value the person states, so
filling one from repetition would be a guess about content; where a word has been
filed is not content, it is where it was put. Routing consults a routine only
after every keyword, noun and slip has failed, so a stated tool always wins, and
a routine needs three consistent filings with a contradicting newest filing
suspending it rather than being averaged away. A person's own filings answer
first; the organisation's answer only for words that person has never filed.

Precedence is records, then the person, then the organisation, then the sets in
code. There is no organisation layer unless `REBAR_ORG` or `org` in
`state.json` names one. `rebar consolidate --org NAME --scan` counts what
accepted repairs dropped across distinct users and writes proposals;
`--accept WORD` promotes one and `--revoke WORD` removes it. Entries carry
counts and contributing user ids, never request text, and an organisation word
that names a value inside one workspace is ignored in that workspace. Forgetting
is enforced on read: an organisation word unused for 180 days stops excusing
anything on the next turn, and `--scan` removes expired entries as housekeeping.

`rebar metrics` prints counts of what the workspace has learned: records per
tool, labels settled, phrasing words, learned nouns, organisation words,
expired organisation words, and journal rows by verdict. It counts what is on
disk and never copies request text into the report.

The decoder is judged on your own moments, not on a benchmark. `rebar check`
reads the journal, holds out up to three requests per distinct text and caps the
set at 24, replays each one in a throwaway copy of the workspace, and compares
the decision reached from the raw request with the decision reached from the
recorded proposal. Agreement is a win where the record says the proposal was
right, and a loss where the record says it was wrong and the new run repeats it.
Under five measurable moments the check refuses, because a gate that decides on
three moments is not a gate. Nothing is written to the records it judges.

Two related systems were prototyped, and both are recorded here rather than
shipped:

- **Sthiti-style fact neurons** (two neurons per fact, frozen base) were built
  and rejected for facts: 52 to 66 percent recall on unseen wording, against 100
  percent for a citable record. The negative-score threshold from that work is
  used in routing.
- **Songe loop.** The journal records each decoder encounter with its verdict.
  `distill rows` turns accepted repairs into training pairs, `rebar check`
  scores a candidate at the recorded moments, and `distill decide` promotes only
  if the candidate wins more moments than it loses and costs nothing in battery
  recall or precision. A promotion is one pointer file, and `distill rollback`
  returns to the previous checkpoint in one more write, so a checkpoint is never
  overwritten and a rollback cannot fail for want of a backup. The loop is wired
  end to end and tested against a synthetic journal; the training run itself
  waits for a journal with rows in it and a GPU.

## Quick start

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

The script creates a virtual environment, installs a CPU build of torch, fetches
the tools from GitHub and the arm from the release page, checks its sha256, and
runs a demo that repairs a misspelt request into a command. Most of the runtime
is the 200 MB torch download. Nothing is installed system-wide, and re-running
skips steps that already succeeded.

Then, in the same checkout:

```bash
.venv/bin/python scripts/demo.py "add mlik to my shopping list"
.venv/bin/python run_suites.py                    # every suite, own data root
REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python tool_system/rebar_api.py       # port 8791
```

Use an interpreter with torch. A torch-less interpreter runs rules only, without
reporting the missing dependency.

Step by step in [docs/QUICKSTART.md](docs/QUICKSTART.md). File format and
programmatic loading in [docs/MODEL.md](docs/MODEL.md).

## How to use this

Three entry points, one engine:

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

The pipeline's own JSON is in `message.content`, the decision trace in
`reasoning_content`, and `"stream": true` emits the trace as it happens.
`GET /v1/models` lists the model, `GET /v1/rebar/records` returns the store, and
an unset `REBAR_API_KEY` accepts any local request.

Details:

- **Your data is a directory.** Records live in `~/.rebar/data/users/<user>/`,
  one JSON file per tool. `REBAR_DATA_ROOT` moves the tree, `REBAR_CHAT_USER`
  selects the served user, and `settings.json` holds switches such as `auto_web`.
- **Teaching it about you is one sentence.** `remember my sister's birthday is
  14 march` stores a fact with its source. Text shaped like a credential is
  refused before storage. `REBAR_TOTEM=1` also mirrors facts into a local memory
  database.
- **A new tool is a declaration.** Add an entry to
  `rebartools/tools_registry.json` in `rebar-mcp`: keywords, actions, fields,
  nouns, validators. Nothing is retrained.
- **Nothing is silent.** Every reply carries a status, and when a value was
  copied, where from. The contract is
  [`tool_system/TOOL_API.md`](tool_system/TOOL_API.md).

## What a turn looks like

Output of `ToolCtl.handle`, one call per line:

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

Answers are records. A confirmation settles what `olive` means for every later
label built on it.

## How it is built

| | |
|---|---|
| Parameters | 3,079,954 measured from the released file, plus optional index columns when enabled |
| Vocabulary | 260: bytes 0 to 255, EOT 256, BOS 257, EOS 258, PAD 259 |
| Width, depth | d = 128, 8 layers |
| Feed forward | 4x expansion, gated SiLU, no bias |
| Attention | window of 128 bytes, keys carried across 64 byte tiles |
| Experts | pooled mixture of experts, gate values stored beside the weights |
| Training | cross entropy over packed EOT-delimited byte streams, sequence 1024 |

The released file is 129 tensors trained from scratch. Inference contains no
sampling: decode is argmax under the constrained grammar, so the same request
produces the same command.

Three design choices:

- **Bytes, not tokens.** Encoding cannot fail, so a name with diacritics, a line
  of code and an emoji all enter the model the same way, and no vocabulary can
  be missing a word.
- **No bias in the feed forward.** Every activation stays a function of the input
  direction, which keeps copy behaviour honest.
- **Trained gate values.** An arm can be rebalanced without retraining the trunk.

The repair loop, in order:

| Gate | Enforces |
|---|---|
| Abstain | The rules answer everything they can; the network never replaces them |
| Constrain | Decode runs under a finite state machine with strict UTF-8 continuation tracking, so malformed output is unrepresentable |
| Echo | Proposed values copy the user's words: numbers exact, words within edit distance 1 below six characters and 2 at or above |
| Replay | The proposal re-runs the pipeline: secret scan, validators, confirm gates, access rules, journaling |

Field filling is selection, not generation: a copy-only span tagger marks value
spans in the request and fields are filled from those spans, nearest anchor
first.

Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Measured

On this machine, 08/12/26, current tree. The frozen battery is 188 cases: 170
recall cases where the decoder must reach a target answer, 18 precision cases
where it must refuse to act.

| Gate | Result |
|---|---|
| Frozen battery, arm `v3d` | 159 of 170 recall, 18 of 18 precision |
| Regression suites | every suite in `run_suites.py` green: batteries, injection, access control, multiuser isolation, planning, documentation proof |
| Routed request | 0.7 ms, of which `route()` is 0.24 ms |
| Repair decode, cache miss | 190 ms median, CPU, 29 byte command |
| Repair decode, same request again | 2.5 ms, decoder result cache |
| Warm start | 1.4 s at boot, on a background thread |
| Rules layer RSS | 14.8 MB |
| Decoder RSS | 39 MB above a 518 MB PyTorch baseline |

External harnesses for BFCL v3, SNIPS and LongMemEval are in the tree. Run output
is kept in `research/`, since it moves with each data change.

## Limits

- Not a general assistant. It repairs refusals for a fixed family of personal
  tools.
- Action accuracy on external tool benchmarks is near a quarter of cases.
- Facts are single topic. Multi-hop questions are outside the design.
- Multi-user isolation exists and is tested, but this is not a tenancy system.
- This repository alone is not a working agent: the tools are in `rebar-mcp`.

## Repositories

| Repo | Contents |
|---|---|
| [rebar](https://github.com/emiliano-go/rebar) | This one: the network, the decoder, the grammars, the batteries |
| [rebar-mcp](https://github.com/emiliano-go/rebar-mcp) | The fifteen record tools, standard library only, no weights |
| [dsh-rebar](https://github.com/emiliano-go/dsh-rebar) | Harness fork with the chips, records drawer and trace view |

## Layout

| Path | Contents |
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
| `REBAR_DECODE_CACHE` | Decoder result cache entries, 512 by default, 0 disables |
| `REBAR_DATA_ROOT` | Where records live |
| `REBAR_TOTEM` | Mirror personal memory to a local Totem database |
| `REBAR_API_PORT`, `REBAR_API_KEY` | HTTP surface |

## Licence

MIT. See [LICENSE](LICENSE).
