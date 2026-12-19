# Memory and records

Layer 1 is the source of truth: the SQLite record store owned by the tools, immutable versioned documents in the organ archive, and the journals that tie mutations and decoder encounters to their before and after states. Everything above Layer 1 is derived and disposable; Layer 1 is exported, backed up, and restorable.

## Records and journals

- Each tool's records live in the user's workspace SQLite store (`<data_root>/users/<user>/rebar.db`, WAL). The registry still declares an `archive` name per tool (for example `shopping.json`): it keys the archive and names the empty marker file the engine provisions at startup, and records are never written to that file. One `ToolCtl` serves one user; the user id comes from the server side, never from message text, so no request can switch users.
- Record CRUD (create/edit/delete through the record tools) journals before and after state to `journal_<tool>.jsonl` in the workspace; docs ingest/forget and database connects do not journal there (registry mutations journal separately, below). Registry mutations journal separately to `journal_registry.jsonl` (register and unregister, with the full spec), so the tool set itself has an audit trail.
- Deletes resolve the target record first and refuse true ambiguity. A delete answer names what was removed; for documents, forget paths name the document taken (both are gated behaviours, not courtesies).
- List answers offer CSV/XLSX downloads written under `exports/` in the data root and served basename-only by the API (a caller-supplied path can never escape the directory); memory export/import is a separate JSON payload served by the memory routes, not an `exports/` snapshot.

## Facts, teaching, and corrections

The facts tool is personal ground truth. Teaching works in the user's own words: leads such as `remember that`, `note that`, and possessive forms (`my sister is...`) all name a fact, and a stated start date (`... since 2020`) splits off as an edge of the record rather than part of the value. A matching taught fact pre-empts the document archive for possessive questions; untaught possessive fact-mode misses can hand off to documents, so the archive is last resort for possessives, not unreachable.

A corrected fact keeps the value it replaced: the local store keeps the replaced (`was`) values alongside current ones; a believed-on-a-day read returns the last replaced value rather than an arbitrary as-of reconstruction, and the two reads agree by construction. When a corrected question is asked again, the answer says which lesson it is going by (exact wording versus subject-level), wherever it was answered from, including paths that never reach the router.

Facts mirror to a private Totem store only when `REBAR_TOTEM` is exactly `1` (the HTTP and MCP servers set it by default for their process; embedding does not). The mirror lives under `~/.rebar/memory` by default (the `.totem/totem.db` store inside the project root), overridable with `REBAR_TOTEM_PROJECT`, never in a coding agent's engineering memory, so the two memory systems cannot contaminate each other. The shipped `facts` tool is `locked`: it cannot be unregistered, because it carries the mirror.

## The four memory systems

Memory writes to one store but stays distinguishable per system, and each system is gated by a suite that measures it:

| System | Holds | Proven by |
|---|---|---|
| Facts | Taught personal facts with correction edges | `facts_recall_test`, `memory_contract_test` |
| Documentary | Stored sections with anchors; a document header is stored in the codec the document is stored in | `ingest_test`, documentary mirror suites |
| Procedural | Learned nouns, label verdicts, routines: habits that need repeated evidence (a routine needs three consistent filings; a contradiction suspends the habit) | `procedural_memory_test` |
| Episodic | The capture journal: decoder encounters with verdicts, stampable since last run | `capture_test`, trace suites |

## Memory imprint: the distillation between a turn and a memory

The four systems each keep what they are handed: a fact when it is taught, an
episode when a record changes, a section when a document is ingested. None of
them reads an ordinary conversation and keeps the durable claim inside it, so
"I prefer dark mode" or "actually the wifi is net9" lived only in the
twenty-turn session window. The imprint is that missing step:
[`core_py/memory_imprint.py`](../../core_py/memory_imprint.py) extracts durable
claims from turns and documents and consolidates them into an owner-scoped
store.

- **What it keeps.** Four classes, each with a key and a value: a fact
  (`my wifi is net9`), a preference (`preference:mode`), an episode (a dated
  event) and a procedure (a step list). A claim, not the turn: the
  conversation is already stored by `session_context`, and an imprint is what
  survives it.
- **Provenance.** Every entry carries the session turn or the document
  section (file, section, byte anchor, digest) that asserted it; a merge keeps
  both sources.
- **Consolidation.** The same key and value merge (hits, provenance); a newer
  value supersedes the old one, which keeps its value and validity window; two
  undated values stay active and flagged as a conflict, and retrieval refuses
  to choose between them. Keys are canonicalised before comparison (case,
  plurality and a trailing qualifier such as `wifi network` vs `wifi`), while a
  head that names an entity on its own keeps its qualifier (`home network` is
  not `home`); a legacy key is migrated on first touch with the old spelling
  kept as an alias.
- **Salience.** Importance is a kind prior plus evidence; every read applies a
  half-life (<!--m:memory.imprint.episode_half_life_days-->30<!--/m--> days for an episode, <!--m:memory.imprint.fact_half_life_days-->180<!--/m--> for a fact). An entry that decays
  below the floor is tombstoned with the reason, then pruned after the
  retention window. An explicitly taught or corrected entry is pinned.
  Maintenance does not wait for a write: `sleep(owner)` runs one bounded pass
  on an idle store, and its default dry run reports the decay and proposals
  without saving anything (`apply=True` performs the maintenance a write would).
- **Privacy.** A sentence naming a password, key, token, card or social
  security number is dropped before extraction, and the value is never
  stored, hashed or echoed. Reads filter by owner; `forget` never crosses it.
  A correction that yields no claim is recorded as a bounded owner-scoped
  event instead of vanishing, with an excerpt only when it carried no
  credential.
- **Bounded.** At most <!--m:memory.imprint.new_claims_per_turn-->8<!--/m--> new claims per turn, <!--m:memory.imprint.claims_per_document-->40<!--/m--> per document and <!--m:memory.imprint.live_entries-->2,000<!--/m--> live
  entries per owner; a document is imprinted once per content digest, so a
  re-read is one lookup.

Automatic writing is on by default; `REBAR_IMPRINT=0` opts out, and nothing is
written while it is off. The rebar API imprints a recorded turn,
`reason_context.collect` imprints documents it reads and adds imprints to the
envelope as `imprint:<id>` items, and the rebar-mcp docs ingest imprints the
sections it just stored. The store is
`REBAR_IMPRINT_STORE` (a file shared by owners, filtered on read, or a directory
of per-owner files), else the owner's workspace under the data root.

The manual path is the command line, and that is the whole surface on purpose:

    python core_py/memory_imprint.py inspect --user U --query wifi
    python core_py/memory_imprint.py forget  --user U wifi
    python core_py/memory_imprint.py sleep   --user U          # dry run
    python core_py/memory_imprint.py sleep   --user U --apply  # maintain
    python core_py/memory_imprint.py stats   --user U

`tool_system/memory_imprint_test.py` pins the contract and
`tool_system/memory_imprint_bench.py` measures it against keeping raw turns.

## Capture: the recording half of the loop

`core_py/capture.py` journals every decoder encounter that reaches the fallback: the user's words, the doorman's abstain reason, the verdict, and optionally the proposal and replay result. One JSONL row per event, append-only, written through a helper that never breaks a turn over a journal write (a torn last line is skipped on read, not fatal).

Recording is **opt-in per deployment**: `REBAR_CAPTURE` names the file, and unset means no rows. A capture file is training data about the user, so it is never a side effect of answering a question. Verdicts are a closed set (`accepted`, `rejected`, `copy_rejected`, `no_proposal`, `contract_rejected`, `name_disagreement`, `cross_tool`); an unknown verdict raises at record time, and a test pins the engine's literals to the tuple so the two cannot drift apart. Rows carry a timestamp and optionally the user id (who, never what: consolidation counts distinct people).

Export turns captures into training rows shaped `{"text", "target"}`, accepted repairs only, deduped on `(text, target)`: `python core_py/capture.py export out.jsonl` (accepted repairs only, deduped on lowercased `(text, target)`), with `report` for what was captured. Rejected rows are evidence too, but training on them would teach abstention on phrasings where abstention is already the behaviour; the loop deliberately trains only on accepted repairs. Promotion from rows to a serving checkpoint is the distill gate in [Training](training.md).
## Reference: capture rows

Accepted repair (the shape `export` consumes):

```json
{"ts": 1765723200.123, "text": "mark mlik as bought", "reason": "no_subject", "verdict": "accepted", "proposal": "mark milk as bought", "user": "emiliano"}
```

Copy-gate rejection (kept for reporting, excluded from training rows by default):

```json
{"ts": 1765723301.5, "text": "add zebra to my list", "reason": "no_value", "verdict": "copy_rejected", "proposal": "add zebra to my shopping list"}
```

A cross-tool refusal additionally carries `replay: {"status": "refused_pre_execution", "tool": "<claimed tool>"}`, recorded before any execution, which is what makes the pre-execution refusal auditable after the fact.

## Reference: journal locations

| File | Written by | Contents |
|---|---|---|
| `<data>/journal_<tool>.jsonl` | Every tool mutation | Before/after record state per mutation. |
| `<data>/journal_registry.jsonl` | `register_tool` / `unregister_tool` | Registry mutations with full specs. |
| `REBAR_CAPTURE` path (JSONL) | Decoder fallback encounters | One row per encounter (see above); opt-in. |
| `<data>/exports/` | List-answer downloads | CSV/XLSX files written when a list answer is downloaded, served basename-only. Memory export is a separate JSON payload, never a file here. |

## Reference: serving checkpoint resolution

```python
# tool_system/distill.py:serve() (trimmed to the resolution order).
# DEFAULT_CKPT is the shipped models/rebar-intent-v3d.pt when it exists, and
# organ/decoder.py:_ckpt() resolves the same three steps.
env = os.environ.get("REBAR_INTENT_CKPT", "").strip()
if env:
    return {"ckpt": env, "from": "env", "exists": os.path.exists(env)}
ck = str(pointer().get("ckpt") or "").strip()
if ck and os.path.exists(ck):
    return {"ckpt": ck, "from": "pointer", "exists": True}
return {"ckpt": DEFAULT_CKPT, "from": "default", "exists": os.path.exists(DEFAULT_CKPT)}
```

`promote(path)` writes the pointer as `{"ckpt", "previous", "since"}` and refuses nonexistent paths without touching the current pointer; `rollback()` writes the previous checkpoint back the same way. The pointer is the only promotion state: deleting it returns serving to the default (the shipped arm when present), and the environment variable, when set, overrides both, which is how benches pin an arm without mutating deployment state.
## Connected databases as stored Layer 1 state

Beyond files and records, a workspace can hold connected databases: `databases.json` in the workspace maps each name to its path plus, per table, the column roles guessed at connect time (dimension, measure, date). Connecting is a setup-time action by the harness or the user: SQLite paths are introspected, CSV paths are imported into generated SQLite files under `dbimports/` with sanitized column names, and roles are inferred from values (ISO dates are dates, all-numeric columns are measures). The manifest is the contract everything later reads: questions map only onto declared roles, connections open read-only (`mode=ro`, percent-quoted URIs), values bind as parameters, and write verbs are refused before parsing. The same manifest descriptors feed cross-source resolution (see [Consumer and resolution](consumer.md)), so a database connected for asking also participates, cited by label, in multihop walks. Removing the manifest entry disconnects by hand (there is no disconnect API, and the in-memory manifest loads once at controller construction, so external edits need a restart to be seen); the underlying database file is never mutated by rebar in the first place.
## Capture coverage and forget precisions

Rows are written on the paths that reach capture recording in the fallback: proposal acceptance, copy-gate rejection, low-confidence/no-proposal, near-name disagreement, and both cross-tool checks (pre-execution refusal and the post-replay recheck, the second carrying the replayed result's status and tool). Learned-repair replays, decoder-disabled and decoder-unavailable returns, decoder exceptions, and non-qualifying abstentions write **no** row, so absence of a row never proves a turn did not happen. Forget precision likewise splits: single-document forget names the document taken, whole-archive forget returns no document name.
