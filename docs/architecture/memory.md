# Memory and records

Layer 1 is the source of truth: JSON record stores owned by tools,
immutable versioned documents in the organ archive, and the journal that
ties mutations to their before and after states. Everything above Layer 1
is derived and disposable; Layer 1 is backed up and exported.

## Records and the journal

- Each tool owns an archive file (`<tool>.json`) under the user's data
  root. One `ToolCtl` instance serves one user and never touches another
  user's directory.
- Every mutation journals before and after state to
  `journal_<tool>` before it is applied, so a bad write can be read back
  and rolled back with one operation.
- Deletes resolve the target record first and refuse true ambiguity; a
  delete answer names what was removed, including for documents ("Say
  what the forget took with it" is a tested behaviour, not a courtesy).
- Exports are copies that can be put back: the export path writes a
  restorable snapshot, and restore is a first-class operation.

## Corrections are edges, not overwrites

A corrected fact keeps the value it replaced. The store records both
values with the correction as an edge between them, so reads can answer
"what did it believe on a day" as well as "what does it believe now", and
the two reads agree by construction. Dating is by when a fact became
true, not by when it was typed.

## The four memory systems

Memory is split into systems that write to one store but stay
distinguishable, and each system is gated by a suite that measures it
instead of asserting it:

| System | Holds | Proven by |
|---|---|---|
| Facts | Personal ground truth (`remember that my <topic> is <value>`); possessive questions answered here first | `facts_recall_test`, `memory_contract_test` |
| Documentary | Stored sections with anchors; a document's header is stored in the codec the document is stored in | `ingest_test`, mirror suites |
| Procedural | Learned nouns and routines the user confirmed (`learn.json`, routines store) | `procedural_memory_test` |
| Episodic (journal) | Decoder encounters and decision traces, stampable "since last run" | capture suites, trace suites |

Facts mirror to a private Totem store (`~/.rebar/memory/.totem/totem.db`)
only when `REBAR_TOTEM=1`, never into a coding agent's engineering memory;
the mirror has its own project setting (`REBAR_TOTEM_PROJECT`) so the two
memory systems cannot contaminate each other.

## The Songe loop, in its current state

Capture journals every decoder encounter (opt-in, `REBAR_CAPTURE`), which
is the record half of the learning loop. Promotion from journal to
training data is gated: pairs are verified through the model before
emission, and the doorman is the arbiter of what counts as a canonical
command (see [Training](training.md)). The loop is deliberately not
self-running: a journal row becomes training data only through the gated
export, and the limits page states plainly which parts are switched off.
