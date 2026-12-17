# TOOL API, growing the REBAR model at runtime

The tool layer is a generic controller: every tool is **one JSON entry in
`tools_registry.json` plus one archive file**. Zero engine code per tool.
This document is the complete contract for writing a tool spec, having
the engine validate it, and using it, from chat, from the OpenAI-compatible
chat endpoint, or from MCP.

    Location:   tool_system/TOOL_API.md   (this file)
    Engine:     tool_system/rebartools/tool_ctl.py  (validate_tool, register_tool)
    Registry:   tool_system/rebartools/tools_registry.json
    Data:       tool_data/users/<uid>/<archive>   (auto-provisioned, isolated)

---

## 1. The model in one paragraph

Tool **definitions** are shared, one registry file, every user routes on
the same tools. Tool **data** is isolated, each user's records live in
their own workspace and no request can cross users. Tool **behavior** is
inherited, not written: routing, CRUD, confirmation gates, journaling,
date resolution, and every abstention come from the engine. Registration
is a *validated mutation of engine state*: the executable contract
(`validate_tool`) plus the routing-safety rules refuse anything that
would degrade routing, and nothing lands on a refusal.

## 2. Quickstart, one sentence, one confirm

Say this to REBAR (chat endpoint or MCP `rebar_handle`):

    create a tool called workouts with keywords workout, training and nouns run, swim
    → pending_confirm  ... reply: confirm
    → Registered the workouts tool - keywords: workout, workouts, training, trainings; record nouns: run, swim.

Then use it immediately:

    add a run to my workouts        → creates record w1 (item: run)
    what workouts do i have        → lists them
    remove the run from my workouts → pending_confirm → confirm → gone
    remove the workouts tool        → pending_confirm → confirm → tool gone, records stay on disk

The nouns matter: **a record is only created when the request names one of
the tool's specific nouns** ("run", "swim"). Unmatched input abstains, 
the model never guesses what you meant. If you skip the nouns part, the
tool still registers, but creates will abstain until you re-register with
nouns (chat cannot edit a spec in place; programmatic registration can).

## 3. The registry entry, every key

### Required

| key           | type   | rules |
|---------------|--------|-------|
| `name`        | str    | unique; lowercase recommended; no spaces (chat converts them to `_`) |
| `keywords`    | [str]  | non-empty, lowercase; matched on **word boundaries** (`\b`), so `book` never routes `bookshelf`; each keyword must be unique **across all tools**, a collision is refused at registration with the clash list |
| `archive`     | str    | filename inside each user's workspace (e.g. `workouts.json`); unique per tool; auto-provisioned empty on registration and for every new user |
| `actions`     | [str]  | subset of `create, edit, delete, query`; requests that classify to an unlisted action abstain `action_not_allowed` |
| `id_prefix`   | str    | record id prefix (`w` → `w1`, `w2`, ...); unique per tool |
| `fields`      | object | field name → type (table below); non-empty; at most one field of each type; the single `keyword`-type field is the **name field** and must be called `item` or `title` |

### Optional

| key              | type   | semantics |
|------------------|--------|-----------|
| `strong_keywords`| [str]  | subset of `keywords`, counted twice in routing, tool-signature words that break noun ties |
| `nouns`          | object | `{"specific": [...], "generic": [...]}`; specific nouns identify records and title new ones; generic nouns alone never identify, resolution abstains `ambiguous` instead of acting |
| `hard_fields`    | [str]  | declared fields where an explicit mismatch *excludes* a record ("remove the 1:1 with Marta" must never touch Ana's) |
| `confirm_create` | bool   | put creates behind the confirmation gate too |
| `locked`         | bool   | refuse `unregister_tool` (the shipped `facts` tool is locked: it carries the Totem mirror) |
| `totem_mirror`   | bool   | advanced: mirror mutations into the harness memory store (see §9) |
| `unique_topic`, `secret_scan`, `name_field` |, | advanced, facts-style teach grammar (see §9) |

### Field types

| type      | extraction | engine use |
|-----------|------------|------------|
| `keyword` | never regex-extracted, filled from specific nouns (or "`<generic noun>` with `<person>`") | the name field; resolution matches nouns against it |
| `date`    | dd/mm/yy, "tomorrow", "next monday"… | relative dates resolve against `BASE_DATE`; at most one per tool |
| `time`    | "10:30", "3pm", "noon" | day-part filters (morning/afternoon/evening); at most one |
| `money`   | "30 dollars", "$12.50" | queries **sum** it; at most one |
| `person`  | capitalized name heuristics | hard-field resolution ("with Marta") |
| `place`   | preposition-based | resolution |
| `number`  | digits | resolution |
| `boolean` | yes/no, done/pending | resolution, edits |

## 4. What every tool inherits (never write these)

- **Routing**: keyword count on word boundaries; strong keywords count
  double; a tie between tools abstains `tool_ambiguous` with the
  candidate list (this is why keyword collisions are refused at
  registration).
- **Confirmation gate**: edits and deletes always pend, 
  `pending_confirm`, and only a *bare* "confirm" executes; anything else
  declines with zero mutation. Creates pend only if `confirm_create`.
- **Journal**: every mutation appends its full before/after state to
  `journal_<tool>.jsonl` in the user's workspace; registrations and
  removals append to `journal_registry.jsonl`.
- **Resolution**: unique match acts; ties or margin < 2 abstain
  `ambiguous` with candidates; zero matches abstain `nonexistent`; no
  identifying field means "all records" (queries list; destructive
  actions abstain).
- **Honesty**: unknown shapes, unattested subjects, and requests a tool
  does not declare all abstain with a reason, an abstention is an
  answer, not a failure.

## 5. Registration rules (exact refusal behavior)

`register_tool(spec)` refuses, leaving **nothing** behind, not even the
empty archive, when any of these hold. Refusals carry an `errors` list:

1. every `validate_tool` contract rule (unknown field type, two keyword
   fields, misnamed name field, two date fields, missing archive
   directory, empty/mixed-case keywords, non-list nouns, strong keyword
   not in keywords, …)
2. `name` already exists
3. `id_prefix` already in use
4. `archive` filename already belongs to another tool
5. **any keyword already routes to another tool**, with the clash list
   and the owning tools named
6. the instance runs an injected bench registry (`registry=` was passed
   at construction, read-only by design)
7. `unregister_tool` additionally refuses unknown names and `locked` tools

On success the spec is appended to `tools_registry.json` (atomic
write), the running instance hot-updates (`ctl.tools` immediately), and
the archive is provisioned empty in the registering user's workspace.
Other users get the definition on their next session start, with their own
empty archive.

## 6. Programmatic API

### Python (`tool_ctl.ToolCtl`)

    ctl.register_tool(spec)      → {"status": "done", "tool": ..., "action": "register",
                                    "keywords": [...], "nouns": {...}, "archive": ...}
                                 → refusal: {"status": "abstain", "reason": "no_tool",
                                    "detail": "...", "errors": [...]}
    ctl.unregister_tool(name)    → {"status": "done", "action": "unregister",
                                    "archive": ..., "note": records stay on disk}
    ctl.reconcile_goal(tool, goal, confirm=False)
                                 → preview: pending_confirm + plan
                                 → confirm=True: done + verified + records
    ctl.tools                    → {name: spec}   (live, includes hot-registered tools)

Both take the instance lock; safe under concurrent HTTP turns.

A goal is the complete visible record set for one tool, as a list of objects
keyed by its `item` or `title` field. `reconcile_goal` reads the current
state, plans only the create/edit/delete operations needed, and re-reads the
archive after applying them. A preview stores the goal as the controller's
pending change, so `confirm`/`no` through chat work; `confirm=True` applies
immediately. Duplicate goal names, duplicate current names, unknown fields,
and tools that cannot perform a needed action are refused. The HTTP surface is
`POST /v1/rebar/reconcile` with `{"tool": ..., "goal": [...], "confirm": bool}`.

### MCP (`rebar_mcp.py`, tools exposed to the harness)

    rebar_register_tool(spec, user="default")    full spec, validated
    rebar_unregister_tool(name, user="default")  refuses locked tools
    rebar_status()                               engine state: tool count, Totem wiring, registry path
    rebar_list_tools()                           name, keywords, actions, archive, nouns
    rebar_handle(text, user="default")           the chat surface (§2)
    rebar_reconcile(tool, goal, confirm=False, user="default")
                                                 structured goal reconciliation

### Environment

    REBAR_REGISTRY_FILE   override the registry path (tests, isolated deployments)
    REBAR_DATA_ROOT       override the workspaces root
    REBAR_TOTEM=0/1       Totem mirroring off/on
    REBAR_TOTEM_PROJECT   Totem project root

## 7. Chat grammar (exact shapes)

    create a tool called <name> with keywords <k1, k2, ...> [and nouns <n1, n2, ...>]
    remove the <name> tool

Both pend behind the confirmation gate. Names and words are
lowercase-letters/digits/space (spaces become `_` in the name). Keywords
are auto-expanded with their regular plural (`workout` → `workout`,
`workouts`); words ending in `s` or `y` are left alone. Anything richer
than this shape, money/date fields, hard fields, strong keywords, is a
programmatic `rebar_register_tool` call.

## 8. Worked example

Spec (programmatic):

    {"name": "vinyl",
     "keywords": ["vinyl", "turntable", "lp"],
     "archive": "vinyl.json",
     "actions": ["create", "edit", "delete", "query"],
     "id_prefix": "vy",
     "fields": {"item": "keyword"},
     "nouns": {"specific": ["abbey", "darkside", "heroin"],
               "generic": ["record"]}}

Conversation, exactly as the engine answers:

    add abbey to my vinyl            → done, create, {id: "vy1", item: "abbey"}
    what vinyl do i have             → done, query, [{id: "vy1", item: "abbey"}]
    remove abbey from my vinyl       → pending_confirm → confirm → done, delete
    remove the vinyl tool            → pending_confirm → confirm → unregistered;
                                       vinyl.json + journal stay on disk

The same spec, tried a second time, is refused: "a tool named 'vinyl'
already exists". A spec whose keywords say `vinyl` while the shipped
`books` tool already owns `dune`, is refused with the clash list. The
engine's routing precision is protected by the registration rules
themselves.

## 9. Advanced keys (facts-style tools)

The shipped `facts` tool uses the full grammar: `"unique_topic": true`
(teach/supersede/forget on a topic), `"secret_scan": true` (refuse
credential-shaped values), `"totem_mirror": true` (mirror every mutation
into the harness memory store, with `user:<uid>` and `topic:<t>` tags),
`"name_field": "title"`, and `"locked": true` (chat cannot remove it).
These keys are documented here for completeness; reusing them outside a
memory tool is untested territory.

## 10. What registration cannot do (by doctrine)

- No new field extractors, no new question types, no custom code, a tool
  is data. New *behaviors* are engine work, not registry work.
- No keyword collisions, ever, routing stays 100% precise, which is the
  property the whole model is measured on.
- No cross-user data access, the uid comes from the server, never from
  message text.
- Chat cannot edit a spec in place, re-registering a name is refused;
  programmatic callers manage the registry file deliberately.

## 11. UI affordances (chat endpoint `message.ui`)

Every response from the OpenAI-compatible endpoint carries an optional
`ui` array alongside `content` (JSON body: `choices[0].message.ui`;
SSE: top-level `ui` on the first chunk). It is **redirect metadata** a
harness renders as buttons or source chips. The model derives it from
what it already knows, nothing is guessed, and every payload is a bare
command that replays through `handle()` like a typed message, so the
confirm gates and validators apply to button clicks exactly as they do
to typing.

| kind | when | fields | semantics |
|---|---|---|---|
| `button` | `pending_confirm` | `label, send, style=primary/muted` | Confirm / Decline, `send` is the bare `confirm` / `decline` the gate already consumes |
| `button` | abstain `ambiguous` | `label, send, style=choice` | one per candidate: `send` is **your original command narrowed by the candidate's date** (verified to resolve to exactly that record, which then hits its own confirm gate) |
| `button` | abstain `tool_ambiguous` | `label, send, style=choice` | "Use the X tool", `send` is the tied tool's name |
| `button` | abstain `no_tool` | `label, send, style=muted` | "Show me what you can do" → `help` |
| `cite` | docs-layer answer | `label, path, detail` | "what you're looking for is here": `path` is the full file path (resolved against the loaded archive), `label` its name |
| `cite` | facts from Totem (`source=totem`/`fact-rescue`) | `label, detail` | the answer cites the memory layer it came from |
| `hint` | decoder repaired the phrasing (`proposed_by`) | `label` | small provenance note for the repair |

Policy in one line: **cite whenever the answer has a source the user can
open (archive file, Totem mirror); offer a button whenever the model
knows the exact next command; stay silent otherwise.** Consumers that
ignore `ui` lose nothing, `content` remains the full markdown answer.
