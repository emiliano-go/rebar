# Tools and policy

Tools are capabilities with a contract. The registry declares what each tool holds and how it may be addressed; routing, validation, and policy all read that contract, so a new tool is one JSON entry (its archive name is auto-provisioned as an empty `<tool>.json` marker per user at registration and at controller startup, while the records live in the workspace SQLite store), with zero engine code. This page states the contract as the validator enforces it today; the full key-by-key reference is `tool_system/TOOL_API.md` in the repo.

## The registry contract

`tools_registry.json` (owned by the rebar-mcp repository, which holds the tools and the server that runs them) declares, per tool:

| Key | Rule (validator plus registration checks) |
|---|---|
| `name` | Unique across tools. |
| `keywords` | Non-empty, matched on word boundaries; **unique across all tools**: a collision is refused at registration with the clash list naming the owning tools. |
| `archive` | Filename inside each user's workspace; unique per tool; auto-provisioned empty. |
| `actions` | Subset of `create`, `edit`, `delete`, `query`; anything else abstains `action_not_allowed`. |
| `id_prefix` | Record id prefix (`w` gives `w1`, `w2`, ...); unique per tool. |
| `fields` | Field name to type; non-empty; at most one **unanchored** field of each type (anchored fields like `number@base` are exempt); the single `keyword` field is the name field and must be called `item` or `title`. |

Optional keys: `strong_keywords` (signature words, weighted in routing; see [Router](router.md)), `hard_fields` (an explicit mismatch excludes a record; extracted generically, enforced at resolve time), `confirm_create`, `locked`, `totem_mirror`, `required` (fields a create must state), `person_fields` (fields holding a person's name, used for snapping), `surname_after_noun` (a create keeps "First Last"), `on_hand` (a list tool can answer "how many do I have": label, preposition, quantity fields), and the advanced keys (`unique_topic`, `set_like`, `secret_scan`). There is no spec `name_field` key: the name field is derived as the `keyword` field named `item`, else `title`. `nouns` is **required**, with `specific` and `generic` lists: specific nouns identify records and title new ones, generic nouns alone never identify (resolution abstains `ambiguous` instead of acting).

Field types and their extraction: `keyword` (filled from specific nouns, never regex-extracted), `date` (dd/mm/yy, relative words resolved against the base date), `time` (day-part filters), `money` (aggregates sum it), `person`, `place`, `number`, `boolean`, plus `value` and `source`. Two generated lists gate creation: `REQ_FIELDS` (each tool's `required` declaration, carried through `tool_system/fixtures/vocab.json`; e.g. expenses `amount`, meetings `date`+`time`, meds `time`; a create refuses without one) and hard fields (extracted generically, enforced at resolve time, never inferred at create). The rendered contract for every shipped tool is the [Tool reference](../reference/tools.md).

## Registration is a validated, reversible mutation

`register_tool(spec)` (`core_py/registry_api.py`) returns refusal dicts for validation and policy failures (missing keys short-circuit validation, a provisional archive that cannot be written becomes a validation error, and malformed spec types can still raise inside validation); refusals return `{"status": "abstain", ...}` with an `errors` list naming every violated rule, and leave the registry and data directories exactly as they were:

1. **Admin gate (after the injected-registry check).** An instance running a bench registry refuses outright (`no_tool`) before any policy question. The shared registry is cross-user state, so the policy must then grant `{"kind": "admin", "tool": "admin", "action": "register_tool", "mutation": true, "spec": ...}`. Denied means `access_denied`, returned, not raised.
2. **Uniqueness and collision checks.** Name, archive, and id-prefix uniqueness plus the keyword-collision refusal run here.
3. **Provisional archive.** When pre-validation found no errors and the archive file does not exist yet, an empty archive is created provisionally so validation can check existence; on refusal that provisional file is removed (a pre-existing file is never removed), so a rejected spec leaves nothing behind.
4. **Commit.** The spec appends to the registry, the registry file is saved, `journal_registry.jsonl` records the change, and the `on_register` hook fires.

`unregister_tool` removes only the definition: the user's archive and journals stay on disk untouched, so re-registering the same name picks the records up again. It runs the same injected-registry refusal and admin gate first, an unregistered name returns `no_tool`, and locked tools (the shipped `facts`) refuse unregistration. From chat, the same flow exists in prose ("create a tool called workouts with keywords ... and nouns ..."), behind a pending-confirm; records are only created when a request names one of the tool's specific nouns.

## Confirm gates and creation rules

- A create must be named: a registry or learned specific noun, a meaningful generic noun, a `who`, a taught phrasing, or the unique-topic teach grammar can each supply the name; the novel-noun scan (`routing.py`) is the last resort.
- Gated mutations require a bare confirm ("yes"): creates only when the tool sets `confirm_create`, plus edits, deletes, registrations, and jobs. Ordinary creates without `confirm_create` execute immediately. "Wait" never confirms. Destructive results come back `pending_confirm`; the confirming turn is the next message.
- Learned nouns enter `learn.json` when the user confirms a novel create, and route from then on (still losing ties to registry nouns).
- Unicode is first-class: novel scan, create capture, and person patterns accept UTF-8 (person pattern is Latin-range based), and values round-trip byte-exact (record files use `json.dump` default ASCII escaping on disk).

## Policy in code: harness access control

Two different things are both called policy, and they do **not** plug in at the same seam. Engine access policy loads from `REBAR_POLICY='module:factory'` (`core_py/rebar_access.py`), wrapped fail-closed by `SafePolicy` (exceptions, `None`, and malformed returns deny and log; a bare `True` return is explicitly allowed). Catalogue argument policy (item 2 below) reads env/settings directly with no `SafePolicy` wrapper:

1. **Engine access policy** (`AccessPolicy.allowed(user, req)`): gates mutations, registration, and other privileged operations per user. The shipped factory is `capability_policy()` in `rebartools.rebar_access`. Servers construct controllers with `policy=load_policy()`; embedding passes its own or `None` (open, with workspace isolation as the boundary). A declarative rule may also carry `"paths"`: a request that names a filesystem path (docs ingest, database connect, code review, a scheduled docs digest) must resolve inside one of that user's roots, and a path request with no root is denied. Roots are absolute directories compared after `realpath`, so a symlink cannot walk out; an explicit empty list is a deliberate deny-all.

   The check is repeated where a stored path is used: a connected database's manifest entry is authorised again on every query, an imported standing job's target again when it runs, and a code lane's target before it opens it. What `realpath` cannot see is a bind mount (a directory mounted under a root from elsewhere), and a check followed by a plain `open` leaves a small swap window; downloaded exports use `O_NOFOLLOW` and HTTP attachments are copied while hashing, but direct path reads remain check-then-open.

   Across the MCP boundary the policy travels as data, not as an object: `AccessPolicy.to_spec()` describes it, `policy_from_spec()` rebuilds it in the tool server, and a client may instead send `{"rules": ...}`, `{"file": path}` or `{"module": ..., "factory": ...}`. A policy with no spec form is refused unless `REBAR_POLICY`/`REBAR_POLICY_FILE` lets the server load it itself - it is never silently dropped. Hooks are callables too and load in the server from `REBAR_HOOKS`; `on_event`/`on_token` stay local observers of the client process, and the returned turn result does not depend on them.

2. **Catalogue argument policy** (`tool_system/mcp_client.py:allowed`): when a harness sends foreign tools with the turn, this decides which of them rebar may touch at all:
   - `allow is None` (direct callers only; `read_allow()` never returns `None`) means **reads only** via `_reads_only`, which screens the name and description words for mutating or sensitive verbs and inspects the required argument schema for write-shaped parameters. `_harmless` is the wider screen (it does not require a read word), and it only widens the shipped default list; a `DEFAULT_ALLOW` pattern match admits a function regardless of its schema.
   - The shipped default list is read-shaped fnmatch patterns (`*_read*`, `*_list*`, `*_search*`, `*_get*`, `get_*`, `*_find*`, `*_stat*`, `*_info*`, `*_status*`, `*_describe*`, `*_output*`, `*_view*`, `*_show*`, `*_lookup*`, `*_query*`), held in code so a fresh clone gets exactly the reviewed list; widened by harmless functions whose name and description carry no verb of change.
   - An explicit list is obeyed literally (`["*"]` permits everything; an empty-after-strip settings list permits nothing, a configured deny), with operator `harmless` declarations still admitted on top. An empty `REBAR_MCP_ALLOW` env value is ignored (falls through to settings/defaults). `REBAR_MCP_ALLOW` or the `mcp_allow` setting replaces the list wholesale.
   - `harmless` declarations (`REBAR_MCP_HARMLESS` or `mcp_harmless`) name functions the operator declares read-only outright; separate from `allow` because it is a claim about behaviour, not a grant.

Hiding is mostly silent by design: the trace reports the filtered offered count rather than naming hidden tools, so operators should treat the count, not a list, as the signal. Fingerprints in the MCP host only diff and cache catalogue entries across connects (added/removed/changed); a changed spec is accepted and re-prepared, not refused (see [Integrating a harness](../setup/harness-integration.md)).

## Workspace isolation

One `ToolCtl(user, data)` instance serves one user: the engine resolves `<data_root>/users/<user>` and never crosses between users, and the user id comes from the server side (API `REBAR_CHAT_USER`, MCP `user` argument). The id is one path component and is validated by the engine itself (`user_dir_name`: no separators, no `..`, no drive), not only by the MCP controller. The HTTP surface requires a Bearer key whenever `REBAR_API_KEY` or `REBAR_API_KEYS` is configured; with neither, callers are refused unless `REBAR_ALLOW_ANONYMOUS=1` asks for single-user local mode (loopback alone is not an identity, because a tunnel also arrives from loopback). In a multi-tenant deployment (`REBAR_API_KEYS`) with no policy file, each user's path-bearing tools are confined to that user's workspace by default. Turns are bounded by request timeout, in-flight cap, body cap, and per-minute rate limiting.
## Reference: registration rollback as code

```python
# core_py/registry_api.py:_register_tool_locked (trimmed)
ap = os.path.join(self.data, spec.get("archive", ""))
made = False
if not errs and not os.path.exists(ap):
    json.dump([], open(ap, "w")); made = True      # provisional, removed on refusal
errs += validate_tool(spec, self.data)
if errs:
    if made:
        os.remove(ap)
    return {"status": "abstain", "reason": "no_tool",
            "detail": "; ".join(errs), "errors": errs}
self.registry["tools"].append(spec)
self._save_registry()
self._journal_registry("register", spec)
```

## Reference: the argument policy decision (`allowed`)

```python
# tool_system/mcp_client.py:allowed (trimmed)
if allow is None:
    return [t for t in tools if _reads_only(_fn(t))]     # nothing configured: reads only
pats = [a.strip() for a in allow if isinstance(a, str) and a.strip()]
if not pats:
    return []                                            # configured deny-all, deliberate
widen = tuple(pats) == tuple(DEFAULT_ALLOW)
return [t for t in tools
        if any(fnmatch.fnmatchcase(_fn(t)["name"], p) for p in pats)
        or (widen and _harmless(_fn(t)))
        or any(fnmatch.fnmatchcase(_fn(t)["name"], d) for d in declare)]
```

`_reads_only` requires the name and the argument schema to say the function changes nothing (no mutating verbs in the name, no schema that declares writes), and screens the description with prose-ambiguous verbs filtered: `grant`, `commit`, `touch`, `set` and `clear` count in a tool's *name* (`git_commit`, `set_value`) but not as ordinary prose in its description ("commit log", "grants access", "touches the graph"). Strong verbs (`write`, `delete`, `submit`, `replace`, ...) are still screened everywhere, and a destructive word in any field stays destructive. That is why a `wait` tool is reachable without being named, while a reader-shaped name cannot hide a write behind a `sql` argument: the screen inspects the arguments, not just the label. `REBAR_MCP_HARMLESS` exists for the honest remainder: a genuinely read-only function whose arguments are write-shaped by vocabulary, declared harmless by the operator instead of opening the catalogue.

## Worked registration

```python
spec = {"name": "workouts", "keywords": ["workout", "training"],
        "archive": "workouts.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "w", "fields": {"item": "keyword", "date": "date"},
        "nouns": {"specific": ["run", "swim"], "generic": ["session"]}}
ctl.register_tool(spec)
# -> {"status": "done", "tool": "workouts", "action": "register",
#     "keywords": [...], "nouns": {...}, "archive": "workouts.json"}
ctl.handle("add a run to my workouts on friday")     # pending_confirm or created per gates
ctl.unregister_tool("workouts")                     # definition removed; workouts.json stays
```

Refusal example, keyword collision: registering a second tool with keyword `training` returns `abstain/no_tool` with `errors` naming the clash and its owner, and leaves no archive file behind. Policy refusal example: without the admin grant, the same call returns `access_denied` before validation runs.

## Multi-valued fields and canonical surfaces

A call can name the same slot more than once ("from Boston to New York",
"rated 4 and 5 stars"). Dropping all but the first silently loses an argument
the caller supplied. A spec may therefore declare `multi_fields`: for those
fields `extract` re-runs the same typed reader (anchor, unit, date/time,
person) over the remainder of the text and keeps every distinct value in
statement order, joined with `", "`. Only a declared field participates, and
each extra value must come from that field's own reader - never "every number
in the sentence" - so an unrelated figure cannot be pulled into a slot.

`_canonicalize_fields` then gives each string value one canonical surface:
the spelling this tool's archive already uses for the same entity (compared
by a casefolded, punctuation-folded key) wins, so a later record says
"New York" the way the first one did. Values are never rewritten beyond that
alias: "the united states" and "united states" stay different strings,
because a caller may have meant each. The normalization is lexical and
archive-local; there is no gazetteer, so a synonym the archive has never seen
("NYC" for "New York") is not resolved. Measured on SNIPS validate and the
BFCL official protocol, both mechanisms are neutral (no rung moved): the
remaining SNIPS slot misses are values the extractor never proposed, not
extra values it dropped.
