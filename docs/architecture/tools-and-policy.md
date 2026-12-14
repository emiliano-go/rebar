# Tools and policy

Tools are capabilities with a contract. The registry declares what each tool holds and how it may be addressed; routing, validation, and policy all read that contract, so a new tool is one JSON entry plus its archive file, with zero engine code. This page states the contract as the validator enforces it today; the full key-by-key reference is `tool_system/TOOL_API.md` in the repo.

## The registry contract

`tools_registry.json` declares, per tool:

| Key | Rule (enforced by `validate_tool`) |
|---|---|
| `name` | Unique across tools. |
| `keywords` | Non-empty, matched on word boundaries; **unique across all tools**: a collision is refused at registration with the clash list naming the owning tools. |
| `archive` | Filename inside each user's workspace; unique per tool; auto-provisioned empty. |
| `actions` | Subset of `create`, `edit`, `delete`, `query`; anything else abstains `action_not_allowed`. |
| `id_prefix` | Record id prefix (`w` gives `w1`, `w2`, ...); unique per tool. |
| `fields` | Field name to type; non-empty; at most one field of each type; the single `keyword` field is the name field and must be called `item` or `title`. |

Optional keys: `strong_keywords` (signature words, weighted in routing; see [Router](router.md)), `nouns` (`specific` identify and title records, `generic` alone never identify), `hard_fields` (an explicit mismatch excludes a record), `confirm_create`, `locked`, `totem_mirror`, and facts-style advanced keys (`unique_topic`, `secret_scan`, `name_field`).

Field types and their extraction: `keyword` (filled from specific nouns, never regex-extracted), `date` (dd/mm/yy, relative words resolved against the base date), `time` (day-part filters), `money` (aggregates sum it), `person`, `place`, `number`, `boolean`. Two generated lists gate creation: `REQ_FIELDS` (a create refuses without one) and hard fields (never inferred from prose). The rendered contract for every shipped tool is the [Tool reference](../reference/tools.md).

## Registration is a validated, reversible mutation

`register_tool(spec)` (`core_py/registry_api.py`) never raises to chat or MCP callers; refusals return `{"status": "abstain", ...}` with an `errors` list naming every violated rule, and leave the registry and data directories exactly as they were:

1. **Admin gate.** The shared registry is cross-user state, so the policy must grant `{"kind": "admin", "action": "register_tool", "mutation": true}`. Denied means `access_denied`, returned, not raised.
2. **Injected registries are read-only.** An instance running a bench registry refuses registration outright (`no_tool`).
3. **Uniqueness checks** for name, id prefix, and archive, plus the keyword-collision refusal above.
4. **Provisional archive.** The (empty) archive file is created first so validation can check existence, and removed again if validation refuses: a rejected spec leaves nothing behind.
5. **Commit.** The spec appends to the registry, the registry file is saved, `journal_registry.jsonl` records the change, and the `on_register` hook fires.

`unregister_tool` removes only the definition: the user's archive and journals stay on disk untouched, so re-registering the same name picks the records up again. Locked tools (the shipped `facts`) refuse unregistration. From chat, the same flow exists in prose ("create a tool called workouts with keywords ... and nouns ..."), behind a pending-confirm; records are only created when a request names one of the tool's specific nouns.

## Confirm gates and creation rules

- Every create needs a name candidate in noun position (the novel-noun rule, `routing.py`) or a registry or learned noun.
- Every mutation requires a bare confirm ("yes"). "Wait" never confirms. Destructive results come back `pending_confirm`; the confirming turn is the next message.
- Learned nouns enter `learn.json` when the user confirms a novel create, and route from then on (still losing ties to registry nouns).
- Unicode is first-class: novel scan, create capture, and person patterns accept UTF-8, and values store byte-exact.

## Policy in code: harness access control

Two different things are both called policy, and they plug in at the same seam (`REBAR_POLICY='module:factory'`, loaded by `core_py/rebar_access.py`, wrapped fail-closed by `SafePolicy`: any exception, `None`, or malformed return denies, and denials log to stderr):

1. **Engine access policy** (`AccessPolicy.allowed(user, req)`): gates mutations, registration, and other privileged operations per user. The shipped factory is `capability_policy()` in `rebartools.rebar_access`. Servers construct controllers with `policy=load_policy()`; embedding passes its own or `None` (open, with workspace isolation as the boundary).
2. **Catalogue argument policy** (`tool_system/mcp_client.py:allowed`): when a harness sends foreign tools with the turn, this decides which of them rebar may touch at all:
   - `allow is None` (nothing configured) means **reads only** (`_reads_only`: name, description, and argument schema must all say the function changes nothing, so a reader-shaped name cannot hide a write).
   - The shipped default list is read-shaped fnmatch patterns (`*_read*`, `*_list*`, `*_search*`, `*_get*`, `get_*`, `*_find*`, `*_stat*`, `*_info*`, `*_status*`, `*_describe*`, `*_output*`, `*_view*`, `*_show*`, `*_lookup*`, `*_query*`), held in code so a fresh clone gets exactly the reviewed list; widened by harmless functions whose name and description carry no verb of change.
   - An explicit list is obeyed literally (`["*"]` permits everything, `[]` permits nothing: a configured deny, never a fallback to allow-all). `REBAR_MCP_ALLOW` or the `mcp_allow` setting replaces the list wholesale.
   - `harmless` declarations (`REBAR_MCP_HARMLESS` or `mcp_harmless`) name functions the operator declares read-only outright; separate from `allow` because it is a claim about behaviour, not a grant.

When the policy hides a tool, that fact is visible in the turn result rather than the catalogue silently shrinking. Registration of harness tools is also fingerprint-pinned when rebar acts as the MCP client (see [Integrating a harness](../workflows/harness-integration.md)).

## Workspace isolation

One `ToolCtl(user, data)` instance serves one user: the engine resolves `<data_root>/users/<user>` and never crosses between users, and the user id comes from the server side (API `REBAR_CHAT_USER`, MCP `user` argument, validated against `[a-z0-9_-]{1,64}` so a traversal cannot escape the workspace join). The HTTP surface additionally requires a Bearer key when `REBAR_API_KEY` is set (empty accepts all, with loopback bind as the protection), and bounds turns: request timeout, in-flight cap, body cap, and per-minute rate limiting.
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

`_reads_only` requires the name, the description, and the argument schema to all say the function changes nothing (no mutating verbs in the words, no schema that declares writes). That is why a `wait` tool is reachable without being named, while a reader-shaped name cannot hide a write behind a `sql` argument: the screen inspects the arguments, not just the label. `REBAR_MCP_HARMLESS` exists for the honest remainder: a genuinely read-only function whose arguments are write-shaped by vocabulary, declared harmless by the operator instead of opening the catalogue.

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
ctl.handle("confirm")
ctl.unregister_tool("workouts")                     # definition removed; workouts.json stays
```

Refusal example, keyword collision: registering a second tool with keyword `training` returns `abstain/no_tool` with `errors` naming the clash and its owner, and leaves no archive file behind. Policy refusal example: without the admin grant, the same call returns `access_denied` before validation runs.
