# Tools and policy

Tools are capabilities with a contract. The registry declares what each
tool holds and how it may be addressed; routing, validation, and policy
all read that contract, so a new tool is data plus an implementation, not
a code change in the engine.

## The registry contract

`tools_registry.json` declares, per tool: name, archive filename, actions
(create, edit, delete, query), fields with types and anchored `value@slot`
patterns, nouns, and confirm-gate policy. Two generated lists decide what
a request must say before a record can exist:

- **Required fields** (`REQ_FIELDS`): a create refuses without one.
- **Hard fields**: fields where an explicit mismatch excludes a record;
  they are never inferred from prose.

Every tool also declares a contract level (where answers come from, in
`store`, `corpus`, or `compute` terms), a topics source (`stored` topics
are named by the titles the tool actually holds, so an invented topic
stays reachable for reading, correcting, and forgetting), and an evidence
requirement (what must accompany an answer before it counts as
supported). The rendered contract for every shipped tool is the
[Tool reference](../reference/tools.md).

Registrations are validated and never silently trusted: the contract is
checked by suite, including that a test cannot leak a tool into the
shipped registry.

## Confirm gates and creation rules

- Every create needs a name candidate in noun position (the novel-noun
  rule) or a registry or learned noun; novel items propose behind a
  pending-confirm instead of being created outright.
- Every mutation requires a bare confirm ("yes"). "Wait" never confirms.
- Learned nouns enter `learn.json` when the user confirms a novel create,
  and from then on route like registry nouns (still losing ties to them).
- Unicode is first-class: the novel scan, create capture, and person
  patterns accept UTF-8, and values such as `José` store byte-exact.

## Policy for tools rebar did not ship with

The harness can send a foreign tool catalogue with the request. Those
tools are judged by what they say they do (their declared descriptions and
argument shapes), not only by their names, and the default policy holds
them **reads-only** until the user allows otherwise. The policy itself
lives in code, and when it hides a tool the answer says which tool was
hidden and why, instead of pretending the catalogue was shorter.

For harness catalogues specifically: synonyms fold onto canonical names,
arguments are read from their own cues, an allowlist can restrict the
set, and the router abstains only on a true tie. Unseen tools are measured
by capability gates, not asserted to work.

## Access

One `ToolCtl(user, data)` instance serves one user; the engine resolves
the user's root under the data root and never crosses between users. The
HTTP surface requires a Bearer key (`REBAR_API_KEY`) and bounds each turn
(`REBAR_REQUEST_TIMEOUT`, `REBAR_MAX_INFLIGHT`), so a silent client cannot
hold a turn open and one user cannot starve the surface.
