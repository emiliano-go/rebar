<!-- description: The rebar.source/v1 contract for tool sources: how a tool declares an operation and a conformance level, what each level checks, how the client follows cursors and keeps coverage, and the conformance kit a third party can run. -->

# Source API

**A tool source states what it guarantees, and REBAR checks every result against that statement.**

This is the public contract for a tool that serves documents, rows or a search
index. It is implemented in `organ/source/`. A source declares one operation per
tool. The declared level then decides what REBAR may do with the result: quote
it, cite it, count it, or say that something is not in scope.

The contract is what the design calls `rebar.source/v1`. Its JSON Schemas are in
`organ/source/schemas/`. The reference implementation is a small read-only folder
source in `organ/source/example_source.py`.

## Status

- **In the code and tested:** the declaration type, the five operations, the
  four levels, the client that turns declared tools into executor operations,
  cursor following within a budget, coverage records, citation re-read, the
  example folder source, and the conformance kit.
- **Not wired:** no HTTP, OpenAI-compatible or MCP adapter exists in this
  package. The caller supplies the transport: a function that takes a tool name
  and a dict of arguments and returns the tool's JSON object. No product path
  calls this code yet.
- **Not in the example:** the `query` and `scan` operations. The contract and the
  kit support them, and the schemas are written, but no reference source serves
  them yet.

## Declaring a tool

A tool is described by a `ToolDeclaration`. Its fields are:

| Field | Meaning |
|---|---|
| `name` | Unique within a source. It is also the executor operation name. |
| `operation` | One of `catalogue`, `search`, `read`, `query`, `scan`. |
| `access` | `read` or `write`. The executor still requires confirmation for writes. |
| `level` | The conformance level, 0 to 3. |
| `guarantees` | The top-level result fields the tool promises. Must include every field the level requires. |
| `schema` | Always `rebar.source/v1`. |

Construction is strict. The declaration is rejected with a `ContractError` if
the level is outside 0 to 3, the operation is unknown, a guarantee is not a
field of that operation, or a required field of the level is not guaranteed.

```python
from organ.source.contract import ToolDeclaration

search = ToolDeclaration.from_dict({
    "name": "docs_search",
    "operation": "search",
    "access": "read",
    "level": 3,
    "guarantees": ["hits", "total", "truncated", "cursor", "scope"],
})
print(search.level, search.guarantees)
```

## Conformance levels

Levels are cumulative. A tool at level 3 must also satisfy levels 1 and 2.

| Level | Name | The result must provide | REBAR may |
|---|---|---|---|
| 0 | generic | a JSON object, with any shape | quote it as that tool's own output |
| 1 | citable | each item has a `locator` and a `digest` (`read`: `locator`, `digest`, `content`) | cite the item and re-read it |
| 2 | complete | `total`, `truncated` and `cursor`. `truncated` is true exactly when a cursor is set. | count results, and answer "all" when the result is complete |
| 3 | coverage | `scope` with `searched` (not empty), `skipped` (each with a reason) and `freshness` (an ISO-8601 time) | say "not found in scope", but only with full coverage |

A level 0 result is never parsed. A result that breaks its declared level is
`failed`, with reason `level_violation`, and its violations are listed in the
observation value.

Levels are a capability, not a fallback. A level 1 tool never gets the level 2
claims, even if its results happen to contain totals.

## The five operations

Each list-like operation (`catalogue`, `search`, `query`, `scan`) returns one
page. Its items are in a key named for the operation. The other fields are
optional until the declared level requires them.

| Operation | Items key | Item fields at level 1 | Extra fields at level 2 and up |
|---|---|---|---|
| `catalogue` | `sources` | `id`; optional `title`, `size`, `freshness`, `searchable` | `total`, `truncated`, `cursor`; `scope` at level 3 |
| `search` | `hits` | `locator`, `digest`; optional `snippet`, `line` | `total`, `truncated`, `cursor`; `scope` at level 3 |
| `read` | none | top level: `locator`, `digest`, `content`; optional `version` | none |
| `query` | `rows` | top level: `key_columns`; every row holds each key column | `total` (the row count), `truncated`, `cursor`; `scope` at level 3, whose `freshness` is the snapshot time |
| `scan` | `hits` | `locator`, `digest` | `total` (checked plus skipped), `truncated`, `cursor`, `items_checked`; `scope` at level 3 |

The JSON Schema for each result is in `organ/source/schemas/`. The field tables
in the code are the reference, and a test keeps the schema's required keys in
step with them.

## Using a source

`SourceClient` takes the declarations and the transport. `operations()` gives
one executor `Operation` per tool, so a plan can call the source like any other
organ.

```python
import tempfile
from pathlib import Path

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor
from organ.graph.store import EvidenceStore
from organ.source.client import SourceClient
from organ.source.example_source import FolderSource, declarations

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "docs"
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "invoice.md").write_text("The invoice total is 4417.\n")

    source = FolderSource(root)
    client = SourceClient(declarations(), source.call)
    store = EvidenceStore()
    executor = Executor(Catalogue(client.operations()), store)

    delta = PlanDelta(turn_id="t1", planner_step=0, add_nodes=(
        TaskNode(id="s1", operation="folder_search", arguments={"query": "4417"}),
    ))
    (obs,) = executor.execute(delta)
    print(obs.status, obs.producer, obs.evidence_ids)
    print(store.get(obs.evidence_ids[0])["kind"])
```

The operation name is the tool name, and `producer` is `source:<tool name>`. A
search produces one `collection` evidence item for all its pages.

The client also works without the executor. `fetch()` returns a `Fetched` with
the typed listing and the coverage record:

```python
import tempfile
from pathlib import Path

from organ.source.client import SourceClient
from organ.source.example_source import FolderSource, declarations

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "docs"
    root.mkdir()
    (root / "a.md").write_text("alpha beta\n")

    client = SourceClient(declarations(), FolderSource(root).call)
    fetched = client.fetch("folder_search", {"query": "gamma"})
    print(fetched.result.status, fetched.result.reason)
    print("may claim absent:", fetched.coverage.may_claim_absent)
    print(sorted(fetched.coverage.claims()))
```

### Cursors and budgets

For a level 2 or higher tool, the client follows `cursor` until `truncated` is
false, within a `Budget`:

```python
import tempfile
from pathlib import Path

from organ.source.client import Budget, SourceClient
from organ.source.example_source import FolderSource, declarations

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "docs"
    root.mkdir()
    (root / "a.md").write_text("alpha beta\n")
    client = SourceClient(declarations(), FolderSource(root).call,
                          budget=Budget(max_pages=8, max_items=200))
    print(client.fetch("folder_search", {"query": "alpha"}).result.status)
```

`max_pages` and `max_items` are checked between pages, so a page is never cut
short. If a budget stops the walk, the coverage record says so with
`stop_reason` set to `page_budget` or `item_budget`. Its `complete` flag is
false. The client never guesses the rest. The client also refuses a cursor that
the source has already returned, with `cursor_repeated`.

### Coverage

Every level 2 or higher list fetch has a `Coverage` record:

| Field | Meaning |
|---|---|
| `pages`, `items`, `total` | What was read, and the total the source reported. |
| `complete` | True when the last page had `truncated` false and no budget stopped the walk. |
| `stop_reason` | `complete`, `page_budget`, `item_budget`, or `level_below_2`. |
| `searched`, `skipped`, `freshness` | Merged from every page's scope. |
| `may_claim_absent` | True only when the walk is complete, the level is 3, the scope is searched, and nothing was skipped. |
| `claims()` | The claims REBAR may make: `quote`, `cite`, `reread`, `count`, `all`, `not_found_in_scope`, after gating. |

A "not found" answer is only given when `may_claim_absent` is true. A source
that omits coverage can support a found answer, but never a not-found one.

### Citations

`cite()` re-reads a locator with a declared read tool and compares digests:

```python
import tempfile
from pathlib import Path

from organ.source.client import SourceClient
from organ.source.example_source import FolderSource, declarations

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "docs"
    root.mkdir()
    (root / "a.md").write_text("alpha beta\n")
    client = SourceClient(declarations(), FolderSource(root).call)

    hit = client.fetch("folder_search", {"query": "alpha"}).listing.items[0]
    citation = client.cite("folder_read", hit.locator, hit.digest)
    print(citation.verified, citation.reason)

    (root / "a.md").write_text("changed after the search\n")
    stale = client.cite("folder_read", hit.locator, hit.digest)
    print(stale.verified, stale.reason)
```

The read tool must be declared as `read` at level 1 or higher, or `cite()`
raises `not_citable`.

## Reason codes

| Status | Reason | Meaning |
|---|---|---|
| `missing` | `no_items` | A list fetch returned no items. The coverage record says whether absence can be claimed. |
| `missing` | `not_found` | The tool raised `SourceError` with that code. |
| `failed` | `level_violation` | The result broke its declared level. The violations are in the value. |
| `failed` | `invalid_arguments` | The arguments do not match the operation's parameter schema. |
| `failed` | `invalid_result` | The result is not JSON, or the transport did not return an object. |
| `failed` | any other code | The tool raised `SourceError` with that code. |

The violation codes that appear inside `level_violation` are `missing_field`,
`wrong_type`, `inconsistent`, `empty_scope`, `bad_timestamp`, `count_mismatch`,
`total_changed`, `cursor_repeated` and `not_json`.

Two of these matter most for a lying source:

- `count_mismatch`: the source said the walk was complete, but the items it
  returned do not add up to its `total`. For `scan`, the items checked plus the
  items skipped must equal `total`.
- `inconsistent`: `truncated` and `cursor` disagree, or the page holds more
  items than `total`.

## Writing a source

A source is a function that serves the tools. It has four rules:

- Return the JSON object for the tool. Do not return partial results and call
  them complete.
- Raise `SourceError(code, message)` for a refusal. Use `not_found` when the
  locator does not exist. Any other exception is a bug in the source.
- Every locator must stay inside what the source is allowed to show. The example
  refuses absolute paths and any path that resolves outside its root.
- Read-only sources never write. The example opens files for reading only and
  does not follow symbolic links.

The example in `organ/source/example_source.py` follows all four. Its scope
lists every file it skipped, with a reason such as `too_large`, `not_utf8` or
`unsupported_type`.

## Conformance kit

The kit runs against any source and needs no model weights. A third party writes
a factory that returns a `SourceSpec`, and runs:

```bash
python -m organ.source.conformance my_package.my_source:make_spec
```

The factory returns a `SourceSpec` with the declarations, the transport, and a
`Probe`. The probe holds a string that must be in the source and a string that
must not be. It can also hold extra arguments for each tool.

```python
from pathlib import Path

from organ.source.conformance import Probe, SourceSpec, run_conformance
from organ.source.example_source import FolderSource, declarations
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "docs"
    root.mkdir()
    (root / "a.md").write_text("the planted value 90210 is here\n")
    spec = SourceSpec(declarations=declarations(), call=FolderSource(root).call,
                      probe=Probe(exact_query="90210", absent_query="zzq-never-written"))
    report = run_conformance(spec)
    print("passed:", report.passed, "declared:", report.declared_level,
          "verified:", report.verified_level)
    for check in report.checks:
        print(check.status, check.name)
```

The kit runs these checks, and each one is tagged with the lowest level it is
evidence for:

- every catalogue tool, then the planted value on every search tool, which must
  be found;
- pagination on tools at level 2 or higher;
- absence, on level 3 search tools;
- a citation from the first hit to a read tool.

A check has one of four statuses:

| Status | Meaning |
|---|---|
| `pass` | The check ran and the result is consistent. |
| `fail` | The result broke a promise. The report does not pass. |
| `unverified` | The kit cannot see enough to confirm the claim, for example a complete absence on a source it cannot read in full. It is not a pass. |
| `skip` | The kit had nothing to check, for example no probe arguments for a query tool. |

`verified_level` is the highest level that no failing check undercuts. A failed
level 1 check means level 0. A failed level 2 check means level 1. The report
does not change the declared level.

The kit proves consistency, not truth. It sees what the source returns. A
source that hides everything from the kit is caught only if the planted value
is missing. A source that claims complete absence on content the kit cannot
see is reported as `unverified`.

## What the contract does not promise

- An exact value in a searchable, readable source is found and cited. Reworded
  questions are best effort.
- A "not found" answer needs full coverage. It is never given on partial
  coverage, or at level 2 or below.
- A digest is compared as an opaque string. The contract does not require a
  particular hash.
- Source output is data. It cannot change the budgets, permissions, or the
  confirmation rules for writes.

The design also covers the database, library and document-extraction servers
that Concrete would run. None of those servers exist in this repository.
