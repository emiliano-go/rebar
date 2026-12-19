# Plan execution and the evidence ledger

A question whose answer is *computed* from several places is answered by a
small plan, not one retrieval window: the planner in
`organ/consumer/consumer_plan.py` emits a DAG of typed subgoals and
`consumer_plan_exec.py` runs it. This page is about the two things that page
covers: how the subgoals share one search, and how their evidence is kept.

## One search for the whole plan

Each `lookup` subgoal has its own query (an operand plus the question's
verb), so the sessions of every operand enter the evidence set instead of
only the sessions of the whole question. On a Rust organ the first round of
every independent lookup is sent as one `search_batch` request:

```
{"op": "search_batch", "k": 20,
 "queries": [{"query": "the bike", "scope": {...}},
             {"query": "the car",  "scope": {...}}]}
```

`Archive::search_batch` prepares each query once (tokenize, expand, map to
vocabulary ids, route shards, build the scope mask with a per-batch term
cache), then walks each shard's postings once for the union of the batch's
terms and slices the document frequencies back per query. A subquery's
lexical statistics are therefore identical to what a single search would
compute - the batch changes how often the work is done, not what it returns
- and the Rust integration test asserts batched and single hit lists agree.
Every subquery keeps its own text and scope, so document/owner isolation is
the same as in `search`.

The daemon advertises the op in `ping` (`ops`), the Python adapter
(`RustOrgan.search_batch`) falls back to per-query searches when the running
binary does not have it, and `REBAR_CONSUMER_PLAN_BATCH=0` turns batching off.
A lookup that must grow its `k` still doubles one query at a time, from the
same cache.

## One typed ledger

`organ/consumer/plan_ledger.py` holds the evidence of a whole execution:

| field | meaning |
|---|---|
| `subgoal` | the plan step that cited it |
| `session`, `turn`, `span` | where it is (identity) |
| `quote`, `text` | the cited span |
| `entity`, `attribute`, `value`, `valid_from` | the typed claim |
| `date`, `speaker`, `role` | turn metadata |
| `support` | how many citations merged into this row |
| `provenance` | queries, kinds, ranks, conflicts |
| `owner` | whose evidence it is |

Identity is `(subgoal, session, turn, span)`: citing the same span again
merges (support grows, provenance accumulates, a differing typed value is
recorded as a conflict) instead of appending a duplicate. `merged_rows()`
is the cross-subgoal view, and `coverage()` says per step whether it has
evidence, a complete retrieval, and every operand it depends on covered -
the answer is only as complete as its least complete operand.
`provenance()` walks the final answer back to the subgoals and row ids it
rests on, including which operand role (`a`/`b`) each lookup filled.

A ledger is owned: a turn from another owner is refused, and two ledgers of
different owners cannot merge. Serialization is versioned (`SCHEMA = 2`);
`from_dict` migrates the legacy bare evidence list and raises a named error
for a newer schema.

## Completeness, budgets and errors

Only a question is planned (`is_question`: a trailing `?` or an
interrogative opener), so a teaching statement does not spend a retrieval.
A lookup is `complete` only when its last retrieval did not fill `k`; the
flag propagates to every dependent step, and the verifier rejects an
incomplete operand. Retrieval calls and latency are measured on every run
(`ex["budget"]`), and `REBAR_CONSUMER_PLAN_MAX_LOOKUPS` /
`REBAR_CONSUMER_PLAN_BUDGET_MS` can cap them; an exhausted budget is the
named status `budget`, a failed organ is `error`, and both reject the plan
instead of raising. `REBAR_PLAN_TRACE=<dir>` writes one JSONL per process
with each plan outcome (ops, verifier reasons, budget) for diagnosing a run. `REBAR_LEDGER_ANSWER=0` disables the ledger-backed plan
answer, which only ever fills an abstention - it never overrides a rule
answer.
