# Reasoning under tools

Reasoning in Rebar is not a monologue: it is a plan over tool calls, where
each step's result is the next step's context, and the difficult part is not
writing the plan but deciding what a step's result *means*. A tool that
returns an empty string has not failed, and a plan that treats it as success
finishes with a confident answer built on nothing.

## The checked policy

`resolve_policy` (`tool_system/mcp_plan.py:41`) selects `baseline` or
`checked`; `REBAR_REASON_POLICY` overrides it for an A/B and `checked` is the
default.

1. **A done criterion per step.** `_expectation`
   (`tool_system/mcp_plan.py:127`) reads the step's own words: a counting or
   measuring question ("how many", "total", "roi", "revenue") needs a number
   in the result; anything else only needs a non-empty answer.
2. **A check before a step counts.** `_check_result`
   (`tool_system/mcp_plan.py:137`) refuses empty bodies (including
   `mcp_client._result_text`'s "The tool came back empty." wording) and a
   missing number. A step that fails the check is treated like a failed step,
   not marked done.
3. **A bounded retry on a different call.** `_same_contract`
   (`tool_system/mcp_plan.py:176`) lets a repair swap the implementation but
   not the argument contract: `notes_search` may be retried as `files_search`
   (both take `query`), but a failed read (`path`) may not become a calendar
   write (`summary`). `_propose` (`tool_system/mcp_plan.py:187`) excludes the
   calls already tried, so the second attempt is a different reading rather
   than a replay. At most three attempts are spent.
4. **A question instead of a completion.** When no different reading exists,
   the plan stops and names the step and what was completed (`plan_advance`,
   `tool_system/mcp_plan.py:375`).
5. **Plan state actually clears.** `_clear` (`tool_system/mcp_plan.py:96`)
   also drops the key from the MCP proxy's `_local` map, so a finished plan
   does not stay visible to the next turn.

What does *not* change: an ambiguous request still abstains at start rather
than inventing a plan, a plan still stops on a repeated call, and a plan with
no alternative still stops instead of guessing.

The check is deliberately weak and honest about it: it is deterministic
(empty? number where a number was asked?), it can refute a result but never
certify one, and the report says "checked", not "verified".

## How it is measured

`tool_system/reasoning_bench.py` is the suite; `reasoning_bench_test.py` is
the gate. Twelve cases cover math, logic, planning, coding, business, tool use
and adversarial ambiguity. Every case is tool-requiring: each tool answers
from a scripted list, so the only thing that varies between the two arms is
the loop's decisions. A case is solved only when an exact marker appears in
the final answer; an adversarial case is solved when the loop declines. The
metrics are solve rate, exact-answer accuracy (the marker), false answers (a
completed plan whose answer is missing), step validity (non-empty, non-error
results over executed calls) and latency.

```sh
python3 tool_system/reasoning_bench.py        # both arms, table
python3 tool_system/reasoning_bench_test.py   # the gate
```

## Limitations

- The tools are scripted, not a live MCP host. The suite measures the plan
  loop's decisions, not the servers it talks to.
- The done criterion is a refutation, not a proof. A wrong non-empty answer
  passes it; only a step that is empty or numberless is caught.
- A search that honestly finds nothing is retried and then questioned. That
  is the known cost of treating empty as unproven, and the retry bound keeps
  it from looping.
- The argument binder drops file extensions, cannot bind an arithmetic
  expression, and echoes parameter names into values. The retry policy works
  around it by contract, not by fixing it.
