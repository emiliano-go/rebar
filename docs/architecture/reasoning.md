# Reasoning under tools

Reasoning in Rebar is not a monologue: it is a plan over tool calls, where
each step's result is the next step's context, and the difficult part is
not writing the plan but deciding what a step's result *means*. A tool
that returns an empty string has not failed, and a plan that treats it as
success finishes with a confident answer built on nothing. This page
records the research the plan loop's checked policy comes from, the
policy itself, and the before/after measurement that kept it.

## What the research says

**Decomposition.** Least-to-most prompting solves a problem as an ordered
list of easier sub-problems, each answered with the previous answers in
view ([Zhou et al., arXiv 2205.10625, May 2022](https://arxiv.org/abs/2205.10625)).
Plan-and-Solve makes the plan explicit before solving and then executes it
([Wang et al., ACL 2023, arXiv 2305.04091](https://arxiv.org/abs/2305.04091)).
Both are the same claim Rebar's plan layer already makes: a decomposed
request is a sequence of steps, and the plan is auditable. What they add
here is the *done criterion*: a sub-problem is finished when its stated
goal is met, not when the solver stops talking.

**Search and backtracking.** Tree of Thoughts treats reasoning as search
over partial solutions with a value estimate per state, expanding and
pruning instead of committing to the first continuation
([Yao et al., NeurIPS 2023, arXiv 2305.10601](https://arxiv.org/abs/2305.10601)).
SearchBench measures the same ability on puzzle-like search problems and
finds models struggle even when the state space is small
([Bhusnutdinov et al., arXiv 2406.12172, June 2024](https://arxiv.org/abs/2406.12172)).
The lesson taken: keep more than one candidate when the first fails, and
bound the search so it cannot loop.

**Verification and self-check.** Process supervision beats outcome
supervision for mathematical reasoning
([Lightman et al., ICLR 2024, arXiv 2305.20050](https://arxiv.org/abs/2305.20050)),
and SelfCheck shows a model can check its own stepwise answer zero-shot,
though the check is only as good as the checker
([Miao et al., ICLR 2024, arXiv 2308.00436](https://arxiv.org/abs/2308.00436)).
Rebar's version is deliberately weaker and honest about it: the check is
deterministic (empty? number where a number was asked?), it can refute a
result but never certify one, and the report says "checked", not
"verified".

**Tool-use reasoning.** ReAct interleaves reasoning traces with actions so
each tool observation grounds the next thought
([Yao et al., ICLR 2023, arXiv 2210.03629](https://arxiv.org/abs/2210.03629)),
and the tool-learning literature makes the same point at the interface:
the model's plan is only as good as the observations it conditions on
([Qin et al., ACM Computing Surveys, 2024](https://arxiv.org/abs/2304.08354)).
An observation that is empty, error-shaped, or about a different entity is
worse than no observation, because it silently satisfies the loop.

**Programs and scratchpads.** Program-of-Thoughts separates reasoning from
computation by writing the solution as a program and delegating the
arithmetic ([Chen et al., TMLR 2023, arXiv 2211.12588](https://arxiv.org/abs/2211.12588)).
Rebar's plan block is the same shape in pseudocode: declarations that are
compiled, not prose that is trusted. The intermediate result is the
program's state, and the state is what a checker can inspect.

**Uncertainty and abstention.** Uncertainty-based abstention improves
safety and reduces hallucination on unanswerable questions
([Tomani et al., arXiv 2404.10960, April 2024](https://arxiv.org/abs/2404.10960)).
The design consequence: a plan that cannot check its last step should end
in a question, not in a completion message.

**Small-model reasoning.** ThinkSLM evaluates reasoning in small models
systematically and finds the gap is real but not fixed by scale alone
([arXiv 2502.11569, February 2025](https://arxiv.org/abs/2502.11569)); the
position paper argues small models are the right choice for narrow,
repetitive agentic work ([arXiv 2506.02153, June 2025](https://arxiv.org/abs/2506.02153));
and the efficient-reasoning survey catalogues the cost side of long
chains ([arXiv 2504.10903, April 2025](https://arxiv.org/abs/2504.10903)).
Rebar is a small model with a deterministic controller around it, so the
controller is where a check belongs: it costs no tokens and cannot be
talked out of its answer.

## The plan loop before the change

`tool_system/mcp_plan.py` drives a decomposed request one call at a time.
The baseline policy counted a step done when the tool result was not an
error: `_result_failed` inspected the message for an error shape, and any
other content marked the step done and copied into the plan's results.
Recovery existed but only as a re-bind: on failure the same clause was
bound again with the failed result in context, and an identical call
stopped the plan. Two gaps followed:

- an empty or numberless result was accepted, so the next step bound from
  nothing and the final report claimed completion;
- the re-bind could only reproduce the same tool, so a failed step had no
  second reading to try.

## The checked policy

`resolve_policy` (`tool_system/mcp_plan.py:41`) selects `baseline` or
`checked`; `REBAR_REASON_POLICY` overrides it for an A/B and the measured
winner is the default.

1. **A done criterion per step.** `_expectation`
   (`tool_system/mcp_plan.py:127`) reads the step's own words: a counting or
   measuring question ("how many", "total", "roi", "revenue") needs a
   number in the result; anything else only needs a non-empty answer.
2. **A check before a step counts.** `_check_result`
   (`tool_system/mcp_plan.py:137`) refuses empty bodies (including
   `mcp_client._result_text`'s "The tool came back empty." wording) and a
   missing number. A step that fails the check is treated like a failed
   step, not marked done.
3. **A bounded retry on a different call.** `_same_contract`
   (`tool_system/mcp_plan.py:176`) lets a repair swap the implementation but
   not the argument contract: `notes_search` may be retried as
   `files_search` (both take `query`), but a failed read (`path`) may not
   become a calendar write (`summary`). `_propose`
   (`tool_system/mcp_plan.py:187`) excludes the calls already tried, so the
   second attempt is a different reading rather than a replay. At most
   three attempts are spent.
4. **A question instead of a completion.** When no different reading
   exists, the plan stops and names the step and what was completed
   (`plan_advance`, `tool_system/mcp_plan.py:375`).
5. **Plan state actually clears.** `_clear` (`tool_system/mcp_plan.py:96`)
   now also drops the key from the MCP proxy's `_local` map. The proxy keeps
   instance attributes there and has no `__delattr__`, so the old delete
   raised and the finished plan stayed visible to the next turn.

What did *not* change: an ambiguous request still abstains at start rather
than inventing a plan, a plan still stops on a repeated call, and a plan
with no alternative still stops instead of guessing.

## How it is measured

`tool_system/reasoning_bench.py` is the suite; `reasoning_bench_test.py`
is the gate. Twelve cases cover math, logic, planning, coding, business,
tool use and adversarial ambiguity. Every case is tool-requiring: each
tool answers from a scripted list, so the only thing that varies between
the two arms is the loop's decisions. A case is solved only when an exact
marker appears in the final answer; an adversarial case is solved when the
loop declines. The metrics are solve rate, exact-answer accuracy (the
marker), false answers (a completed plan whose answer is missing), step
validity (non-empty, non-error results over executed calls) and latency.

```sh
python3 tool_system/reasoning_bench.py        # both arms, table
python3 tool_system/reasoning_bench_test.py   # the gate
```

## Before and after

| case | category | baseline | checked |
|---|---|---|---|
| math-recover | math | wrong | solve |
| logic-alibi | logic | stopped | solve |
| planning-happy | planning | solve | solve |
| coding-empty-read | coding | wrong | solve |
| business-empty-query | business | wrong | solve |
| count-missing-number | tool use | wrong | solve |
| double-recover | planning | stopped | solve |
| adversarial-empty | ambiguous | wrong | declined |
| adversarial-ambiguous-start | ambiguous | declined | declined |
| error-no-alternative | tool use | stopped | stopped |
| zero-count-is-answer | math | solve | solve |
| legit-empty-search | ambiguous | solve | stopped (trade-off) |

| arm | solved | false answers | step validity | calls | latency |
|---|---|---|---|---|---|
| baseline | 5/12 (<!--m:reasoning.baseline_pass_pct-->41.7<!--/m-->%) | 5 (41.7%) | 61.9% | <!--m:reasoning.baseline_calls-->21<!--/m--> | <!--m:reasoning.baseline_wall_ms-->44.8<!--/m--> ms |
| checked | 11/12 (<!--m:reasoning.checked_pass_pct-->91.7<!--/m-->%) | 0 (0.0%) | 67.9% | <!--m:reasoning.checked_calls-->28<!--/m--> | <!--m:reasoning.checked_wall_ms-->46.6<!--/m--> ms |

The checked arm solves six more cases, turns five confident wrong answers
into zero, and costs seven more tool calls (~33%) with no measurable
latency change (the calls are scripted; the difference is bookkeeping).
`mcp_plan_test.py` went from four failing gates at the base commit to one:
three were the plan-clearing bug, and the remaining one is the argument
binder's pre-existing handling of write clauses, which this change does
not touch.

## Regressions run

| suite | result |
|---|---|
| `tool_system/mcp_plan_test.py` | 1 fail (was 4 at base; the rest is a pre-existing binder gate) |
| `tool_system/plan_test.py` | `PLAN-TEST-DONE 33 pass, 0 fail` |
| `tool_system/plan_hard_test.py` | `HARD-RESULT 27/27` |
| `tool_system/plan_and_test.py` | `PLAN-AND-DONE fails=0` |
| `calc/business_test.py` | `ASK-DONE 56/56` |
| `tool_system/render_test.py` | `answers-plain gates: OK 1` |
| `tool_system/multiturn_test.py` | `MULTITURN-TEST-DONE fails=0` |
| `tool_system/code_route_test.py` | 2 fails, identical at base commit (unrelated) |
| `rebar-mcp/tests/test_calculator.py` | `CALCULATOR-DONE: 0` |
| `tool_system/mixins_test.py` | fails to import `rebartools.db_cmd`, identical at base |

## Limitations

- The tools are scripted, not a live MCP host. The suite measures the plan
  loop's decisions, not the servers it talks to.
- The done criterion is a refutation, not a proof. A wrong non-empty answer
  passes it; only a step that is empty or numberless is caught.
- A search that honestly finds nothing is retried and then questioned
  (`legit-empty-search`). That is the known cost of treating empty as
  unproven, and the retry bound keeps it from looping.
- The cases were authored beside the policy. The A/B is a fair comparison
  of two policies on the same cases, but 91.7% is not an unbiased estimate
  of capability on unseen requests.
- No neural decoder was measured: this worktree has no checkpoint. The
  reasoning of the model itself, as opposed to the plan loop around it, is
  the next thing to measure.
- The argument binder remains the weak link: it drops file extensions,
  cannot bind an arithmetic expression, and echoes parameter names into
  values. The retry policy works around it by contract, not by fixing it.
