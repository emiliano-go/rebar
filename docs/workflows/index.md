# Task guides

These are the shapes people use most days. Each is a real turn's envelope, trimmed to the fields that matter.

## Record something

Say what it is and, if you care about the amount, the amount.

```
> add 2 milk to my shopping list
{ "status": "done", "tool": "shopping", "action": "create",
  "record": { "id": "s1", "qty": 2, "item": "milk" } }
```

Saying it again is not a duplicate. The record is addressed by its noun, so a second `add 3 eggs` after a plain `add eggs` returns the same row with the quantity replaced. That is deliberate. A list with two milk rows is a list you cannot total.

Do not name the archive. `add milk` is enough; naming the tool as well only makes the sentence longer.

## Change or remove it

Both wait for you, and neither writes on the first turn.

```
> change the eggs to 6
{ "status": "pending_confirm", "tool": "shopping", "action": "edit",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }

> remove the eggs from my shopping list
{ "status": "pending_confirm", "tool": "shopping", "action": "delete",
  "record": { "id": "s1", "item": "eggs", "qty": 3 } }
```

The `record` shown is the row as it stands now, so you can see what your yes would change. Answer `confirm` to go ahead, or `no` to drop it. Say something else entirely, and the pending change is abandoned in favour of the new sentence.

Confirmation exists only where a row would change or vanish. Creating asks nothing unless the tool declares `confirm_create`, or the item is a noun the tool has not seen yet; in that case it asks before learning the new noun. A wrong new row costs one delete, while a wrong overwrite costs the thing that was there.

## Ask what you have

```
> how many milk do i have
{ "status": "done", "tool": "shopping", "action": "query",
  "records": [ { "id": "s1", "qty": 2, "item": "milk" } ] }
```

An empty list is a real answer: the tool exists and holds nothing matching. If you get an abstain instead, read the reason before rephrasing.

## When it abstains

Two abstains that look alike mean different things.

- `nonexistent` with a tool named: the question was understood and there is nothing there. Asking again will not help; recording it will.
- `no_tool`: the words did not name anything it knows. This is the one worth rephrasing, and worth telling me about if the phrase is one you use often.

[reasons.md](../reference/reasons.md) has the full list.

## Plan turns: several actions in one sentence

Record plans chain actions in one turn. Clauses joined by "then" or "after that" execute as one plan (`rebar-mcp/tools/plan_layer.py`). Conditionals (`if ... then ...`) are resolved against current state **before** the confirmation gate, so you confirm the resolved plan, not a tree of maybes. A plan can be paused, continued and cancelled by name in follow-up turns. Pronoun-like references inside a plan bind to the plan's own earlier clauses first.

## Pronouns across turns

A question-shaped turn is remembered as the session subject, so a bare pronoun binds to it: after "who won the world cup in 2022?", "search the web for it" means the question. Creates never inherit the session subject. "add it to my shopping list" must name its item or abstain `no_subject`; a bare "add it" with no tool abstains `no_tool` first. Question-shaped turns themselves are never rewritten by resolution. The binding is deliberately narrow: the last question, in this session, on this controller. There is no topic memory beyond it.

## Exports: taking a list out as a file

List answers from database and record queries offer a spreadsheet download. Say yes, or use the download button in the chat UI, and both CSV and XLSX are generated under `exports/`. "download the last list as csv" regenerates on demand. Downloads are served basename-only (see [Integrating a harness](../setup/harness-integration.md)). The offer is part of the answer envelope (`message.ui` affordances), so API and MCP callers see the same choice programmatically.
## Math and figures: what computes, what refuses

Plain arithmetic is computed by the engine's calculator (`rebar-mcp/tools/calculator_cmd.py`): words and symbols are one grammar ("17 plus 26" is "17 + 26"), the expression is parsed and walked as numbers only (it is never executed), and powers, parentheses, decimals, negatives and percentages are supported with the exponent and result size bounded. The archive still refuses pure arithmetic on purpose - it quotes, it does not compute - but the calculator answers first. Business arithmetic over tables lives in the standalone `calc/` package. Proofs live in the sibling `rebar-math` repository. Both are below:

| You ask | What happens |
|---|---|
| `what is 17 plus 26` | Answered by the calculator: `17 + 26 = 43`. Word operators (`plus`, `minus`, `times`, `multiplied by`, `divided by`, `over`, `modulo`) and symbols (`+ - * / % ^`) are the same grammar; `2^10` is `2 ** 10 = 1024`, `10% of 50` is 5. A malformed expression, a division by zero or an exponent past the bound refuses as `bad_expression` rather than guessing. (Measured failure behind the archive rule: the what-is path once answered a sums question by quoting an unrelated textbook phrase containing the word "plus".) |
| `how much did I spend in total` | Answered by the engine: money fields sum over your expense records, always computed for money queries, with the group counts stated. |
| `how much did everyone pay in total` (documents) | Answered over retrieved spans with addends listed, or refused when only one amount is found (a one-item total is more likely a missed document than a total). |
| `which client had the most revenue in Q3` (connected database) | Answered by deterministic SQL aggregates over manifest-declared roles, read-only. |
| `when does the warranty expire` | Duration-plus-date arithmetic near the anchored span, inputs shown. |

Every figure rebar states can be rechecked. Answers carry the rows or spans they rest on, and `POST /v1/rebar/verify` repeats the arithmetic from those rows (shapes: sum, count, min, max, group) without trusting the answer. A receipt that cannot be repeated is reported unverified, never fine. Pure expressions belong to the calculator, and the archive's own refusal names that boundary instead of quoting a textbook at you.
### Business arithmetic over tables (`calc/`)

For money questions over a table, rebar ships a standalone package in this repository, `calc/`. The founding case is "what is the roi per client for november" over clients, gains and expenses:

```bash
python3 calc/business.py --table calc/example.csv --ask "what is the roi per client for november"
python3 calc/business.py --dir /tmp/tables --ask "what is the roi per client for november"
```

The question is read into a written-down catalogue (`roi`, `margin`, `markup`, `profit`, `revenue`, `expenses`, `roas`, `share`, `growth`, plus conversion, cost per lead, CAC, active customers, purchase frequency, median/percentile, cumulative, churn/retention/GRR/NRR, LTV/payback, GMROI/turnover/DIO, sell-through/UPT/net price, win rate, NPS, target achievement, burn, runway). It is matched against table headers by role (a `revenue`/`cost` table is the same table as `gains`/`expenses`) and computed in exact decimal.

Four rules make answers reproducible. Unknown words are refusals naming the word (`forecast` is not an operation; `last month` is a window that moves). A ratio is the ratio of the sums, never the mean of ratios. Windows are inclusive at both ends and echoed back in the answer. Money is exact decimal: 0.10 + 0.20 is 0.30.

With several tables, `calc/sources.py` matches the question against every header before reading a row of money. The index keeps header, row count and date span, and only the winning table is parsed. Two tables that both answer is a refusal naming both: the same words would give different numbers, so name the table with "in the `<name>` table". A question nothing can answer returns the reverse list, one line per table with the column it was missing.

`calc/README.md` records the measured shape: scanning four 200,000-row tables takes 0.21 s and answering peaks at 234 MB. Past a few million rows the load has to stream, which is future work, not a claim. Suites are `python3 calc/business_test.py` and `calc/sources_test.py` (56 and 19 gates at last count), also discovered by `run_suites.py -k business` and `run_suites.py -k sources`.

Inside a live turn, the same named metrics run over connected databases through the DatabaseLayer. It uses the same catalogue and the same formulas, computed by `calc.answer` over fetched rows. It covers group-value filters like “roi for acme in november”, cost-base switching like “roi on ad spend”, and share/growth/conversion/CAC/cohort/inventory/win-rate/NPS/burn/runway/achievement. It is bounded at 500,000 fetched rows, with the cap named in refusals. `calc/` remains the standalone CLI/library for loose CSV files. Currency words in the question (`usd`, `$`, `eur`, `gbp`) prefix money figures; ratios are unchanged.

### Proofs: the `rebar-math` sibling repository

Claims that hold *for all n* are a different repository's problem. [rebar-math](https://github.com/emiliano-go/rebar-math) (a sibling checkout of this repo, `emiliano-go/rebar-math` on GitHub) does proof generation over the same neural stack, judged by Lean 4. Both READMEs state the boundary, and it is worth memorizing: **a value belongs to `calc/`, a proof belongs to rebar-math**. A one-tactic proof is a leaf of its search stage; a multi-step proof under search is the point of the branch.

What it measures, honestly: the neural stack has never produced a compiling Lean proof. There were 81 attempts and 0 compiled; the attempts are blank or Python/JSON fragments, and repair rounds improve nothing. The pipeline around it works without the model. A fixed 13-rung tactic ladder closes 27 of 28 core statements (about 3.2 s each). A search stage (`gcongr`, `bound`, `apply?`, `exact?`, then hinted `nlinarith`) takes the hard bench from 6/14 to 11/14 and verified pairs from 44/47 to 47/47. An oracle refuses placeholders (`sorry`/`admit` count as no proof), and every gold proof is re-checked by the oracle before a stage may claim it.

From a harness, `prover/server.py` speaks MCP over stdio with five tools (`math_ask`, `math_status`, `math_check`, `math_ladder`, `math_prove`). The spec language is LaTeX or plain sentences, read by a fixed catalogue (`prover/phrase.py`): natural/integer arithmetic, lists, propositions, calculus shapes with carried proofs, closed-form sums by induction, polynomial integrals and derivatives, linear/quadratic/pair equations. Every reading replies with the statement it chose, and refusals name the missing piece instead of dropping words silently. Install and wiring for dsh-rebar are in [Integrating a harness](../setup/harness-integration.md#proofs-and-business-arithmetic-the-sibling-repos).
