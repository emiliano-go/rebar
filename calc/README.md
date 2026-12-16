# calc

A money question over a table, read as one of its catalogue's operations and
computed in exact decimal.

The question that started this package: *given a table of clients, gains and
expenses, what is the roi per client for november?* There are two halves to it.
Which operation the words name is a rename over a catalogue, the same rename
the math branch's `prover/phrase.py` does for Lean statements. What the values
are comes from the file. Nothing in between needs a model, and everything in
between is testable.

It lives here and not in the math branch because **the answer is a value, not a
proof**. Arithmetic, a rate, a derivative at a point: the answer is a number, so
it is computed and the arithmetic itself is the check. A claim that holds *for
all n* is a proof, and that is a different repository's problem.

## Use it

```sh
python3 calc/business.py --table calc/example.csv \
    --ask "what is the roi per client for november"
```

Or from code:

```python
import business as ask

table = ask.load("calc/example.csv")
query, refusal = ask.read("roi per client in november")
query["asked"] = "roi per client in november"
query, why = ask.resolve(query, table)
print(ask.text(ask.answer(table, query)))
```

`read` returns `(query, refusal)`. A refusal names every word it could not
place, so the next turn can fix the words instead of guessing what was meant.

## The catalogue

| Operation | Formula | Needs |
|---|---|---|
| `roi` | `(gains - expenses) / expenses` | gains, expenses |
| `margin` | `(gains - expenses) / gains` | gains, expenses |
| `profit` | `gains - expenses` | gains, expenses |
| `revenue` | `gains` | gains |
| `expenses` | `expenses` | expenses |
| `roas` | `gains / spend` | gains, spend |

That table is the money core. The full catalogue is `METRICS` in
`business.py`: 39 metrics, including growth, churn, retention, LTV and CAC,
inventory turnover and scorecard ratios.

`on ad spend` in the question moves the denominator from `expenses` to `spend`,
and the answer prints which one it used. Headers are matched by role, so a
table with `revenue` and `cost` is the same table as one with `gains` and
`expenses`.

## The rules

1. An unknown word is a refusal that names it. `forecast` is not an operation,
   and `last month` is a window that moves, which a report cannot reproduce.
2. A ratio is the ratio of the sums, not the mean of the ratios. On the example
   table that is 60.87% for november against a mean of 30.56% across the three
   clients: two different numbers, and the second answers a question nobody
   asked.
3. A window is inclusive at both ends and is echoed back, so a date range can
   be corrected rather than argued about.
4. Money is exact decimal, so 0.10 plus 0.20 is 0.30, and a total is the same
   number twice.

## More than one table

```sh
python3 calc/scenario.py --out /tmp/tables --rows 200000
python3 calc/business.py --dir /tmp/tables --list
python3 calc/business.py --dir /tmp/tables --ask "what is the roi per client for november"
```

With several tables a question has a source as well as an operation, and
`sources.py` matches the query against every header before a row of money is
read. The index keeps the header, the row count and the span; the numbers are
parsed only for the table that wins.

| The words | The match |
|---|---|
| "roi per client" | a table with gains, expenses and a client column |
| "roas per campaign" | a table with gains, spend and a campaign column |
| "roi on ad spend" | the same table, because the cost base decides it too |
| "in the sales table" | obeyed, and then checked against the operation |

Two tables that both answer is not a tie to break by preference. The same words
over two files are two different numbers, so the reply names both and stops:

```
I cannot turn "what is the revenue per campaign for november" into an
operation on the table.

more than one table can answer that, so the same words would give different
numbers; name the table with "in the <name> table", or pick one:

- `marketing`, 100,000 row(s), 2026-01-01 to 2026-12-30
- `sales`, 200,000 row(s), 2026-01-01 to 2026-12-30
```

That refusal is the request: it names the files that could answer and what each
holds, which is what a person needs either to choose or to reword. A question
nothing can answer gets the reverse list, one line per table with the column it
was missing, because that list is what makes the next question answerable.

## Scale

| rows in the chosen table | scan of four tables | answer | peak memory |
|---|---|---|---|
| 200,000 | 0.41 s | 3.8 s | 238 MB |
| 1,000,000 | 1.58 s | 21.3 s | 1.1 GB |

Measured on the audit host (AMD Ryzen 7 5800X, CPython 3.14.10) as CPU
seconds for the scan and the answer, with peak memory as the child process's
maximum resident set.

The scan is cheap because it reads headers and dates only. The answer holds the
chosen table in memory, and that is why memory grows with it: past a few
million rows the load has to stream, which is the next change and not a claim
made here.

## Suites

```sh
python3 calc/business_test.py
python3 calc/sources_test.py
python3 run_suites.py -k business
```

Fifty-six gates on the arithmetic and nineteen on the match, no toolchain
and no model. `run_suites.py` discovers them through `calc` in `SUITE_DIRS`;
`-k` filters on the file name, so the pattern is `business` or `sources` rather
than `calc`.
