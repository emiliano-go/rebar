# PrefixLedger - BFCL v3 multi-turn test

Date 2026-12-21. Worktree `/data/agent-work/wt-test-supertrans-prefixledger`, branch
`test/supertrans-prefixledger`. CPU-only, no model servers, no GPU, no product code changes.
`TMPDIR=/data/agent-work/tmp`.

## What was built

`prefix_ledger.py` is a deterministic typed state ledger. It ingests only the user's
turns and the calls the agent itself executed (arguments and results), and keeps
entries as typed stacks (`file dir id number text list dict bool`) with origin
(`user`/`arg`/`result`), turn and producing method. Resolution is a fixed set of rules:
ordinals ("the second file"), definites ("the previous file"), possessives ("its
contents"), object pronouns ("sort it") and pending-obligation fills. Nothing is
learned and no ground truth is read.

`ledger_agent.py` wires it into the official multi-turn driver as a subclass
(`LedgerAgent` over `bfcl_mt_agent.MultiTurnAgent`), with four independent features:

| mode | feature |
|---|---|
| `off` | nothing (must reproduce the baseline) |
| `slots` | typed fallback behind the base `Facts` table |
| `pending` | fill a carried obligation from a later turn |
| `rewrite` | resolve anaphora in the turn before planning |
| `repair` | complete an unresolved clause from unambiguous typed slots |
| `full` | all four |

`run_official.py` replaces only the multi-turn driver class and reuses the official
data, checkers and aggregation from `tool_system/bfcl_official.py` (bfcl-eval 2025.6.11).

## Commands and exits

```bash
# unit tests
PYTHONPATH=<wt>:<wt>/tool_system /data/agent-work/bfcl-venv/bin/python test_ledger.py
# 22 tests, OK, exit 0

# official multi-turn suite, one mode per run
TMPDIR=/data/agent-work/tmp/pl-$mode \
PYTHONPATH=<wt>:<wt>/tool_system \
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so \
PL_MODE=$mode PL_JSON=ledger-mt-$mode.json \
/data/agent-work/bfcl-venv/bin/python run_official.py
# modes off, slots, pending, rewrite, repair, full: exit 0 each
# baseline-mt.json was run by the base driver (bfcl_official.py) before this work

/data/agent-work/bfcl-venv/bin/python compare.py baseline-mt.json ledger-mt-full.json  # exit 0
```

All 800 multi-turn instances (200 per category) are scored by the official checker.

## Results

| arm | multi_turn_base | miss_func | miss_param | long_context | all |
|---|---|---|---|---|---|
| baseline (base driver) | 9/200 | 3/200 | 5/200 | 9/200 | **26/800 (3.25%)** |
| ledger `off` | 9/200 | 3/200 | 5/200 | 9/200 | **26/800 (3.25%)** |
| ledger `slots` | 9/200 | 3/200 | 5/200 | 9/200 | 26/800 |
| ledger `pending` | 9/200 | 3/200 | 6/200 | 9/200 | 27/800 (3.375%) |
| ledger `rewrite` | 9/200 | 3/200 | 5/200 | 9/200 | 26/800 |
| ledger `repair` | 9/200 | 3/200 | 4/200 | 9/200 | 25/800 (3.125%) |
| ledger `full` | 9/200 | 3/200 | 5/200 | 9/200 | **26/800 (3.25%)** |

`off` reproduces the baseline row for row (same 800 verdicts and error types).
`pending` gains one `miss_param` episode; `repair` loses one. The agent is
deterministic, so these are single-episode flips, not estimates of an effect.

Turn-level exactness over all 3,380 turns falls from 538 (baseline) to 492
(`full`): the ledger turns empty turns into calls that are usually wrong.
Error-type shifts in `multi_turn_base` for `full`: empty responses 61 -> 52,
instance-state mismatches 78 -> 82, execution-response mismatches 52 -> 57.

Ledger activity in `full` (sum over categories): 63 turn rewrites, 97 pending
fills, 493 repaired parameters, 644 uses of the typed fallback, 0
`resolve_reference` slot hits. The `pending` arm alone fills 176 obligations
(the most of any arm) and the `repair` arm fills 588 parameters across 4,370
unresolved clauses; of 368 repaired turns in that arm, 5 became semantically
exact (1.4%).

Joint prefix exactness (all turns 0..k exact, parsed values), baseline -> `full`:

| category | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| multi_turn_base | 47/200 -> 46/200 | 10/197 -> 8/197 | 5/159 -> 2/159 | 0/111 -> 0/111 |
| miss_func | 62/200 -> 61/200 | 18/200 -> 16/200 | 4/197 -> 2/197 | 2/159 -> 1/159 |
| miss_param | 72/200 -> 70/200 | 9/200 -> 9/200 | 3/197 -> 2/197 | 2/159 -> 1/159 |
| long_context | 47/200 -> 46/200 | 10/197 -> 8/197 | 5/159 -> 2/159 | 0/111 -> 0/111 |

The oracle curve in the candidate (k=0..5: 4.5/33.5/59/77/93.5%) is not approached.
The falsifiable criterion `k=2 >= 15%` is not met: the best measured k=2 rate is
3.1% (baseline) and the ledger is 1.3%.

## Conclusion

Kill as tested. The deterministic typed ledger is neutral on episode exactness
(26/800 vs 26/800) and negative on turn exactness; every feature that actually
executes calls (pending, repair) trades empty turns for wrong ones without net
gain. Nothing here supports the candidate's expected move from 9/200 toward the
oracle curve.

## Residual

- This tests the ledger mechanism inside a rule-based agent that already has the
  full conversation and a `Facts` table; it does not test the candidate's learned
  ledger-writing head or a state-diff training objective (CPU-only, no model
  servers, no training in this worktree).
- The `slots` path via `resolve_reference` is unreachable for the BFCL catalogue:
  every involved class has an expert planner, so `_plan_generic` never runs. The
  only live slot path is the `Facts.get` fallback.
- The dominant failure is method matching, not state: across the run 5,893
  carried clauses were `no_method`, versus a few hundred state-missing reasons
  (`no_amount`, `no_booking`, `no_file`, `missing:*`). A state ledger cannot fix
  method selection.
- The single-episode differences (+1 `pending`, -1 `repair`) are deterministic
  flips; there is no run-to-run variance to average, and no claim of significance
  is made for them.
