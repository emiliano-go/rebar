# Offline RSI loop foundation

The minimum offline self-improvement loop for Rebar: observe, mine, verify,
check leakage, freeze a split, and gate a candidate. It is a file-tree program
that runs entirely against `$REBAR_LOOP_ROOT` (default
`$REBAR_DATA_ROOT/loop`) and changes no serving behavior.

Design source: `/var/tmp/rsi-arch-stage/RSI_ARCHITECTURE.md` (audit and staged
architecture). Nothing here promotes or deploys a candidate; the gate writes a
record and a human decides.

## Modules

| File | What it owns |
|---|---|
| `loop_schema.py` | Root layout, row validators, canonical digests, redaction, owner hashing, atomic JSON/JSONL IO |
| `loop_events.py` | Scrubbed readers for capture, `measured.json`, run ledger, session summaries and verifier failures |
| `loop_mine.py` | All-verdict failure mining, dedupe with merged provenance, replay/leak/split curation |
| `loop_verify.py` | Replay verifier: accept only a deterministic replay acceptance; pluggable `module:callable` backend |
| `loop_splits.py` | Write-once split manifests (dev/heldout/canary) and the leakage check |
| `loop_gate.py` | The five-clause gate with exit 0/1/2 |
| `loop_nightly.py` | Empty-safe observe → mine → freeze driver with a checked time budget (exit 3) |
| `loop_tick.py` | The unattended tick: one leader per root, interval, quiet window, crash resume, repeated-failure stop, journal |

Tests are top-level so `run_suites.py` discovers them:
`training/loop_{schema,events,mine,verify,splits,gate,nightly}_test.py`.

## Usage

```bash
export TMPDIR=/var/tmp/rsi-loop-stage
ROOT=/var/tmp/rsi-loop-stage/root

# observe whatever exists; capture is optional
python training/loop_events.py --root "$ROOT" --capture "$REBAR_CAPTURE" --write

# mine + verify + split (writes failures/, quarantine/, reports/)
python training/loop_mine.py --root "$ROOT" --capture "$REBAR_CAPTURE"

# a night with a budget (0 means no time left, not unlimited)
python training/loop_nightly.py --root "$ROOT" --budget-seconds 7200

# the same night, verified by a production doorman instead of exact replay
python training/loop_nightly.py --root "$ROOT" \
    --backend core_py.routing:replay_something

# one unattended tick, safe to call from cron every few minutes:
# leader lock, 24h interval, quiet window, budget, stop after 3 failures
python training/loop_tick.py --root "$ROOT" --capture "$REBAR_CAPTURE" \
    --interval-seconds 86400 --quiet 09:00-18:00 \
    --budget-seconds 7200 --max-failures 3

# gate a candidate against a pinned baseline
python training/loop_gate.py --metrics m.json --baseline b.json --out gate.json
```

## Contracts

- **Exit codes.** `0` pass, `1` veto, `2` unreadable, `3` budget hit
  (`loop_schema.EXIT_NAMES`). The gate keeps `stage_gate.py`'s 0/1/2 meaning.
- **Fail closed.** A missing number is not a zero: the gate names the field and
  exits 2. A candidate with no two matching run digests cannot pass.
- **No closed verdict set.** The miner groups by whatever verdict a row carries,
  so a new capture verdict is studied instead of dropped.
- **Privacy.** Events never carry raw user text. Curated rows are templates plus
  a salted owner hash unless `REBAR_LOOP_CONSENT=dataset`. Session summaries are
  reduced to counts and a digest.
- **Write-once epochs.** `loop_splits.freeze` refuses an existing manifest; the
  gate record cites the manifest hash, so a changed epoch invalidates it. The
  manifest is written last, and an epoch folder left without one by a crash is
  rebuilt on the next run instead of wedging the epoch.
- **Templates, not rows, choose a split.** Assignment is
  `sha256(skeleton) mod 5` (0-2 dev, 3 heldout, 4 canary), and rows sharing a
  skeleton always land together.
- **Retries are idempotent.** Event ids are content-derived and the nightly
  appends only ids the day does not already hold, so re-running a night cannot
  grow the event stream.
- **One tick per root.** `loop_tick.py` takes an exclusive `flock`; a second
  caller skips. A dead `running` marker is counted as a crash and retried, and
  `--max-failures` consecutive nonzero nights stop the loop (exit 4) until a
  person clears `state/tick.json`. Every tick is one row in
  `reports/ticks.jsonl`.

## What a row looks like

```json
{"schema":1,"id":"cur-...","from":"fail-...","text":"mark {item} as {state}",
 "template":"mark {item} as {state}","split":"heldout","split_key":"skeleton:mark",
 "epoch":1,"verified_by":["replay:exact_replay"],"replay_digest":"...",
 "leak_check":{"train_rows":40,"overlap":0},
 "privacy":{"owner_hash":"sha256:...","redacted":[],"consent":"template-only"},
 "source":{"path":"capture.jsonl","line":12,"ts":1765723200.123}}
```

See `loop_schema.py` for the full event/failure/curated/manifest/gate schemas.

## Still missing for Phase 1

Proposal generation (`loop_propose.py`), the approval card and promotion wrapper
(`loop_promote.py`), the green canary baseline pin, and the cron/systemd unit
that calls `loop_tick.py`. Those are the items that touch serving or spend
compute, which is why this foundation stops before them.
