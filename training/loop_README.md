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
| `loop_propose.py` | Curated rows → one bounded proposal per owner (write-once, one in flight) |
| `loop_workers.py` | The worker contract plus the fixture and semantic-head workers |
| `loop_promote.py` | Run → gate → decide → promote → monitor, with lineage, rollback and alerts |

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
# leader lock, 24h interval, quiet window, budget, stop after 3 failures,
# and the autonomous stages after a passing night
python training/loop_tick.py --root "$ROOT" --capture "$REBAR_CAPTURE" \
    --interval-seconds 86400 --quiet 09:00-18:00 \
    --budget-seconds 7200 --max-failures 3 \
    --autonomy --auto-promote --stage-budget 900

# the stages on their own, for an operator who wants to see one step
python training/loop_propose.py --root "$ROOT" \
    --baseline "$ROOT/baselines/default.json" \
    --worker training.loop_workers:semantic_head_worker
python training/loop_promote.py --root "$ROOT" --auto-promote
python training/loop_promote.py --root "$ROOT" --monitor
python training/loop_promote.py --root "$ROOT" --health
python training/loop_promote.py --root "$ROOT" --approve prop-...
python training/loop_promote.py --root "$ROOT" --rollback --reason "..."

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
- **A capture cursor, not a re-read.** The night resumes capture from
  `state/offsets.json`, saved after the events are appended. A torn last line
  is left for the next read, and event ids are keyed by byte offset so a retry
  dedupes instead of duplicating. A rotated or truncated file starts over.
- **Tenants never share a candidate.** Dedupe includes the owner, curated
  files and split keys are per owner, and `curate`/`leak_check` refuse a
  mixed-owner set. `manifest_train_rows(owner=...)` is the only safe way to
  get a proposal's training rows.
- **One proposal in flight per owner.** A proposal is write-once (its id is
  its content) and another is not written for the same owner until the first
  has a decision.
- **No gate, no promotion.** `loop_promote.py` writes the decision record
  before it can move the serving pointer; a missing metric is exit 2. The
  worker runs in a throwaway `runs/<id>-<n>/` directory and never touches
  serving state.
- **Promotion is reversible and observed.** `state/serving.json` keeps the
  previous artifact (one-level rollback), `reports/promotions.jsonl` keeps
  every move (all-level history), and `--monitor` rolls a candidate back after
  two unhealthy checks with a critical alert.
- **The autonomous stages are opt-in.** `--autonomy` (or the individual
  `--propose/--promote/--monitor`) and `--auto-promote` decide how far a tick
  may go; without them the tick stops at the frozen split exactly as before.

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

## Deployment

`deploy/systemd/rebar-loop-tick.{service,timer}` and `deploy/cron/rebar-loop.cron`
are templates, not installed units: point them at a checkout, put the
deployment's environment in `~/.config/rebar/loop.env` (example:
`deploy/systemd/loop.env.example`), and enable them yourself. The tick's flock
makes an overlapping timer firing a skip.

## Still missing

The approval card (a UI over `--approve`), a pinned green canary baseline that
an operator trusts without reading the gate, and a monitor that can score a
binary artifact (the JSON fixture carries its own canary score; an `.npz`/`.pt`
is only checked for existence and digest). The semantic-head worker is wired
but needs torch and the tool registry to run.
