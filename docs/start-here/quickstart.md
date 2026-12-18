# Quick start

From nothing to a model that answers, on one CPU.

## What you need

| | |
|---|---|
| Python | 3.10 or newer |
| Disk | about 1 GB, mostly torch (812 MB installed) |
| Network | one download of the torch CPU wheel (about 200 MB) and one of 12.4 MB (the arm) |
| GPU | not needed, not used |
| OS | Linux or macOS |

Windows works through WSL. The scripts are POSIX shell.

Rust (`cargo`) builds the organ and decoder during bootstrap. Without it, bootstrap warns and finishes. Records and rules still run. Decoder repairs, document ingest and document questions need the Rust crates, and they fail with a named error until you install Rust from https://rustup.rs and re-run.

## One command

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

It creates `.venv`, installs numpy, scikit-learn and torch (the CPU build), and installs the record tools from GitHub. It downloads the intent arm from the release page, checks its sha256, builds the Rust organ and decoder when cargo is present, and runs the demo. Nothing is installed system-wide. Re-running skips the steps that already worked; `--force` redoes them all.

The intent-arm download is the one step that cannot succeed from a bare checkout today. The `v0.1.0` release asset returns 404 (checked 16/12/2026). Two workarounds, both verified:

- For a full bootstrap: put the arm at `models/rebar-intent-v3d.pt` yourself (sha256 `fe88fad2...2494fb`) before running it. Step 5 then reports `already downloaded`, and step 6 still checks the hash.
- For the demo, the API or the suites only: point `REBAR_INTENT_CKPT` at a checkpoint you already have. Bootstrap itself still stops at step 5 without the file in `models/`.

## What the demo shows

The decoder turns text the rules cannot parse into a canonical command. Then the pipeline decides whether to trust it. These are the two halves of a real bootstrap run (the file header is omitted):

```text
what the decoder proposes
-------------------------
  in   'whats on my shoping list'
  out  'what is on my shopping list'
  in   'add mlik to my shopping list'
  out  'add milk to my shopping list'
  in   'add 25 to my shopping list'
  out  'add soap to my shopping list'

what the pipeline does with it
------------------------------
  done      'whats on my shoping list'   shopping query
  done      'add mlik to my shopping list'   shopping create
  abstain   'add 25 to my shopping list'   refusal stands
```

Read the proposals critically. They are raw model output and can invent a value: `soap` was never named. The pipeline outcomes are what counts. The first two answer by replaying the canonical form through the same gates as typed text. The last abstains because no item was named, so the invented `soap` proposal is refused and the original refusal stands. A proposal is never obeyed because a model produced it.

## Try your own sentence

```bash
.venv/bin/python scripts/demo.py "how much did i sppent on coffee"
```

## Point the service at the arm

```bash
REBAR_API_KEY=choose-something \
REBAR_DECODER=1 \
REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
.venv/bin/python tool_system/rebar_api.py
```

It listens on 127.0.0.1:8791 and speaks the OpenAI chat shape, so any client that points at a base URL can use it.

## Run the suites

```bash
.venv/bin/python run_suites.py
```

Each suite gets its own data root, so a test never touches your records.

## When something goes wrong

| Symptom | Cause |
|---|---|
| Every answer abstains at the decoder | The Rust decoder library or a fresh weight dump for the checkpoint is missing, or no checkpoint loads; decoder failures log to stderr (`rebar intent decoder failed: ...`) rather than failing silently. Check the `rebar decoder warm` line and the trace's decoder step; torch is the offline reference, not the serving fallback. |
| `no arm at ...` from the demo | No arm in `models/` and no `REBAR_INTENT_CKPT` pointing at one. Put the file in `models/` by hand (the release asset currently 404s) or set `REBAR_INTENT_CKPT` to an existing checkpoint. |
| Checksum mismatch | A partial download, or a file placed by hand that is not the published arm. The expected sha256 is `fe88fad2...2494fb`. |
| `could not create .venv` | Install `python3-venv` (Debian, Ubuntu). |
| Slow first answer | The first answer pays the decoder warm-up (on host A on 18/12/2026 the Rust warm-up measured about 26 ms); the HTTP service warms it in a background thread at startup when `REBAR_DECODER=1`. Torch's roughly two-second import is paid only by an offline reference process. |

## Remove it

```bash
rm -rf .venv models
```

The checkout removal does not cover this state: the organ archive (`~/.local/share/rebar/organ` by default), the Totem mirror (`~/.rebar/memory`, written when a server ran with Totem on), backups (`~/.rebar/backups`), a capture journal if `REBAR_CAPTURE` named one, and a data root you moved with `REBAR_DATA_ROOT` or `REBAR_TOOL_DATA`. The default data root now belongs to rebar-mcp (`tool_data/` there), so removing the rebar checkout no longer removes it; delete it with the rebar-mcp checkout or point `REBAR_DATA_ROOT` somewhere deliberate. Crate `target/` directories are inside the checkout and go with it.
