# Quick start

From nothing to a model that answers, on one CPU, in about five minutes.

## What you need

| | |
|---|---|
| Python | 3.10 or newer |
| Disk | about 700 MB, mostly torch |
| Network | one download of 200 MB (torch) and one of 12 MB (the arm) |
| GPU | not needed, not used |
| OS | Linux or macOS |

Windows works through WSL. The scripts are POSIX shell.

Rust (`cargo`) builds the organ and decoder during bootstrap; without it, bootstrap warns and document serving stays on the Python path (records, routing, and the torch decoder still run).

## One command

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

It creates `.venv`, installs torch (the CPU build), installs the record tools from GitHub, downloads the intent arm from the release page, checks its sha256, and runs the demo. Nothing is installed system-wide. Re-running skips the steps that already worked, and `--force` redoes them all.

## What the demo shows

The decoder turns text the rules cannot parse into a canonical command, and then the pipeline decides whether to trust it. This is the real output of the bootstrap on a clean install:

```text
what the decoder proposes
-------------------------
  in   'whats on my shoping list'
  out  'what meetings do i have'
  in   'add mlik to my shopping list'
  out  'add martian to my reading list'
  in   'add 25 to my shopping list'
  out  'add salt to my shopping list'

what the pipeline does with it
------------------------------
  done      'whats on my shoping list'   shopping query
  done      'add mlik to my shopping list'   shopping create
  abstain   'add 25 to my shopping list'   refusal stands
```

Read the proposals critically: they are raw model output and can be wrong-shaped (`martian`, `salt`). The pipeline outcomes are what counts. The first two answer by replaying the canonical form through the same gates as typed text, and the last abstains because no item was named, so the invented `salt` proposal is refused and the original refusal stands. A proposal is never obeyed because a model produced it.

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
| Every answer abstains at the decoder | torch is not importable or no checkpoint loads; decoder failures log to stderr (`rebar intent decoder failed: ...`) rather than failing silently. Check `.venv/bin/python -c 'import torch'` and the trace's decoder step. |
| `no arm at ...` from the demo | The download did not finish, or the checkpoint env points elsewhere. Delete `models/rebar-intent-v3d.pt` and re-run the bootstrap. |
| Checksum mismatch | Same: partial download. |
| `could not create .venv` | Install `python3-venv` (Debian, Ubuntu). |
| Slow first answer | torch import costs about two seconds once per process; the HTTP service warms the decoder in a background thread at startup when `REBAR_DECODER=1`. |

## Remove it

```bash
rm -rf .venv models
```

State outside the checkout: the organ archive (`~/.local/share/rebar/organ` by default), the Totem mirror (`~/.rebar/memory`, written when a server ran with Totem on), and crate `target/` directories inside the checkout. Remove those paths too for a full uninstall.
