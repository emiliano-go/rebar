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

## One command

```bash
git clone https://github.com/emiliano-go/rebar
cd rebar
bash scripts/bootstrap.sh
```

It creates `.venv`, installs torch (the CPU build), installs the record tools
from GitHub, downloads the intent arm from the release page, checks its
sha256, and runs the demo. Nothing is installed system-wide. Re-running skips
the steps that already worked, and `--force` redoes them all.

## What the demo shows

The decoder turns text the rules cannot parse into a canonical command, and
then the pipeline decides whether to trust it. This is the real output of the
bootstrap on a clean install:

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

The last line is the point. There is no item in that request, so the model
invented one, and the copy gate threw the proposal away. A proposal is never
obeyed because a model produced it. It is replayed through the same
validators, confirm gates and journal as anything typed by hand.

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

It listens on 127.0.0.1:8791 and speaks the OpenAI chat shape, so any client
that points at a base URL can use it.

## Run the suites

```bash
.venv/bin/python run_suites.py
```

Each suite gets its own data root, so a test never touches your records.

## When something goes wrong

| Symptom | Cause |
|---|---|
| Every answer abstains | torch is not importable, so the decoder silently does nothing. Check `.venv/bin/python -c 'import torch'`. |
| `FileNotFoundError` for the arm | The download did not finish. Delete `models/rebar-intent-v3d.pt` and re-run the bootstrap. |
| Checksum mismatch | Same: partial download. |
| `could not create .venv` | Install `python3-venv` (Debian, Ubuntu). |
| Slow first answer | torch import costs about two seconds once per process. |

## Remove it

```bash
rm -rf .venv models
```

Nothing outside the checkout was touched.
