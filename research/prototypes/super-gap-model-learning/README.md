# super-gap-model-learning prototypes

CPU-only prototypes for the December 2026 learning/capacity scan. Everything here
trains tiny byte-level language models from scratch on synthetic or general data
(the repository's own 20 MB byte corpus at `/data/ornith-byte/corpus`), with no
benchmark test data, no model servers and no GPU.

## Layout

| Path | What it is |
|---|---|
| `experiments/tiny.py` | The harness: byte-level causal transformer with RMSNorm/RoPE/SwiGLU/tied head, optional hashed n-gram memory, depth gates, auxiliary state head and multi-token prediction heads |
| `experiments/tasks.py` | Synthetic tasks with exact verifiers: RPN stack arithmetic (with latent stack depth) and schema tool calls |
| `experiments/run.py` | One subcommand per experiment: `stack-aux`, `stack-ei`, `stack-mtp`, `stack-trace`, `window`, `engram`, `ctx-distill`, `halting` |
| `tools/arxiv_harvest.py` | arXiv metadata harvest into `data/papers.json` (40 queries, 2,185 records) |
| `tools/triage.py` | Theme scoring and ranked abstract scan |
| `tools/gen_papers_read.py` | Builds the depth-labelled `papers-read.md` in the findings directory |
| `data/` | Harvested metadata, triage table, 200-item scan list, harvest/triage logs |
| `results/` | One JSON per experiment plus its run log |

## Commands

Use the repository venv and one thread: the host is shared, and OpenMP spin-wait
under oversubscription costs up to 50x on these tiny models.

```
export TORCH_THREADS=1 OMP_WAIT_POLICY=PASSIVE TMPDIR=/data/agent-work/tmp
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python

$PY experiments/run.py stack-aux   --steps 800  --seeds 0,1
$PY experiments/run.py stack-trace --steps 800  --seeds 0,1
$PY experiments/run.py stack-ei    --steps 800  --seeds 0
$PY experiments/run.py engram     --steps 1200 --seeds 0,1 --d 96 --layers 3
$PY experiments/run.py window     --steps 800  --seeds 0
```

Every experiment writes `results/<name>.json` incrementally, so a killed run keeps
the finished configurations.

## Metric conventions

- Stack tasks: exact match of the decoded integer after the `=` (or `ans`) marker;
  `prefix` counts generations that are a prefix of the gold string.
- Corpus experiments: bits per byte on the held-out `val.bin`, 10 batches of
  16 x 192 bytes, fixed seed.
- Seeds are varied only where the JSON key says `seedN`; the same seed gives the
  same data order.
