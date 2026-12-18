# Performance probes

Each probe is a self-contained measurement with a documented command; results
are machine-specific and recorded with the machine beside them.

## `bench_join.py` - the multi-subject join gate

`join_on_record` (organ/consumer/consumer_text.py) is asked before a
multi-word subject may carry an answer. The Rust organ answers the exact-stem
question over the archive; when it cannot, the consumer scans the virtual
document's spans with the trailing-e tolerance (`leave`/`leav`). The probe
ingests a deterministic 200-note corpus and reports per case the median wall
time of the Rust verdict and of the whole join, cold and warm.

```bash
TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_join.py \
    --work /data/agent-work/tmp/bench_join \
    --json-out /data/agent-work/tmp/join.json
```

Measured 18/12/2026 on the RTX 3070 host (AMD Ryzen class, 16 threads),
200 documents / 1400 sections, medians in milliseconds:

| case | before warm | after warm | speedup |
|---|---:|---:|---:|
| `absent_stem` (`suppl zzzzz`) | 6.551 | 0.393 | 16.7x |
| `present_no_join` (`badge payroll`) | 6.223 | 0.389 | 16.0x |
| `trailing_e` (`leave suppl`) | 6.143 | 0.391 | 15.7x |
| `three_stems` (`suppl deliv note`) | 0.001 | 0.001 | cached |
| mixed 50-query set, warm | 80.81 | 3.84 | 21.0x |

The before column is `master` at f1c3883; the after column is branch
`perf/speed-rust-1218`. The three-stem Rust case went from 1.05 ms to
0.08-0.12 ms by intersecting candidate section sets instead of verifying only
the smallest stem's list.

## `bench_autotrain.py` - the semantic-head retrain cost

`organ.semantic_autotrain.retrain` re-fits the small linear routing head after
a tool is added to the registry. The probe adds one synthetic tool
(`gadgets`) to the live registry, runs the real gated retrain on a copy of the
shipped artifact for every selectable backend, and reports the retrain wall
time with its feature-extraction / head-fit / policy-selection breakdown, the
gate outcome with the accuracy numbers the gates decide on, and peak RSS.

```bash
TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_autotrain.py \
    --backends torch,numpy,rust --repeat 3 \
    --json-out /data/agent-work/tmp/autotrain.json

# the GPU rows need the CUDA interpreter
TMPDIR=/data/agent-work/tmp /home/eclipse/.venvs/rebar-gpu/bin/python \
    perf/bench_autotrain.py --backends rust,torch-gpu \
    --feature-devices cpu,cuda --repeat 2
```

Measured 18/12/2026 on the RTX 3070 host (AMD Ryzen class, 16 threads,
shared with other jobs, so treat single rows as load-sensitive). Every row
swapped and passed every gate with identical accuracy: old val top-1 0.8043,
conditional top-1 0.8979, new-tool held-out top-1 1.0, recall@3 1.0. Seconds
from one representative run per configuration:

| train backend | feature device | wall | head fit | embed | policy | peak RSS |
|---|---|---:|---:|---:|---:|---:|
| `torch` (CPU) | cpu | 53.11 | 50.06 | 1.57 | 0.11 | 441 MB |
| `numpy` | cpu | 47.91* | 45.48* | 1.81 | 0.10 | 441 MB |
| `rust` (core-rs) | cpu | 4.60 | 2.72 | 1.41 | 0.10 | 441 MB |
| `torch-gpu` | cpu | 4.69 | 3.59 | 1.15 | 0.07 | 1.79 GB |
| `rust` (core-rs) | cuda | 3.77 | 2.06 | 1.53 | 0.07 | 1.43 GB |
| `torch-gpu` | cuda | 4.04 | 2.49 | 1.09 | 0.07 | 1.80 GB |

\* the NumPy row is the most load-sensitive: it swung between 26 s and 70 s
across repeats on the loaded host (11.4 s median on a quieter run), while the
Rust row stayed at 4.4-4.8 s in every run. The GPU rows are medians of two.

The head fit is the whole job: 50.1 s of the 53.1 s torch row. The Rust kernel
(`core-rs rb_train_head`) keeps the frozen class rows' logits constant - they
cannot move by contract - so a step costs one `n*d*k` forward and one `k*n*d`
backward for the `k` trainable rows instead of torch's three `n*d*C` matmuls,
and it never materialises dX or the frozen probabilities. With 102 of 104
classes frozen, `k = 2`. Its thread sweep on the same tensors is 1.39 s at 1
thread, 0.45 s at 4, 0.28 s at 8, 0.34 s at 16 (the shipped default is 8).
The CUDA torch rows are close because a batched `n x C` matmul is cheap on the
GPU, but they carry a ~1.8 GB CUDA context and lose the whole gain as soon as
the class space grows (more trainable rows, more state).

The `numpy` backend is the same frozen-row algorithm without Rust, for hosts
where core-rs has not been built; it is the slowest CPU option that still
beats torch, because NumPy's per-op overhead is paid 800 times per fit.
Skipped features and re-scored rows cost the same in every backend.
