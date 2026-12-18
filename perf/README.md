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

## `bench_doc_context_quality.py` - document context at the shipping budgets

`bench_doc_context.py` measures one small corpus at 64k/128k. This probe is
the shipping question: at 16 KiB and 32 KiB (and a 1 MiB control), across
document sizes and formats, how much planted evidence is reachable, how often
the consumer answers it, and whether the citation names the right document -
plus latency, memory and budget drops. Corpora are generated deterministically
(no checked-in answer key) and every question is phrased from topic words only,
so the gold value never appears in the question. Formats: Markdown (single
400 KB and 2 MB documents), multi-document Markdown, CSV table, XML feed, EPUB,
PDF, DOCX, a two-version conflict and a cross-document aggregation.

```bash
TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_doc_context_quality.py \
    --json-out /data/agent-work/tmp/doc_quality.json
# one corpus, one budget: --only long-md-400k --budgets 16k
```

Measured 18/12/2026 on the RTX 3070 host (AMD Ryzen 7 5800X, 32 GB), repeats=1,
Rust organ from source. `master` (5d2dc79) vs branch `docwindow-quality`;
cells are `passes/total -> passes/total`, reach = gold inside retrieved text,
answer = consumer value carries the gold, cite = required source documents in
the package provenance:

| corpus | budget | reach | answer | cite |
|---|---|---:|---:|---:|
| long-md-400k | 16k | 0/6 -> 6/6 | 0/6 -> 6/6 | 6/6 -> 6/6 |
| long-md-400k | 32k | 1/6 -> 6/6 | 0/6 -> 6/6 | 6/6 -> 6/6 |
| long-md-2m | 16k | 0/6 -> 6/6 | 1/6 -> 6/6 | 6/6 -> 6/6 |
| long-md-2m | 32k | 0/6 -> 6/6 | 1/6 -> 6/6 | 6/6 -> 6/6 |
| multi-doc | 16k | 0/7 -> 7/7 | 0/7 -> 1/7 | 0/7 -> 7/7 |
| multi-doc | 32k | 3/7 -> 7/7 | 0/7 -> 1/7 | 3/7 -> 7/7 |
| table-csv | 16k | 0/1 -> 1/1 | 0/1 -> 1/1 | 1/1 -> 1/1 |
| table-csv | 32k | 1/1 -> 1/1 | 0/1 -> 1/1 | 1/1 -> 1/1 |
| epub / pdf / docx | 16k | 0/1 -> 1/1 each | 1/1 -> 1/1 each | 1/1 -> 1/1 each |
| conflict (two versions) | 16k/32k | 1/1 -> 1/1 | 0/1 -> 1/1 | 1/1 -> 1/1 |
| aggregate (12 invoices) | 16k | 0/1 -> 0/1 | 0/1 -> 0/1 (partial) | - |
| aggregate (12 invoices) | 32k | 0/1 -> 0/1 | 1/1 -> 1/1 | - |

Reading it: the prefix excerpt was the whole 16k/32k story - a needle at 90% of
a long document was unreachable at both budgets (0/6), and the consumer then
answered with the first matching sentence it saw. Both are fixed by the match
window plus ranked anchor lines. Multi-document citation is fixed by the fair
budget share (0/7 -> 7/7 at 16 KiB, 3/7 -> 7/7 at 32 KiB). Two rows stay
open on purpose, and the probe reports them instead of hiding them: a
cross-document multi-hop question is still refused by the one-span join gate
(1/7 answer), and a query serves only the latest version, so the package
reports no conflict (`conflicts: 0`) even when the document has two versions -
the conflict row passes only because the latest text still carries both
numbers. Version conflicts are detected for explicit refs, which
`doc_context_test` covers.
Aggregation at 16 KiB is partial by construction: 8 of 12 invoices fit, and
the row is marked partial; at 32 KiB all 12 fit and the total is exact.

Latency moved with the work: a 2 MB single-section query scans the section to
place the window, 5.45 -> 76.16 ms at 16 KiB (before: one run; after: median
of 3 with the package cache cleared, so it is retrieval and not a dict
lookup). The 400 KB document went 1.09 -> 13.84 ms. Small documents stayed at
or below a few ms.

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
