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
