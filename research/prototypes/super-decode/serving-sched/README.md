# Serving-scheduler prototypes

CPU-only artifacts for the serving findings (18, 22-27). No product code.

| File | What it does | Output |
|---|---|---|
| `sched_sim.py` | Poisson sessions, serial vs phase vs chunked/unified prefill-decode packing on measured T(n) | JSON lines |
| `mixed_packer.py` | Exact row counting (decode rows + prefill tokens) with the J1-J3 acceptance test | JSON lines |
| `deadline_floor.py` | Interactive/background classes, `bg_cap`, decode floor, per-token and end-to-end latency | JSON lines |
| `interleaved_rerun.sh` | 8-round f32/f16 servegate rerun with alternating order; medians and ratios | `rerun/*.txt` |

Measured constants used: decode T(n) = 4.70 + 0.185n ms (ridge ~25 rows) from the multirow test; prefill 0.0483 ms/token (20.7k tok/s reported). The linear model is known to fail above 64 rows (finding 30); the quadratic fit T(n)=2.863+0.07532n+0.000599n^2 is preferred for cap advice (peak ~69 rows).

Rules: numbers from these scripts are modeled unless a test under `research/testing/super-decode/` measured them. Do not quote a modeled number as measured.
