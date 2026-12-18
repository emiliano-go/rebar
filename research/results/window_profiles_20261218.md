# Window profiles: inventory and measurements (18/12/2026)

Worktree: `/data/agent-work/wt-window-profiles` on branch `window-profiles`
from `origin/master` at `099ff9a`. Host: AMD Ryzen 7 5800X, 32 GB RAM,
RTX 3070 8 GB. Torch measurements used
`/home/eclipse/.venvs/rebar-gpu/bin/python` (torch 2.15.0+cu132).

## The two numbers

| concept | what it is | trained values | where it lives |
|---|---|---|---|
| attention window | local attention reach in bytes; sizes the carried keys and the mask | 128 (shipped baseline), 2048 (2k arm) | `arm_kw.window/carry/win_kv` in the checkpoint, geometry in the Rust dump |
| document context window | how much document a reader may be handed; retrieval/context budget | 32k default, 16k explicit override (64/128 KiB of archive text) | deployment settings, not a model property |

They are separate records end to end: `core_py/window_profiles.py`
(`attention_profile()` vs `document_profile()`), separate settings keys
(`attention_window`, `doc_window`), separate commands (`window`, `docwindow`)
and separate health fields. No report calls 16k/32k an attention window.

## Inventory

### Trained attention profiles

| profile | checkpoint | window / carry / win_kv | tile | params / layers | training | Rust dump |
|---|---|---|---|---|---|---|
| 128 | `models/rebar-intent-v3d.pt` (shipped) | 128 / 128 / 128 | 64 | 3.08M / 8 | 4000 steps from `rebar8_v6_clean` | present beside the arm (`<ckpt>.rs.bin/.rs.json`) |
| 2k | `/data/ornith-byte/reason_arm8w2048.pt` | 2048 / 2048 / 2048 | 256 | 3.08M / 8 | 2400 steps from `reason_arm7w1024` on `reason_long_v6`, seq 2048 (`run_arm8w2048.sh`) | **missing**; generated for this work at `/data/agent-work/window-profiles-work/dumps/reason_arm8w2048.pt.rs.bin` (geometry 2048/256/64) |

Other artifacts that record a 2k attention window:

- `/data/ornith-byte/reason_arm8w2048-step{200..2400}.pt` - intermediate saves of the arm above.
- `/data/ornith-byte/rebar8_v6_win2048.pt` - 300 steps, `arm_kw` has `window: 2048` but no carry/win_kv/tile.
- `/data/ornith-byte/rebar8_v6_win16k_w2048.pt` - 120 steps, same incomplete geometry; the 128-window control beside it is `rebar8_v6_win16k_w128.pt`.
- `/data/ornith-byte/xctx/s1/w128-s1.pt` - 128-window baseline training artifact.

### Experimental long-reach checkpoints (not the delivered attention profiles)

These are real trained artifacts whose own metadata records large attention
windows. They are listed for the inventory and are **not** wired as attention
profiles: the delivered configuration treats 16k/32k as document context, and
nothing in the UI or health payload calls these "trained attention 16k/32k".

| family | count | recorded window / carry / win_kv | params | latest |
|---|---:|---|---:|---|
| `xctx/s2r16k` | 22 | 16384 / 16384 / 16384 | 3.11M | `s2r16k-c0b-w16384.pt` (step 2500) |
| `xctx/s2r32k` | 10 | 32768 / 32768 / 32768 | 3.11M | `s2r32k-w32768-step1250.pt` |
| `xctx/s2e16`, `s2e16c` | 10 | 16384 / 4096 / 4096 (summarised carry) | 3.09-3.10M | `s2e16c-w16384-step1500.pt` |
| `xctx/s2r8k*`, `s2p8k`, `s2e` | 60+ | 8192 / 8192 / 8192 | 3.08M | `s2r8k5-w8192-step4000.pt` |
| `xctx/decv2..decv4` | 21 | 1024 / 1024 / 1024 | 3.08M | `decv4.pt` (has `.rs.bin`) |

### Document context (16k/32k)

The document window is a budget, so it needs no separate checkpoint. The
16k/32k choices are `core_py/window_profiles.DOCUMENT_CHOICES`: 64 KiB and
128 KiB of archive text, the consumer's existing presets, which assume the
corpus's usual ~4 bytes per token. 32k is the only default
(`DOCUMENT_DEFAULT`, and `harness_caps` returns it for every machine); 16k is
an explicit override for low-memory hardware and nothing selects it
automatically. `REBAR_DOC_CONTEXT_BUDGET` still sets an exact byte budget and
is reported as a custom profile.

Quality at the two budgets is now measured rather than assumed:
`perf/bench_doc_context_quality.py` builds deterministic long-document,
multi-document, table, XML, EPUB, PDF, DOCX, conflict and aggregation
corpora and records reach, answer accuracy, citation, latency, memory and
drops at 16k/32k/1m. On master, a needle at 90% of a 400 KB single-section
document was unreachable at both budgets (0/6 reach at 16k, 1/6 at 32k); the
branch's match-window and fair-share context assembly takes long-document
reach/answer to 6/6 and multi-document citation to 7/7 at both budgets, and
`doc_context_test` gates that 32k never admits fewer sources than 16k. The before/after table and the remaining
gaps (cross-document multi-hop join, query-visible version conflicts) live in
`perf/README.md`. A long-document
reader can be pointed at any long arm with `REBAR_LONG_CKPT` (default
`xctx/s2r8k5/s2r8k5-w8192-step3500.pt`); the measured cost of a 32 KB page at
batch 1 is 5.28 GB, recorded in `training/read_path.py`'s `--doc-budget` help,
which is why the auto choice halves the budget below that much available
memory.

### What is missing

- No Rust dump or sidecar shipped with the 2k arm; the dump used here was
  generated from it and lives outside the repo.
- The shipped 128 arm records no `arm_kw.window`; 128 is the documented
  default. Its sidecar geometry does record 128/64/64.
- No validated document-window evaluation for 16k vs 32k yet; the numbers in
  hand are the reader's measured memory cost, not a quality curve.
- Several 2k artifacts (`rebar8_v6_win2048`, `rebar8_v6_win16k_w2048`) record a
  window but no carry/tile, so the loader infers the bank from the window.

## Using it

```
# attention: trained 2k profile (also selects the 2k arm)
REBAR_WINDOW_PROFILE=2k REBAR_DUMP_2K=<dump> REBAR_DECODER=1 ...

# attention: auto (smallest trained window that spans the working set and fits memory)
REBAR_ATTENTION_WINDOW=auto ...

# document context: 32k budget, attention unchanged
REBAR_DOC_CONTEXT_WINDOW=32k ...

# explicit experiment, labelled extrapolated everywhere, refused without this
REBAR_WINDOW=4096 REBAR_ALLOW_EXTRAPOLATED_WINDOW=1 ...
```

Settings surface: `window 2k`, `window auto`, `window status`,
`docwindow 32k`, `docwindow status`. Health: `organ/decoder.py:stats()` carries
`windowProfile`, `docWindow`, `loadedWindow`, `windowMatch`; the API cost
payload carries the same pair under `window` (attention/document/loaded/match).

## Measurements

`perf/bench_window_profiles.py`, one 1 KB prompt, 16 generated bytes, each arm
on its own validation set (4 rows, exact match after normalisation):

| profile | window | torch prefill | torch decode | Rust prefill | Rust decode | RSS | carried KV | exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 330 ms | 5.3 ms | 137 ms | 0.5 ms | 579 MB | 1.1 MB | 3/4 |
| 2k | 2,048 | 376 ms | 7.2 ms | 129 ms | 1.0 ms | 622 MB | 16.8 MB | 3/4 |

Reading it: the 128 row is the intent arm on `intent/val.jsonl`, the 2k row is
the reason arm on `reason_long_v6/val.jsonl`; the exact column says each arm
still answers at its reach, not that one arm beats the other. The carried KV
is the ring the window implies (window x 128 x 8 layers x k+v x f32): 16x from
128 to 2k, and it is the part that grows with reach. Torch decode rises from
5.3 to 7.2 ms from 128 to 2k; the Rust stepper stays at or below 1 ms on both,
because this host serves from Rust. The document budget is not in
this table because it is not a reach.

Parity and profile gates: `tool_system/window_profile_test.py` (34 gates: the
trained set, refusal, fallback, auto choice, doc/attention separation, the
command surface, and Rust/torch pick parity at 2k on a 378-byte prompt).

## Commands and exit codes

| command | exit |
|---|---|
| `git fetch origin` in the main checkout | 0 |
| `git worktree add /data/agent-work/wt-window-profiles -b window-profiles origin/master` | 0 |
| `cargo build --release --manifest-path decoder-rs/Cargo.toml` | 0 (33.7 s) |
| `dump_decoder_weights.py` on the 2k arm -> 2k dump | 0 (135 tensors, 3,079,960 floats) |
| `/home/eclipse/.venvs/rebar-gpu/bin/python tool_system/window_profile_test.py` | 0 (34/34) |
| `/home/eclipse/.venvs/rebar-gpu/bin/python tool_system/decoder_geometry_test.py` | 0 (14/14) |
| `/home/eclipse/Documents/GitHub/rebar/.venv/bin/python tool_system/multiuser_api_isolation_test.py` | 0 |
| `/home/eclipse/.venvs/rebar-gpu/bin/python perf/bench_window_profiles.py ...` | 0 |

## Residual

- Quality rows are n=4 per arm; they are smoke evidence, not a quality curve.
  A proper curve needs the long validation sets scored by `eval_window.py` at
  each profile, which is minutes per arm, not seconds.
- The 2k dump is not committed (checkpoints and dumps are not repository
  content); the profile points at it by path, and a deployment without it
  serves the 2k arm on torch and reports `dump_present: false`.
- 16k/32k document quality is measured by `perf/bench_doc_context_quality.py`
  (see `perf/README.md`); the remaining gaps are cross-document multi-hop joins
  and query-visible version conflicts. The 32k reader's memory cost is still
  the 5.28 GB page figure above, unchanged by retrieval quality.
- The 2k arm's own `arm_kw` records `trace_format: 1`; the Rust path served it
  in the parity test, but trace hand-off remains a torch-only serving feature.
