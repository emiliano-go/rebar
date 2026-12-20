# Commands and exit codes

Host: shared CPU box, load average 60-80 during the session. No GPU, no model
server, no network. Worktree `/data/agent-work/wt-test-superdecode-grammar`
(branch `test/superdecode-grammar`), `TMPDIR=/data/agent-work/tmp`.

## Worktree and build

| # | command | exit |
|---|---|---|
| 1 | `git worktree add -b test/superdecode-grammar /data/agent-work/wt-test-superdecode-grammar HEAD` | 0 |
| 2 | `cd decoder-rs && TMPDIR=/data/agent-work/tmp CARGO_TARGET_DIR=/data/agent-work/tmp/target-superdecode-grammar cargo build --release --lib` | 0 |
| 3 | `... cargo build --release --bin grammartree` | 0 |

## Grammar export

| # | command | exit |
|---|---|---|
| 4 | `python3 research/testing/super-decode/grammar/dfa_export.py` | 0 |

Outputs `dfa_battery.bin` (472 495 bytes: header + term + allowed + trans),
`dfa_battery.json`, `dfa_battery_states.json`. `states=447 start=0 terminal=64`.

## Real traces (40 BFCL prompts, greedy, current batched-forced loop)

| # | command | exit |
|---|---|---|
| 5 | `grammartree trace <ckpt.rs.bin> dfa_battery.bin prompts_bfcl40.txt 32 trace_bfcl40_seq.jsonl` | 0 |

`<ckpt.rs.bin>` = `/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`
(the worktree has no `models/`; the checkpoint is read from the main checkout).

A first run over all 400 prompts was started and killed after 5 minutes at 42
decodes: the host was too loaded. 40 prompts / 32 bytes was the bounded set.

## Tree prototype

| # | command | exit | parity |
|---|---|---|---|
| 6 | `grammartree tree ... 16 4 2 tree_b4_d2_p8.jsonl` | 0 | **8/8** |
| 7 | `grammartree tree ... 16 2 4 tree_b2_d4_p8.jsonl` | 0 | 7/8 |
| 8 | `grammartree tree ... 16 4 4` (earlier, pre-fix) | 0 | 4/8 - invalid, snapshot bug |
| 9 | `grammartree tree ... 16 1 4` (chain control) | 0 | 8/8 |
| 10 | `grammartree tree ... 16 2 2` (control) | 0 | 8/8 |

Two prototype bugs were found by the parity check and fixed in
`decoder-rs/src/bin/grammartree.rs`:
1. the fallback path picked from the last verified node's logits instead of the
   root's;
2. a node's snapshot taken *after* its row does not restore that row, which a
   sibling at the same depth overwrites before a later child is verified. The
   fixed version snapshots before the row and replays the parent byte; the
   chain control (b=1) and the b=2, D=2 control pass.

## Row scaling

| # | command | exit |
|---|---|---|
| 11 | `grammartree rowscale <ckpt.rs.bin> rowscale.csv` (default thread pool) | 0 |
| 12 | `RB_POOL=0 RB_THREADS=1 grammartree rowscale <ckpt.rs.bin> rowscale_single.csv` | 0 |

Run 11 is unusable on this host (rows=2 measured faster than rows=1 under load
60+). Run 12 is the reported curve: interleaved round-robin over n, 40 reps,
minimum CPU time.

## Aggregation

| # | command | exit |
|---|---|---|
| 13 | `python3 analyze_traces.py trace_bfcl40_seq.jsonl tree_b4_d2_p8.jsonl rowscale_single_min.csv dfa_battery_states.json` | 0 |
