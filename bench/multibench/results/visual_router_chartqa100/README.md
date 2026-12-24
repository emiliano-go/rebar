# Visual-intent router: ChartQA slices

Router branch: `opt/visual-router`, currently including chart-reader
`d9bd2ac3` (plus the earlier `430175ee`). These are unmodified
`run_vision.run_chartqa(limit)` result objects for ChartQA validation (data
cached at `/data/agent-work/tmp/multibench-data/chartqa_val.parquet`).

## Result files (first 100)

| file | tree | relaxed | exact | official |
|---|---|---|---|---|
| `before.json` | master `0a8fb7e1` | 0.12 | 0.03 | 0.03 |
| `after.json` | router alone, old chart-reader | 0.15 | 0.03 | 0.03 |
| `after_no_geom.json` | router alone, geometry disabled/absent | 0.14 | 0.03 | 0.03 |
| `chart_reader.json` | `opt/chart-reader` `d9bd2ac3` | 0.25 | 0.16 | 0.16 |
| `merged.json` | router + `d9bd2ac3` | 0.26 | 0.16 | 0.16 |

Merged vs baseline on this probe: 16 relaxed wins / 2 losses, 13 exact wins /
0 exact losses; 14 of 88 failures removed (15.9%). This probe clears the 10%
failure-class bar, but a 100-row slice is only a probe.

## Result files (full ChartQA 500)

| file | tree | relaxed | exact | official |
|---|---|---|---|---|
| `../visual_router_chartqa500/baseline.json` | master `0a8fb7e1` | 0.088 | 0.026 | 0.026 |
| `../visual_router_chartqa500/chart_reader.json` | `opt/chart-reader` `d9bd2ac3` | 0.128 | 0.082 | 0.082 |
| `../visual_router_chartqa500/merged.json` | router + `d9bd2ac3` | 0.136 | 0.082 | 0.082 |

Full 500 paired result:
- Merged vs baseline: 43 relaxed wins / 19 losses, 36 exact wins / 8 exact
  losses. 24 of 456 failures removed = **5.3%**, below the 10% bar (and +4.8
  relaxed points is below the 10-point bar).
- Merged vs chart-reader alone: 4 relaxed wins / 0 losses, 0 exact wins / 0
  exact losses. Routing preserves the chart-reader result and adds four
  relaxed answers.
- Oracle routing ceiling between the baseline and merged answers: 0.174
  relaxed, still below 0.188. The remaining loss is chart-reader answer
  accuracy (222 wrong chart-reader answers in the merged run), not routing.

## Reproduce

Baseline (old tree):

```bash
git worktree add --detach /tmp/rebar-visual-baseline 0a8fb7e1
python3 - <<'PY'
import json, sys
sys.path.insert(0, "/tmp/rebar-visual-baseline")
sys.path.insert(0, "/tmp/rebar-visual-baseline/bench/multibench")
import run_vision
run_vision.configure_env()
run_vision._PREFILL_WORKERS = 4
json.dump(run_vision.run_chartqa(500), open("/tmp/chartqa_before.json", "w"), indent=1)
PY
```

Merged (this branch):

```bash
cd /data/agent-work/wt-visual-router
(cd organ-rs && cargo build --release)   # writes organ-rs/target/release/librebar_organ.so
python3 - <<'PY'
import json, sys
sys.path.insert(0, "/data/agent-work/wt-visual-router")
sys.path.insert(0, "/data/agent-work/wt-visual-router/bench/multibench")
import run_vision
run_vision.configure_env()
run_vision._PREFILL_WORKERS = 4
json.dump(run_vision.run_chartqa(500), open("/tmp/chartqa_merged.json", "w"), indent=1)
PY
```

Use `run_chartqa(100)` for the probe. No-geometry fallback: prefix the command
with `REBAR_CHART_GEOM=0`.

## Chart-geometry library path

`organ/visual_chart_geom.py` searches, in order:

1. `$REBAR_ORGAN_RS_LIB`
2. `<repo>/organ-rs/target/release/librebar_organ.so`
3. `<repo>/organ-rs/target/debug/librebar_organ.so`

Build with `cd organ-rs && cargo build --release`. If the library is absent,
`answer_chart` falls back to OCR text pairing; the gain is smaller but not
silently replaced by a different answer.
