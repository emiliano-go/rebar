# Visual-intent router: ChartQA first-100 slice

Router change: `opt/visual-router`, commit `b9173f3e` (base `0a8fb7e1`).
These are the unmodified `run_vision.run_chartqa(100)` result objects for the
first 100 ChartQA validation rows (data cached at
`/data/agent-work/tmp/multibench-data/chartqa_val.parquet`).

## Result files

| file | tree | chart geometry | relaxed | exact | official |
|---|---|---|---|---|---|
| `before.json` | master `0a8fb7e1` | n/a (chart reader ran on keywords only, no image) | 0.12 | 0.03 | 0.03 |
| `after.json` | `opt/visual-router` | Rust lib present | 0.15 | 0.03 | 0.03 |
| `after_no_geom.json` | `opt/visual-router` | disabled/absent, text pairing fallback | 0.14 | 0.03 | 0.03 |

Counts on the same slice: `ocr_idf_typed` 39 -> 18 (lib) / 20 (no lib),
chart-reader answers on non-keyword questions 0 -> 31 (lib) / 27 (no lib).

## Reproduce

Baseline (old tree, no router change):

```bash
git worktree add /tmp/rebar-visual-baseline 0a8fb7e1
cd /tmp/rebar-visual-baseline
python3 - <<'PY'
import json, sys
sys.path.insert(0, "bench/multibench")
import run_vision
run_vision._PREFILL_WORKERS = 4
json.dump(run_vision.run_chartqa(100), open("/tmp/chartqa_before.json", "w"), indent=1)
PY
```

After (this branch):

```bash
cd /data/agent-work/wt-visual-router
(cd organ-rs && cargo build --release)   # writes organ-rs/target/release/librebar_organ.so
python3 - <<'PY'
import json, sys
sys.path.insert(0, "bench/multibench")
import run_vision
run_vision._PREFILL_WORKERS = 4
json.dump(run_vision.run_chartqa(100), open("/tmp/chartqa_after.json", "w"), indent=1)
PY
```

No-geometry fallback (same branch): prefix the Python command with
`REBAR_CHART_GEOM=0`.

## Chart-geometry library path

`organ/visual_chart_geom.py` searches, in order:

1. `$REBAR_ORGAN_RS_LIB`
2. `<repo>/organ-rs/target/release/librebar_organ.so`
3. `<repo>/organ-rs/target/debug/librebar_organ.so`

Build with `cd organ-rs && cargo build --release` from the checkout root. If
the library is absent or declines to answer, `answer_chart` falls back to the
OCR text pairing (`after_no_geom.json`, 14% vs 15%); this does not fail loudly,
so build the library for the full gain.
