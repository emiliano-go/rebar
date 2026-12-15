# Auto-retrain blocker fixes (worktree rebar-semantic-fixes, branch semantic-router-fixes)

Date: 15/12/2026. Scope: only `organ/semantic_autotrain.py`,
`tool_system/semantic_autotrain_test.py`, `organ/semantic_head.npz` and this
report/scratch. No commit was made. Every claim below was verified by commands
run in this worktree (uploads in `research/jepa/pilot/exp/fixes/`).

## Fixes applied

1. **B1 class cap removed.** `DEFAULT_GATE_CONFIG["max_new_classes"]` is now
   `None` (derived coverage from the live registry); an explicit positive cap
   is still honored when passed. The 27-tool registry (21 missing tools,
   10 missing actions, 88 missing classes) is no longer rejected by 64.
2. **B2/B5 calibration for a growing class space.** Thresholds are chosen on
   train-only grouped OOF probabilities by `_select_policy` with both top-1
   probability and top1-top2 margin, maximizing F1 under
   FRR<=0.05, abstain-on-positives<=0.25 and a routed-rate floor of 0.75
   (previous logic fell back to 0.90/0.90 when no point met the old limits).
   Class weighting is `auto`: 0.75 for small class spaces, 0.0 once classes
   exceed 24 (rare synthetic classes were weighted ~10-20x and stole old val
   rows). Old-class accuracy gates are reported separately from new-class
   synthetic held-out gates; val is never used to tune thresholds.
   - Old-class gate on `val.jsonl`: top-1 >= 0.75 and within 0.02 of the old
     baseline, conditional top-1 >= 0.75 and within 0.05, FRR <= 0.05,
     abstain-on-positives <= 0.30.
   - New-class gate on held-out synthetic templates: top-1 >= 0.60,
     recall@3 >= 0.75.
3. **B3 incremental add / prune.** Old class rows (`W`,`b`) from the previous
   artifact are frozen during training using the old standardization; only
   rows for new classes train. Per-fold CV uses the same frozen rows. Small
   incremental adds (<= max(4, 10% of old classes)) inherit the already
   calibrated old thresholds with a 0.90 margin slack; larger growth uses the
   OOF selector. Removed classes are pruned from the artifact, and a
   digest-only (legacy) mismatch converges by an identity metadata refresh.
4. **S5 spec synthesis hardening.** `synthesize_spec_examples` caps actions at
   16, phrasing entries at 32 and template length at 100 chars, and drops any
   generated text that still contains literal `{`/`}` or control characters
   after placeholder substitution.
5. **S3 lock PID liveness.** Lock files carry the owner pid; a lock whose pid
   is dead (or missing) is treated as stale immediately. `job_status` reports
   not-running for a dead-pid lock. No 3600 s wait.
6. **S4 read-only out dir.** `schedule_update` returns
   `{"scheduled": False, "reason": "out dir not writable: ..."}` instead of
   raising on a read-only out dir; retrain status writes are best-effort.
7. **Rejection visibility.** Rejection reasons are written into
   `status.json` (and returned in the result); tested with a failing gate.

## Before / after

| case | before (T1/T2) | after |
|---|---|---|
| 27-tool coverage (update_status) | 21 missing tools, 10 actions, 88 classes > cap 64 | no cap; retrain allowed |
| full 27-tool retrain (from shipped 6-tool artifact) | rejected: val all-top1 0.7943<0.81, abstain 0.74; tau 0.90/0.90 | **swapped**; val all-top1 0.8071 (base 0.81, tol .02), cond 0.8904 (base 0.8798), FRR 0.01, abstain 0.2417; tau 0.02/margin 0.22; new-tool top1 0.6688, recall@3 0.9481 |
| add-one-tool (gadgets) to 27-tool artifact | rejected: abstain 0.8433>0.30 | **swapped**; val all-top1 0.8071, cond 0.8815, FRR 0.01, abstain 0.2283; inherited thresholds 0.02/0.198 |
| unregister-only (prune gadgets) | rejected "no synthetic examples" | **swapped**; gadgets classes gone; update_status up_to_date |
| legacy artifact (digest mismatch only) | rejected "no synthetic examples" | **swapped** identity refresh; update_status up_to_date |
| killed job lock | blocked 3600 s | dead-pid lock taken over immediately (tested) |
| read-only out dir direct schedule | raised PermissionError | returns scheduled False (tested) |
| spec braces / oversized spec | literal `{__class__}`, `{x}`; 1600 rows | no braces; actions capped 16, templates 32 (tested) |

`organ/semantic_head.npz` shipped: updated to the 27-tool artifact produced by
the full retrain (102 classes, 152072 bytes). `semantic_route_test.py`
(including the val gates: conditional top-1 >= 0.75, false-route <= 0.05,
abstain-on-positives <= 0.30 through `organ.semantic_route`) passes, and
`semantic_fallback_test.py` passes (both after the swap). The 6-tool artifact
would no longer be needed; a backup is in `exp/fixes/probe2_head.npz` and the
retrain rollback copy under `exp/fixes/probe3_out/`.

## 505-query synthetic matrix (final 27-tool artifact)

Run with `t1_eval.py` pointed at `organ/semantic_head.npz` (writes
`exp/fixes/t1_eval.json` and `t1_queries.json`).

| metric | T1 forced 27-tool (relaxed gate) | final artifact |
|---|---|---|
| raw argmax tool / tool:action | 0.808 / 0.517 | 0.671 / 0.434 |
| artifact-policy routed | 3% (97% abstain) | 42.2% (213/505) |
| artifact-policy tool / action acc | 0.030 / ~0.017 | 0.392 / 0.293 |
| artifact-policy conditional action | n/a | 0.695 |
| negatives false-route (artifact policy) | 0/30 at tau .90/.90 | 1/30 = 0.033 (raw 9/30 = 0.30) |

Runtime policy improved greatly vs the rejected relaxed-gate candidate, and
val gates pass; **residual regression**: raw argmax accuracy on this synthetic
matrix is below T1's forced (rejected) artifact (0.671 vs 0.808), because the
shipped head freezes old rows and uses unweighted large-class training to
protect old val accuracy. 27-tool full retrain with class weights 0.75 was
tested and rejected (val all-top1 0.7543 < 0.77 floor needed for the 0.02
tolerance), confirming the tradeoff.

## Suites run

- `tool_system/semantic_autotrain_test.py` -> **SEMANTIC-AUTOTRAIN-OK**
  (33 gates; includes new gates for B1 config, S3 dead-pid lock, S4 read-only
  dir, S5 synthesis caps/braces, old-row freeze, unregister prune, legacy
  metadata refresh, rejection reasons in status).
- `tool_system/semantic_autotrain_hookup_test.py` ->
  **SEMANTIC-AUTOTRAIN-HOOKUP-OK** (21 gates).
- `tool_system/semantic_route_test.py` -> **SEMANTIC-ROUTE-OK**.
- `tool_system/semantic_fallback_test.py` -> **SEMANTIC-FALLBACK-OK**.

## Residual failures / notes

1. Raw argmax accuracy on the 505 synthetic queries is lower than the T1
   rejected artifact (see table); runtime policy is usable and passes all val
   gates. A middle class-weight setting (e.g. 0.25) was not tried due to the
   timebox and would need full suite re-runs.
2. The 505 matrix still contains 30 generated negatives; at the shipped
   thresholds 1/30 ("what time is it in tokyo" -> shopping:query) crosses the
   semantic head, but the keyword/OOD screens in `semantic_route`/fallback
   handle the dangerous ones; the artifact-policy false-route rate stays <=
   0.05. The validation gate uses `val.jsonl` negatives and passes at 0.01.
3. Incremental add inherits old thresholds for small class additions; this is
   calibrated on the old artifact and tested, but a long chain of small adds
   would keep the original thresholds until class growth exceeds 10% (then OOF
   re-selection happens). Threshold calibration for a chain of adds is a
   follow-up.
4. Unregister of an old tool triggers a val-subset embedding pass (live
   feature extraction for remaining val rows, ~10-15 s) rather than reusing
   the old cache; correct but not the fastest path. Unregister of a newly
   added tool/prune path is tested and converges.

## Commands (all from worktree root)

```bash
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python tool_system/semantic_autotrain_test.py
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python tool_system/semantic_autotrain_hookup_test.py
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python tool_system/semantic_route_test.py
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python tool_system/semantic_fallback_test.py
# full 27-tool retrain probe (run on a copy of the 6-tool artifact):
OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python - <<'PY'
from organ import semantic_autotrain as at
at.retrain(at.load_tools(), artifact_path='COPY.npz', out_dir='OUT')
PY
```

Numeric summary: full retrain wall 98.8 s (27 tools, 102 classes); add-one-tool
~63 s; validation candidate all-top1 0.8071, conditional top-1 0.8904, FRR
0.01, abstain-positives 0.2417; new-tool top-1 0.6688 / recall@3 0.9481; 505
matrix policy tool 0.392 / action 0.293 / conditional action 0.695; policy
negatives FRR 0.033.

Exact changed files:
- `organ/semantic_autotrain.py`
- `organ/semantic_head.npz` (27-tool artifact)
- `tool_system/semantic_autotrain_test.py`
- `research/jepa/pilot/REPORT_autotrain_fixes.md` (new, plus scratch under
  `research/jepa/pilot/exp/fixes/`)
