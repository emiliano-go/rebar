# Quality-model fixes: keyword-free augmentation, recalibration, OOD guard, route_many

Worktree: /home/eclipse/Documents/GitHub/rebar-semantic-fixes (branch semantic-router-fixes, base commit 461afc5). Not committed.

## What changed

- `organ/semantic_autotrain.py`
  - `synthesize_spec_examples(..., kw_aug=0)` generates deterministic meaning-preserving paraphrases per synthesized positive row: wrappers, leading-verb synonyms, structural rewrites, word order, and keyboard typos (same transform families as the T3 builder, but train-side only; T3 labels are never read).
  - New gate config keys: `kw_aug_per_base` (default 2) and `full_rebuild` (default False). `full_rebuild=True` synthesizes all tools/actions instead of only missing classes and trains all class rows instead of freezing old classes, so old tools also see keyword-free augmentation.
- `organ/semantic_route.py`
  - OOD guard `MIN_ALNUM_SHARE` raised 0.6 -> 0.75 (rejects punctuation-heavy junk such as `"'; DROP TABLE users; --"`, alnum share 0.737). Val positives min share 0.857, train 0.861, T3 positives min 0.90; OOD gates still pass.
  - `route_many()` fix (requested by screens agent): results are kept in a call-local dict while batching instead of being read back from the bounded 512-entry `_CACHE`, so >512 distinct inputs no longer lose early results to LRU eviction.
- `tool_system/semantic_route_test.py`
  - Added gate `route_many >512 inputs parity (no cache eviction loss)` (520 distinct inputs, single vs batch parity).
- `organ/semantic_head.npz`
  - New 27-tool/102-class artifact rebuilt from the previous shipped head with `full_rebuild=True, kw_aug_per_base=2` (133 s wall, 3206 synthetic rows: 1917 train / 525 holdout / 10 negative holdout). Decision policy tau=0.46, margin_tau=0.36.
  - New sha256 `782ac17fdc193d1b518388d45579c5dda70e1dcd765ab0ed7f279819ddc7ec5f`, 144556 bytes.
  - Previous shipped artifact backup: `research/jepa/pilot/exp/quality/organ_head_before.npz` (sha256 `d60452eb28f8c12531ddab33be59994a89cb61c0ba29531b0bf7c4ea3067cafc`, 152072 bytes).
  - Retrain report: `research/jepa/pilot/exp/quality/rebuild1/status.json`.

## Retrain gates (old 6-tool val) — before vs after

| metric | baseline head | rebuilt head |
|---|---|---|
| tau / margin | 0.02 / 0.22 | 0.46 / 0.36 |
| val all_top1 | 0.8071 | 0.8043 |
| val conditional_top1 | 0.8904 | 0.8970 |
| val false_route_rate | 0.01 | 0.01 |
| val abstention_rate_positives | 0.2417 | 0.2250 |
| val routed count | 456 | 466 |

New-class synthetic holdout: top1 0.6838, recall@3 0.9143 (gates >=0.60 / >=0.75). Held-out negatives: runtime false-route 0/10; passed.

## T3 keyword-free eval (678 positives, 64 negatives) — before vs after

Evaluated with `research/jepa/pilot/exp/quality/eval_candidate.py` (route() policy replicated from guarded probs; fixed route_many semantics). Baseline numbers differ from FINDINGS_t3 (.184/.137/.243) because that run used route_many and hit the >512 cache-eviction bug.

| metric | baseline head | rebuilt head |
|---|---|---|
| routed share | 0.3171 | 0.4543 |
| tool top-1 | 0.2419 | 0.3805 |
| action top-1 | 0.1814 | 0.2802 |
| raw argmax tool | 0.5162 | 0.6593 |
| raw argmax action | 0.3201 | 0.4115 |
| conditional tool (routed) | 0.7628 | 0.8377 |
| conditional action (routed) | 0.5721 | 0.6169 |
| negatives routed | 0.0156 (1/64) | 0.0156 (1/64) |
| negation FRR | 0/30 | 0/30 |
| off-topic FRR | 1/20 | 1/20 |
| junk FRR | 0/14 | 0/14 |

Baseline rejection diagnosis on T3 positives (tau .02/margin .22): 173 predicted `none:none`, 290 rejected by margin, 215 routed (of which tool correct 125, joint correct 93).

Residual routed negative: off-topic math `"what is 17 times 4"` -> `expenses:create`. SQL/punctuation junk is rejected by the guard.

## Suites run after installing the artifact (taskset -c 2, OMP=1)

- `tool_system/semantic_route_test.py` -> `SEMANTIC-ROUTE-OK` (incl. new >512 gate, OOD, in-process/cross-process swap).
- `tool_system/semantic_fallback_test.py` -> `SEMANTIC-FALLBACK-OK`.
- `tool_system/semantic_autotrain_test.py` -> `SEMANTIC-AUTOTRAIN-OK`.
- `tool_system/semantic_autotrain_hookup_test.py` -> `SEMANTIC-AUTOTRAIN-HOOKUP-OK`.

## Commands

```
# rebuild candidate on temp copy (kept shipped artifact untouched until gates pass)
cp organ/semantic_head.npz research/jepa/pilot/exp/quality/head_cand.npz
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python - <<'PY'
from organ import semantic_autotrain as at
at.retrain(at.load_tools(), artifact_path='research/jepa/pilot/exp/quality/head_cand.npz',
           out_dir='research/jepa/pilot/exp/quality/rebuild1',
           gate_config={'full_rebuild': True, 'kw_aug_per_base': 2})
PY
# evaluate T3 (route policy + raw)
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python research/jepa/pilot/exp/quality/eval_candidate.py
# suites
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python tool_system/semantic_route_test.py
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python tool_system/semantic_fallback_test.py
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python tool_system/semantic_autotrain_test.py
OMP_NUM_THREADS=1 taskset -c 2 .venv/bin/python tool_system/semantic_autotrain_hookup_test.py
```

## Residual failures / risks

- Off-topic arithmetic still routes as `expenses:create` (`what is 17 times 4`), 1/64 T3 negatives (FRR 0.0156, within the <=0.02 ideal).
- An experiment adding 12 arithmetic/junk negatives to `_OFF_TOPIC` (rebuild2) was rejected: val all-row top-1 0.7829 < 0.79 and held-out negative FRR 0.1429 > 0.05. Those extra negatives were reverted; hardening them needs a larger, balanced train-side negative set.
- route() still abstains on ~54.6% of T3 positives (T3 is typo-heavy; pure semantic paraphrases without typos are still uncovered).
- Raw joint action accuracy on T3 is 0.412; right-tool/wrong-action remains the largest quality gap.
- T3 eval here is route-policy/raw, not a full real-`handle` run after the artifact change; full handle/T1/T2 matrices were not rerun in this task. (Screens agent changed `core_py/handle_core.py`; that file is outside this task's ownership.)
- `route_many` test now embeds 520 extra inputs, which lengthens `semantic_route_test.py` by several seconds.
- Scratch/results under `research/jepa/pilot/exp/quality/` (diag.py, eval_candidate.py, eval_*.json, rebuild1/, rebuild2/ rejected status, artifact backups).
