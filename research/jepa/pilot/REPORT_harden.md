# Pilot phase 3 — hardening report

Date: 15/12/2026. Scope: fix every blocker/should-fix in
`REVIEW_adversarial.md` (B1–B5, S1–S4), retrain the head, extend the gate
suite. Commands run with `.venv/bin/python` on CPU, `taskset -c 6`,
`OMP_NUM_THREADS=1`.

## Result: all gates pass

`SEMANTIC-ROUTE-OK` — 21 gates, 0 failed (was 12 OK / 1 FAILED before).

| gate | result |
|---|---|
| holdout tool:action top-1 (conditional on routed positives) | **0.8327** >= 0.75 |
| holdout tool top-1 | **0.8407** >= 0.75 |
| holdout false-route on 100 negatives | **5/100 = 0.05** <= 0.05 |
| holdout abstention on positives | **17.33%** (104/600) <= 0.30 |
| polarity-negation negatives routed | **0/17** |
| effective thresholds equal artifact decision policy | OK (tau 0.56 / margin_tau 0.22) |
| low-confidence junk abstains | OK (sky/SQL/JSON/etc.) |
| wrong checkpoint (same size, 1 byte flipped) | fail-closed: available False, route None |
| tampered `classes[0]` | fail-closed |
| `route(text, tools=...)` removed tool | abstains; mapping with tool routes |
| normalization: uppercase/trailing dot/please/thanks/control chars | identical to clean |
| over-window text (5000 junk + command, command + 200 x, 121 bytes) | abstains |
| leading polarity negation | abstains |
| 4 threads x 20 calls; determinism; reset_cache; latency p50 | OK (p50 14.7 ms, p90 16.9 ms) |

## Before/after val (700 rows: 600 positives, 100 negatives)

| state | false-route /100 | abstain pos /600 | routed pos accuracy | all-row top-1 |
|---|---|---|---|---|
| shipped v1, thresholds disabled (B1) | 22 (22.0%) | 6 (1.0%) | 0.7946 | 0.7857 |
| v1 with intended thresholds applied (adversarial review) | 17 (17.0%) | 197 (32.8%) | 0.9107 | 0.7857 |
| **hardened v2** | **5 (5.0%)** | **104 (17.3%)** | **0.8327** | **0.7771** |

Negation subtype: 16 of 17 v1 false routes were `never remove X ...` at
p≈1.0; v2 routes **0/17**. The remaining 5 false routes are 3
off-topic-instruction and 2 other-no-intent texts.

Head/metrics: 14 tool:action classes; thresholds tau=0.56, margin_tau=0.22
chosen on TRAIN grouped 5-fold CV (OOF top1 0.8257, routed F1 0.8569, OOF
false-route 0.047); val scored once after save. Training fit rows = 3064 + 281
polarity hard negatives; train acc 0.9991.

## What changed

1. **B1 threshold policy** — runtime reads `meta["decision_policy"]["tau"]` /
   `["margin_tau"]` (validated, finite, ranges; fallback to top-level keys);
   missing/invalid policy fails closed (available False, route None). New
   `policy()` returns effective thresholds; gate asserts equality with artifact.
2. **B2 polarity** — `train_head.build_polarity_negatives()` adds 281
   deterministic hard negatives from 11 negation templates
   (`never remove/do not add/don't ...`, clean + typo variants) using ONLY
   train-side item/people argument values, appended to fit set and CV folds. A
   narrow leading-polarity screen (`never|do not|don't|does not|did not|cannot|
   can't|won't|should not`) abstains before the model; train and val positives
   contain 0 such leading forms. CV threshold selection mirrors the screen.
3. **B3 checkpoint binding** — meta stores `ckpt_binding {sha256, size}`; runtime
   verifies both at load; mismatch fails closed. Gate flips one byte of a copy
   of the checkpoint and asserts available False / route None.
4. **B4 classes/registry binding** — meta stores `classes`, `tools`,
   `class_digest`; runtime validates uniqueness, `none:none`, tool:action form,
   meta equality, tools equality, digest. `route(text, tools=None)` accepts a
   registry (mapping/iterable) and abstains if the predicted tool is not in it;
   mapping works.
5. **B5 window + S1/S2 normalization** — shared `normalize_text()` in
   `organ/semantic_route.py` applied identically by `features.py` and runtime:
   control chars to spaces, collapse whitespace, lowercase, strip trailing
   punctuation and edge filler words (`please`, `thanks`, `um`, `like`,
   `you know`, ...). Prompt = 1 EOT + text + 7-byte suffix fits the 128-byte
   window only up to **120 text bytes**; normalized text over that abstains
   instead of truncating. All train/val texts are <=83 bytes. Features cache
   rebuilt with normalization v2.
6. **S3/S4 reports** — `REPORT_train.md` regenerated (14-class labels, no "21"
   text); this report documents negative subtypes. Artifact meta version 2.

## Files changed

- `organ/semantic_route.py` — hardened runtime (normalize_text, policy(),
  binding checks, route(text, tools=None), window/polarity guards).
- `organ/semantic_head.npz` — retrained artifact (24,476 bytes, 14 classes,
  meta v2, normalization v2, 281 hard negatives, tau 0.56 / margin_tau 0.22).
- `tool_system/semantic_route_test.py` — 21 gates (was 13): effective policy,
  junk abstention, checkpoint binding, tampered classes, registry filter,
  normalization/window/control-char/polarity gates, synthetic artifact meta v2.
- `research/jepa/pilot/{features.py,train_head.py}` — normalization, hard
  negatives, meta v2, negative-subtype breakdown, report fixes.
- `research/jepa/pilot/{features.npz,features_meta.json,metrics.json,REPORT_train.md}` — regenerated.
- `research/jepa/pilot/REPORT_harden.md` — this report.

## Commands

```
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/features.py
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/train_head.py
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python tool_system/semantic_route_test.py
```

## Residual risks / not fixed here

- False-route sits exactly at the gate (5/100 = 0.05); a larger negative set or
  another family could exceed it. Thresholds were not hand-tuned to val.
- Bare noun phrase `"shopping list"` still routes `shopping:create` at p=0.98
  (not a low-confidence miss; ambiguous input). Other junk checks abstain.
- Macro recall excluding none is 0.52 (weak classes `books:create`,
  `facts:create`); harden did not address class imbalance.
- Valid requests longer than 120 bytes now abstain rather than being routed;
  a folded/segmented long-input policy would be needed for that traffic.
- The polarity screen is a narrow rule for leading negations; non-leading
  negation forms are learned only through the 11 hard-negative templates.
- Checkpoint hashing adds ~10-20 ms once at load; module still lazy-imports
  torch and does not touch `core_py/fallback.py` (integration policy untested
  there by design).
