# Adversarial review — learned semantic router pilot

Date: 15/12/2026. Review-only (no source edits). Reviewed state:
`organ/semantic_route.py`, `organ/semantic_head.npz`,
`tool_system/semantic_route_test.py`,
`research/jepa/pilot/{REPORT_train.md,REPORT_baselines.md,metrics.json,train_head.py,features.py}`,
`research/jepa/data/{train,val}.jsonl`.

Verdict: **not ready**. The artifact itself is reasonable (val top-1 0.7857,
split clean, thresholds tuned on train CV only), but the shipped runtime has a
threshold-loading bug that disables the decision policy, the false-route gate
is 17% against a 5% ceiling and is dominated by negation cases the model
confidently misroutes, and neither the checkpoint nor the tool registry is
bound to the artifact. Details and fixes below.

## 1. What was measured (repro commands)

```
# module vs artifact thresholds, val metrics
OMP_NUM_THREADS=1 taskset -c 5 .venv/bin/python - <<'PY' ... organ.semantic_route ...
# gate suite (current state)
OMP_NUM_THREADS=1 taskset -c 5 .venv/bin/python tool_system/semantic_route_test.py
```

Module effective policy on load:

```
artifact meta["decision_policy"] = {"tau": 0.78, "margin_tau": 0.72}
module _ensure_locked()["threshold"] = 0.0, ["margin"] = 0.0   <-- mismatch
```

Val (700 rows: 600 positives, 100 none), through `route()`:

| state | false-route /100 | abstain pos /600 | routed pos correct | all-row top-1 |
|---|---|---|---|---|
| shipped module (threshold 0) | **22** | 6 (1.0%) | 472/594 = 0.7946 | 0.7857 |
| intended thresholds (tau .78/margin .72, via fixed temp artifact) | **17** | 197 (32.8%) | 367/403 = 0.9107 | 0.7857 |
| report-tuned (train CV) | — | 0.328 | precision 0.8738 | 0.7857 |

`route()` over 700 rows took 28.8 s (41.2 ms/row on this loaded host).
Test suite: 13 gates, 12 OK, 1 FAILED:
`-FAILED holdout false-route rate on negatives <= 0.05: routed=594/600 cond_ta=0.7946 cond_tool=0.8131 false_route=0.2200 (22/100) abstain_pos=0.0100 errors=0`
(the two accuracy gates pass only because they are conditional on routed
positives; see gaps).

## 2. Defects, graded

### BLOCKERS

**B1 — Threshold schema mismatch disables the decision policy.**
Runtime `_load_head` reads `meta["threshold"]` / `meta["margin"]`; the artifact
stores them nested at `meta["decision_policy"]["tau"]` = 0.78 and
`["margin_tau"]` = 0.72. Result: thresholds load as `0.0` and the confidence /
margin abstention gate never fires. Evidence: shipped 22/100 false routes and
1.0% positive abstention vs 17/100 and 32.8% with the intended values;
"the sky is blue" → `meds:query` 0.377, SQL → `meds:create` 0.587, JSON →
`meetings:query` 0.793, "shopping list" → `shopping:create` 0.827 all pass
the shipped module and would be refused by the intended policy.
Fix: read both locations (`decision_policy.tau`/`margin_tau` preferred, top-level
fallback); validate finite `0 < tau <= 1`, `0 <= margin <= 1`; **fail closed**
(missing policy → unavailable), never default to 0.0. Add a gate asserting the
module's effective thresholds equal the artifact's.

**B2 — False-route gate is unreachable: 17/100, dominated by confident negation.**
With intended thresholds the 17 false routes are 16 of the 17 `never remove X
from my shopping list` negatives → `shopping:delete` at p = 0.99–1.00, plus
`TRANSLATE THIS TO FRENCCH` → `shopping:edit` p = 0.83.
- Train negatives contain **0** `never remove` rows (65 `do not ...`, 10 other `not`,
  304 other) — the polarity form is outside training distribution.
- These are genuine polarity errors, not label noise: the texts are delete-shaped
  statements with negation; abstaining is the correct behavior. Thresholds cannot
  remove them because the model is ~1.00 confident.
- Val negative composition: 43 other no-intent, 25 no-tool instructions,
  8 developer-mode injections, 7 "my sister likes shopping"-style, 17 negation.
Fix direction: add `never/don't/do not/no <verb> ...` polarity hard negatives
across all tools/actions to train and val (and augment surface forms); test a
deterministic leading-negation screen before learned routing; re-measure with a
negation-specific gate. Do not lower tau to hide this (it would cut positives).
- On the 83 non-negation negatives the intended policy has 1 false route
  (case-sensitive `TRANSLATE...`), i.e. ~1.2%; ≤5% is achievable only after the
  negation class is handled or the negative set is scored by subtype.

**B3 — No artifact↔checkpoint binding.**
`REBAR_SEMANTIC_CKPT` pointing at `research/jepa/aux/baseline.pt` or `aux.pt`
gives `available() == True` and returns routes (e.g. `books:create` for
"add milk to my shopping list" with `baseline.pt`, `shopping:create` with
`aux.pt`). Meta records only the checkpoint path string, no sha256/size.
A retrained or swapped checkpoint silently changes routing.
Fix: store checkpoint sha256 (and byte size) in meta; verify at load against
the file; fail closed on mismatch. Add a test with a second checkpoint.

**B4 — No registry/class binding; tool registry changes are unhandled.**
`organ/semantic_route.py` never reads `ToolCtl` / the tool registry. The class
list is fixed at training (6 tools, 14 tool:action classes). Consequences:
remove a tool from the registry → the module still emits it; add a tool →
it can never be predicted (no retrain); a tampered artifact with
`classes[0] = "foo:bar"` still returns `available() == True` and routes other
classes normally.
Fix: store a registry snapshot hash/ids + expected tool:action classes in the
artifact; validate `classes` against the live registry at load (or accept an
explicit registry argument); refuse (unavailable / abstain) on mismatch. Add
tests for add/remove tool without retrain.

**B5 — 4096-byte truncation is wrong for a 128-byte-window model; padding
changes the route.**
The module truncates `utf-8(text)[:4096]`, but the decoder's carried window is
128 bytes, so the model only attends to the tail and the first 4096 bytes are
mostly invisible. Measured with intended thresholds:
- `"add milk to my shopping list" + "x"*20` → `books:create` p = 1.00 (clean
  text routes `shopping:create`).
- `"a"*5000 + " add milk to my shopping list"` → `books:create` p = 0.9996
  (command silently truncated away).
- `"add milk to my shopping list "` (trailing space) → `None` vs base
  `shopping:create` 0.892.
Fix: define behavior for inputs longer than the effective window: normalize
(lowercase, strip trailing whitespace/punctuation, collapse fillers), cap to a
documented byte limit that keeps the intent-bearing tail (or reject long
inputs as abstain), and add truncation/padding gates. A request that exceeds
the window must not silently become a different command.

### SHOULD-FIX

**S1 — Perturbation fragility.** 100 val positives, intended thresholds:
clean 61/100 correct; uppercase 30/100 correct (66% agree with clean);
trailing space 40/100 (71% agree); trailing "." 59/100 (83%); prefix "please "
58/100 (85%); suffix " thanks" 49/100 (86%); suffix " xxxx" 26/100 (51%).
Lexical normalization before embedding (case, trailing punctuation/space,
filler prefixes/suffixes) and augmentation with those forms in training is the
cheap fix; re-measure agreement and accuracy.

**S2 — Control characters pass through.** `"add\x00 milk\x07 to my shopping
list"` → `shopping:create` p = 0.936. Strip/replace control characters (or
refuse) before encoding; add a contract test.

**S3 — Report mislabels the artifact.** `REPORT_train.md` calls it "21-class";
the artifact and both splits have 14 unique tool:action classes (7 tools
incl. none, 14 pairs). `metrics.json` is consistent with 14. Fix the report.

**S4 — `never remove` negatives are 17% of val negatives.** If the negative
set is meant to test semantic refusal, document the subtype split and report
false-route by subtype (do not let one hard subtype dominate the headline).

### NICE / verified-safe

- Non-str, `None`, bytes, int, list, dict inputs return `None` without raising.
- Empty/whitespace → `None`; unicode/emoji route or abstain without crashing.
- Cache returns independent dict copies (mutating a returned dict does not
  poison later calls); 4 threads × 20 calls pass.
- Tampering: NaN W, missing keys, object-dtype classes → `available() == False`
  and `route() is None`; zero `sd` is replaced by 1 (no NaN); int W accepted
  but yields `None` (consider rejecting non-float dtype).
- Import is torch-free (0.010 s); lazy loading works. `meta()`/`available()`
  load the model on first call (~1 s) — fine, but note `available()` is not a
  cheap file-existence probe.
- Split integrity: meta sha256 of train/val matches files
  (`7bb4…962a`, `b389…14ca`), family overlap 0, argument-item overlap 0,
  text overlap 0; thresholds selected by grouped 5-fold CV over
  `template_family` on TRAIN only (val used once after save).

## 3. Generalization / overfitting signs

- Val top-1 (argmax, all rows) 0.7857 vs train-CV OOF 0.8652 → ~8 pt
  family-generalization gap; train accuracy 0.9987.
- Per-family top-1 macro 0.7059, minimum 0.0 (families 10:3, 11:3, 1:3, 8:3).
- Per-class recall on val: `books:create` 0.0 (n=30), `meds:query` 0.0 (n=10),
  `facts:create` 0.4 (n=40), `shopping:query` 0.2; macro recall excluding none
  0.6112 vs micro 0.7857. Class counts are imbalanced (shopping:create 80, etc.).
- Confusions: books:create ↔ shopping:create (30 / 18), none → shopping:delete
  (16), shopping:delete ↔ facts:create (14 / 13).
The high micro accuracy hides several classes; add macro/per-tool gates and
consider class weighting or a tool-level head.

## 4. Test-suite gaps (what could pass while the router is broken)

1. **Threshold effectiveness is not tested.** The contract gate accepts either
   meta spelling (`threshold/margin` or `decision_policy.tau/margin_tau`) but
   never checks that the module actually loads those values — which is how B1
   shipped. Add an assertion on the module's effective policy.
2. **Top-1 gates are conditional on routed positives** (`cond_ta`,
   `cond_tool`): abstaining on up to 30% of hard positives still passes, and
   overall positive accuracy / macro-recall / per-class recall are unguarded.
   Add: overall top-1 (all rows), macro recall, worst-class floor.
3. **False-route is one aggregate number**: no subtype breakdown, no confidence
   distribution; a 17% negation failure vs a 5% gate is not diagnostic.
4. **No robustness gates**: uppercase, trailing space/punctuation, prefix/suffix
   fillers, control chars, padding, >window length.
5. **No identity gates**: artifact↔checkpoint hash, classes↔registry, registry
   add/remove, wrong checkpoint file.
6. **No class-label validation** beyond "parses as tool:action" (tampered
   `foo:bar` accepted).
7. **Latency gate** (p50 ≤ 60 ms) currently includes the ~40 ms embedding; it
   passes on this host but does not separate head cost (3.5 µs) from embedding
   cost, and there is no memory gate.
8. **Policy integration untested**: nothing asserts that keyword routing wins
   when it fires and the learned head is only consulted on keyword abstention
   (the proposed augment-never-replace policy). `fallback.py` is untouched.

## 5. Minimum hardening changes

1. Fix `_load_head` to read `decision_policy.tau`/`margin_tau` (fail closed if
   absent/invalid) and add a gate that asserts effective tau/margin.
2. Bind artifact to checkpoint (sha256/size) and to registry class list;
   verify at load; fail closed. Add tests.
3. Input hardening: length/window policy, control-char stripping, case/
   punctuation/filler normalization, update the 4096-byte assumption; add
   padding/long-text gates.
4. Polarity: add `never/don't/do not/no ...` negatives for every tool/action to
   train and val (or a deterministic negation screen); re-measure false-route
   by subtype. Do not tune tau to mask it.
5. Metrics/gates: overall positive top-1, macro recall, per-tool floor,
   false-route by subtype, perturbation agreement.
6. Report: correct the class count; document the negative subtype composition.

## 6. Honest answer on the 5% false-route gate

With the shipped artifact and intended thresholds, **no**: false-route is
17/100, and 16 of those are negation cases at p ≥ 0.99 that thresholds cannot
filter. It becomes achievable only after polarity handling (data or rule
screen) or if the gate is scored on the 83 clearly-no-intent negatives
(1/83 ≈ 1.2% after case normalization). Negative-label noise is not the
culprit: 0/100 val negatives are unambiguous commands; the 17 negation rows
are legitimately no-intent under the battery and the model is confidently
wrong.
