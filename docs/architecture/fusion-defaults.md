# Fusion defaults, measured

What the fused modes do is in [Decoding and serving](decoder.md); this page records
which ones are on by default and why, with the numbers that decided it.

- `REBAR_FUSION` (`organ/fused_decode.py`): `grammar`, `trace`. Mandatory
  core: `grammar,trace`.
- `REBAR_FUSION_ANSWER` (`organ/fused_answer.py`): `verify`, `render`,
  `trace`. Mandatory core: `verify,render,trace`. Optional arm: `compose`
  (`organ/answer_plan.py`).

As of 19/12/2026 the cores are always on and no setting can remove them
(owner directive: fusion is the default with no way to turn it off). The
variables can only add modes, and an `off`/`0` value or a `-name` that names a
core mode is a no-op. The `off` rows below are the measurements that
justified the core before it became mandatory; they are kept as the evidence,
not as an arm that still exists.

The fused decode modes run inside the neural decoder. LongMemEval answers are
produced by the consumer over retrieved spans, so the LME harness never enters
that path (it does not load the neural stack): only the fused-answer policy crosses
into the LME answer. That is why the two are measured with different
harnesses, and why an LME score can never justify a decode mode.

The mechanisms that were tried and not promoted - residual memory rows,
per-hop retrieval, the learned adapter, CrossFusion and per-session weight
injection - are recorded in [research/FUSION_REJECTED.md](../../research/FUSION_REJECTED.md)
and in git history. None of them remains a production feature, flag, ABI
entry point or default.

## The answer policy on full LongMemEval

500 oracle cases, `qa_bench.py`, 8 workers, local judge (the conservative
proxy, always labelled an approximation). `judge` is the answerable-case
accuracy; `EM`/`F1` are the normalized grader.

| arm (`REBAR_FUSION_ANSWER`) | EM | F1 | judge |
|---|---|---|---|
| `off` | .2277 | .3241 | .3149 |
| `verify` | .2319 | .3275 | - |
| `render` | .2298 | .3248 | - |
| `verify,render,trace` before this work | .2340 | .3282 | - |
| **`verify,render,trace` shipped** | **.2362** | **.3293** | **.3213** |

Paired against `off`: EM +.0085, F1 +.0052, judge +.0064, 4 EM gained and 0
lost, 0 correct answers lost; `lme_report.py compare ... --gate` passes.

Held-out split (85 cases, two repeats, identical verdicts across repeats):

| arm | EM | F1 | judge |
|---|---|---|---|
| `off` | .1566 | .2953 | .3133 |
| `verify,render,trace` | .1807 | .3254 | .3373 |

Counterfactuals of the shipped default on all 500: `masked` EM 0 (.0022 F1,
.054 acc - answers come from evidence, not from the answer shape) and
`shuffled` EM .2340 (.3303 F1), so the answer does not depend on session order.

Two fixes came out of this: `verify` now converts an exactly convertible unit
(days -> hours) instead of refusing it, and `render` no longer appends a head
noun the answer already ends with.

The optional `compose` arm, paired on this checkout (19/12/2026), adds the
typed answer plan: it strips the archive wrapper from a value, refuses a value
that is only the question again, and recomputes a two-event day/week/month
interval from dated ledger entries when both events match confidently.

| arm | EM | F1 | judge |
|---|---|---|---|
| `verify,render,trace` (baseline) | .2383 | .3307 | .3170 |
| `verify,render,trace,compose` | .2383 | .3322 | .3191 |

Nine answers changed, no EM case changed, one judge verdict flipped to yes and
none flipped away. Held-out is identical (.1928 EM / .3373 judge); `masked`
drops to EM 0 with no leaked correct answer and `shuffled` stays at the
baseline EM. The gain is real but small, so `compose` stays optional rather
than joining the mandatory core.

## The decode modes

`grammar` is the only mode that moves the decoder, and it is already default.
On the offline fusion battery it scored 12/21 QA single-slot repairs against 6
for the baseline, and 3/3 on multi-slot reasoning against 1/3. `trace` records
the field verdict and cannot change a value by construction.

## Removable fallbacks

Every arm degrades to the baseline instead of failing, which is what makes
them removable:

- fused decode -> ordinary decode when the fused context is missing or the
  mode list is unknown;
- fused answer -> the consumer's answer when the policy is off, has no
  fields, or the mode list is unknown.

## Reproduce

```bash
# answer policy, full set and heldout, paired
REBAR_FUSION=default REBAR_FUSION_ANSWER=default \
  python3 tool_system/qa_bench.py --workers 8 --judge local --out /tmp/p.json
python3 tool_system/lme_report.py compare /tmp/off.json /tmp/p.json --gate
```
