# Fusion defaults, measured

What the fusion modes do is in [The decoder](decoder.md); this page is the
record of which ones are on by default and why, with the numbers that decided
it. Two mode lists are involved and they are not the same experiment:

- `REBAR_FUSION` (`organ/fused_decode.py`): `fields`, `memory`, `grammar`,
  `trace`, `hops`. Mandatory core: `grammar,trace`.
- `REBAR_FUSION_ANSWER` (`organ/fused_answer.py`): `verify`, `shape`,
  `render`, `canon`, `trace`. Mandatory core: `verify,render,trace`.

As of 19/12/2026 the cores are always on and no setting can remove them
(owner directive: fusion is the default with no way to turn it off). The
variables still select the extra modes, and an `off`/`0` value or a `-name`
that names a core mode is a no-op. The `off` rows below are the measurements
that justified the core before it became mandatory; they are kept as the
evidence, not as an arm that still exists.

The fused decode modes run inside the neural decoder. LongMemEval answers are
produced by the consumer over retrieved spans, so the LME harness never enters
that path (it sets `REBAR_DECODER=0`): only the fused-answer policy crosses
into the LME answer. That is why the two are measured with different
harnesses, and why an LME score can never justify a decode mode.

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
| `verify,shape,render,trace` | .2340 | .3292 | .3191 |
| `all` (adds `shape,canon`) | .2383 | .3159 | - |
| **`verify,render,trace` shipped** | **.2362** | **.3293** | **.3213** |

Paired against `off`: EM +.0085, F1 +.0052, judge +.0064, 4 EM gained and 0
lost, 0 correct answers lost; `lme_report.py compare ... --gate` passes.

Rejected on the same data: `canon` raises exact EM but drops declared-alt EM
(.2771 -> .2048 on the held-out split) and F1; `shape` adds nothing on EM and
loses judge on heldout (.3373 -> .3253). `trace` cannot change a value by
construction.

Held-out split (85 cases, two repeats, identical verdicts across repeats):

| arm | EM | F1 | judge |
|---|---|---|---|
| `off` | .1566 | .2953 | .3133 |
| `verify,render,trace` | .1807 | .3254 | .3373 |
| `verify,shape,render,trace` | .1807 | .3164 | .3253 |
| `verify,render,canon,trace` | .2048 | .2979 | .3253 |

Counterfactuals of the shipped default on all 500: `masked` EM 0 (.0022 F1,
.054 acc - answers come from evidence, not from the answer shape) and
`shuffled` EM .2340 (.3303 F1), so the answer does not depend on session order.

Two fixes came out of this: `verify` now converts an exactly convertible unit
(days -> hours) instead of refusing it, and `render` no longer appends a head
noun the answer already ends with.

## The decode modes

`fusion_bench.py` through the Rust decoder (128-byte shipped arm, offline):

| arm (`REBAR_FUSION`) | QA 21 items | reasoning 3 items |
|---|---|---|
| baseline | 6 | 1 |
| `fields` | 5 | 1 |
| `memory` | 6 | 1 |
| `grammar` | 12 | 3 |
| `trace` | 6 | 1 |
| `fields,memory,grammar,trace` | 11 | 3 |

`grammar` is the only mode that moves the decoder, and it is already default.
`fields` and `memory` stay opt-in: neither beats the baseline, and the
combined arm is below grammar alone.

Per-hop retrieval, measured at the context layer on all 500 LME rows
(`fusion_bench.py --lme-split all`): answer-session recall .860 one-shot vs
.961 per-hop, gold kept .064 vs .114, 2.6 hops per chain. On the synthetic
multi-hop chains the joint arm reaches recall 1.0 and answer 1.0 against .333
and 0.0 for the one-shot baseline. `hops` nevertheless stays opt-in: no
product caller passes a retriever into `decode`/`decode_prompt`, so enabling
it by default would not change a serving turn, and each hop is another
decode. The candidate is blocked on wiring a retriever into a product decode
path and measuring its latency there.

The fused core on the same 500 LME rows (`fused_core_eval.py --suite lme`):
`tool` .172 accuracy, and every fused arm equal except `joint` at .160. No
fused-core encoding is a default candidate on this evidence.

`CrossFusion` is a decoder-rs capability (`set_cross_fusion`); no production
caller installs an injector, so it cannot be a default until something does.

## Removable fallbacks

Every arm degrades to the baseline instead of failing, which is what makes
them removable:

- fused decode -> ordinary decode when the Rust fusion hook, adapter rows or
  fused context is missing;
- adapter -> the deterministic hash adapter when a learned checkpoint is
  missing or malformed (a bad checkpoint never fails a turn);
- per-hop chain -> the one-shot context when a hop retrieves nothing new or
  fails verification;
- fused answer -> the consumer's answer when the policy is off, has no
  fields, or the mode list is unknown.

## Reproduce

```bash
# answer policy, full set and heldout, paired
REBAR_FUSION=default REBAR_FUSION_ANSWER=default \
  python3 tool_system/qa_bench.py --workers 8 --judge local --out /tmp/p.json
python3 tool_system/lme_report.py compare /tmp/off.json /tmp/p.json --gate
# decode modes
REBAR_WINDOW_PROFILE=128 REBAR_INTENT_CKPT=<ckpt> \
  python3 tool_system/fusion_bench.py --skip lme,regression \
    --modes "" fields memory grammar trace fields,memory,grammar,trace
# context-layer per-hop
python3 tool_system/fusion_bench.py --skip qa,reasoning,multihop,regression \
  --lme-split all
```
