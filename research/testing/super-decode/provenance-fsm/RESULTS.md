# Provenance-typed FSM - BFCL simple test

Tests super-decode finding 11 (`research/findings/2026-12/super-decode/11-authority-typed-structured-decode.md`):
compile the argument ledger into the decoding grammar, so a slot byte is
expandable only when an admissible source span supplies it and an empty source
set leaves only `ask`/`decline`.

## Setup

- Local BFCL subset: `/data/bfcl_v3/BFCL_v3_simple.json` (400 instances,
  official-style protocol - one provided function per instance), gold from
  `gold_simple.json`.
- Real Rebar: the shipped in-process `rebartools.tool_ctl.ToolCtl` (the class
  the MCP server wraps), `bfcl_run._instance_specs` for spec derivation,
  `bfcl_run._grade_call` for scoring, `organ.grounding.value_passes_gate` for the
  post-hoc gate. Intent decoder off (`REBAR_DECODER=0`): deterministic CPU
  extraction, no model, GPU or server.
- `provenance_fsm.py`: `ArgumentLedger` (spans with `{kind, span ids,
  authority, freshness}`), `SpanTrie` (byte-level transition table and mask),
  `SlotFSM` (one slot's FSM; `check` generates a value byte by byte).
- Gold is read only by the scorer and by a post-decision coverage diagnostic;
  no policy sees it.

## Command

```
cd /data/agent-work/wt-test-superdecode-fsm/research/testing/super-decode/provenance-fsm
TMPDIR=/data/agent-work/tmp \
  /home/eclipse/Documents/GitHub/rebar/.venv/bin/python run_bfcl_provenance.py
# exit 0, 8.5 s wall (a first run took 7.1 s)
```

A second run exited 0 and reproduced every metric field (only `elapsed_s`
differs); `results.json` is the second run.

## Metrics (400 instances, 133 executed creates in the baseline)

`args` is the BFCL scorer's all-arguments-match count; `args|exec` is
conditional on the call executing; `forced ask` is a call the policy turns
into an abstention.

| policy | args | % | exec | args\|exec | abstain | forced ask | slot rejections |
|---|---|---|---|---|---|---|---|
| baseline (Rebar as returned) | 24/400 | 6.0 | 133 | 18.1 | 267 | 0 | 0 |
| posthoc (copy-gate membership after decode) | 16/400 | 4.0 | 116 | 13.8 | 284 | 17 | 27 (20 required, 7 optional) |
| fsm_strict (byte-exact spans) | 24/400 | 6.0 | 127 | 18.9 | 273 | 6 | 10 (6 required, 4 optional) |
| fsm_tolerant (gate-compatible normal form) | 24/400 | 6.0 | 133 | 18.1 | 267 | 0 | 1 (optional) |
| fsm_tolerant_req (+ grammar must terminate with required slots filled) | 23/400 | 5.8 | 40 | 57.5 | 360 | 93 | 165 (164 required, 1 optional) |

Per-policy wins and losses against the baseline call: posthoc loses 8, gains 0;
fsm_strict 0/0; fsm_tolerant 0/0; fsm_tolerant_req loses 1, gains 0.

### Grammar gate rejections vs post-hoc rejections

Same `(instance, field, value)` rejections, fsm_tolerant against posthoc:
both 1, posthoc-only 26, fsm-only 0.

- `posthoc_rejection_delta` (fsm_tolerant - posthoc) = **-26**
  (1 vs 27 rejections).
- `args_accuracy_delta` (fsm_tolerant - posthoc) = **+8** (24 vs 16).

The post-hoc gate rejects unit-suffixed numbers the span-typed FSM admits
(`6cm` -> 6, `10cm` -> 10, `3x^2` -> 3); its 27 rejections cost 8 calls.
The strict FSM's 10 rejections are case mismatches (`CA123456 in San Diego
County`, `in Paris`, `ENFJ`) - the finding's own warning that a strict byte
trie blocks legitimate morphological variants. The tolerant normal form
removes all but one (an optional zero-fill dropped from a still-correct call).

### Abstention

- Baseline already abstains on 267/400 (no_action, action_not_allowed, ...).
- fsm_strict forces 6 more asks, fsm_tolerant 0, fsm_tolerant_req 93.
- Of the 93 forced asks, only **3** have a literally empty source set; the
  other 90 are missing required slots for which the ledger *does* hold an
  admissible span.

### Where the FSM catches wrong args

Calls with at least one rejection, split by whether the baseline call was
right or wrong:

| policy | rejected in right calls | rejected in wrong calls |
|---|---|---|
| posthoc | 9 | 12 |
| fsm_strict | 1 | 8 |
| fsm_tolerant | 1 | 0 |

The tolerant FSM catches none of the 109 wrong-args calls: their bound values
are grounded spans, so provenance alone cannot tell them from right ones.
Strict catches 8 wrong calls but only through case mismatches, and asks on 6.

### Source-set ceiling (post-decision diagnostic)

Across the 133 executed calls, 416 gold arguments: 289 admissible (69.5%),
127 blocked (30.5%; 74 word slots, 53 number slots), 7 slots with an empty
source set. Missing required slots: 164, of which 121 (73.8%) have an
admissible gold span and 3 have no source at all.

## Against the finding's predictions

1. *Gate rejections and hybrid repairs drop >50%* - rejection count drops
   63% (strict) / 96% (tolerant), but against a post-hoc gate that rejects
   more than the FSM, not against a repair pipeline. No hybrid repair ran on
   this CPU path (`fallback_trace` carries only `doorman` and
   `intent decoder`), so the repair half is unexercised.
2. *Args accuracy rises more than route/action* - args +8 over posthoc; the
   FSM gates arguments only, so route/action are unchanged by construction
   and this cannot be tested without the decoder.
3. *Abstention rises where the ledger is empty* - directionally confirmed
   only for the completion rule (93 asks), but the stated cause holds for 3:
   most asks are missing slots whose value exists in the source set.
4. *Decode time rises <10%* - not testable here (no decoder). The trie work
   per bound value is O(len(value)); the run spends its time in extraction.

## Residual / what this does not show

- No model: the FSM is a grammar gate over deterministic extraction, not a
  constrained decoder. Forced asks are an upper bound - 121 of 164 missing
  required slots have an admissible source, which a real decoder could
  generate instead of asking.
- The post-hoc comparison applies the gate's documented per-slot membership
  test (`value_passes_gate`) to bound record values; the shipped gate runs on
  the repair sentence.
- BFCL simple only; irrelevance is not part of the finding's four metrics.
- A source-span FSM is capped by span coverage: 30.5% of gold arguments are
  not spans of the user text (derived values, undeclared enum spellings,
  unit conversions), so the ledger needs typed derivations before the strict
  form can be more than an abstention policy.
