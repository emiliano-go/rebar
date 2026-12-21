# SchemaSpanDecode - schema-derived template alphabet

Date 2026-12-21. Worktree `/data/agent-work/wt-test-supertrans-schemaspan`, branch
`test/supertrans-schemaspan`. CPU-only, no model servers, no GPU. Candidate 15 from
`research/findings/2026-12/super-transformers/pass3/README.md`.

## Question

SpanDecode's learned 4-gram template trie (built from intent targets) leaves 48.7% of
BFCL target bytes to the byte fallback, and even the prompt-derived trie leaves 45.5%.
If the template/field alphabet is derived from the **tool schema at runtime** instead
(function names, argument names, enum/default literals, canonical JSON punctuation),
does the fallback drop below the 20% kill line, and does the head-driven argument EM
beat the byte-decoder baseline?

## Verdict

- Kill criterion (BFCL fallback > 20%): **passes**, 11.13% with the schema alphabet
  (8.71% if the prompt's own 4-grams are unioned in) against 48.74%/45.48% before.
- Argument EM: **fails**, 0.000 vs the 0.900 byte-decoder baseline, because the
  intent-trained pointer/length heads do not transfer to BFCL (pointer top-1 11.6%,
  length accuracy 0%). The alphabet is fixed; the head is the remaining blocker.
- LME: not applicable (no tool schema).

## Setup

Same 20 saved BFCL simple rows and the same frozen 3.08M intent arm
(`models/rebar-intent-v3d.pt`) as the failed SpanDecode run, so the numbers are
directly comparable:

- prompt: `common.compact_bfcl_prompt(instance)` (question + `Tools: fn(args)`);
- target: the saved byte-decoder calls, `common.canonical_calls` (compact, sorted JSON);
- pointer spans: `common.align_target_to_prompt` (difflib blocks >= 2 bytes), max 32;
- segmentation: minimum-fallback DP over pointer span / template literal / one byte,
  identical to `static_metrics.py`'s optimal parser;
- baseline: `common.argument_em(saved calls, gold)` = 0.9 (18/20).

The schema alphabet is the generic canonical-JSON skeleton plus, per function:
`[{"NAME":{`, `"NAME":{`, and per argument `,"ARG":`, `"ARG":`, enum/default
literals, `true/false/null` for boolean/null types. It never reads the target.

## BFCL fallback (20 rows, 1145 target bytes)

| Alphabet | fallback % | bytes/step | template bytes | pointer bytes |
|---|---:|---:|---:|---:|
| intent 4-gram trie (failed run's learned trie) | **48.74%** | 1.93 | 0.6 | 28.95 |
| intent + prompt 4-grams (the mitigation) | **45.48%** | 2.04 | 2.8 | 28.95 |
| **schema literals** | **11.13%** | 4.99 | 44.6 | 5.6 |
| schema + prompt 4-grams | **8.71%** | 5.44 | 46.2 | 5.6 |
| schema, min literal length 3 | 12.03% | 5.14 | 44.4 | 5.3 |
| schema, permissive (1-byte punctuation) | 10.78% | 5.18 | 49.7 | 0.8 |
| schema, pointer disabled | 12.34% | 5.18 | 49.4 | 0.0 |

Per-row spread for the schema alphabet: mean 11.13%, worst `simple_13` 22.58%,
`simple_14` 22.06%, `simple_15` 20.78%; 3/20 rows are individually above 20%,
17/20 below.

Kill criterion (BFCL fallback > 20%): **not killed** at 11.13% aggregate.

### Where the remaining fallback is

Slot decomposition over the same rows: 936 structural bytes (84.7% of the target)
and 169 argument-value bytes. Only 50 of the 169 value bytes (29.6%) appear verbatim
in the prompt, so ~119 bytes (10.4% of the target) cannot be copied or templated no
matter how good the schema alphabet is; they are digits and free-text enum-ish
values the byte decoder generated (`units`, `inches`, `meters`, `-3`, ...). The
schema run's 11.13% is close to that floor. Without a pointer, the schema alphabet
alone reaches 12.34%, i.e. the schema covers essentially all structure and the
pointer only recovers the copyable share of values.

For context on the EM ceiling: among the 50 gold argument values, 32 (64%) appear
verbatim somewhere in the prompt as one of their accepted alternatives, so a pointer
can at best fill 64% of gold values from source bytes; the rest need generation or a
schema default. The saved byte decoder already reaches 0.9 argument EM, so span
decoding has to beat it on value fidelity, not on copying alone.

## Head-driven reconstruction and argument EM

The action head is the same tiny SpanHead as the failed run (32k bilinear pointer,
length categorical, 3-way type), trained 20 epochs on the cached intent hidden states.
In schema mode a TEMPLATE action emits the longest schema literal matching at that
position (what the FSM would force), a POINTER action emits `prompt[start:start+len]`,
and a BYTE action emits the tied-embedding argmax.

| Measure | Baseline byte decoder | SchemaSpanDecode head | Delta |
|---|---:|---:|---:|
| argument EM vs gold | **0.900** (18/20) | **0.000** (0/20) | **-90.0pp** |
| exact reconstructed calls | - | 0/20 | - |
| reconstruction byte prefix | - | 45.15% | - |
| avg decode steps | - | 33.05 | - |

Head transfer probe on the same rows (`probe.py`, `schema_bench.json`):

| Head quantity | Intent val (failed run) | BFCL schema rows |
|---|---:|---:|
| pointer top-1 | 94.90% | **11.57%** (n=579, chance 0.81%) |
| pointer top-5 | 99.51% | 28.67% |
| type accuracy | 86.81% | 60.84% (n=263) |
| length accuracy | 33.12% | **0.00%** (n=51) |

Reading: the schema alphabet fixes the fallback but not the head. The 94.3% pointer
number that motivated the candidate was measured on held-out *intent* rows; on BFCL
the pointer start drops to 11.6% and the length head never matches. A span decoder
that reconstructs the saved target exactly can score at most the 0.9 baseline, so the
EM claim needs either heads trained on the tool-call distribution or type-constrained
pointer candidates (integer slot -> digit runs, enum slot -> schema literals) before
it can be judged. As measured, the head-driven argument EM does not beat baseline.

## LME

Not applicable: LME rows carry no tool schema, so there is no schema-derived
alphabet to build. The extractive half is unchanged and was reproduced for context
(244 rows with source text, `static_metrics` optimal parser):

| LME target | intent trie | prompt trie |
|---|---:|---:|
| predicted answer fallback | 30.05% | 27.63% |
| gold answer fallback | 41.76% | 39.19% |

Baseline LME EM on those rows: 0.1967.

## Commands and exits

The worktree has no venv; the main checkout's CPU venv was used.

```
$ TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python baseline_static.py   # exit 0
$ TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python schema_span.py       # exit 0
$ SPAN_THREADS=2 SPAN_EPOCHS=20 TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python schema_bench.py   # exit 1 (KeyError 'text'), fixed, then exit 0
$ SPAN_THREADS=2 TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python probe.py   # exit 0
```

## Residual / limits

- The DP is oracle segmentation: it knows the target when choosing literals. That is
  the same ceiling the 48.7% baseline was measured under, so the comparison is fair,
  but it is not a runnable decoder.
- The schema alphabet is a bag of literals, not a full FSM; a real FSM would remove
  the remaining overlap losses and cannot be worse.
- Only 20 rows, all BFCL simple (single call). Parallel/multiple calls and the
  `live_*` schemas are untested.
- The head is trained on the intent split and its template scorer is over the intent
  4-gram ids; in schema mode template content is selected by the schema literal, so
  the EM number measures type/pointer/length quality, not template selection.
- Under host load average ~75, the head run used 2 threads and was slow; this does
  not affect the model-free fallback numbers.
