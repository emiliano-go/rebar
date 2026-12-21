# SpanDecode (finding 09) - test result

**Arm:** `rebar-intent-v3d.pt`, 3,079,826 parameters, 8 layers, d=128 (the
"3.08M arm"). CPU only, no GPU, no model server.
**Data:** `/data/ornith-byte/intent_v3d` (400 train / 200 val rows for the
head), saved BFCL rows `/data/agent-work/tmp/bfcl-after2-r1.json` (20 simple
rows), saved LME rows `/data/agent-work/tmp/lme100-base.json` (10 rows in the
head sample; 244 evidence-bearing rows in the static ceiling).
**Worktree:** `/data/agent-work/wt-test-supertrans-spandecode`, branch
`test/supertrans-spandecode`.

## Verdict: KILL

BFCL argument EM is **0.0%** for the span head against **90.0%** for the saved
byte-decoder calls, a **-90.0pp** delta. The finding's kill rule is a <2pp BFCL
gain, so this is a kill by a wide margin. Independently, the intent 4-gram trie
leaves **48.4%** of BFCL target bytes on the byte fallback (prediction 4 asked
for <5%), and even a prompt-conditioned trie leaves **45.5%**.

## 1. The three local-evidence claims

Measured on the real checkpoint. The pointer probe used 400 intent train rows
and 200 held-out rows, 3,297 copyable target bytes, a 32,768-parameter
bilinear q/k head (32,769 with its temperature scalar), and 3,000 training
steps.

| Claim in finding 09 | Measured | Status |
|---|---|---|
| 68.7% of val target bytes verbatim in user text (len>=2) | **68.55%** on full val non-`none` (28,418/41,455); **67.68%** on all full val rows (28,525/42,147) | reproduced within 0.15pp on the non-`none` subset; the all-row number is 1.0pp lower |
| 99.7% covered by prompt copy or a 4-gram train-target dictionary (1,977 entries, greedy longest match) | **100.0%** greedy coverage; **2,005** unique train-target 4-grams, not 1,977 | coverage ceiling confirmed (slightly higher); the exact 1,977-entry count is **not** reproduced |
| 32k bilinear pointer head: top-1 93.97%, top-5 99.8% (chance 2.98%) | **top-1 94.30%, top-5 99.64%, chance 2.47%**, n=3,297 | top-1 reproduced (+0.33pp), top-5 0.16pp low; chance differs because this prompt set averages 40.4 source positions, not 33.5 |

The 68.7%/99.7% pair is sensitive to the corpus and segmentation definition.
On the full val split the copy share is 67.68% (all rows) or 68.55% (non-`none`);
the 4-gram dictionary built from all train targets has 2,005 entries, and
greedy longest match covers every val target byte. The finding's 1,977-entry
dictionary could not be reconstructed from the current corpus.

## 2. Trained span head on the frozen arm

Head: 39,417 parameters total, of which **32,768** are the pointer q/k. It has a
length categorical, a 3-way action type (byte/template/pointer), and a
scalar-plus-bias scorer over the 2,005 template entries. The trunk is frozen;
hidden states are cached. 40 epochs over 400 rows, 39.7s.

| Intent metric | Value |
|---|---|
| pointer top-1 / top-5 / chance | **94.78% / 99.64% / 2.47%** |
| action-type accuracy | 86.37% |
| pointer length top-1 (n=272) | 29.41% |
| template top-1 over 2,005 entries (n=748) | 3.21% |
| teacher-forced exact target | 12.0% |
| teacher-forced byte coverage | 18.53% |
| oracle grammar: bytes/step | **5.46x** (5,634 bytes in 1,031 steps) |
| oracle grammar: fallback rate | **0.195%** (11 bytes) |

The pointer head transfers its 94.8% source accuracy into the span head. The
template classifier is weak (3.2% over 2,005 classes), so the head is not a
faithful implementation of the finding's tied-byte trie; the grammar ceiling
below does not depend on that classifier.

## 3. BFCL and LME

BFCL prompt: the official simple question plus a compact `Tools: name(params)`
line. Target: compact JSON of the saved calls. Baseline: those saved calls
scored against `gold_simple.json` with exact normalized arguments.

| BFCL (20 simple rows) | Value |
|---|---|
| baseline argument EM | **90.0%** (18/20 calls) |
| span-head argument EM | **0.0%** (0/20) |
| delta | **-90.0pp** |
| exact reconstructions | 0/20 (all prefixes 0 bytes) |
| oracle grammar fallback, intent trie | **48.4%** |
| oracle grammar fallback, prompt-conditioned trie | **45.5%** |
| oracle grammar bytes/step | 1.88x |

Every BFCL reconstruction begins with the intent template `none ...`, not with
the target's JSON opener; the frozen intent arm's prior dominates on the
out-of-domain prompt. The output space itself is also not closed on BFCL: half
the target bytes are outside prompt copy plus the intent 4-gram trie.

LME prompt: saved `source_text` plus the question, capped at 192 bytes.
Target: the saved prediction. Gold: saved gold answer.

| LME (10-row stratified sample) | Value |
|---|---|
| baseline EM (normalized exact) | **0.0%** |
| span-head EM | **0.0%** |
| delta | 0.0pp (uninformative: both zero) |
| exact reconstructions | 0/10 |
| oracle grammar fallback, intent trie | **33.7%** |
| oracle grammar bytes/step | 2.30x |

Static ceiling over all 244 evidence-bearing LME rows (no head): saved
predictions have **30.05%** fallback with the intent trie and **27.63%** with a
prompt-conditioned trie; gold answers have **41.76%** and **39.19%**. The saved
rows' normalized exact-match baseline is 19.67% over those 244 rows (19.6% over
all 500; the report's own scorer says 21.2%/22.6%). The 10-row head sample is
too short and too unlucky to add LME evidence beyond that ceiling.

## 4. Commands and exits

All ran from the results directory with `TMPDIR=/data/agent-work/tmp`.

```text
# exit 0
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python evidence.py \
  --train-rows 400 --val-rows 200 --probe-steps 3000 --out evidence.json

# exit 0
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python span_head.py \
  --train-cache /data/agent-work/tmp/spandecode_ev_tr_400.pt \
  --val-cache /data/agent-work/tmp/spandecode_ev_va_200.pt \
  --epochs 40 --out span_intent.json

# exit 0
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python static_metrics.py

# exit 0 (final bench; SPAN_THREADS=16 for extraction, head training forces 1)
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python span_head.py \
  --train-cache /data/agent-work/tmp/spandecode_ev_tr_400.pt \
  --val-cache /data/agent-work/tmp/spandecode_ev_va_200.pt \
  --epochs 40 --bench --bfcl-n 20 --lme-n 10 \
  --bench-prompt-bytes 192 --bench-seq-bytes 256 --out span_results.json
```

`evidence.json`, `span_results.json` and `static_metrics.json` hold the exact
machine-readable numbers. Earlier exploratory runs and one bench run
misconfigured to train the tiny head with 16 threads were discarded; no number
above comes from them.

## 5. Residual

- The head trains on 400 intent rows only, not end to end. The pointer is
  strong; the template scorer is not the finding's tied-byte head.
- Bench prompts are compacted/capped (BFCL simple, LME 192-byte context,
  256-byte sequence budget), and BFCL is 20 simple rows, not the 400-case
  official mix. The 90% BFCL baseline is therefore much easier than the
  official 22.75% argument rate.
- Head reconstruction is teacher-forced by position with cached hidden states;
  it is not a full autoregressive wall-clock decode. Speed is reported as
  target bytes per decode step against a 1-byte-per-step byte decoder.
- The BFCL span target is the saved call JSON, so this protocol measures
  codec fidelity and transfer, not the candidate's ability to re-rank a better
  call than the saved decoder. It cannot show the promised +5-15pp; it does
  show the span head is far below the +2pp bar.
