# Cactus Mirage as a Rebar image organ: measured result

Date: 21/12/2026. Worktree `/data/agent-work/wt-image-support`.
Code: [`mirage_probe.py`](mirage_probe.py). Raw summary:
`/data/agent-work/tmp/cactus-mirage/work/mirage_results.json`.

## 0. Verdict

**Do not adopt Mirage as Rebar's image organ for exact tool/action or
argument copy.** It is small (21.6 MB), Apache-2.0, and genuinely multimodal,
but on clean Rebar-like text it gets **0/10 OCR exact**, **0/10 exact after the
verify-first text interface**, and **3/10 constrained tool-family decisions**,
at **1.93 s mean OCR + 0.87 s mean decision** on this CPU host. The current
CLIP + verify-first path is **0.936 composed exact at ~50 ms/image**.

Mirage is still useful as an *offline perception/UI hint* (scene, objects,
masks, OCR words), not as the copy-critical argument path.

## 1. Setup and coordination

- Reused the existing ephemeral environment `/data/agent-work/tmp/cactus-test/venv`
  (`cactus-compute` 4.4.0) and its shared engine/HF caches, so there was **no
  duplicate install**. The other Cactus agent was testing Needle/Whistle there;
  we only wrote to `/data/agent-work/tmp/cactus-mirage` and this worktree.
- Weights: `mirage.cact`, **21,611,043 bytes** (21.6 MB) measured on disk.
  The model card says 51.3M parameters; that count was not independently
  verified. License from the HF metadata: **Apache-2.0**.
- Engine: shared `libcactus` build, CPU, 16 threads. Host load average was
  ~17 during the formal run, so latency is on a loaded shared box.
- OCR claim: Latin-only, 306-character set. Every rendered string here is
  ASCII and far below 306 characters, so the character set and length are
  **not** the reason for the failures.
- Test set: the same 10 clean canonical Rebar prompts, rendered as a plain
  document line (1100x180, 34 px Adwaita Sans, 80 px margins, black on white).
- Metrics fixed before the formal rerun (smoke tests preceded it): OCR exact and
  character error rate (CER), exact after `organ.canonical_verify.verify`, and
  exact tool-family choice from a constrained form.

## 2. Measured results

| i | prompt family | OCR exact | CER | final exact | decision | decision exact |
|---|---|---:|---:|---:|---|---:|
| 0 | meetings | no | .043 | no | shopping | no |
| 1 | shopping | no | .032 | no | shopping | **yes** |
| 2 | shopping | no | .407 | no | shopping | **yes** |
| 3 | meds | no | .741 | no | shopping | no |
| 4 | expenses | no | .393 | no | shopping | no |
| 5 | books | no | .130 | no | shopping | no |
| 6 | facts | no | .256 | no | shopping | no |
| 7 | meetings | no | .121 | no | shopping | no |
| 8 | expenses | no | .067 | no | shopping | no |
| 9 | shopping | no | .840 | no | shopping | **yes** |

- OCR exact **0/10**, mean CER **0.303**.
- Verify-first exact **0/10**. Three OCR strings were close enough to parse, but
  they carried an OCR error into the command (`Wax` case, duplicated words).
- Constrained decision exact **3/10**. Every row chose `shopping`, including
  all seven non-shopping rows; the model's choice mass was not discriminative.
- OCR mean **1,925.5 ms** (min 737.2, max 5,022.5). Decision mean **869.2 ms**.
  A separate thread sweep on one image measured 5.2 s at 1 thread, 7.8 s at 4,
  2.4 s at 8 and 2.0 s at 16.
- The vendor claims 107 ms CPU / 74 ms NPU. We did **not** reproduce the CPU
  number; the NPU number is untested here.

### Structured record

A full `describe` on one rendered line (mask format `largest`) returned
**1,058 JSON bytes** with keys `scene, objects, regions, text, relations,
events, reasoning` in **1.58 s**. The example photo returned scene, object
boxes, polygon masks, text regions and reasoning as well. This is a real
structured record, but no labeled detection/segmentation accuracy was measured.

### Forms / decisions

A form field `{"enum": [...]}` works and returns a value plus probabilities.
A text field `{"type": "string"}` on the same image returned `"-"` with
probability 0.096, so free-text argument extraction through the form API did
not work. The enum decision is the only usable form result, and it is 3/10.

## 3. Comparison with the current image path

| path | representation | task accuracy | latency | notes |
|---|---|---|---|---|
| CLIP ViT-B/32 (current) | 512-d embedding | **0.936** CIFAR top-1 | **49.8 ms/image** | no OCR, no structure |
| DINOv3 ViT-S/16 | 384-d embedding | 0.904 retrieval top-1 | 193.9 ms/image | image-only |
| CLIP + verify-first | embedding -> text -> parsed command | **0.936 composed exact** | **~50 ms/image** | exact on canonical text |
| **Mirage** | JSON scene/objects/text/forms | OCR 0/10; verify 0/10; decision 3/10 | 1.93 s + 0.87 s | rich structure, not exact |

Mirage's advantage is the structured record and OCR capability CLIP does not
have. Its disadvantage is that neither the OCR text nor the constrained
decision is accurate enough to carry a tool/action or an argument, and it is
~40x slower than the CLIP path even in the best measured row.

## 4. Feeding Mirage into the verify-first interface

The only directly consumable channel is the `text` array. Ordered left-to-right
and deduplicated, it was passed to `canonical_verify.verify` with the same
22-template set used for the 10/10 text result: **0/10 exact**. The full JSON
record is not canonical text and cannot be consumed without a separate
normalizer; the form's chosen tool family could be consumed directly, but it is
3/10.

## 5. Command and exit

```bash
cd /data/agent-work/wt-image-support
TMPDIR=/data/agent-work/tmp \
XDG_CACHE_HOME=/data/agent-work/tmp/cactus-test/cache \
HF_HOME=/data/agent-work/tmp/cactus-test/hf \
CACTUS_TELEMETRY=0 CACTUS_THREADS=16 \
PYTHONPATH=/data/agent-work/wt-image-support \
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so \
/data/agent-work/tmp/cactus-test/venv/bin/python research/jepa-rust/mirage_probe.py
# exit 0
```

Model download/inference and all smoke tests also exited 0. No product or
shared environment was edited.

## 6. Measured / modeled / open

**Measured**: 21.6 MB weights; OCR 0/10 exact, mean CER 0.303; verify 0/10;
decision 3/10; OCR 0.74-5.02 s, decision mean 0.87 s; full JSON 1,058 bytes at
1.58 s; form enum works, form string returns `-`; Apache-2.0.

**Modeled**: NPU latency (vendor claim), the other six languages, detection and
segmentation accuracy on labeled boxes, and behavior on real Rebar screenshots
with anti-aliasing, small UI text and scrolling.

**Open**: whether a fuzzy template aligner could turn the four low-CER OCR
strings into exact commands (the largest plausible gain is bounded by mean CER
0.303, and case errors would still need a rule); whether a larger VLM or a
dedicated OCR model is a better image organ than Mirage; and whether Mirage's
object/scene record helps Rebar retrieval even when its OCR does not.

## 7. Sources

Recent (<= 6 months from 21/12/2026):

- Cactus, *Mirage: VLM + OCR + Detection + Segment + Decide in 22 MB*,
  https://cactuscompute.com/blog/mirage (accessed 21/12/2026): 51.3M params,
  ~22 MB 2-bit, 74 ms NPU / 107 ms CPU, seven languages, Latin-only 306-char
  OCR, structured JSON sections, VQAv2 Qwen3-0.6B 31.3 vs 22.2 wrong-image and
  33.1 without trace.
- Model card, https://huggingface.co/Cactus-Compute/mirage (last modified
  06/11/2026): `mirage.cact`, `mirage.safetensors`, config, Apache-2.0.
- Engine binaries, https://huggingface.co/Cactus-Compute/cactus.

Older but used: CLIP, https://arxiv.org/abs/2103.00020; DINOv3,
https://arxiv.org/abs/2508.10104.
