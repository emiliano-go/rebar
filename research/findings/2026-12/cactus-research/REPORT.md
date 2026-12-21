# Cactus Compute research: what Rebar can reuse

Date: 2026-12-21. Machine: Linux x86_64, 16 cores, CPU only, 31 GB RAM.
Worktree: `/data/agent-work/wt-cactus-research`.
Repo: `cactus-compute/cactus` @ `6bd2eee99f0508c5092005e7c6486fd7f276c11b`
(v4.4.0, commit date 2026-12-20). No product edits, pushes or restarts were made.

## 0. Verdict

| Rank | Item | Verdict |
|---|---|---|
| 1 | CQ whole-model quantization format + public encoder | **TAKE NOW**: best fit; documented, Apache-2.0, 2-3 bit win on Rebar weights |
| 2 | Confidence probe + threshold handoff | **PILOT**: reuse the design, not the weights; needs Rebar-specific calibration |
| 3 | Needle 3 as tool-calling teacher / extraction reference | **PILOT**: useful offline, too big (121M) to be Rebar's runtime |
| 4 | Mirage vision/OCR | **PILOT (OCR only)**: complementary to CLIP+DINOv3, not a replacement |
| 5 | Cactus engine/kernels as a speed path | **NO-GO**: Linux engine is a binary, open kernels are Metal-only |

## 1. What was actually inspected

- Cloned the repo (`git clone --depth 1`), 1.5 MB, 129 files. Read the package,
  model/export/quantization code, the MLX kernels, `llms.txt`, tests, `LICENSE`.
- Cloned the `legacy` branch separately (1.3 MB): it is Needle 2 Python only,
  with no C/C++ engine source either.
- Downloaded the pinned Linux engine and the Needle 3, Mirage and Whistle
  weights from Hugging Face, then ran Needle, Mirage and Whistle locally.
- Parsed the `.cact` archives with the format documented in
  `cactus/model/export.py`; the parsed element counts match the published
  parameter counts exactly.

## 2. Verified facts

### 2.1 Repository and engine

- The main branch is a **Python package** (`cactus-compute` 4.4.0) plus a
  prebuilt-engine loader. **No C/C++ engine source was found on main or the
  legacy branch.** The only open kernels are
  `cactus/mlx/kernels/*.metal`: 252 lines of Apple Metal for the MLX path.
- Linux inference runs `libcactus.so` through `ctypes`
  (`cactus/agent/runtime.py`). Measured on this machine:
  - engine wheel `cactus_runtime-4.2.2-py3-none-manylinux2014_x86_64.whl`:
    **977,019 bytes**;
  - extracted `libcactus.so`: **2,158,144 bytes**, stripped ELF x86-64,
    linked only against libc/libm/pthread/dl;
  - **14 exported `cactus_*` symbols**: `init`, `load`, `models`, `complete`,
    `describe`, `transcribe`, `stream_transcribe_process`,
    `stream_transcribe_stop`, `embed`, `render`, `reset`, `set_audio`,
    `set_threads`, `last_error`.
- Version skew is real: package **4.4.0** pins engine **4.2.2**
  (`cactus/agent/fetch.py: ENGINE_VERSION`), revision
  `7a7cdaecce37d83bea9060a1b8be81daba02c00c`.
- Supported platforms are listed in `fetch.PLATFORMS` (17 entries: macOS,
  Linux x86_64/arm64/armv7/riscv64/mipsel, Windows, Android, iOS, tvOS,
  watchOS, wasm, wasm-component) and `WHEEL_TAGS` (8 Python wheel tags).
  The **Python API was verified working on linux-x86_64** here.
- Gotcha: `cactus/platform.py` is the hosted fine-tuning API client, **not**
  hardware platform support. Hardware support lives in `cactus/agent/fetch.py`.
- The Python runtime reads the whole `.cact` file into memory before
  `cactus_load(data, len(data))`; it does not mmap at the Python layer.
  Measured peak RSS: **134 MB** for Needle (35 MB weights), **248 MB** for
  Mirage (21.6 MB weights).
- Telemetry is on by default; `CACTUS_TELEMETRY=0` disables it.

### 2.2 `.cact` format and CQ

`cactus/model/export.py` is a complete format spec: tag `0x05E12A84`,
196-byte header (`<48If`), 44-byte tensor records (`<BBHIIIIQQII`), layer-major
tensors, 64-byte alignment, positional directory, optional probe heads, then a
RAW SentencePiece tokenizer. Matmul weights are **CQ-WxA8**; norms, Hadamard
diagonals and gates are FP16.

CQ encode (public Python in `cactus/model/quantize.py`):

1. split each row into groups of 128;
2. rotate each group by a normalized Walsh-Hadamard matrix;
3. store the group L2 norm as FP16;
4. quantize the unit vector to a Lloyd-Max Gaussian codebook (2/3/4-bit
   codebooks; 1-bit binary and 1.58-bit ternary have analytic codebooks);
5. decode with `(codebook[idx] * norm) @ H`.

The format doc also gives the kernel algebra: because `H` is orthogonal and
symmetric, `⟨qH, x⟩ = ⟨q, xH⟩`, so the Hadamard transform can be applied to the
input activations instead of materializing dequantized weights. That is the
key reusable trick for a Rust CPU kernel.

Two different CQ containers exist in the repo, and they should not be
confused:

- `.cact` CQ: Lloyd-Max + Hadamard, bits 1/2/3/4 (+ ternary record), fully
  documented in `export.py`. This is what Needle/Mirage/Whistle use.
- consolidated `cq-consolidated-v1` safetensors for Nemotron MLX: different
  "ffq" codebooks/permutations, read by `cactus/mlx/checkpoint.py` and Metal
  kernels. Apple-only.

### 2.3 Measured model archives

| Model | File bytes | Params (sum of records) | Tensors | CQ2 | CQ4 | FP16/FP32 | Effective bpw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Needle 3 | 35,335,380 | 121,021,910 | 581 | 115 tensors, 29,898,240 B, 112,558,080 elem | 7 tensors, 4,040,784 B, 7,836,672 elem | 1,250,220 B FP16 + 8,192 B FP32 | 2.336 |
| Mirage | 21,611,043 | 51,258,312 | 806 | 159 tensors, 11,366,098 B, 42,775,680 elem | 4 tensors, 2,393,688 B, 4,642,304 elem | 7,658,346 B FP16 + 44,620 B FP32 | 3.373 |
| Whistle | 16,919,407 | not parsed | - | - | - | - | - |

Needle config: 20 layers, d_model 768, 12 heads / 2 KV heads, vocab 8192,
sliding window 1024, KV window 256; quant scheme
`embedding=4,mhc=4,default=2`, group 128, KV 8-bit, activation 8-bit.
Mirage config: 8 text layers, vision stem 32-512, 16 body layers, 12 attention
layers, canvas 512, `cact_bits=2` with the same 4/4/2 map.

### 2.4 Confidence probe and hybrid routing

- Code: `cactus/model/architecture.py` has `ProbeHead`, `ConfidenceHead`
  (`out_dim=1`, manifest code 2), `RouterHead` (`out_dim=3`, plus a 3-value
  calibration vector) and `EmbeddingHead`. Export layout is in `export.py`.
- The shipped Needle 3 archive contains **one head, code 2 (confidence)**.
  Its six tensors total **37,274 bytes**: probes CQ `(84,768)` (= 21 rows x 4),
  gain FP16 `(21,4)`, query CQ `(4,768)`, row_bias FP16 `(4,21,4)`,
  proj CQ `(1,3072)`, bias FP16 `(1,)`. So **k=4 probes, q=4 queries,
  L+1=21 rows, d_model=768**, probe matrices at 4-bit CQ. The head manifest is
  one FP16 value, `2.0`.
- There is **no router head in the Needle archive**, and **no hybrid routing
  code in the repo**. `llms.txt` only documents returning `confidence` and
  shows the user writing `if confidence >= 0.7: act else escalate`. The
  "route" is an application if-statement, not an engine feature.
- The public hybrid page says the probe "ships as eleven extra tensors". That
  is **not what the open Needle archive contains** (six head tensors + one
  manifest = seven). The page describes Gemma 4 E2B Hybrid checkpoints, which
  are not in this repo; the 11-tensor figure is a public claim we could not
  verify. The Needle confidence head is 4x4, single-logit.
- `confidence` is returned as structured JSON, never parsed from answer text.
  It is the head output when the archive has a trained head, otherwise the
  minimum schema-constrained token probability. Local `cactus finetune` does
  not train the head and `cactus build --lora` drops it, so tuned models can
  report `confidence: None`. Any Rebar pipeline must keep/train the head.

### 2.5 Licenses

- Repository: Apache-2.0 (`LICENSE`).
- Hugging Face metadata: `Cactus-Compute/cactus` (engine), `needle3`,
  `mirage`, `whistle` all report `license: apache-2.0` (checked via the HF API,
  cards last modified 2026-11-05 to 2026-11-29).
- MLX `NOTICE`: parts adapt NVIDIA NemotronH Omni/RADIO under Apache-2.0.
- The Nemotron CQ checkpoint's upstream model materials retain OpenMDW 1.1
  per the Cactus blog; that is separate from Needle/Mirage/Whistle.

### 2.6 Public claim vs verified

| Claim | Status |
|---|---|
| Sub-50 MB agentic/voice/vision models | **Verified**: 35.3 / 21.6 / 16.9 MB |
| Needle 3 tool-calling "8-29 MB" | **Not the full model**: full `needle3.cact` is 35.3 MB; docs say 29-121M params, so 8-29 MB fits smaller depth/size variants |
| Mirage 22 MB vision | **Verified**: 21.6 MB |
| Whistle 16.9 MB ASR | **Verified**: 16.9 MB |
| CQ: 124.45B -> 22.06 GB at 1.418 effective bits | **Arithmetic checks** (`8*22,058,387,180/124,451,429,888 = 1.418`); public blog, not independently downloaded |
| Hybrid: 11-tensor probe, confidence=1-p(wrong), 15-55% handoffs | **Design verified in part**: 1-logit probe exists; 6 tensors in Needle; handoff table is a public claim; no routing code |
| Apache-2.0 prebuilt binaries | **Verified** by LICENSE + HF metadata |

## 3. Prototype measurements

### 3.1 Needle 3 confidence-gated tool calling (pre-registered)

Pre-registration: `/data/agent-work/wt-cactus-research/PREREG.md`.
Script: `bench_needle_conf.py`; results `results_needle_conf_run1.json`,
`results_needle_conf_run2.json`. 16 prompts, 3 tools (weather, calendar,
email), 6 clear calls, 4 under-specified, 3 off-topic, 3 negated.

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Exact-match accuracy | 14/16 | 14/16 |
| Errors | empty-city call (conf 0.2834); "1998 World Cup" -> weather call (0.6053) | same two (0.2798; 0.5855) |
| Precision at t=0.7 | 5/5 accepted calls | 5/5 |
| Call-only handoff at t=0.7 | 3/8 = 38% | 3/8 = 38% |
| All-turn handoff at t=0.7 | 56% | 62% |
| Call-only AUC (n=8) | 1.000 | 1.000 |
| All-turn AUC | 0.571 | 0.500 |
| Median decode | 143.0 tok/s | 48.7 tok/s (load avg 61) |
| Load time | 7.85 s | 4.10 s |
| Peak RSS | 134,128 KB | 133,976 KB |

Kill criteria: **K1 pass** at 0.7, **K2 fires** on the pre-registered all-turn
definition (56/62% > 50%), **K3 pass**, **K4 pass**.

Interpretation:

- Confidence cleanly separated proposed calls in both runs: every correct call
  scored 0.651-0.942, both wrong calls scored 0.28-0.61. But n=8 calls, so this
  is a signal, not proof.
- Correct **refusals** get near-zero confidence (0.002-0.84, mostly <0.1). A
  naive "confidence < 0.7 -> cloud" gate would hand off many correct refusals.
  The probe scores call quality, not whether the turn needs help. Gate only
  proposed calls, or use a middle band plus the existing rules.
- The wrong off-topic call at 0.605 is only 0.095 below the 0.7 threshold; a
  different prompt mix could cross it. Do not ship a fixed threshold without
  calibration on Rebar's distribution.
- Timings are noisy: another load average of 61 was observed, and decode ranged
  5-158 tok/s. The 143 tok/s median from run 1 is the least contended number;
  treat all timings as order-of-magnitude.

Other Needle API checks: `extract` on "Ana ordered 3 widgets on Monday."
returned `{name: Ana, quantity: 3, item: widgets}` in 4.75 s; `embed` returned
**3072 floats** in 0.18 s. A raw dict schema without a `name` fails with
`RuntimeError: cactus_init: tool at index 0 has no name` (exit 1).

### 3.2 CQ vs per-group int reconstruction on Rebar's 3.08M checkpoint

Script: `cq_rebar_recon.py`; checkpoint
`/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt` (3,079,954
params; 50 matrices, 2,277,888 weights tested). CQ is the public algorithm
above; the int baseline is per-group symmetric absmax with the same group 128
and `qmax = 2^(bits-1)-1` (the same formula as Cactus's `fake_quant`).

| bits | CQ weighted rel. error | int weighted | CQ median per matrix | int median | effective bpp |
|---:|---:|---:|---:|---:|---:|
| 2 | **0.340** | 0.756 | **0.117** | 0.456 | 2.125 |
| 3 | **0.184** | 0.265 | **0.034** | 0.044 | 3.125 |
| 4 | **0.096** | 0.114 | 0.0094 | **0.0081** | 4.125 |

At 2 bits the Hadamard rotation cuts weighted reconstruction error by 55% and
the median matrix error by 74%. At 3 bits it still wins. At 4 bits the picture
is mixed: CQ wins weighted (dominated by large tensors) but loses the median.
This is evidence for CQ at low bit widths on our own weights, but it measures
  reconstruction error, not task accuracy. The int2 baseline uses `qmax=1`
  (clip to -2..1, four levels), the same formula as Cactus's own `fake_quant`;
  a different 4-level int2 could narrow the gap.

Sizing implication for a 30-100M CPU model at 2.125 bpp: **8.0 MB at 30M**,
**26.6 MB at 100M**, before embeddings/overheads.

### 3.3 Mirage and Whistle smoke tests

- Mirage on a 320x200 synthetic image: OCR read **"REBAR 42"** correctly and
  found the red square and blue circle. `describe` took 5.86 s, load 6.24 s,
  RSS 248,188 KB.
- **Coordinate gotcha**: Mirage bboxes behave as a normalized 0-1000 grid, not
  input pixels. Resizing the same image from 320x200 to 640x400 returned
  identical bboxes (e.g. red square `[57,115,387,444]` both times). Any consumer
  must rescale to the real image size.
- Whistle on a 1 s 440 Hz tone (no speech): `{"text": "", "language": "",
  "ttft_ms": 0.0, "decode_tps": 0.0}` in 1.17 s, as documented for non-speech;
  `Whistle.embed` returned 6656 floats in 0.72 s. API works on Linux CPU; ASR
  quality was not tested on real speech.
- Rebar demo baseline: `scripts/demo.py "whats on my shoping list"` ran in
  **4.627 s** wall (includes Python/torch start), 3,079,954 params, 12.4 MB
  checkpoint.

## 4. Fit for Rebar

### (a) Hybrid confidence probe + cloud fallback

**Reusable idea, not the artifact.** The probe is 37 KB, post-hoc, leaves the
answer byte-identical, and returns a structured score. But it is trained for
Needle's hidden states and the training code/loss for it are not in the repo.
Rebar already has a model-free `cascade_router.py` with fail-closed rules and a
`call_gate.py` provenance ledger; a learned probe should be an additional
feature for the repair accept/decline decision, not a replacement for those
rules. Rebar's 3M model only repairs, never answers, so the natural label is
"did this repair help or hurt" on the Rebar suite. Our Needle sample says the
score is useful for proposed calls and misleading for refusals, so the gate
must be call-aware.

### (b) CQ for a 30-100M CPU replacement

**Best reuse.** The algorithm, packing, header and decode algebra are fully
documented and Apache-2.0. A Rust implementation would: rotate each 128-group
of the input with a fast Walsh-Hadamard transform, dot with the packed codebook
indices, scale by the FP16 group norms, and write the output. No Cactus binary
or Metal kernel is needed. Risks: the public encoder needs JAX (`[train]`
extra; we ported it to numpy for the test), format versions are pinned by tag
and generation, 4-bit showed no clear win here, and Needle's quality comes from
QAT with the quantizer in the loop, which a post-hoc Rebar quantization would
not reproduce. The 1.418-bit Nemotron result is a public claim; our own
2.125-bpp test is measured.

### (c) Needle 3 as tool-calling model / teacher

**Pilot offline only.** It is 121M params (40x Rebar), 35.3 MB, Apache-2.0,
runs on Linux CPU, and has a clean tool/extraction API. But its tokenizer,
schemas and confidence head are its own, and it cannot replace Rebar's rules
layer. The credible use is generating filtered tool-call and extraction
examples (keep confidence >= 0.7 and grounded args), distilling into Rebar's
3M decoder, and evaluating on Rebar's suite. Its 3072-d embedding is another
possible teacher signal for the retrieval organ, but that is a separate pilot.

### (d) Mirage as an image organ vs CLIP+DINOv3

**Complement, not replacement.** Mirage emits structured JSON (objects, masks,
bboxes, OCR text, form fields); it has no embedding API, so it cannot replace
CLIP/DINOv3 for retrieval. It is 21.6 MB, Apache-2.0, runs on Linux CPU, but
~6 s per small image and 248 MB RSS. It is plausible as an on-demand OCR /
region-proposal organ for documents, with the normalized-coordinate conversion
and a latency budget. Keep CLIP+DINOv3 for the embedding path.

### (e) Cactus kernels/engine speed vs the Rust decoder

**No-go for porting.** The Linux engine is a stripped binary with a 14-function
ABI; its source is not in the repo. The only open kernels are 252 lines of
Metal for macOS MLX, and the CQ MLX server requires one Apple GPU. There is no
kernel source to compare with, and no evidence that the Cactus engine is
faster per parameter than Rebar's Rust decoder. Measured Needle decode was
~143 tok/s median in the least-contended run for a 121M model; Rebar's decoder
is 3M and already ours. Adopting the engine would add an opaque 121M model and a
binary dependency, not remove work.

## 5. Stay/go plan

| # | Action | Verdict | Next step (2 min) | Kill criterion |
|---|---|---|---|---|
| 1 | CQ for our next 30-100M model | **GO** | Port `cq_quantize`/`_cq_pack` to numpy or Rust and quantize one Rebar checkpoint | Task accuracy at 2.125 bpp drops more than the agreed budget vs int8 |
| 2 | Learned confidence probe on the repair head | **PILOT** | Dump hidden states + correct/incorrect labels from the Rebar repair suite, fit a logistic probe | Precision at threshold not better than `cascade_router`, or ECE > 0.1 |
| 3 | Needle 3 teacher | **PILOT** | Generate 500 filtered tool-call/extraction examples, distill, evaluate on the Rebar suite | No suite gain over the current 3M model |
| 4 | Mirage OCR organ | **PILOT (optional)** | Run 20 real document images, compare OCR to the current path | <90% character accuracy or >2 s/page |
| 5 | Cactus engine/kernels | **NO-GO** | Re-check upstream in 3 months for open C++ source | Never port a binary kernel |

## 6. Sources (all fetched 2026-12-21, within 6 months)

- [cactus-compute/cactus repository](https://github.com/cactus-compute/cactus),
  commit `6bd2eee` (2026-12-20), v4.4.0.
- [Cactus Hybrid](https://cactuscompute.com/hybrid) - probe/handoff claims.
- [Cactus Research](https://cactuscompute.com/research) - paper list,
  including "Whole-Model Quantization Below 4 Bits Per Weight for On-Device
  Multimodal Models".
- [Cactus Quants / Nemotron CQ blog](https://cactuscompute.com/blog/nemotron-cq)
  - 1.418-bit arithmetic and mixed-precision table.
- [CQ paper (OpenReview PDF)](https://openreview.net/pdf?id=Q6FcVpI1SO) - linked
  from the research page; the PDF itself was blocked by an OpenReview browser
  challenge, so its contents are cited via the blog, not read directly.
- [Cactus homepage](https://cactuscompute.com) - sub-30MB and sub-2-bit claims.
- Hugging Face model cards: [engine](https://huggingface.co/Cactus-Compute/cactus),
  [Needle 3](https://huggingface.co/Cactus-Compute/needle3),
  [Mirage](https://huggingface.co/Cactus-Compute/mirage),
  [Whistle](https://huggingface.co/Cactus-Compute/whistle).

## 7. Artifacts

- [`PREREG.md`](/data/agent-work/wt-cactus-research/PREREG.md)
- [`bench_needle_conf.py`](/data/agent-work/wt-cactus-research/bench_needle_conf.py)
- [`results_needle_conf_run1.json`](/data/agent-work/wt-cactus-research/results_needle_conf_run1.json)
- [`results_needle_conf_run2.json`](/data/agent-work/wt-cactus-research/results_needle_conf_run2.json)
- [`cact_inspect.py`](/data/agent-work/wt-cactus-research/cact_inspect.py)
- [`cq_rebar_recon.py`](/data/agent-work/wt-cactus-research/cq_rebar_recon.py)
- [`mirage_sample.png`](/data/agent-work/wt-cactus-research/mirage_sample.png)
- Repo clone: `/data/agent-work/wt-cactus-research/cactus`; legacy clone:
  `/data/agent-work/wt-cactus-research/legacy/cactus`.
