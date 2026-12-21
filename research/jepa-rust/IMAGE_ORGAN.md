# Image organ feasibility: measured retrieval test and adoption design

Date: 2026-12-21. Worktree `wt-jepa-research`, branch `research/jepa-rust`.
Pre-registration: [`IMAGE_ORGAN_PREREG.md`](IMAGE_ORGAN_PREREG.md) (written before the run).
Code: [`vision_eval.py`](vision_eval.py). This is the image-organ follow-up to
[`REPORT.md`](REPORT.md) §3.3; the text/memory JEPA verdict there is unchanged (NO-GO).

## 0. Verdict

**NO-GO by the pre-registered rule, with retrieval quality passing and CPU ingest latency failing.**

| pre-registered condition | threshold | measured | pass |
|---|---|---|---|
| encoder top-1 (CIFAR-10 class retrieval) | >= 0.60 | **0.904** | yes |
| encoder top-1 minus pixel baseline | >= +0.20 | **+0.650** (0.904 vs 0.254) | yes |
| participation ratio | >= 16 of 384 | **32.54** | yes |
| CPU ingest latency | <= 150 ms/image | **249.35 ms/image** | **no** |

So: the pretrained vision encoder is clearly usable for image similarity, but a
256x256 ViT-S/16 on this CPU is too slow for a per-turn hot path. It is fine for
offline/batch ingest. The real adoption blocker is not retrieval quality: it is
the missing bridge from image embeddings to Rebar's text decoder (and the absent
product surface). No OCR/QA is claimed or tested.

**Follow-up (same day)**: the bridge was tested with CLIP ViT-B/32. Zero-shot
text -> image top-1 was 0.936 at 126 ms/image (pre-registered GO), beating DINOv3
+ a supervised adapter (0.920). See [`IMAGE_TEXT_BRIDGE.md`](IMAGE_TEXT_BRIDGE.md).

## 1. Asset check (exact blocker and what was obtained)

Checked before downloading:

| asset | local state | action |
|---|---|---|
| vision checkpoint (CLIP/SigLIP/DINO/V-JEPA) | none in `~/.cache/huggingface`, `/data/hf`, `/data/caches`, `models/` | downloaded **DINOv3 ViT-S/16** (`vit_small_patch16_dinov3.lvd1689m`, timm), 83 MB |
| image corpus | no real image dataset; 196 incidental PNGs under `/data/bench` | downloaded **CIFAR-10**, 170,498,071 bytes (341 MB on disk extracted) |
| torch vision stack | repo `.venv` has torch 2.15.0+cpu but no torchvision/timm/PIL | ephemeral venv `/data/agent-work/tmp/vision-venv` (1,015 MB): torch 2.16.0+cpu, torchvision 0.29.2+cpu, timm 1.0.32 |
| CUDA | RTX 3070 present | not used; CUDA torch would be a ~2.5 GB download, CPU was enough for a feasibility test |

Nothing was added to the product tree or to a shared venv. The torch/vision stack,
weights and CIFAR live under `/data/agent-work/tmp` and are not committed.

## 2. Test

- Encoder: DINOv3 ViT-S/16 (`vit_small_patch16_dinov3.lvd1689m`), frozen, 384-d CLS
  output. DINOv3 is a self-distilled self-supervised vision encoder in the
  DINO/JEPA family; it is **not** a JEPA with a latent predictor, and the
  Balestriero-LeCun text-JEPA paper classifies DINOv2 as a "bad-view JEPA".
  Named exactly here so the result is not over-claimed as "JEPA".
- Data: CIFAR-10 test split, seed 1234: 1,000 gallery (100/class) + 500 query
  (50/class), disjoint, 10 classes.
- Input: encoder's own config, 256x256 resize/crop, ImageNet normalization, batch 64.
- Baselines: raw 32x32x3 pixels (cosine), 8-bin per-channel color histogram (cosine).
- Metrics: class-retrieval top-1 / recall@5, mean same-class vs different-class
  cosine, participation ratio (effective-rank proxy), wall time.

## 3. Measured results

Command (exit 0):

```bash
cd /data/agent-work/wt-jepa-research/research/jepa-rust
TMPDIR=/data/agent-work/tmp HF_HOME=/data/agent-work/tmp/hf NTHREADS=16 \
  /data/agent-work/tmp/vision-venv/bin/python vision_eval.py
```

| representation | dim | top-1 | recall@5 | same-class cos | diff-class cos | participation ratio | ms/image |
|---|---|---|---|---|---|---|---|
| raw 32x32 pixels | 3,072 | 0.254 | 0.584 | 0.8301 | 0.8182 | 8.96 | 0.12 |
| color histogram (8 bins) | 24 | 0.202 | 0.586 | 0.6227 | 0.5924 | 8.49 | 0.29 |
| **DINOv3 ViT-S/16** | 384 | **0.904** | **0.986** | 0.6829 | 0.5378 | 32.54 | **249.35** |

Wall time for the encoder: 273 s gallery + 101 s query = 374 s for 1,500 images,
16 CPU threads. The pixel/histogram baselines are < 1 s.

## 4. Reading

- **Quality is not the problem.** 0.904 top-1 and 0.986 recall@5 against 0.254/0.584
  for raw pixels; the gap is far above the pre-registered bar. Embeddings are
  non-collapsed (PR 32.5 of 384; same-class cosine 0.683 vs 0.538 different-class).
- **Latency is the measured problem on CPU.** 249 ms/image at 256x256. The
  150 ms threshold fails. At 224x224 the token count drops 23% (196 vs 256),
  which is still ~190 ms by scaling: not enough. This is an ingest-time cost,
  not a per-query cost: one 384-d vector is 1.5 KB and cosine search is microseconds.
- **The unmeasured variable is the GPU.** The box has an RTX 3070; a ViT-S/16 at
  batch 64 would plausibly be 10-30x faster there (modeled, **not measured**,
  because CUDA torch was not downloaded).
- **The real blocker is the bridge.** These embeddings are image-only. Rebar's
  decoder is text-only; to use an image the system needs either a shared
  image-text space (CLIP/SigLIP) or a trained adapter/captioner. DINOv3 alone
  cannot answer "which tool/document does this image refer to".

## 5. Adoption design for a future image organ

**Goal**: image attachment → image embedding → text-side candidates → Rebar's
existing decoder/floor. Rebar remains the only text generator; no OCR/QA is implied.

1. **Encoder**: SigLIP-B/16 or CLIP ViT-B/32 for a zero-shot image-text bridge
   (both give a shared space); DINOv3 only if an adapter is trained on
   (image, caption/tool) pairs. V-JEPA 2 (80M-2B) is video-first and heavier; not
   the first choice for still-image retrieval.
2. **Ingest path**: attachment bytes → decode (PIL) → resize/normalize → frozen
   encoder → L2-normalized vector (384-768 f32, 1.5-3 KB) → vector index.
   Store the model id and preprocessing version with every vector.
3. **Text bridge**: image vector → top-k text prototypes (tool names, document
   titles, canonical commands) or nearest caption → inject as a short text block
   into the decoder prompt. This is the part that turns an embedding into a
   Rebar-usable signal, and it must be evaluated end-to-end (tool/intent EM), not
   only as retrieval.
4. **Product surface**: image attachment in chat, "find similar images" in
   document search, layout retrieval for screenshots. Needs an upload path,
   storage/retention policy, and a UI; none exists today.
5. **Metrics to pre-register before building**: retrieval recall@k on held-out
   image classes; bridge accuracy (does the injected text name the right
   tool/document); end-to-end tool+action and argument EM; p50/p95 latency and
   RSS on the serving box; privacy/retention checks.
6. **Cost**: measured 249 ms/image CPU (ViT-S/16 at 256); modeled < 10-30 ms on
   the RTX 3070 (not measured). Storage is negligible. Batch/offline ingest is
   already viable today.
7. **Risks**: CIFAR-10 is natural photos, while Rebar's images would be
   screenshots/documents (domain shift); OCR is a separate model, not JEPA;
   image data may be sensitive; and there is no local image corpus to tune on.

## 6. Measured / modeled / open

**Measured**: retrieval metrics in §3, encoder wall time, asset sizes, env versions,
pre-registered rule outcome.

**Modeled**: GPU latency (< 10-30 ms), storage/index cost, bridge accuracy (no
bridge was trained).

**Open**: SigLIP/CLIP head-to-head on the same split; domain shift to screenshots;
bridge training and end-to-end intent EM; whether a product surface justifies the
cost. The image organ stays a *conditional* direction, not an adopted one.

## 7. Sources

Recent (<= 6 months from 2026-12-21):

- 360°-JEPA, https://arxiv.org/abs/2612.22573 (14 Dec 2026): pretrained visual encoder adaptation in latent space, 1.5 GPU-hours for 85k panoramas.
- LeVJEPA scaling laws, https://arxiv.org/abs/2612.06223 (3 Dec 2026): video JEPA scaling 5.5M-1.01B encoders.
- SADL, https://arxiv.org/abs/2611.21596 (16 Nov 2026): encoder-side anti-collapse.
- Why JEPA and LeJEPA can fail, https://arxiv.org/abs/2612.26987 (16 Dec 2026): impossibility at global optima.
- The JEPA Paradox in Language, https://arxiv.org/abs/2607.23531 (26 Jul 2026): text JEPA failure modes.
- Text JEPA alignment, https://arxiv.org/abs/2610.39302 (29 Oct 2026): representation-alignment evidence, not generation.

Older but used:

- DINOv3, https://arxiv.org/abs/2508.10104 (Aug 2025): the encoder family measured here.
- V-JEPA 2, https://arxiv.org/abs/2506.09985 (Jun 2025): video JEPA and robot planning.
- LeJEPA, https://arxiv.org/abs/2511.08544 (Nov 2025): SIGReg.
- timm model card `vit_small_patch16_dinov3.lvd1689m`.
