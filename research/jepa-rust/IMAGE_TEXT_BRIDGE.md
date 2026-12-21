# Image -> text bridge: measured CLIP test and design comparison

Date: 2026-12-21. Worktree `wt-jepa-research`. Pre-registration:
[`IMAGE_TEXT_BRIDGE_PREREG.md`](IMAGE_TEXT_BRIDGE_PREREG.md) (written before the run).
Code: [`bridge_eval.py`](bridge_eval.py). Builds on [`IMAGE_ORGAN.md`](IMAGE_ORGAN.md);
the text/memory JEPA verdict is unchanged (NO-GO).

## 0. Verdict

**BRIDGE GO by the pre-registered rule** (zero-shot class top-1 >= 0.60 and CPU latency
<= 150 ms/image):

| condition | threshold | measured | pass |
|---|---|---|---|
| CLIP zero-shot class top-1 (500 queries) | >= 0.60 | **0.936** | yes |
| CLIP CPU image latency | <= 150 ms/image | **126.3 ms** | yes |

The stronger finding is the comparison: **CLIP zero-shot (0.936) beats DINOv3 + a
supervised linear adapter (0.920)** and is only 0.008 below CLIP + adapter (0.944) on
this setup. If the organ needs a text bridge, the shared CLIP/SigLIP space is the right
asset; DINOv3 alone is not a bridge.

Caveat: CIFAR-10 is 10 coarse classes of natural photos, not Rebar's screenshots or
documents. This is a mechanism pass, not a domain pass.

## 1. Assets obtained (ephemeral, not committed)

- `open_clip_torch` 4.3.0 + `ViT-B-32` / `laion2b_s34b_b79k` (~350 MB weights) in the
  `/data/agent-work/tmp/vision-venv` used for IMAGE_ORGAN.md.
- Same CIFAR-10 test split, seed 1234: 1,000 gallery (100/class) + 500 query (50/class).
- CPU only, 16 threads; RTX 3070 unused (CUDA torch would be ~2.5 GB).
- No product or shared-venv edits.

## 2. Test

1. **Zero-shot bridge**: 5 prompt templates per class, text embeddings averaged and
   L2-normalized, image embedding dot prototype; top-1 over the 10 classes.
2. **Query -> class recall@5**: same prototypes.
3. **Image -> image retrieval**: the IMAGE_ORGAN protocol (gallery vs query, class
   top-1 / recall@5).
4. **Adapters**: closed-form ridge (lambda 1.0, standardized features) trained on the
   1,000 gallery labels and evaluated on the 500 queries, for CLIP and for DINOv3.
5. **Latency**: image tower, 1,500 images, 16 CPU threads.

Command (exit 0):

```bash
cd /data/agent-work/wt-jepa-research/research/jepa-rust
TMPDIR=/data/agent-work/tmp HF_HOME=/data/agent-work/tmp/hf \
  /data/agent-work/tmp/vision-venv/bin/python bridge_eval.py
```

## 3. Measured results

| representation | dim | top-1 | recall@5 | ms/image |
|---|---|---|---|---|
| **CLIP ViT-B/32 zero-shot text -> image** | 512 | **0.936** | **0.998** | 126.3 |
| CLIP image -> image retrieval | 512 | 0.908 | 0.986 | 126.3 |
| CLIP + supervised ridge adapter | 512 | 0.944 | - | - |
| DINOv3 ViT-S/16 image -> image retrieval | 384 | 0.904 | 0.986 | 193.9 |
| DINOv3 + supervised ridge adapter | 384 | 0.920 | - | - |

Participation ratio of the image embeddings: CLIP 39.69, DINOv3 32.54 of their dims
(non-collapsed). The zero-shot row's ratio in the raw JSON is computed on the 10-d class
scores, not on embeddings, and is **not** an embedding-collapse measure; ignore it.

DINOv3 latency moved from 249 ms (IMAGE_ORGAN.md run) to 194 ms here; the host was
loaded differently. Both numbers are above the 150 ms bar, so the image-organ latency
verdict does not change. CLIP is faster because ViT-B/32 processes 49 patches at 224,
not 256 patches at 256.

## 4. Reading and design comparison

- **Zero-shot bridge works**: 0.936 class accuracy with no training, 0.998 recall@5.
- **CLIP loses nothing on retrieval**: 0.908 vs DINOv3 0.904 top-1, same recall@5.
- **Adapters add little once the space is shared**: +0.008 for CLIP. On DINOv3 the
  adapter is still below CLIP zero-shot (0.920 vs 0.936), because DINOv3 has no text
  space to align to.
- **Design consequence**: the "DINOv3 + adapter" design is dominated on this test.
  Use a CLIP/SigLIP-style shared image-text encoder as the organ's front end, keep the
  adapter only as a domain-shift fallback that needs labeled (image, text) pairs.
- **Latency**: 126 ms/image CPU is acceptable for offline ingest, marginal for a hot
  path; on the RTX 3070 it would be far faster (modeled, not measured).

## 5. What this does not show

- It does not show the bridge works on Rebar's image domain (screenshots, documents,
  charts) or on fine-grained tool/document classes. CIFAR-10 is easy and coarse.
- It does not test OCR or visual QA; CLIP embeddings cannot read text in an image.
- It does not test the end-to-end path (image -> text prototypes -> Rebar decoder ->
  tool/args EM); that is the next experiment if a product surface is wanted.
- It does not change the text/memory JEPA NO-GO.

## 6. Measured / modeled / open

**Measured**: the table in §3, latency, asset sizes, and the pre-registered rule outcome.

**Modeled**: GPU latency, storage/index cost, bridge accuracy on Rebar's domain.

**Open**: SigLIP vs CLIP head-to-head; domain-shift evaluation on real screenshots;
end-to-end bridge -> decoder tool/args EM; product surface and privacy design.

## 7. Sources

Recent (<= 6 months from 2026-12-21):

- 360°-JEPA, https://arxiv.org/abs/2612.22573 (14 Dec 2026): latent prediction with pretrained visual encoders.
- LeVJEPA scaling, https://arxiv.org/abs/2612.06223 (3 Dec 2026): video JEPA scaling laws.
- SADL, https://arxiv.org/abs/2611.21596 (16 Nov 2026): encoder-side anti-collapse.
- Why JEPA and LeJEPA can fail, https://arxiv.org/abs/2612.26987 (16 Dec 2026).
- The JEPA Paradox in Language, https://arxiv.org/abs/2607.23531 (26 Jul 2026).
- Text JEPA alignment, https://arxiv.org/abs/2610.39302 (29 Oct 2026).

Older but used:

- CLIP, https://arxiv.org/abs/2103.00020 (2021): the model measured here.
- SigLIP, https://arxiv.org/abs/2303.15343 (2023): the recommended alternative.
- DINOv3, https://arxiv.org/abs/2508.10104 (Aug 2025): the image-only encoder compared.
- V-JEPA 2, https://arxiv.org/abs/2506.09985 (Jun 2025).
