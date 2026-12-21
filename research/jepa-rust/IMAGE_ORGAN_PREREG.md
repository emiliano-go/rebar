# Image organ: feasibility pre-registration

Date: 2026-12-21. Written before running the vision test. Worktree `wt-jepa-research`.

## Assets checked

| asset | local | public | status |
|---|---|---|---|
| vision checkpoint (CLIP / SigLIP / DINOv2 / V-JEPA) | **none** in `~/.cache`, `/data/hf`, `/data/caches`, `models/` | DINOv2 ViT-S/14 ~90 MB, CLIP ViT-B/32 ~350 MB, SigLIP-B ~800 MB, MobileCLIP-S0 ~50 MB | can be obtained; smallest useful is DINOv2 ViT-S/14 |
| image corpus | no real image dataset; 196 incidental PNGs under `/data/bench` | CIFAR-10 170 MB | can be obtained |
| torch / torchvision / timm | torch 2.15.0+cpu in `rebar/.venv`; no torchvision, no timm | PyPI reachable | ephemeral venv being installed under `/data/agent-work/tmp/vision-venv` |
| CUDA | RTX 3070 present | - | CPU is enough for a small test; CUDA torch would be a 2.5 GB download |

## Test (minimal, real data)

- Encoder: DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, timm pretrained), 384-d
  image embedding, frozen. DINOv2 is classified as a bad-view JEPA in arXiv:2610.39302.
- Data: CIFAR-10 test split, 1,000 gallery (100/class) + 500 query (50/class), disjoint.
- Baseline: raw 32x32x3 pixels, cosine; color histogram (3x8 bins), cosine.
- Metrics: top-1 and recall@5 class retrieval; mean same-class vs different-class cosine;
  participation ratio of embeddings; wall time per image.
- Preprocess: resize 32->224, center crop, ImageNet normalization, batch 64, CPU.

## Go/no-go rule (fixed now)

- **GO for further organ work** iff DINOv2 top-1 >= 0.60 and >= pixel-baseline top-1 + 0.20,
  participation ratio >= 16 of 384, and <= 150 ms/image on CPU.
- **NO-GO** otherwise.
- A GO means the encoder is usable as an image-similarity organ; it does **not** justify
  OCR/QA or a product surface. A bridge to the text decoder is still required.
