# Image -> text bridge: pre-registration

Date: 2026-12-21, written before the CLIP run. Worktree `wt-jepa-research`.
Builds on [`IMAGE_ORGAN.md`](IMAGE_ORGAN.md); does **not** reopen the text/memory JEPA NO-GO.

## Question

Can a small pretrained image-text model act as a real bridge from an image to Rebar's
text side on the same CIFAR-10 setup, at CPU cost, and how does it compare with the
DINOv3 image encoder plus a supervised adapter?

## Assets

- CLIP checkpoint: `ViT-B-32` / `laion2b_s34b_b79k` via `open_clip_torch` (~350 MB) if it
  installs; fallback `MobileCLIP-S0` (~50 MB) or no bridge.
- Same CIFAR-10 test split, seed 1234: 1,000 gallery (100/class) + 500 query (50/class).
- Same ephemeral venv under `/data/agent-work/tmp`; no product or shared-env edits.
- CPU only (RTX 3070 unused; CUDA torch is a ~2.5 GB download).

## Test

1. **Zero-shot bridge**: CLIP text prompts for the 10 CIFAR classes (prompt ensemble,
   e.g. "a photo of a {class}", "a blurry photo of a {class}"); image embedding dot text
   embedding times the model's logit scale; top-1 over the 10 class prompts.
2. **Query -> class retrieval**: same text prototypes, recall@5 over classes.
3. **Image -> image retrieval**: the IMAGE_ORGAN protocol (gallery vs query, class top-1 /
   recall@5) for CLIP, directly comparable to DINOv3's 0.904 / 0.986.
4. **DINOv3 + adapter**: ridge linear adapter trained on the 1,000 gallery
   (384-d image embedding -> 10-way one-hot), evaluated on the 500 queries.
   CLIP + adapter is run too, for symmetry.
5. **Latency**: image-tower ms/image on 16 CPU threads; text tower once per prompt set.

## Go/no-go rule (fixed now)

- **BRIDGE GO** iff zero-shot class top-1 >= 0.60 and CPU image latency <= 150 ms/image.
- **NO-GO** otherwise; report the exact failing number.
- Secondary, reported not decisive: if DINOv3+adapter beats CLIP zero-shot by > 0.10 top-1,
  the adapter route is preferable whenever labels exist; if CLIP zero-shot is within 0.05,
  the zero-shot bridge is preferable because it needs no labels.
- The DINOv3 retrieval number (0.904) is an image-to-image upper context, not a text
  bridge; it is reported next to the bridge numbers but not used as the bridge threshold.

## Caveat

CIFAR-10 is 32x32 natural photos, not Rebar's screenshots/documents. A pass here means
the bridge mechanism is viable, not that it works on Rebar's image domain or product.
