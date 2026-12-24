# Shipped vision heads (frozen SigLIP2 features)

Trained by `training/train_vision_heads.py`; image features by
`training/encode_vision_features.py`. The encoder is never fine-tuned.

| File | Head | Labels / vocab | Held-out measurement |
|---|---|---|---|
| `classifier_head.npz` (+ `.json`, `.metrics.json`) | linear probe over 768-d pooled embeddings | `DEFAULT_VISUAL_LABELS` (7 document/UI/photo classes) | 36.7% -> 100% on a weak-label held-out split from the same public sources (see caveat) |
| `cifar100_head.npz` (+ `.json`) | linear probe over 768-d pooled embeddings | CIFAR-100 fine labels | 74.9% zero-shot -> 82.6% top-1 (n=1000 test) |
| `vqa_head.pt` (+ `.json`) | pooled question/image + question-attended patches (`pooled_fusion`) | 1802 VQAv2 train annotator answers (count >= 2) | 24.9% majority -> 37.7% official VQA accuracy (n=1000 val) |

The default classifier head is trained on public corpora (DocVQA, ChartQA,
SROIE, FUNSD, ImageNette, the Rebar UI screenshot corpus, and rendered public
code) using dataset-level weak labels. Its held-out split comes from the same
sources, so 100% measures separability of those sources, not open-world
semantic accuracy; the zero-shot prompt-bank baseline on the same split is
36.7%. Treat it as a cheap domain router and keep zero-shot fallback for
custom label sets.

`cifar100_head.npz` is wired into the same label-matched probe registry, so a
caller passing the CIFAR-100 fine labels gets it from `_default_vision_head`
automatically. Production slice (200 stratified test images through
`classify_image` with the shipped head): 71.0% zero-shot -> 83.0% top-1.

The VQA head is trained on the 1000-row VQAv2 train sample plus 3077 disjoint
rows from the public `Multimodal-Fatima/VQAv2_train` shard
`train-00000-of-00144`; targets are the soft distribution over all ten
annotator answers, which also lifts answer coverage. `vqa_head.pt` uses
`organ.visual_vqa_head.PooledFusionVqaHead` (`arch=pooled_fusion`), 9.65M
parameters.

Retrain:

```bash
python training/encode_vision_features.py --root <label-dir> --out features.npz
python training/train_vision_heads.py classifier --features features.npz \
    --out models/vision_head/classifier_head.npz
python training/train_vision_heads.py vqa --features-dir <vqa-feature-dir> \
    --arch pooled_fusion --soft-targets <soft.npz> --hidden 1536 \
    --dropout 0.3 --weight-decay 0.1 --epochs 100 --out models/vision_head/vqa_head.pt
```
