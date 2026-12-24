# Shipped vision heads (frozen SigLIP2 features)

Trained by `training/train_vision_heads.py`; image features by
`training/encode_vision_features.py`. The encoder is never fine-tuned.

| File | Head | Labels / vocab | Held-out measurement |
|---|---|---|---|
| `classifier_head.npz` (+ `.json`, `.metrics.json`) | linear probe over 768-d pooled embeddings | `DEFAULT_VISUAL_LABELS` (7 document/UI/photo classes) | 36.7% -> 100% on a weak-label held-out split from the same public sources (see caveat) |
| `cifar100_head.npz` (+ `.json`) | linear probe over 768-d pooled embeddings | CIFAR-100 fine labels | 74.9% zero-shot -> 82.6% top-1 (n=1000 test) |
| `vqa_head.pt` (+ `.json`) | cross-attention question-over-patches | 368 VQAv2 train answers | 24.9% majority -> 29.8% official VQA accuracy (n=1000 val; 24.9% majority) |

The default classifier head is trained on public corpora (DocVQA, ChartQA,
SROIE, FUNSD, ImageNette, the Rebar UI screenshot corpus, and rendered public
code) using dataset-level weak labels. Its held-out split comes from the same
sources, so 100% measures separability of those sources, not open-world
semantic accuracy; the zero-shot prompt-bank baseline on the same split is
36.7%. Treat it as a cheap domain router and keep zero-shot fallback for
custom label sets.

Retrain:

```bash
python training/encode_vision_features.py --root <label-dir> --out features.npz
python training/train_vision_heads.py classifier --features features.npz \
    --out models/vision_head/classifier_head.npz
python training/train_vision_heads.py vqa --features-dir <vqa-feature-dir> \
    --out models/vision_head/vqa_head.pt --class-balanced
```
