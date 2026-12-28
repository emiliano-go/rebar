<!-- description: Training the vision heads and the low-bit vision encoder. -->

# Visual head

The encoder is SigLIP2 and is not fine-tuned. Small heads sit on its features.

| Head | Data | Held-out result |
|---|---|---|
| Image type, 7 classes | DocVQA, ChartQA, SROIE, FUNSD, ImageNette, UI screenshots, rendered code; labelled by source | 100%, on the same sources; treat as a router only (zero-shot 36.7%) |
| CIFAR-100 probe | CIFAR-100 | 82.6% top-1, zero-shot 74.9% (n=1,000) |
| Visual question answering | VQAv2 train sample plus 3,077 rows | 37.7% VQA accuracy, majority answer 24.9% (n=1,000) |

```bash
python training/encode_vision_features.py --root <label-dir> --out features.npz
python training/train_vision_heads.py classifier --features features.npz --out models/vision_head/classifier_head.npz
python training/train_vision_heads.py vqa --features-dir <vqa-feature-dir> --arch pooled_fusion \
    --soft-targets <soft.npz> --hidden 1536 --dropout 0.3 --weight-decay 0.1 --epochs 100 \
    --out models/vision_head/vqa_head.pt
```

Low-bit encoder (2 and 3 bits, distilled against the full-precision encoder):

```bash
python training/qat_vision_cq.py --steps 120 --batch-size 16 --lr 1e-4
```

Object detectors (D-FINE, OWLv2) and handwriting recognition (TrOCR) are used as published.
