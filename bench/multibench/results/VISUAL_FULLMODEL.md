# Full-model visual benchmark (production multimodal turn)

Protocol: every item calls `handle_visual_chat_turn(images, text, ctl=ToolCtl(...))`, the same entry used by `/v1/chat/completions` with an image. CIFAR-100 has no chat label-list surface, so it calls the production `/v1/rebar/vision` handler with explicit labels (per-label ablation).

Command (run from the checkout under test):

```bash
.venv/bin/python bench/multibench/run_visual_fullmodel.py \
  --docvqa-limit 100 --chartqa-limit 100 \
  --ocrbench-datasets IAM,SROIE --ocrbench-limit 50 \
  --cifar-limit 100 --out <result.json>
```

Baseline: master `9094c390` (before default-on commits). After: `opt/vision-defaults`.

| Benchmark | Before | After |
|---|---:|---:|
| OCRBench IAM+SROIE, n=100 | accuracy 0.14, line recall 0.34 | **0.32 / 0.53** |
| OCRBench IAM, n=50 | exact 0.04, recall 0.04 | **0.40 / 0.42** |
| OCRBench SROIE, n=50 | exact 0.24, recall 0.64 | 0.24 / 0.64 |
| DocVQA first 100 | ANLS 0.3148, abstain 0.03 | 0.3148 / 0.03 |
| ChartQA first 100 | relaxed 0.11, official 0.03, abstain 0.24 | 0.12 / 0.03 / 0.15 |
| CIFAR-100 first 100 (`/v1/rebar/vision` labels) | top-1 0.73 | 0.73 |

The gain is concentrated in handwriting (IAM); SROIE, DocVQA, ChartQA and CIFAR are flat or small. The full harness also records latency and per-item predictions.
