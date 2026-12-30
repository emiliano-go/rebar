<!-- description: Every external dataset and base model used in training, with licenses and attribution. -->

# Datasets and attribution

Licenses are as shown on each Hugging Face page when this was written. Read the license
itself before redistributing anything.

## Datasets

| Dataset | By | License | Used for |
|---|---|---|---|
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | Rajpurkar et al. | CC BY-SA 4.0 | core span, rerank |
| [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) | Stanford NLP | CC BY-SA 4.0 | core entailment |
| [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) | Amazon Science | CC BY 4.0 | input head, conversation type |
| [xLAM function calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | Salesforce | CC BY 4.0, gated | call head |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Team-ACE | Apache 2.0 | next step, assistant intent, tool descriptions |
| [Glaive function calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | Glaive AI | Apache 2.0 | next step, tool choice |
| [Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Nous Research | Apache 2.0 | tool choice, actionability |
| [MCP-Atlas](https://huggingface.co/datasets/ScaleAI/MCP-Atlas) | Scale AI | CC BY 4.0 | tool set |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Yang et al. | CC BY-SA 4.0 | rerankers, reader |
| [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue) (mirror) | Trivedi et al. | no tag on the mirror; check the authors' release | web, answer generator |
| [MRDA](https://github.com/ictnlp/SILICONE) via SILICONE | ICSI; SILICONE authors | CC BY-SA 4.0 per the build script | conversation type |
| [VQAv2 sample](https://huggingface.co/datasets/Multimodal-Fatima/VQAv2_train) (mirror) | Goyal et al. | no tag on the mirror; see [visualqa.org](https://visualqa.org) | visual question head |
| [CIFAR-100](https://huggingface.co/datasets/uoft-cs/cifar100) | Krizhevsky | unknown | vision probe |
| [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) | Masry et al. | GPL-3.0 | image type head |
| [ImageNette](https://huggingface.co/datasets/frgfm/imagenette) | fast.ai | Apache 2.0 | image type head |
| DocVQA, SROIE, FUNSD | their authors | not verified | image type head |
| [IAM handwriting lines](https://huggingface.co/datasets/cyttic/iam-lines-real) | IAM authors; HF `cyttic` mirror | mirror has no licence field; underlying IAM is research/non-commercial; `Teklia/IAM-line` card claims MIT | personal handwriting writer-held-out evaluation |

**Before publishing checkpoints:** the image type head was trained partly on a GPL-3.0
dataset and on sets whose license is not verified. CC BY-SA sources may require derived
data to be shared under the same license.

## Base models

| Model | License |
|---|---|
| [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2) | MIT |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Apache 2.0 |
| [t5-small](https://huggingface.co/google-t5/t5-small) | Apache 2.0 |
| [minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2) | CC BY 4.0 |
| MiniLM cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2` | not verified |
| [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) | Apache 2.0 |
| [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache 2.0 |
| [D-FINE](https://huggingface.co/ustc-community/dfine-small-coco) | Apache 2.0 |
| [TrOCR small handwritten](https://huggingface.co/microsoft/trocr-small-handwritten) | no tag |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) and its DSpark draft | LFM Open License 1.0 |

## Generated data

Several datasets are written or rephrased by a local model
(NVIDIA Nemotron Dory 2.0 4B, run with llama.cpp). Before publishing them, check what
that model's license says about its outputs. Upload links will be added here.

## Savant data

The "Savant" function-calling rows under `/data/agent-work/tmp/savant_fc*` are **not clean
training data**. Their tool-function entries are copied from BFCL eval schemas (measured
exact schema matches: 4,500/4,500 single-turn rows across `savant_fc_10k` and 1,000/1,000
in `savant_fc_ext/java_js.jsonl`; multi-turn rows copy BFCL `multi_turn_func_doc` entries).
They are quarantined. The earlier "SubQ Savant 1.4 paid subscription" attribution is
unsupported and is withdrawn. Use ToolACE open schema rows built by
`training/rebuild_open_schema_rows.py` instead.
