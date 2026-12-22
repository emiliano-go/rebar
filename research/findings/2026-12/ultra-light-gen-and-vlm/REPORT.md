# Ultra-Lightweight Grounded Generation (< 60 MB) & Cheap VLMs (< 100 MB) for Rebar

**Date:** 2026-12-22  
**Target Repo:** [`rebar`](file:///home/eclipse/Documents/GitHub/rebar)  
**Scope:** Research survey (arXiv 2024–2026 + open-source Hugging Face checkpoints, Apache-2.0 / MIT only; no production code modified)  
**Baseline Context:** [`copy-constrained-gen-organ/REPORT.md`](file:///home/eclipse/Documents/GitHub/rebar/research/findings/2026-12/copy-constrained-gen-organ/REPORT.md) (`Qwen3-0.6B` @ `240.6 MiB`, `SmolLM2-360M-Instruct` @ `147.8 MiB`) and [`cactus-research/REPORT.md`](file:///home/eclipse/Documents/GitHub/rebar/research/findings/2026-12/cactus-research/REPORT.md) (`CQ` `2.125` / `3.125` / `4.125 bpw`).

---

## 0. TL;DR, ELI5, and Go / No-Go

### TL;DR
1. **The < 60 MB Grounded Generation Reality:** World knowledge is *not* the bottleneck when Rebar supplies `EvidenceSpan`s + `AllowedNumTrie` + `ModernBERT CQ3` NLI, **but syntactic control and the simplicity–faithfulness tradeoff are**. At 77M–135M parameters, models either over-copy (>85% verbatim) or drop qualifiers/negations during multi-fact ELI5 and email drafting. Furthermore, **2-bit post-training quantization (`CQ2`, 2.125 bpw) breaks sub-250M models** without Quantization-Aware Training (QAT).
   - **Top 1 Minimal Grounded Gen (< 60 MB):** **`HuggingFaceTB/SmolLM2-135M-Instruct`** (`134.5M`, **Apache-2.0**, **`54.6 MiB`** in `CQ3` / **`58.3 MiB`** in `emb=CQ4, body=CQ3`). Best causal decoder-only fit—*only* viable for short 1–2 fact paraphrase/ELI5 behind Rebar's NLI + fallback gate; expect higher fallback rates than `SmolLM2-360M-Instruct` (`147.8 MiB`).
   - **Ultra-Compact Specialist Runner-Up (< 35 MB):** **`MBZUAI/LaMini-Flan-T5-77M`** (`77.0M`, **Apache-2.0**, **`~29.7 MiB`** in `CQ3` / `~33.7 MiB` in `CQ4+CQ3`). Outperforms raw `Flan-T5-small` on single-sentence paraphrase/simplification, but is weak at multi-paragraph email drafting and requires an encoder-decoder runtime.
2. **The < 100 MB VLM Reality:** There is **no 2024–2026 sub-150M open-ended generative VLM** that cleanly solves arbitrary `"two cats in a train"` + spatial layout under 100 MB. Usable VLMs bottom out at 222M–256M parameters (~90–108 MiB in `CQ3`), right on the 100 MB cliff.
   - **Top 1 Cheap VLM (< 100 MB):** **`microsoft/Florence-2-base`** (`232M`, **MIT**, **`~89.4 MiB`** in `CQ3` / `~94.1 MiB` in `emb=CQ4, body=CQ3`). Using `<MORE_DETAILED_CAPTION>` + `<OD>`, it directly produces scene descriptions *and* `[x1, y1, x2, y2]` bounding boxes for each cat and the train. Tradeoff: fixed task prompts only (no free-form chat VQA) and requires a DaViT+BART runtime.
   - **0-Extra-MB Immediate Upgrade:** **Training-free `2×2` / `3×3` spatial grid probing on Rebar's existing `SigLIP 2`** ([`organ/visual_organ.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/visual_organ.py)). Gives coarse left/right/center localization and queried-object counting (`0 extra MB`), though Google omitted the LocCa captioning decoder from public `SigLIP 2` releases—so it scores candidate labels rather than generating free-form English captions.

### ELI5 (Explain Like I'm 5)
Think of Rebar as a careful fact-checker holding a clipboard of true facts:
- **For writing (< 60 MB):** A 77M–135M tiny writer (`LaMini-Flan-T5-77M` or `SmolLM2-135M-Instruct`) doesn't need to memorize an encyclopedia because Rebar hands it the clipboard. It *can* rewrite one or two sentences in simpler words, **but** if you squeeze its brain down to 2 bits (`CQ2`), it starts speaking gibberish, and if you hand it five rules for a formal email, it forgets half of them.
- **For seeing (< 100 MB):** A tiny eye-and-brain robot under 100 MB is really tight. `Florence-2-base` (~90 MB in `CQ3`) acts like a point-and-label inspector: it can draw boxes around *"cat 1"*, *"cat 2"*, and *"train"* and describe the scene using preset buttons, though you can't chat with it freely. Before adding even those 90 MB, Rebar can cut an image into a 3×3 tic-tac-toe grid and ask the `SigLIP 2` eye it *already has* (`0 extra MB`) which squares have cats and trains—as long as someone supplies the candidate words to check.

### Go / No-Go Verdict

| Track | Verdict | Decision Rule |
|---|---|---|
| **Sub-60 MB Grounded Gen (`SmolLM2-135M-Instruct` / `LaMini-Flan-T5-77M`)** | **CONDITIONAL GO (Pilot-Only)** | **GO** for 1–2 fact paraphrase / short ELI5 behind Rebar's `AllowedNumTrie` + `ModernBERT CQ3` NLI gate (`CQ3`/`CQ4` only; **NO-GO at `CQ2`**). **NO-GO** as a zero-finetuning replacement for `SmolLM2-360M` / `Qwen3-0.6B` on multi-constraint email drafting (distill Rebar-specific copy-rewrite data first if `<60 MB` is mandatory). |
| **0-MB Spatial Grid `SigLIP 2`** | **GO NOW** | Ship training-free `2×2`/`3×3` tile scoring + dense patch pooling in [`organ/visual_organ.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/visual_organ.py) for queried/closed-set spatial grounding at `0 extra MB`. |
| **Sub-100 MB VLM (`Florence-2-base` / `SmolVLM-256M`)** | **CONDITIONAL GO (Task-Split)** | **GO on `Florence-2-base` (`~89–94 MiB CQ3`, MIT)** if fixed-prompt captioning + spatial `<OD>` boxes suffice. **NO-GO on `SmolVLM-256M` at `CQ2` (`~70 MiB`)** due to severe degradation; **CONDITIONAL** at `CQ3/4` (`~102–108 MiB`, Apache-2.0) only if free-form VQA dialogue is mandatory and `>100 MB` is tolerated. |

---

## 1. Master Comparison Table

*Disk sizes are computed using Rebar's exact `CqMatrix` layout ([`decoder-rs/src/cq.rs`](file:///home/eclipse/Documents/GitHub/rebar/decoder-rs/src/cq.rs)): `CQ_GROUP_SIZE = 128`, `2.125 bpw` (`CQ2`), `3.125 bpw` (`CQ3`), `4.125 bpw` (`CQ4`), plus ~0.6–3.0 MiB for FP16 norms/biases and `group=128` padding.*

| Model / Approach | Params (Total / Non-Emb) | CQ2 Disk Size (`2.125 bpw`) | CQ3 Disk Size (`3.125 bpw`) | License | Can do ELI5 / Paraphrase? | Can do `"2 cats in a train"`? | Go / No-Go |
|---|---:|---:|---:|---|---|---|---|
| **`SmolLM2-135M-Instruct`** | 134.5M / 106.2M | ~37.2 MiB *(broken)* | **54.6 MiB** (`58.3` CQ4+3) | **Apache-2.0** | **Partial** (1–2 fact ELI5/rewrite OK; `IFEval ~29.9%`; weak multi-constraint email) | No (text-only) | **CONDITIONAL GO** (Top <60 MB causal) |
| **`LaMini-Flan-T5-77M`** | 77.0M / 60.5M* | ~20.5 MiB *(broken)* | **~29.7 MiB** (`~33.7` CQ4+3) | **Apache-2.0** | **Partial** (good short paraphrase/simplify; robotic/fragile on email) | No (text-only) | **CONDITIONAL GO** (Top <35 MB seq2seq) |
| **`Flan-T5-small`** | 77.0M / 60.5M* | ~20.5 MiB *(broken)* | **~29.7 MiB** | **Apache-2.0** | **Weak–Partial** (stiffer on conversational ELI5 than LaMini) | No (text-only) | **NO-GO** (LaMini dominates it) |
| **`LaserTagger` / `Felix` / `EdiT5`** | ~30M–110M | ~10–35 MiB | ~15–50 MiB | Apache-2.0 (code) | **No zero-shot ELI5/email** (requires supervised edit pairs) | No (text-only) | **NO-GO** (no open ELI5 weights) |
| **`CoEdIT` (`Large`–`XXL`)** | 770M–11B | ~205+ MiB | ~300+ MiB | CC-BY-4.0 | Yes (at 770M+) | No (text-only) | **NO-GO** (no small checkpoint) |
| **`MobileLLM-125M`** | 125M / 106.6M | ~34.8 MiB | ~50.4 MiB | **CC-BY-NC-4.0** | Weak (base/API focus) | No (text-only) | **NO-GO** (Non-commercial license) |
| **`TriLM-99M` (Spectra)** | 99M / 74.4M | ~21–26 MiB (ternary) | ~38.1 MiB | **Apache-2.0** | **No** (base pretrained only, no SFT) | No (text-only) | **NO-GO** (needs SFT; weak <1B) |
| **`BitNet b1.58`** | ≥ 0.7B–2B+ | ≥ 180+ MiB | ≥ 270+ MiB | MIT | Yes (at 2B) | No (text-only) | **NO-GO** (no <150M instruct weights) |
| **`Mamba-130M`** | 129.1M / 90.5M | ~34.2 MiB | ~49.6 MiB | **Apache-2.0** | **No** (base pretrained only) | No (text-only) | **NO-GO** (no instruct checkpoint) |
| **`RWKV-7-0.1B-G1`** | **191M** / 140.7M | ~50.4 MiB | ~73.2 MiB (`79.2` CQ4+3) | **Apache-2.0** | Weak/unproven ELI5; >60 MB in CQ3 | No (text-only) | **NO-GO** (191M due to 65K vocab) |
| **`DDOT` / `MDLM` / `dLLM` (Diff-LM)** | ~90M–170M | ~25–45 MiB | ~36–65 MiB | MIT / Apache-2.0 | **No** (OpenWebText base; slow denoising) | No (text-only) | **NO-GO** (research watch) |
| **`SigLIP 2` Spatial Grid** | 0 extra *(existing)* | **0 MiB** | **0 MiB** | **Apache-2.0** | N/A | **Closed-set / queried only** (coarse grid location; no open caption) | **GO NOW** (0-MB immediate win) |
| **`Florence-2-base`** | 232M / 192.6M | ~61.8 MiB *(risky)* | **~89.4 MiB** (`~94.1` CQ4+3) | **MIT** | N/A | **Yes** (`<MORE_DETAILED_CAPTION>` + `<OD>` boxes; no free chat VQA) | **CONDITIONAL GO** (Top <100 MB VLM) |
| **`SmolVLM-256M-Instruct`** | 256.5M / 199.9M | ~70.0 MiB *(broken)* | **~101.5 MiB** (`~108.3` CQ4+3) | **Apache-2.0** | N/A | **Partial** (free VQA, weak counting/spatial blur; CQ2 collapses) | **CONDITIONAL GO** (if VQA needed & ~108 MiB OK) |
| **`nanoVLM`** | 222M / 193.7M | ~61.2 MiB *(broken)* | ~88.8 MiB | **MIT** | N/A | **Partial** (educational SigLIP+SmolLM2-135M; weak counting) | **NO-GO** (SmolVLM-256M better aligned) |
| **`GIT-base`** | 177M / 153.6M | ~47.3 MiB | ~68.4 MiB | **MIT** | N/A | **Caption only** (no spatial boxes; weak counting) | **NO-GO** (lacks spatial grounding) |
| **`BLIP-base` (Caption / VQA)** | 224M (VQA: ~385M) | ~59.2 MiB | ~85.9 MiB (VQA: ~145+) | **BSD-3-Clause** | N/A | **Caption only** (VQA variant is ~385M, >145 MiB) | **NO-GO** |
| **`Cactus Mirage`** *(tested)* | 51.2M | **20.6 MiB** (`.cact`) | ~26 MiB | **Apache-2.0** | N/A | **No** (OCR + simple shapes only; not natural scenes) | **NO-GO** (OCR specialist only) |
| **`Moondream 0.5B` / `FastVLM-0.5B`** | ~500M+ | ~140+ MiB | ~190+ MiB | Apache-2.0 / Apple | N/A | Yes (better VQA) | **NO-GO** (way over 100 MB) |

*\*Note: T5 v1.1 / Flan-T5-small uses `tie_word_embeddings=False` (`shared` + `lm_head` = `32.9M` total embedding params out of `76,956,160` total).*

---

## 2. Deep Dive: Minimal Grounded Generation (< 60 MB)

### 2.1 Edit-Based & Copy-Rewrite Architectures (15–35 MB)
- **`MBZUAI/LaMini-Flan-T5-77M` (arXiv:2304.14402, Apache-2.0):** Built on `google/flan-t5-small` (`76,956,160` params, 6 encoder + 6 decoder layers, `d_model=512`, `V=32,128`), fine-tuned on 2.58M GPT-3.5 instruction pairs. In `CQ3` (`3.125 bpw`), it occupies **`~29.7 MiB`** (`~33.7 MiB` with `CQ4` embeddings/lm_head). It notably outperforms raw `Flan-T5-small` on zero-shot rewrite/simplification prompts.
  - **Measured/documented failure modes:** Under-modification (90% verbatim copying), over-simplification that drops modifiers/conditions, lexical looping without `repetition_penalty`, and cliché/truncated multi-paragraph emails.
- **`LaserTagger` / `Felix` / `EdiT5` & Pointer-Generator Networks:** Edit-taggers predict `KEEP` / `DELETE` / `INSERT` operations (or reordering + masked infilling in `Felix` / `EdiT5`, achieving up to 25× decoding speedups over T5). **Why they don't fit out-of-the-box:** No Apache-2.0 general ELI5/email-drafting checkpoints exist; tagger vocabularies (`LaserTagger`) are domain-locked to supervised edit datasets, and edit-tagging cannot easily invent ELI5 analogies (`"think of a cache like a sticky note..."`).
- **`CoEdIT` (Grammarly):** Fine-tuned T5 text-editing suite (`CC-BY-4.0`), but starts at **Large (770M)**—no `<150M` small checkpoint exists.
- **2025–2026 Small Discrete Diffusion LMs (`MDLM` ~169M, `DDOT` ~90M non-emb, `dLLM` Feb 2026):** `DDOT` (2025) handles flexible-length text infilling/editing at 90M non-embedding parameters, and `dLLM` (2026) standardizes training/conversion of BERT/AR backbones into discrete diffusion LMs. However, public checkpoints are OpenWebText research baselines (not ELI5/email instruct), and iterative denoising is slower than short-output AR decoding on CPU.

### 2.2 Sub-150M Causal, Hybrid, and Ternary LMs (2024–2026 arXiv)
- **`HuggingFaceTB/SmolLM2-135M-Instruct` (arXiv:2502.02737, Apache-2.0):** `134.5M` total (`106.2M` non-embedding, `30L, d=576, GQA 9:3, V=49,152`), trained on 2T tokens + SFT/DPO (`smol-smoltalk`). Scores **`IFEval ~29.9%`**, **`MMLU ~29.3%`** (`MT-Bench ~1.98`). Fits cleanly at **`54.6 MiB` (`CQ3`)** or **`58.3 MiB` (`emb=CQ4, body=CQ3`)** and shares the exact Llama-style `RMSNorm + GQA + SwiGLU` architecture already planned for `SmolLM2-360M` in [`copy-constrained-gen-organ/REPORT.md`](file:///home/eclipse/Documents/GitHub/rebar/research/findings/2026-12/copy-constrained-gen-organ/REPORT.md).
- **Why other 2024–2026 tiny candidates fail Rebar's constraints:**
  - **`MobileLLM-125M` (arXiv:2402.14905):** Non-commercial license (`FAIR Noncommercial / CC-BY-NC-4.0`).
  - **`SpectraSuite/TriLM-99M` (ICML 2024):** Native ternary weights (`Apache-2.0`), but **base pretrained only** (no instruct/chat tuning); ternary parity with FP16 only emerges at 1B–3.9B.
  - **`BitNet b1.58`:** Official `microsoft` / `1bitLLM` weights start at 0.7B–2B (`BitNet-b1.58-2B-4T`).
  - **`RWKV-7-0.1B-G1` (arXiv:2503.14456, Apache-2.0):** Excellent linear-RNN 16k state tracking, **but actually `191M` params** (`V=65,536 × 768` tied/untied embeddings inflate weight count) → `~73–79 MiB` in `CQ3`, missing the `<60 MB` target while adding custom RNN kernel complexity.
  - **`Mamba-130M` (arXiv:2312.00752):** Base LM only, no instruct weights.
  - **`Hymba` (arXiv:2411.13676):** Paper studies 125M/350M/1.5B, but public Hugging Face weights focus on 1.5B (`CC-BY-4.0`).
  - **`H-Net` (Hwang et al., 2025):** Dynamic byte-chunking hierarchical architecture; no small Apache-2.0 instruct checkpoint.
  - **2025–2026 newest families (`Qwen3`, `SmolLM3`, `T5Gemma 2`, `Zamba2`):** Smallest dense models are `Qwen3-0.6B` (596M), `T5Gemma 2` `270M-270M` (540M+, Gemma ToU), `Zamba2-1.2B`, and `SmolLM3-3B`.

### 2.3 How Well Do 60M–135M Models Perform When Rebar Supplies the Facts?
Even with **zero world-knowledge demand** (facts supplied in prompt + `AllowedNumTrie` preventing digit hallucination), 2024–2026 arXiv studies on SLM simplification and low-bit quantization reveal **three hard limits**:
1. **The Simplicity–Faithfulness Bottleneck (CLEF SimpleText / arXiv 2024–2026):** At 77M–135M, aggressive rewriting/ELI5 degrades factual fidelity (dropping negations, conditional clauses, or causal links), while strict grounding pushes the model into **near-verbatim copying** (failing the user's "explain simply" ask).
2. **Multi-Constraint Instruction Drift:** `SmolLM2-135M-Instruct` (`IFEval ~29.9%`) and `LaMini-Flan-T5-77M` handle 1–2 short facts reliably, but drop late constraints on multi-bullet email drafts (hence Rebar's prior verdict that `135M` triggers frequent NLI retries/fallbacks).
3. **Sub-3-Bit Quantization Collapse (arXiv 2024–2026 sub-billion PTQ studies):** Sub-250M transformers lack parameter redundancy; **2-bit PTQ (`CQ2`) triggers catastrophic perplexity spikes and instruction collapse** without QAT. Even **`CQ3` (`3.125 bpw`)** requires Hadamard rotation (`CQ` cuts error by ~30% vs naive int3 in Rebar's own [`cq_rebar_recon.py`](file:///home/eclipse/Documents/GitHub/rebar/research/findings/2026-12/cactus-research/REPORT.md#L202-L225) test) and **must keep embeddings/head at `CQ4`**.

> **Top 1 Recommendation (< 60 MB Grounded Gen):** **`HuggingFaceTB/SmolLM2-135M-Instruct`** (`Apache-2.0`, `58.3 MiB` in `emb=CQ4, body=CQ3`) if you require a causal decoder-only runtime and accept high fallback rates on complex emails; **`MBZUAI/LaMini-Flan-T5-77M`** (`Apache-2.0`, `~33.7 MiB` in `emb=CQ4, body=CQ3`) *only* if you want an ultra-tiny (<35 MB) single-sentence paraphrase/simplification organ and are willing to run a T5 encoder-decoder. **Best path if `< 60 MB` is a hard product requirement:** Distill `Qwen3-0.6B` on Rebar's exact `[FACT]` → `ELI5/paraphrase/email` distribution into `SmolLM2-135M-Instruct` (or `LaMini-77M`) + QAT.

---

## 3. Deep Dive: Ultra-Cheap VLMs (< 100 MB Quantized)

### 3.1 Can Any `< 100 MB` VLM Answer `"what is in this image?"` (`"two cats in a train"`) + Spatial Awareness?
- **`microsoft/Florence-2-base` (`232M`, MIT, `~89.4 MiB` CQ3 / `~94.1 MiB` CQ4+CQ3):**
  - **Architecture:** `~88M` DaViT vision encoder + `~144M` BART-style 6L/6L seq2seq (`V=51,289` including 1,000 quantized location tokens).
  - **Why it wins `< 100 MB` for spatial description:** Trained on FLD-5B (5.4B annotations). Running `<MORE_DETAILED_CAPTION>` gives a paragraph description of `"two cats in a train"`, and `<OD>` / `<DENSE_REGION_CAPTION>` outputs explicit `<x1><y1><x2><y2>` bounding boxes for *each* cat and the train—providing genuine spatial localization and counting without needing a 0.5B–2B chat LLM.
  - **Caveats:** (1) Fixed task tokens only—cannot hold open-ended multi-turn VQA dialogue; (2) ONNX INT8 community builds are `~230 MB`, so hitting `<100 MB` requires porting DaViT+BART to Rebar's `CQ3` (and verifying that `CQ3` does not corrupt the 1,000 spatial bin logits—if `lm_head` + DaViT need `CQ4`, total rises to `~106 MiB`).
- **`HuggingFaceTB/SmolVLM-256M-Instruct` (`~256.5M`, Apache-2.0, `~101.5 MiB` CQ3 / `~108.3 MiB` CQ4+CQ3):**
  - **Architecture:** `~93M` `SigLIP-B` encoder (`512×512` patches compressed via pixel-shuffle to 64 visual tokens/patch) + `~163M` `SmolLM2-135M` (`tie_word_embeddings=False`).
  - **Capabilities & Failure Modes:** Supports true open-ended VQA (`DocVQA ~50–56%`, `ChartQA ~47%`, `MMStar ~35.9%`), **but** sits just *over* 100 MB in `CQ3/CQ4` (and `~180–225 MB` in standard `llama.cpp` `Q4_K_M + mmproj`). In `Q2_K`/`CQ2` (`~70 MiB`), the 135M text backbone suffers severe repetition loops and prompt failure. Moreover, 64-token spatial compression blurs fine localization and counting (`CountBench`/`POPE` rely heavily on priors).
- **`huggingface/nanoVLM` (`222M`, MIT, `~88.8 MiB` CQ3):** Pairs `85M SigLIP-B/16` + `135M SmolLM2`; fits under 100 MB in `CQ3`, but is an educational/minimal baseline with weaker instruction alignment than `SmolVLM-256M-Instruct`.
- **`microsoft/git-base` (`177M`, MIT, `~68.4 MiB` CQ3) & `Salesforce/blip-image-captioning-base` (`224M`, BSD-3-Clause, `~85.9 MiB` CQ3):** Generate global captions (`"two cats sitting on a train"` if salient), **but** have no spatial bounding boxes and unreliable counting; `blip-vqa-base` jumps to `~385M–400M` (`>145 MiB` in CQ3).
- **2025–2026 Sub-150M / Edge VLMs & Quantization Papers:**
  - `FastVLM-0.5B` (Apple, CVPR 2025, `arXiv:2412.13303`), `Moondream 0.5B` (Apache-2.0), and `TinyLLaVA` (`≥1.1B`) all exceed `190–400+ MiB` even in `CQ3`.
  - `TinyVLM` (arXiv 2026) targets `<1 MB` MCU open-vocabulary object detection via distillation, not natural-language scene description.
  - Ultra-low-bit VLM PTQ methods (`VLMQ` `arXiv:2508.03351`, `Bi-VLM` `arXiv:2509.18763`, `Quantized-TinyLLaVA` `arXiv:2511.23402`, `VLM-PTQ` CVPR 2026) show 2-bit compression requires saliency-aware outlier protection and visual token pruning, not naive PTQ.

### 3.2 Training-Free Spatial Grid `SigLIP 2` (`0 Extra MB` in Rebar!)
Rebar's [`organ/visual_organ.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/visual_organ.py) already supports locally cached `SigLIP` / `SigLIP 2` (`Apache-2.0`) encoders for global image-text similarity.
- **What `SigLIP 2` (Tschannen et al., Feb 2025) adds for free:** Unlike CLIP/SigLIP-1, `SigLIP 2` was trained with self-distillation, masked prediction, and a LocCa captioning loss, dramatically sharpening **local patch-level semantics and localization**.
- **Crucial catch:** Google **discarded the LocCa captioning decoder weights** from public `SigLIP 2` checkpoints—released weights are **encoder-only**.
- **What a training-free spatial grid on `SigLIP 2` CAN do (`0 extra MB`):**
  1. Tile the image into a global crop + overlapping `2×2` or `3×3` grid crops (or extract dense ViT patch tokens directly without extra forward passes, inspired by 2025 training-free dense CLIP/SigLIP methods like `LHT-CLIP`).
  2. Score a curated object/scene concept bank—plus nouns extracted from the user's question (`"cat"`, `"train"`, `"person"`, `"laptop"`)—against each spatial cell.
  3. Deterministically report coarse spatial layout and rough count: e.g., `[Scene: train interior (0.34); Objects by region: left-bottom=cat (0.31), right-bottom=cat (0.29)]`.
- **What it CANNOT do:** Generate open-ended English descriptions for novel, unlisted objects (e.g., `"a porcelain teapot balanced on a skateboard"`) if those concepts aren't in the candidate vocabulary or user prompt, or cleanly separate two overlapping cats inside the exact same grid cell.

> **Top 1 Recommendation (< 100 MB VLM):**
> 1. **Immediate `0-MB` step:** Implement **training-free `2×2`/`3×3` spatial grid probing on Rebar's existing `SigLIP 2`** in [`organ/visual_organ.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/visual_organ.py) for queried-object localization and coarse spatial context.
> 2. **Best `< 100 MB` VLM (`~89–94 MiB` in `CQ3`, MIT):** **`microsoft/Florence-2-base`** for structured scene description (`<MORE_DETAILED_CAPTION>`) + explicit bounding boxes (`<OD>`), paired with Rebar's deterministic grounding/rendering layer. Choose **`SmolVLM-256M-Instruct`** (`Apache-2.0`) *only* if open-ended VQA dialogue is mandatory and you can stretch the budget to **`~102–108 MiB` (`CQ3/CQ4`)** (never `CQ2`).
