# 2026 JEPA & Platonic-Alignment Reassessment for Rebar

**Date:** 2026-12-22  
**Target Baseline:** Rebar 4-head ModernBERT-base CQ3 (`64.77 MiB`, zero-PyTorch Rust CPU runtime, `96.2%` rerank, `86.8%` NLI, `98.2%` abstain precision-none, `100%` tool top-1) + CLIP ViT-B/32 image organ.  
**Prior Rebar Verdict:** JEPA text/memory marked **NO-GO** (`research/jepa/`).

---

## Executive Verdicts

| Axis | Question | Verdict | Bottom Line |
|---|---|---|---|
| **(A) 4-Head Text Core** | Replace or augment ModernBERT-base 150M CQ3 (span extraction, reranking, NLI, abstention) with LeJEPA / LLM-JEPA / PRH-JEPA? | **NO-GO** | Fundamental objective mismatch: Rebar's 4 heads require crisp, high-entropy token/negation fidelity, whereas JEPA abstracts away surface tokens and is *formally proved* (`arXiv:2612.26987`, Lean 4) to discard high-entropy task features even at global optima. Both Rebar's prior tests and the May 2026 22-method LLM-JEPA audit (`arXiv:2605.15394`) confirm hidden-state geometry changes do not reliably improve decoded/head accuracy. |
| **(B) Cross-Model Distillation** | Use "Plato's Key" + PRH + LeJEPA latent alignment to distill a 35B teacher into a 25M–50M Rebar student more sample-efficiently than logit KD? | **PILOT** | **Hybrid only** (Logit KD + 256-D PCA/Procrustes teacher-state alignment, projector discarded at Rust export). Zero-gradient Plato's Key swapping alone is **NO-GO** at 25M–50M scale, but aligning student states to a 35B teacher's low-rank Platonic subspace as an auxiliary loss alongside logit KD has zero runtime cost and plausible sample-efficiency gains on NLI (`86.8%` headroom). |
| **(C) Multimodal / Image Organ** | Upgrade from CLIP ViT-B/32 to DINOv2/v3 + LeJEPA / VL-JEPA / Platonic alignment for screenshots, PDFs, and documents? | **PILOT** (DINOv3-S/16 + DuoJEPA/Platonic vs SigLIP 2) / **NO-GO** (VL-JEPA & raw DINO) | CLIP ViT-B/32's 32×32 patches destroy document/UI text. **VL-JEPA (1.6B)** violates Rebar's footprint by >12×. **DINOv3-S/16 (~21M, ~10 MiB CQ3)** + a lightweight DuoJEPA / Procrustes translator into Rebar's frozen ModernBERT space is a high-upside **PILOT**, but *must* be benchmarked head-to-head against **SigLIP 2** and **OCR + ModernBERT** on OCR-heavy document queries. |

---

## 1. Why Rebar Previously Marked JEPA NO-GO (`research/jepa/`)

Before evaluating new 2025–2026 literature, we reviewed Rebar's December 2026 JEPA evaluation suite (`research/jepa/`):

1. **Direct audit of PRH-JEPA (`research/jepa/paper/REPORT.md` on `arXiv:2610.39302v1`):**
   - **Narrow theorem scope:** Theorem 1 (Platonic Representation Theorem) holds only for population optima over a finite world with injective renderings, identical cross-modal positive-pair distributions ($\pi_1 = \dots = \pi_M$), a spectral gap ($\mu_k > \mu_{k+1}$), and an identity predictor. Uniqueness under LeJEPA's **SIGReg** is explicitly *unproved* and left as an assumption (paper L124, L478).
   - **What the "42× sample efficiency" actually measures:** It compares a 109M BERT-B good-view JEPA (21.6M samples) vs. a 109M NTP BERT-B (900M samples) on **WIT-1024 mutual 10-NN alignment to frozen DINOv2 ViT-B**—not task accuracy, not routing, not NLI/QA. It is 14× fewer tokens (3 texts/sample), uses different lr/batch schedules with no earlier NTP checkpoint scored, and relies on image-captioner-distilled texts (without LLaVA recaptions, WIT alignment drops from `.107` to `.060`).
   - **Collapse fragility:** 3/36 default runs collapsed without gradient clipping; even *with* clipping, larger learning rates and BERT-L still collapsed or degenerated (effective rank 33/384).
2. **Controlled experiments on Rebar's 3M byte decoder (`jepa/REPORT.md`, `contrastive/REPORT.md`, `aux/REPORT.md`):**
   - On paraphrase-family-split tool routing (`same_operation` pairs), unsupervised JEPA + SIGReg scored **0.532** probe top-1 / **0.463** 1-NN—below a frozen-feature ridge probe (**0.600**) and far below hashed char n-gram baselines (**0.708** logistic / **0.738** 1-NN).
   - Supervised JEPA + SIGReg + clip (**0.613** probe / **0.620** CE) crushed effective rank from `50 → 7`, added **~5× step cost** for 256 SIGReg projections, and **lost to plain Supervised Contrastive (SupCon)** (**0.633** kNN / **0.630** ridge, effective rank `20`). Neither beat frozen hidden states on held-out pair retrieval (`0.07–0.09` vs `0.095` R@1).
   - Auxiliary JEPA head (`aux/REPORT.md`) yielded flat routing (`+2.0` pts NN, `-1.0` pt ridge) while both fine-tune arms drifted below the starting checkpoint.
3. **Pilot outcome (`pilot/REPORT_final.md`, `redteam/REPORT.md`):**
   - The only learned semantic router that passed Rebar's pilot gates (`88.2%` conditional top-1, `1/100` false-route) dropped JEPA completely in favor of a plain class-weighted linear softmax head on `concat(l2(h[-1]), l2(h.mean(0)))` with typo/negation augmentation.

---

## 2. 2025–2026 JEPA & Platonic-Alignment Literature Synthesis

| Paper / Source | Date | Core Contribution | Relevance & Limitations for Rebar |
|---|---|---|---|
| **The Platonic Representation Hypothesis** (`arXiv:2405.07987`, Huh et al.) | May 2024 | Empirical observation that large vision & language models converge toward a shared statistical model of reality. | Conceptual foundation; scale-driven, not a small-model recipe. |
| **DINOv2** (`arXiv:2304.07193`) & **DINOv3** (`arXiv:2508.10104`, Meta AI) | Apr 2023 / Aug 2025 | Self-supervised vision foundation models (ViT-S to ViT-7B + ConvNeXt). DINOv3 adds **Gram Anchoring** + 2D axial RoPE to prevent dense patch degradation at 1.7B-image scale. | **High relevance for (C):** ViT-S/16 (~21M) gives sharp layout/UI dense features, but has *no native text/OCR alignment* without `dino.txt` / translator heads. |
| **V-JEPA 2** (`arXiv:2506.09985`) & **V-JEPA 2.1** (`arXiv:2603.14482`, Meta FAIR) | Jun 2025 / Mar 2026 | Self-supervised video world models (1M+ hrs video) with dense predictive loss and action-conditioned planning (V-JEPA 2-AC). | **Low relevance:** Targeted at video dynamics and robotics control, not text grounding or static document retrieval. |
| **LLM-JEPA** (`arXiv:2509.14252`, Huang, LeCun, Balestriero) | Sep 2025 | Adds JEPA view-prediction objective to autoregressive LLMs (1B–8B) using paired semantic views (e.g., NL↔code, NL↔SQL); gains on GSM8K, Spider, NL-RX. | Requires explicit multi-view pairs and targets generative causal LMs, not bidirectional 4-head discriminative encoders (span/NLI/rerank). |
| **LeJEPA** (`arXiv:2511.08544`, Balestriero & LeCun) | Nov 2025 | Proves isotropic Gaussian is optimal for downstream transfer; introduces **SIGReg** ($O(N)$ 1D Epps–Pulley characteristic-function test), eliminating EMA/stop-grad/centering heuristics. ViT-H/14 reaches 79% ImageNet-1K linear eval. | Clean SSL recipe for vision, but Rebar's `jepa/REPORT.md` showed 5× CPU step overhead and no win over SupCon/CE on supervised text tasks. |
| **VL-JEPA** (`arXiv:2512.10942`, Chen, LeCun, Fung) | Dec 2025 | 1.6B vision-language JEPA predicting continuous text embeddings instead of tokens; selective decoding cuts decode ops 2.85×; beats CLIP/SigLIP2 on video-text retrieval. | **Too large for Rebar** (1.6B params ≈ 800 MiB at 4-bit vs 64.77 MiB text core) and built for video/VQA rather than OCR/document search. |
| **BERT-JEPA / BEPA** (`arXiv:2601.00366`, Gillin et al.) | Jan 2026 | Adds contrastive JEPA objective alongside MLM to un-collapse `[CLS]` embeddings for *cross-lingual* transfer. | Improves multilingual `[CLS]` clustering, not monolingual verbatim span extraction, NLI, or calibrated abstention. |
| **Semantic Tube Prediction** (`arXiv:2602.22617`) & **DLLM-JEPA** (`arXiv:2606.00091`) | Feb / May 2026 | Generalize text JEPA without explicit multi-view augmentations (geodesic tubes) and to masked diffusion LMs. | Pretraining data-efficiency research for generative LMs; untested on 50M–150M discriminative NLI/span/rerank heads. |
| **Rabtriever** (`arXiv:2604.23336`) | Apr 2026 | On-policy JEPA-style distillation from a generative LLM reranker into a dual-encoder retriever via a lightweight latent predictor; linear complexity, strong on rationale-heavy retrieval + BEIR. | **Relevant to (B):** Shows a lightweight JEPA predictor can distill heavy teacher reasoning into a fast encoder—useful blueprint for Pilot 1. |
| **Representation Without Reward: A JEPA Audit for LLM Fine-Tuning** (`arXiv:2605.15394`) | May 2026 | Rigorous audit of **22 JEPA / geometric auxiliaries** on `Llama-3.2-1B-Instruct` (LoRA + 5-seed full FT). **Structured null result:** auxiliaries reshape anisotropy/curvature/variance, but *zero* survive Holm–Bonferroni correction on task accuracy. | **Directly corroborates Rebar's `aux/REPORT.md`:** hidden-state geometry and task-head accuracy are weakly coupled in fine-tuning. |
| **Proving & Improving PRH with JEPAs** (`arXiv:2610.39302`, Balestriero & LeCun) | Oct 2026 | Spectral theorem proving "good-view" JEPAs converge up to $O(k)$ rotation; 109M BERT-B good-view JEPA beats 72B LMs on DINOv2 alignment (42× fewer samples, 14× fewer tokens). | Audited in `research/jepa/paper/REPORT.md`: cross-modal alignment ≠ discriminative task accuracy; relies on captioner-distilled views. |
| **DuoJEPA** (`arXiv:2611.15968`) | Nov 2026 | Keeps modality-specific LeJEPA spaces *unaligned* and trains a lightweight transformer translator between them via target-space contrastive loss. | **High relevance for (C):** Lets Rebar attach a DINOv3 vision encoder to its *frozen* ModernBERT text space without touching the 4-head core. |
| **Plato's Key** (`hazyresearch.stanford.edu/blog/2026-11-25-platos-key`, Cheng, Liu, Yau, Ré) | Nov 2026 | Closed-form **Orthogonal Procrustes rotation + global scale** (<5k facts) swaps factual hidden states across 12 frozen LLMs (1.5B–27B) at 41% median accuracy (vs 55% self-swap), chains at 99%, compresses to **256 PCs** at 74% retention, and rescues 18% "dark memories." | **High relevance for (B):** Proves cross-model representations share a ~256-D orthogonal core—suggests low-rank teacher-state alignment for distillation, though untested on 25M–50M bidirectional encoders. |
| **Why JEPA and LeJEPA Can Fail at Every Global Optimum** (`arXiv:2612.26987`, Tianhao Chen) | Dec 2026 | **Lean 4 formally verified impossibility theorem:** In processes with persistent background vs. task-relevant features, *every global optimum* of JEPA and two-view LeJEPA+SIGReg discards the task-relevant feature (1% accuracy vs 99% raw input) because predictive losses prefer slow, easy-to-predict attributes. | **Decisive theoretical nail for (A):** Explains mathematically why JEPA objectives are structurally misaligned with verbatim span extraction, negation-sensitive NLI, and abstention. |

---

## 3. Strict Evaluation Against Rebar's Three Questions

### (A) Replacing or Augmenting Rebar's 4-Head Text Core (`ModernBERT-base` 150M CQ3) — **NO-GO**

Rebar's current 4-head ModernBERT-base CQ3 (`64.77 MiB`, zero-PyTorch Rust) already achieves **`100%` tool top-1**, **`98.2%` abstain precision-none**, **`96.2%` rerank**, and **`86.8%` NLI**. Moving to or augmenting with LeJEPA / LLM-JEPA / PRH-JEPA fails on four concrete grounds:

1. **Fundamental objective mismatch (backed by formal proof):** Verbatim span extraction, cross-encoder reranking, NLI contradiction detection, and calibrated abstention all hinge on *high-entropy local tokens*—a single `"not"`, a date, an invoice number, or an exact entity mismatch. MLM-pretrained bidirectional encoders (ModernBERT) are explicitly trained to preserve token-level identity and bidirectional cross-attention. By contrast, JEPA objectives reward invariance across views and discard unpredictable surface details—which `arXiv:2612.26987` formally proves (in Lean 4) can eliminate 99%-accurate task features *at every global optimum* of JEPA and LeJEPA+SIGReg.
2. **No empirical evidence at 50M–150M on Rebar's 4 tasks:** Neither LLM-JEPA (`2509.14252`), PRH-JEPA (`2610.39302`), nor BERT-JEPA (`2601.00366`) demonstrates gains over MLM-pretrained ModernBERT on extractive QA spans, cross-encoder reranking, NLI grounding, or calibrated abstention.
3. **Fine-tuning coupling failure:** Both Rebar's own `research/jepa/` runs and the May 2026 22-method JEPA audit (`arXiv:2605.15394`) demonstrate that auxiliary JEPA/geometric losses reshape hidden-state spectra without surviving statistical significance on downstream task accuracy.
4. **Operational risk vs. zero proven upside:** Tool routing (`100%`), abstention (`98.2%`), and reranking (`96.2%`) are already near ceiling. Pushing NLI from `86.8%` upward is a *supervised grounding and hard-negative* problem, not an unsupervised view-invariance problem.

---

### (B) Cross-Model Distillation / Latent Alignment ("Plato's Key" + PRH + LeJEPA) — **PILOT**

Can Platonic alignment or JEPA predictor heads align a **25M–50M Rebar student** to a **35B teacher's** representations more sample-efficiently than standard logit KD?

- **Pure zero-gradient Plato's Key transfer:** **NO-GO.** Plato's Key (`2026-11-25`) demonstrated orthogonal Procrustes state-swapping between *frozen 1.5B–27B causal LLMs* on factual entity recall (41% transfer vs 55% self-swap). A 25M–50M bidirectional encoder has a radically smaller width (256–512 vs 5120+), different attention topology, and performs discriminative NLI/rerank/span tasks rather than parametric fact lookup.
- **Hybrid Logit KD + Low-Rank Platonic Latent Alignment (Rabtriever / Procrustes style):** **PILOT.**
  - Plato's Key's most actionable finding for Rebar is that **256 principal components retain 74% of cross-model factual geometry**, and Rabtriever (`arXiv:2604.23336`) shows that a lightweight JEPA-style predictor distilling a generative teacher's latent space into a fast encoder improves rationale-heavy retrieval.
  - Because a 25M–50M student trained only with scalar/3-class NLI logits receives low-bandwidth supervision (1–2 bits per example), adding an **auxiliary latent-alignment loss**—mapping the student's pooled representation through a training-only linear/2-layer predictor onto the **top-256 PCA subspace of the 35B teacher's pre-logit/middle-layer states** (optionally regularized with a small SIGReg term to prevent rank collapse)—provides dense semantic supervision at **zero Rust inference cost** (the projector is discarded before CQ3 export).
  - Because `arXiv:2605.15394` warns that hidden-state losses can fail to couple to task heads, this must be gated as a strict **PILOT** against pure logit KD on matched data budgets.

---

### (C) Multimodal / Image Organ (Screenshots, PDFs, Documents) — **PILOT (DINOv3-S/16 + Translator vs SigLIP 2)** / **NO-GO (VL-JEPA)**

Should Rebar upgrade from **CLIP ViT-B/32** to **DINOv2/v3 + LeJEPA / VL-JEPA / Platonic alignment**?

| Candidate Architecture | Approx. Size (CQ3 / 4-bit) | Visual / Layout Fidelity | Zero-Shot Text-to-Screenshot (OCR) | Verdict |
|---|---|---|---|---|
| **CLIP ViT-B/32** (current) | ~45–60 MiB (vision+text) | Poor (32×32 patches blur UI/PDF text) | Moderate (weak on dense/small text) | **Baseline to replace** |
| **VL-JEPA** (`2512.10942`) | ~800 MiB (1.6B params) | High (video/VQA) | Not specialized for OCR/PDFs | **NO-GO** (12× over budget) |
| **Raw DINOv2 / DINOv3** | ~10 MiB (ViT-S/16, 21M) | **Excellent** (Gram Anchoring + 2D axial RoPE) | **None natively** (SSL without text) | **NO-GO standalone** |
| **DINOv3-S/16 + DuoJEPA / Platonic Translator** (`2508.10104` + `2611.15968`) | **~15–20 MiB total** (vision + tiny translator to frozen ModernBERT) | **Excellent** (dense layout, UI, tables) | Moderate–Good (depends on alignment pairs; weaker on literal rare strings than OCR) | **PILOT** |
| **SigLIP 2 (ViT-B/16)** | ~45–60 MiB | Good (16×16 patches, dense localization) | **Strong** (best plug-and-play text→screenshot) | **Primary PILOT baseline** |

- **Why upgrade off CLIP ViT-B/32:** 32×32 patches are fundamentally too coarse for screenshots, PDFs, and UI captures.
- **Why DINOv3-S/16 + DuoJEPA/Platonic alignment is worth piloting:** DINOv3-S/16 (~21M params) is tiny (~10 MiB CQ3), preserves sharp spatial/layout features via Gram Anchoring + 2D RoPE, and—using **DuoJEPA (`arXiv:2611.15968`)** or a **`dinov3.txt` / Procrustes translator**—can project visual embeddings directly into **Rebar's existing frozen ModernBERT text space**. That eliminates the need to ship a second text tower.
- **Critical OCR caveat:** Because DINOv3 is pretrained without text, it excels at *visual/layout/UI similarity* ("find the dark-mode terminal screenshot with a bar chart"), whereas *literal string queries* ("find the PDF mentioning invoice #4821") still favor **SigLIP 2** or **lightweight OCR piped into Rebar's existing ModernBERT core**. The pilot must evaluate both query types.

---

## 4. Two Bounded Next Experiments

### Pilot 1 (Axis B): Platonic 256-D Teacher-State Alignment + Logit KD for a 35M–50M Student
- **Hypothesis:** Aligning a 35M–50M bidirectional student to the top-256 PCA subspace of a 35B teacher alongside logit KD improves NLI grounding and 25%-data sample efficiency over logit KD alone, with zero Rust serving overhead.
- **Design:**
  - Same 35M–50M student backbone (targeting `≤ 25 MiB` CQ3), same 35B teacher, same train/val splits, evaluated at **10% / 25% / 100%** data fractions across 3 seeds.
  - **3 Arms:** (1) Supervised CE + hard negatives; (2) Standard Logit KD (KL + CE on all 4 heads); (3) Logit KD + **Platonic Latent Alignment** (training-only 2-layer projector + cosine/MSE loss to teacher's 256-D PCA hidden state + optional $\lambda \cdot \text{SIGReg}$).
- **Success Gate (Adopt only if ALL pass):**
  1. Arm (3) beats Arm (2) by **≥ +1.5 pts on NLI** at 100% data *or* matches Arm (2)'s 100%-data NLI/rerank score using **≤ 50% of training data** (statistically significant across 3 seeds).
  2. Zero regression vs. Arm (2) on rerank, abstain precision-none, and tool top-1 (within `±0.3 pts`).
  3. Projector discarded at export: **0 extra bytes** and **0 µs** latency in Rust CQ3.

### Pilot 2 (Axis C): Screenshot & PDF Image Organ — DINOv3-S/16 + DuoJEPA Translator vs. SigLIP 2 vs. CLIP ViT-B/32
- **Hypothesis:** Replacing CLIP ViT-B/32 with DINOv3-S/16 aligned to Rebar's frozen ModernBERT text space (via a lightweight DuoJEPA/Procrustes translator) or SigLIP 2 ViT-B/16 substantially improves screenshot/PDF retrieval within Rebar's CPU/RAM budget.
- **Design:**
  - Curate a frozen **300-item document/screenshot eval set** (UI screenshots, PDF pages, tables, diagrams) split evenly into **Visual/Layout queries** (150) and **OCR/Literal-Text queries** (150).
  - **4 Arms:** (1) CLIP ViT-B/32 (current baseline); (2) SigLIP 2 ViT-B/16; (3) **DINOv3-S/16 (~21M) + lightweight DuoJEPA/Procrustes translator** into frozen ModernBERT space; (4) Arm (3) fused with lightweight OCR → ModernBERT text index.
- **Success Gate (Adopt winning arm only if ALL pass):**
  1. **≥ +10 pts R@5** over CLIP ViT-B/32 on both Visual/Layout and OCR/Literal-Text splits.
  2. Total image-organ artifact **≤ 40 MiB CQ3** and CPU inference **≤ 50 ms/image** in zero-PyTorch Rust.

---

## 5. References & Local Artifacts

- **Local Rebar JEPA Audits:** `research/jepa/paper/REPORT.md`, `research/jepa/jepa/REPORT.md`, `research/jepa/contrastive/REPORT.md`, `research/jepa/aux/REPORT.md`, `research/jepa/redteam/REPORT.md`, `research/jepa/pilot/REPORT_final.md`
- Huh et al. (2024), *The Platonic Representation Hypothesis*, https://arxiv.org/abs/2405.07987
- Oquab et al. (2023), *DINOv2: Learning Robust Visual Features without Supervision*, https://arxiv.org/abs/2304.07193
- Siméoni et al. / Meta AI (2025), *DINOv3*, https://arxiv.org/abs/2508.10104
- Assran et al. / Meta FAIR (2025), *V-JEPA 2*, https://arxiv.org/abs/2506.09985 (and *V-JEPA 2.1*, https://arxiv.org/abs/2603.14482)
- Huang, LeCun, Balestriero (2025), *LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures*, https://arxiv.org/abs/2509.14252
- Balestriero & LeCun (2025), *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, https://arxiv.org/abs/2511.08544
- Chen, LeCun, Fung (2025), *VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language*, https://arxiv.org/abs/2512.10942
- Gillin et al. (2026), *BERT-JEPA: Reorganizing CLS Embeddings for Language-Invariant Semantics*, https://arxiv.org/abs/2601.00366
- *Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA* (2026), https://arxiv.org/abs/2602.22617
- *Efficient Rationale-based Retrieval: On-policy Distillation from Generative Rerankers based on JEPA (Rabtriever)* (2026), https://arxiv.org/abs/2604.23336
- *Representation Without Reward: A JEPA Audit for LLM Fine-Tuning* (2026), https://arxiv.org/abs/2605.15394
- *DLLM-JEPA: Joint Embedding Predictive Architectures for Masked Diffusion Language Models* (2026), https://arxiv.org/abs/2606.00091
- Balestriero & LeCun (2026), *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, https://arxiv.org/abs/2610.39302
- *DuoJEPA: Cross-Modal Translation Between Unaligned Self-Supervised Embedding Spaces* (2026), https://arxiv.org/abs/2611.15968
- Cheng, Liu, Yau, Ré / Hazy Research (2026), *Plato's Key*, https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Chen (2026), *Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning* (Lean 4 verified), https://arxiv.org/abs/2612.26987
