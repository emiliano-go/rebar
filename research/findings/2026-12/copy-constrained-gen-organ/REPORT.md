# Copy-Constrained Minimal Generative Organ for Rebar

**Date:** 2026-12-22  
**Target Repo:** `/home/eclipse/Documents/GitHub/rebar`  
**Status:** Architecture & Feasibility Design (no production code modified)

---

## 0. Executive Verdict

1. **Do not replace Rebar's copy-first pipeline—wrap a narrow generative organ behind it.** Pure factual QA, tool execution, code/error explanation (`organ/explain.py`), and multi-span symbolic aggregation (`organ/non_generative_pipeline.py`) remain 100% deterministic and zero-hallucination.
2. **Recommended Model (Dual-Profile, Apache-2.0):**
   - **Primary Quality / Hybrid GPU-CPU (`Qwen/Qwen3-0.6B`, Apache-2.0):** 596.0M params (440.4M non-embedding), **`240.6 MiB`** in `emb=CQ4, body=CQ3` (zero padding waste on 128-element CQ groups), strongest instruction-following (`IFEval ~60–62%`, `MMLU ~42.8`). Must force non-thinking mode (`enable_thinking=False` + `<think>` token masked to `-inf`).
   - **CPU-First Compact Profile (`HuggingFaceTB/SmolLM2-360M-Instruct`, Apache-2.0):** 361.8M params (314.6M non-embedding), **`147.8 MiB`** in `emb=CQ4, body=CQ3`, 49K vocab (`3.1×` smaller `lm_head` bandwidth tax than Qwen3-0.6B) and `40 KiB/tok` KV cache (`2.8×` smaller than Qwen3-0.6B's `112 KiB/tok`), strong instruction adherence (`IFEval ~41.0` avg).
3. **Architecture:** Dual-mode router (`creative` vs `grounded_gen`) feeding a 3-stage `grounded_gen` pipeline: **(1) Fact-Anchor & Secret Extraction** → **(2) Copy-Biased + Trie-Masked Decoding** (impossible to emit unattested digits/dates/currencies/IDs) → **(3) Sentence-Level `ModernBERT CQ3` NLI + Upgraded Deterministic Override Gate** with 1 retry and **atomic fallback** to Rebar's deterministic copy-first answer.
4. **Next Step:** **YES — build a 1-week Python prototype first** (`transformers` / CUDA or `llama.cpp` + existing `CqCoreBackend`) to measure pass/fallback rates and ELI5 NLI calibration *before* investing in a pure-Rust `CqCausalDecoder` port in `decoder-rs`.

---

## 1. Existing Grounding & Verification Primitives in Rebar

Inspection of `/home/eclipse/Documents/GitHub/rebar` reveals strong building blocks—plus three specific gaps that a generative organ must close:

### 1.1 Inventory of Verified Primitives

| Component | File & Key Symbols | Current Role | Reuse in Generative Organ |
|---|---|---|---|
| **4-Stage Non-Generative Pipeline** | [`organ/non_generative_pipeline.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/non_generative_pipeline.py) (`bm25_prefilter_spans`, `CopyGroundingVerifier`, `verify_nli_deterministic_override`, `aggregate_over_spans`, `synthesize_count_or_list`, `NonGenerativePipeline`) | Retrieve → Rerank → Verbatim Span Extract → Copy/NLI Verify; symbolic `max`/`min`/`sum`/`avg`/`diff`; MMR bullet synthesis. | Supplies verified `EvidenceSpan`s, symbolic math results, negation/date/number guards, and the **atomic deterministic fallback**. |
| **Rust CQ 4-Head Backend** | [`organ/cq_core_backend.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/cq_core_backend.py) (`CqCoreBackend`, `verify_nli`, `verify_nli_grounded`, `rerank`, `extract_candidates`) | Zero-PyTorch `ctypes` wrapper over `librebar_decoder.so` loading `modernbert_4head_cq3.rbcq` (`64.77 MiB`, 150.2M params, `nli_acc=0.868`, `rerank_acc=0.962`). | Acts as the **sentence-level NLI verifier** (`verify_nli_grounded`) and evidence reranker. |
| **Chat Semantic Fallback** | [`organ/cq_chat_fallback.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/cq_chat_fallback.py) (`try_cq_semantic_fallback`, `gather_candidate_spans`, `unresolved_anaphor_question`) | Gathers up to 8 spans from SQLite (`rebar.db`) + `organ-rs` when Tier-0 abstains; guards unresolved pronouns. | Reuse `gather_candidate_spans` + `unresolved_anaphor_question` as evidence feeder for `grounded_gen`. |
| **Fused Answer & Plan Policy** | [`organ/fused_answer.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/fused_answer.py) (`fields_for`, `expected_type`, `type_mismatch`, `unit_mismatch`, `zero_unsupported`), [`organ/answer_plan.py`](file:///home/eclipse/Documents/GitHub/rebar/organ/answer_plan.py) (`compose`, `_grounded`) | Owner-isolated, secret-filtered `FusedContext` fields; deterministic interval recomputation; unit/type/zero guards. | Scrubs secrets/cross-tenant records before prompting; enforces type/unit/zero invariants on generated output. |
| **Generative Handoff Detection** | [`core_py/answer_render.py`](file:///home/eclipse/Documents/GitHub/rebar/core_py/answer_render.py) (`_GENERATIVE_ASK`, `wants_generative`, `needs_handoff`, `handoff_chip`) | Detects generative intents (`explain`, `eli5`, `rewrite`, `summarize`, `draft`, `write`, `poem`, `story`) and surfaces a 1-click UI chip. | Reuse/refine `_GENERATIVE_ASK` into the strict `creative` vs `grounded_gen` router. |
| **Rust Cactus CQ & Copy Primitives** | [`decoder-rs/src/cq.rs`](file:///home/eclipse/Documents/GitHub/rebar/decoder-rs/src/cq.rs) (`CqMatrix`, `CqBits`, `fwht_128`, `matvec_prerotated`), [`decoder-rs/src/cq_encoder.rs`](file:///home/eclipse/Documents/GitHub/rebar/decoder-rs/src/cq_encoder.rs), [`decoder-rs/src/copy.rs`](file:///home/eclipse/Documents/GitHub/rebar/decoder-rs/src/copy.rs) | Lloyd-Max + Walsh-Hadamard (`group=128`) 2/3/4-bit matvec; `RBCQ1` encoder runner; streaming n-gram copy index. | `CqMatrix` & `fwht_128` generalize directly to a causal LM decoder (`CqCausalDecoder`). |

### 1.2 Critical Gaps Found in Current Primitives

1. **`verify_nli_deterministic_override()` skips unattested-invention checks when evidence lacks dates/currencies (`non_generative_pipeline.py:L539-559`):**
   - `if not claim_negated:` bypasses date/numeric checks on negated claims, and `if cl_years and ev_years and not cl_years.issubset(ev_years)` does **not** fire if `ev_years` is empty (e.g., evidence mentions no year, and an LLM invents `"in 2024"`). Same for `cl_cur and ev_cur`.
   - **Fix for Generative Gate:** Enforce an unconditional **Anchor Subset Invariant**: every year, date, currency, percent, ID code, and number in any generated sentence (affirmative *or* negated) must exist in the extracted `AnchorSet` (or canonical equivalents), even when the evidence contains zero dates/currencies.
2. **Current `decoder-rs/src/cq.rs` + `cq_encoder.rs` is scalar CPU + encoder-only:**
   - Measured on this machine (**Ryzen 7 5800X, 16 threads**): `modernbert_4head_cq3.rbcq` loads in `181.9 ms`, and a single ~45-token `verify_nli_grounded()` call takes **`338.3 ms` median** (`321.8 ms` min). Running 4–5 sentence NLI checks sequentially in Python/CPU adds `~1.35–1.70 s` because `dot_packed_group()` is scalar (no AVX2/FMA) and `cq_encoder.rs` spawns `std::thread::scope` 3× per layer (66 spawns per forward pass).
   - Meanwhile, `decoder-rs/src/model.rs` is a custom byte-level (`VOCAB=260`) architecture; it does not yet load BPE causal LMs (`RMSNorm` + `GQA` + `SwiGLU` + KV-cache).

---

## 2. Permissive Open-Source Model Comparison (135M–600M, Apache-2.0 / MIT)

All disk sizes below are computed using `decoder-rs/src/cq.rs` exact `CqMatrix` layout (`CQ_GROUP_SIZE = 128`, 2B FP16 norm + 32/48/64B packed indices per group = `2.125` / `3.125` / `4.125` effective bpw, accounting for `ceil(cols/128)` padding).

| Model | License | Params (Total / Non-Emb) | Arch (L / d / Q:KV / hd / Vocab) | `emb=CQ4, body=CQ3` | `emb=CQ3, body=CQ3` | KV Cache FP16 (@2048 tok) | `lm_head` CQ4 Bandwidth / tok | Quality (MMLU / IFEval) | Fit Verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **`Qwen/Qwen3-0.6B`** | **Apache-2.0** | 596.0M / 440.4M | 28L, d=1024, 16:8, hd=128, V=151,936 (QK-Norm, 32K ctx) | **240.6 MiB** *(0% pad)* | 222.0 MiB | 224.0 MiB (`112 KiB/tok`) | 80.2 MiB | MMLU **~42.8** / IFEval **~60–62%** | **Best Quality / GPU-Hybrid Default** (must disable `<think>`) |
| **`HuggingFaceTB/SmolLM2-360M-Instruct`** | **Apache-2.0** | 361.8M / 314.6M | 32L, d=960, 15:5, hd=64, V=49,152 (8K ctx) | **147.8 MiB** *(+6.7% pad)* | 141.8 MiB | 80.0 MiB (`40 KiB/tok`) | **25.9 MiB** | MMLU ~32.8–35.8 / IFEval **~41.0** avg (`~28.3` strict) | **Best Pure-CPU Throughput / Compact Default** |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | **Apache-2.0** | 494.0M / 357.8M | 24L, d=896, 14:2, hd=64, V=151,936 (32K ctx) | **200.2 MiB** | 184.0 MiB | **24.0 MiB** (`12 KiB/tok`) | 70.2 MiB | MMLU ~34.4–46.8 / IFEval ~20–28% | KV-lean runner-up; weaker strict constraint adherence |
| **`HuggingFaceTB/SmolLM2-135M-Instruct`** | **Apache-2.0** | 134.5M / 106.2M | 30L, d=576, 9:3, hd=64, V=49,152 (8K ctx) | **58.3 MiB** | 54.6 MiB | 45.0 MiB (`22.5 KiB/tok`) | 15.0 MiB | MMLU ~29.3 / IFEval ~29.9 | Too weak on multi-fact constraints; high NLI retry/fallback |
| **`ibm-granite/granite-4.0-350m`** *(dense / `-h-`)* | **Apache-2.0** | 352.5M / 249.6M | Dense: 28L, d=1024, 16:4, hd=64, V=100,544 | **143.6 MiB** | 131.3 MiB | 56.0 MiB (`28 KiB/tok`) | 53.0 MiB | Dense MMLU ~33.1; `-h-` IFEval **55.4** avg | `-h-` uses Mamba-2 SSM (extra kernel burden); dense lags Qwen3 |

*Excluded candidates:* `google/gemma-3-270m-it` uses the non-Apache **Gemma Terms of Use**; `LiquidAI/LFM2-350M` uses the revenue-capped **LFM Open License v1.0**.

### Why `Qwen3-0.6B` + `SmolLM2-360M-Instruct` Complementary Pair Wins
- **`Qwen3-0.6B`** dominates instruction compliance (`IFEval ~60–62%`) and multi-fact synthesis, and all its weight matrices (`1024`, `2048`, `3072`) divide cleanly by `CQ_GROUP_SIZE=128`. Its two drawbacks—a `151,936`-row `lm_head` (`80.2 MiB` read per token) and `112 KiB/tok` KV cache—are negligible on RTX 3070 (`448 GB/s`) or at short contexts (`<=512` tokens).
- **`SmolLM2-360M-Instruct`** cuts per-token CPU weight reads from `240.6 MiB` to **`147.8 MiB`** (and `lm_head` by `3.1×`), making pure-CPU decoding ~`1.8–2.2×` faster while retaining strong DPO formatting alignment (`IFEval ~41.0` avg).

---

## 3. Copy-Constrained Factual Generation Architecture

```
User Query
   │
   ├─► [Tier-0 Deterministic Path] (tools, rebar.db, explain, copy QA, symbolic agg)
   │       └─ answered? ──► Return verbatim [Copy-Grounded]
   │
   ├─► [Router: Intent + Evidence Check]
   │       ├─ Explicit creative ask AND no private-record grounding requested
   │       │      └─► CREATIVE MODE (standard sampling, no factual claim)
   │       │            └─► Badge: "Generated (Creative · Unverified)"
   │       │
   │       └─ Rewrite / ELI5 / Email Draft / Synthesis
   │              └─► Check retrieved EvidenceSpans + FusedContext
   │                    ├─ 0 spans ──► ABSTAIN (never invoke LLM!)
   │                    └─ >=1 spans ─► GROUNDED_GEN MODE (3-Stage Pipeline)
   │
   ▼
[Stage 1: Fact-Anchor & Secret Scrubbing]
   - Filter secrets/cross-tenant rows via fused_context (is_secret, owner_visible)
   - Run aggregate_over_spans / answer_plan if numeric/duration synthesis needed
   - Build AnchorSet (numbers+scales, dates, currencies, %, IDs, proper nouns, polarity)
   - Compile character-level AllowedNumTrie + BPE EvidenceTokenSet + n-gram copy index
   │
   ▼
[Stage 2: Copy-Biased & Trie-Constrained Decoding]
   - Prompt: strict [FACT k (POSITIVE|NEGATIVE)] blocks + task template
   - Force non-thinking mode (Qwen3: prefill <think>\n\n</think>\n, mask <think>=-inf)
   - Logit Bias: +β_vocab on evidence content tokens; +β_cont on 2..4-gram evidence continuations
   - Hard Mask: Any token emitting digits/numeric separators must advance AllowedNumTrie (-inf else)
   │
   ▼
[Stage 3: Sentence-Level ModernBERT CQ3 NLI + Deterministic Gate]
   - Split output into sentences s_1..s_m
   - Per sentence s_i:
   │   1. Anchor Audit: all numbers, word-numbers (0..20), dates, currencies, IDs ⊆ AnchorSet
   │   2. ModernBERT CQ3 NLI (verify_nli_grounded) + upgraded unconditional override
   │      Accept iff p_ent >= 0.45 (calibrated) AND p_con < 0.35 AND no override flag
   │
   ├─ Any factual sentence rejected? ──► Retry ONCE (temp=0.2, stronger +β_copy, drop bad sentence)
   │      └─ Still fails / <50% factual coverage / timeout?
   │             └─► ATOMIC FALLBACK: discard all generated prose; return deterministic
   │                 NonGenerativePipeline / summarize card [Badge: "Copy-Grounded (Fallback)"]
   │
   └─ All sentences verified ──► Return prose + clickable [span_id] citations
                                 [Badge: "Grounded Synthesis"]
```

### 3.1 Dual-Mode Routing Rules (Fail-Closed)
1. **`creative` mode** triggers **only** when `_CREATIVE_ASK_RE` matches (`write a story`, `poem`, `haiku`, `lyrics`, `fiction`, `roleplay`, `brainstorm`, `tell me a joke`, `imagine a`) **and** the query does **not** reference workspace/user records (`my`, `our`, `invoice`, `file`, `note`, `meeting`, `report`, `summarize`, `explain`, `email from`).
   - Sampling: `temperature=0.7, top_p=0.85, top_k=20, max_new_tokens=256`.
   - Badged **`Generated (Creative · Unverified)`** in UI/API metadata (`verdict.mode = "creative"`).
2. **`grounded_gen` mode** triggers for:
   - `eli5` / `explain like I'm five` / `in simple terms` / `plain english`
   - `rewrite` / `rephrase` / `paraphrase` / `make shorter/friendlier`
   - `draft an email/message/reply` (from retrieved facts)
   - `synthesize` / `explain why` / `compare` (via 1-click generative handoff chip or explicit prose synthesis request).
   - **Hard Precondition:** Requires `>= 1` retrieved `EvidenceSpan` (from `gather_candidate_spans`, `organ-rs`, or `web_fetch`) or verified `PipelineResult`. Zero evidence = immediate abstention.

### 3.2 Stage 1 — Fact-Anchor Extraction (`AnchorSet`)
Before decoding starts (<2 ms):
- **Secret & Owner Gate:** Pass spans through `fused_answer.fields_for()` / `fused_context.is_secret()` and `owner_visible()`.
- **Symbolic Pre-Computation:** If the query asks for totals/differences/durations (`aggregate_over_spans`, `answer_plan.compose`), run the deterministic computation *first* and inject the exact computed value (e.g., `$1,420.00`) as a verified anchor `[COMPUTED FACT: total = $1,420.00]`.
- **Canonical Numeric Expansion:** Using `_NUM_RE`, `_CURRENCY_RE`, `_PERCENT_RE`, `_SCALED_CURRENCY_RE`, `_SCALED_PLAIN_NUM_RE` from `non_generative_pipeline.py`, build `AllowedNumTrie` containing both verbatim strings (`"$1.5M"`, `"8791"`, `"2025-03-14"`) and canonical equivalents (`"1,500,000"`, `"1.5 million"`, `"March 14, 2025"`, `"2025"`, `"14"`, plus word-numbers `"zero"`..`"twenty"` when evidence contains small integers for ELI5).
- **Polarity Tagging:** Tag each retrieved span `POSITIVE` or `NEGATIVE` via `_NEG_STATE_RE` / `_EXPLICIT_NEG_RE` so the small LM sees explicit polarity markers instead of misreading `"cancelled and NOT paid"`.

### 3.3 Stage 2 — Copy-Biased & Trie-Constrained Decoding
Pure hard vocabulary masking breaks ELI5/email fluency; pure prompting lets 0.36B–0.6B models drift on numbers/dates. Combine both:
1. **Static Evidence Content Bias (`+β_vocab ≈ +1.5`):** Pre-tokenize evidence spans (excluding stopwords/punctuation) and add `+1.5` to their logits so the model prefers attested terminology (`"exponential backoff"`, `"port 8791"`) over synonyms.
2. **Dynamic N-gram Copy Boost (`+β_cont ≈ +3.0`):** Mirror `decoder-rs/src/copy.rs` in BPE token space: maintain a tiny hash map from 2-token and 3-token evidence prefixes to their next token(s) in the evidence. When the decode tail matches an evidence 2/3-gram, boost its exact continuation(s) by `+3.0` to lock in proper nouns, entity names, and technical clauses.
3. **Hard Numeric / Date / ID Whitelist (`AllowedNumTrie`):**
   - At model load time, precompute `DIGIT_TOKEN_IDS` (all vocab IDs containing `[0-9]`, typically ~300–600 tokens).
   - During decoding, track `num_buf` (active partial digit/currency/ID buffer).
   - Before sampling, check only `DIGIT_TOKEN_IDS` (when `num_buf == ""`) or continuation tokens (`[0-9.,%/-]` + whitespace terminators when `num_buf != ""`) against `AllowedNumTrie`. Mask any token that cannot extend `num_buf` into a valid prefix (or terminate a valid complete anchor) to `-inf`.
   - **Invariant:** The LM **cannot** emit an unattested digit, year, currency amount, percentage, or ticket/port number—zero numeric fabrication at generation time.

### 3.4 Stage 3 — Sentence-Level Verification Gate & Atomic Fallback
- **Upgraded Anchor + Polarity Audit:** On every generated sentence $s_i$:
  - Check all numbers, word-numbers (`one`..`twenty`), dates, years, currencies, and IDs against `AnchorSet` **unconditionally** (closing the `ev_years`/`claim_negated` gap in `verify_nli_deterministic_override`).
  - Run `CqCoreBackend.verify_nli_grounded(best_premise, s_i)` against the top-2 BM25-overlapping evidence spans (and against any negated span to catch polarity flips).
- **ELI5 / Email Framing Policy (Key Calibration Tradeoff):**
  - *Email greetings/closings* (`"Hi,"`, `"Best regards,"`) and *pure ELI5 connective framing* without entities/numbers/causal assertions can score `insufficient` (`p_ins` high, `p_con` low) under strict NLI.
  - **Rule:** Contradictions (`p_con >= 0.35` or deterministic override) are **always rejected**. A sentence with `insufficient` (`p_ent < nli_entail_min`) that contains *any* entity, proper noun, number, date, or state predicate is rejected/retried. Only zero-claim conversational scaffolding (`email_draft` salutations) may pass with `p_con < 0.15`; in `eli5` mode, test whether strict NLI on all sentences vs zero-entity connective allowance produces better faithfulness during the 1-week prototype.
- **Retry & Atomic Fallback:**
  - If any sentence fails, retry **once** (`temperature=0.2`, `β_vocab=2.2`, `β_cont=3.5`) with an explicit corrective hint or drop an optional non-core failing sentence if remaining sentences retain `>=50%` of key anchors.
  - If verification still fails, **atomically discard all generated text** and return the deterministic `NonGenerativePipeline` / `organ.summarize` card badged `Copy-Grounded (Fallback)`.

---

## 4. Runtime Footprint & Latency Budget (Ryzen 7 5800X + RTX 3070 8 GB)

### 4.1 Measured Baseline on Target Host
- **Host:** AMD Ryzen 7 5800X (8C/16T, AVX2+FMA, DDR4 ~40 GB/s practical), NVIDIA RTX 3070 (8,192 MiB VRAM, 448 GB/s).
- **Measured `ModernBert4Head` CQ3 (`modernbert_4head_cq3.rbcq`, `64.77 MiB`):**
  - Cold load: **`181.9 ms`**
  - Single-pair `verify_nli_grounded()` (~45 tok): **`338.3 ms` median** (`321.8 ms` min) on 16 CPU threads (`cq_encoder.rs` scalar loop + 66 thread-pool spawns/pass).

### 4.2 Projected End-to-End Budget (300-tok Evidence Prompt + 80-tok Output, 4 Sentences)

| Deployment Profile | Model + NLI Verifier | Disk Footprint | Peak RAM / VRAM | Prefill + 80-tok Decode | 4-Sentence NLI Gate | Total E2E Latency |
|---|---|---:|---:|---:|---:|---:|
| **A1. Prototype (RTX 3070 GPU, FP16 / 4-bit)** | `Qwen3-0.6B` (4-bit/FP16) + `ModernBert4Head` (FP16 GPU batched) | ~400 MB (4-bit) / ~1.5 GB (FP16) | `~0.7–1.7 GiB` VRAM | `~270–475 ms` (`~180–300 tok/s`) | `~15–25 ms` (batched) | **`~300–520 ms`** |
| **A2. Hybrid (RTX 3070 Gen + CPU CQ3 NLI)** | `Qwen3-0.6B` (GPU) + `CqCoreBackend` (CPU) | `240.6 + 64.8 MiB` | `~0.4 GiB` VRAM + `~180 MiB` RAM | `~270–475 ms` | `~1.35 s` (current) / `~250 ms` (AVX2) | **`~1.65 s`** *(now)* / **`~0.55–0.75 s`** *(AVX2)* |
| **B1. Pure-CPU Rust (`SmolLM2-360M` CQ3/4 + CQ3 NLI)** | `SmolLM2-360M` (`emb=CQ4, body=CQ3`) + `ModernBert4Head` CQ3 | **`212.6 MiB`** | **`~280–350 MiB` RAM** | `~1.0–1.75 s` *(AVX2 `~55–100 tok/s`)* | `~1.35 s` (current) / `~250 ms` (AVX2) | **`~2.4–3.1 s`** *(now)* / **`~1.3–2.0 s`** *(AVX2)* |
| **B2. Pure-CPU Rust (`Qwen3-0.6B` CQ3/4 + CQ3 NLI)** | `Qwen3-0.6B` (`emb=CQ4, body=CQ3`) + `ModernBert4Head` CQ3 | **`305.4 MiB`** | **`~420–520 MiB` RAM** | `~1.8–2.85 s` *(AVX2 `~35–55 tok/s`)* | `~1.35 s` (current) / `~250 ms` (AVX2) | **`~3.2–4.2 s`** *(now)* / **`~2.1–3.1 s`** *(AVX2)* |

*Note on Pure-CPU `decoder-rs` assumptions:* `cq.rs` currently lacks AVX2/FMA LUT SIMD and `cq_encoder.rs` uses per-layer `std::thread::scope`. Adding AVX2 SIMD (`vpshufb` / `_mm256_fmadd_ps`) + a persistent thread pool + batched `gemm` prefill is required to reach the `~35–100 tok/s` CPU decode and `~50–90 ms/pair` NLI numbers above.

---

## 5. Recommendation: Build a Minimal Prototype Next?

**YES — build a tightly scoped 1-week Python prototype (`organ/grounded_gen.py`) before touching `decoder-rs`.**

### Concrete 4-Step Validation Plan (Pre-Rust Port)
1. **Scaffold `organ/grounded_gen.py` (Python + `.venv-cuda`):**
   - Implement `route_generation_mode()` (`creative` vs `grounded_gen`), `extract_fact_anchors()`, `CopyConstrainedLogitsProcessor` (`AllowedNumTrie` + `β_vocab`/`β_cont`), and `verify_generated_sentences()` using existing `CqCoreBackend` (`modernbert_4head_cq3.rbcq`) + upgraded anchor override.
   - Test both **`Qwen/Qwen3-0.6B`** (`enable_thinking=False`) and **`HuggingFaceTB/SmolLM2-360M-Instruct`**.
2. **Eval Set (40–60 Rebar-style cases, 4 buckets):**
   - 15 ELI5 / plain-English over technical docs & code cards
   - 15 email/message drafts from retrieved SQLite/ledger records (including negated/cancelled items & dollar/date traps)
   - 15 cross-span syntheses & paraphrases (including unanswerable / conflicting evidence traps)
   - 10 explicit `creative` prompts (verifying badge isolation & zero record leakage)
3. **Kill Criteria before investing in Rust `CqCausalDecoder`:**
   - **Zero-Hallucination Invariant (Hard):** `0%` ungrounded numbers, dates, currencies, IDs, or polarity flips pass the gate (`0 / 45` factual cases).
   - **First-Pass + 1-Retry Acceptance:** `>= 75%` of answerable `grounded_gen` prompts pass without falling back to the deterministic card.
   - **Tail Latency:** `<= 1.0 s` on RTX 3070 (or `<= 2.5 s` CPU-only once AVX2 CQ3 is added).
4. **If Prototype Passes → Rust Port (`decoder-rs`):**
   - Add AVX2/FMA SIMD kernels to `decoder-rs/src/cq.rs` (speeds up *both* existing `ModernBert4Head` NLI and causal decode).
   - Add `RBCQ2` exporter (`training/export_causal_cq.py`) and `CqCausalDecoder` (`Llama`/`Qwen3` GQA + RoPE + SwiGLU + KV-cache + `AllowedNumTrie` logit mask C ABI) in `decoder-rs`.
