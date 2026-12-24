# Heads

Heads are the learned parts of the body. They attach to organs and change what an organ can see or propose. They do not replace the organ's gates: a head changes the probability of an answer; the organ decides whether the answer is adopted.

A head is measured as part of the full body. A single-head run is an ablation, not a product measurement.

## The active core

### 4-head discriminative core

**Attaches to:** Archive and Retrieval, Document and Consumer QA, Claim Verification.

**Attacks:** four judgments that every grounded answer needs:

| Sub-head | Question it answers | Failure it attacks |
|---|---|---|
| Relevance | Which passages are about this request? | Retrieval noise, lost evidence |
| Span | Which span is the answer? | Wrong span, fragments, wrong type |
| Verification | Does the evidence support or contradict the claim? | Unsupported claims, over-refusal |
| Abstention | Should this turn answer or abstain? | Confident wrong answers, needless abstention |

**How:** a frozen `ModernBERT-base` encoder with four task heads, served by `decoder-rs` with Cactus CQ2/CQ3/CQ4 kernels. It scores passages, selects spans, checks support and calibrates abstention; the organ's deterministic guards and gates still decide what is emitted.

**Where:** `models/modernbert_4head`, `model/discriminative_core.py`, `decoder-rs`, `docs/architecture/model.md`.

**Status:** active.

### 5th Head: pointer-copy generative v2

**Attaches to:** Document and Consumer QA, answer synthesis.

**Attacks:** turning verified spans into a concise natural-language answer without drifting into parametric memory; invented numbers and invented facts in generated text.

**How:** cross-attention over the evidence plus a pointer-copy gate and `AllowedNumTrie`. The head copies spans from the evidence; numeric tokens outside the evidence's numeric trie are masked at decode time. Measured copy rate `p_copy = 0.9875`; numeric hallucination `0.00%` in the constrained decode.

**Where:** `model/pointer_copy_gen_head.py`, `model/pcg_model.py`, `model/pcg_numeric.py`, `organ/pointer_copy_runtime.py`, `models/pointer_copy_gen_head`.

**Status:** active.

### SigLIP 2 visual head

**Attaches to:** Visual.

**Attacks:** image understanding, page-type classification, visual retrieval and concept questions.

**How:** a frozen `SigLIP 2` encoder with a zero-shot prompt bank and small heads over its features; the encoder is not fine-tuned. The Rust CQ runtime serves the quantized encoder; the Python path is the fallback.

**Where:** `organ/visual_encoding.py`, `organ/visual_head.py`, `organ/visual_probe.py`, `organ/vision_cq_runtime.py`, `models/vision_cq`, `models/vision_head`.

**Status:** active.

### HTR head

**Attaches to:** Visual (OCR).

**Attacks:** handwritten text and pages Tesseract cannot read (IAM-style handwriting, handwritten notes).

**How:** `TrOCR-small` ONNX exported to the Rust `rebar-htr` binary; line detection, deskew and line-mode inference; the visual OCR organ runs it in `auto` mode on pages Tesseract could not read. A line-mode extension for low-confidence lines is on a branch.

**Where:** `organ/htr_organ.py`, `models/htr` (`rebar-htr`, `trocr-small-handwritten`), `htr-rs/`.

**Status:** active in `auto` mode; line-mode extension in flight (`opt/ocr-organelle`).

## Tool-Use task heads

These heads are the multi-head tool-calling layer. They attach to the Tool-Use organ and run only behind their task switches; their checkpoints live outside `models/` until shipped. The deterministic binder and planner are still the floor.

### FunctionPlanner

**Attacks:** schema-conditioned tool choice, call multiplicity and argument binding: the BFCL simple/multiple/parallel/multi-turn failures.

**How:** a non-autoregressive call organ that reads the request and the offered schemas, proposes the function(s) and arguments, and lets the method/argument heads fill the call. When enabled it replaces the pointer-copy call decoder.

**Where:** `model/function_planner.py`.

**Status:** opt-in (`REBAR_BFCL_FUNCTION_PLANNER`); checkpoint not shipped in `models/`.

### Argument-span head

**Attacks:** which span of the request fills each argument; missing and wrong-type arguments.

**How:** a schema-conditioned span head over the 4-head core's description-conditioned features; it fills arguments the binder could not copy or normalise.

**Where:** `organ/function_call_head.py` (`SchemaArgumentHead`).

**Status:** opt-in (`BFCL_ARG_HEAD`); weights not shipped.

### Schema-call decoder

**Attacks:** generating a call under a schema grammar without inventing names or arguments.

**How:** a pointer-copy decoder with a schema grammar; it serializes the offered tools and the request, then generates calls under the grammar. See [Schema-conditioned call decoder](../architecture/schema-call-decoder.md).

**Where:** `model/schema_call_decoder.py`.

**Status:** opt-in task head.

### Toolset selector

**Attacks:** set-level tool selection: which subset of offered tools fits the request; wrong function when the catalogue is large or names collide.

**How:** the Rust `toolset` organ scores a set of tools jointly against the request; the Python consumer exposes it to the shortlist. The lexical shortlist is the floor; the neural head reranks it.

**Where:** `organ/toolset_select.py`, `organ-rs/src/toolset.rs`, `organ/function_call_head.py`, `tool_system/bfcl_shortlist.py`.

**Status:** opt-in (`REBAR_TOOLSET_SELECT`).

### Method selector

**Attacks:** which method of a tool or clause is meant; wrong substitute methods in multi-turn and live categories.

**How:** a supervised selector over method descriptions, with weights in `organ/method_select.npz`; it chooses the method for a clause from the turn's catalogue.

**Where:** `organ/method_select.py`.

**Status:** opt-in (`REBAR_METHOD_SELECT=0` by default).

### Multi-turn planner

**Attacks:** multi-turn state and next-call planning: pending/owed requests, state mismatch, empty turns.

**How:** state context plus the catalogue produces the next calls; the selector and checkpoint drive the plan. See [The multi-turn agenda organelle](organs.md#tool-use).

**Where:** `organ/mt_plan.py`, `tool_system/bfcl_mt_agent.py`.

**Status:** opt-in (`REBAR_MT_PLANNER=0` by default).

## Visual heads

### Page classifier head (7 labels)

**Attacks:** page type for routing: `screenshot_ui`, `code_snippet`, `diagram_chart`, `receipt_invoice`, `table_spreadsheet`, `document_text`, `photo_or_non_text`.

**How:** a linear probe over frozen `SigLIP 2` features. The default path loads `models/vision_head/classifier_head.npz` when the requested labels equal `DEFAULT_VISUAL_LABELS`; custom label sets fall back to the zero-shot prompt bank.

**Measured:** 36.7% zero-shot prompt bank → 100% top-1 on a 248-image held-out split from the same public sources. **Caveat:** this measures separability of those public sources, not open-world semantic accuracy; keep the zero-shot fallback for custom labels.

**Status:** in flight (`opt/vision-heads`).

### CIFAR-100 head

**Attacks:** CIFAR-100 classification.

**How:** a linear probe over frozen features, trained on 5,000 CIFAR-100 train images; 76,900 parameters, 300 KB.

**Measured:** 74.9% zero-shot → 82.6% top-1 / 94.7% top-5 on the 1,000-image test split.

**Status:** shipped on the vision-heads branch; not yet wired into the default label path (follow-up).

### VQA head

**Attacks:** visual question answering.

**How:** a cross-attention head over frozen encoder patch states; 368-answer closed vocabulary; 1.0M parameters.

**Measured:** 24.9% majority → 28.5% prior head → 29.8% official VQA accuracy on a 1,000-image val slice (1,000 train images).

**Status:** shipped on the vision-heads branch; the VQA organ gates it at confidence 0.75, so it only fires on high-confidence answers.

## Verification head

### Claim NLI head

**Attacks:** entailment and contradiction for claim verification.

**How:** an optional small cross-encoder (`transformers` + `torch`) that labels an evidence sentence as entailment, contradiction or neutral. It is a judge for the Claim Verification organ, not a generator.

**Where:** `organ/claim_nli.py`.

**Status:** optional; runs only when the torch/transformers path is available.

## What is not a production head

- `models/rebar-intent-v3d.pt` is a 3M-parameter research byte decoder used by the JEPA/research scripts, not an active production head.
- `models/discriminative_core_open80k` is an alternate CQ core, not a separate head.
- CQ kernels, `AllowedNumTrie`, grammars and the copy gate are parts of the heads and the runtime, not heads of their own.
- `image_organ`, `function_call_head`'s binder and the deterministic planners are organs or organelles; the neural parts above are the heads.

## The head rule

1. An active head is part of the full model and is measured in the body; an opt-in task head runs only behind its switch and must say so in the result.
2. A head changes the probability of an answer; the organ's gates decide whether it is adopted. The head is never the last word.
3. A new head must meet the [win rule](policy.md): at least 10 points on the metric it targets, or at least a 10% reduction in the failure class it names, measured on the full body; above 80% the bar relaxes.
4. A head that only agrees with the rules is not a win; a head that disagrees must be verified or grounded before it can replace the rules answer.
