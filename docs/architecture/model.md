# The Model Architecture

REBAR is a multi-head architecture. Its neural heads include a frozen `ModernBERT-base` 4-head discriminative core, a `6.17 MiB` 5th Head pointer-copy generator, and an Apache-2.0 `SigLIP 2` visual organ; the 150M encoder is one head of the model, not the whole model. All production serving runs in Rust (`decoder-rs`) with zero PyTorch runtime dependency.

## Full model (the system under test)

The **full model** is the latest checkpoint of every active neural head plus the latest
implementations of every organ, run together through the production runtime
(`ToolCtl`/the served engine). It is not a single weight file and it is not one
head or one module.

- **Heads** include the 150M `ModernBERT-base` 4-head core (relevance, span,
  verification, abstention), the 5th pointer-copy generative head, and the
  visual/SigLIP 2 head. The tool-use heads (schema-conditioned FunctionPlanner,
  schema-call decoder, schema argument head, set-level toolset selector,
  supervised method selector, multi-turn planner) ship their checkpoints under
  `models/` and are declared in `organ/head_registry.py`: the BFCL harness
  enables every head whose shipped artifact is present, an explicit `0`
  disables it, and a fresh checkout without `models/` keeps the deterministic
  defaults. The learned call decoders default to `fallback` mode (fill an
  empty turn or an unbound required argument, never replace a complete call).
  The argument-span head runs behind its task switch (`BFCL_ARG_HEAD`) when its
  checkpoint is present, not in the default serving path. Experimental heads
  that exist only in unmerged worktrees are not active in the shipped model
  until merged. The HTR head is shipped (`models/htr`) and runs in `auto` mode
  on pages Tesseract cannot read; a line-mode extension is in flight.
- **Organs** are the latest deterministic components: Rust archive/retrieval,
  document ingest and consumer QA, memory, tools and records, symbolic
  calculation, routing, claim verification, web research, and the safety/
  contract gates. The set-level toolset selector and the multi-turn planner
  remain behind their documented opt-in switches; chart geometry and the
  visual QA path are on by default where their models/libraries are present.
  Optional neural organs such as chart geometry and VQA remain behind their
  documented opt-in switches. See [The body](../body/index.md) for the
  head/organ/organelle map.
- **Tests and benchmarks** (BFCL, LongMemEval, Bible QA, fact-check, and any
  subagent benchmark) must evaluate the full model as one system. Running a
  single head or one organ in isolation is an ablation, not a product
  measurement; a head or organ is never shipped on its own.

## 1. Frozen `ModernBERT-base` 4-Head Discriminative Core

The discriminative core handles passage scoring, extractive span selection, claim verification, and abstention calibration.

| Property | Specification |
|---|---|
| Backbone | Frozen `ModernBERT-base` |
| Heads | 4 discriminative heads (relevance, span extraction, verification, abstention) |
| Quantization | Cactus CQ2 / CQ3 / CQ4 kernels in `decoder-rs` |
| Serving Footprint | `64.8 MiB` (CQ3) / `51.6 MiB` (CQ2-QAT) |
| Runtime | Zero-PyTorch Rust (`decoder-rs`), CPU-first |
| Formal Proofs | Lean 4 proofs in `proofs/RebarCqPerformance.lean` |

### Cactus CQ2/CQ3/CQ4 Kernels

`decoder-rs` executes quantized matrix operations directly in Rust without linking PyTorch or CUDA runtimes. The performance and quantization bounds for the Cactus CQ2, CQ3, and CQ4 kernels are formally verified in Lean 4 (`proofs/RebarCqPerformance.lean`).

## 2. 5th Head: Cross-Attention + Pointer-Copy Generative Head v2

When a turn requires concise natural-language synthesis over verified spans, the 5th Head generates directly from retrieved evidence rather than parametric memory.

| Property | Specification |
|---|---|
| Architecture | Cross-Attention + Pointer-Copy Generative Head v2 |
| Footprint | `6.17 MiB` |
| Factual Copy Rate | `p_copy = 0.9875` on facts |
| Numeric Hallucination | `0.00%` (enforced via `AllowedNumTrie`) |
| Latency (KV-cached) | `84 ms` GPU / `152 ms` CPU |

### `AllowedNumTrie` Constraint

During decode, `AllowedNumTrie` builds a prefix trie over all numeric literals present in the retrieved evidence and symbolic aggregation outputs. Any numeric token outside the trie is masked out before sampling, guaranteeing `0.00%` numeric hallucination in generated text.

## 3. Visual Organ (`SigLIP 2` + Spatial Grid + Verify-First OCR)

Visual queries (`/v1/rebar/vision`) run through a compact local vision pipeline:

| Component | Specification |
|---|---|
| Vision Encoder | Apache-2.0 `SigLIP 2` |
| Quantized Footprint | `25 MB` (CQ2) / `37 MB` (CQ3) |
| Zero-Shot Accuracy | `96.2%–100%` on 26 Wikimedia images |
| Median Latency | `33.9 ms` |
| Multi-Concept Bank | `240 KB` |
| Spatial Grid | `0 MB` `left` / `center` / `right` partitioning |
| OCR | Verify-first Tesseract OCR with foreground-aware preprocessing |

## Summary of Model Footprints

| Component | CQ2 / Compact | CQ3 / Standard | Runtime |
|---|---|---|---|
| `ModernBERT-base` 4-Head Core | `51.6 MiB` (CQ2-QAT) | `64.8 MiB` (CQ3) | Rust `decoder-rs` (zero PyTorch) |
| 5th Head (Pointer-Copy v2) | `6.17 MiB` | `6.17 MiB` | KV-cached (`84 ms` GPU / `152 ms` CPU) |
| `SigLIP 2` Visual Organ | `25 MB` (CQ2) | `37 MB` (CQ3) | `33.9 ms` median |
| Visual Multi-Concept Bank | `240 KB` | `240 KB` | In-memory |
| Spatial Grid (`left`/`center`/`right`) | `0 MB` | `0 MB` | Deterministic crop |
