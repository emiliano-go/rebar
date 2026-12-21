# End-to-end image -> CLIP -> Rebar decoder proxy: pre-registration

Date: 2026-12-21, written before the run. Worktree `wt-jepa-research`.
Builds on [`IMAGE_TEXT_BRIDGE.md`](IMAGE_TEXT_BRIDGE.md) (bridge GO); does not reopen the
text/memory JEPA NO-GO.

## What is tested

There is no labeled image -> Rebar tool corpus and no product image surface. The proxy is:

1. CIFAR-10 query image (500) -> CLIP ViT-B/32 image embedding (already measured: zero-shot
   class top-1 0.936, 126.3 ms/image; embeddings cached from the bridge run).
2. CIFAR class -> one fixed Rebar intent prompt (10 prompts covering 10 distinct
   tool/action pairs). **The mapping is arbitrary and is a plumbing device, not a semantic
   claim.**
3. Prompt -> shipped 3.08M byte intent decoder (greedy, served prompt format
   `EOT + text + "\ntool> "`, max 80 new bytes) -> canonical target.
4. Predicted operation = exact match of the generated canonical target against the
   10 expected targets; no match = "other" (a miss).
5. End-to-end exact EM = fraction of the 500 query images whose composed target equals
   the mapped prompt's expected canonical target.
6. Latency per image = CLIP image tower + one decoder generation (measured separately and
   summed; they would run in one turn).

## Targets (fixed now)

- Decoder exact-target EM on the 10 clean prompts: >= 0.65 (component).
- End-to-end exact EM: >= 0.60.
- Total CPU latency: <= 350 ms/image (CLIP 126 ms + decode).
- **GO** iff all three hold. Otherwise **NO-GO** and report which one failed and the exact
  generated-vs-expected strings for the failing prompts.

## Domain-gap label (honest)

CIFAR natural photos mapped arbitrarily to tool prompts do **not** test whether an image
means a tool. A pass only says the pipeline (image embedding -> text prototype -> decoder ->
canonical command) is wired and cheap enough. It says nothing about screenshot/document
images, OCR, or visual QA. The exact blocker for the real test is the absence of a labeled
image -> tool/action corpus and a product image surface.
