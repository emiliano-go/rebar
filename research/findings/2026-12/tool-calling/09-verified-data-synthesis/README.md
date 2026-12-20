# 09 - Synthesize tool-use data backward from verified outcomes, and lint it for refusal templates

**Claim.** The data pipelines that reliably improve small tool-callers share three properties: tasks are generated **backward from outcomes observed in a real or executable environment** (so labels are correct by construction), trajectories are **grounded in live state** (entities actually exist), and the corpus is **validated and filtered** rather than generate-then-hope. A fourth, less obvious property is a **negative-data audit**: public tool corpora contain refusal templates that teach small models not to call tools at all. For Rebar this is training-side guidance, but the audit and the grounding principles also apply to runtime learning (stored repairs, examples, memories).

## Cross-paper evidence

- **Firefly (2605.17558, 2026-05-17).** Inverts synthesis: a strong LLM explores real MCP servers along graph-guided DAGs, then tasks are synthesized *backward* from observed outcomes, guaranteeing label correctness. A pairwise tool graph focuses exploration over ~1,000 tools, and a retrieval-augmented simulator handles environment drift. A 4B model trained with GRPO goes from **28.1% to 41.5%** pass@1 on the held-out set (matching Claude Sonnet 4.6 under the same protocol) and transfers to Tau2-Bench, MCP-Atlas and MCPMark.
- **Data Turnstile (2607.29250, 2026-07-31).** Decomposes multi-turn tool use into constrained stepwise generation with validation and error-feedback loops. Qwen3-0.6B fine-tuned on Turnstile data reaches **75.9%** BFCL single-turn overall vs **67.4%** for the base with thinking enabled (Qwen3-1.7B 78.4%, Qwen3-4B 79.9%); on tau2 Telecom, Qwen3-1.7B reaches **31.1%** pass^1 vs **6.6%** base (4.7x) and beats Qwen2.5-32B-Instruct (27.4%), a model 19x larger.
- **ToolLoop (2609.09072, 2026-09-08).** Generate-verify-refine loop with three stages (sample function-name combinations as ground truth, derive user queries backward, derive calls forward). A 4B model with **11K** synthetic examples reaches **86.40%** BFCL in non-reasoning mode; an Isolate variant that removes BFCL-overlapping candidate functions still reaches **86.07%**, and ACEBench 72.1% with only **18.3%** of baseline training data.
- **SAP (2609.06124, 2026-09-05).** State-guided synthesis with per-argument provenance tags and turn-level validation; SAP-4B is competitive with much larger models on BFCL v4 multi-turn and tau2.
- **MidTool (2608.20314, 2026-08-20).** An open mid-training corpus (web 42%, code 26%, PDF 23%, native agentic trajectories 9%; ~11.22M samples) from real APIs, MCP skills and document-grounded workflows; Qwen3-4B/8B mid-trained on it improve on BFCL, tau2 and MCP-Universe under both SFT and RL.
- **FunReason-MT (2510.24645, 2025-10-28).** Environment-API graph interleaving, hard query construction and multi-turn logical dependency; a 4B model on its data is state-of-the-art among comparable-size models on BFCLv3 and also improves on BFCLv4 (web search and memory) out of distribution.
- **PROVE (2606.03892, 2026-06-02).** 20 stateful MCP servers / 343 tools, state-machine synthesis grounded in live server state, replay validation against a freshly reset environment, and programmatic rewards with an efficiency penalty. Gains: **+10.2** BFCL multi-turn, **+6.8** tau2, **+6.5** T-Eval, using **~13K** examples (about 8x less than a concurrent RL pipeline) and no judge model.
- **EnvFactory (2605.18703, 2026-05-18).** Automatically explores and verifies executable environments, then synthesizes natural multi-turn trajectories; improves Qwen3 models by up to **+15%** on BFCLv3, **+8.6%** on MCP-Atlas and **+6%** on conversational benchmarks with fewer environments than prior work.
- **Refusal-template contamination (2610.35981, 2026-10-26).** Refusal templates in widely used public tool-use corpora teach a small model not to call tools: BFCL non-live accuracy falls from **88.0 to 31.4** while in-domain metrics look perfect; filtering restores **84.8**.

## Contradictions and failure modes

- **Leakage inflates results.** ToolLoop's Isolate control (86.07% vs 86.40% after removing BFCL-overlapping functions) is the right practice; many papers do not report it.
- **Over-specified trajectories.** EnvFactory notes synthetic trajectories often enumerate requirements and reasoning steps, resembling instruction sequences rather than natural intents; this hurts RL.
- **Simulators drift.** Firefly explicitly addresses environment drift with retrieval-augmented simulation; a simulator that diverges from the real API produces confidently wrong labels.
- **Data can teach the wrong behavior even when it looks clean.** The refusal-template result is the canonical example: perfect in-domain metrics, a 56-point collapse on BFCL.

## Applicability to Rebar

Rebar does not train its shipped weights, but it does accumulate data at runtime and may distill repairs. The transferable rules:

1. **Store verified examples only.** A runtime-learned routine or repair should carry the tool result that verifies it (state diff, returned value) and the provenance of its arguments. Unverified examples are worse than none for a 3M model.
2. **Back-chain from observed tool outcomes** when generating practice data for any adapter: explore the tool, record the outcome, then synthesize the request that would produce it.
3. **Lint every corpus** for refusal templates, benchmark-overlapping tool names, unbound arguments and stale values before it reaches the model.
4. **Keep an Isolate control** in every data experiment: remove functions/entities that overlap the evaluation set and report both numbers.

## Expected effect (BFCL v3)

Inference-time with no training: **0 pp**. Conditional on training a small adapter with a verified corpus: **+2 to +6 pp overall** is plausible (Turnstile's 0.6B BFCL 67.4 -> 75.9 is single-turn; PROVE +10.2 on multi-turn is the closest direct evidence). The refusal audit is a *guard*: it protects a 50+ pp non-live range, far larger than any synthesis gain.

## Risk

- Synthetic data can encode the generator's tool-calling style, including its refusals and its over-verbosity.
- Benchmark leakage without an Isolate control can make a 4B model look better than it is.
- For a 3.08M model, more data is not automatically better; quality filtering and diversity matter more than volume (ToolLoop's 11K beats much larger baselines).
