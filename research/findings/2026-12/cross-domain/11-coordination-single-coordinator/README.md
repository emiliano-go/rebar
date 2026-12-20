# One coordinator beats a team; specialists should return typed artifacts

Status: synthesis of 3 papers.
Themes: multi-agent systems, modular specialization, tool-augmented small models.

## Cross-paper findings

1. **Multi-agent teams underperform a single coordinator when users' goals compete.**
   `2610.00583` compares one agent serving every user with a team of user-specific
   agents, with and without a communication channel, in four shared-resource
   environments (API-key budget, clinic calendar, personal assistant, merge queue),
   five frontier models and 77 scenarios. Teams deliver worse group outcomes in
   every environment; without a channel they collapse in two environments; even
   with one, coordination overhead leaves substantial gaps. In the personal
   assistant environment the coordinator fulfils a targeted request about twice as
   often. Failure modes: stalling as teams grow, overriding each other's actions,
   fabricating claims.
2. **The mitigations are procedural, not "more agents".** A team lead, explicit
   procedural instructions, and a platform check that makes an agent read peers'
   messages before committing each helped, but were environment-specific.
3. **Role separation at inference time helps when the roles are different *and*
   isolated.** `2604.11465` runs the same frozen Qwen3-8B in three roles on
   AppWorld: a summarizer that preserves artifacts (tokens, credentials, API
   responses), the main agent, and a correction model that reviews code without
   conversation history. Task goal completion rises from 5.4% to 8.9% (FP16) and
   3.0% to 5.9% (AWQ), roughly doubling; difficulty-1 tasks go 15.8% -> 26.3%.
4. **Fusing specialist outputs differs from routing to them.** `2602.04101`
   (Interfaze) fuses task-specific CNN/DNN encoders into a transformer decoder
   through a shared embedding space instead of having a large model call them as
   tools. It argues the tool-calling pattern loses information: the caller can
   paraphrase or drop details, boxes are corrupted through a text channel, and
   routing is unpredictable. Raw specialist metadata (boxes, confidence,
   timestamps) is preserved as "precontext". Reported: 70.7% OCRBench v2, 85.7%
   olmOCR, 82.1% RefCOCO, 2.4% WER VoxPopuli, 52.9% Spider-2.0-Lite, 92.4%
   GPQA-Diamond, 90.9% MMMLU, 71.1% MMMU-Pro, 80.5% SOB.

## Candidate mechanism for Rebar

**Single coordinator + typed specialist returns + isolated critic.**
- The coordinator owns the final answer and the plan; specialist organs never
  free-text chat with each other.
- Organ returns are typed records (value, confidence, provenance, span) injected
  into the coordinator's context/residual stream, not prose summaries.
- The critic runs in a separate context with no conversation history, only the
  proposed artifact and the execution feedback - that isolation is what breaks
  repetitive correction loops.
- If two agents must share a resource, a team lead plus a read-before-commit check
  is the minimum; otherwise use one agent.

Expected effect: **BFCL positive** (cleaner tool state, fewer overrides),
**LME neutral** (single-shot QA has no coordination), **latency neutral** (roles can
run sequentially with small models). Risks: the critic becoming an echo chamber,
and role prompts consuming context.

## Experiments

See experiments.md: an ablation of coordinator-only vs team on Rebar's own
multi-step tasks, and a context-isolation ablation for the critic.
