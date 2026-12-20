# Sources for 09-tool-reasoning-before-and-after

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.18312 | Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing | 2026-12-11 | https://arxiv.org/abs/2612.18312 |
| 2611.33648 | PRIOR: Pre-Call Reasoning in SFT and Its Influence on Tool-Use Retention under RL | 2026-11-24 | https://arxiv.org/abs/2611.33648 |
| 2612.23508 | Training LLM Agents to Recover from Tool-Response Interruptions | 2026-12-14 | https://arxiv.org/abs/2612.23508 |
| 2612.11854 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 2026-12-07 | https://arxiv.org/abs/2612.11854 |
| 2612.28037 | How Much Can Small Language Models Learn on the Job? | 2026-12-17 | https://arxiv.org/abs/2612.28037 |

Local: `research/findings/2026-12/tool-calling/` (BFCL funnel and tool-calling synthesis), `docs/architecture/plan-ledger.md`.

## Exact quoted numbers

**2612.18312 Adaptive-TIR**
- Abstract: "models often use tools even when their parametric knowledge is sufficient ... On QA queries, these over-call rates reach 75.1% for Qwen3-8B and 99.8% for Llama-3.1-8B."
- Abstract: "Up to 33.8% of queries answered correctly Tool-Free are answered incorrectly under TIR."
- Abstract: "matches or exceeds TIR point-estimate accuracy in 13 of 16 settings while dispatching 19.5-95.4% fewer queries to the TIR policy."
- Abstract: "It reduces the observed harmful-call rate from 16.6% to 6.6% on average and lowers estimated latency by up to 31%."

**2611.33648 PRIOR**
- Abstract: "tool initiation increases in Low, declines in Medium, and collapses in High."
- Abstract: "High trajectories contain considerably less pre-call reasoning."
- Abstract: "the 25% variant outperforms the original High on all five benchmarks, while the 50% variant improves on four out of five."
- Abstract: "effective SFT should prioritize supervision supporting useful tool decisions rather than tool-call frequency."

**2612.23508 TRIAL**
- Abstract: "we introduce an operational taxonomy of tool-response interruptions comprising runtime execution, response integrity, and content consistency."
- Abstract: "TRIAL achieves higher average performance than the corresponding base and GRPO baselines ... recovers more often from perturbations and incurs lower additional interaction costs ... Across seven out-of-domain benchmarks, the TRIAL-trained models also retain general-task performance."

**2612.28037 SLM on the job**
- Abstract: "models that solve no multi-turn task gain at most a point or two from notes or worked examples, but continual LoRA lifts two of them by about ten points on the benchmark."
- Abstract: "Fine-tuning on expert answers also taught every model to call tools when none fits and cost a reasoning model other skills."

## Notes on reliability

- 2612.18312's probe is on an 8B backbone's final hidden state; linear separability at 3M is unproven.
- 2611.33648 is a multimodal tool-use setting (Zoom and Code tools) with one base model family; the mechanism
  (pre-call reasoning) is the transferable part.
- 2612.23508's interruptions are synthetic perturbations; real tool failures may be correlated with task state.
- Rebar's BFCL funnel numbers are local subset runs, not the official full split.
