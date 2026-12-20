# Sources for 06-decomposition-beats-depth

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.13022 | Encode Alone, Compose Together: Private Depth and the Composition Gap in Latent Multi-Agent Communication | 2026-12-08 | https://arxiv.org/abs/2612.13022 |
| 2612.11363 | Successful Trajectories Are Not Enough: Understanding Model-Dependent RL in Compositional Reasoning | 2026-12-07 | https://arxiv.org/abs/2612.11363 |
| 2612.09047 | Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models | 2026-12-05 | https://arxiv.org/abs/2612.09047 |
| 2612.02167 | Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models | 2026-12-01 | https://arxiv.org/abs/2612.02167 |
| 2612.02014 | Beyond Reweighting: Architectural Post-Training for Reasoning LLMs | 2026-12-10 | https://arxiv.org/abs/2612.02014 |
| 2612.25599 | Do Loops Count as Reasoning Steps? | 2026-12-15 | https://arxiv.org/abs/2612.25599 |
| 2612.17704 | Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning | 2026-12-10 | https://arxiv.org/abs/2612.17704 |

Local: `research/THINK.md`, `research/REASON_METHODS.md`, `docs/architecture/reasoning.md`.

## Exact quoted numbers

**2612.13022 Encode Alone, Compose Together**
- Abstract: "computing the first eight of Qwen3-4B's 36 layers independently recovers 84% of the accuracy lost with fully independent caches."
- Abstract: "fully independent encoding lowers accuracy by 15 percentage points on a 300-question bridge subset and by 5.25 points on 400 questions that compare two independent lookups."
- Abstract: "With twelve private layers, it recalls every required fact stored by the workers on 479 of 544 problems, yet gives 31 wrong totals. Reasoning over the same memory corrects all 31."
- Abstract: "With all 36 layers private, 23 of 311 fully recalled problems still go wrong, even with an 8,192-token budget."

**2612.11363 Successful Trajectories**
- Abstract: "Despite lower initial performance and solution coverage, Mistral-Small-24B gains 28.57 percentage points through RL, outperforming Qwen2.5-32B and Qwen3-30B-A3B, which gain only 3.40 and 2.13 points."
- Abstract: "fewer than 10% of Qwen2.5's and Qwen3's initially low-success questions (1-2/8) reach 6/8 successes after RL, compared with 73.7% for Mistral-Small-24B."
- Abstract: "structural supervision ... improving pre-RL OOD performance ... Nevertheless, these improvements do not translate into substantial subsequent RL gains."

**2612.09047 Commit Then Explore**
- Abstract: "internal representations stabilize at a median 10% of the reasoning chain, and the eventual answer becomes decodable by 18%."
- Abstract: "disrupting early features changes the final answer 2-3 times more often than disrupting later ones and shifts its log-probability 1.5-4.6 times more under matched activation mass."

**2612.02167 Duet-PRM**
- Abstract: "An incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan."
- Abstract: "Duet-PRM achieves the highest average Best-of-8 accuracy of 63.4% ... closing 14.0% of the remaining gap between majority voting and oracle accuracy, nearly twice the 7.4% achieved by the strongest competing PRM."

**2612.02014 APT**
- Abstract: "parameter reweighting tunes the values of existing parameters and harness adaptation tunes the surrounding scaffold, but neither changes what the model computes."
- Abstract: "Attaching a decision head to a long-context reasoning model turns it into an instant decision model that emits explicit probabilities over a small action set in a single step."

**2612.25599 loops**
- Abstract: "In our experiments, extending a chain of thought (CoT) raises reasoning accuracy more than adding loops at matched compute."

## Notes on reliability

- 2612.13022 uses Qwen3-4B and HotpotQA-style questions; private depth is a multi-agent encoding control, not a
  claim about single-model depth.
- 2612.11363 is six ~30B models, one benchmark, one RL protocol; "coordination quality" is an interpreted
  mechanism, supported by first-error patterns but not a controlled intervention.
- Rebar's composed probe is 133 authored cases; the absolute numbers are not a benchmark estimate, but the arm
  ordering is measured on the same cases.
