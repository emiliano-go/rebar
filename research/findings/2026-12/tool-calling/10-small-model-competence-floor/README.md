# 10 - For sub-2B models, externalize before you train: a competence floor decides what in-context learning can do

**Claim.** Small tool-callers have a measurable competence floor: models that cannot already solve a multi-turn task learn almost nothing from notes or worked examples, while continual LoRA can lift some of them; distillation between SFT and RL is a stronger lever than RL alone; and structured external routing compensates for capacity more reliably than scaling. For Rebar - a 3.08M-parameter byte-level model, orders of magnitude below the 0.8-2B models in these studies - the design implication is to put multi-turn state, registry resolution and argument validation in deterministic organs, and leave the network only the narrow repair it can actually learn.

## Cross-paper evidence

- **How much can small models learn on the job (2612.28037, 2026-12-17).** Six models at 0.8-1.7B, 1,200 multi-turn tasks built from BFCL's tools but not its questions (2,400-task practice ground), learning by self-written notes, retrieved examples or LoRA. "Learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them ... only fine-tuning taught much, and its gains, up to 56 points on unseen practice-like tasks, shrank sharply on the benchmark." LFM2.5-1.2B learned most reliably; Qwen3.5-0.8B learned most overall.
- **When the Loop Closes (2612.11854, 2026-12-07).** Seven RLVR objectives produce no gain over SFT at 2-4B, but multi-turn rollouts repair the smallest model: the 2B anchor goes from **4.3%** to **58.7%** trajectory completion (p=4.5e-129, 3 seeds), matching a 4B SFT agent. The bottleneck is information in the rollout, not exploration.
- **Nanbeige4.3-3B (2612.22025, 2026-12-14).** A 3B Looped Transformer with **on-policy distillation (OPD) between SFT and RL**: dense token-level supervision on student-generated turns plus reward-weighted teacher advantages. It beats all <=4B baselines on 41 benchmarks and leads larger 9B/15B models overall, including tool-use and deep-search tasks.
- **CPU MCP reliability for sub-2B (2609.07370, 2026-09-07).** On 100 MCP-style prompts under greedy/sampling: Qwen2.5-1.5B **75%/79%** recovered-call accuracy, Qwen2.5-0.5B **72%/32%**, Phi-1.5 **0%**, Pythia-1.4B and TinyLlama-1.1B <=7%. Reliability collapses non-linearly with size and with sampling.
- **Routing compensates for capacity (2608.23078, 2026-08-24).** A 1.5B model with deterministic pre-inference routing gets 12.5% native BFCL success where all-tools gets 0%, with 61.7% fewer input tokens.
- **0.8B neuro-symbolic BFCL V4 report (2612.11826, 2026-12-04, preliminary).** A 0.8B CPU model in a neuro-symbolic stack is compared against 109 published BFCL V4 scores; the authors report 0.0% missing-required-parameter fabrication in an external audit of 2,248 non-passing cases and argue scaling and precondition safety are orthogonal (Llama-3 1B -> 70B: Python AST 75.0 -> 96.2 but Live Irrelevance 67.3 -> 40.38). Treat as a working preprint, not a controlled result.

## Contradictions and failure modes

- **In-context learning is not a substitute for capability.** Notes and retrieved examples gave at most a point or two to models below the floor, while LoRA gave ~10 points - and even LoRA's 56-point practice gain shrank sharply on BFCL.
- **RL alone can be a no-op at small scale.** Seven formulations, no gain; only the rollout regime change mattered.
- **Distillation may dominate.** OPD sits between SFT and RL and the 3B result leads 9B/15B models overall on a broad suite, which is a stronger claim than any single RL objective.
- **Published leaderboard comparisons are not re-runs.** The 0.8B report compares to published scores, not matched evaluations.

## Applicability to Rebar

Rebar is 3.08M parameters - roughly 260x smaller than the 0.8B model in 2612.11826 and ~650x smaller than the 2B in 2612.11854. The evidence therefore argues *against* asking the network to internalize multi-turn state, registry lookup or argument grounding:

1. **Rules own the structure.** The local BFCL provenance already shows this: route is 581 doorman / 59 rules, action is 260 declared / 380 rules, and argument fields are 640 extractor with **gate: none** - there is no argument gate. Adding the gate from finding 03 is the missing piece, not a bigger model.
2. **The network repairs only.** Keep the byte-level model for the residual the rules cannot parse; do not add a learned planner to a 3M-parameter network when a 2B model needs multi-turn RL to close the loop.
3. **Distill rather than RL.** If the network or an organ scorer is ever trained, on-policy distillation from a larger teacher is the best-evidenced method at this scale.
4. **External routing buys more than capacity.** The 1.5B routing result and Rebar's 97% route accuracy both say routing is the cheap part; the expensive part is arguments and multi-turn state.

## Expected effect (BFCL v3)

Direct: **0 pp** (this is a strategy finding). Indirect: it argues for funding findings 01/02/03/07 over training. If the externalization program works, +5 to +12 pp overall is the plausible range from those findings; a training-first program on a 3M model has no supporting evidence in this scan.

## Risk

- Underestimating in-context learning: the floor result is for 0.8-1.7B models, and a byte-level 3M model may be different in kind, not just scale - measure, do not assume.
- OPD evidence is from one model family; distillation can import the teacher's refusals and style (see 09).
- Over-relying on routing can cap the ceiling if the shortlist is wrong (see 01).
