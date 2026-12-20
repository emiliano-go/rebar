# Small-model training and architecture - cross-paper findings for Rebar

Scan date: 2026-12-19. Window: 2026-09 to 2026-12 prioritized, late-2025/2026 foundational items included.
45 papers read closely, ~100 triaged by abstract, from 1,456 arXiv records returned by 45 targeted queries.
14 synthesized findings, ranked by promise x confidence for Rebar (3.08M byte-level transformer + organs;
LME 24.89% EM / 34.06% F1, BFCL v3 official ~24.5%).

| Rank | Finding | Confidence | Promise | One-line takeaway |
|---|---|---|---|---|
| 1 | [05-set-level-evidence-selection](05-set-level-evidence-selection/README.md) | high | very high | Score evidence sets, not spans: 90.5% of gold tokens kept but 14.3 F1; chain selection 27.0% -> 46.0% complete chains, +13.32 F1. |
| 2 | [10-harness-capacity](10-harness-capacity/README.md) | high | very high | Deterministic harness substitutes for parameters: 0.8-2B CPU models go 17-37% -> 75-85%, and a harnessed 1B beats a raw 4B at 1/4 latency. |
| 3 | [02-attention-store-recurrence-computer](02-attention-store-recurrence-computer/README.md) | high | very high | Recurrence computes, attention stores: mask the softmax prefix and standalone recall is 0%; the answer lives in KV values at the evidence token. |
| 4 | [03-cap-the-shortcut](03-cap-the-shortcut/README.md) | medium-high | high | Withhold the shortcut during training: stochastic attention capping lifts W=256 recall 10.4% -> 99.0% and LongBench 10.49 -> 21.53 F1. |
| 5 | [09-tiny-scale-verdicts](09-tiny-scale-verdicts/README.md) | high | very high (method) | At tiny scale, depth/width shape spans 22.6% and RL seeds span 52 points: match shapes, use >=3-5 seeds, report spread. |
| 6 | [11-compression-readout](11-compression-readout/README.md) | high | high | Compression removes the readout first: after mid-depth pruning the probe still recovers 97-133% of knowledge while letter accuracy is at chance. |
| 7 | [04-sliding-window-baseline](04-sliding-window-baseline/README.md) | high | high | Sliding-window+sinks beats most retrofitted linear attention with no training (best average 9/11; 2-10x NIAH). |
| 8 | [13-rl-small-model-fragility](13-rl-small-model-fragility/README.md) | high | high | Most small-model RL gains are formatting; seeds span 52 points and 22/30 checkpoints lose pass@64. |
| 9 | [01-byte-level-compute-tax](01-byte-level-compute-tax/README.md) | medium-high | high | Bytes are a compute tax, not a ceiling: BPE still leads at 350M matched data (-5.2% BPB), bytes win asymptotically at 1B; tokenizer "efficiency" does not predict quality. |
| 10 | [06-depth-split-memory](06-depth-split-memory/README.md) | medium-high | high | Write shallow, commit late, read at the top: deep memory writes need only 63-89% depth, and states are a rank-one sink plus low-rank content. |
| 11 | [07-loops-refine-not-reason](07-loops-refine-not-reason/README.md) | high | medium-high | Loops refine top-1 (42-68% raised, 3-22% changed) rather than adding reasoning steps; CoT beats loops at matched compute. |
| 12 | [12-distillation-interface](12-distillation-interface/README.md) | medium-high | medium-high | Fix the interface before the loss: tokenizer alignment, suffix-aware targets, backward-verified data, marginal-value budget. |
| 13 | [08-waiting-state-consistency](08-waiting-state-consistency/README.md) | medium-high | medium | Two-hop supervision plus waiting-state consistency extrapolates 1024x in depth (99.92% at 2048 hops) where plain loops collapse at 3. |
| 14 | [14-representation-geometry](14-representation-geometry/README.md) | medium-high | medium | Behavior is a weak readout: probes recover 91.2% where the model answers 50%; align the performance component, not the full representation difference. |

## Cross-cutting observations

1. **The addressable store wins.** Five independent lines say exact memory lives in an explicit,
   addressable structure - KV/attention (02), a window (04), an organ or evidence chain (05), a slot
   memory (06) - while recurrence and loops compute, refine and commit (02, 06, 07). Rebar's
   organ-outside-the-window design is the same conclusion at a smaller scale.
2. **Statistics before architecture at tiny scale.** Baseline shape spans 22.6% (09), RL seeds 52 points
   (09, 13), KD seeds 2.8-48.7 pp (sibling finding), and hyperparameter laws shift below 59M (09). Any
   Rebar ablation without matched shapes and >=3 seeds is not identified.
3. **Match the unit of selection to the unit of the query.** Chains for multi-hop (05), skill directions
   for continual learning (12), performance components for cross-lingual alignment (14), bound tuples
   for fixed-state memory. Unit-level scores do not compose.
4. **Readouts hide internal state.** Probes recover knowledge that formats have lost (11, 14); benchmarks
   do not register a 25 -> 14 dimension workspace change (14). Evaluate with probes and several formats,
   not one score.
5. **Structure substitutes for parameters most strongly at the small end.** The harness gain is largest
   for 0.8-2B and shrinks at 3-4B (10); a 1 ms memory hybrid beats a 5x larger transformer (10). Rebar is
   at the extreme small end, where this substitution is strongest - but the same study warns that the
   gains do not transfer to general benchmarks.

## Contradictions / tensions found

- **Linear attention vs sliding window:** SWA wins against retrofitted linear models with no training
  (04), while linear-attention hybrids benefit more from long-context continual pretraining (04, 2610.10114).
  Resolution: the comparison depends on whether the linear model was trained for the regime. Test both
  from scratch at equal window memory.
- **Byte vs token:** BPE leads at 350M on matched raw data (01), byte models lead asymptotically at 1B
  with distillation (01). No study settles 3M. The Rebar-relevant claim is only that bytes are viable,
  not that they win.
- **Loops:** "loops are not reasoning steps" (07) vs "a looped net extrapolates 1024x in depth" (08).
  Resolution: extrapolation needs the waiting-state consistency objective, not loops alone; loops by
  themselves refine.
- **Quantization sensitivity:** GDN gates are the least sensitive to 4-bit (11) while KDA+ finds the
  erase normalization is what prevents state explosion (11). Compatible: parameterization compresses
  error, normalization controls dynamics - but do not conclude "gates don't matter".
- **Process rewards:** +10 pp for process-only at 0.5B (13) vs a 52-point seed spread in RLVR (13). The
  process result is single-seed; treat it as a hypothesis.

## Residual / not covered

- No paper at Rebar's exact scale and modality combination. The closest are 2609.29397 (60K-944K byte
  models) and 2612.15632 (~25.6M looped). Every quantitative claim above is an extrapolation to 3.08M.
- I trained no models. The three toy experiments (chain selection, fixed-state vs window, state sink) are
  numpy mechanism checks, not evidence about Rebar's weights.
- Non-arXiv material was reached only through web search; Chinese-language work only via the bilingual
  byteification report.
- MoE evidence at 0.65B active parameters (Bienenelfe-Mini) is not tiny-scale; it informs the routing
  finding only weakly.
- Focus areas with thinner coverage than requested: curriculum (RL difficulty and data-budget allocation
  only), continual learning (one method paper), and conditional compute at <100M (one on-device MoE paper).
