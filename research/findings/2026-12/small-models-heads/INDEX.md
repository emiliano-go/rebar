# Small models, modular heads and memory - cross-paper findings for Rebar

Scan date: 2026-12-19. 26 papers read deeply, ~25 more scanned. 14 synthesized findings.
Ranked by promise x confidence for Rebar (3.08M byte-level transformer + deterministic Rust organs;
LME 23.83% EM / 31.7% local judge; BFCL v3 overall 23.96%).

| Rank | Finding | Confidence | Promise | One-line takeaway |
|---|---|---|---|---|
| 1 | [05-multiturn-tool-rollouts](05-multiturn-tool-rollouts/README.md) | high | very high | Single-turn RLVR is a no-op for tool use; execute the whole tool loop in the rollout (2B agent 4.3% -> 58.7%), and RL only reinforces what is already sampled successfully (~35 winning groups = even odds). |
| 2 | [04-latent-tool-context](04-latent-tool-context/README.md) | medium | very high | Let the model request a deterministic source and mount the result as K/V instead of bytes: 3/16 -> 15/16 with sources, 10-14x shorter prompts, prefill 2.7-2.9 s -> 0.49 s per turn. |
| 3 | [02-exact-retrieval-store](02-exact-retrieval-store/README.md) | high | high | A recurrent state cannot do exact recall; sparse addressable archive + native replay raises GDN RULER at 1M tokens from 1.7% to 70.3% at <=0.025% extra FLOPs. |
| 4 | [06-abstention-verifier-organ](06-abstention-verifier-organ/README.md) | high | high | Tool fine-tuning destroys abstention by 31-75 points; protect it with a separate deterministic veto organ (toy replication: 0.772 -> 0.000 without, 0.772 with frozen gate). |
| 5 | [01-depth-split-memory](01-depth-split-memory/README.md) | high | high | Memory lives in a few bottom/boundary layers: bottom-12 SSM injection keeps 99% of F1 at half storage, interior TTT can be removed with 5.3x smaller state and unchanged PPL. |
| 6 | [03-query-conditioned-writes](03-query-conditioned-writes/README.md) | medium-high | high | Gate memory writes by query relevance (free from the frozen head): +3.4 to +3.8 over uniform In-Place TTT, which can even hurt. |
| 7 | [11-multilayer-gated-memory](11-multilayer-gated-memory/README.md) | medium-high | high | N-gram memory tables pay only when read at many layers with channel-wise hidden-state gates: +5.4 vs +0.7 for Engram at 1B; sparse memory is the regime when capacity >> compute. |
| 8 | [07-decision-verifier](07-decision-verifier/README.md) | medium-high | high | A decision-only verifier over a typed plan matches a big reviewer (91.2 vs 91.8) with 9.5x fewer calls and 19x less harm. |
| 9 | [08-specialist-composition-depth](08-specialist-composition-depth/README.md) | medium | high | Fuse specialists at intermediate depth (~90% of the gap, 39.7% less compute), but do not route over fuzzy partitions: SpecDrop ties no-routing within noise on language. |
| 10 | [10-byte-clock-distillation](10-byte-clock-distillation/README.md) | medium-high | high | For a byte-level student, distill on the UTF-8 byte clock at subword endpoints with top-64 PCA INT4 targets: -0.0525 BPB vs byte SFT, 7x smaller targets. |
| 11 | [09-kd-seed-stability](09-kd-seed-stability/README.md) | high | medium | Small-model KD has 2.8-48.7 pp seed spread and bimodal collapse; use progressive or rank KD and 5 seeds, or the gain is noise. |
| 12 | [12-ttt-consolidation](12-ttt-consolidation/README.md) | medium | medium-high | Consolidate trajectories into tiny adapters rather than context (+20 pp over aggregation; read-stage LoRA +7 points where training-free memory gives +1). |
| 13 | [13-head-embedding-geometry](13-head-embedding-geometry/README.md) | medium | medium | At small scale the interface matrices dominate: a frozen whitened semantic manifold lets 4.77M beat 22M; for bytes the transferable part is normalization/temperature/bias geometry. |
| 14 | [14-linear-memory-deletion](14-linear-memory-deletion/README.md) | medium | medium | Records can be deleted from linear memory exactly with a maintained record-free state: 1.4 ms, up to 739x faster than replay. |

## Cross-cutting observations

1. **Depth is functional.** Four independent papers (Anchor, PRECOG, Gordian, Depth-MOPD) find that
   memory/aggregation sits low and a few boundary layers carry the write, while deep layers reason.
   The same split shows up for specialists (intermediate-layer divergence is 2.3-9.1x the output).
2. **Capacity is not the same as addressability.** A fixed state can hold the answer linearly
   decodably yet lose its effect on the margin 10x once exact attention exists. Rebar's organs should
   be the addressable store; the transformer should be the reader/reasoner.
3. **Selectivity is the write-side counterpart of retrieval.** Query-conditioned write strength, n-gram
   keying and typed verifiers all work by *suppressing* irrelevant updates, not amplifying relevant ones.
4. **Small-model gains need statistics.** The KD study (2.8-48.7 pp seed spread), SpecDrop's within-noise
   language nulls and the RLVR null all say: 3-5 seeds and 2-sigma, or it did not happen.
5. **Tool learning has side effects.** It over-calls, erodes abstention and can cost other skills. A
   separate verifier/abstention organ is the architecture that contains the damage.

## Contradictions / tensions found

- Anchor places recurrent writes at both bottom and top boundary layers; PRECOG finds the bottom half
  sufficient for injected memory. Resolution hypothesis: write-memory vs read-only initial state are
  different objects - test both layouts.
- Byte-level vs token-level: BPE leads on matched-bytes perplexity at 350M (-5.2% overall) but byte
  models win some downstream tasks (CharBench 53.7 vs 40.0). No verdict at Rebar's scale; evaluate in BPB.
- TTT helps in some settings (Select-TTT, TTT-Consolidate, Titan-Llama) and is neutral/harmful in
  others (In-Place TTT on realistic web QA: 27.2 -> 25.4). The difference is selectivity and read-stage
  adaptation.

## Residual / not covered

- No paper at Rebar's exact scale (3.08M) except the RL threshold study's lower bound (1.3M).
- I did not run any transformer training; the two toy experiments (write gating, abstention erosion) are
  mechanism checks with numpy only.
- Chinese-language and non-arXiv sources were not scanned.
- Open-weight model cards (e.g. Nemotron 3.5 Bolt, Olmo-Hybrid) were scanned only at abstract level.
