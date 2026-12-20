# The LME ladder and what remains

## Claim

LongMemEval is no longer a retrieval benchmark. At the top it is a reader and aggregation benchmark, and the published ladder is soft: different judges, different readers, self-reported rows, and at least one system whose LME rows did not run the memory path they advertise. For Rebar the strategic consequence is that the gap is not closed by better retrieval (coverage is already .70 and retrieval coverage is flat against correctness in the 120-case probe); it is closed by reading, aggregation, preference synthesis and abstention calibration - the four places where the ladder's top systems still lose points.

## Mechanism

- LME-S has six question types: single-session user/assistant/preference, multi-session, knowledge-update, temporal-reasoning, plus abstention. The oracle slice supplies the evidence sessions; retrieval is not the test.
- Top systems are LLM-reader systems. Changing only the reader moves LME by 7-11 points; changing only the judge moves LoCoMo/LME by 2-8.4 points.
- An oracle experiment with perfect retrieval and the same synthesis model scored 93.4% against the system's 94.6%, i.e. the architecture contributed about +1.2 points: LME is model-dominated (Reverie, self-published).
- Multi-session is the weakest block even at the top (83-92.5 across leaders), and preference/abstention remain reader-calibration problems.
- Long-context KV work is a different axis: it raises what a fixed GPU budget can read (SpillKV 20.5 -> 45.3 on LME at KV <= 768 with a 35B-A3B), which Rebar's 3.08M byte-level backbone cannot copy.
- Leaderboard rows need audits: a storage audit found a system's LME rows ran no compaction and no host ingest path, and a text matcher found none of one PersonaMem-v2 category's 509 gold turns in the delivered context (2612.25039).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| LME-SOTA research doc (Aug 2026) | MemCog 95.8; OMEGA 95.4; Mastra 94.87; Mem0 94.4; ByteRover 92.8; Hindsight 91.4 (Gemini-3); Memoria 88.78; SmartSearch 88.4 with gpt-4.1-mini at 3,392 tokens/q; full-context 65.6 (4.1-mini); Zep 71.2/63.8; oracle evidence-only 82.4-87.0. |
| LME-SOTA doc, reader swaps | Memoria knowledge-update 58.44 -> 89.61 (31pp), abstention 56.67 -> 93.33; Mastra +10.6 reader-only; Hindsight +7.8 from OSS-20B to Gemini-3; Zep +7.4 (gpt-4o-mini -> gpt-4o). |
| LME-SOTA doc, weakest blocks | multi-session: OMEGA 83, ByteRover 84.2, Mastra 87.2, MemCog 92.5; preference (SSP) 43.3 in one mid system vs ~96-100 at the top; temporal up to 98.5. |
| BenchLM leaderboard (20 Dec 2026) | Two LME rows only; Nemotron 3.5 Bolt E4B BF16 72.10% reported by NVIDIA; no independent run; the site does not rank on it. |
| Reverie (Zenodo, 10 Mar 2026) | 94.6% on LME-500 with a GPT-4o judge, within 0.27 of the top system; oracle synthesis 93.4%; architecture contributes +1.2, concentrated in knowledge-update and multi-session. |
| 2612.24831 SpillKV | 35B-A3B: LME 20.5 -> 45.3 at KV <= 768, ~130x smaller than 100K full GQA KV. |
| 2612.23871 Tally | +7.5 LME over SnapKV on Llama-3.1-8B at 3% lower throughput. |
| 2611.06049 Reglos | LME-S 84.0 with Qwen3.8-27B, 87.2 with GPT-5.6 Luna; PersonaMem-v2 67.7 / 62.1. |
| 2611.12068 MIRIX-2.0 | LoCoMo 91.4, LME-S 72.6, +14.3 over the strongest baseline. |
| 2612.21999 DGMA | +5.8 on LME from a read-access layer with no training or store writes. |
| 2611.32088 BiDE-Mem | 91.80% LME overall with typed demands and evidence organization. |
| 2610.09348 BFR | LME-S judged 72.4 -> 82.2 with same-store evidence reconstruction. |
| Rebar (parent-provided) | EM .2511, F1 .3445, local judge .3532, independent judge 51.3%; coverage-first evidence coverage .704, utilization .32. |

## Recurring pattern and effect sizes

- Reader/model identity: 7-11 points; judge identity: 2-8.4 points; memory architecture at the top: ~1-2 points.
- Retrieval-to-answer conversion (BFR, BiDE, DGMA) at mid scale: +6 to +10 points with the same store.
- Multi-session at the top: still 8-17 points below a system's overall score.
- Rebar's ladder position: independent judge 51.3% is near the full-context baseline class (65.6 for a mini reader on LME-S; 60.6 in the original paper), not near the 88+ systems.

## What the remaining gap is

Three gaps, in order of leverage for Rebar:

1. **Answer formation (reading + aggregation).** Coverage is not the constraint. The reader emits a grounded but wrong value, or no value, on most covered cases where the local judge says no. Aggregation questions are the largest block. Findings 01-06 and 09 act here.
2. **Answer shape (preference and abstention).** Preference fragments are judge-acceptable but EM-zero; abstention is credited only for silence by the dataset protocol, not for identifying unanswerability. Finding 10 plus an explicit abstention policy.
3. **Measurement.** EM, local judge and independent judge span 26 points. Without a tiered instrument, any 2-3 point claim is inside the noise. Finding 07.

The gap is *not* primarily retrieval, and it is not closable by making the backbone bigger: Rebar's backbone is 3.08M byte-level parameters, and the ladder's gains come from 7B-100B+ readers. The realistic path is deterministic organs that do the aggregation and verification, with the network used for bounded repair - the architecture Rebar already has.

## Transfer to Rebar

**Decision:** keep the retrieval/store work as maintenance; put the next research budget into (a) a second-opinion repair gate, (b) an aggregate table + verifier, (c) a preference answer assembler, (d) a tiered scorer. Each is CPU-only and each has an experiment in its finding.

**Expected effect if all four land:** +10 to +20 points on the independent judge for the aggregate and preference blocks, plus a measurement that can tell whether a 3-point organ gain is real. That is a path from ~51% to the 70s, not to 90: the top of the ladder is reader-dominated and Rebar's reader is 3M parameters.

**Risks:** each organ adds latency and failure surface; without the tiered scorer, gains will be unverifiable.
