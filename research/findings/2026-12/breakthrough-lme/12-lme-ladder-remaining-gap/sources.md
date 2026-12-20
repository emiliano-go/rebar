# Sources

1. **LongMemEval-S State of the Art (2025-2026)** - research agent output, 3 Aug 2026, archived in the inite-brain-service repository. https://raw.githubusercontent.com/agent-memory-atlas-archive/inite-ai--inite-brain-service/refs/heads/main/docs/roadmap/lme-sota-research-2026-08.md
   - Leaderboard table and comparability warning: no neutral leaderboard; judges differ; only SmartSearch Table 7 and Memoria's frozen-retrieval sweep are controlled same-harness comparisons.
   - Numbers cited in the README: MemCog 95.8, OMEGA 95.4, Mastra 94.87, Mem0 94.4, ByteRover 92.8, Hindsight 91.4, Memoria 88.78, SmartSearch 88.4 at 3,392 tokens with gpt-4.1-mini, full-context 65.6, Zep 71.2/63.8, oracle 82.4-87.0.
   - Reader-swap spreads and per-type weaknesses as quoted.
2. **BenchLM LongMemEval leaderboard** - 20 Dec 2026. https://benchlm.ai/benchmarks/longmemeval
   - Two rows only; Nemotron 3.5 Bolt E4B BF16 72.10% and E4B 69.92%, both reported by NVIDIA; "No independent run yet"; the site does not rank on it.
3. **Reverie: A Two-Layer Architecture for Persistent AI Memory and the Saturation of LongMemEval** - Zenodo preprint, 10 Mar 2026. https://zenodo.org/records/18943822
   - Abstract: 94.6% on LME (n=500, GPT-4o judge), within 0.27 of the top system; oracle synthesis 93.4%; architecture contributes +1.2, concentrated in knowledge-update and multi-session.
4. **2612.24831** - Forgetting Is Affordable When Information Is Recoverable (SpillKV). 15 Dec 2026. https://arxiv.org/abs/2612.24831
   - Abstract: 35B-A3B LME 20.5 -> 45.3 at KV <= 768, ~130x smaller than 100K Full-GQA KV; 8/9 boundary-exact 4M recall vs 1/9 for 16x YaRN.
5. **2612.23871** - Which Evicted Tokens Should a Constant-Memory Model Keep? (Tally). 15 Dec 2026. https://arxiv.org/abs/2612.23871
   - Abstract: +7.5 LME over SnapKV and +19.3 on updated facts at 3% lower throughput with Llama-3.1-8B-Instruct.
6. **2611.06049** - Reglos: A Self-Evolving Personal Memory Agent. 4 Nov 2026. https://arxiv.org/abs/2611.06049
   - Abstract: LME-S 84.0 with Qwen3.8-27B and 87.2 with GPT-5.6 Luna; PersonaMem-v2 67.7 / 62.1.
7. **2611.12068** - MIRIX-2.0: Multi-Agent Memory System. 9 Nov 2026. https://arxiv.org/abs/2611.12068
   - Abstract: LoCoMo 91.4%, LME-S 72.6%, +14.3 over the strongest baseline.
8. **2612.21999** - DGMA. 14 Dec 2026. https://arxiv.org/abs/2612.21999
   - Abstract: LongMemEval +5.8 unchanged from LoCoMo constants.
9. **2611.32088** - BiDE-Mem. 24 Nov 2026. https://arxiv.org/abs/2611.32088
   - Abstract: LME 91.80%.
10. **2610.09348** - BFR. 7 Oct 2026. https://arxiv.org/abs/2610.09348
   - Abstract: LME-S judged 72.4 -> 82.2, Turn Hit 91.4.
11. **2612.25039** - Lossless Is Not a Benchmark Score. 15 Dec 2026. https://arxiv.org/abs/2612.25039
   - Abstract: leaderboard rows cannot stand in for an audit; one system's LME rows ran no compaction and no host ingest; 509 PersonaMem-v2 gold turns absent from delivered context.
12. Rebar parent-provided run numbers: EM .2511, F1 .3445, local judge .3532, independent judge 51.3%, coverage .704, utilization .32.
