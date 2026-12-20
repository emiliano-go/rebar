# Sources for 05-set-level-evidence-selection

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.14415 | ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA | 2026-12-09 | https://arxiv.org/abs/2612.14415 |
| 2612.00773 | PheromoneLM: Causal Ridge Memory and Higher-Order Binding for Fixed-State Language Modeling | 2026-12-01 | https://arxiv.org/abs/2612.00773 |

## Exact quoted numbers

**2612.14415**
- Abstract: "On MuSiQue, SnapKV keeps 90.5% of gold-evidence tokens across its caches yet answers at 14.3 F1: no cache holds a complete chain."
- Abstract: "46.0% of questions keep a complete gold chain at 512 tokens, against 27.0% when the same scorer ranks spans independently."
- Abstract: "ProofKV is the best compact method in every cell: F1 over same-scorer independent ranking and over LLMLingua-2 at identical token counts; the gains hold on a 14B decoder."
- Results: +13.32 F1 over the same-scorer control and +19.33 over LLMLingua-2.
- Abstract: "Removing one link at equal bytes costs 10.6-15.6 F1 across MuSiQue, HotpotQA, and 2WikiMultiHopQA. Reusing the index across queries makes end-to-end serving 1.16-1.84 faster than full context."
- Results: "ProofKV keeps 1.15% of the KV and retains 85% of Full's accuracy".

**2612.00773**
- Abstract: "The model has 89.56 million parameters and uses 3,265,540 bytes (3.11 MiB) of streaming state at batch size one, independent of sequence length."
- Abstract: "After a five-stage curriculum, it retrieves the passkey in all 30 Chinese and English test cases within the 1,024-token training window, up from 3 of 30 at the preceding checkpoint."

## Notes on reliability
2612.14415 is a single-author paper with extensive controls (same-scorer, equal-byte, equal-token, two decoders, serving test). 2612.00773 is a small model with limited benchmarks (C-Eval/MMLU near chance) and one recorded outcome per condition; its passkey result is a mechanism demonstration, not a capability claim.
