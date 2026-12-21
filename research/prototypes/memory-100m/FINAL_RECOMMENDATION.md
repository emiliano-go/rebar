# Rebar-Memory: final recommendation (corrected)

Date 21/12/26. Supersedes the earlier draft after the audit that found the "PLE" table
inert (see `REPORT.md` s.13).

## Recommendation

1. **Close memory-table scaling for the text model.** The hashed per-order n-gram table
   never fed the residual (randomizing it leaves logits bit-identical), and at 4x tokens the
   table-inert arm is 2.2609 vs 2.2580 for matched dense 53.54M (+0.13% worse). The
   pre-registered <1% gap rule fires: KILL.
2. **Keep pointer-copy as a separate inference-time retrieval organ.** It is the one
   mechanism with a decisive measured win: exact planted-fact recall 1.00/.95/.85 at
   128/192/256, all controls 0, no-injection 0. It stays out of text training, where it
   costs bpc.
3. **Do not add MoE or Mamba to the scaled arm.** No matched-scale positive exists: MoE was
   a pilot loss, the hybrid pilot showed no win, and both are modeled-neutral at best.
4. The only bpc-positive component found is a per-layer gated bias adapter (table-inert).
   It is a cheap adapter, not a novel memory architecture, and its 3.45% at 50M/1.64M
   tokens shrinks to 0.13% at 6.56M tokens against matched dense.

## Measured

| claim | number |
|---|---|
| pointer-copy recall | 1.00/.95/.85 exact at 128/192/256; controls 0; no-injection 0 |
| copy text-bpc tax | 2.4772 vs dense 2.4115 (2^16); 2.4375 vs 2.4063 (2^20) |
| verified copy | recall kept (1.00/1.00/.95), bpc +4.0% vs table-inert arm -> failed |
| table-inert arm vs matched dense, 6.56M tokens | 2.2609 vs 2.2580 (+0.13%, 2 seeds) |
| table-inert arm vs dense, 1.64M tokens | 2.3663 vs 2.4510 at +7.7% dense params |
| inertness | randomizing all PLE weights: max logit diff 0.0 |
| frozen-trunk math sweep | .4701/.7110 reproduced exactly (adaptation regime only) |
| hybrid Mamba/attention pilot | 4.6803 vs 4.5156 attention (unmatched) |

## Modeled

- 100M config (design report): 96.4M active, 8GiB + 4GiB host tables, 0.193 GFLOPs/token
  at 2k. Its memory share is now unsupported by this work.
- Chinchilla: the 50M runs used .122 tokens/param, ~163x below the compute-optimal ratio,
  so all 50M comparisons are token-starved.

## Open

1. Wiring the hashed table correctly and re-running a matched A/B (gate-only vs
   table-wired) - not done, scaling is closed.
2. Making pointer copy bpc-neutral in text (rerank/verify among top-j) - failed once.
3. Parameter-matched Mamba/hybrid at >=10M.
4. MoE-vs-memory allocation at matched scale.
5. SSD prefetch, 1-2 bit table quantization, BPE alphabet.
