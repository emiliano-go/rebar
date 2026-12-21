# 10 - Multi-token prediction as a capacity multiplier, not a speed trick

**Confidence:** medium - the relay's 7-seed result is strong, my local campaign is 3 seeds.
**Promise for Rebar:** very high - if it transfers, it is a pure training-time change with no
inference cost and no new architecture.

## Claim

Auxiliary multi-token heads are usually treated as speculative-decoding drafts. The
cross-agent evidence says the *training* effect is the larger one: forcing the model to
commit to bytes k steps ahead shapes the representation used for the first byte, improving
position-0 heldout BPB. The open question is whether that transfers from a larger toy to a
realistic byte model and corpus, and whether the k-th head itself is accurate enough to be a
useful drafter.

## Mechanism

`L = CE(x_{t+1}) + lambda * sum_{k=2..K} CE_k(x_{t+k})` with a separate linear head per k.
The heads add `(K-1) * d * V` parameters (24,576 for k=2 at d=96). At inference the extra
heads can be dropped (quality-only) or used as drafters (speed). This scan measures both:
position-0 BPB (the transfer effect) and position-k BPB (the drafter quality).

## Evidence from the literature

- **Dynamic multi-byte prediction (2608.15454)** - MBP amortizes weight traffic with a
  single shared head and a boundary-aware mask; no extra parameters.
- **Causal self-recursion over auxiliary MTP (2610.24766)** - auxiliary MTP heads mostly
  train themselves unless each horizon feeds the next.
- **Relay from super-decode cycle 73** - 7 seeds x 5,000 steps, doc-held-out: dense mean
  3.8587 (spread .1755) vs MTP 3.5832 (spread .0973), delta -.2755, 2.8x the seed spread;
  the gain grew from -.0823 at 2,400 to -.2755 at 5,000 steps.
- **Byte-clock distillation (sibling `small-models-heads/10`)** - for byte models the
  prediction target and the interface matter more than the loss form.

## Prototype

`experiments/run.py mtp-campaign` on the repository byte corpus: d96/3L/4H, 2,400 steps,
3 seeds, k=2, document-level heldout (every contiguous 192-byte chunk of `val.bin`), BPB at
position 0 and at position 2.

Command:
```
TORCH_THREADS=2 python run.py mtp-campaign --steps 2400 --seeds 0,1,2 --d 96 --layers 3 --mtp 2
```

Pre-registered: **keep** if MTP position-0 mean `<=` dense mean - 0.05 BPB; **kill** if
`>=` dense mean. The dense baseline is the shared 5-seed campaign arm.

| Arm | seeds | pos0 BPB | pos2 BPB |
|---|---|---|---|
| dense | 5 | 1.7238 (mean; 1.7369/1.7335/1.7164/1.7198/1.7123) | - |
| MTP k=2, w=0.5 | 2 | 1.7732 (1.7742/1.7722) | 2.5737 |
| MTP k=2, w=1.0 | 3 | 1.8407 (1.8610/1.8308/1.8304) | 2.4900 |
| MTP k=2 hierarchical, w=1.0 | 3 | 1.8681 (1.8804/1.8626/1.8613) | 2.4871 |
| MTP k=3 hierarchical, w=1.0 | 3 | 2.0139 (2.0179/2.0090/2.0148) | 3.0201 (pos3) |

Pre-registered kill (`>=` dense mean) fires for every MTP arm: the auxiliary heads *hurt*
position-0 BPB on this corpus and model by +0.04 to +0.29, and the 3-byte hierarchy is
the worst of them (2.0139), so the relay's "more hierarchy is better" trend reverses at
0.5M parameters, while the k=2 head is 0.7-0.8 BPB
worse than position 0 (prediction 2 confirmed). This does not reproduce the relay's
positive MTP result - the setups differ in scale, corpus and lambda, and the honest
reading is that MTP's training benefit is not robust at 0.5M parameters on byte text.

## Falsifiable predictions

1. MTP lowers position-0 BPB by more than the dense seed spread, reproducing the relay's
   direction on a different corpus and model.
2. The k=2 head's BPB is *worse* than position 0 (it is a harder prediction), so the head is
   a weaker drafter than a dedicated speculative model - the quality effect is the point.
3. The gain grows with steps (relay: -0.08 at 2,400 vs -0.28 at 5,000), so a 2,400-step
   campaign understates it. If the local delta is negative but small, that is consistent.
4. lambda matters: with lambda = 0.5 as implemented, the position-0 loss is weighted 2:1
   against each auxiliary head.

## Expected gain / risk

- Gain: a training-only change with a measured multi-seed effect, applicable to the shipped
  arm without touching inference.
- Risk: the auxiliary heads may steal capacity from position 0 at 3M where the model is
  already capacity-starved; the relay's model is larger.
- Risk: the gain may be a longer-training effect (the relay saw it grow to 5,000 steps).

## Residual

- Three seeds, 2,400 steps, one corpus; k=2 only.
- No downstream task evaluation (the stack task could be run with MTP as a second readout).
