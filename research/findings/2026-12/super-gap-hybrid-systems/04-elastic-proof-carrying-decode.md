# Candidate 4 - Elastic proof-carrying decode (EPCD)

Bench: both (speed frees accuracy budget; structured spans feed BFCL). Status:
every component has an executed measurement, the combination does not.

## The failure it is built from

The super-decode scans found that the levers are **substitutes inside one
bandwidth budget**, not multipliers:

- global f16 weights: **2.99x decode at 512, 3.45x at 2048**, but 0.89x/0.91x
  prefill;
- row-packed band sweeps: **1.5-4.7x** decode (exact parity), and the shipped
  kernel's amortisation unit is 16 rows, not 8;
- speculation: **3.2x at R=128 before packing, 0.58x after packing**, because
  packing already makes the step compute-bound;
- CopySpec: **1.12x / 1.19x / 1.23x / 1.22x** at k=2..5 with byte-exact parity;
- branch-tree grammar verify: 60.1% of emitted bytes are at branchpoints, best
  measured shape b=2 D=4 projects **1.29x**; b=4 D=2 is 0.76-0.81x;
- per-band precision budgets: **0%** gain, because cost and sensitivity are
  homogeneous across bands;
- KV compression: 0.41-0.73x decode; layer skipping is fast but destroys the
  model.

So the system question is not "which lever" but "what do the freed bytes buy?"

## Mechanism

A per-step allocator with a bandwidth ledger and a parity certificate:

1. **Precision organ (deterministic).** Global f16 weights with the tied
   embedding/head kept f32: int8 KL is 67% embedding error, and the f16 residual
   cut is bit-exact top-1 in every band. The ledger records bytes saved.
2. **Row organ (deterministic).** Fill to the 16-row block before admitting a
   new session; a partial block wastes the amortisation the kernel actually has.
3. **Draft organ (learned small model + state).** A copy/engram draft for
   span-typed slots and a grammar draft for structured spans. Both are *exact*
   by construction (copy) or *forced* by the grammar, which is the only place
   acceptance is guaranteed. Free-form n-gram drafts are not used: the measured
   copy upper bound is 0.47 accepted bytes per verify.
4. **Verify organ (decoding constraint).** One band-major sweep verifies the
   whole tree. Verification is admitted only when the verifier margin is in the
   measured uncertain band: 79% of first mismatches have margin >= .95 (no point
   branching there), while branch acceptance is 55.6% in [.65,.90) versus 14.2%
   in [.90,1.00) and 6.8% at exactly 1.0.
5. **Certificate (proof).** Every accepted byte is labelled `parity` (identical
   to the f32 greedy run), `grammar` (the only admissible continuation) or
   `qualified` (branch accepted under the margin rule). The run reports the
   mix, so a speedup cannot silently trade quality.
6. **KV admission (memory).** Scoped prefix restore with the validity tags;
   a restore is 1,991-5,363x cheaper than the prefill it replaces, and stale
   restores are zero.

The elastic part is the feedback loop: when the ledger shows a surplus, the
allocator buys verification depth (a second view at a branchpoint); when it
shows a deficit, it drops to f32 or stops drafting. That is the one thing no
single-lever test could measure.

## Novelty versus prior work

- The super-decode findings measure each lever alone and conclude they are
  substitutes. EPCD makes the substitution explicit and spends the surplus on
  verification, which no scan tested.
- [FACT (2612.09790)](https://arxiv.org/abs/2612.09790) accelerates the
  constrained-decoding mask; EPCD decides *when* to constrain.
- Qualified speculation (super-decode finding 10) measured the margin
  distribution; EPCD uses it as the admission rule.
- MBP-Byte is deliberately excluded: it is accurate but only **1.03x** bytes/s
  on this CPU, so it would spend the budget without returning bytes.

## Expected step change and falsifiable predictions

**Claim:** EPCD sustains **>=4x decode at exact parity** with <=2% prefill loss,
and the verification budget adds **>=15% accepted bytes on structured spans**
over packing+f16 alone.

- **P1 (precision x rows).** f16 and 16-row filling multiply: combined decode
  speedup >= 4x. *Falsified if* combined < 2x. (Each alone is ~3x; the product
  is only valid while the step is bandwidth-bound.)
- **P2 (verification pays only in the band).** Branching at margin < .90
  accepts >= 2x the bytes per event of branching at margin >= .90. *Falsified
  if* the accept rates converge (measured hint: 55.6% vs 14.2%).
- **P3 (copy draft is the right draft).** CopySpec acceptance on value slots
  >= 0.70 and parity exact. *Already measured: k=4 acceptance .796, parity
  100/100; falsified if a grammar draft does not beat it on structured slots.*
- **P4 (no silent quality trade).** Every accepted byte is labelled and the
  parity mix is reported; the `qualified` share is <= 10% of emitted bytes.
  *Falsified if* more than 20% of bytes are qualified on LME/BFCL prompts.

## Residual

- The combination was not run: f16 + 16-row packing + copy draft + grammar
  verify in one binary is a build, not an offline script, and this pass was
  read-only on product code.
- The 4x claim is a projection from two ~3x measurements; they share the
  weight-traffic bottleneck, so the true product could be closer to 3x.
- Prefill is the loser in every precision result (0.89-0.91x); if LME ingest is
  prefill-bound, f16 is a net loss on TTFT even when decode wins.
- Margin-band acceptance was measured on one small arm and one prompt set;
  the [.65,.90) bucket has only 9 events.
- Parity certificates cover bytes, not the answer: an exact-parity decode can
  still be a wrong answer, which is why EPCD feeds candidates 1 and 2 rather
  than claiming accuracy.
