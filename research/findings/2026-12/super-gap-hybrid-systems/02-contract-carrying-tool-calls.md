# Candidate 2 - Contract-carrying tool calls (CCTC)

Bench: BFCL v3 simple. Status: **prototyped and measured** on the 400 local
simple instances, CPU only, no model.

## The failure it is built from

The provenance-typed FSM (super-decode finding 11) compiled the argument ledger
into the grammar so that a slot byte could only be a source span. Measured on
400 BFCL simple instances:

| policy | args correct | executed | args given executed |
|---|---|---|---|
| baseline Rebar extraction | 24/400 = 6.0% | 133 | 18.1% |
| post-hoc copy gate | 16/400 = 4.0% | 116 | 13.8% |
| provenance FSM, tolerant | 24/400 = 6.0% | 133 | 18.1% |

The FSM removed 96% of the post-hoc gate's rejections but bought **zero** calls,
because the gate was rejecting the wrong thing. The deeper measurement is the
source-set ceiling: of 416 gold arguments in executed calls, 289 (69.5%) are
literal spans and **127 (30.5%) are not** - unit conversions (`6cm` -> 6), enum
spellings, symbolic expressions (`x**2`), ranges (`[1.0, 3.0]`), booleans and
defaults. And a wrong argument is usually a grounded span, so provenance cannot
tell right from wrong: the tolerant FSM rejects none of the 109 wrong-args calls.

## Mechanism

Six organs, all load-bearing:

1. **Contract compiler (deterministic).** Each function schema becomes a typed
   contract: base type, unit dimension, enum closure, date grammar, array item
   type, required fields and cross-field invariants (start <= end, min/max,
   required-if, currency consistency). This is more than the JSON schema: it is
   the schema plus the invariants the text can violate.
2. **Derivation ledger (deterministic).** Every argument value is one of
   `span`, `case_normal`, `unit_convert`, `number_word`, `enum_map`,
   `range_parse`, `symbolic_copy`, `default` or `type_default`, with the source
   offset and the checker that certified it. This is the organ the provenance
   FSM lacked.
3. **Contract grammar (decoding constraint).** Bytes are admissible only if they
   extend some certified derivation of the field; an uncertified field may only
   take a type-valid default. The grammar never removes the abstain branch
   (the measured warning in [2608.13959]), but for simple calls it always has at
   least one derivation to extend.
4. **Learned slot binder (small model).** A 3M-parameter Rebar-family ranker
   scores (field, derivation, context) triples. It is trained on **synthetic
   utterances generated from the schemas themselves** - every contract is
   sampled into questions with known bindings - so no BFCL label is used. Its
   job is the open-vocabulary entity slots, where the hand binder is weakest.
5. **Repair planner (retrieval/planning).** When a required slot has no
   certified derivation, the planner chooses among: ask a targeted question,
   emit the type default, or copy the nearest type-compatible span. The choice
   maximises expected graded arguments, not safety alone, because BFCL scores
   arguments.
6. **Certificate (proof).** A call is emitted only with its per-argument
   derivation chain; the chain is checkable without the model, which is what
   makes a rejection auditable instead of a vibe.

## Novelty versus prior work

- [FACT (2612.09790)](https://arxiv.org/abs/2612.09790) compiles schemas to DFAs
  and accelerates enforcement on GPU. It is a serving optimisation of the mask;
  it does not type the value or certify the derivation.
- [Repair, Not Improvement (2608.13959)](https://arxiv.org/abs/2608.13959) shows
  constrained decoding helps format and can remove the abstain answer. CCTC
  keeps abstention as a branch and scores it.
- [Nullspan (2612.12539)](https://arxiv.org/abs/2612.12539) is the closest
  system: single-pass grounded extraction with a pointer head, abstention head
  and algebraic invariants. It is a learned encoder with no contract grammar and
  no derivation ledger; CCTC is the symbolic half that can wrap it.
- [YPipe (2612.11826)](https://arxiv.org/abs/2612.11826) argues full-stack
  neuro-symbolic beats bigger models on BFCL safety suites; CCTC is a concrete,
  measurable contract layer rather than a platform claim.
- [zkARc (2611.10031)](https://arxiv.org/abs/2611.10031) proves *policy*
  enforcement. CCTC certifies *argument provenance*, a different statement.

## Measured prototype (this pass)

`research/prototypes/super-gap-hybrid-systems/contract_bind.py` and
`run_bfcl_contract.py`; the baseline is the reproduced provenance harness.

| policy | args correct | executed | notes |
|---|---|---|---|
| baseline (reproduced) | 24/400 = 6.0% | 133 | same numbers as the sibling test |
| contract, anchored numerics | 47/400 = 11.8% | 400 | |
| **contract, ordered numerics** | **54/400 = 13.5%** | **400** | 2.25x baseline |
| text-grounded oracle (diagnostic) | 153/399 = 38.3% | 399 | all gold args literally present |
| same, required args only | 282/399 = 70.7% | 399 | |

Argument-level recall of the ordered binder: 448/1156 gold arguments = 38.8%.
The certificate calibration is the important negative:

| certificate level | fields | hit rate |
|---|---|---|
| C0 explicit anchor (numeric mode) | 544 | 38.4% |
| C0 anchor (string only, ordered mode) | 277 | 9.0% |
| C1 typed derivation (enum/default/unit/range/semantic) | 343 | 42.3% |
| C2 ordered residual | 344 | 75.3% |
| C3 type default | 192 | 9.9% |

The assumed certificate order is **wrong**: positional order (C2) is twice as
accurate as an explicit lexical anchor (C0). The reason is visible in the rows:
questions like "base of 10 and height of 5" have anchors, but "sides as 4 and 5"
does not, and a fuzzy anchor window of six tokens steals the wrong number. A
learned binder must therefore rank (anchor, order, type, distance) jointly; it
cannot inherit a hand-written hierarchy.

## Expected step change and falsifiable predictions

**Claim:** CCTC reaches **>=25% exact arguments** on BFCL simple (4x the
baseline) and **>=40% arguments given a call**, with irrelevance abstention not
below baseline.

- **P1 (derivation coverage).** Typed derivations raise admissible gold
  arguments from 69.5% to >=90% of executed-call gold args. *Falsified if* the
  measured admissible share stays below 80%.
- **P2 (binder).** A synthetic-trained slot ranker adds >=10 points over the
  hand binder (13.5% -> >=24%). *Falsified if* it adds <5.
- **P3 (abstention).** On BFCL irrelevance, contract-constrained calls do not
  reduce no-call accuracy by more than 2 points versus baseline. *Falsified if*
  the loss is >3.
- **P4 (certificate).** After joint ranking, per-slot accuracy is monotone in
  certificate level with a >=15-point T0-to-T3 spread. *Falsified if* the
  ordering inverts again.

## Residual

- The hand binder is not the proposed learned binder; P2 is untested.
- Entity slots are still weak (location 43.9%, country 15.4%, team 10.0%);
  open-vocabulary binding without a learned model is the binding constraint,
  and exact-match is a conjunction that punishes any single miss.
- BFCL simple only: irrelevance and multi-turn are untouched, so the
  abstention prediction is unmeasured.
- The text-grounded oracle is a diagnostic ceiling, not an achievable policy:
  it uses gold to decide that a value is present.
- The contract compiler covers the schema surface seen in the 400 instances
  (number 435, value 671, boolean 48, keyword 5); exotic nested schemas were not
  exercised.
