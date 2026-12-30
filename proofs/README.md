# REBAR proofs

Lean 4 formalizations of REBAR's grounding, abstention, and cost-model
invariants. The files are self-contained (`Init` only, no Mathlib) and contain no
`sorry` or `axiom`.

## Three assurance levels

Keep these levels separate when reading any claim in this directory.

| Level | What it means | What this directory establishes |
| --- | --- | --- |
| 1. Formal definitions and mathematical correctness | The definitions are precise and the lemmas about them are machine-checked. | Established for the modelled definitions, in all files. |
| 2. Abstract pipeline correctness | An end-to-end theorem about a Lean model of the pipeline. | Established by `RebarZeroHallucination.rebar_pipeline_grounded`, relative to `IsGroundedOutput`. |
| 3. Deployed implementation correspondence | The running Python/C++/Rust system refines the Lean model. | **Not established.** Only differential tests connect some gates to Python. |

**The Lean proofs do not establish production correspondence.** They prove
properties of an abstract model. A theorem about `runRebarPipeline` says nothing
directly about `core_py/`, `organ/`, `model/`, or the Rust crates until a
refinement or correspondence argument connects the model to that code. The
differential tests in `tests/test_vgd_differential.py` are an executable bridge
for a few gates, not a proof of refinement.

## Files

| File | Contents |
| --- | --- |
| `RebarCqPerformance.lean` | CQ bit-packing arithmetic, Hadamard operation counts, attention-pair counts, and the dependent copy-span grounding verifier. These are analytical cost-model theorems, not measured hardware performance. |
| `RebarVgdOracle.lean` | Executable oracle and proofs for the write-mutation policy, the NLI polarity/year decision layer, and the exact numeric whitelist, with strict batch parsing. The NLI model consumes lexical facts (predicate relation, context overlap, negation cues, year sets) documented at `decideVerify`; it is not a reimplementation of the tokenizer/stemmer. Supports batch differential queries with `lean --run ... --batch`. |
| `RebarReplyGrounding.lean` | The heads and the reply writer: input values are slices of the request, object answers name only detected objects, an accepted reply holds only allowed words and planned values (so no new numbers), and a record change needs a yes. `tests/test_reply_check_lean.py` compares its checker with `organ/internal/reply_check.py`. It does not prove that the chosen evidence answers the question. |
| `RebarZeroHallucination.lean` | Five-head pipeline model: reranking, extractive spans, NLI gate, tool routing, pointer-copy mixing with labelled entries and a generation witness, numeric trie and evidence provenance, quantity-aware symbolic aggregation, and the end-to-end grounding theorem. |
| `RebarPersonalModelPromotion.lean` | Personal handwriting model promotion: a candidate replaces the active model only when its held-back character error is strictly lower and its printed-control error is no worse. `organ/handwriting/promotion.py` is the executable twin; `tests/test_handwriting_promotion_lean.py` differentially checks it. `never_learned`: a line used for judging was never learned from (`held_back` in `personal.py`, tied in `tests/test_handwriting_feature.py`). It does not prove classifier generalization or that the held-back/printed sets represent a real user. |
| `RebarWorked.lean` | Values nobody states: a number worked out from two others, and a text put together from pieces (`exact`, `joined` in `organ/graph/step_head.py`; tied by `tests/test_step_head.py`). Not that the head picked the right ones, nor the rounding of a fraction to a float. |

## Evidence, quantity and generation model

- `Quantity` is `contextId` plus `unit`. The same record is used by
  `NumericMention` (NLI conflict detection), `NumericEvidenceSpan` (archived
  attestation) and `NumericOperand` (aggregation), so a quantity identity is
  never re-invented between the three models.
- `NumericOperand` carries a value, its `Quantity`, and document/span
  coordinates. `NumericProvenance.attestsOperand` checks the span match, and
  `OperandOriginatesFrom` adds archive well-formedness (the document exists and
  the offsets are inside it).
- `evalAgg` is quantity-aware: it returns `none` on `[]` and on operands whose
  quantities differ. The grounding predicate requires `evalAgg op operands =
  some result`, so compatibility and nonemptiness are consequences, not extra
  unchecked side conditions.
- `PointerCopyWitness` carries `D > 0`, the copy weight, the two integer
  distributions, a token label for every entry, and the conservation
  hypotheses; `mixed` is the scaled convex combination. `PointerCopyGenerationWitness`
  carries the emitted token sequences and an `entryOf` mapping, validated by
  `check`.

## What is proved

- **Quantity-aware aggregation.** An accepted aggregation must report exactly
  `evalAgg op operands`, and `evalAgg` only succeeds on a nonempty list whose
  operands all denote the same quantity. The result is determined by the
  operands (`evalAgg_determines`), grounded operands are pairwise compatible
  (`grounded_aggregation_operands_compatible`), and the review's mixed-quantity
  case is rejected (`year_price_aggregation_rejected`). The old loophole (an
  attested operand `2` reported as `999`) is rejected
  (`bogus_aggregation_not_grounded`).
- **No empty aggregation.** `evalAgg op [] = none` for every operator
  (`evalAgg_empty`), so `sum 0` and `count 0` cannot be grounded from an empty
  operand list (`empty_aggregation_not_grounded`) and the pipeline abstains
  (`runRebarPipeline_abstains_on_empty_aggregation`).
- **Numeric provenance.** Attestations carry archive provenance
  (`NumericProvenance`): allowed sequences are span tokens, every span carries a
  quantity identity, and every accepted sequence originates from a document
  identity with offsets inside that document
  (`accepted_tokens_originate_from_archive_text`). Operand attestation implies
  both trie acceptance (`attestsOperand_accepts`) and full operand provenance
  (`attestsOperand_originates`), and provenance in turn implies trie acceptance
  (`originatesFrom_accepts`). There is no independent attested-number list.
- **Pointer-copy generation.** `PointerCopyWitness` requires `0 < D` and labels
  every distribution entry with a token identity. Conservation
  (`pointer_copy_prob_conservation`) gives a non-negative mixture of total mass
  `D * D`; `total_probability_one` proves that mass divided by `D * D` is exactly
  `1`. `PointerCopyGenerationWitness.check_sound` and
  `pointer_copy_generation_sound` connect every token identity in
  `numericTokens` to a labelled entry with positive mixed probability, and the
  pipeline accepts only when the checked witness's emitted list equals the
  reported `numericTokens`.
- **NLI gate.** It rejects polarity contradictions in both directions, requires
  the same quantity identity before treating two numbers as conflicting, and
  applies the year check to affirmative queries only. `RebarVgdOracle.decideVerify`
  models the same decision shape with explicit predicate-relatedness, context,
  and year-set inputs; lexical facts come from deployed helpers.
- **Tool routing.** It requires the same authorization and confirmation
  conditions as `RebarVgdOracle.decideWrite` before executing a mutation
  (`routeTool_mutation_authorized`).
- **End-to-end composition.** `runRebarPipeline` composes all five heads, and
  every accepted output satisfies `IsGroundedOutput`
  (`rebar_pipeline_grounded`).
- **Personal handwriting promotion.** `shouldPromote` uses exact
  cross-multiplication of integer `(errors, total)` scores.  A promoted model
  strictly improves held-back reading (`promotion_improves_heldout`) and does
  not worsen printed control (`promotion_keeps_printed_no_worse`); candidates
  that fail either test are refused (`worse_heldout_refused`,
  `worse_printed_refused`).  The two-part rule is an iff
  (`promotion_iff`).

## Review items and their status

| Item | Status in this model |
| --- | --- |
| A. Aggregation operands lack semantic relationships | Addressed for the model: `NumericOperand` carries `Quantity` (context and unit) plus span provenance, and `evalAgg` rejects incompatible operands (`evalAgg_pairwise_compatible`, `year_price_aggregation_not_grounded`). `Quantity` equality is still input data, not a proof about the world. |
| B. Pointer-copy conservation is not connected to generated tokens | Addressed for the model: `PointerCopyGenerationWitness` plus `pointer_copy_generation_sound` connect emitted token identities to labelled, positive-probability entries, and `0 < D` makes `D * D` a valid denominator (`total_probability_one`). The deployed decoder is still not refined. |
| C. Empty aggregation | Addressed: `evalAgg op [] = none`, so empty aggregation is neither grounded nor accepted (`empty_aggregation_not_grounded`, `runRebarPipeline_abstains_on_empty_aggregation`). |
| D. Keep the stated limitations explicit | Retained: NLI soundness is a contract, `IsGroundedOutput` is not a completeness claim, and there is no deployed-code refinement (see below). |

## What is not proved

- `NliSoundnessContract` is an assumption, not a theorem. Lean proves that
  acceptance plus the contract yields semantic entailment; it cannot prove that
  the neural NLI head's Boolean is sound for real entailment.
- `IsGroundedOutput` is a predicate. Proving an output satisfies it does not
  prove the predicate captures every possible hallucination.
- Aggregation compatibility is identity of `Quantity` records supplied as input
  data. The model does not prove that two equal records denote the same physical
  quantity in the world, nor that units are convertible; it only refuses to
  combine operands whose declared identities differ.
- The generation witness proves that each emitted token identity maps to a
  positively weighted labelled entry of the abstract mixed distribution. It does
  not prove that the deployed decoder samples from that distribution, nor that
  the labels match the deployed vocabulary.
- Numeric provenance assumes each span's offsets and its token list describe the
  same archived text. The tokenizer and the span extractor are a specification
  (`scanNumbers`, `extractSpan`), not the deployed implementations.
- The CQ performance results are consequences of the cost models in that file.
  They say nothing measured about real kernels, latency, bandwidth, or
  quantization error.
- `RebarVgdOracle.decideVerify` is a decision-layer model, not the lexical
  pipeline. It matches the deployed function for unrelated predicates and for
  year-set/subset checks; it over-approximates when a related predicate has
  opposite polarity but the negation does not target the claim (or the claim
  carries a negated state word), and it under-approximates month/day, currency,
  percentage, and other numeric contradictions. `tests/test_vgd_differential.py`
  pins both the matching and the diverging cases.
- `checkNumAllowedExact` is exact membership for a completed numeric string.
  `AllowedNumTrie` is a prefix filter that resets after punctuation, so it can
  accept `"12.34"` when `"12"` and `"34"` are attested; the Lean model does not
  claim to reproduce that state machine.
- No refinement proof connects any Lean model to the deployed code.
- The personal handwriting proof establishes only the comparison rule.  It
  does not establish that the shape features are sufficient, that the
  held-back lines are representative, or that the printed control covers the
  fonts a user will see.

## Verifying

Lean 4 (tested with 4.37.1) from an `elan` installation:

```bash
lean proofs/RebarCqPerformance.lean
lean proofs/RebarVgdOracle.lean
lean proofs/RebarZeroHallucination.lean
lean proofs/RebarPersonalModelPromotion.lean
```

If `lean` is not on `PATH`, use the elan binary directly, for
example `~/.elan/bin/lean proofs/RebarVgdOracle.lean`.

Batch oracle queries:

```bash
printf 'WRITE\ttrue\ttrue\ttrue\ttrue\nVERIFY\tfalse\tfalse\ttrue\ttrue\t2024\t2025\tinsufficient\nNUM\t12|34\t1234\n' |
  lean --run proofs/RebarVgdOracle.lean --batch
```

`VERIFY` takes `evNeg clNeg predicateRelated sameContext evidenceYears claimYears
neuralLabel`; year fields are comma-separated or `none`. Malformed booleans,
labels, or year fields return `ERROR:invalid_query` instead of silently
defaulting.

Differential tests (need the repository virtualenv, `torch`, and for the CQ
kernel test a built `decoder-rs` library):

```bash
.venv/bin/python -m pytest tests/test_vgd_differential.py
```
