# REBAR proofs

Lean 4 formalizations of REBAR's grounding, abstention, and gate invariants.
The files are self-contained (`Init` only, no Mathlib) and contain no `sorry`
or `axiom`.

## Assurance levels

| Level | What it means | What this directory establishes |
| --- | --- | --- |
| 1. Formal definitions and mathematical correctness | The definitions are precise and the lemmas about them are machine-checked. | Established for every kept definition. |
| 2. Deployed implementation correspondence | The running Python function refines the Lean definition. | Differential tests tie the kept gates listed below to live Python functions on randomized inputs. This is executable testing, not a refinement proof. |

The old five-head end-to-end model, pointer-copy distribution/trie model,
numeric provenance model, symbolic aggregation model, and CQ cost-model sections
were removed (see the ledger below). Nothing in this directory now claims an
end-to-end theorem about `runRebarPipeline`, and the removed model definitions
are not used by production.

## Files

| File | Contents and tie test |
| --- | --- |
| `RebarCqPerformance.lean` | Copy-span verifier only: `slice`, `EvidenceSpan`, `ExtractedCandidate`, `accepts`, `verify`, `PipelineResult`, `runPipeline`. `tests/test_cq_performance_lean.py` compares `verify` with `organ.non_generative_pipeline.CopyGroundingVerifier.verify`. |
| `RebarVgdOracle.lean` | Executable oracle for write-mutation policy, the NLI polarity/year decision layer, the exact numeric whitelist, and strict batch parsing. `tests/test_vgd_differential.py` compares it with `core_py/handle_exec_parts/route.py`, `core_py/shared.py`, live NLI helpers, and `organ/pointer_copy_runtime.py`. |
| `RebarZeroHallucination.lean` | Four kept gates: reranking, extractive span slicing, NLI polarity/year, and write routing. `tests/test_zero_hallucination_lean.py` compares them with `LexicalReranker.rerank`, `organ.grounded.quote.reply`, the live NLI helpers, `_is_conditional_write`, and `pure_confirm`. |
| `RebarReplyGrounding.lean` | The heads and the reply writer: input values are slices of the request, object answers name only detected objects, an accepted reply holds only allowed words and planned values (so no new numbers), and a record change needs a yes. `tests/test_reply_check_lean.py` compares its checker with `organ/internal/reply_check.py`. It does not prove that the chosen evidence answers the question. |
| `RebarZeroHallucination.lean` | Five-head pipeline model: reranking, extractive spans, NLI gate, tool routing, pointer-copy mixing with labelled entries and a generation witness, numeric trie and evidence provenance, quantity-aware symbolic aggregation, and the end-to-end grounding theorem. |
| `RebarPersonalModelPromotion.lean` | Personal handwriting model promotion: a candidate replaces the active model only when its held-back character error is strictly lower and its printed-control error is no worse. `organ/handwriting/promotion.py` is the executable twin; `tests/test_handwriting_promotion_lean.py` differentially checks it. `never_learned`: a line used for judging was never learned from (`held_back` in `personal.py`, tied in `tests/test_handwriting_feature.py`). It does not prove classifier generalization or that the held-back/printed sets represent a real user. |
| `RebarWorked.lean` | Values nobody states: a number worked out from two others, and a text put together from pieces (`exact`, `joined` in `organ/graph/step_head.py`; tied by `tests/test_step_head.py`). Not that the head picked the right ones, nor the rounding of a fraction to a float. |
| `RebarGroundedQuote.lean` | Source-only reply construction. `tests/test_grounded_quote_lean.py` compares `accept` with `organ.grounded.quote.accept`. |

## Definition ledger

Every definition in the three files named by issue 3 is listed with either its
live Python counterpart and tie test, or as removed from the proof.

### RebarZeroHallucination.lean (originally 58 definitions, 65 theorems)

Kept: 21 definitions, 14 theorems.

| Definition | Python function / disposition | Status |
| --- | --- | --- |
| `EvidenceItem` | `organ.non_generative_pipeline.EvidenceSpan` (id/text analogue) | tied |
| `insertByScore` | helper for `rerank`; ordering checked against `LexicalReranker.rerank` | tied (helper) |
| `sortByScore` | helper for `rerank`; ordering checked against `LexicalReranker.rerank` | tied (helper) |
| `rerank` | `LexicalReranker.rerank` | tied |
| `extractSpan` | source slice returned by `organ.grounded.quote.reply` | tied |
| `IsExactSubstringAt` | predicate for the `extractSpan` slice | tied (predicate) |
| `QueryPolarity` | NLI claim polarity derived by the live NLI helpers | tied |
| `EvidencePolarity` | NLI evidence polarity derived by the live NLI helpers | tied |
| `QueryPolarity.isNegated` | live polarity branch in `verify_nli_deterministic_override` | tied |
| `EvidencePolarity.isNegated` | live evidence polarity branch | tied |
| `polarityContradicts` | live symmetric negation rule | tied |
| `NliVerdict` | accepted/rejected mapping of the live NLI label | tied |
| `hasYearMismatch` | live year-mismatch branch | tied |
| `NliGateInput` | inputs derived from live lexical facts | tied |
| `nliGate` | `verify_nli_deterministic_override` accepted/not accepted | tied |
| `ToolAction` | read-only vs mutating action in write routing | tied |
| `ToolAction.isMutating` | `_WRITE_ACTIONS` membership for edits | tied |
| `RouteDecision` | execute vs abstain decision | tied |
| `RouteDecision.executesMutation` | mutation guard outcome | tied |
| `RoutingInput` | conditional, margin, permission, confirmation inputs | tied |
| `routeTool` | `_is_conditional_write`, `pure_confirm`, and the live gate order | tied |
| `Quantity` | no live record | removed |
| `NumericMention` | no live record | removed |
| `hasConflictingMentions` | no live function with this shape | removed |
| `NliSoundnessContract` | no live record | removed |
| `intSum` | removed with pointer-copy model | removed |
| `pointerCopyMix` | removed with pointer-copy model | removed |
| `PointerCopyWitness` | removed with pointer-copy model | removed |
| `PointerCopyWitness.mixed` | removed with pointer-copy model | removed |
| `PointerCopyWitness.labelAt` | removed with pointer-copy model | removed |
| `PointerCopyWitness.emits` | removed with pointer-copy model | removed |
| `PointerCopyGenerationWitness` | removed with pointer-copy model | removed |
| `PointerCopyGenerationWitness.check` | removed with pointer-copy model | removed |
| `AllowedNumTrie` | model file `model/pointer_copy_gen_head.py` was deleted | removed |
| `AllowedNumTrie.empty` | removed with trie | removed |
| `lookupChild` | removed with trie | removed |
| `AllowedNumTrie.insert` | removed with trie | removed |
| `AllowedNumTrie.accepts` | removed with trie | removed |
| `AllowedNumTrie.build` | removed with trie | removed |
| `isDigit` | removed with trie/provenance model | removed |
| `digitVal` | removed with trie/provenance model | removed |
| `scanNumbers` | removed with trie/provenance model | removed |
| `NumericEvidenceSpan` | no live record | removed |
| `NumericEvidenceSpan.WellFormedIn` | no live function | removed |
| `NumericProvenance` | no live record | removed |
| `NumericProvenance.attested` | no live record | removed |
| `OriginatesFrom` | no live function | removed |
| `NumericOperand` | no live record | removed |
| `OperandAttestedBy` | no live function | removed |
| `OperandOriginatesFrom` | no live function | removed |
| `NumericProvenance.attestsOperand` | no live function | removed |
| `SymbolicAggOp` | removed with abstract aggregation model | removed |
| `AggregationCompatible` | removed with abstract aggregation model | removed |
| `evalAgg` | removed; production has `aggregate_over_spans` with different input shape | removed |
| `RebarOutput` | removed with end-to-end model | removed |
| `PipelineStatus` | removed with end-to-end model | removed |
| `IsGroundedOutput` | removed with end-to-end model | removed |
| `runRebarPipeline` | removed with end-to-end model | removed |

Removed theorems (51 of 65): `hasConflictingMentions_of_same_context`,
`hasConflictingMentions_iff`, `hasConflictingMentions_pair_different_context`,
`year_and_price_do_not_conflict`, `same_context_different_unit_do_not_conflict`,
`accepted_implies_polarity_guard`, `accepted_implies_year_guard`,
`accepted_implies_no_conflict`, `conflicting_mentions_abstain`,
`accepted_implies_contract_conclusion`,
and all theorems named for `pointerCopyMix`, `intSum`, `PointerCopyWitness`,
`PointerCopyGenerationWitness`, `AllowedNumTrie`, `accepts`, provenance,
`evalAgg`, and `runRebarPipeline`: specifically `pointerCopyMix_nonneg`,
`intSum_pointerCopyMix`, `pointerCopyMix_length`,
`pointer_copy_prob_conservation`, `PointerCopyWitness.conserves`,
`PointerCopyWitness.denominator_pos`, `PointerCopyWitness.denominator_ne_zero`,
`PointerCopyWitness.mixed_length`, `PointerCopyWitness.labelAt_mem`,
`PointerCopyWitness.total_probability_one`,
`PointerCopyGenerationWitness.check_sound`, `pointer_copy_generation_sound`,
`accepts_empty`, `lookupChild_insertChild_eq`, `lookupChild_insertChild_ne`,
`accepts_insert_iff`, `allowed_num_trie_zero_numeric_hallucination`,
`accepted_tokens_originate_from_archive`,
`accepted_tokens_originate_from_archive_text`, `attestsOperand_iff`,
`attestsOperand_originates`, `accepts_build_of_mem`, `attestsOperand_accepts`,
`originatesFrom_accepts`, `evalAgg_empty`, `evalAgg_determines`,
`evalAgg_some_nonempty`, `evalAgg_some_compatible`,
`evalAgg_pairwise_compatible`, `evalAgg_none_of_incompatible`, `evalAgg_sum`,
`evalAgg_count`, `year_price_aggregation_rejected`, `aggregation_result_unique`,
`grounded_aggregation_operands_compatible`,
`grounded_aggregation_operand_trie_accepted`, `rebar_pipeline_grounded`,
`runRebarPipeline_abstains_on_empty_aggregation`,
`bogus_aggregation_not_grounded`, `empty_aggregation_not_grounded`,
`year_price_aggregation_not_grounded`.

### RebarCqPerformance.lean (originally 34 definitions, 42 theorems)

Kept: 7 definitions, 7 theorems.  Removed: 27 definitions, 35 theorems.

| Definition | Python function / disposition | Status |
| --- | --- | --- |
| `slice` | `organ.grounded.quote.reply` source slice | tied |
| `EvidenceSpan` | `organ.non_generative_pipeline.EvidenceSpan` | tied |
| `ExtractedCandidate` | `organ.non_generative_pipeline.ExtractedCandidate` | tied |
| `accepts` | `CopyGroundingVerifier.verify` copy/range predicate | tied |
| `verify` | `CopyGroundingVerifier.verify` accepted boolean | tied |
| `PipelineResult` | `VerificationVerdict.accepted` outcome | tied |
| `runPipeline` | `CopyGroundingVerifier.verify` gate | tied |
| `groupSize` | production CQ constants live in Rust `decoder-rs/src/cq.rs`; no Python function | removed |
| `fp16NormBytes` | FP16 norm storage is separate in Rust; no Python function | removed |
| `fp32WeightBytes` | no Python function | removed |
| `fp32GroupBytes` | no Python function | removed |
| `cqGroupBytes` | packed count + norm; Rust `packed_group_bytes` excludes norm | removed |
| `cqGroupBits` | no Python function | removed |
| `cq2GroupBytes` | no Python function | removed |
| `cq3GroupBytes` | no Python function | removed |
| `cq4GroupBytes` | no Python function | removed |
| `cqTotalBytes` | no Python function | removed |
| `fp32TotalBytes` | no Python function | removed |
| `sumN` | proof helper for removed cost section | removed |
| `dot` | proof helper for removed Hadamard section | removed |
| `matvec` | proof helper for removed Hadamard section | removed |
| `IsSymmetric` | proof helper for removed Hadamard section | removed |
| `weightSideHadamardOps` | no Python function | removed |
| `activationSideHadamardOps` | no Python function | removed |
| `discriminativeCost` | no Python function | removed |
| `autoregressiveCost` | no Python function | removed |
| `localWindowSize` | model-only constant; live Rust reads configurable `local_window` | removed |
| `globalEvery` | model-only constant; live Rust reads configurable `global_every` | removed |
| `localAttentionPairs` | no Python function; analytic approximation only | removed |
| `globalAttentionPairs` | no Python function | removed |
| `countGlobalLayers` | formula disagreed with live Rust schedule | removed |
| `countLocalLayers` | formula disagreed with live Rust schedule | removed |
| `alternatingAttentionPairs` | no Python function | removed |
| `allGlobalAttentionPairs` | no Python function | removed |

Removed theorems (35 of 42): `cq2_group_bytes_eq`, `cq3_group_bytes_eq`,
`cq4_group_bytes_eq`, `fp32_group_bytes_eq`, `cq2_group_bits_eq`,
`cq3_group_bits_eq`, `cq4_group_bits_eq`, `cq2_effective_bpw_exact`,
`cq3_effective_bpw_exact`, `cq4_effective_bpw_exact`,
`cq2_compression_gt_15x`, `cq3_compression_gt_10x`,
`cq4_compression_gt_7x`, `cq4_compression_gt_7_7x`,
`cq2_total_compression_gt_15x`, `cq3_total_compression_gt_10x`,
`cq4_total_compression_gt_7_7x`, `cq_footprint_monotonicity`,
`cq_footprint_strict_monotonicity`, `dot_matvec_symmetric`,
`hadamard_activation_side_savings`, `hadamard_activation_side_strict_lt`,
`hadamard_savings_M768`, `hadamard_savings_M2048`,
`hadamard_speedup_factor_M768`, `hadamard_speedup_factor_M2048`,
`discriminative_savings_exact`, `discriminative_lt_autoregressive`,
`local_attention_lt_global`, `modernbert_local_lt_global`,
`local_plus_global_layers`, `countGlobalLayers_eq_div`,
`countLocalLayers_eq_sub_div`, `at_least_two_thirds_local_layers`,
`alternating_attention_lt_all_global`.

### RebarVgdOracle.lean (originally 15 definitions, 17 theorems)

All 15 definitions and all 17 theorems are kept and tied.

| Definition | Python function / disposition | Status |
| --- | --- | --- |
| `WriteDecision` | decision labels from `route.py` and `pure_confirm` | tied |
| `WriteDecision.toString` | batch output strings | tied |
| `decideWrite` | tested against `_is_conditional_write`, permission, confirmation | tied |
| `NliLabel` | labels returned by `verify_nli_deterministic_override` | tied |
| `NliLabel.toString` | batch output strings | tied |
| `NliLabel.parse?` | strict batch label parsing | tied |
| `memNat` | helper for year-set subset | tied (helper via `decideVerify`) |
| `ListSubset` | year-set subset in `decideVerify` and live NLI year rule | tied |
| `decideVerify` | `verify_nli_deterministic_override` decision layer | tied |
| `checkNumAllowedExact` | `organ.pointer_copy_runtime.check_num_allowed_exact` | tied |
| `parseBool?` | strict batch bool parsing | tied |
| `parseYearsAux` | strict batch year parsing | tied |
| `parseYears?` | strict batch year parsing | tied |
| `evalLine` | batch dispatch and error reporting | tied |
| `main` | `lean --run ... --batch` entry point | tied (entry) |

## Recorded differences and fixes

- **CQ attention schedule.** The removed model counted global layers as
  `(idx + 1) % 3 = 0` (`floor(n/3)`), while `decoder-rs/src/cq_encoder.rs` uses
  `layer_idx % global_every == 0` with configurable `global_every`
  (`ceil(n/global_every)` for layers 0..n-1). Input `n=4, global_every=3`:
  production has global layers 0 and 3 (2), model had 1. The model section was
  removed rather than left as a false claim. The production schedule itself is
  not tied by a Lean proof.
- **CQ bytes.** The removed model added FP16 norm bytes per group
  (`cq2GroupBytes = 34`), while `decoder-rs/src/cq.rs` stores
  `CqBits::packed_group_bytes` as 32/48/64 bytes and keeps norms in a separate
  `Vec<u16>`. No Python function exposes these counts, so the section was removed.
- **Copy-span reversed range.** Before the tie test,
  `CopyGroundingVerifier.verify` accepted a reversed range with empty candidate
  text (`char_start=3, char_end=1, text=""`) because Python slicing returned
  `""`. That violated the Lean `spanStart ≤ spanEnd` bound. The production
  function now rejects out-of-range and reversed offsets before slicing
  (`organ/non_generative_pipeline.py:1084-1091`); `tests/test_cq_performance_lean.py`
  covers accepted, out-of-range and mismatch cases.
- **AllowedNumTrie.** The trie and `model/pointer_copy_gen_head.py` were removed
  from the repository; only exact numeric membership remains in
  `organ/pointer_copy_runtime.py`, tied by the VGD test.
- **NLI decision layer.** `RebarVgdOracle.decideVerify` and
  `RebarZeroHallucination.nliGate` model the polarity/year decision layer, not
  the full lexical pipeline. They do not model month/day, currency, percentage,
  or other numeric contradictions; `tests/test_vgd_differential.py` uses the
  live override on matching predicate/year cases and pins its outputs.

## Mutation checks

Each tie test was broken by changing one production Python line, observing the
test fail, and restoring the line:

| Test | Mutated line | What failed | Restored |
| --- | --- | --- | --- |
| `tests/test_vgd_differential.py` | `core_py/handle_exec_parts/route.py:18` replaced with `return False` | conditional-write assertion/Lean write differential | yes |
| `tests/test_zero_hallucination_lean.py` | `organ/non_generative_pipeline.py:992` changed `reverse=True` to `False` | rerank ordering differed from Lean | yes |
| `tests/test_cq_performance_lean.py` | `organ/non_generative_pipeline.py:1089` changed copy comparison `==` to `!=` | accepted/rejected bits inverted | yes |

## What is not proved

- The NLI decision layer only checks the facts listed above; it cannot prove
  that the neural NLI model's label is semantically true. No neural soundness
  contract remains in the files after the removed sections.
- `IsGroundedOutput` and the end-to-end `runRebarPipeline` theorem no longer
  exist. There is no end-to-end Lean claim about a deployed pipeline.
- The CQ cost models and the CQ/Rust attention schedule are not tied by Lean.
  Their production code is outside the kept proofs.
- `RebarVgdOracle.decideVerify` is a decision-layer model, not the lexical
  pipeline. It matches the deployed function for the generated polarity/year
  cases; numeric/date contradictions outside years are covered by neither
  model theorem.
- `checkNumAllowedExact` is exact membership for a completed numeric string.
  `organ.pointer_copy_runtime.check_num_allowed_exact` applies the same idea to
  generated numeric spans; the test covers exact, mismatch, and decimal cases.
- No refinement proof connects any Lean model to the deployed code. The tie
  tests are randomized executable checks, not formal refinement.
- The personal handwriting proof establishes only the comparison rule. It does
  not establish that shape features are sufficient, that held-back lines are
  representative, or that the printed control covers a user's fonts.

## Verifying

Lean 4 (tested with 4.37.1) from an `elan` installation:

```bash
lean proofs/RebarCqPerformance.lean
lean proofs/RebarVgdOracle.lean
lean proofs/RebarZeroHallucination.lean
lean proofs/RebarPersonalModelPromotion.lean
```

If `lean` is not on `PATH`, use the elan binary directly, for example
`~/.elan/bin/lean proofs/RebarVgdOracle.lean`.

Tie tests (need the repository virtualenv; each runs in under one minute):

```bash
.venv/bin/python -m pytest tests/test_vgd_differential.py \
  tests/test_zero_hallucination_lean.py tests/test_cq_performance_lean.py
```

The VGD test carries a preceding batch oracle that can also be driven directly:

```bash
printf 'WRITE\ttrue\ttrue\ttrue\ttrue\nVERIFY\tfalse\tfalse\ttrue\ttrue\t2024\t2025\tinsufficient\nNUM\t12|34\t1234\n' |
  lean --run proofs/RebarVgdOracle.lean --batch
```

`VERIFY` takes `evNeg clNeg predicateRelated sameContext evidenceYears claimYears
neuralLabel`; year fields are comma-separated or `none`. Malformed booleans,
labels, or year fields return `ERROR:invalid_query` instead of silently
defaulting. The Zero and CQ tests compile their proof to a temporary `.olean`
and drive an imported Lean harness, so they need no `--batch` mode in those files.
