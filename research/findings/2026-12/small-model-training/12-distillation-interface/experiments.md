# Experiments for 12-distillation-interface

## Goal
Test whether interface alignment recovers distillation gains into Rebar's 3M byte student, and whether backward-verified synthetic data beats forward-generated data.

## Design
- Factor: target alignment `A in {naive decode-encode, byte-clock marginalization, end-of-token exact, dual-head}`.
- Factor: data direction `D in {forward from partial input, backward from verified answer}`.
- Fixed: teacher, student, data budget (bytes or generation tokens), seeds (>=3).
- Primary: LME EM/F1 (official) and BFCL overall for tool-call distillation.
- Secondary: validation BPB, student-teacher agreement on held-out bytes.

## Procedure
1. Produce teacher targets on the same byte ranges under each alignment rule.
2. Distill four students (A x D), 3 seeds, same data order.
3. Evaluate on the official harnesses and on a byte-level agreement metric.
4. Sweep the generation budget (e.g., 4 budgets) to check the marginal-value claim.

## Controls and leakage checks
- Same teacher checkpoint and same prompts for all alignments.
- The teacher must never see the evaluation items.
- Report student accuracy with and without the teacher's top-k truncation.
- For backward data, verify the final answer is correct before peeling; otherwise the direction is confounded with label quality.

## Cheap CPU pre-check (feasible now)
A bookkeeping check on token/byte alignment: take a tokenized teacher corpus and a byte stream, apply each
alignment rule, and measure how many teacher target positions map to a unique byte position (ambiguous
alignments must be dropped or marginalized). This is a pure string-processing script; it predicts which
rules lose the most supervision before any training. (Not run here.)

## Expected outcome
Byte-clock/exact alignment should beat naive decode-encode, and backward-verified data should beat forward
at equal budget on multi-step tool calls. A null would say 3M capacity, not data alignment, is the binding
constraint - still useful, because it would redirect effort to the harness (finding 10).
