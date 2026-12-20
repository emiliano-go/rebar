# Experiments for 10-distillation-transfers-style

## Goal

Test whether byte-clock hidden-state distillation from a larger subword teacher improves Rebar's BPB and downstream reading, and whether any apparent gain survives a format-invariance check.

## Design

Student: Rebar's 3.08M byte model (or the nearest trainable arm). Teacher: one larger subword model available offline.

- Arm C0: CE-only continued training (control).
- Arm C1: byte-clock hidden-state distillation, top-64 PCA, INT4, at UTF-8 boundaries.
- Arm C2: C1 + on-policy student states (student generates, teacher scores those prefixes).
- Arm C3: C2 with student-continuation filtering of teacher targets on the highest-entropy/lowest-KL prefixes.
- Arm C4: contrastive teacher pair (strong vs negatively steered) instead of plain imitation.

Metrics: held-out BPB on a fresh byte split; LME-style reading accuracy and judge scores stratified by question type (factoid vs reasoning); answer length and markdown rate; the markdown-stripping intervention on the judge; battery and BFCL regression suites.

## Procedure

1. Build the byte-aligned teacher targets once, offline, and verify the alignment on a 100-example overlap.
2. Train C0-C4 with matched tokens and compute.
3. Evaluate BPB first, then downstream.
4. Run the judge on 1,000 stratified outputs with >=2 judge families, with and without markdown stripping.
5. If a downstream gain disappears when markdown is stripped or is equally large on factoid questions, record it as a format gain.

## Controls and leakage

- Same teacher layer budget and same target storage across distillation arms.
- No test question in the training data; split by document.
- Report the student's parameter count and the teacher's; do not compare across different students.
- BPB on a zero-overlap byte split (the 32-byte zero-overlap split in 2611.39489 is the model).
- Judge prompts fixed before seeing the outputs; both judges' raw scores reported.

## Cheap CPU pre-check

Compute the byte-boundary overlap statistics between the teacher tokenizer and Rebar's byte stream on a sample document: what fraction of teacher tokens end inside multi-byte characters, and how many teacher boundaries fall on Rebar positions? This is a few lines with `tokenizers` and decides whether byte-clock alignment is clean before any training.

## Expected outcome

C1 should lower BPB versus C0 if the teacher is useful at all. Whether that reaches downstream accuracy is open at 3M. C2/C3 should add little over C1 if on-policy mismatch is small. C4 is the most speculative. A null on downstream with a BPB gain would say the 3M student can absorb the target representation but not use it, which is itself a useful result.
