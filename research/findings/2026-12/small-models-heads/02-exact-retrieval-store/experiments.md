# Experiments for 02-exact-retrieval-store

## Goal
Decide whether Rebar's long-context/recall budget should go to an explicit archive+replay organ or to
increasing transformer state/context.

## Design
- Arm A: baseline Rebar (no archive).
- Arm B: + deterministic archive organ (write spans, hash addresses, top-R replay), training-free.
- Arm C: B + read-stage adapter trained on <10M tokens.
- Arm D: parameter-matched control (same extra params as C but no archive - e.g. wider MLP/state).
- Metrics: LME EM, BFCL v3 overall, RULER-NIAH-style needle tasks at 4K/16K/64K, tokens/s, archive bytes/token.
- Seeds: >=3; paired bootstrap over questions.

## Procedure
1. Implement archive write/address/replay as a pure function with a fixed span budget (start with W=2 notes/chunk,
   B=64 tokens/note, C=512 chunk, d_rho=16, R in {1,2,4}) - NoteBank's defaults.
2. Sweep R and W; hold all else fixed.
3. Compare C against D to separate "memory content" from "extra parameters".
4. Delete-record test: remove a written record and check the answer no longer cites it (Unwrite-style),
   measuring how often the archive, not the state, is the source.

## Controls and leakage checks
- Write the archive before the question is observed (question-independent writes), as NoteBank does.
- Confirm no eval question text enters the address computation.
- Report per-seed spread; treat <2 sigma as a tie.
- Verify the baseline with the archive disabled is bit-identical to Arm A.

## Cheap CPU pre-check (feasible now)
Hash-address routing can be simulated without a model: take a text corpus, build random-projection
addresses from token windows, and measure recall@R of the correct chunk under distractor growth.
This validates the addressing/indexing budget (d_rho, R) and the O(N_T) match cost before touching the model.
Command sketch: `python3 addr_recall.py --corpus sample.txt --dim 16 --notes 10000`.

## Expected outcome
If the NoteBank pattern transfers, B gives large needle-recall gains at ~zero FLOP cost and C adds
several points on LME; D should not. If B is flat, Rebar's 3.08M backbone features are too weak for
addressing and the organ should use explicit lexical hashing instead.
