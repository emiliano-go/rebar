# Experiments for 04-latent-tool-context

## Goal
Test whether Rebar can use its deterministic Rust organs through a latent-call interface (call emitted
in hidden stream, organ output mounted as K/V) instead of text/byte concatenation.

## Design
- Arm A: organ output appended as bytes to the context (current-style).
- Arm B: organ output encoded by Rebar and mounted as K/V at full-attention layers (latent context).
- Arm C: B + model-issued latent call (a special byte/head pattern triggers the organ).
- Arm D: C + on-policy preference training for using pages (trust/copy).
- Control E: B with a random page of the same length (measures whether gain is content or extra K/V).
- Metrics: LME EM, BFCL v3 overall, bytes of context, prefill time/turn, TTFT with page cache.

## Procedure
1. Build a small deterministic store (e.g. 1 MB of facts/tool docs) with a 1.2 ms-class inverted index.
2. Implement mounting as a pure function that inserts page K/V before sequence K/V at chosen layers.
3. Train A/B/C with identical data and compute; add D only after C works.
4. Evaluate 8-turn conversations to measure prefill reuse, as zmem does.
5. Sweep page batching: encode pages separately vs together (the 9/30 vs 30/30 effect).

## Controls and leakage checks
- Held-out facts only in the store at eval time; the training corpus must not contain the eval Q/A.
- Verify the organ executes deterministically and that the model cannot write the answer bytes directly into the page (server-side check).
- Random-page control E separates "more K/V" from "right K/V".
- Check that removing the page returns the model to its no-source accuracy, i.e. no leakage into weights.
- Multi-seed, 2-sigma rule.

## Cheap CPU pre-check (feasible now)
The inverted index and the page-encoding bookkeeping are CPU work: build an index over a text corpus,
measure search latency and address hit-rate for paraphrased queries. This validates the deterministic
half of the design without the model. Suggested command:
`python3 index_bench.py --corpus docs.txt --queries queries.txt --report latency,hit@1,hit@5`.

## Expected outcome
If the zmem pattern transfers, C should approach the in-context-text accuracy with 5-10x fewer bytes and
B should already capture most of it; E should show no gain. If C fails, the model cannot learn the call
grammar at 3.08M and Rebar should keep server-issued calls (B) instead.
