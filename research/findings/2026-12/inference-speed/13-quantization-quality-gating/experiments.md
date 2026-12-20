# Experiments

## Test plan
1. Run the decoder test and the suites with f16 on and off: `python tool_system/decoder_rs_test.py` and `python run_suites.py`. Record pass counts, not just pass/fail.
2. Add a margin report to the decode trace: for each picked byte, the top-1 minus top-2 logit. Compare f16 against f32 distributions (min, p1, median). A collapsed p1 margin is the early warning.
3. For an int8 prototype, calibrate scales on a held-out slice of Rebar prompts and report max relative logit error plus the number of flipped argmax decisions on a second slice. Reject if any decision flips.
4. Verify the deployed kernel's rounding against a scalar reference before trusting any evaluation, following the bit-exact requantization result.

## Lightweight CPU experiment (not run in this scan)
The f16 throughput side is already measured in finding 01 (1.25-1.52x decode). The quality side needs the battery, which is a longer run than this scan's microbenchmarks; no quality number is claimed here.
