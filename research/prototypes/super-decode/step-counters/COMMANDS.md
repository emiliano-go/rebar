# Exact commands for the test agent (5213eb29)

Worktree: the merged serving branch `impl/serving-unified-rows` (commit 53a4337c), not product `main`.

1. Copy `step_counters.py` into the test worktree's serving loop directory (or add it to `PYTHONPATH`).
2. Insert the timer at the top of the per-step loop in the decode_many path:
   - `with StepTimer(rows_dec=n_dec, rows_pf=n_pf) as st:`
   - wrap the decoder forward in `with st.seg("kernel"):`
   - wrap the Python hook/sampling/grammar mask in `with st.seg("py"):`
   - wrap KV append/gather/prefix restore in `with st.seg("kv"):`
   - wrap the wait before the step in `with st.seg("queue"):`
3. Run the matrix (3 repeats each):
   ```
   for n in 8 24 64; do for r in 1 2 3; do
     RB_STEP_COUNTERS=1 RB_STEP_COUNTERS_OUT=steps-n$n-r$r.jsonl \
       python serving_bench.py --sessions $n --cap 64 --seconds 8
   done; done
   ```
4. Aggregate each file: `python step_counters.py steps-n64-r1.jsonl`.
5. Report the segment shares and which pre-registered rule fired.

Expected (finding 36): Python >=3 ms, KV >=2 ms, prefill >=2 ms at cap64; if they sum to <4 ms, the step is kernel-bound (>=78%).
