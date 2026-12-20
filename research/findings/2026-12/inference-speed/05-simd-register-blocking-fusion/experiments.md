# Experiments

## Test plan
1. Port the 64-key blocked attention loop from the `attr_cost` harness into a standalone decoder-perf prototype and compare against the current path on the real decoder, not just the synthetic block.
2. Price the elementwise kernels with `attr_silu`: shipped divide versus Newton-refined reciprocal. Accept only if end-to-end decode improves beyond run-to-run spread.
3. Check generated assembly for spills (`objdump -d`) after blocking; the Fortran study shows nominal vector width says nothing about achieved speed.
4. Do not pursue AVX-512 kernels on this host. Keep any 512-bit variant behind runtime detection for other machines.

## Lightweight CPU experiment (run in this scan)

Command:

```bash
cd /home/eclipse/Documents/GitHub/rebar/decoder-rs/target/release
taskset -c 0 ./attr_cost
```

Results (hd=32, 64-key block, same layout as the model):

| variant | ns per 64-key block | ns/key |
|---|---|---|
| per-key dot + axpy calls | 7,392.2 | 115.50 |
| fused, registers | 4,713.7 | 73.65 |

Speedup 1.57x. The dot kernel in `kernels_simd.rs` is already four-accumulator, so this number is the remaining headroom on the attention side, not a claim about the matvec path.
