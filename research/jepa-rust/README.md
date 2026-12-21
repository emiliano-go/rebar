# jepa-rust

Dependency-free Rust prototype for the JEPA organ study. See `REPORT.md` for results and
`PREREGISTRATION.md` for the fixed decision rule.

## Reproduce

```bash
export TMPDIR=/data/agent-work/tmp
export CARGO_TARGET_DIR=/data/agent-work/tmp/jepa-rust-target
cargo test
cargo build --release

# 5 arms x 3 seeds
BIN=$CARGO_TARGET_DIR/release/jepa_experiment
mkdir -p results
for arm in ar jepa ar_jepa jepa_nosig ar_ctrl; do
  for seed in 1234 1235 1236; do
    $BIN --arm $arm --seed $seed --out results >/dev/null &
  done
done
wait
$BIN --aggregate results
```

Data: `../jepa/data/val.jsonl` is tracked in the repo; `../jepa/data/train.jsonl` is the
seed-20261215 build described in `../jepa/data/README.md` and is gitignored, so copy it from the
main checkout (or rebuild it) before running. The binary accepts `--train` and `--val` overrides.

## Layout

- `src/model.rs`: byte encoder (causal conv + MLP blocks, RMSNorm), predictor, AR head,
  Epps-Pulley SIGReg, hand-written backprop, component gradient unit tests.
- `src/experiment.rs`: arms, training loop, EMA target, frozen-encoder probes.
- `src/probe.rs`: closed-form ridge probe, recall@k, pair R@1, participation ratio.
- `src/optim.rs`: Adam, global grad clipping, EMA.
- `src/data.rs`: minimal JSONL reader for the intent corpus.
- `src/rng.rs`: deterministic xorshift64* RNG.
- `tests/checks.rs`: numerical/parity checks.
