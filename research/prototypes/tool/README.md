# Tool-calling prototypes

Two standalone Cargo projects, std-only (no external crates, offline build),
deterministic seeded benchmarks. They are research prototypes: they do not
import or modify Rebar code.

```
wccp/   witness-carrying call plans: exact multiset + dependency DAG + argument
        provenance; certify before executing.  10 unit tests.
ssr/    speculative state replay: simulate a whole turn, commit atomically or
        roll back.  5 unit tests.
```

Run:

```
cd wccp && cargo test --offline && cargo run --release --offline --bin wccp-bench
cd ssr  && cargo test --offline && cargo run --release --offline --bin ssr-bench
```

## Measured (this session, seed fixed in each binary)

WCCP, 1,000 tasks, retry budget 6, same candidate stream per arm:

| metric | execute-then-retry | certify-then-execute |
|---|---|---|
| task successes | 741 | 789 |
| calls executed | 8,196 | 2,357 |
| invalid calls executed | 461 | 0 |
| unconfirmed destructive calls | 151 | 0 |

SSR, 1,000 tasks x 12 candidate plans:

| metric | eager autocommit | transactional |
|---|---|---|
| task successes | 265 | 416 |
| orphan records left | 9,549 | 2,150 |
| batches that failed and leaked | 6,983 | 0 |
| balance drift | 88,200 | 69,420 |

Both benchmarks use synthetic worlds with an explicit oracle; they measure the
commit/check policy, not model quality, and are not BFCL scores.
