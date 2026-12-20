# Experiments - Recoverable forgetting

## E1 (executed, CPU) - in-state retention vs recoverable recall

Setup: a bounded state of capacity 20 items fed a stream of 200 facts, with a
verbatim shelf holding every fact. Measure (a) fraction of stream facts still in
state at the end, (b) fraction recoverable from the shelf.

Result: in-state retention 0.100; recoverable recall 1.000.

Interpretation: a bounded state loses 90% of the stream, but nothing is lost if the
record is kept and readable. Any claim about "memory capacity" must say which of
the two numbers it means.

Decision rule: report both, and report the cost of a re-read (tokens, latency).

## E2 (executed, CPU) - collapse detection by rank

- Simulate a fast-weight memory as a rank-r matrix updated by outer products with
  a decaying forgetting factor. Add a gate that shrinks the novel direction over
  time (a collapse-inducing policy).
- Log prediction loss, write norm, and effective rank every 50 writes.
- Expected result (2612.29065): loss stays flat while effective rank falls; the
  number of distinct key-value pairs recoverable falls with it.
- Decision rule: a flat loss with a falling rank is a failure, not a plateau.

## E3 (plan) - retire policy ablation

- Compare append-only memory, LRU eviction, and a judge-driven write/revise/retire
  policy at matched token budget on LME multi-session items.
- Report accuracy and store size; the comparison is only valid at matched budget.
