# Proof obligations - super-memory

No Lean toolchain is installed in this environment, so no proof was compiled.
This file records the invariants that would be worth formalizing if one were.

1. **Admission monotonicity.** For a fixed record set, adding a gate can only
   shrink the admitted set: `admit(G1 ∧ G2) ⊆ admit(G1)`. Consequence: coverage
   is non-increasing in the number of gates, while precision is not necessarily
   increasing when gate labels are noisy.
2. **Abstention dominance.** If a fallback answer is chosen only when every gate
   rejects, then selective accuracy of the abstaining policy is at least the
   accuracy of the fallback policy on the answered subset, provided the fallback
   draws from the same pool. This is the formal version of the simulation's
   `.442` fallback vs `.895` abstain result.
3. **Aspect information loss.** If a writer maps `(value, aspect, interval)` to
   `(value, ingest_time)` by a function that ignores aspect and interval, then no
   reader can recover duration or aspect for all inputs: the map is not
   injective. This is the trivial but useful statement behind Lapse.
4. **Clock soundness.** A plan is sound only if every operator's declared clock
   is available on every input record and no operator reads a clock later than
   consumer time. Wrong-clock reads are a type error, not a ranking error.
5. **Plan certificate soundness.** If the executor returns `satisfied` for a
   demand, then there exists an evidence set in the index that supports that
   demand; if it returns `missing`, no such set exists. The second direction
   requires a completeness assumption on the index.
6. **Qualified-answer admissibility.** A qualified answer is admissible only if
   every alternative in its conflict set is supported by at least one record and
   the primary is not dominated by an alternative on both authority and
   currency.
