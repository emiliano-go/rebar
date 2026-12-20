# 01 - WCCP: witness-carrying call plans

**Status:** Rust prototype `research/prototypes/tool/wccp` (10 tests, deterministic
benchmark); Lean checker/scheduler proofs in `research/proofs/tool/CallMultiset.lean`
and `Scheduling.lean`.

## Claim

A tool-calling turn should be emitted as a *certificate*, not a list: the exact
call multiset, a dependency partial order, and a provenance witness for every
argument. A deterministic checker validates the certificate before any call
runs, so count errors, forward references and ungrounded arguments become
pre-execution rejections instead of post-hoc BFCL failures.

## Novelty vs prior work

- **CGAP [2610.41040]** plans abstractly in PDDL and requires cited argument
  sources, but plans one call at a time and has no multiset or parallel-width
  object; WCCP makes the whole turn a multiset + DAG and returns a certificate
  with batches.
- **StateAlign [2611.16304]** and **StateForge [2611.38108]** use state for
  training/reward; WCCP uses it as an inference-time *checker* that needs no
  model change.
- **CAREFUL-Bench [2611.02978]** and **Prefix Executability [2610.40444]** score
  calls after the fact; WCCP rejects before the side effect.
- **SpaDAG [2612.09018]** checks node contracts at boundaries, but its graph is a
  task decomposition, not a multiset of tool instances with per-argument
  witnesses.
- **SchemaShield-Lite [2610.23342]** repairs a call after an interface error;
  WCCP prevents the class of errors that are visible in the plan itself.
- Prior local finding `breakthrough-bfcl/04` measured that BFCL parallel is an
  exact-count multiset problem; WCCP turns that measurement into a plan object
  and a checker.

The individual ingredients exist in the corpus; the combination - multiset
exactness + dependency levels + argument witnesses + a machine-checkable
certificate returned before execution - is the novel system.

## Mechanism

A plan is `(calls, deps)` with `calls[i].args[k] = (value, source)`:

- `Source::User {start,end}`: the value must be exactly `utterance[start..end]`.
- `Source::Observation {call, field}`: `call < i`, `field` is in that tool's
  output schema, and `call` must reach `i` in the dependency DAG.
- `Source::Constant` / `Source::Default` (default only on optional params).

`certify(task, plan)` checks, in order:

1. **Exact multiset**: `count(tool, calls) == required[tool]` for every
   requirement, and no tool outside the requirements appears.
2. **Dependency well-formedness**: indices in range, no self loops, acyclic
   (Kahn). The certificate carries the levelisation: every call in batch `b`
   depends only on batches `< b`, so the batch is safely parallel.
3. **Call schema**: required params present, no unknown params, types match.
4. **Witnesses**: user spans in range *and* equal to the bound value;
   observation fields resolvable from an earlier call or the prior-turn
   ledger; dependency reachability for observation-sourced arguments.
5. **Effect safety**: a destructive call must carry explicit confirmation.

The checker is monotone in plan structure: each check is independent, so the
returned error list is complete, not first-error only.

## Falsifiable predictions

| # | Prediction | Measurement |
|---|---|---|
| P1 | On the parallel categories, certified plans have zero count errors | inject plans with +/-1 call; checker must reject 100% |
| P2 | Wrong-argument rate drops by >= 50% relative to an uncertified emitter | argument exact-match on a BFCL-style dev set |
| P3 | Checker cost is < 1 ms per turn at 3M-model scale (CPU) | criterion bench on plans with 32 calls |
| P4 | Rejecting unprovenanced calls does not reduce success on items whose gold uses only user-span, constant or observation values | paired task success |

P1 is proved structurally in Lean; P2-P4 are not yet measured on real BFCL
output.

## Expected BFCL / LME effects

BFCL v3 aggregation is `mean(non_live, live, multi_turn)`. Parallel and
parallel_multiple are 2 of 5 non-live categories: +10 pp on both is +4 pp
non_live = +1.33 pp overall. The same certificate applies to multi-call turns in
multi-turn categories: if it lifts multi-turn parallel-turn success by 10 pp and
multi-turn is a third, that is another +3.3 pp overall. Estimate: **+1.5 to +4.5
pp overall**, concentrated in parallel and multi-turn. LME: no direct effect;
the argument ledger could help multi-session state by +0.3 to +1.0 EM, unmeasured.

## Risks

- **Over-rejection**: a legitimate computed value has no witness source; the
  plan must then carry a `Computed` source naming its inputs, or the model is
  forced to ask. This is the main recall risk (see synthesis section 7).
- The model may emit a plausible witness that does not match its own intended
  call; the checker then certifies a semantically wrong plan. WCCP checks
  grounding, not intent.
- Extra output tokens for the header; at a 3M byte-level model this may cost
  more than it saves.
- Certificate correctness depends on the registry's output-field declarations;
  wrong declarations make the checker wrong (the misspecified-verifier failure
  mode [2609.40027]).

## Prototype result (deterministic, seed 42)

1,000 synthetic tasks, budget 6, same candidate stream per arm:

| metric | execute-then-retry | certify-then-execute |
|---|---|---|
| task successes | 741 | **789** |
| calls executed | 8,196 | **2,357** |
| invalid calls executed | 461 | **0** |
| unconfirmed destructive calls | 151 | **0** |
| plans rejected before execution | 0 | 2,476 |

Success 74.1% -> 78.9% while executing 71% fewer calls and no invalid or
unconfirmed destructive call. The benchmark is synthetic (generated tasks, an
explicit world model) and is not a BFCL score.

## Proved

`CallMultiset.lean`: `certifies_count` and `certifies_no_extra` (soundness),
`certifies_complete` (completeness), `countTool_perm` (order-invariance of a
parallel batch). `Scheduling.lean`: `chain_deps_span` (longest-chain span lower
bound), `batchCount_le_sum` (span <= calls), `successors_length_le` (per-node
edge cost for argument binding), `parallel_single_batch`. All compile with exit
0 and no `sorry`; axiom audit in `research/proofs/tool/VERIFY.md`.

## Reproduce

```
cd research/prototypes/tool/wccp
cargo test --offline
cargo run --release --offline --bin wccp-bench
```
