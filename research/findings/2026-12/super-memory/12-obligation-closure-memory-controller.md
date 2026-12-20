# 12 - Obligation-closure memory controller: allocate checks, close the ledger, then answer

**Claim.** A question is a set of obligations, not a plan and not a query. Each
obligation has a check with a cost, a certificate, and a place in an AND/OR closure.
Retrieval is the problem of allocating checks across obligations; answering is the
problem of closing the ledger. Accept only when the ledger closes with truthful
leaves; otherwise the open frontier determines the next action (expand, qualify,
abstain). A plan is one way to generate checks, not the controller itself.

**Cross-domain inputs.**
- `super-memory` first pass 03 (PCR: plan-compiled retrieval), 05 (AAP: answer acts),
  C1 (five gates), C9 (retrieval is a plan).
- `novel-reasoning-systems/01` obligation-typed certified allocation: allocate checks
  by certified marginal gain per cost, stop at the Lagrangian bound; Rust greedy vs DP
  had 0/18,160 stop violations.
- `novel-reasoning-systems/03` recall certificate: the pool's recall is unidentifiable
  without an audit, so a check on "is the answer in the pool" needs an audit
  certificate, not a point estimate.
- `novel-reasoning-systems/04` ledger closure: accept only on a checked AND/OR
  closure; the checker is sound and visits at most the tree size.
- `2610.09348` BFR sufficiency; `2610.41521` KITE plan conditions.
- `novel-eval-systems/03` judge-error-aware significance for the final accept.

**Novelty versus the first pass and siblings.** PCR validates and executes a plan;
OCMC treats the plan as a proof-obligation tree with a budget and a closure checker.
The reasoning controller allocates checks for reasoning steps but has no memory
admission, evidence pool or answer acts; the memory first pass has those but no
allocation/closure. OCMC is the composition, and it makes the failure typed: `open`
obligations are returned, not a low score.

**Mechanism.**

```
obligation = {type, demand, check_cost, certificate, status: pass|fail|unknown}
tree       = AND/OR over obligations
             e.g. count -> AND(entity rows) OR (certified aggregate operator)
                  preference -> AND(applicable rule, scope) OR (default)
                  current value -> AND(admissible version, currency) 
budget     = {checks, tokens, latency}

allocate:
  while budget:
    o = argmax marginal_certified_gain(o) / check_cost(o)
    run check(o); update status and certificate
    if Lagrangian bound says no check can improve: stop
close:
  runW(tree) -> true only if every leaf is truthful (pass and certificate valid)
  if false: return {frontier: open obligations, reason per obligation}
act:
  closed -> answer or qualify
  open with a retrieval action -> expand
  open without one -> abstain
```

- **Obligation extraction.** From the question: entity, attribute, time, aggregate,
  preference, absence, authority, admissibility. The first three come from the
  demand grammar; authority/admissibility are gates rather than retrieval targets.
- **Check types.** Exact lookup (cheap, certifiable), interval containment
  (certifiable with IIMT), set completeness (needs enumeration or audit), aggregate
  recomputation (cheap if the table is present), judge equivalence (expensive,
  uncertain), authority (metadata), admissibility (metadata).
- **Certificates.** A check returns a certificate, not just a boolean: the records
  that justify pass, the missing keys that justify fail, or the audit interval that
  justifies unknown.
- **Allocation.** Greedy by marginal certified gain per cost is near-optimal under
  submodularity; the stop bound is the Lagrangian. With heterogeneous costs, greedy
  beats uniform; the proof obligation is the same as the reasoning sibling's.
- **Closure.** The AND/OR checker is sound: true implies every leaf is truthful. It
  can be incomplete (returns false when the true answer needs a check not in the
  tree), which is why the frontier is returned for repair.
- **Answer act.** Closed -> answer (or qualify if the closure contains alternatives);
  open with an expandable obligation -> expand; open with no action -> abstain with
  the frontier.

**Combinations.** OCMC with CEA (08): the certificate levels are obligations
(`P`, `A`, `S`, `J`), and allocation prices them. OCMC with IIMT (09): interval
containment and completeness checks are exact index operations. OCMC with JAME (11):
the judge obligation carries an error region, so "closed" can mean "closed but
Undetermined". OCMC with OCM (first pass 7): outcome credit can set check costs or
priorities, but only offline.

**Contradictions.**
- *More checks improve soundness vs more checks cost budget.* The union bound can be
  vacuous with many obligations: at six obligations and five views the certificate
  was negative in 16/100 random instances in the reasoning sibling, even when the
  true conjunction was fine. OCMC must return `unknown`, not `fail`, and must not
  spend the whole budget on a bound that cannot close.
- *Plan execution is deterministic vs obligations are uncertain.* A plan with a wrong
  condition returns empty; an obligation with an unknown certificate can still be
  true. The controller distinguishes "no evidence" from "evidence of absence".
- *Abstain is safe vs abstain loses LME points.* A closed ledger is high precision,
  low coverage; if coverage is too low, the score falls. The budget and the accept
  threshold are the knobs, and must be tuned on coverage/precision, not accuracy
  alone.
- *Greedy is near-optimal vs greedy can be 51% off under non-cardinality
  constraints.* The reasoning sibling cites this. If the budget is a knapsack over
  heterogeneous costs, use the bound to know which regime you are in.

**Expected LME effect.** Multi-session, temporal, preference and knowledge update;
+2 to +5 overall if closure rate is high. The wrong-answer rate should fall more than
accuracy rises, because open obligations become abstentions.

**Falsifiable predictions.**
1. Closure rate predicts EM better than plan validity or retrieval recall on
   multi-condition rows.
2. Greedy allocation beats uniform at a fixed check budget when obligation costs are
   heterogeneous; the gap shrinks when costs are equal.
3. `unknown` obligations are the majority of non-closures; if `fail` dominates, the
   checks are too strict.
4. Closed rows have EM at least 80%; if not, the checker is unsound or the leaves are
   not truthful.
5. The union-bound certificate is negative on at least 10% of otherwise-closable
   rows with six or more obligations, which is the price of soundness.

**Test assignment.** Cheapest test: hand-write obligations for 50 multi-condition
saved questions, implement deterministic checks (lookup, interval, aggregate,
preference), allocate with budgets 1/2/4/8, and compare closure, EM, and cost. No
model. Pass: predictions 1, 2 and 4 with bootstrap intervals. Owner: a test agent
with the saved rows and a small Python harness.

**Risks.** Obligation extraction is the hard part and may be as expensive as
answering; check truthfulness is assumed; the checker can be unsound if a leaf lies;
the budget may be too small to close anything; small n.

**Implementation sketch.** A Python `Obligation`, `Check`, `Certificate`, `Ledger`
and `allocate` loop; a deterministic AND/OR evaluator; a frontier renderer. Port the
allocation to Rust only after the closure rate is measured.
