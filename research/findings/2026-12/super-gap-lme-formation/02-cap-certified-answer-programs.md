# 02 - CAP: Certified Answer Programs

## Claim

The reader should emit a **typed answer program**, not an answer string. The
executor manufactures the value from bound evidence atoms, and every value that
enters the pool carries a **manufacture certificate**: which atoms, which
operator, which recomputation. Selection then ranks certified values by type and
support instead of ranking text by similarity. This is the difference between
"more candidates" (sibling finding 13) and "a pool closed under an answer
algebra".

## The wall it targets

- Fused-pool gold recall .178, emitted-from-pool .007 (finding 13).
- Multi-session EM .098 while the manufactured pool reaches .564 on oracle
  evidence (this scan's probe).
- 46.6% of golds are verbatim; the other 53.4% need a value that no span copy
  can produce: aggregates, differences, orderings, latest-state, lists.

## Mechanism

1. **Typed ledger.** Ingest turns into atoms: `event(entity, predicate, object,
   amount?, unit?, date, authority, session)`, `state(entity, attribute, value,
   valid_from, valid_to)`, `claim(subject, relation, object, source)`.
2. **Program grammar** (small, closed, so a 3M model can emit it):
   `P := SELECT(unit, FILTER) | AGG(op, field, P) | COMPARE(op, P, P) |
   ORDER(key, P) | LATEST(P) | UNION/INTERSECT(P, P) | RENDER(form, P)`.
   Filters: entity match, predicate match, date window, authority floor.
3. **Executor** evaluates the program deterministically over the ledger and
   returns a value plus the operand set used.
4. **Certificate**: `{program_id, operand_ids, operator, value, unit,
   reexecution_ok, residual}`. A value without a certificate never enters the
   pool. Residual obligations (a filter that matched nothing, an ambiguous
   entity) are carried, not hidden.
5. **Pool closure.** The pool is the union of span candidates and program
   outputs, each typed by the program's return type. Programs are enumerated
   from question demands (count/sum/diff/latest/order/list/interval), not from
   all possible programs.
6. **Selector** scores by certificate completeness, operand authority, type
   match and view agreement - not lexical overlap with the question.

## Novelty versus specific prior work

| Prior | What it does | What CAP adds |
|---|---|---|
| Memory as Code (2610.27700) | queries compile to retrieval programs over codified memory | the program **constructs the answer value**, not just the evidence set |
| PCR (super-memory 3.3) | plan-compiled retrieval with an insufficiency certificate | the certificate is over the **manufactured value** (operands + recomputation), and the pool is closed under the algebra |
| BFR (2610.09348) | requirement decomposition + budgeted completion; LME-S judged 72.4 -> 82.2 | CAP binds each requirement to a **typed operator** and returns a value with provenance |
| Sibling finding 13 | three views manufacture more spans | values, not spans; typed units, certificates, and a selector that reads the type |
| PoT / PAL-style program reasoning | free-form code generation | a closed typed grammar over an **evidence ledger** with per-value provenance and no free-form code execution |
| consumer_plan / plan_exec (engine) | existing ops over a ledger | CAP is the measured pool/certificate design around them, not a new op list |

## Expected LME effect (prediction, with arithmetic)

Assuming the program pool reaches .35-.45 exact recall (probe: .464 on oracle),
operator routing .6-.8, and a typed selector that converts .5 of its pool:

| Block | n | now | predicted | overall |
|---|---|---|---|---|
| multi-session | 133 | .098 | .25-.35 | +4.0 to +6.7 |
| temporal-reasoning | 133 | .173 | .28-.36 | +2.8 to +5.0 |
| knowledge-update | 78 | .372 | .42-.50 | +0.7 to +2.0 |
| preference | 30 | .000 | .15-.25 (rubric, see 05) | +0.9 to +1.5 |
| single-session user/assistant | 126 | .34 | .34-.38 | 0 to +1.0 |

Optimistic total +9 to +16 EM; conservative +4 to +7. F1 gains should exceed EM
gains because partially correct aggregates get token overlap.

## Falsifiable predictions

1. On saved LME rows, a CAP pool reaches exact gold recall >= .35 (from .178).
   If < .25, the program grammar or the ledger is the failure and manufacture is
   not worth more investment.
2. Operator routing accuracy on numeric questions >= .6 with a rule router. If
   <= .4, the reader cannot choose the operator and CAP degenerates.
3. The EM gain is concentrated in multi-session and temporal (>= +5 and +3).
   If gains are uniform across blocks, the mechanism is acting as a better
   reader, not as a manufacturer - which is a different, weaker claim.
4. Removing certificates (plain program outputs, lexical ranking) lowers r@10
   by >= 30% relative. If not, the certificate is decoration.

## Prototype evidence

`frb.py` implements a reduced CAP: typed views (span, render, numeric, set,
version, temporal, count) over an evidence ledger, values tagged by operator.
Measured on 500 cases with oracle evidence: exact pool recall .464 (multi-session
.564), r@25 .118. `bind.py` shows authority-filtered operand binding at .594
pool recall versus .281 for unfiltered amounts. The full certificate and
selector are specified, not implemented - the probe measures the pool, not CAP.

## Risks

- The 3M reader may not emit well-formed programs; the grammar must be tiny and
  the router rules-first.
- Operand binding is the measured weak link (object-level binding scored 0).
- Certificates cost recomputation; on CPU with a 3M model this is cheap, but the
  ledger build is the real cost.
- A program that executes correctly on wrongly bound atoms produces a
  confident wrong answer; the certificate must expose the binding, not just the
  arithmetic.
