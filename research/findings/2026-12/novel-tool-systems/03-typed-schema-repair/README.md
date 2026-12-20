# 03 - SATR: schema adaptation as typed repair

**Status:** method write-up and Lean development `research/proofs/tool/Repair.lean`
(soundness and termination). No Rust prototype: the repairs are small pure
functions and the interesting claims are the type-level ones.

## Claim

Interface drift should be handled as *type repair*, not as prompt retry. When a
live API rejects a call, its error payload is a type constraint (`expected`,
`received`, `field path`). Unifying that constraint with the offered schema
yields a finite set of candidate repairs ordered by cost; the cheapest unique
repair is applied, ties are resolved by asking, and every repair step is proved
sound w.r.t. a coercion relation.

## Novelty vs prior work

- **SchemaShield-Lite [2610.23342]** does schema validation, candidate-set
  retry and one-shot constrained repair (BFCL-200 0.580 -> 0.805), with no
  account of when repair terminates, when it is sound, or when to ask.
- **SchemaFill [2610.07086]** is a decoding method for slots, not a repair
  algebra for drifted interfaces.
- **CGAP [2610.41040]** rejects calls that break a plan; it does not repair the
  call to fit a changed schema.
- **T-Lens [2611.41747]** withholds on uncertainty/applicability; SATR acts
  only after a concrete type error.

Novel combination: error payloads as unification constraints + a cost-ranked
coercion lattice + an ambiguity-triggered ask policy + machine-checked
soundness/termination.

## Mechanism

Types: `Str | Num | Bool | Enum(set) | List(T) | Record(fields) | Any`.

An error is `Err { path, expected, received }`. A repair is one of:

| repair | when | cost |
|---|---|---|
| `Coerce(edge)` | `edge : received -> expected` in the coercion relation | 1 |
| `Rename(field)` | error path names a field, schema has one edit-distance-1 match | 2 |
| `WrapList` | `expected = List(T)`, `received = T` | 1 |
| `UnwrapList` | `expected = T`, `received = List(T)` | 1 |
| `AddDefault` | expected field optional and has a default | 1 |
| `Ask` | no repair, or two repairs share the minimum cost | - |

Coercion edges are deliberately one-way and non-transitive in composition:
`Num -> Str`, `Str -> Num` (only if the string parses), `Bool -> Str`,
`Str -> Bool` (only "true"/"false"), `Enum -> Str`, `T -> Any`. A round trip
(`Num -> Str -> Num`) is never proposed because the search is bounded to two
edges and the cost ties trigger `Ask`.

The repair loop takes the error, enumerates paths of length <= 2 from
`received` to `expected`, ranks by total cost, and returns `Unique(repair)` or
`Ask`. After applying a repair it re-validates against the schema; if the same
error recurs, the repair is marked failed and the next candidate is tried, at
most `fuel` times.

## Falsifiable predictions

| # | Prediction | Measurement |
|---|---|---|
| P1 | >= 80% of drift-induced failures are repaired on the DICE-300-style suite | repaired / drift failures |
| P2 | The same `(tool, error)` pair is not retried with the same repair twice | dedupe counter |
| P3 | On ambiguous repairs the ask rate is <= 20% of cases and asking beats guessing | paired accuracy |
| P4 | No repair changes a value's semantic type silently (e.g. "10" -> 10 when the API wanted a string id) | witness check: original value must round-trip |

P4 is the safety property the Lean development targets: a repair is applied only
if the coercion edge is declared and the result has the expected type.

## Expected BFCL / LME effects

The live category is the only place schema drift is scored, and live is one
third of the overall score. A +5 to +10 pp live gain is **+1.7 to +3.3 pp
overall**. Non-live categories are unaffected (no drift). LME: no direct effect.

## Risks

- Error payloads in the wild are prose, not typed constraints; parsing them is
  itself a model task.
- Coercing `Str -> Num` can silently change semantics (ids vs quantities); the
  round-trip witness (P4) is essential.
- Live API availability is non-stationary; a repair that worked yesterday may
  be wrong today, so repairs must be per-session and never cached globally.
- Asking costs a turn and BFCL's scripted user may not answer (CAREFUL's
  finding), so `Ask` must be rare and only on true ties.

## Lean development

`Repair.lean` defines the type syntax, a declared one-way coercion relation and
a path checker, and proves:

- `pathOk_sound`: an accepted path is a `Chain` of declared edges.
- `chain_last`: a chain ends at the expected type.
- `any_absorbs`: `any` has no outgoing coercion, so a path that enters it
  cannot continue (termination of the generalisation branch).
- `best_min` / `best_mem`: the selected repair is a candidate and has minimum
  cost among the candidates.

Compilation: `lean Repair.lean`, exit 0, no `sorry`; axiom audit in
`research/proofs/tool/VERIFY.md`.
