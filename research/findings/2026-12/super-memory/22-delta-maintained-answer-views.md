# 22 - Delta-maintained answer views: update the answer, not the memory

**Claim.** Aggregate answers (count, sum, distinct, min/max, latest) should be
materialized views over the event ledger, maintained by applying memory deltas
at write time, and versioned by ingest time. A question then reads a view, not a
pile of sessions. When a session is added, revised or revoked, the view is
updated by the delta and a certificate records `(view, delta, before, after,
reexecution_ok)`. This is the memory analogue of incremental view maintenance in
databases, and it is the only mechanism in the scan that makes multi-session
aggregates exact *by construction* rather than by better reading.

**Why this is not incremental.** CAP (`super-gap-lme-formation/02`) computes the
answer program at query time; TCEA/VSR (`super-memory` 01/06) scope time but do
not maintain aggregates; ASC (`super-memory` 13/20) preserves shape but does not
update it; supersession stores old/new values but not derived quantities. DMAV
changes *when* the answer is computed (write time), *what* is stored (a view with
a maintenance program and a version), and *how* a revision is handled (delta,
not re-read). It is a memory-substrate change, not a retrieval heuristic.

**Fresh cross-domain inputs (cycle 9 ingestion).**
- `2612.16362` Revision-Ready Memory: a 32-character summary keeps recall at
  98% but revision accuracy falls 91% -> 57% (14% on formula-heavy items);
  storing the rule with **labeled operands** lifts the corrected quantity from
  58% to 98%, the same rule with unlabeled operands reaches 80%, and recording
  the chosen operand adds nothing. A view must keep the rule and the operand
  labels, not just the value.
- `2601.00821` Fidelity Before Structure: verbatim chunks beat extracted typed
  artifacts by 15.9 points on LoCoMo and 22.0 on LongMemEval-S inside one fixed
  pipeline. The ledger should keep verbatim events; the view is derived.
- `2605.30233` Do LMs track entities across state changes: models aggregate
  relevant information at the last token rather than tracking state
  incrementally. A maintained external view does the tracking the model does
  not.
- `2606.30531` / `2607.18316` entity binding failures and binding drift: a
  correct tool with the wrong entity is a distinct failure, and bindings drift
  over steps. Views must be keyed by entity identity, not by text similarity.
- `2610.22209` FEB-30: intrinsic memory state and extrinsic QA diverge by 16
  points; a view is an intrinsic object that can be checked directly.
- `2604.22085` Memanto: retrieval depth k=10 -> 40 gives +20.4 on LME, a
  reminder that more evidence can help when the reader is strong; the view
  approach does not depend on reader strength.
- Classic database IVM (not from the scan): count/sum/distinct maintenance,
  delta propagation, and materialized-view consistency.

**Mechanism.**

```
ledger: event(id, entity, attribute, value, event_time, ingest_time, source, status)
view registry:
  count(entity, attr)        maintain +1 / -1
  sum(entity, attr, unit)     maintain +v / -v
  distinct(entity, attr)     maintain multiplicity map; cardinality = |support|
  min/max(entity, attr)       multiset + heap with lazy deletion
  latest(entity, attr)       version-ordered pointer; pop on revoke
dependencies: view -> operand event ids (provenance)
on write/update/revoke(e):
  for v in views depending on e: apply delta; record (before, after)
  certificate = {view, e, delta, before, after, reexecution_ok}
query(q, consumer_time):
  select view by (entity, attr, operator, version <= consumer_time)
  answer = view.value; if no view: compile or abstain
audit:
  periodic recompute from the ledger; mismatch -> taint the view and fall back
```

- Updates are deltas: a changed event contributes `new - old` to sum and a
  multiplicity change to distinct.
- Revocation is a delete delta, not a rewrite; taint propagates through the
  dependency DAG (IIMT finding 09).
- Versions: each view has a log of `(ingest_time, value)`; a query at consumer
  time reads the version, so historical questions do not need a snapshot replay.
- Certificates make every view answer auditable; a failed reexecution taints the
  view rather than returning a stale value.

**Measured (code).**

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
python3 deltaview_probe.py
# exit 0, 2.0 s
```

| Quantity | Value |
|---|---|
| operations | 20,000 (insert/update/delete) |
| view/batch mismatches | **0** |
| versioned queries | 200 |
| versioned-query mismatches | **0** |
| maintained view updates | 60,000 |
| batch recomputation work | 25,639,688 event-visits |
| batch / maintained work ratio | **427.33x** |
| final state | 46 events, count 46, sum 1201, 31 distinct values |

**Measured (Lean).**

Command:

```
~/.elan/bin/lean DeltaView.lean
# Lean 4.37.1, exit 0, no output
```

`DeltaView.lean` proves, in core Lean with no Mathlib and no `sorry`:
`count_cons_self`, `sum_delete` (deleting an event subtracts its value from the
sum view), and `count_delete` (deleting an event subtracts one from its count
view), plus three `native_decide` checks on a concrete ledger. These are exactly
the maintenance identities the probe executes.

**Expected LME effect.** If the ledger contains the events, multi-session count
and sum become exact, and knowledge-update becomes a delta rather than a re-read.
The arithmetic ceiling is large: 89 multi-session rows are count-like, and a
complete ledger with exact views would make their aggregate exact. But the
ledger-completeness wall is the same one ASC hit: on real LongMemEval questions
the saved imprint did not carry the needed events, and ASC was null end-to-end.
A +4 to +10 overall gain is possible only if event extraction improves; with the
current ledger it may be zero.

**Falsifiable predictions and kill criteria.**
1. Correctness: after every operation, maintained views equal batch
   recomputation (measured: 0/20,000 mismatches), and a versioned query equals
   the batch state at that version (0/200). A single mismatch kills the
   implementation.
2. Work: maintained updates are at least 10x fewer than batch work on a stream
   of >=10k operations (measured 427x). If the stream is tiny, the ratio is not
   meaningful.
3. LME: on saved multi-session count rows, a maintained count from the
   reconstructed ledger beats the current reader by >=5 EM points on the
   addressable rows. **Kill if it is not better than the flat reader** - that
   would mean ledger extraction, not maintenance, is the whole problem.
4. Revision: after a session update, the view answer equals the batch answer
   on 100% of synthetic revisions; on saved rows, the certificate
   `reexecution_ok` rate predicts whether the updated answer is right.
5. A wrong delta (simulated extraction error) must be caught by periodic
   recompute/taint; if it silently persists, the view is unsafe.

**Risks.**
- A wrong insert corrupts the view for every later query; authority-gated deltas
  and periodic recomputation are mandatory.
- Ledger completeness is the old wall; DMAV does not create events.
- Distinct and min/max need multiplicity/heap bookkeeping; a bug is silent.
- Versioned views multiply storage.
- The benchmark may not have enough revisions for the maintenance benefit to
  show; the synthetic probe is not an LME result.

**Test assignment.** Medium: reconstruct the event ledger for the 120 saved
multi-session count rows from the evidence documents, maintain count views, and
compare with the flat reader. The code probe and Lean proof are done; the LME
transfer is open. Owner: a test agent with the saved rows and the imprint.

## Cycle-10 update: the LME transfer is KILLED

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
python3 deltaview_lme.py
# exit 0
```

All 133 saved multi-session rows; 45 have numeric gold.

| Quantity | Value |
|---|---|
| flat reader EM, all rows | .0977 |
| flat reader EM, numeric rows | **.1778** |
| DMAV count-view exact, numeric rows | **.0000** |
| DMAV within 1 | .0000 |
| DMAV within 5 | .6222 |
| mean absolute error | **38.22** |
| delta maintenance correct (`delta_ok_all`) | true |
| flat correct and DMAV wrong | 8 |
| DMAV correct and flat wrong | **0** |

The pre-registered kill (must beat flat) is crossed. The maintenance identities
are exact, but the ledger reconstructed by content-word overlap overcounts by
~38 events on average, so the view never beats the reader it was meant to
replace. This is the same wall as ASC: the view is only as good as the events
written.

**Novelty correction.** Fresh recent ingestion found `2612.03740` DUNE, which
already applies materialized-view and incremental-maintenance ideas to derived
agent memories, and `2607.04089` PLACEMEM, which already treats memory as
versioned capsules with cascading invalidation. DMAV is therefore not novel as
"IVM for memory". Its narrower distinct part is ingest-time-versioned views with
per-delta certificates, and its measured contribution is the LME kill plus the
Lean replay invariant `applyOps_append` (a view at t2 equals the view at t1 plus
the suffix deltas).
