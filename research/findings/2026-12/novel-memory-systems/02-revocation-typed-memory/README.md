# 02 - Support-typed revocation memory (STRM)

## Claim

Revocation is not deletion. A memory item should carry the *set of sources that
support it*, and revoking a source should prune that set, dropping only claims
left with no supporter. The same support relation implements forgetting,
withholding and incognito, and the resulting read path is noninterferent: what a
revoked source wrote cannot influence an answer. In a 40-case two-source
protocol, writer-tagged deletion produced 40 over-retentions, 20 over-redactions
and 40 wrong answers; support-set revocation produced 0, 0 and 0 (40
abstentions) with fewer tokens.

## Novelty claim vs prior work

| Closest prior work | What it does | What it does not do |
|---|---|---|
| CertMem, 2612.24625 | Certain answers over inconsistent memory: partial priority from source and time, dependency rules, deletions; sound, order-independent, polynomial for rooted path queries | Support is per version, not a source-support set; no revocation semantics, no user control operators, no noninterference statement |
| Losing Track of Sources, 2612.28144 | Measures over-retention and over-redaction in Graphiti/Mem0/Cognee under revocation; shows writer tags are insufficient; proposes support sets at write time | No formal model, no answer status, no control instructions, no proof |
| MemCtrl, 2612.16892 | Benchmarks incognito / forget / withhold; no system reliably follows all three; production chatbots leak 39.4-64.7% | Diagnoses control failures; does not connect them to support semantics |
| Write-path reconciliation leak, 2612.12108 | Shows the write path is an access-control boundary; owner-scoping closes the leak | Access control, not revocation or answer derivation |
| TASK Memory, 2611.34762 | Use-time hallucinations: ignoring 46%, misapplying 24-49%, version confusion 53%; fixes with activation steering plus edits | Requires model internals; no support-set or revocation algebra |
| LangState, 2612.21429 | Measures omitted unchanged facts and early/late corrections in multilingual memory | Measurement only |
| Living governed memory, 2612.14093 | Bi-temporal, decaying, retractable PostgreSQL memory with provenance and tombstones | Engineering system; no formal noninterference or certain-answer semantics |

**New combination:** claim-level support sets + certain answers over partial
priority/dependencies + control instructions as support restrictions + a
machine-checked noninterference theorem + an over-retention/over-redaction
frontier measured against a writer-delete baseline. CertMem is the closest on
answers, Losing Track on support, MemCtrl on control; none unifies them.

## Mechanism

- **Records.** `Version { key, value, source, authority, valid_from, support,
  deps }`. `support` lists every source that asserts the value; `deps` says the
  value is admissible only if another key has a given value.
- **Partial priority.** `a` dominates `b` iff `authority(a) >= authority(b)` and
  `valid_from(a) >= valid_from(b)` with one strict. Incomparable versions yield
  multiple preferred repairs.
- **Repairs and certainty.** A repair is one maximal version per populated key,
  consistent with dependencies. A key is `Certain(v)` iff every repair agrees on
  `v`; otherwise `Undetermined` with the reason (`Conflict`,
  `NoConsistentRepair`, `Missing`) and the candidate values.
- **Revocation algebra.** `revoke(s)` removes `s` from every support set.
  `withhold(k)` hides a key at read time; `release(k)` restores it.
  `incognito` writes to an overlay that is never persisted. All are restrictions
  of the support relation: permanent, read-side, write-side.
- **Read path.** The answer depends only on the projection of support sets onto
  sources other than the revoked one, which is the noninterference property.

## Falsifiable predictions

1. Under writer-tagged deletion, shared claims are over-redacted and merged
   summaries over-retain; under support revocation neither happens.
   *Measured: 40/20/40 vs 0/0/0.*
2. A claim with a supporter outside the revoked set always survives.
   *Proved: `alive_of_mem`; tested.*
3. Revocation is idempotent and commutative. *Proved for the read operation
   (`aliveAfterAll_append_self`); tested for the store.*
4. Withholding is reversible and noninterferent; incognito writes never appear
   in persisted reads. *Tested.*
5. A key with two disagreeing repairs is never `Certain`. *Proved:
   `conflict_not_certain`.*
6. Correct answers after revocation require abstaining where all support is
   gone: abstention rate rises from ~0 to 40/240 queries while wrong answers
   fall to 0. *Measured on 40 cases.*

## Expected effect on Rebar

- **LME EM/F1:** knowledge-update is the largest predicted gain (+2 to +5), then
  temporal (+1 to +3), multi-session (+1 to +2); overall +1.5 to +4 EM if the
  current wrong answers on those slices are version/authority errors. The
  abstention slice should gain precision (+5 to +10 points) even where EM is
  flat.
- **BFCL:** argument provenance and post-revocation tool state; small (+0 to
  +1), mainly a safety property.
- **Measurement:** wrong-answer rate on conflict slices is the metric; EM hides
  abstention.

## Risks

- Support sets must be produced at write time. A wrong support set is worse
  than none: it can keep a revoked claim alive or drop a supported one. The
  prototype assumes support is given.
- Repair enumeration is exponential in the number of keys with incomparable
  versions. A production version needs the rooted-path restriction (polynomial)
  or a repair-count cap with an explicit `Undetermined` fallback.
- Over-abstention can lower EM even while raising precision; the decision gate
  in candidate 03 is the intended complement.
- The measured token comparison is protocol-specific and not a general cost
  claim.

## Evidence

Implemented in `research/prototypes/memory/revoke-mem` (7 tests; results in
`results/bench.json`). Proved in `research/proofs/memory/Revoke.lean`:
`aliveAfter_iff`, `alive_of_mem`, `not_alive_of_forall`, `project_idem`,
`visible_depends_on_projection`, `naive_delete_redacts_shared`,
`aliveAfterAll_monotone`, `revoke_more_cannot_resurrect`,
`aliveAfterAll_append_self`, `conflict_not_certain`.

## Composes with

Candidate 01 (retrieval certificates) and candidate 03 (decision-critical
abstention): support answers "is the value determined", retrieval certificates
answer "did we look everywhere we needed", and 03 decides whether the remaining
uncertainty matters.
