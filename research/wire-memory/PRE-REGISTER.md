# Pre-registration: pointer-copy memory in the LME / BFCL evaluation paths

Date 2026-12-21. Fixed before any memory run; the row sets were fixed before the
memory arm ran, and the target is the one stated in the task brief.

## Fixed row sets

- **LME-A** (primary, held-out): `qa_bench --split heldout` - the stable 20%
  SHA1 split of the 500 oracle rows, n=85 (83 answerable, 2 abstention).
- **LME-B** (robustness): all 500 oracle rows.
- **BFCL-A** (primary): all 17 official v3 categories, every instance
  (the full official number, not a subset).

The same sets are used for the baseline and the memory arm; nothing is
selected or dropped between arms. No row was used for tuning.

## Target (pre-registered)

Ship only if all hold:

1. LME-A answerable EM **and** F1 improve by **>= +5 points** over baseline.
2. BFCL-A overall improves by **>= +2 pp**, with a stretch of +5 pp.
3. No category regresses by more than 1 pp, and multi-turn does not regress.
4. The OOV warning never auto-overrides the memory answer (it is a report; an
   explicit `REBAR_PTRMEM_FALLBACK=warn` is the only override).
5. Decode latency overhead stays under 2x per case.

A null or negative result is a valid outcome and is reported with the exact
numbers.

## What counts as transfer

The organ must raise the official score of the benchmark, not merely fire:
fired rows with no score change do not count as a win.
