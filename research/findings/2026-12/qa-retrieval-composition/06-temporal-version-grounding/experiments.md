# Experiment plan

## Purpose

Measure how much of Rebar's temporal and knowledge-update wall is version aliasing vs date presentation vs date normalization.

## Design

- **Data:** LME-S temporal (127) and knowledge-update (72) questions, plus a 100-question sample of other types as control; split by conversation for development/confirmation.
- **Conditions:** (A) current; (B) per-message dates in the prompt only; (C) B + date-conditioned retrieval boost/filter; (D) C + supersession chain (latest valid record for a fact at query time); (E) D + deterministic temporal answer normalizer.
- **Metrics:** EM, judge, category accuracy, evidence-date correctness (is the retrieved record valid at the answer date?), abstention.
- **Controls:** same reader/judge/prompt; date policy applied uniformly; cluster bootstrap; second judge on all temporal cases.
- **Leakage:** date extraction rules and normalizer are generic; no per-question tuning; gold dates are never inserted at inference.

## Cheap pre-check (CPU)

On saved retrievals, compute the fraction of LME temporal questions whose top-k contains a record with the right content but the wrong version/date (aliasing rate), and the fraction whose correct record lacks a rendered date. Both are deterministic string/date checks.

## Falsifiable prediction

If aliasing dominates, (C) and (D) improve temporal EM by >10 points while (B) improves only 2-4; if normalization dominates, (E) alone recovers most of the judge-yes/EM-no gap.
