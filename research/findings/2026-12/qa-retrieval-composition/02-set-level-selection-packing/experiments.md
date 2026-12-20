# Experiment plan

## Purpose

Test whether a set-level selector + budgeted packer beats pointwise top-k on
Rebar's LME multi-session and temporal slices at matched token budget.

## Design

- **Data:** LME-S dev (500) with Rebar's retrieved pools (top-50) and gold evidence annotations; split 300 train / 200 eval by conversation to avoid leakage. A synthetic training set of QA-grounded dialogues with minimal gold sets, hard near-duplicate traps and 10% empty pools (Vernier recipe) is separate from any LME-derived data.
- **Conditions:** (A) pointwise rerank top-k; (B) MMR/lambda=.7 top-k; (C) cross-encoder top-k; (D) set head + threshold + exact DP; (E) D without the bidirectional exchange; (F) D with tau swept.
- **Metrics:** complete-proof-set survival, session/turn recall, answer EM and judge, tokens packed, abstention rate on unanswerable.
- **Controls:** identical reader, prompt, and judge; frozen front-end for all conditions; cluster bootstrap by question type; report F1 and judge.
- **Leakage:** the selector never sees LME labels; train on synthetic conversations generated independently, validate tau on a held-out synthetic split, and report LME numbers once.

## Cheap pre-check (CPU)

Replay the packing step offline: with saved candidate scores and lengths, compare
greedy top-k vs exact knapsack at matched token budget. The DP is milliseconds,
so the whole sweep is CPU-only; only the scorer needs a model.

## Falsifiable prediction

If redundancy is the failure mode, (D) beats (A) on complete-proof-set survival
at 40% fewer tokens while EM is non-inferior; if ranking is the failure mode,
(C) matches (D) and the DP adds nothing.
