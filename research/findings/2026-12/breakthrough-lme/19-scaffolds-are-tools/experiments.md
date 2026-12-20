# Experiments

## Prototype: scaffold registry coverage on saved questions

**Purpose.** Measure how many saved questions can be routed to a small typed scaffold set, and how often the scaffold's precondition is satisfiable from the saved evidence.

**Design.**

1. Define 10 scaffolds: lookup, count_events, sum_values, duration_between, order_events, latest_state, compare_two, list_all, preference_match, unanswerable.
2. Route each of the 500 questions by rule to one scaffold (or `unknown`).
3. For each routed case, check the precondition against the saved evidence records: required slot types present, dates parseable, entity aligned.
4. Classify outcomes: routed and runnable, routed and blocked (missing evidence), unrouted.

**Metrics.** Routing coverage; runnable share by type; blocked reasons; share of currently wrong answers that are runnable.

**Controls.** A single generic scaffold for all questions; shuffled routing.

**Leakage.** Routing and preconditions read the question and records only.

**Falsifiable prediction.** >= 70% of questions route to a scaffold and >= 50% are runnable; the runnable subset contains most of the currently wrong aggregate questions. If runnable share is below 30%, evidence alignment, not the scaffold set, is the limit.

## Prototype: provenance completeness for scaffold inputs

**Purpose.** Ensure every scaffold argument can be traced to evidence.

**Design.** For 100 routed cases, each input value gets a label: verbatim span, ledger claim, question text, or default/inferred. Report the share of inputs in each class and the share of inferred inputs that were correct.

**Metrics.** Provenance coverage (verbatim or ledger over all inputs); accuracy conditional on provenance class.

**Falsifiable prediction.** Arguments with verbatim provenance are correct far more often than inferred ones, so the scaffold should return `cannot_run` rather than default an input. If inferred inputs are as accurate as verbatim ones, defaults are safe and the gate can be relaxed.
