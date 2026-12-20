# 11 - Personalization is sequential: separate intent from expression, and audit drift locally

- **Date:** 2026-12-19
- **Confidence:** medium-high (three controlled studies, one large benchmark audit)
- **Promise for Rebar:** medium (matters for long-horizon and preference slices)
- **Sources overlap:** finding 10 shares 2612.23314 and 2612.16519

## Claim

Personalization has two separable problems that are usually conflated. The first is
representation: what a user wants (intent, preferences, goals) versus how the user
expresses it (syntax, typos, phrasing, language). Holding intent fixed and varying
expression measurably changes retrieval rankings, and higher average effectiveness
does not imply robustness to expression. The second is dynamics: preferences are
revealed through a sequence of choices, so the right evaluation is regret against
a per-user oracle on held-out users, not average accuracy. Preference drift during
continual learning is also coordinate-level: a global summary can say "no
interference" while half the coordinates are harmful. And the in-context ability
to track a changing environment does not transfer from passive to active settings.

## Cross-paper evidence

1. **Expression robustness is separate from retrieval quality (2610.32164).**
   PersonalQuery-Benchmark models each user's syntactic habits and writing errors
   from their history while holding the information need fixed: 3 Amazon domains,
   6,516 query instances, 5 retrievers plus 2 LLM rankers. Expression differences
   alone produced measurable ranking variation; models differed in sensitivity to
   syntax versus writing errors; and higher overall retrieval effectiveness did not
   correspond to stronger robustness against expression variation.

2. **Online personalization is a regret problem (2610.17203).** Formulated as a
   multi-user contextual dueling bandit with hidden per-user preferences, pairwise
   feedback, and strong regret over both displayed answers. On a tutoring benchmark
   with 6 teaching styles and LLM-simulated students, a mixture-prior baseline
   removed 44-48% of random pairs' excess regret on held-out students and topics,
   reaching 54-57% of a per-user linear oracle fitted in hindsight. Judge
   calibration detail: the simulated-preference judge agreed with each of two
   authors at least as often as the authors agreed with each other (74.0% and
   73.0% vs 69.6%), which is the honest way to report an agreement number.

3. **Preference drift is coordinate-level (2612.23314).** After six phases of
   continual preference learning, 46.6-49.2% of coordinates had positive local
   risk while 93.6-95.4% of opposing contributions canceled globally. Projecting
   the update onto the preference-safe cone improved held-out preference accuracy
   by 6.07 points (benign) and 4.22 (conflict), and an independently calibrated
   reward model did not consistently reproduce the likelihood gains - a warning
   that a single preference metric can certify drift that another evaluator sees
   differently.

4. **Passive tracking does not imply active tracking (2612.16519).** Models that
   match a Bayesian change-point baseline when the environment shifts on its own
   still suffer negative transfer from stale context, and their rankings change
   sharply when the environment reacts to them. A personalization system that
   learns from user choices changes what users are shown, which changes their
   choices: this is the active regime.

## Recurring mechanism

A user model is a latent state estimated from a feedback loop the system itself
controls. Two errors compound: mistaking expression for intent (the model learns
"this user types 'lacseto'" rather than "this user wants lactose-free"), and
mistaking the loop for an iid stream (the system's displays determine the
comparisons it gets). The first is fixed by paired expression-invariance tests;
the second by regret against an oracle and by exploration floors.

## Contradictions and limits

- 2610.17203 uses LLM-simulated students with hidden profiles, not real users; its
  regret numbers are a controlled lower bound.
- 2610.32164 measures retrieval, not end-to-end answer quality, and its users are
  Amazon reviewers whose histories are longer than a typical assistant session.
- 2612.23314 is a training-time study; drift during inference-only personalization
  may have a different coordinate structure.
- The preference drift findings are about model weights, while personalization
  usually lives in a memory store; the shared lesson is the local-vs-global audit,
  not the specific mechanism.

## Implication for Rebar

For the preference slice: build paired queries that differ only in expression (same
intent), and require the answer to be invariant. For long-horizon use: log the
sequence of choices, evaluate with regret against a per-user oracle on held-out
users, and keep an exploration floor so the system can still discover. Do not
average preferences over a session; keep a belief state with time stamps and
per-coordinate conflict flags, and re-check with a second evaluator before
declaring drift benign.
