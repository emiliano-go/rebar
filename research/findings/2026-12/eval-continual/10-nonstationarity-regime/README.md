# 10 - Evaluate continual adaptation in the deployment regime, not the convenient one

- **Date:** 2026-12-19
- **Confidence:** medium-high (one controlled multi-environment study, two mechanism papers)
- **Promise for Rebar:** medium-high (changes what "continual" means for the organ)

## Claim

Continual learning has regimes, and they do not agree. Under passive (exogenous)
non-stationarity the world shifts independently of the agent: facts update, tasks
drift, preferences change. Under active (endogenous) non-stationarity the world
reacts to the agent: users adapt, opponents counter, a deployed policy changes the
distribution it is evaluated on. Frontier models can match classical Bayesian
change-point learners on passive tasks and show no cumulative plasticity loss,
while every model still suffers negative transfer from obsolete context - and
passive strength does not reliably transfer to active dynamics. A continual organ
must therefore be evaluated in the regime that matches deployment, with stale-
context interference measured separately from plasticity.

## Cross-paper evidence

1. **Passive skill does not transfer to reactive settings (2612.16519).** Across a
   non-stationary bandit, exogenous repeated rock-paper-scissors and endogenous RPS
   against a reactive opponent, the best model matches a Bayesian change-point
   Gittins baseline on raw histories and frontier models show no cumulative
   plasticity loss in-context. Yet every frontier model suffers negative transfer
   from obsolete context: it clings briefly to previously optimal actions even
   when told the regime changed. Rankings agree closely across the two passive
   tasks (high Spearman) but change sharply when the opponent reacts. A strong
   passive performer (Claude Sonnet 5.5) fell below a simple reactive heuristic
   because "win-stay" backfires against an adapting opponent, while weaker passive
   performers (Grok 4.7, Gemini 3.1 Pro) scored substantially higher in the
   reactive game.

2. **Global geometry hides coordinate-level conflict (2612.23314).** Under six
   phases of continual preference learning, 46.6-49.2% of coordinates carried
   positive local risk while 93.6-95.4% of opposing contributions canceled
   globally. A global norm or cosine declares no interference; the coordinate
   view finds half the update harmful. Projecting onto the preference-safe cone
   gained 6.07 points (benign) and 4.22 (conflict) on held-out preference accuracy
   over unconstrained learning, while a norm-matched direction-preserving control
   did not reproduce the gain (5.91 / 3.93).

3. **Fast-weight memories fail silently (2612.29065).** Two failure modes of
   test-time-training memories: divergence, where inner-loss curvature grows with
   the memory's own weights so writes enlarge the next write (fixed by bounding
   each write and keeping a positive forgetting rate; orthogonalization alone is
   not enough), and collapse, where the memory stays finite but its writes align
   and it uses few dimensions. Collapse is learned during training, the prediction
   loss barely moves while it happens, and a collapsed memory stores fewer
   key-value pairs. The rank of the memory state detects collapse at the cost of
   one SVD; the community implementation still diverged in 8 of 12 memories at a
   doubled learning rate.

## Recurring mechanism

Agents and memories optimize against the distribution they see. In a passive
regime that distribution is the deployment distribution; in an active regime the
agent's own behavior changes it, so a policy that is optimal under the observed
history becomes suboptimal once the environment responds. Similarly, a memory's
loss is computed on its own writes, so a degenerate write distribution can lower
loss while destroying capacity. The common fix is to measure the thing that
actually matters (regret against an oracle in the reactive game, rank and write
norm in the memory) rather than the convenient proxy.

## Contradictions and limits

- 2612.16519 evaluates in-context adaptation only (no weight updates); its
  plasticity conclusion is about in-context learning, not continual training.
- 2612.23314's gains are on a likelihood-based preference metric; an independent
  reward-model evaluator did not reproduce them consistently, and at 14B the
  behavioural contrast was unfavourable.
- 2612.29065 studies small TTT memories; the rank diagnostic is cheap but its
  threshold is implementation-dependent.

## Implication for Rebar

For the memory organ, define two evaluation streams: a passive one (new sessions
arrive, facts update) and an active one (the agent's answers change what the user
does next, or the user reacts to a mistake). Report regret against an oracle that
knows the current state, plus a stale-context ablation (remove history before the
change point) and a plasticity check (does performance on old tasks degrade?).
Instrument memory rank and write norm every N writes, not just loss.
