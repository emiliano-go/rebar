# Making the model think

Question (2026-12-13): the 3.08M byte arm answers one byte at a time with a
fixed 8-layer stack — no deliberation, no recurrence, no scratchpad
(docs/MODEL.md: "One tool and one action per request. It is not a planner."
docs/limits.md: "It repairs phrasing; it does not reason about the world.").
Can test-time/thinking compute be added, and does it help this arm?

Branch: `model-think`, worktree `rebar-model-think`.

## What the literature says (primary sources)

1. **Pause/filler tokens only work if trained in.** Goyal et al.,
   "Think before you speak" (ICLR 2024, arXiv:2310.02226): appending pause
   tokens at inference to a standard-trained model gives no gains ("delayed
   with 10 or 50 periods: no gains"); gains require pause-pretraining +
   pause-finetuning. Our frozen arm was trained with neither, and its
   prompt format (`[EOT] text \ntool> `) has no pause slot, so filler bytes
   would be pure distribution shift. Rejected for the frozen arm.
2. **Latent reasoning must be trained, with random iteration counts.**
   Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A
   Recurrent Depth Approach" (NeurIPS 2025, arXiv:2502.05171; Huginn):
   prelude/recurrent-block/coda, embedding re-injected every iteration,
   iteration count sampled per sequence during training (log-normal
   Poisson), truncated backprop through the last k iterations. Test-time
   scaling then works, saturating sigmoidally. Coconut (Hao et al.,
   arXiv:2412.06769) is the continuous-thought variant: feed the last
   hidden state back as the next embedding, also trained with a curriculum.
3. **Training-free looping of a frozen checkpoint mostly fails naively,
   and works (small gains) only damped, mid-stack.** Chen et al.,
   "Training-Free Looped Transformers" (arXiv:2605.23872): naive block
   reapplication "usually degrades performance" (their K=6 naive loop:
   -17.7pp); treating a pre-norm block as a forward-Euler step and replacing
   it with K damped sub-steps `x += (g(x)-x)/K`, optionally anchor-blended
   `beta*g(x0) + (1-beta)*x_K` (their Alg. 3), over a **mid-stack window of
   ~4 layers** (wide windows "blow up", their App. G.3), gives +0.5..2.6pp
   on knowledge MC across 7 large model families. Layer-mode (loop each
   layer K times in place) is required for MoE to avoid routing thrash.
4. **Retrofitting recurrence into a pretrained model works when trained.**
   Shapiro (arXiv:2608.11233): split a frozen pretrained model into
   prelude / weight-tied recurrent block / coda, train only the recurrence
   (full block or 3.3%-budget adapter), identity-preserving at K=1; the
   mechanism installs and extrapolates ~1.5x its supervised depth, and
   beats a same-size scratchpad model beyond the trained horizon.

`model/v6.py` already carried the seed of (2)/(3): `n_passes` ("inference-time
thinking: the same block stack is applied again", v6.py:514) and
`emb_override` ("a continuous vector at a position that stands for a thought
rather than a byte", v6.py:318), both unused by serving. `organ/kvcache.py`
refused `n_passes > 1` in the stepper.

## Mechanism implemented

`model/v6.py::_tile_blocks` gained think modes (default off, bit-identical):

- `naive`: existing `n_passes` reapplication (kept for comparison).
- `damped`: whole-stack damped-Euler sub-stepping (block-mode).
- `damped_layer`: per-layer damped sub-stepping inside a mid window
  `[think_lo, think_hi]` (default layers 2..5 of 8), anchor-blended.

`REBAR_THINK` env in `organ/decoder.py` (`naive:K`, `damped:K[:anchor]`,
`damped_layer:K[:anchor[:lo:hi]]`) applies it at load, forces the
full-forward path (stepper/rust have no think mode; the stepper now refuses
loudly instead of serving un-thought), and is part of every decode cache key.
`training/train_intent.py` gained `--think-mode/--think-steps/--think-anchor/
--think-lo/--think-hi/--think-random` (random K per step, Huginn-style;
val pinned at serving K; config recorded in the checkpoint's `arm_kw.think`,
which the decoder honors when no env is set).

## Frozen-arm results (v3d, no training)

Instruments: `research/scripts/think_val.py` (decoder-level exact match,
120 stratified rows: val60 + oov20 + oov_edit20 + identity20, batched,
max_new=80) and the ToolCtl paraphrase battery
(`research/scripts/think_sweep.py`, 170 recall + 18 precision).

| config | val120 exact | vs off | battery (ToolCtl) |
|---|---|---|---|
| off | 64/120 (val 49/60, oov 0/20, oov_edit 0/20, identity 15/20) | — | 169/170, 18/18 |
| naive:2 | did not finish 120 rows in 290s (chunk non-termination blowup) | latency failure | 169/170, 18/18 (119s vs 4s) |
| damped:3 (whole stack, β=0) | 6/120 | −58 | not run (val collapse decides) |
| damped_layer:3 (β=0) | 34/120 | −30 | not run |
| damped_layer:3:0.5 | 56/120 | −8 | not run |

Reading: through the full pipeline the battery is ceiling-pinned
(169/170 baseline; only R146 misses), so frozen thinking showed no recall
loss there — but at decoder level every frozen think mode loses, exactly as
Chen et al. predict for naive/wide looping, and even their damped+anchored
recipe does not transfer to this 3M MoE/bank-grafted arm (−8/120 best case,
at 3× latency). The oov/oov_edit sets score 0/20 under every config:
copying unseen values is a data/grammar property, not a compute-per-byte
property. **Conclusion: thinking must be trained in.**

Artifacts: `research/think_val_retrofit.json` (retrofit sweep; the frozen
sweep numbers are the table above), `research/think_sweep.json`.

## Retrofit (trained recurrence)

Random-K damped_layer fine-tune from v3d
(`training/train_intent.py --think-mode damped_layer --think-steps 4
--think-anchor 0.5 --think-random`, 600 steps, lr 1e-4, seq 256):

Run log (trainer val = CE over 100 val rows + exact greedy decode on 30,
pinned at serving K=4, anchor 0.5 — the configuration being installed):

| step | val CE | val exact (of 30) |
|---|---|---|
| 0 (frozen v3d served at K=4) | 0.846 | 0.600 |
| 200 | 0.783 | 0.800 |
| 400 | 0.760 | 0.700 |
| 600 | 0.782 | 0.767 |

Training loss settled ~0.21 (packed-stream CE). 600 steps took 641s on CPU.
K-curve on the 120-row decoder sweep (same instrument as the frozen table;
frozen off = 64/120, frozen damped_layer:3:0.5 = 56/120):

Trainer val (pinned at serving K=4, anchor 0.5 throughout):

| step | val CE | val exact (/30) |
|---|---|---|
| 0 (frozen arm at K=4) | 0.846 | 0.600 |
| 200 | 0.783 | 0.800 |
| 400 | 0.760 | 0.700 |
| 600 | 0.782 | 0.767 |

Loss settled ~0.21 (packed-stream CE). 600 steps = 641s CPU.

Decoder-level K-curve on the retrofit checkpoint (120-row sweep,
`research/think_val_retrofit.json`; frozen off = 64/120):

| serving K (damped_layer, anchor 0.5) | exact /120 | wall |
|---|---|---|
| 1 (off, plain path on retrofit weights) | 64 | — |
| 2 | 65 | 84s |
| 3 | 64 | 85s |
| 4 (trained max) | 62 | 126s |
| 6 (extrapolation) | 61 | 182s |

Reading: the retrofit **installs** thinking — where the frozen arm lost
8–58 of 120 under the same modes, the trained arm is within noise of
plain at every K up to 6, and its plain path is untouched (64/120 =
frozen plain, exactly). But it does not *gain*: no K beats plain beyond
noise (+1 at K=2). The trainer's val@K4 improvement (0.600→0.767) is the
recovery of the frozen-at-K4 deficit, not new capability. The remaining
errors are not depth-bound: the oov/oov_edit sets score 0/20 under every
mode and every checkpoint (copying unseen values is a data/grammar
property), and val misses are unchanged across K.

Through the full ToolCtl pipeline the retrofit arm also holds the
battery at both ends: plain (K=1) 169/170 recall, 18/18 precision, and
damped_layer K=4 anchor 0.5 also 169/170, 18/18 (miss R146 either way).

Verdict: thinking is available, trained-in, env/arm-gated and off by
default. On today's intent task it buys nothing measurable for ~2–3x
decoder latency, so it stays off. It becomes worth switching on when a
task appears whose errors are serial-composition-bound (multi-hop,
nested values) rather than copy-bound — train that arm with
`--think-random` from the start and gate the K-curve the same way.

## Composed tasks: decomposition is the thinking that pays

Probe: `research/scripts/think_composed.py` — rigidity distractor +
negation families plus typo'd two-request compounds, through the full
pipeline. Before the fix every config scored 14/16: the clean compound
worked (rules splitter `_split_commands`), but typo'd compounds
("add mlik to my shopping list and scheduule a meting with Ana…")
collapsed to the single routed tool and silently dropped the other
half — the exact failure the splitter exists to prevent, defeated
because its routing is keyword-based and misspelt verbs route nowhere.
Each half alone decodes fine; only the split was blind.

Fix (`tools/learn_cmd.py::_decoder_split`): when rules routing declines
to split, decode both halves and split only if both proposals are real
commands for different tools; a same-tool guard keeps "add milk and
eggs to my shopping list" one request.

| config | composed probe | battery |
|---|---|---|
| rules only | 14/16 | — |
| frozen plain + decoder split | 16/16 | 169/170, 18/18 |
| retrofit K=4 + decoder split | 15/16 | 169/170, 18/18 |

Attribution matters: the gain is decomposition (split → per-clause
decode → replay), not deeper per-byte recurrence — frozen plain now
matches/beats the think-trained arm on compounds too. Recurrence would
earn its keep on *dependent* composition (step 2 needs step 1's result),
which the plan layer (`system/rebar_plan.py`) already owns for the
shapes it can parse; a trace-scratchpad decoder (the `tool … >> canonical`
format in `training/intent_data.py::trace_prefix`, grammar extended to
compound proposals) is the remaining lever for implicit composition
with no "and" to split on. Not built: no measured case needs it yet.

## Reasoning traces (DeepSeek-R1 analog): the composed-task win

Recipe mapped to this system (R1: cold-start CoT SFT → verifiable-reward
RL → rejection sampling → SFT distillation; Guo et al., Nature 2025):
programmatic traces verified by the doorman replace human CoT, SFT
teaches the format, and serving lets the trace engage *before* the
rules split/capture destroys the context it needs.

Data (`research/scripts/reason_data.py`): existing pairs converted to
traces (28,087), machine-verified compounds (5,000 canonicals replayed
through a seeded ToolCtl before inclusion), dependent bindings (800:
"mark it" → trace binds the step-1 item), negations (800: trace carries
`exclude`). SFT-1 (1500 steps from v3d) learned format + clean binding
but was singles-dominated: whole-text decode on training rows scored
compound 10/40, negation 19/40, and serving scored 38/133 because the
splitter cut compounds before the decoder saw them and the rules
capture wrote "milk eggs" as one item without abstaining. SFT-2
(composed-heavy mix, +1500 steps) fixed the semantics: compound 23/40,
negation 36/40 whole-text.

Serving (`REBAR_REASON=1`, `REBAR_CONSTRAIN=0`, trace arm): the splitter
first asks the arm for a whole-text decode. Compound tails split into
canonical halves when the tools differ (parts execute directly) or stay
whole when same-tool (plan layer keeps confirm/binding semantics —
measured: parts broke dependent confirms, whole broke compounds, the
hybrid holds both). Single turns intercept only when unrouted or
negation-cued, echo-guarded token-by-token against the user's words
(the unconditional version cost battery case R167; restricted: none).

Fresh-seed composed probe, 133 cases through the full pipeline
(`research/scripts/reason_eval.py`):

| config | total | compound | dependent | negation | single |
|---|---|---|---|---|---|
| rules only | 26/133 | 7/55 | 9/18 | 0/20 | 10/40 |
| frozen v3d plain | 35/133 | 15/55 | 9/18 | 0/20 | 11/40 |
| reasoning arm (SFT-2) + intercept | 79/133 | 27/55 | 17/18 | 18/20 | 17/40 |

Battery regression with the intercept live: 169/170 recall, 18/18
precision — identical to frozen plain.

**Rejection-sampling round (R1 stage 3, `reason_rft.py`).** Mine with
arm2: 255/800 failures (compound 363/600, negation 182/200 argmax).
Sampling k=8 temp 0.8 + STaR rationalization hints on the failures
yielded verified traces for 134/255 prompts (169 rows; queries require
exact tails, mutations doorman-outcome equality). Arm3 retrains from
base v3d on intent2-mix + verified×2. Self-consistency voting measured
on arm2 before arm3 landed: 81/133 vs argmax 79/133 — noise-level at
k=5, kept opt-in. Hardening (`reason_harden_test.py`, 26 gates) caught
and fixed: Damerau-vs-Levenshtein echo semantics (transposition = 1
slip, matching production gates), step-number tokens failing numeric
echo, vote-budget overrun via the hot retry, and trace/tail slot-swap
cross-checks. Arm3 (retrain-from-base on intent2 + verified×2) landed at
77/133 argmax, 78/133 voted — no gain over arm2 (79/81): 169 verified
rows at ×2 weight in a 28.5k mix is ~1% of training signal, too dilute
to move the model regardless of STaR's retrain-from-base doctrine.
Arm4b (continue arm2 on verified-heavy mix: verified×10, triples,
compounds, 1200 steps @ lr 5e-5) is the best arm yet: **83/133 argmax,
85/133 voted** (compound 27–28/55, dependent 17/18, negation 20/20,
single 19–20/40). One regression found by the battery gate: precision
17/18 — P188 ("tell me the history…") executed via the single-text
intercept on a hallucinated canonical (decode conf 0.984 vs ≥0.998
for legitimate repairs). Fixed with a measured confidence floor
(0.99, `REBAR_REASON_MINCONF`) on intercept decodes plus a structural
restriction (single-text intercept only on negation-cued or
ambiguous-route turns; questions only as compounds): battery back to
169/170, precision 18/18 with the intercept live. Hardening tests
(`reason_harden_test.py`, 26 gates) caught four real bugs in the
first pass: Damerau-vs-Levenshtein echo semantics, step-number tokens
failing numeric echo, vote-budget overrun via the hot retry, and
missing per-clause trace/tail cross-checks.

## Next levers for reasoning quality (researched, not yet built)

Test-time compute literature converges on one point for small models:
**selection, not generation, is the bottleneck** — Pass@k runs far
ahead of Maj@k at small scale (Hybrid TTS, arXiv:2507.15512), so a
verifier that picks among sampled traces is worth more than more
sampling. Ordered by expected gain per unit of work here:

1. **Verifier-filtered self-consistency at serving — implemented**
   (`organ/decoder.py: sample_decode`, `tools/learn_cmd.py:
   _reason_vote`, gate `REBAR_REASON_SAMPLES`). Sample traces adaptively
   in pairs (temp 0.7, Wang et al. 2022), stop when the majority is
   decisive (Snell et al. ICLR'25 allocation), drop tails that fail
   echo/routing (the program-as-verifier analog, PROVE
   arXiv:2410.12608 — execution itself is side-effectful and stays out
   of serving), hotter retry once if nothing survives, majority-vote
   the rest. Default off (argmax) until measured on `reason_eval.py`.
2. **Process verifier on the trace itself — implemented**
   (`_trace_echo_ok`). Tail checks miss hallucinated *field values*
   inside the trace (observed: "who Ravi" for user "Ana"). Every field
   value must echo the user's words, and must appear in the trace's
   own tail (catches swapped/stitched clauses that echo the text but
   bind the wrong slot).
3. **RFT round 2 (STaR loop).** After this round's arm3 evaluates,
   re-mine failures with arm3, resample, retrain from base v3d on
   programmatic + verified-self traces. STaR retrains from pretrain
   each round to avoid overfitting the sampler's distribution.
4. **Longer chains in data — generator ready** (`reason_data3.py`:
   verified 3-clause compounds incl. dependent triples whose third
   clause binds by pronoun, within the 120-byte serving cap; folded
   into the RFT build when the file exists). Wider value lists remain
   open — value substitution (quixote→martian) is a copy-capacity
   error that more varied values in training target directly.
5. **Beam search** for trace decode (best at low budgets, Snell et al.)
   — deferred: beam over SlowStepper needs per-beam state cloning;
   sampled voting approximates it at a fraction of the plumbing.

**Final gate configuration (arm4b/arm5, measured):** split confidence
floors (singles 0.99 / compounds 0.5 — the uniform 0.99 cost 9 compound
cases, 27→18/55 at identical precision) plus a lexical intent-evidence
gate for unrouted singles (cue, ambiguous route, or a token within one
slip of a canonical-template literal — fluent no-intent prose has
none). With both: battery 169/170 precision 18/18, composed eval
87/133 (compound 26/55, dependent 18/18, negation 20/20, single
23/40) — recovering the ungated gains (83/133) past them, at full
precision. Self-consistency voting adds ~+0–2 on top (arm4b 85/133
voted vs 83 argmax ungated; arm2 81 vs 79) and stays opt-in.

Round summary (133-case probe, argmax unless noted): rules 26 →
frozen plain 35 → decoder-split only (frozen) 37 → trace SFT-2 arm2
79 (81 voted) → retrain-from-base arm3 77 (78 voted) → continue-train
arm4b 83 (85 voted) ungated / 65 fully-gated → arm5 + intent-evidence
gate **87**. Remaining ceiling is compound decode quality (messy
query-compounds, hallucinated second clauses correctly rejected by
echo guard), not gating.

## Context-dependent resolution (obscure references)

Bench (`research/scripts/resolve_bench.py`, 37 cases: aliases,
pronouns, possessives, 2-hop provider chains): baseline 19/37 with
multihop 0/12 — "sales of Solar's provider" could not resolve Solar ->
Solaris LTD -> Helios Energy. Master's `_multihop_answer` already
walks the facts graph for the "the sales of …" phrasing specifically;
the general case (any phrasing, aliases in creates, typo'd owners)
needed a pre-routing resolver.

`_resolve_context` (tools/learn_cmd.py, gate `REBAR_RESOLVE=1`): facts
store first ("Solar" -> "Solaris LTD", "Solaris LTD provider" ->
"Helios Energy"), then record vocabulary (known full name starting
with the alias token). Possessive chains resolve owner-then-relation
so the rationale shows both hops; unknown aliases stay untouched
(never invented). Wired into `handle()` before splitting, rationale
attached as `resolved` + prepended note. Bench after: **36/37**
(multihop 12/12, alias 20/20, pronoun 4/4; the one miss is a bench
scoring artifact on an abstaining delete). No regressions: battery
169/170 precision 18/18, composed probe 87/133 unchanged.
Hardening (`research/scripts/resolve_test.py`, 9 gates) caught span
duplication, re-expansion of resolved values, possessive capture
eating the preceding word, and suffix re-casing ("Ltd"). Ordering
against master's `_multihop_answer` (same facts graph, sales shapes):
it claims sales-shaped turns first on the ORIGINAL text, and
teaching turns are never rewritten (facts store in the user's own
words) — `multihop_test.py` green with resolver on, bench 36/37,
battery 169/170 precision 18/18.

Example trace (the user's case):
  input:  "how much did i spend on solar's provider"
  steps:  ["fact: solar -> Solaris LTD",
           "fact: Solaris LTD provider -> Helios Energy"]
  routed text: "how much did i spend on Helios Energy"

**Source abstraction (phase 3/4, `tools/multisource.py`).** One
reader over memory records, CSV/JSON/Markdown/text/PDF/SQLite files
in the documents tree, and harness-provided databases (paths from
the `DatabaseLayer` manifest or live DB-API connections — the
harness owns connections, users never name paths). The resolver
merges edges/sales across all sources with per-source citations,
dedupes exported-twice sales by record identity (ref, then
entity+date, then shared title), and warns on conflict,
duplicate-amount, stale (>90d), unreadable, and scan-timeout
partial results. Prose relations resolve from paragraph-
reconstructed text (wrapped sentences included) via explicit
patterns only. All 28 multihop gates pass; battery unchanged
169/170 precision 18/18.

**Reasoning limits, stress-measured** (`research/scripts/
multihop_stress.py`, 19 hard cases, all pass): 5-hop chains (cap
raised 4→8), provider comparisons and differences ("which has
more sales, X or Y", "how much more sales of X than Y" — both
sides walked, figures named), ratio shares ("sales of X as a
percentage of sales of Y"), month windows and ranges ("in
November", "last month", "this year", "since June", "between March
and May", "in Q4" — filtered by due/date, stated in rationale),
set aggregates ("total sales of Solar and Lunar" sums both
resolved sides), `$`-formatted amounts, cross-source joins (alias
fuzzy + sheet edge + DB sales), negation abstains, 3-cycles
abstain. Remaining ceilings: compound decode quality on messy
query-compounds (hallucinated second clauses, correctly rejected
by echo guard — a training-data scale problem, not gating; arm6
retrains on 12k fresh verified compounds to test exactly that.
Measured: arm6 (arm5 +1500 steps on rft3, seq 512) scores
91/133 (compound 30/55, dependent 17/18, negation 20/20, single
24/40) vs arm5 87/133 (26/55, 18/18, 20/20, 23/40) — compound
+4, dependent −1; val exact 1.000 at step 1500. Battery for
arm6 measured 169/170, precision 18/18 (gate holds; same
single R146 field-echo miss as arm5).),
and sales shapes only (no arbitrary arithmetic over chains beyond
compare/difference/ratio).

**Intent-arm window (expanding).** The shipped arm trains at
window 128 and the decoder caps requests at 120 bytes. Measured
baseline on wrapped held-out singles (`long_eval.py`, cap raised):
≤120B 5/16 exact, 121–200B **0/16** — the request head falls out
of the carried window. Clean long requests still work via the
rules layer at any length; messy long single clauses do not. The
32k hybrid window belongs to the document/base model, not this
arm. The decoder now earns its ceiling from the arm window
(¾·window, committed). Untrained widening datapoint from arm6w's
runlog start record: arm5 weights at window 512 score val
exact 0.8667 vs 0.9000 at window 128 — a real but non-fatal
drop on short val rows, before any fine-tuning. Direct probe
(arm5 weights, arm_kw window/carry/win_kv set to 512, no
training; `long_eval.py 8`): ≤120B 2/8 (≈ arm5's 5/16) and
121–200B **0/8** — untrained widening does not move the long
bucket at all. RoPE positions beyond 128 are untrained;
fine-tuning is required, per YaRN/
LongRoPE's "scaling needs at least light fine-tuning" and
this repo's earlier 2×-widening collapse.

Measured arm6w (arm5 +1200 steps at seq 1024, window 512, on the
36,218-row `/tmp/reason_long`): val exact 0.967 on short val; battery
169/170 recall, 18/18 precision. Old two-bucket eval: ≤120B 4/16,
121–200B **0/16** vs arm5 5/16, 0/16 — no long-bucket gain. Root
cause was a data confound, not the window: long rows took whatever
crossed 150 bytes, and because singles are short and compounds long,
121–200B rows were 7865 compounds to 90 singles. Length itself
signalled compound, so long-wrapped singles decoded with a
hallucinated second clause (e.g. "add neuromancer to my reading
list and i spent 192 dollars on parking") even though the arm's
auto-ceiling (384B) carried the whole request.

Fixed `long_data.py`: 8400 long rows in balanced quotas, 1400 per
(single/compound × 130–199 / 200–299 / 300–380 bytes), same
deterministic seed, new `/tmp/reason_long_bal`. `long_eval.py` now
constructs all four buckets (≤120, 121–200, 201–300, 301–380) with
eval-only wrappers disjoint from training. Re-baselined on that
eval: arm5 0/16 in every bucket, arm6w 0/16 in every bucket
(0/16 includes hard typo val singles; comparisons are same-eval,
same-arm-recipe).

Measured arm6w2 (arm5 +1200 steps at seq 1024, window 512, on the
36,618-row balanced mix, `/tmp/reason_arm6w2.pt`, weights
3b8ec5597f3f): val exact 0.933 on short val; battery **169/170 recall,
18/18 precision**. Four-bucket eval: ≤120B 1/16, 121–200B 2/16,
201–300B 1/16, 301–380B 2/16 — nonzero in every long bucket where
arm5 and arm6w were 0/16, but not yet usable accuracy. Failures are
still mostly hallucinated second clauses on long-wrapped singles
("add iliad to my reading list and add iliad to my reading list",
"log my aspirin dose at 9am and remember that my wifi is net5") plus
wrong field values, i.e. compound decode quality / long-single share
in the mix, not window visibility (the 384B ceiling carries these
prompts). No 1024 follow-up until the 512 arm clears the long buckets
at a useful rate; the next lever is a long-single-heavy replay mix
(or more steps over the balanced set) with the battery gate.

Serving single-clause repair: `_single_clause_prefix` trims a
hallucinated trailing clause when the user text has no " and " and the
first canonical prefix is echo-valid (gate `REBAR_SINGLE_TAIL=0`
disables). Raw four-bucket eval 6→22/64; battery 169/170, 18/18.
End-to-end through `handle()` (`long_e2e.py`, fresh seeded ToolCtl per
case, expected from the canonical tail): **20/64 with repair vs 8/64
without** (buckets ≤120 8 vs 3, 121–200 6 vs 2, 201–300 4 vs 2,
301–380 2 vs 1).

Arm6w3 launched (21:58, unit `rebar-arm6w3`): continue arm6w2 for 2400
steps at seq 1024 / window 512 on `/tmp/reason_long_v3` (31,055 rows:
15,054 single / 15,054 compound / 947 none; 16,002 long rows balanced
130–380B; long share 51.5%; val 720 incl. 120 long rows). Gates after
training: long buckets, long_e2e, battery.

## What "thinking" can and cannot mean for this system

- It cannot create values: the echo/copy gate and replay still judge every
  proposed byte. Extra serial compute can only change which canonical
  command the arm proposes, never invent a field value.
- It is not a planner: plans already live outside the model
  (system/rebar_plan.py). Recurrence buys depth per byte, not horizon.
- Serving cost is real: K sub-steps multiply decoder latency (K=4 sweep
  wall 126s vs plain-path battery 4s end-to-end); `think_steps=1` / env
  unset is bit-identical and free.

## 15/12/2026: constrained tail, clause detector, hard-negative arm

Instrumentation: `research/scripts/paired_eval.py` (exact McNemar, Wilson,
Fisher, Newcombe RD, BH q) reproduces the old ON/OFF pair: b=14 c=2,
exact p=0.004181 (paired 59 items; 5 gold-abstain rows excluded). Old
unpaired Fisher p=0.01766. `research/scripts/val_v4.py` removed 13 exact
and 2 normalized train leaks from val (585 clean + 120 long = 705; head
15 short + 15 long).

Track 1 (flags off by default): `ByteDFA`/`TrieGrammar`/`CompoundGrammar`/
`TailGrammar` in `organ/grammar.py` (byte-level deterministic tail after
` >> `, max 2 clauses joined by ` and ` or `none`; EOT masked during
trace; strict accepting finish), decoder cache/finish wiring, reason paths
opt-in via `REBAR_CONSTRAIN_TAIL=1`; `REBAR_GRAMMAR_DFA` accelerates plain
paths. arm6w3 with `REBAR_CONSTRAIN_TAIL=1`: long_eval 10/16, 10/16,
10/16, 9/16; battery 169/170 recall, 18/18 precision; long_e2e 27/59
(equal to the then-baseline 27/59). `grammar_dfa_test.py` and
`grammar_utf8_test.py` pass; no regression, so default remains 0.

Track 3 (flags off by default): conservative filler/left-request detector
in `tools/learn_cmd.py` (`REBAR_CLAUSE_GUARD`, `REBAR_CLAUSE_SPLIT`),
repaired `_reason_split` wiring, and `and` treated as structural in
`_echo_ok` (comma/then compounds with canonical `and` tail now pass the
echo gate). Correctness gates: 0/110 val compounds and 0/1793 sampled
train compounds misclassified as filler; 0/13 negation wrong trims;
49/56 long_data and 81/81 long_eval wrapper pairs repaired; 4/4 battery
precision-with-and blocked; detector p95 ~0.31 ms. Controlled end-to-end
with polite-wrapper stripping disabled (same code, `REBAR_POLITE_STRIP=0`):
guard+split 35/59 vs base 35/59 (b=c=0; identical on this suite); with
polite strip on: 49/59 vs 49/59. Default remains 0 (no measured gain on
the suite after polite-strip normalization; kept as opt-in).

Track 2: `research/scripts/hard_neg.py` generated 2,391 validated rows
(S 1,194 with `and` in slot values, C 998 comma/then/semicolon/period
compounds, N 199 abstain; S2 mark/remove-with-and dropped because the
doorman abstains on those; quotas reallocated) plus 164 held-out eval
rows (`hard_neg_eval.py`). Mix v4 at `/tmp/reason_long_v4`: 33,446 rows
(15,053 short + 16,002 long + 2,391 hard; 7.2% hard), val 705 (head
15 short + 15 long). arm6w4 trained from arm6w2 1,200 steps (~113 min):
battery 169/170 recall but **17/18 precision** (P187 "please write a
limerick about databases" leaks as meds query); long_eval **4/16, 5/16,
4/16, 8/16**; long_e2e **48/59** vs arm6w3 49/59 with polite strip on
(exact McNemar p=1, b=1 c=2). Hard-negative eval: 66/164 vs 63/164
baseline; C completion 26.25% vs 8.75% (target >=50% fails), S hit
39.1% vs 57.8%, S split 1.56% vs 3.125%, N false split 0% vs 5%.
**Decision: reject arm6w4 as default (battery precision + long_eval +
C-completion gates fail); keep data/checkpoint as a negative result.**
Final defaults: tail/DFA/clause guard/clause split all 0 (opt-in).
