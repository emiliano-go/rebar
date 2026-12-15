# JEPA representation layer — data audit and positive-pair report

## 1. How `training/intent_data.py` generates examples

Read in full (705 lines). Structure:

- **Canonical operations**: `CANONICALS` defines 14 `(canonical_template,
  paraphrase_bases)` pairs covering 6 tools and 10 actions: shopping
  add/query/mark-bought/remove; expenses spent/query/query-filtered; meetings
  schedule/query; meds log/query; books add/query; facts remember.
  Argument placeholder pools: `SHOPPING_ITEMS` (41), `EXPENSE_ITEMS` (20),
  `PEOPLE` (41), `DAYS` (14), `TIMES` (17), `MEDS` (12), `BOOKS` (15),
  `FACTS` (18 pairs). Each canonical has 5–12 curated paraphrase bases (90
  total). `NO_INTENT` has 42 refusal/negation/off-topic strings.
- **Argument variation**: per sampled row, kwargs are drawn uniformly from the
  pools (`rng.choice`), amounts uniform `rng.randrange(3, 250)`.
- **Messiness**: `messy(base, rng)` applies 0–2 transform families:
  10% clean base, 70% one family, 20% two; families are battery `transform`,
  single typo, `typo_first` (leading verb), `typo_value` (after
  with/on/at/my), `_pps` (2–3 simultaneous word typos), `_reorder`, `_passive_cleft`,
  filler prefix/suffix, upper/capitalize. `text == target` is re-transformed.
- **Positives**: brisk 4000-loop per canonical; target = canonical.format(kw);
  `verify_key(canon, kw)` caches the outcome-relevant fields (item, amount,
  person, normalized date/time, med, book, fact title+value); `verify_combo`
  runs once per key and failed keys are dropped (`dropped_args`); the text is
  `messy(paraphrase_base.format(kw))` and is added without any doorman check.
- **Negatives**: 14000 draws from `NO_INTENT` (+ item/book/person fills),
  passed through `messy`, kept only when the doorman returns
  `status == "abstain"`; all others are dropped. `add(text, "none")`.
- **De-dup and split**: original script splits a random 5% (`max(60,
  len//20)`) into val after shuffling, with no family or argument isolation.
- **`verify_combo(canon, kw)`**: builds a fresh seeded doorman
  (`_fresh_ctl`, `VERIFY_SEED` = battery `SEED` with `shopping.json` replaced
  by one record per `SHOPPING_ITEMS`), runs the canonical formatted text, and
  checks status/tool/action plus the exact promised fields:
  shopping create (created record or pending_confirm changes item), query
  (status done/tool/action only), mark-bought/remove (pending_confirm record
  item and delete action), expenses create (record or pending item+amount),
  spend queries (route only — no item check), meetings create (who/time/date;
  relative dates presence-checked), meds create (title/time), books create
  (title), facts create/edit (title+value in done; only value in pending edit).

**Claim in the proposal: CONFIRMED.** Positive input→target semantic
equivalence relies on curated paraphrase templates plus generator-side
messiness, and is not individually verified. Only the *canonical target*
executes through `verify_combo` (per canonical+args key). Measured on the
generated dataset: sampled 200 positive texts per split through a fresh seeded
doorman — train **85/200 (42.5%)** route to the target tool+action; val
**35/200 (17.5%)**; the rest mostly `abstain` because of typos/fillers and a
few misroute (e.g. `"book time with {p} ..."` → `books`, `"can you get {a}
next time you shop"` → `shopping/query`). Even raw paraphrase bases: 47 of 90
route differently from the canonical before messiness (examples in the probe
output above).

## 2. Dataset built

`research/jepa/data/` — see `README.md` for schema, command, seed, split
checks. Summary: seed 20261215; train 3064 rows (2664 pos + 400 none, 222 ops,
102 family ids), val 700 rows (600 pos + 100 none, 60 ops, 27 family ids);
pairs 4500 train / 1200 val, balanced 1500/1500/1500 and 400/400/400 across
`same_operation`, `same_tool_same_action_diff_item`, `same_tool_diff_action`;
split checks show zero family and zero argument-value overlap; 0 text
conflicts; 18 canonical+args combos dropped by `verify_combo`; 65 negative
candidates dropped as doorman-handled. Generation: 11.1 s pinned `taskset -c 1`.

## 3. Positive-pair caveats

- **Guaranteed equivalent**: canonical target's execution fields via
  `verify_combo`; `same_operation` pairs share the identical canonical target
  string (and op args); `same_tool_same_action_diff_item` pairs differ by
  construction in `diff_arg` while sharing tool+action; `same_tool_diff_action`
  pairs differ in action label by construction.
- **Heuristic only**: every surface `text` and hence every input→target
  equivalence. The texts are template-generated and messy-transformed; no
  verification step parses them, and ~57% (train) / ~82% (val) do not route to
  the target tool+action when replayed through the doorman.
- **Negatives**: filtered by doorman `abstain` at generation time with the
  seeded store; they are only as stable as that seed and doorman version.
- Val is deliberately harder: unseen paraphrase families and unseen argument
  values; val text routing agreement is much lower than train.

## 4. Data bugs / risks found

1. `intent_data.py:54-55`: comment "no coffee: owned by expenses/meetings
   keywords - its canonical misroutes" but `"coffee"` is in `EXPENSE_ITEMS`;
   both coffee expense canonicals verify `True`. Stale comment or unintended
   item.
2. `verify_combo` query branch for `how much did i spend on {b}`
   (lines ~356-357) only checks done/expenses/query and never verifies the item
   filter; `b=""` passes.
3. `verify_combo` uses hardcoded `/tmp/rebar_intent_verify` and recreates it on
   every call — concurrent callers (multiple agents/tests) race; a
   "shopping archive corrupt ... quarantined" warning appeared during our
   probe with other agents active. Generator redirects root in-process only.
4. Fresh empty-ish seeded store: 15/20 `EXPENSE_ITEMS` fail filtered-query
   verification and are silently dropped, capping that canonical's argument
   coverage (only lunch/taxi/coffee/bus/dinner verify).
5. `main()` counts a negative as `kept` before `add()` may reject it as a
   duplicate/battery text (minor overcount).
6. Positives' `text == target` fallback uses `transform(target, rng)` without
   any verification either.
7. Facts pending-edit verification branch ignores the title; not reached by
   the current seed (facts always create done), latent.
8. Original train/val split in `intent_data.py` is random 5% with no family or
   argument isolation — paraphrase families and argument values leak across
   splits in the stock intent data. The JEPA dataset fixes this by construction.

## 5. Top data risks for downstream representation learning

- **Input-side label noise**: texts are not doorman-equivalent; a JEPA encoder
  trained to map messy text → canonical may learn template identity rather than
  semantics for ambiguous bases (e.g. "shopping list: milk" routes to query in
  doorman but is labelled create).
- **Val OOD is severe**: only 17.5% of sampled val texts route to the target
  tool+action; if val accuracy collapses, check whether the encoder learned
  semantics or the doorman's parseability.
- **Filtered expense query coverage**: one canonical only spans 5 item values
  after verification drops.
- **`same_tool_same_action_diff_item` label meaning**: for meetings/facts/meds
  the "item" slot is person/date/time/title/value; use `diff_arg`.
- **Shared `/tmp` race in `verify_combo`** if any caller re-verifies combos in
  parallel.
