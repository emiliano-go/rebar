<!-- description: Top-level learned tool-decision heads for conversation type, method choice, clause scope and reference source, their data, training and wiring. -->

# Tool-decision heads

These are **top-level heads**, not organelles. Each owns one decision, has a
standalone text/candidate contract, a shipped checkpoint, its own held-out
evaluation, and an on/off ablation. Organs call heads; heads never call
organs. A small NN inside an organ is an organelle and is not listed here.

No head is trained on the 800 BFCL multi-turn episodes or their gold calls.
The open-data and schema-only sources are listed below.

## Head map

| Head | Decision | Checkpoint | Organ caller |
|---|---|---|---|
| Conversation type | `request / social / preference / statement` | `models/conversation_head/conversation_head.pt` | `tool_system/bfcl_mt_agent.py` pre-plan gate |
| Method choice | Which method does this clause request? | `models/method_choice_head/method_choice_head.npz` | `match_method()` on an ambiguous hand-matcher call |
| Clause scope | Is a candidate action `requested`, `condition`, `mode`, `quoted`, or `done`? | `models/clause_scope_head/clause_scope_head.pt` | `organ/mt_goal.py` before goal synthesis |
| Reference source | Which prior/state/current candidate does an argument refer to? | `models/reference_source_head/reference_source_head.pt` | `bfcl_mt_files._primary_file()` before stale state |
| Actionability | Call / no-call / clarify; schema-satisfiable, missing method, missing parameter | `models/actionability_head/actionability_head.pt` + `pair_encoder/` | `bfcl_mt_agent.turn()` per request unit before planning |

Registry entries and environment switches live in `organ/head_registry.py`.
The default is presence for the older shipped heads; a fresh checkout without
checkpoints stays on the deterministic fallback. The local decision heads
above (conversation, method choice, clause scope, reference source, and
actionability) are **opt-in** (`"default": "off"`): shipped checkpoints alone
do not turn them on. The first four were net-negative in the earlier full MT
ablation (84/800 on vs 100/800 off); actionability is awaiting its clean-loop
full MT gate. Every switch accepts `0/false/off/no`
and `1/true/yes/on`.

## Conversation head

- **Data:** MASSIVE 1.1 (CC-BY-4.0; 51 languages, 60 intents, 18 scenarios),
  MRDA/SILICONE (CC-BY-SA-4.0; 5 dialogue acts), MultiWOZ 2.2 (Apache-2.0;
  user dialogue acts such as thank/bye/greet/inform/request).
- **Build:** `training/build_conversation_head_data.py`.
- **Train:** `training/train_conversation_head.py` (GPU; logs its device).
- **Shape:** hashed Unicode char 2 to 4 grams + word uni/bigrams,
  `EmbeddingBag` MLP; task heads for intents (60), general acts (5), MultiWOZ
  acts (17), and the coarse 3-way gate.
- **Held-out (mixed eval):** coarse 94.95%, MRDA act 83.9%, MultiWOZ 71.8%,
  60-way intent 23.4%. The coarse gate is usable; the fine intent head needs
  more examples/GPU before it should drive production decisions.
- **Known gaps:** rare phatic phrases not represented in the open corpora
  (for example “Much appreciated!” / “It’s getting late here”) can still read
  as `request`; preference statements in new domains still use the existing
  memory trigger. Fine-intent training is the next data/scale task.
- **Effect:** the old `_CHATTER_PATTERNS` prefix rule is removed; the concrete
  false-drop “Before embarking …, double-check …” now passes as `request` and
  emits `check_tire_pressure()`.

## Method-choice head

- **Data:** open Glaive/Hermes function-calling rows plus tool schema
  **documents only** (`multi_turn_func_doc`). Schema queries are generated
  from each method's description/parameter names; no episode request or gold
  call is read.
- **Train:** `training/train_method_choice_head.py`.
- **Shape:** listwise-linear ranker over 15 generic text/schema features
  (char/word overlap, name/description/parameter coverage, required coverage,
  phrase, lengths). No `_VERB_FAMILY` or phrase rules are used by the head.
- **Held-out:** top-1 92.1%, top-6 100% on the mixed held-out slice.
- **Wiring:** `match_method()` still produces hand scores and a candidate
  list; when the top two hand scores are within 2.5 and the head's own margin
  is at least 1.0, the head picks among the hand top 3 when the two picks
  agree on read-only vs mutating. Clear hand matches are unchanged. This
  fixes “display the last line” choosing `cat` (11.0) over `tail` (9.75):
  the head ranks `tail` first. The margin/mutability guards prevent
  follow-up context calls from being flipped by a context-free head.

## Clause-scope head

- **Data:** generic synthetic clauses over action names from open function
  rows and schema documents; English, Spanish, French, German, Portuguese,
  with request/condition/mode/quoted/done forms.
- **Train:** `training/train_clause_scope_head.py` (GPU).
- **Shape:** hashed char/word features of `clause || action=<method>`, small
  `EmbeddingBag` MLP; 5-way classifier.
- **Held-out:** 100% on the synthetic template split; the split tests
  templates, not unseen natural language, so treat it as a wiring gate.
- **Wiring:** `mt_goal.synthesize_goals()` skips candidates the head labels
  non-requested. The `'START'` mode mention now labels `startEngine` as
  `mode`, so the fuel clause emits only `fillFuelTank(30.0)`.

## Reference-source head

- **Data:** broad domain-neutral synthetic data: parameter names from open
  function schemas, value kinds (files, cities, ids, numbers, dates, emails,
  symbols, products, users), source tags (`prior_result`, `state`,
  `current_span`, `missing`), candidate counts/orders, and ordinal/
  demonstrative forms in English, Spanish, French, German, Portuguese,
  Italian, Japanese and Chinese.
- **Train:** `training/train_reference_source_head.py` (GPU; batched).
- **Shape:** hashed text + structural dense features (candidate index/count,
  value-in-clause, param-in-clause, source flags) in a small MLP; a local
  parameter-window and token/index binding features preserve “last line of
  the first file” binding rather than matching the nearest ordinal.
- **Held-out:** 88.5% on the cross-domain synthetic split (24k rows, 8
  ordinal languages, 305 parameter names).
- **Wiring:** `_primary_file()` builds the ordered live candidate list,
  asks the head for a source/index, and uses the selected value before
  turn-literal/stale-state injection, requiring confidence >= 0.80. The
  generic `resolve()` API accepts any parameter/candidate list; no file or
  filesystem assumptions exist in the head. This fixes “second file” selecting
  `real_config.py` and “first file” selecting `config.py` even with the
  distractor “last line” in the same clause.
- **Caveat:** if a head is uncertain or off, the organ keeps the existing
  ordinal/state fallback. Generalization is measured on the synthetic
  cross-domain split; new APIs and languages should be added to the held-out
  audit before trusting confidence.

## Actionability head

- **Data:** open Glaive/Hermes function-calling rows, open conversation-type
  rows (social/preference/statement), and synthetic call/missing rows from
  public tool schema documents; missing-method rows include same-API sibling
  tools as hard negatives. No BFCL episode text or gold.
- **Counterfactuals:** full offered schema -> `call/satisfiable`; remove the
  required method -> `clarify/missing_method`; omit a required value ->
  `clarify/missing_param`; open chatter/statement -> `no_call`.
- **Shape:** hashed text encoder + aggregate method-choice features +
  fine-tuned MiniLM pair encoder over request/schema; action and capability
  heads.
- **Build/train/eval:** `training/build_actionability_dataset.py`,
  `training/train_actionability_pair_encoder.py`,
  `training/train_actionability_head.py`, `training/eval_actionability_head.py`.
- **Held-out gate:** `missing_method` recall 0.414, precision 0.814;
  false-block 0.037; no-call precision 0.999; missing-param recall 0.981.
- **Wiring:** `turn()` evaluates each sentence-sized request unit against the
  currently offered catalogue, skips high-confidence `no_call`, queues
  `missing_method` commitments, and otherwise uses the deterministic planner.

## Measured effect

On the official MT dev split (100 episodes), the current heads reach
**22/100** valid episodes (prior recorded baseline 19/100; all four heads
off 17/100). The four target failures were checked directly: `base_99` turn 2
emits `check_tire_pressure()`, `base_75` turn 0 emits only
`fillFuelTank(30.0)`, and `base_35` turns 0/1 emit `tail(config.py, 1)` and
`cat(real_config.py)`. `base_35` turn 0 still has an extra `find` call; that
is outside the four heads/selector fixes.

## Training and checks

Run the trainers with the repository venv; they select CUDA automatically and
print `device cuda` in the report. The recent runs all used CUDA.

```bash
.venv/bin/python training/build_conversation_head_data.py
.venv/bin/python training/train_conversation_head.py --epochs 6
.venv/bin/python training/train_method_choice_head.py --epochs 60
.venv/bin/python training/train_clause_scope_head.py --epochs 4
.venv/bin/python training/train_reference_source_head.py --n 24000 --epochs 5
```

Reports land under `/data/agent-work/tmp/*_head_report.json`; checkpoints are
under `models/<head>/`. The checks are:

```bash
PYTHONPATH=tool_system:. .venv/bin/python -m unittest tests.test_tool_decision_heads tests.test_mt_fixes tests.test_head_registry
PYTHONPATH=tool_system:. .venv/bin/python bench/mt_conversation_examples.py
```
