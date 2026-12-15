# JEPA representation dataset (Rebar intent data)

Built from `training/intent_data.py` without modifying repo source.

## Files

| file | rows | what |
|---|---|---|
| `train.jsonl` | 3064 | 2664 positive + 400 negative ("none") |
| `val.jsonl` | 700 | 600 positive + 100 negative |
| `pairs_train.jsonl` | 4500 | 1500 `same_operation`, 1500 `same_tool_same_action_diff_item`, 1500 `same_tool_diff_action` |
| `pairs_val.jsonl` | 1200 | 400 of each relation |
| `summary.json` | — | machine-readable counts, split checks, verification drops |
| `build_dataset.py` | — | generator (deterministic seed 20261215) |

Command (pinned, CPU only, ~11 s):

```
cd /home/eclipse/Documents/GitHub/rebar
taskset -c 1 python3 research/jepa/data/build_dataset.py
```

Seed: `20261215` (row RNG), `20261216` for negatives.

## Row schema (`train.jsonl`, `val.jsonl`)

```json
{"text": "DELETE PEANUT BUTTER FROM THE LIST",
 "tool": "shopping", "action": "delete",
 "target": "remove peanut butter from my shopping list",
 "template_family": "3:4",
 "split": "train",
 "op_id": "3:a=peanut butter",
 "canon_id": 3,
 "args": {"a": "peanut butter"},
 "intent": "positive"}
```

- `tool` / `action` are the canonical's doorman tool and action, parsed from
  `intent_data.trace_prefix` ("tool X | action Y").
- `target` is the exact canonical string the decoder is trained to emit.
- `template_family` = `canon_id:paraphrase_base_index` (or `no_intent:<base_index>`).
- `op_id` identifies the underlying operation: canonical + argument values.
  Multiple rows with the same `op_id` are independent surface views of the same
  operation (12 views/op train, 10 views/op val).
- `intent` is `positive` or `none`; negatives have `tool=action=target="none"`
  and `canon_id=-1`. `args` is the kw dict used to format the template.

### Pair schema (`pairs_train.jsonl`, `pairs_val.jsonl`)

```json
{"text_a": "...", "text_b": "...",
 "relation": "same_tool_same_action_diff_item",
 "diff_arg": "p",
 "split": "train",
 "op_a": "...", "op_b": "...",
 "tool": "meetings", "action": "create",
 "tool_a": "meetings", "action_a": "create",
 "tool_b": "meetings", "action_b": "create"}
```

- `same_operation`: same `op_id` (same canonical target and args), two different
  surface texts.
- `same_tool_same_action_diff_item`: same canonical (thus same tool+action),
  different argument values; `diff_arg` names the changed slot (`a` item,
  `b` expense item, `p` person, `d` date, `t` time, `m` med, `bk` book,
  `n` amount, `c`/`v` fact title/value).
- `same_tool_diff_action`: same tool, different action (e.g. shopping
  create vs query vs edit vs delete). `tool`/`action` on the pair are `a` side.

## Split discipline

- Paraphrase template families are partitioned whole to train or val: for each
  canonical, bases with `(index+1) % 4 == 0` go to val (at least one per
  canonical). No family appears in both splits.
- Every argument pool (`a`, `b`, `p`, `d`, `t`, `m`, `bk`, `facts`, amounts
  `n`) is shuffled and split 80/20 train/val. No argument value crosses splits.
- Texts are globally unique across both splits (`seen_text` dedupe); 0 conflicts
  (same text assigned two different targets).
- `summary.json["split_checks"]` records `family_overlap: []` and every
  `arg_overlap: {k: []}` for the final build.

Counts (from `summary.json`):

| split | rows | positive | negative | ops | families |
|---|---|---|---|---|---|
| train | 3064 | 2664 | 400 | 222 | 102 |
| val | 700 | 600 | 100 | 60 | 27 |

Rows by tool — train: shopping 1104, expenses 432, meetings 396, meds 396,
books 156, facts 180, none 400. Val: shopping 250, expenses 100, meetings 100,
meds 70, books 40, facts 40, none 100.

Pairs: train 1500/1500/1500; val 400/400/400. `same_tool_same_action_diff_item`
diff_arg spread (train): a 505, b 307, bk 168, c 165, d 158, m 155, t 13, n 15,
p 11, v 3. `same_tool_diff_action` action pairs cover create/query, create/edit,
create/delete, edit/query, delete/query, delete/edit (shopping 898, expenses 152,
meds 151, books 150, meetings 149 in train).

Generation drops: 18 (canonical, args) combos failed `verify_combo` and were
omitted: 15 of 20 `how much did i spend on {b}` items (only lunch, taxi,
coffee, bus, dinner verify against the fresh seeded doorman), 1 each for
canon 2 (mark bought), 3 (remove), 4 (spent) — see `summary.json`. 65 negative
candidates were dropped because the doorman handled them (only `abstain` kept).

## Positive-pair caveats

- **Guaranteed**: the canonical `target` executes through a fresh seeded
  doorman with exactly the promised fields (`verify_combo`), per verified
  `(canonical, kw)` key. `same_operation` pairs share that target string.
- **Heuristic**: the `text` side of every positive row. `intent_data.messy`
  transforms a curated paraphrase base; neither base nor messy result is run
  through the doorman. Sampled 200 positive texts per split through the
  doorman: train 85/200 (42.5%) route to the same (tool, action), val 35/200
  (17.5%); most of the rest `abstain` under typos/messiness and a minority
  misroute (e.g. "book time with {p}" → books, "can you get {a} next time you
  shop" → shopping query). Semantic equivalence of input→target is by
  generator construction, not verified.
- `same_tool_same_action_diff_item` pairs are guaranteed to differ in
  `diff_arg` and share tool+action labels by construction; surface texts are
  still heuristic.
- `same_tool_diff_action` pairs are guaranteed to differ in action label by
  construction.
- Negatives are doorman-`abstain` on the exact text at generation time with the
  seeded store; a different store or an unseeded doorman can route them.

## Data bugs / risks in `training/intent_data.py` (not modified)

1. Line 54 comment says "no coffee: owned by expenses/meetings keywords - its
   canonical misroutes" but `EXPENSE_ITEMS` line 55 includes `"coffee"`. Both
   "i spent N dollars on coffee" and "how much did i spend on coffee" verify
   `True`; the comment is stale or the item is unintended.
2. `verify_combo` for `how much did i spend` / `how much did i spend on {b}`
   only checks status/tool/action, not that the item filter was parsed:
   `verify_combo("how much did i spend on {b}", {"n":25, "b":""})` returns
   True. Not an arg-checked verification.
3. `verify_combo` uses hardcoded `/tmp/rebar_intent_verify` and recreates it
   (`shutil.rmtree` + seed dumps) on every call; concurrent callers race and
   can quarantine/corrupt the archive (observed a "shopping archive corrupt ...
   quarantined" warning during a probe). Our generator redirects it to a private
   root via monkeypatch only in its own process.
4. Fresh seeded store makes filtered expense queries abstain for most
   `EXPENSE_ITEMS` (15/20 dropped), which silently caps that canonical's
   argument coverage in generated data.
5. `main()` increments `kept` for every abstain before `add()` dedupe/battery
   exclusion, so its printed negative count can overstate rows written
   (minor).
6. Positives: when `text.lower() == target.lower()`, the fallback
   `text = transform(target, rng)` is also not verified against the doorman.
7. Facts pending-edit verification branch checks only the new value
   (`ch.get("value")`), not the title, if a fresh seeded store ever routes a
   fact to `pending_confirm` edit.
