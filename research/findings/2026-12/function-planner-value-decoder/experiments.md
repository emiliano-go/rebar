# Function planner value decoder - independent review

Worktree `/data/agent-work/wt-value-decoder-review`, branch
`opt/value-decoder-review`, reviewed commit `71768b56` ("Add generative value
decoder to the function planner").  Date 2026-12-23.

Scope: `model/function_planner.py`, `training/function_planner_data.py`,
`training/train_function_planner.py`, `training/eval_planner_bfcl.py`,
`training/function_planner_eval.py`, `tests/test_function_planner.py`, and the
BFCL adapter `tool_system/bfcl_official.py`.

## E1 (MEASURED) Reproduction of the reported numbers

Encoder: frozen ModernBERT-base + `modernbert_4head`; head 3.88M parameters
at `max_spans=8`.  Training data: the 18 jsonl files the author used, 12880
rows read, 8046 kept after the BFCL identity guard.  Held-out: the 420-row
guarded Savant `live_multiple` split (the author reports on a 200-row slice).

| claim | reproduced | note |
|---|---|---|
| decomposition coverage 86.7% | **86.7%** exactly | same-sample (3074 rows) at K=4/L=12 |
| objects 1.6% | 4.3% | small definitions differ (row subset) |
| arrays 51% | 55.9% | same |
| 42/200 held-out rows with action targets | **42/200** (47 params) | exact |
| action seq 32.7%/38% exact | only with oracle spans | teacher-forced (gold spans) 19/47 = 40.4%; runtime 2/47 = 4.3% |
| official simple baseline 62.00 | **62.00** (248/400) | exact |
| official multiple baseline 49.50 | **49.50** (99/200) | exact |
| official live_multiple baseline 20.13 | **20.13** (212/1053) | exact |
| official simple planner fallback 63.5-64.5 | 64.00 (gpu10) | same harness, default thresholds |
| official multiple planner fallback 50.5-52.5 | 51.00 (gpu10) | same |

The coverage and held-out action-row numbers reproduce.  The action-sequence
exactness does not: it is an oracle-span measurement of the decoder alone.
The baseline and fallback BFCL numbers reproduce once the harness environment
is fixed (see F4).

## E2 (MEASURED) Findings

Severity: critical = wrong in the shipped path; important = wrong under
common conditions or makes a measurement untrustworthy; minor = robustness.

### F1 (important) Completion heads were dead at runtime
`encode_planner_example` (the prompt builder shared by training and
`FunctionPlanner.generate`) put only `param_names` in `meta`.
`decode_planner_calls` reads `param_enums` and `param_families` to fire the
enum and boolean heads, so in the official harness both heads could never
fire; they only worked in the training/eval path where `build_example` adds
those keys.  Fixed by emitting `param_decls`, `param_enums` and
`param_families` from the shared encoder.

### F2 (important) Multi-span indices did not align with the action vocabulary
Training assigns fragment k to pointer head k (action `COPY k+1`).
`_select_spans` then sorted the selected spans and dropped gated/overlapping
ones, so at inference `COPY k` meant the k-th *surviving* span, not head k:
one suppressed head shifted every later copy.  Fixed by keeping a
head-indexed list with `None` for missing heads; the action decoder masks
exactly those slots.

### F3 (important) Sub-token copy targets
The decomposition is character-level, but the pointer copies whole tokens.
On 3074 rows, 126/3080 assigned fragments had a token text that normalises to
a different value than the fragment ("b" -> " Uber", "3" -> " 350").  The
fallback pointer path had the same problem without any check.  Fixed by
`token_text_matches`: a target is kept only when the copied token text
normalises to the same value; tests use a word tokenizer with leading-space
tokens (`WordTokenizer`) because the existing `FakeTokenizer` (one token per
character) cannot expose this.

### F4 (important) Planner fallback silently did nothing in the official harness
Two independent causes, both silent:
1. `_schema_decode` caught every planner exception and returned `[]`;
2. putting the whole bfcl venv on `PYTHONPATH` shadows the torch venv's numpy,
   so `import torch` fails inside the harness
   (`No module named 'numpy.core._multiarray_umath'`).
Planner-fallback runs were therefore byte-identical to the baseline
(62.00/49.50 reproduced, no `decoded` rows).  Fixed by printing the exception
and by exposing only `bfcl_eval`/`mpmath` through a symlink directory.  This
is what makes the 64.00/51.00 numbers above real.

### F5 (important) `bool_target` cast
`int(bool("false"))` is 1.  Gold booleans written as strings trained the
polarity head to the wrong class.  Fixed with `_as_bool`, which returns None
for non-boolean text.

### F6 (important) Action loss OOMed the card
`action_logits` ran the GRU over every `[B,T,S,P]` position (most have no
target): a 16-step GRU over ~2000 sequences.  It OOMed on the 8GB RTX 3070.
Fixed with `action_batch_loss`, which gathers only supervised positions
(typically 10x fewer sequences).

### F7 (important) Overlapping fragment occurrences
`_find_fragment` always returned the first occurrence, so distinct fragments
could only be realised on overlapping spans (46/2711 values), which the
pointer refuses.  Fixed with `assign_fragment_spans`, which assigns one
distinct non-overlapping occurrence per fragment in query order and rejects
the decomposition otherwise.

### F8 (moderate) Literal vocabulary too small
`VALUE_LITERALS` had 22 characters; JSON containers, paths and escaped
strings need the rest of ASCII punctuation.  Extended to all printable
punctuation (plus tab), which is a prerequisite for the object/array gains.

### F9 (moderate) Greedy decomposition preferred noisy 1-char copies
"true" decomposed into copies of "t", "ru", "e" scattered over the sentence
instead of the literal `true`, creating nonsense multi-span targets for
booleans.  Fixed by preferring a literal when the copy is a single unbounded
character.

### F10 (moderate) `max_actions` off by one
A decomposition of exactly `max_actions` actions was rejected although it fits
with STOP in the last slot.

### F11 (moderate) Action decode masking order and STOP
`_decode_actions_batch` computed `log_softmax` before masking spans, so the
reported mean log-probability ignored the mask, and a sequence that never
emitted STOP at `max_actions` was still accepted.  Masks are now applied
first and unfinished sequences get `-inf` confidence.

### F12 (moderate) Array values never reassembled from several spans
The first copied span won before the array branch ran, so a multi-span array
binding was reduced to its first item.  `_assemble_array` now runs before the
first-span fallback and can use the decoder's own span selection.

### F13 (moderate) Action text could displace a correctly typed pointer value
`_choose_argument_value` now accepts an action sequence only when it coerces to
the declared type; otherwise the pointer value is kept.

### F14 (moderate) Enum "none" class could index a real enum
When a schema lists more enum values than the head has classes, the last class
("no enum value") was `< len(enum)` and could return `enum[max_enum]`.  Bound
by `probs.shape[0] - 1`.

### F15 (moderate) No best-checkpoint selection
Only the last epoch was saved.  The val call EM peaks early (epoch 8 of 12
here).  The trainer now saves the best epoch by `(call_em, args_acc)` and
keeps the final weights under `final_state_dict`.

### F16 (moderate, measurement) BFCL firewall covers only 2 of the reported splits
`eval_guard.BFCL_V3_FILES` is `simple` + `irrelevance`, but the reported
numbers include `multiple` and `live_multiple`.  Of the 452 functions in
`live_multiple`, 186 also appear in training rows under this guard.  A
leakage-free checkpoint needs the guard extended to every reported split
(that keeps 5467 instead of 8046 training rows) and a retrain.

### F17 (minor) Local BFCL loader hardcoded the v4 answer path
`load_bfcl_split` looked for `possible_answer/BFCL_v4_<split>.json` even on the
v3 tree.  Falls back to `BFCL_v3_<split>.json` now.

### F18 (minor) Checkpoint shape mismatch crashed loading
A checkpoint whose action vocabulary or span count differs from the built head
raises even with `strict=False`.  `load_head_state` drops shape-mismatched
tensors and the caller disables that path; old checkpoints still load.

### F9b (minor) Dropped calls were not counted
Calls beyond `max_calls` were silently discarded; the stats now report
`dropped_calls`.

### F20 (minor) Gate scalar read on a grad tensor
`float(gate[k])` warned; now `gate[k].detach()`.

### Not a bug (checked)
- The query-relative offsets are correct: `_select_spans` indexes the query
  slice, and `query_offsets` is the query-only offset list.
- `span_start` targets are `query_start + tok`, consistent with the pointer's
  absolute source indices.

## E3 (MEASURED) Before/after

Decomposition coverage, same 3074-row sample, same code:

| | K=4/L=12 | K=8/L=16 |
|---|---|---|
| overall | 86.7% | **90.9%** |
| object | 4.3% | **15.7%** |
| array | 55.9% | **75.7%** |
| string | 92.9% | 94.8% |
| boolean | 99.0% | 99.0% |

On the full guarded training set at K=8/L=16 (span *or* action target):
overall 90.9%, object 26.1%, array 79.9%, boolean 99.5%, string 91.4%,
integer 98.9%, number 98.2%, other 99.8%.

Held-out Savant live_multiple, first 200 guarded rows, same decode code
(gpu10's action decode is disabled because its literal vocabulary predates
this review):

| checkpoint | call_em | tool_em | args_acc | span recall | pointer value exact |
|---|---|---|---|---|---|
| gpu7 (single span, 20 ep) | 12.0 | 36.5 | 20.9 | 55.8 | 242/391 |
| gpu10 (multi span K=4, 12 ep) | **15.5** | 36.0 | 16.7 | **68.1** | **264/391** |
| fixed (K=8, best ep 8) | 14.0 | 35.5 | **20.7** | 62.7 | 260/391 |

Action decoder on the fixed checkpoint: sequence exact 364/391 (93.1%)
teacher-forced and 363/391 (92.8%) at runtime with the pointer's spans, with
94.8% action-token accuracy.  With the original multi-action-only targets the
same measurement was 19/47 (40.4%) teacher-forced and 2/47 (4.3%) runtime.
Re-running the fixed checkpoint with the action decoder off gives identical
held-out values: the decoder is now accurate but does not yet change the
answer, because most of its sequences are single copies the pointer already
produced.

Official BFCL v3 (`tool_system/bfcl_official.py`, same harness, planner
fallback mode with default thresholds 0.5/0.5):

| split | baseline | gpu10 fallback | fixed fallback |
|---|---|---|---|
| simple | 62.00 (248/400) | 64.00 (256/400) | **65.25** (261/400) |
| multiple | 49.50 (99/200) | 51.00 (102/200) | **51.50** (103/200) |
| live_multiple | 20.13 (212/1053) | 21.18 (223/1053) | **21.46** (226/1053) |

The author's committed-checkpoint numbers were 63.50/50.50/21.27; this
reproduction gives 64.00/51.00/21.18 (same checkpoint, same config, small
run-to-run differences in the harness shortlist path).  The fixed planner
improves all three over the previous multi-span checkpoint and over baseline.
The 65.25 and 51.50 were re-run after the last code change and reproduced
exactly.  Tuning the thresholds on the Savant slice (`call=0.6, presence=0.3`,
which looked best there) gave 64.50 on simple - worse - so the default
0.5/0.5 is kept and the sweep result is treated as slice noise.

## E4 What genuinely works

- The action language is learnable from this data: 93% exact sequences once
  every decomposable value supervises the decoder (single copy + STOP).
- The multi-span pointer does select several spans: span recall 68.1% (K=4)
  vs 55.8% (single span), and the gate suppresses unused heads.
- Array values: 55.9% -> 75.7% decomposable, and arrays are now assembled
  from several spans instead of the first one.
- Object coverage improves 4.3% -> 15.7% from punctuation literals plus the
  larger span/action budget, but stays the weak family.
- The BFCL baseline and fallback numbers are reproducible exactly.

## E5 Remaining blockers

1. Pointer quality: span recall 63-68% and first-span value exactness ~66%
   cap everything downstream; held-out call EM stays at 14-16%.
2. Tool selection and call multiplicity did not improve (tool EM ~36%).
3. Objects: 26% coverage.  They need a structural program (schema key from
   the declaration, leaf values from spans, deterministic JSON reassembly)
   rather than free-text action sequences.
4. The action decoder adds no end-to-end value: it is conditioned only on the
   parameter state and cannot inspect the text it copies.  Conditioning it on
   the selected span representations is the next architectural step.
5. BFCL function-schema overlap with `multiple`/`live_multiple` training rows
   makes those two numbers optimistic; a leakage-free retrain is needed.
6. The query is truncated to `max_length // 2` tokens (256 at 512), which can
   remove the value from long live_multiple requests.
7. The official harness environment (numpy shadowing) and the shared 8GB GPU
   make runs fragile; official runs import the working tree at process start,
   so they must not overlap code edits.

## E6 Next experiments (cheap to expensive)

1. Threshold sweep on held-out: `call=0.6, presence=0.3` gave call_em 16.5%
   and args 20.0% (vs 14.0/20.7 at 0.5/0.5), but on official simple it scored
   64.50 vs 65.25: tried and rejected, the Savant slice does not transfer.
2. Retrain with the full BFCL guard (5467 rows) and compare honestly.
3. Condition the action decoder on span representations; then re-measure with
   action decode on/off.
4. Object leaf program: K spans as leaves in schema-property order plus a
   deterministic composer; measure object coverage and BFCL dict args.
5. Longer query budget when few tools are offered.
