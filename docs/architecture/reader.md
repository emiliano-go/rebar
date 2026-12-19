# Learned reader and deterministic verifier

Two components answer the same question from opposite directions. The
**reader** is a small learned reranker: given a question and a candidate
passage, it scores how likely the passage is to answer it. The **verifier** is
deterministic: given a question, an answer and the evidence, it says whether
the answer is supported, whether it has the asked shape and unit, and whether
the evidence disagrees with it.

They are deliberately separate. A learned score ranks; it does not explain.
A verifier explains; it does not generalise. The reader proposes and the
verifier disposes, and either can be disabled without touching the other.

## The reader

### What it scores

The hashed cross-encoder is the same in training and serving:

```
score = dot(mean(q_emb), mean(d_emb)) + mean(i_w) + bias
        + sum over features of f_w[offset + bucket(question, passage)]
```

* tokens are `token::tokenize` output (word runs, lowercased, length >= 2),
  capped per side;
* hashes are FNV-1a;
* the interaction bucket is `((h_q * FNV_PRIME) ^ h_d) % i_buckets`, written
  as a mix so a training batch can broadcast it;
* the feature term is one weight per structured bucket, so a feature can be
  added or removed without touching the hashed tables.

### The six features

The feature functions live in `organ-rs/src/reader_features.rs` (serving
authority) and `training/reader_features.py` (trainer). The bucket counts,
the stop list and every bucket function are duplicated on purpose, and
`training/reader_feature_fixtures.json` is read by both test suites: editing
one side alone fails the other.

| feature | buckets | what it separates |
|---|---:|---|
| `date` | 9 | question date vs passage date: same day, week, month, year, far past, future, explicit target, unknown |
| `speaker` | 4 | who the question is about vs who said the passage |
| `qtype` | 16 | question shape (date/number/person/place/preference/yes-no/duration/other) x whether the passage can support it |
| `unit` | 7 | units asked for vs units present (time, money, distance, mass, percent) |
| `validity` | 6 | current/past/update/conflict cues and recency |
| `coverage` | 6 | share of the question's content words present, exact phrase |

Nothing in a feature reads an archive, allocates per hit beyond the token
vectors the hashed side already builds, or looks at another session.

### Artifact and negotiation

The artifact is magic, a JSON header and little-endian f32 arrays:

```
ORGRDR1\0 | u32 header length | header | q_emb | d_emb | i_w | [f_w] | bias
```

Version 1 has no `f_w` and no feature fields; version 2 appends one weight per
feature bucket and names them. `ReaderModel::from_bytes` accepts both, so an
old artifact loads and scores exactly as it did. A version-2 header names its
features, and negotiation keeps only names the binary knows:

* an unknown feature name is skipped by name, but its weights are still
  consumed, so a newer artifact cannot shift an older binary's array;
* an empty request means "everything the artifact has"; a request with no
  known name means "none", which is different and is not silently widened;
* the order is always the artifact's, so two callers asking for the same set
  in a different order score identically.

Without a model the same request runs the deterministic heuristic weights and
the reply says `"mode":"heuristic"`: a deployment with no artifact degrades to
an explainable order instead of an error.

### Training data and splits

`training/reader_synth.py` generates memory-shaped conversations: sessions
with dates, turns with speakers, facts that are later updated, distractors
that share words, negated statements, durations, money, and general
(non-memory) arithmetic rows. It reads nothing from LongMemEval.

`training/reader_splits.py` assigns splits by whole document and whole
question template (never by row), hashes every generated question and answer
against the LongMemEval oracle, and writes a manifest with a digest. A row
that collides with LongMemEval is dropped before the manifest is built, and
the count is reported; the manifest still refuses anything contaminated that
reaches it. The digest freezes the split, so a number cannot silently change
because a file was edited.

### Objective

`training/reader_train_v2.py` trains with ListNet plus a pairwise logistic
term:

* **ListNet**: KL between the softmax over the candidate scores and the
  softmax over their relevance, at a temperature;
* **pairwise**: `softplus(-(s_pos - s_neg))` over every (positive, negative)
  pair a group carries.

`reader_student.train_student` also keeps the older distillation loss as the
default for the version-1 pipeline, so the existing reranker recipe is
unchanged.

### Serving properties

* **Deterministic**: integer hashing, fixed array order, f32 arithmetic in one
  order; the parity fixture in the Rust tests and `score_numpy` in Python must
  agree to f32 rounding.
* **Bounded latency and RSS**: tokens are capped per side, the parameter count
  is capped at load (`FEATURE_BUCKET_CAP` bounds a malformed header), and one
  score touches only the loaded arrays.
* **Session isolation**: the reader holds no session state. `reader-rerank`
  is one JSON request on stdin and one reply on stdout, then the process
  exits; two calls cannot share anything.
* **Feature negotiation**: see above.
* **Heuristic fallback**: `--heuristic` scores with fixed weights, no model.

Measured on this machine with the shipped v2 artifact and 64 candidates per
request (each candidate truncated to the token cap): **36.5 ms median** for a
whole `reader-rerank` batch, **13.2 MB peak RSS** in the child. One request is
one process, so the batch is the unit of both latency and memory.

## The verifier

`tool_system/reader_verifier.py` runs seven independent checks:

| check | question it answers |
|---|---|
| `groundedness` | are the answer's content words and numbers in the evidence? |
| `operand` | is every number present, or recomputable from evidence numbers? |
| `type` | does the answer's shape fit the question's shape? |
| `unit` | is the answer's unit the dimension that was asked for? |
| `date` | is any answer date after the question date, or a date answering a duration question? |
| `conflict` | when versions disagree, is the answer a maximal one? |
| `supersession` | does the answer name a value that a later row replaced? |

The confidence is a weighted pass fraction; `calibrate` sweeps it against a
target precision and returns the best threshold plus a reliability curve. Two
policies use it:

* `conservative` (default) acts only when grounding, operand and type fail
  together, and ignores a confidence threshold of 0 - the one rule that
  changed nothing correct in the full-500 replay;
* `strict` acts on any hard failure or a stale version.

A replacement is only accepted when the old answer fails a blocking check and
the new one passes all of them with a higher confidence. The verifier never
consults a style judge and never rewrites an answer on its own.

## Flags

| flag | default | effect |
|---|---|---|
| `REBAR_READER_STAGE` | off | master switch for the post-answer stage |
| `REBAR_READER_RERANK` | off | the learned rerank step (needs a model and binary) |
| `REBAR_READER_MODEL` | - | path to a reader artifact |
| `REBAR_ORGAN_BIN` | `rebar-organ` on PATH | the binary that serves the model |
| `REBAR_READER_RERANK_MARGIN` | 0.05 | minimum score gain before an answer is replaced |
| `REBAR_READER_VERIFIER` | off | the verifier step |
| `REBAR_READER_VERIFIER_POLICY` | `conservative` | `conservative` or `strict` |
| `REBAR_READER_VERIFIER_THRESHOLD` | 0 | confidence floor; 0 disables the confidence gate |

Everything is off unless asked for, and the stage records what it decided on
the result (`reader_stage`) and the row.

## Ops

1. Build the serving binary: `cargo build --release --bin rebar-organ` in
   `organ-rs/` (use an isolated `CARGO_TARGET_DIR`; a shared target dir can
   serve another worktree's binary).
2. Inspect an artifact before deploying it:
   `rebar-organ reader-info --model reader-v2.bin` prints its parameters,
   feature names and any feature the binary does not know.
3. Check one pair: `rebar-organ reader-score --model ... --query Q
   --doc-text D --question-date ... --speaker user` prints the score, the
   mode and the feature buckets.
4. Enable the stage with the flags above; leave `REBAR_READER_RERANK` unset
   unless a gate has accepted it.
5. Roll back by unsetting `REBAR_READER_STAGE`: nothing persisted, no restart
   of a stateful service is needed.
6. Watch `reader_stage` on each row and the summary counters
   (`cases`, `rerank_applied`, `decisions`). A missing model or binary is
   reported as a reason in the record and the step is skipped, never a failed
   turn.

## Measured gates

Synthetic reader (2400 generated cases, 302 held-out test groups):

| arm | MRR | R@1 |
|---|---:|---:|
| full v2 | 0.802 | 0.669 |
| hashed only (features zeroed) | 0.658 | 0.371 |
| without `date` | 0.661 | 0.371 |
| without `qtype` | 0.735 | 0.570 |
| without `speaker` | 0.755 | 0.593 |
| without `unit` / `coverage` / `validity` | 0.802 | 0.669 |

LongMemEval replay (paired by qid over stored results; the full row is the
existing baseline run, the variants are fresh heldout runs of this branch):

| arm | split | changed | gained | lost | net | gate |
|---|---|---:|---:|---:|---:|---|
| verifier `conservative` | full 500 | 4 | 0 | 0 | 0 | pass |
| verifier `conservative` | heldout masked | 0 | 0 | 0 | 0 | pass |
| verifier `conservative` | heldout shuffled | 0 | 0 | 0 | 0 | pass |
| verifier `strict` | full 500 | 246 | 7 | 72 | -65 | **reject** |
| reader rerank, margin 0.2 | full 500 | 168 | 0 | 41 | -41 | **reject** |
| reader rerank, margin 0.2 | heldout | 34 | 0 | 5 | -5 | **reject** |
| reader rerank, margin 0.2 | heldout masked | 1 | 0 | 0 | 0 | pass |
| reader rerank, margin 0.2 | heldout shuffled | 35 | 0 | 6 | -6 | **reject** |

The masked run is the anti-benchmaxxing control: with the evidence sessions
removed it scores EM 0 on 83 answerable cases, as it must. The shuffled run
keeps the sessions, reordered, and scores EM .181.

A live 3-case smoke of the stage (rerank + verifier on) reproduced the replay:
0/3 correct against 2/3 for the same cases without the stage, because the
rerank replaced three answers with dates. That is why no full-500 run of the
enabled stage was spent: the gate rejected it offline and the smoke confirmed
the direction.

The calibration found no confidence threshold that reaches 90% precision, and
the confidence distributions of correct and wrong answers are the same
(mean 0.806 vs 0.807). The deterministic verifier can check support; it cannot
tell a correct LME answer from a wrong one, and the gate says so.

**Decision**: the reader and the verifier ship disabled. The rerank and the
strict verifier fail the zero-net-loss gate, and the conservative verifier is
neutral, not positive. Enabling either today would trade a measured risk for
no measured gain.

## Reproduce

```
# Rust + Python parity and unit tests
cd organ-rs && CARGO_TARGET_DIR=/data/agent-work/tmp/target-reader3 cargo test --release
python3 training/reader_features_test.py
python3 tool_system/reader_verifier_test.py

# train the v2 reader (GPU venv has torch)
~/.venvs/rebar-gpu/bin/python training/reader_train_v2.py \
    --count 2400 --epochs 10 --lr 2e-3 --no-early-stop \
    --out-dir /data/agent-work/tmp/reader-v2-final

# the paired gates (exit 2 is the rejection)
python3 tool_system/reader_replay.py RESULTS.json --verify --policy strict --gate
REBAR_ORGAN_BIN=... REBAR_READER_MODEL=... \
    python3 tool_system/reader_replay.py RESULTS.json --rerank --margin 0.2 --gate
```

## Residual

* Synthetic-only training does not transfer to LME; the rerank gate confirms
  it on 500 cases rather than assuming it.
* The feature ablations are serving-time ablations (one feature's weights
  zeroed), not six retrained models.
* `unit`, `coverage` and `validity` show no marginal contribution at this
  scale; they are kept because the contract is versioned and a larger run can
  measure them again.
* The full-500 replay uses the existing baseline run's stored results; a live
  paired run of an enabled stage was not needed because the gate rejected it
  offline first.
