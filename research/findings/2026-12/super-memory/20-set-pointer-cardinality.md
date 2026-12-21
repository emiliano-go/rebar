# 20 - Set-pointer cardinality: select all mentions, then count

**Status: VOID (cycle 7).** The pre-registered shortcut control passed the
head's score through unchanged: after permuting entity words across memory
sentences, set F1 was .8753 against .8601 for the unpermuted test, and count
exact .76 against .72. The head is not binding entity identity; it is using a
position/density/repetition shortcut. Do not use the .8978 result as evidence.
The control section below has the exact numbers.

**Claim.** The answer object for multi-session count questions should be a **set
of pointed mentions**, not one answer string and not one ranked pointer. A
32k-param bilinear head over frozen hidden states, trained with a set objective
(binary cross-entropy over candidate mentions), reaches **set F1 .8978** and
**count exact .75** on held-out synthetic tasks. The single-pointer version of
the same head reached only .6625 top-1 and missed its .70 bar. The difference is
the output object: selecting all positives with a threshold is easier than
forcing one winner among them.

**Why this is not incremental.** It is not a better ranker over the same pool.
It changes the answer type from a value to a *pointed set plus its
cardinality*, which is exactly the structure of count, duration, and
"which items" questions. It also explains the ASC-BV failure without invoking
the verifier: the verifier was asked to choose one count from 13; the set head
never chooses one count, it selects evidence and counts.

**Cross-domain inputs.**
- `super-memory/13`: multi-session is pool-bound; `EM = judge = pool recall`.
- `super-memory/17` PPD single-pointer probe: .6625 top-1, below the .70 bar.
- `super-transformers/pass2/09` SpanDecode: pointer top-1 93.97% for literal
  copy spans over frozen states; 68.7% of target bytes are verbatim.
- `super-gap-lme-formation/01`: manufactured pool .514 exact but r@25 .098;
  operand binding is the bottleneck.
- `super-gap-lme-formation/02` CAP: typed program with operands and a
  manufacture certificate.
- `super-decode/01`: row-packed verification makes a batch of pointed
  candidates cheap in weight traffic.

**Pre-registered prediction and kill criterion (stated before the run).**
- Massive-gain prediction: if the set head reaches set F1 >= .75 and count
  exact >= .50 on held-out synthetic count tasks, then count manufacturing is
  viable and a larger real-row test is justified.
- Kill criterion: if set F1 < .50, close the pointer-cardinality branch.
- Secondary: count exact should be close to the fraction of rows whose selected
  set size is right; a large gap between F1 and count exact means the threshold
  is miscalibrated.

**Measured result.**

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python set_pointer_probe.py
# exit 0, 111.6 s
```

| Quantity | Value |
|---|---|
| tasks | 800 synthetic (640 train / 160 test) |
| head | bilinear, 32,768 params, one layer (L7), frozen backbone |
| set precision | .9295 |
| set recall | .8683 |
| set F1 | **.8978** |
| count exact | **.7500** |
| threshold | .05 (tuned on train by set F1) |
| torch threads | 1 (8 threads was 48x slower under host contention: 18.8 s vs 0.39 s per forward) |

The task: memory sentences mention 3-6 entities 1-3 times each; the question
asks about one entity using a **synonym** (bike/bicycle), so lexical overlap
does not identify the target; the label is every mention of the target entity;
the count is the number of selected mentions.

**What it means and what it does not.**
- Measured: the frozen hidden state supports a linear set-selection readout for
  synonym-bound entity mentions, and the cardinality of the selected set is
  exact in 75% of held-out cases.
- Measured: the same head with a softmax single-pointer objective is much worse
  (.6625), so the set objective is doing the work.
- Not measured: transfer to real LongMemEval count rows, multi-entity aggregate
  questions, or a full pool-injection pipeline.
- Not measured: whether the head uses genuine entity binding or a shortcut such
  as sentence position, mention density, or the repeated "the <word>" pattern.
  A shortcut control (shuffle entity words across sentences while keeping
  positions) is required before the larger test.

**Risks.**
- The threshold is tuned on train; test F1 may be optimistic by a point or two.
- One template family and one synonym list; a real row has richer language.
- The head sees candidate positions supplied by a mention detector; on real
  rows, mention detection is itself errorful.
- Count exact .75 is on sets of 1-3 positives; real questions have larger sets.
- A single run, 160 test rows: the 95% interval on count exact is roughly
  .68-.81.

**Next larger test (justified).** Evaluate the same set head on real
multi-session count rows with oracle evidence sessions, using mentions from the
saved evidence text. Kill criterion: set F1 < .60 or count exact < .40. If it
clears, inject the selected-set counts into the saved pool and measure EM. The
shortcut control runs first: shuffle entity words across sentences; if F1 stays
above .80, the head is not binding entities and the result is void.

## Shortcut control (cycle 7): VOID

Command (from `research/prototypes/super-memory/`, `TMPDIR=/data/agent-work/tmp`):

```
N=500 CONTROL=1 /home/eclipse/Documents/GitHub/rebar/.venv/bin/python set_pointer_probe.py
# exit 0, 191.3 s, one torch thread
```

The head is trained on unpermuted examples only. The test set is scored twice:
once unpermuted, once with the entity words permuted across memory sentences
(same positions, same sentence shapes, same mention counts; only which word sits
where changes).

| Test view | Precision | Recall | Set F1 | Count exact |
|---|---|---|---|---|
| unpermuted | .9326 | .7981 | .8601 | .72 |
| entity words permuted | .9297 | .8269 | **.8753** | **.76** |

The pre-registered void condition was "if F1 stays above .80, the head is not
binding entities". It does (.8753). The mechanism is void, the real-row test is
cancelled, and the pool-injection step does not run.

**What would make it a real test next time:** balance mention counts across
entities, apply the permutation as training augmentation (so the head cannot
learn position), hold out entity pairs, and evaluate on permuted test. Only then
does a high F1 indicate identity binding.
