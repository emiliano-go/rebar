<!-- hand written -->

# What "learns at runtime" means

The line under the logo is a claim about where rebar's knowledge lives, not a claim that the network retrains itself while you use it. The decoder's weights never change at runtime: nothing in the serving path takes a gradient step on the 3,079,826-parameter byte model. What changes is everything around it, and that surrounding state is what makes the system behave differently after it has been used.

## The sentence, stated precisely

A model that learns at runtime, here, means: the weights stay fixed and small, and the thing that grows is the runtime. What rebar picks up from use (taught names, accepted repairs, label verdicts, filing routines, records, documents and memories) is stored as data outside the weights and read on the next turn, so the system gets more specific with use without retraining, while staying fast on ordinary hardware. Exactly one learned parameter set can be updated while it runs: a small linear semantic-routing head, retrained by a gated background job from synthetic tool-spec examples and swapped atomically.

The claim that would be an overreach, and is not made anywhere in these docs: that the organs keep training the model from your conversations, that it does continual learning, that it fine-tunes itself on your data, or that it gets smarter the more you use it in the sense a larger model would. Speed is the other side of the same design: because nothing is retrained while you use it, a turn costs a fixed budget whatever the runtime has learned, and the reference figures in [the tiers page](../architecture/tiers.md) are measured on the machine named there.

## Why the split sits there

Three reasons, in the order they decide the design.

**A 3 million parameter model cannot store your life.** Memory in weights is paid for at training time, needs a corpus of your data to produce, and cannot be corrected once written without another training run. A record you corrected in March has to be the corrected one in April, and a weight update is the wrong tool for a value the person already stated. Records, documents and memories are kept where a person can read them, cite them, and delete them.

**The product promise is that every answer is checkable.** An answer computed from a file can be re-read from that file, and its citation recomputed by anyone holding the archive. An answer recovered from a weight matrix cannot be shown to come from anything. The whole gate structure (abstain rather than guess, cite the record, refuse when the store moved) depends on the values living somewhere inspectable.

**Corrections have to be reversible.** Taught names can be forgotten, promoted words can be revoked, checkpoints can be rolled back, and the head keeps a rollback copy. A weight update that goes wrong is not undone by a command; a record that is wrong is.

## What actually changes, and how

| Surface | What changes | Who decides | Reaches serving |
|---|---|---|---|
| Taught names, learned repairs, phrasing words | `learn.json`, `learned_repairs.json`, `phrasing.json` | the owner confirms, or a replay passes the gates | cached per process, or read each call |
| Label verdicts | `label_verdicts.json` | the owner's yes or no | read at the next ask |
| Filing routines, organisation words | `routines.json`, org stores | a deterministic count, then a human promotes | read each routing call, 180-day expiry |
| Records, documents, memories | the workspace archives and the document organ | every write, confirm-gated | read each turn |
| Checkpoint pointer | `intent_ckpt.json` | `distill decide`, then the operator | next call, no restart, `rollback` undoes it |
| Semantic routing head | `organ/semantic_head.npz` | a gated retrain on frozen features and synthetic rows | swapped atomically, other processes reload on the next call |

The head is the only row whose change is a change of weights. It is small, it is opt-in behind `REBAR_SEMANTIC_AUTOROUTE=1`, it is retrained on tool-spec examples rather than on conversation text, and a default-gate retrain that does not clear its held-out threshold is rejected with the artifact left untouched. Its role is to keep **routing** aware of the tools a workspace actually has, which is the one thing that genuinely changes after install.

## Why this is a real property and not a slogan

The measurable version is that behaviour changes after use, deterministically, without any training run: teach a name and the next request routes by it; confirm a repair and the same slip is repaired without a second prompt; file the same word into the same tool three times and it becomes a routine; correct a misroute and the correction is consulted before routing. Those are gates in the suites (`learn_cmd_test.py`, `intent_correction_test.py`, `correction_phrasing_test.py`, `routines_test.py`), not descriptions. The runtime-learning question is answered by what a fresh process does after reading the store, which is exactly what those suites check.

What it costs: rebar cannot generalise from your data the way a larger model fine-tuned on it would. Its competence is bounded by the rules, the tools and the store it was given. It gets more **specific** with use, not more **capable**.

## Where to read further

- [Memory and records](../architecture/memory.md) for the stores and their formats.
- [Training](../architecture/training.md) for what is trained offline and how an arm is promoted.
- [The model](../architecture/model.md) for the weights themselves.
- [Glossary](../reference/glossary.md) for the exact meaning of organ, arm, checkpoint and pointer.
