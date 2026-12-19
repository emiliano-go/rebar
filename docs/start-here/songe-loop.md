<!-- hand written -->

# The Songe loop: how rebar learns over time

The Songe loop is rebar's name for the cycle that turns a request the model failed to read into something the system answers correctly on the next attempt. It has a fast half that pays today without any training, and a slow half that turns recorded failures into a candidate model. Only the first half is on by default; the second is a deliberate maintainer action with two gates in front of it.

The name is historical (it entered the changelog with the capture half on the foundation day) and it is not a paper. The loop itself is four mechanisms that exist in the code: the capture journal, learned repairs, moments, and the decision gate in front of a new checkpoint. This page states what each one does, what it is limited to, and what it will not do.

## The fast half: a repair that was accepted once stops being asked for

When the rules layer cannot parse a request, the decoder proposes a repair, and the repair is replayed through the same gates as a typed request. If the replay is accepted, the lesson is written to `learned_repairs.json` keyed by the exact words. On the next attempt with those words:

1. the repair is replayed again before it is used (`rebar-mcp/tools/learning_words.py:_replay_repair`);
2. if the replay abstains, or claims a different tool than the words name, the lesson is dropped rather than served;
3. otherwise the answer is returned with `proposed_by: "learned repair"` and the model is not asked at all.

That is the measurable claim in `tool_system/songe_loop_test.py`, in which the decoder is stubbed and counted: the first turn calls it once, the same words call it zero times, a reworded request calls it again because a lesson covers its sentence and not its meaning, and a lesson whose record has vanished abstains instead of answering. The store is capped at 200 entries and evicts its oldest, so a store cannot grow without bound.

`tool_system/loop_measure_test.py` runs the same loop with the shipped checkpoint and reports the two numbers that decide whether it is worth having: how many times the model is asked per attempt, and what a replayed answer costs in milliseconds against a decoded one.

## The recording half: what the model failed to read

`core_py/capture.py` appends one JSONL row per decoder encounter: the words the person typed, the reason the rules layer refused, what the decoder proposed, whether the gates accepted it, and the verdict (`accepted`, `rejected`, `copy_rejected`, `no_proposal`, `contract_rejected`, `name_disagreement`, `cross_tool`). It is off unless `REBAR_CAPTURE` names a file, because the rows are phrasings about a person and recording is a retention decision, not a performance knob.

Two rules are enforced at this boundary rather than documented: an unknown verdict raises instead of being written, and secrets are never learned. Credential-shaped values are refused before they can reach a lesson or a capture row (`core_py/handle_exec.py`, `tool_system/rebartools/tool_ctl.py`).

`python3 -m core_py.capture export out.jsonl` writes the accepted repairs in the shape the training data generator emits, so a training cycle reads them with no glue code.

## Moments: whether a candidate is better for *your* requests

A moment is one request the organ reacted to, paired with the proposal recorded beside it, so the two decisions can be compared. `ToolCtl.moment_set` collects them from the journal, ordered by time, capped per request and in total, and keeps only rows where both halves exist.

Moments are the answer to a question a generic benchmark cannot answer: a retrain may improve the synthetic battery and still be worse for the requests this workspace actually receives. The comparison recomputes both decisions, counts wins and losses, and refuses to decide on fewer than five measurable moments (`CHECK_MIN_MOMENTS = 5`, `rebar-mcp/tools/wordbanks.py`).

## The gate: two vetoes, and only then a promotion

`tool_system/distill.py:decide` returns "promote" only when both gates pass:

- **moments**: at least five measurable, and strictly more wins than losses;
- **battery**: no drop in recall or precision on the fixed paraphrase battery (`tool_system/paraphrase_battery.py`). Equal battery scores are allowed, because a change that wins on your moments and holds on the battery is still an improvement.

Each gate can veto on its own, and the refusal says which one did. A promotion writes a pointer (`<data_root>/intent_ckpt.json`) that the decoder resolves on the next call, so the new arm serves without a restart, and `rollback` swaps the pointer back. `promote` itself only checks that the path exists; running the gate is part of the promotion flow, not a property of the write.

## The semantic-routing head: the one weight set that changes while rebar runs

Tool registries change after install, and routing must know about the tools a workspace has. `organ/semantic_autotrain.py` retrains a small linear head over frozen decoder features, using existing rows plus synthetic examples generated from tool specs, with off-topic negatives and a held-out-template split. It runs only on request (the `retrain`/`schedule` commands) or, with `REBAR_SEMANTIC_AUTOROUTE=1`, after a registry mutation or when the artifact is stale at startup.

The gates are the same shape as the checkpoint gate: a new-tool held-out accuracy floor and a margin threshold. A default-gate run that scores below the floor is **rejected and the artifact is left untouched**; a run that passes is written atomically, a rollback copy is kept, and the running process reloads it in place. Measured on this checkout: adding a tool and retraining with default gates was rejected at top-1 0.5556 against a 0.6 floor with the artifact hash unchanged, and the same run with relaxed gates swapped 102 classes for 104, reloaded the runtime, and rolled back to the original hash.

## What this loop is not

- **Not continual learning.** The decoder's weights do not change from use. No conversation text trains the network. What accumulates is data the next turn reads.
- **Not automatic.** The fast half is automatic; the slow half (a new checkpoint, a retrained head) is gated and runs when a maintainer asks for it.
- **Not generalisation.** A lesson covers the sentence it was earned on. rebar gets more precise about the requests it has seen, not more capable about the ones it has not. The paraphrased request in `songe_loop_test.py` is there to keep that honest.
- **Not unbounded.** Lessons have a cap and a staleness replay, moments have a floor and a cap, and a promoted checkpoint has a rollback.

## How to see it work

| What you want to know | Run |
|---|---|
| the loop closes for a repaired phrasing | `python3 tool_system/songe_loop_test.py` |
| the cost of a replay against a decode, with real weights | `.venv/bin/python tool_system/loop_measure_test.py` |
| what has been captured | `python3 -m core_py.capture report` |
| the accepted repairs, as training rows | `python3 -m core_py.capture export out.jsonl` |
| whether a candidate arm may serve | `python -m distill decide --moments M.json --incumbent I.json --candidate C.json` |
| which arm serves now | `PYTHONPATH=tool_system python -m distill serve` |
| whether the routing head is stale | `.venv/bin/python -m organ.semantic_autotrain status` |

The related pages are [What learns at runtime means](learns-at-runtime.md) for the claim, [Memory and records](../architecture/memory.md) for the stores, [Training](../architecture/training.md) for the offline cycle, and [Hooks](../architecture/hooks.md) for the turn events these stages run inside.
