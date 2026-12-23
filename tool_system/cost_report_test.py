"""What a turn costs is measured, and the claim it supports is checked.

The product says a question about the owner's own records is answered without a
model, so it costs no model tokens. That claim is only worth something if the
accounting can tell the kinds of turn apart, so this drives the accountant
directly: an engine turn is charged nothing to the model, a harness decision is
counted apart, and the retired byte-level decoder has no counters to move.

The report has to add up too, or its share is decoration.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_api  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


def fresh():
    for bucket in rebar_api.COST.values():
        bucket.update({"turns": 0, "promptBytes": 0, "completionBytes": 0,
                       "wallMs": 0.0, "proposedTurns": 0})
    rebar_api._DEC_SEEN[0] = None


def bucket(name):
    return dict(rebar_api.COST[name])


# The byte-level intent decoder is retired: there is nothing to consult.
fresh()
gate("there is no intent decoder to consult",
     rebar_api._decoder_counts() is None)
rebar_api._note_turn(None, 5, 7, 12.5)
gate("a turn with no model is answered by the engine",
     bucket("engine")["turns"] == 1, bucket("engine"))
gate("its bytes are charged to the engine, not the model",
     bucket("engine")["promptBytes"] == 5
     and bucket("engine")["completionBytes"] == 7
     and bucket("decoder")["turns"] == 0, bucket("decoder"))
gate("its wall time is kept", bucket("engine")["wallMs"] == 12.5,
     bucket("engine")["wallMs"])

# A tool decision the harness made is its own path and has no wall time.
rebar_api._note_turn("harness", 10, 20, None)
gate("a harness decision is counted apart from an engine answer",
     bucket("harness")["turns"] == 1 and bucket("harness")["wallMs"] == 0.0,
     bucket("harness"))

# Every ordinary turn lands in the engine bucket now.
fresh()
rebar_api._note_turn(None, 3, 4, 1.0)
rebar_api._note_turn(None, 6, 7, 2.0)
doc = rebar_api._cost_payload()
gate("model turns stay at zero without a model", doc["modelTurns"] == 0,
     doc["modelTurns"])
gate("every turn is model-free", doc["modelFreeTurns"] == 2
     and doc["modelFreeShare"] == 1.0, doc["modelFreeShare"])

# The report has to add up, or the share is a decoration.
fresh()
rebar_api._note_turn("harness", 1, 2, None)
rebar_api._note_turn(None, 3, 4, 5.0)
doc = rebar_api._cost_payload()
turns = sum(p["turns"] for p in doc["paths"].values())
gate("the report's turn count is the sum of its paths",
     doc["turns"] == turns == 2, doc["turns"])
gate("the share answered without a model is stated",
     doc["modelFreeShare"] == 1.0, doc["modelFreeShare"])
gate("it says what the units are and where the numbers come from",
     "counts bytes" in doc["basis"] and "engine" in doc["basis"],
     doc["basis"][:60])
gate("it says the figure is not durable",
     "restart" in doc["reset"], doc["reset"])
gate("it says no figure here is a cached one",
     "cached" in doc["basis"] and "every byte is charged once" in doc["basis"],
     doc["basis"][-80:])

# Before any turn, a share of nothing must not be reported as perfect.
fresh()
empty = rebar_api._cost_payload()
gate("no turns yet means no share, not a share of one",
     empty["turns"] == 0 and empty["modelFreeShare"] is None,
     empty["modelFreeShare"])

# A tier is reported from the process, not from the unit file that asked for it.
fresh()
tier = rebar_api._tier_payload()
gate("with nothing loaded the process reports no neural runtime",
     tier["declared"] == 0 and tier["checkpoint"] is None
     and tier["decoderImported"] is False and tier["backend"] is None, tier)

print("COST-REPORT-%s" % ("OK" if fails == 0 else "FAILED (%d)" % fails))
sys.exit(1 if fails else 0)
