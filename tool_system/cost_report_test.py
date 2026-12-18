"""What a turn costs is measured, and the claim it supports is checked.

The product says a question about the owner's own records is answered without a
model, so it costs no model tokens. That claim is only worth something if the
accounting can tell the two kinds of turn apart, so this drives the accountant
directly: an engine turn must be charged nothing to the model, a turn the
decoder handled must be charged to it, and a decoder whose counters did not move
across a turn must not be credited with it.

The decoder is a stand-in, because the real one needs torch and a checkpoint.
What is under test is the accounting, not the model.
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


class FakeDecoder:
    """Only what the accountant reads: hit and miss counters."""

    def __init__(self, hits=0, misses=0, boom=False):
        self.state = {"hits": hits, "misses": misses}
        self.boom = boom

    def stats(self):
        if self.boom:
            raise RuntimeError("stats unavailable")
        return dict(self.state)

    def backend(self):
        return "rust"


def fresh():
    for bucket in rebar_api.COST.values():
        bucket.update({"turns": 0, "promptBytes": 0, "completionBytes": 0,
                       "wallMs": 0.0, "proposedTurns": 0})
    rebar_api._DEC_SEEN[0] = None
    sys.modules.pop("intent_decoder", None)


def bucket(name):
    return dict(rebar_api.COST[name])


# A machine with no checkpoint has no decoder module at all.
fresh()
gate("with no decoder there is nothing to consult",
     rebar_api._decoder_counts() is None)
rebar_api._note_turn(None, 5, 7, 12.5)
gate("a turn with no decoder is answered by the engine",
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

# First sight of a decoder that has already counted work: the turn that made
# the counter nonzero is the turn the model answered.
fresh()
sys.modules["intent_decoder"] = FakeDecoder(hits=1)
rebar_api._note_turn(None, 30, 40, 90.0)
gate("a turn that moved the decoder counters is charged to the decoder",
     bucket("decoder")["turns"] == 1 and bucket("engine")["turns"] == 0,
     {"decoder": bucket("decoder"), "engine": bucket("engine")})

# A decoder that did not move across the turn did not answer it.
rebar_api._note_turn(None, 12, 18, 30.0)
gate("a turn the decoder did not touch is charged to the engine",
     bucket("engine")["turns"] == 1 and bucket("decoder")["turns"] == 1,
     {"decoder": bucket("decoder"), "engine": bucket("engine")})

sys.modules["intent_decoder"].state["hits"] = 3
rebar_api._note_turn(None, 8, 9, 20.0)
gate("the counters decide each turn, not the module being present",
     bucket("decoder")["turns"] == 2, bucket("decoder"))

# A decoder that cannot report is not the same as one that answered.
fresh()
sys.modules["intent_decoder"] = FakeDecoder(boom=True)
gate("a decoder with no usable counters is treated as absent",
     rebar_api._decoder_counts() is None)
rebar_api._note_turn(None, 3, 4, 1.0)
gate("so its turn is charged to the engine",
     bucket("engine")["turns"] == 1 and bucket("decoder")["turns"] == 0,
     {"decoder": bucket("decoder"), "engine": bucket("engine")})

# A model running and a model deciding are different facts, and the live
# service has shown both: a deterministic total was charged to the decoder
# because routing consulted it. The report must not read as if that turn was
# written by the model.
fresh()
sys.modules["intent_decoder"] = FakeDecoder(hits=1)
rebar_api._note_turn(None, 4, 5, 6.0, proposed=True)
sys.modules["intent_decoder"].state["hits"] = 2
rebar_api._note_turn(None, 7, 8, 9.0)
doc = rebar_api._cost_payload()
gate("a model run is counted even when it shaped nothing",
     doc["modelTurns"] == 2, doc["modelTurns"])
gate("a proposal is counted apart from a model run",
     doc["decoderProposed"] == 1, doc["decoderProposed"])
gate("the report says which of the two numbers answers which question",
     "model ran" in doc["basis"] and "shape" in doc["basis"], doc["basis"][:70])

# The report has to add up, or the share is a decoration.
sys.modules.pop("intent_decoder", None)
fresh()
rebar_api._note_turn("harness", 1, 2, None)
rebar_api._note_turn(None, 3, 4, 5.0)
sys.modules["intent_decoder"] = FakeDecoder(hits=1)
rebar_api._note_turn(None, 6, 7, 8.0)
doc = rebar_api._cost_payload()
turns = sum(p["turns"] for p in doc["paths"].values())
gate("the report's turn count is the sum of its paths",
     doc["turns"] == turns == 3, doc["turns"])
gate("model turns are the decoder path alone",
     doc["modelTurns"] == 1 and doc["modelFreeTurns"] == 2,
     {"model": doc["modelTurns"], "free": doc["modelFreeTurns"]})
gate("the share answered without a model is stated",
     doc["modelFreeShare"] == 0.667, doc["modelFreeShare"])
gate("it says what the units are and where the numbers come from",
     "one token is one byte" in doc["basis"]
     and "decoder" in doc["basis"], doc["basis"][:60])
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
os.environ.pop("REBAR_DECODER", None)
os.environ.pop("REBAR_INTENT_CKPT", None)
tier0 = rebar_api._tier_payload()
gate("with no decoder asked for, the process reports tier 0",
     tier0["declared"] == 0 and tier0["checkpoint"] is None, tier0["declared"])
os.environ["REBAR_DECODER"] = "1"
os.environ["REBAR_INTENT_CKPT"] = "/tmp/a_checkpoint_that_is_not_there.pt"
tier1 = rebar_api._tier_payload()
gate("a tier is declared from what was asked for",
     tier1["declared"] == 1, tier1["declared"])
gate("a named checkpoint that is not there is not present",
     tier1["checkpointPresent"] is False, tier1["checkpoint"])
gate("no decoder in the process is said plainly",
     tier1["decoderImported"] is False, tier1["decoderImported"])
sys.modules["intent_decoder"] = FakeDecoder(hits=2, misses=1)
loaded = rebar_api._tier_payload()
gate("the decoder's own counters are carried, not summarised away",
     loaded["decoderCounters"] == {"hits": 2, "misses": 1},
     loaded["decoderCounters"])
gate("an imported decoder is reported as imported",
     loaded["decoderImported"] is True, loaded["decoderImported"])
gate("the tier says which arithmetic serves",
     loaded["backend"] == "rust", loaded["backend"])
sys.modules.pop("intent_decoder", None)
# The tool pipeline imports organ.decoder, not the alias; reading one name
# only reported "not imported" for a process that had served turns.
sys.modules["organ.decoder"] = FakeDecoder(hits=3, misses=0)
by_module = rebar_api._tier_payload()
gate("the decoder is found under the name the pipeline imports",
     by_module["decoderImported"] is True
     and by_module["decoderCounters"] == {"hits": 3, "misses": 0}, by_module)
sys.modules.pop("organ.decoder", None)
os.environ.pop("REBAR_DECODER", None)
os.environ.pop("REBAR_INTENT_CKPT", None)

print("COST-REPORT-%s" % ("OK" if fails == 0 else "FAILED (%d)" % fails))
sys.exit(1 if fails else 0)
