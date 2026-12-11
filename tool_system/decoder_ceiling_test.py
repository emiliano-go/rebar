#!/usr/bin/env python3
"""The decoder's input ceiling: 120 bytes by default, settable for measurement.

MAX_TEXT is what stops the served tier from being asked to read more than the
model can see. It has to stay at 120 in production, because a request longer
than the window is not the decoder's business, and inventing an answer for text
it cannot see is the failure this product exists to avoid. But a long-context
program cannot measure a window it can never present, so the ceiling is also
settable through the environment, and this suite pins both halves of that
bargain: the default does not drift, the setting is honoured, and nonsense in
the setting falls back to the safe value rather than crashing at import or
silently refusing every request.

It also gates the cheapness that makes the refusal honest. A refused request
returns before the model is loaded, so a service that is sent an over-long
question pays nothing for it - no 500 MB of torch, no GPU time. If that ever
stops being true, the ceiling becomes a way to spend an owner's memory by
asking a long question.

Run: python decoder_ceiling_test.py
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# The decoder lives in the organ layer now; probe the real module file so
# each load re-reads the ceiling env (the tool_system shim would hand back
# the already-imported organ module with a stale MAX_TEXT).
PATH = os.path.join(HERE, "..", "organ", "decoder.py")

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def load(env_value=None):
    """A fresh copy of the module, imported under one ceiling setting."""
    if env_value is None:
        os.environ.pop("REBAR_DECODER_MAX_TEXT", None)
    else:
        os.environ["REBAR_DECODER_MAX_TEXT"] = env_value
    spec = importlib.util.spec_from_file_location("intent_decoder_probe", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    print("decoder ceiling: what the served tier refuses, and what it costs to refuse")

    default = load()
    gate("the served ceiling is 120 bytes when nothing is set",
         default.MAX_TEXT == 120, default.MAX_TEXT)

    gate("a refused request is refused before the model is loaded",
         default._M is None, default._M)

    started = time.perf_counter()
    refused = default.decode("x" * (default.MAX_TEXT + 1))
    spent = (time.perf_counter() - started) * 1000.0
    gate("one byte over the ceiling answers nothing",
         refused == "", refused)
    gate("and answering nothing costs no model pass", spent < 500.0,
         "%.1f ms" % spent)
    gate("and leaves the model unloaded", default._M is None, default._M)

    raised = load("512")
    gate("a raised ceiling is honoured", raised.MAX_TEXT == 512, raised.MAX_TEXT)
    gate("the default admits a request of exactly 120 bytes",
         default.accepts("x" * 120) and not default.accepts("x" * 121))
    gate("and refuses an empty request", not default.accepts(""))
    gate("the raised ceiling admits a request of exactly that length",
         raised.accepts("x" * 512))
    gate("and still refuses one byte over it",
         not raised.accepts("x" * 513))
    gate("and a raised ceiling does not load the model on refusal",
         raised._M is None, raised._M)

    for bad, why in (("", "an empty setting"),
                     ("nonsense", "an unparseable setting"),
                     ("120.5", "a fractional setting")):
        fell_back = load(bad)
        gate("%s falls back to 120" % why, fell_back.MAX_TEXT == 120,
             fell_back.MAX_TEXT)

    floored = load("0")
    gate("a zero setting floors at one byte rather than refusing everything",
         floored.MAX_TEXT == 1, floored.MAX_TEXT)

    os.environ.pop("REBAR_DECODER_MAX_TEXT", None)

    print("%s: %d gate(s) failed" % ("CEILING-FAILED" if FAILS else "CEILING-OK",
                                     len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
