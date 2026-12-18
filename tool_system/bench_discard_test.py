#!/usr/bin/env python3
"""A model call that answered nothing is a category, not a blank.

bench_cost_test reads the bench's report and checks the asks. An ask count
cannot tell an inference that produced the answer from one the gates threw
away, and "asked four times, adopted nothing" was exactly the shape that read
as "the model earned nothing" while nothing in the report said so: the family
showed asks above zero and a zero in adopted, and the two facts that produce
that shape were indistinguishable from an accounting slip.

These gates drive a family through the bench with the decoder stubbed, first to
propose a repair the copy gate must refuse, then to propose nothing at all, and
read the report rather than the code. Every ask has to land in exactly one of
three categories, the three have to add up to the calls, and the distinction has
to survive into what a person sees printed.
"""
import io
import json
import os
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MCP = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
sys.path.insert(0, MCP)
sys.path.insert(0, HERE)

import bench
import intent_decoder

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:220]))
    if not cond:
        fails += 1


# The decoder is stubbed at the module the engine imports, the same seam the
# repo's other tests use. The automatic web fallback is off for the run: these
# gates are about what the engine reports, not about what a search engine says.
os.environ["REBAR_DECODER"] = "1"
os.environ.pop("REBAR_AUTO_WEB", None)

# sentences that name no store and still pass the contract's input filter, so
# they reach the repairer and their proposal is refused. The previous three
# are now stopped one layer earlier ("no compatible command family"), which
# leaves the decoder never asked and the accounting untested.
QUESTIONS = ["schedule a meeting sometime", "buy flowers"]

ASKED = {"n": 0}


def install(proposal):
    """Make the engine's decoder answer with `proposal`, and count the asks."""
    def decode(text, max_new=200, constrain=None):
        ASKED["n"] += 1
        return proposal

    intent_decoder.decode = decode
    intent_decoder.available = lambda: True
    intent_decoder.stats = lambda: {"hits": 0, "misses": ASKED["n"], "size": 0,
                                    "max": 0, "loaded": True, "ckpt": None}


def run(proposal, questions=None):
    """One family through the bench, returning what it printed and reported."""
    questions = questions or QUESTIONS
    ASKED["n"] = 0
    install(proposal)
    # the decoder stub is a module patch, so the engine has to live in this
    # process: the MCP server is another process and never sees it.
    benches = bench.Bench(bench.ctl_with_unseen_tool(inproc=True))
    benches.family("refusals",
                   [(q, bench.refused_any(), None) for q in questions])
    out = io.StringIO()
    with redirect_stdout(out):
        benches.report(as_json=False)
    text = out.getvalue()
    summary = json.loads(text.split("BENCH-JSON ", 1)[1].split("\n", 1)[0])
    return text, summary


# 1. a proposal the gates refuse is a call that was answered with nothing
text, refused = run("how many orchards do i have")
fam = refused["families"][0]
dec = fam["decoder"]
gate("the model was consulted for every case that reached it",
     fam["model"]["asked"] == len(QUESTIONS) == ASKED["n"],
     (fam["model"]["asked"], ASKED["n"]))
gate("a proposal a gate refused is reported as refused",
     dec["discarded"] == len(QUESTIONS), dec)
gate("and not as an answer the model earned",
     dec["adopted"] == 0 and fam["adopted"] == 0
     and fam["by_path"] == {"engine": len(QUESTIONS)},
     (dec["adopted"], fam["adopted"], fam["by_path"]))
gate("every case lands in exactly one category",
     sum(dec.values()) == fam["cases"], (dec, fam["cases"]))

# 2. the cost block names the calls that earned nothing, and they add up
cost = refused["cost"]
gate("the cost block separates the calls that earned nothing",
     cost["modelDiscarded"] == len(QUESTIONS)
     and cost["modelCallsWithoutAnswer"] == len(QUESTIONS)
     and cost["modelAdopted"] == 0, cost)
gate("the three outcomes add up to the calls",
     cost["modelAdopted"] + cost["modelDiscarded"]
     + cost["modelNoProposal"] == cost["modelCalls"], cost)

# 3. what a person sees printed says which of the two shapes it was
gate("the table carries a refused column",
     "refused" in text.split("BENCH-JSON")[0], text[:200])
gate("and the total says how many asks earned nothing",
     "%d of those asks earned nothing" % len(QUESTIONS) in text,
     [ln for ln in text.splitlines() if "earned nothing" in ln])

# 4. a model that had nothing to offer is a different category, not the same one
silent_text, silent = run("")
sfam = silent["families"][0]
sdec = sfam["decoder"]
gate("a silent model is reported as a silent model",
     sdec["no_proposal"] == len(QUESTIONS) and sdec["discarded"] == 0
     and sdec["adopted"] == 0, sdec)
gate("silence still costs the same number of calls",
     silent["cost"]["modelNoProposal"] == len(QUESTIONS)
     and silent["cost"]["modelCallsWithoutAnswer"] == len(QUESTIONS),
     silent["cost"])
gate("so refusal and silence are not the same number",
     sdec["discarded"] != dec["discarded"], (sdec, dec))

# 5. a decoder that is not switched on costs nothing and is not a call. The
# trace still names the step, so the classifier has to read the verdict rather
# than the step's name: counting a disabled decoder as six silent asks was the
# first version's bug, and this gate is what caught it.
os.environ.pop("REBAR_DECODER", None)
# the decoder stub is a module patch, so the engine has to live in this
# process: the MCP server is another process and never sees it.
benches = bench.Bench(bench.ctl_with_unseen_tool(inproc=True))
benches.family("refusals", [(q, bench.refused_any(), None) for q in QUESTIONS])
buf = io.StringIO()
with redirect_stdout(buf):
    benches.report(as_json=False)
plain = json.loads(buf.getvalue().split("BENCH-JSON ", 1)[1].split("\n", 1)[0])
pfam = plain["families"][0]
gate("a decoder that was never loaded is not an ask",
     pfam["model"]["asked"] == 0
     and pfam["decoder"]["not_asked"] == len(QUESTIONS)
     and pfam["decoder"]["no_proposal"] == 0
     and pfam["decoder"]["discarded"] == 0, pfam["decoder"])
gate("the categories are the counters, not a second opinion",
     all(f["decoder"]["adopted"] + f["decoder"]["discarded"]
         + f["decoder"]["no_proposal"] + f["decoder"]["unattributed"]
         == f["model"]["asked"]
         for f in (refused["families"] + silent["families"] + plain["families"])),
     [(f["name"], f["decoder"], f["model"])
      for f in (refused["families"] + silent["families"] + plain["families"])])
gate("and nothing is left unattributed",
     all(f["decoder"]["unattributed"] == 0
         for f in (refused["families"] + silent["families"] + plain["families"])),
     [f["decoder"] for f in (refused["families"] + silent["families"]
                             + plain["families"])])

# 6. a guard that answers over the top of a call has to carry its trace across,
# or the call disappears from the accounting. A personal question is refused by
# a guard after the model was asked, and the first version of this reported zero
# calls for a family that had spent one: the guard returned a dict of its own and
# the trace naming the decoder's step went with it.
os.environ["REBAR_DECODER"] = "1"
text3, personal = run("how many orchards do i have", ["who is my landlord"])
pfam = personal["families"][0]
gate("a guard that answers over a call carries its trace",
     pfam["model"]["asked"] == 1 and pfam["decoder"]["discarded"] == 1
     and personal["cost"]["modelUnattributed"] == 0,
     (pfam["decoder"], personal["cost"]["modelUnattributed"]))

print("BENCH-DISCARD-%s" % ("OK" if fails == 0 else "FAILED"))
print("FAILS:", fails)
sys.exit(1 if fails else 0)
