"""Live web lookup against the real search proxy, when one is configured.

The deterministic web suites fake the lookup, which is what makes them gates.
This suite is the other half: it asks the configured SearXNG instance a real
question and holds the answer to the condenser's contract. It is opt-in
because a network result is not a gate - REBAR_LIVE_WEB=1 runs it, otherwise
it reports SKIP and exits 0, so a machine with no proxy is never a red line.

The proxy's own health comes first: SearXNG lists the engines it could not
reach (brave suspended, duckduckgo timeout, wikidata access denied...), and
that list is reported as a skip reason with the engine names, never as a
broken condenser. A query that does come back is checked for the two honest
shapes - an answer whose provenance URL is cited, or an abstain that names a
reason - and never for a particular wording.

Run: REBAR_LIVE_WEB=1 python3 tool_system/web_live_test.py
     REBAR_SEARX_URL=http://localhost:8888 overrides the proxy.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

if os.environ.get("REBAR_LIVE_WEB", "").strip().lower() not in (
        "1", "true", "yes", "on"):
    print("SKIP web_live_test: live web is opt-in (set REBAR_LIVE_WEB=1)")
    sys.exit(0)

import web_fetch  # noqa: E402

QUERIES = [
    "what is bash",
    "who won the football world cup in 2022",
]

fail = 0


def gate(name, ok, note=""):
    global fail
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:220]))
    if not ok:
        fail += 1


# --- the proxy says which engines it could not reach ----------------------
try:
    probe = web_fetch._fetch("what is bash")
except Exception as e:
    print("SKIP web_live_test: search proxy unreachable (%s)" % e)
    sys.exit(0)
down = probe.get("unresponsive_engines") or []
if down:
    print("engines unresponsive: %s" % down)
rows = web_fetch._rows(probe)
if not rows:
    print("SKIP web_live_test: the proxy answered with no rows "
          "(unresponsive: %s)" % (down or "none reported"))
    sys.exit(0)

# --- a real lookup per query, held to the contract ------------------------
for q in QUERIES:
    status, value, prov, hits = web_fetch.condense(q)
    print("%s -> %s: %s" % (q, status, (value or "").splitlines()[0][:160]))
    gate("%s: answers or abstains" % q, status in ("answer", "abstain"), status)
    if status == "answer":
        gate("%s: the answer has cited rows" % q, bool(hits), hits)
        gate("%s: provenance is an absolute URL" % q,
             bool(prov) and str(prov).startswith("http"), prov)
        gate("%s: the value cites the provenance" % q,
             bool(prov) and prov in (value or ""), (prov, value))
    else:
        gate("%s: an abstain names a reason" % q, bool(value), value)

print("WEB-LIVE-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
