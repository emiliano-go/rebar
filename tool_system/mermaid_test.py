"""Mermaid explanation mechanism: validator, structure, assist, process route.

Gates:
  1. validator   - the four supported families accept; malformed diagrams
                   (bad header, unclosed shape/block, missing colon, no body)
                   are rejected with a line number.
  2. structure   - ordered steps, messages, state transitions and dated
                   events are read from plain text; a simple definition is
                   not diagrammed.
  3. builders    - every family builds valid Mermaid; labels are sanitized.
  4. assist      - deterministic output is valid; a model-assisted candidate
                   is validated, repaired with the reported errors, and a
                   candidate that never validates falls back without shipping
                   a broken fence.
  5. process     - the consumer route answers a multi-step question with
                   prose + diagram, and a simple or unattested subject falls
                   back to the ordinary definition path.
Run with the venv python. Exit 0 iff all gates green.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

from core_py import mermaid as M  # noqa: E402
from organ.consumer import consumer_process as P  # noqa: E402
from organ.consumer.consumer_text import qtype  # noqa: E402

gates = []


def gate(name, ok, detail=""):
    gates.append((name, bool(ok)))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       (" | " + str(detail)[:200]) if detail and not ok else ""))


FLOW = """\
The dispatcher receives a job. Then the worker attempts it.
If the attempt fails, the queue schedules a retry. Next the worker tries again.
After five failures the job moves to the dead letter shelf.
Finally an operator inspects the shelf."""

SEQ = """\
The client sends a login request to the gateway. The gateway calls the auth
service. The auth service returns a token to the gateway. The gateway responds
to the client."""

STATE = """\
A job starts as pending. When a worker claims it, it becomes running. On
success it becomes done. On failure it moves to retrying. After five failures
it transitions to dead."""

TIME = """\
On 2026-12-01 the deploy started. Then on 2026-12-02 the rollback happened.
Finally on 2026-12-03 the fix shipped."""

SIMPLE = "A variable is a name bound to a value. It lets a program reuse it."


# --- 1. validator ----------------------------------------------------------
GOLDEN = {
    "flowchart": "flowchart TD\n    A[\"Start\"] --> B{\"Ready?\"}\n"
                 "    B -->|yes| C[\"Go\"]\n    B -->|no| D[\"Wait\"]\n"
                 "    subgraph one\n        C\n    end",
    "sequence": "sequenceDiagram\n    participant A as Client\n"
                "    participant B as Server\n    A->>B: request\n"
                "    B-->>A: response\n    Note over A,B: one round trip",
    "timeline": "timeline\n    title Release\n    2026-12-01 : freeze\n"
                "    2026-12-03 : ship",
    "state": "stateDiagram-v2\n    [*] --> idle\n    idle --> running : start\n"
             "    running --> [*] : stop",
}
for kind, src in GOLDEN.items():
    v = M.validate(src)
    gate("valid %s" % kind, v["ok"], v)

BAD = {
    "empty": "",
    "unsupported type": "pie title X\n    \"a\" : 1",
    "no body": "flowchart TD",
    "unclosed shape": "flowchart TD\n    A[\"open --> B",
    "bad edge": "flowchart TD\n    A - B",
    "unclosed subgraph": "flowchart TD\n    subgraph one\n        A",
    "message without colon": "sequenceDiagram\n    A->>B hello",
    "unclosed block": "sequenceDiagram\n    loop every minute\n"
                      "        A->>B: ping",
    "timeline without event": "timeline\n    title Only a title",
    "timeline bad line": "timeline\n    2026-01-01 an event with no colon "
                         "separator and a sentence that ends here.",
    "state without transition": "stateDiagram-v2\n    state \"A\" as s1",
    "state unclosed block": "stateDiagram-v2\n    state s1 {\n        s1 --> s2",
}
for name, src in BAD.items():
    v = M.validate(src)
    gate("reject %s" % name, not v["ok"] and bool(v["errors"]), v)

# --- 2. structure ----------------------------------------------------------
CASES = [("flowchart", FLOW), ("sequence", SEQ), ("state", STATE),
         ("timeline", TIME)]
for kind, text in CASES:
    st = M.structure(text)
    gate("structure %s" % kind, st["kind"] == kind
         and len(st["items"]) >= 3, (st["kind"], st["counts"]))
gate("simple text has no shape", M.structure(SIMPLE)["kind"] is None)
gate("an explicit diagram is left alone",
     M.useful("```mermaid\nflowchart TD\n A-->B\n```") is None)
biased = "On 2026-12-01 the deploy started. Then on 2026-12-02 it rolled back."
gate("a named timeline wins",
     M.structure(biased, "diagram the timeline")["kind"] == "timeline")

# --- 3. builders -----------------------------------------------------------
for kind, text in CASES:
    src = M.build(M.structure(text), title="Example")
    v = M.validate(src)
    gate("build %s validates" % kind, v["ok"], (src, v))
ugly = M.label('He said "hi" [now] <ok> `code` | pipe')
gate("labels are mermaid-safe",
     not any(ch in ugly for ch in '"[]{}<>`|'), ugly)

# --- 4. assist -------------------------------------------------------------
a = M.assist(FLOW, "explain how the queue works")
gate("deterministic assist attaches", a["attached"] and a["valid"]
     and a["repairs"] == 0, a)
s = M.assist(SIMPLE, "what is a variable")
gate("simple answer gets no diagram", not s["attached"] and s["why"]
     == "not multi-step", s)
good = M.build(M.structure(FLOW))

calls = []


def flaky(text, errors):
    calls.append(list(errors))
    if not errors:
        return "flowchart TD\n    n1[\"unclosed --> n2"   # first try: broken
    return good


fa = M.assist(FLOW, "explain how the queue works", mode="model-assisted",
              generator=flaky)
gate("model candidate repaired", fa["attached"] and fa["valid"]
     and fa["repairs"] >= 1 and len(calls) >= 2, fa)


def hopeless(text, errors):
    return "not a mermaid diagram at all"


fh = M.assist(FLOW, "explain how the queue works", mode="model-assisted",
              generator=hopeless)
gate("hopeless candidate falls back", fh["attached"] and fh["valid"]
     and fh["failed"] and fh["fallback"] and fh["mermaid"] == good, fh)

attached = M.attach("An answer.", a)
gate("attach adds one fence", attached.count("```mermaid") == 1, attached)
gate("attach is idempotent", M.attach(attached, a) == attached)

# --- 5. process route ------------------------------------------------------
gate("qtype process", qtype("explain how the retry queue works") == "process"
     and qtype("walk me through the login flow") == "process"
     and qtype("explain rule 116") != "process")

SPAN = ("### retry.md (text)\n# Retry queue\n\n" + FLOW, "retry.md")
_ranked = P.ranked_spans
P.ranked_spans = lambda topic, L, ctx, k=10: [SPAN]
try:
    r = P.process_answer("explain how the retry queue works", None, {})
    gate("process answers with prose and a diagram",
         r is not None and r[0] == "answer"
         and "```mermaid" in r[1] and "retry.md" in r[1]
         and M.validate(M.mermaid_blocks(r[1])[0])["ok"], r)
    P.ranked_spans = lambda topic, L, ctx, k=10: [
        ("### phone.md (text)\nThe front desk phone is 2400.", "phone.md")]
    gate("unattested subject falls back",
         P.process_answer("explain how the retry queue works", None, {})
         is None)
    P.ranked_spans = lambda topic, L, ctx, k=10: [
        ("### var.md (text)\n" + SIMPLE, "var.md")]
    gate("simple subject falls back",
         P.process_answer("explain how the variable works", None, {}) is None)
finally:
    P.ranked_spans = _ranked

# --- 6. chat render hook ----------------------------------------------------
try:
    import rebar_api  # noqa: E402
    out = rebar_api.render({
        "status": "done", "tool": "docs", "action": "query",
        "value": FLOW, "ask": "explain how the retry queue works"})
    gate("render attaches a diagram",
         out.count("```mermaid") == 1 and 'n1["' in out, out[:240])
    plain = rebar_api.render({
        "status": "done", "tool": "docs", "action": "query",
        "value": SIMPLE, "ask": "what is a variable"})
    gate("render leaves a simple answer alone", "```mermaid" not in plain,
         plain[:240])
except Exception as e:  # the hook must never be a hard dependency
    gate("render hook", False, e)

n = sum(1 for _name, ok in gates if ok)
print("MERMAID-TEST %d/%d" % (n, len(gates)))
sys.exit(0 if n == len(gates) else 1)
